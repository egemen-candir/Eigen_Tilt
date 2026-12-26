"""Regression tests reproducing every probe (P1-P12) from the independent tax audit (TA-1 to TA-11).

Implements the test coverage required by portfolio_optimizer/docs/TAX_AUDIT_FIXES.md (v1.0)
for project rulings statutory, statutory, and statutory.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.analytics import run_optimization
from portfolio_optimizer.config import (
    AccountType,
    BookType,
    ObjectiveMode,
    OptimizationConfig,
    TaxConfig,
    WashSaleMode,
)
from portfolio_optimizer.household import (
    AccountSpec,
    HouseholdSpec,
    OutsideHolding,
    solve_household,
)
from portfolio_optimizer.solver import (
    _compute_partial_disallowance_lot_coeffs,
    _solve_convex_single_pass,
    compute_cost_vectors,
)
from portfolio_optimizer.tax_engine import (
    ReplacementLot,
    anniversary_date,
    audit_tax_and_wash_sales,
    days_until_long_term,
    is_long_term,
    prepare_tax_lot_book,
)

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"


def _no_cost_cfg(
    *,
    book_type: BookType = BookType.LONG_ONLY,
    mode: ObjectiveMode = ObjectiveMode.ALPHA_MAX,
    nav_usd: float = 100_000.0,
    max_weight: float = 0.20,
) -> OptimizationConfig:
    cfg = OptimizationConfig()
    cfg.nav_usd = nav_usd
    cfg.objective.mode = mode
    cfg.objective.risk_aversion_active_factor = 1.0
    cfg.objective.risk_aversion_active_specific = 1.0
    cfg.objective.risk_aversion_total_factor = 0.0
    cfg.objective.risk_aversion_total_specific = 0.0
    cfg.constraints.book_type = book_type
    cfg.constraints.max_weight = max_weight
    cfg.constraints.min_weight = 0.0
    cfg.constraints.min_cash = 0.0
    cfg.constraints.max_cash = 0.0
    cfg.costs.enable_linear_tc = False
    cfg.costs.enable_market_impact = False
    cfg.costs.enable_borrow_cost = False
    cfg.costs.enable_short_dividend_cost = False
    cfg.costs.enable_financing = False
    cfg.tax.enabled = True
    cfg.tax.st_tax_rate = 0.408
    cfg.tax.lt_tax_rate = 0.238
    cfg.tax.state_tax_rate = 0.0
    cfg.tax.tax_aversion = 1.0
    cfg.tax.loss_benefit_multiplier = 1.0
    cfg.tax.enforce_wash_sale_30d = True
    cfg.tax.enforce_constructive_sale_1259 = True
    cfg.tax.wash_sale_mode = WashSaleMode.TWO_PASS_CONVEX
    return cfg


def _flat_filler_lots(rd, tickers: list[str], nav: float = 100_000.0, weight_each: float = 0.10) -> list[dict]:
    rows = []
    for t in tickers:
        px = float(rd.last_close[rd.ticker_to_idx[t]])
        sh = (weight_each * nav) / px
        rows.append(
            {
                "lot_id": f"FLAT_{t}",
                "ticker": t,
                "side": "LONG",
                "shares": sh,
                "cost_basis": px,
                "acquired_date": "2024-01-10",
            }
        )
    return rows


# ------------------------------------------------------------------
# F1 (TA-1, Probe P10): Household blocks enforced on MAX_SHARPE / MAX_IR
# ------------------------------------------------------------------
def test_ta1_charnes_cooper_enforces_household_blocks_p10(synthetic_risk_data):
    rd = synthetic_risk_data
    i15 = rd.ticker_to_idx["STK15"]
    px15 = float(rd.last_close[i15])

    ira_cfg = _no_cost_cfg(
        book_type=BookType.LONG_ONLY,
        mode=ObjectiveMode.MAX_SHARPE,
        nav_usd=100_000.0,
        max_weight=0.20,
    )
    ira_cfg.objective.risk_free_rate = 0.0
    ira_cfg.tax.enabled = False
    ira_cfg.tax.enforce_wash_sale_30d = True
    ira_cfg.tax.enforce_constructive_sale_1259 = True

    alpha = pd.Series(0.02, index=rd.tickers)
    alpha["STK15"] = 0.50

    hh = HouseholdSpec(
        household_id="HH_TA1_P10",
        accounts=[
            AccountSpec(
                account_id="IRA_01",
                name="Household IRA",
                account_type=AccountType.IRA,
                nav_usd=100_000.0,
                config=ira_cfg,
                custom_alpha=alpha,
            )
        ],
        outside_holdings=[
            OutsideHolding(
                account_label="OUTSIDE_TAXABLE",
                ticker="STK15",
                side="SHORT",
                shares=100.0,
                cost_basis=0.70 * px15,
                acquired_date="2026-05-01",
                account_type=AccountType.TAXABLE,
            )
        ],
    )
    res_hh = solve_household(rd, hh)
    ira_res = res_hh.account_results["IRA_01"]

    assert abs(float(ira_res.w_opt[i15])) < 1e-7
    assert ira_res.tax_audit["audit_passed"] is True
    assert len(ira_res.tax_audit["violations"]) == 0
    assert res_hh.audit_passed is True
    assert "Charnes-Cooper" not in ira_res.solver_used

    # Also verify 30d lookback wash-sale block is enforced on MAX_SHARPE when tax.enabled=False
    recent_ls = pd.DataFrame([{"ticker": "STK15", "sale_date": "2026-11-12", "side": "LONG"}])
    res_lb = run_optimization(rd, ira_cfg, custom_alpha=alpha, recent_loss_sales=recent_ls)
    assert abs(float(res_lb.w_opt[i15])) < 1e-7
    assert res_lb.tax_audit["audit_passed"] is True
    assert "Charnes-Cooper" not in res_lb.solver_used


# ------------------------------------------------------------------
# F2 (TA-2, Probe P8): statutory z=0 cap enforced and diagnostic reports true gap
# ------------------------------------------------------------------
def test_ta2_po_d28_zero_regime_cap_and_honest_diagnostic_p8(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0

    fillers = [f"STK{k}" for k in range(20, 29)]
    lots_df = pd.DataFrame(
        [{"lot_id": "L_STK10", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 103.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )
    recent_tr = pd.DataFrame(
        [{"ticker": "STK10", "side": "BUY", "trade_date": "2026-11-10", "shares": 40.0, "price": 102.0, "still_held": True}]
    )

    bm = pd.Series(0.0, index=rd.tickers)
    bm["STK10"] = 0.10
    for t in fillers:
        bm[t] = 0.10

    alpha = pd.Series(0.0, index=rd.tickers)
    alpha["STK10"] = -0.02

    cfg = _no_cost_cfg(book_type=BookType.LONG_ONLY, mode=ObjectiveMode.ALPHA_MAX, nav_usd=nav, max_weight=0.20)
    cfg.tax.wash_sale_mode = WashSaleMode.TWO_PASS_CONVEX

    # 1. Full solve on Probe P8: either stays within 40-share z=0 cap OR uses z=1 with zero objective/ledger gap
    res = run_optimization(rd, cfg, benchmark_weights=bm, custom_alpha=alpha, tax_lots=lots_df, recent_trades=recent_tr)
    ta = res.tax_audit
    lt = ta["tax_lots_trades"]
    stk10_rows = lt[lt["lot_id"] == "L_STK10"]
    sold_sh = float(stk10_rows["shares_sold"].sum()) if not stk10_rows.empty else 0.0
    assert abs(float(ta["objective_vs_exact_gap_usd"])) < 1e-4
    if ta["partial_disallowance_diagnostics"]:
        diag0 = [d for d in ta["partial_disallowance_diagnostics"] if d["lot_id"] == "L_STK10"][0]
        if diag0["regime"] == "Z0_ZERO_REGIME":
            assert sold_sh <= 40.0 + 1e-5
            assert abs(float(diag0["objective_tax_value_usd"])) < 1e-6

    # 2. Direct conic polish check when z=0 is explicitly selected: strictly enforces 40-share cap
    book = prepare_tax_lot_book(lots_df, rd, nav, cfg.tax, recent_trades=recent_tr)
    w0 = book.initial_weights.copy()
    w_b = bm.to_numpy(dtype=np.float64)
    al = alpha.to_numpy(dtype=np.float64)
    tc_v, mi_c, br_v, sd_v, _ = compute_cost_vectors(rd, cfg.costs, nav)

    st0, _, _, pl0 = _solve_convex_single_pass(
        rd, cfg, al, w0, w_b, tc_v, mi_c, br_v, sd_v,
        lot_book=book,
        mip_zero_benefit_long_lots={0},
    )
    assert st0 in ("optimal", "optimal_inaccurate")
    sold_sh_z0 = float(pl0["s_lot"][0]) * nav / 100.0
    assert sold_sh_z0 <= 40.0 + 1e-5
    aud_z0 = audit_tax_and_wash_sales(
        book, pl0["s_lot"], pl0["b_ticker"], rd, nav, cfg.tax,
        partial_disallowance_meta={
            "mode": "EXACT_BINARY_MILP",
            "evaluated_lot_obj_usd": pl0["evaluated_lot_obj_usd"],
            "evaluated_lot_regime": pl0["evaluated_lot_regime"],
            "evaluated_matched_rep_shares": pl0["evaluated_matched_rep_shares"],
        },
    )
    assert abs(aud_z0["objective_tax_value_usd"]) < 1e-6
    assert abs(aud_z0["exact_tax_value_usd"]) < 1e-6
    assert abs(aud_z0["objective_vs_exact_gap_usd"]) < 1e-6

    # 3. Conservative zero-benefit fallback (no cap): sells >40 shares and honestly reports the real negative gap
    st_fb, _, _, pl_fb = _solve_convex_single_pass(
        rd, cfg, al, w0, w_b, tc_v, mi_c, br_v, sd_v,
        lot_book=book,
        fallback_zero_benefit_long_lots={0},
    )
    assert st_fb in ("optimal", "optimal_inaccurate")
    sold_sh_fb = float(pl_fb["s_lot"][0]) * nav / 100.0
    assert sold_sh_fb > 50.0
    aud_fb = audit_tax_and_wash_sales(
        book, pl_fb["s_lot"], pl_fb["b_ticker"], rd, nav, cfg.tax,
        partial_disallowance_meta={
            "mode": "ZERO_BENEFIT_FALLBACK",
            "fallback_triggered": True,
            "fallback_reason": "TEST_FALLBACK",
            "fallback_zero_lot_ids": ["L_STK10"],
            "evaluated_lot_obj_usd": pl_fb["evaluated_lot_obj_usd"],
            "evaluated_lot_regime": pl_fb["evaluated_lot_regime"],
            "evaluated_matched_rep_shares": pl_fb["evaluated_matched_rep_shares"],
        },
    )
    assert abs(aud_fb["objective_tax_value_usd"]) < 1e-6
    assert aud_fb["exact_tax_value_usd"] > 20.0
    assert abs(aud_fb["objective_vs_exact_gap_usd"] - (-aud_fb["exact_tax_value_usd"])) < 1e-5


# ------------------------------------------------------------------
# F3 (TA-3, Probes P1 & P2): Replacement allocation follows actual sales
# ------------------------------------------------------------------
def test_ta3_replacement_allocation_follows_actual_sales_p1_and_p2(synthetic_risk_data):
    rd = synthetic_risk_data
    i10 = rd.ticker_to_idx["STK10"]
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # Probe P1: A (100 sh @ $130, 2026-05-01) unsold, B (100 sh @ $120, 2026-06-01) sold, external R (40 sh @ $102, 2026-11-10)
    lots_p1 = pd.DataFrame([
        {"lot_id": "A", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"},
        {"lot_id": "B", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-06-01"},
    ])
    rep_p1 = [
        ReplacementLot(
            lot_id="EXT_R", ticker="STK10", wash_sale_group_id=str(rd.wash_sale_group_id[i10]),
            side="LONG", acquired_date=date(2026, 11, 10), shares=40.0, cost_basis=102.0,
            account_id="OUTSIDE", account_type="TAXABLE",
        )
    ]
    book_p1 = prepare_tax_lot_book(lots_p1, rd, nav, tax_cfg, extra_replacements=rep_p1)

    # Coefficient helper with actual sale vector [0.0, 0.10]: B faces 0.04 replacement -> valued at $489.60 (not $816)
    eff_p1, matched_p1, _ = _compute_partial_disallowance_lot_coeffs(
        book_p1.long_lots_df,
        book_p1.prior_long_replacement_weight_by_cik,
        book_p1.prior_long_replacements,
        rd,
        nav,
        sale_weights=np.array([0.0, 0.10]),
    )
    assert abs(float(matched_p1[1]) - 0.04) < 1e-9
    b_val_usd = float(-eff_p1[1] * (0.10 - matched_p1[1]) * nav)
    assert abs(b_val_usd - 489.60) < 1e-6

    # Direct audit on P1 sale vector [0.0, 0.10]
    aud_p1 = audit_tax_and_wash_sales(book_p1, np.array([0.0, 0.10]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_p1["objective_tax_value_usd"] - 489.60) < 1e-6
    assert abs(aud_p1["exact_tax_value_usd"] - 489.60) < 1e-6
    assert abs(aud_p1["objective_vs_exact_gap_usd"]) < 1e-6

    # Full end-to-end solve exercising F3 fixed-point Pass-2 re-allocation:
    # A (GOOGL, earlier acquired, held via do_not_sell) and B (GOOG, same CIK, forced sold);
    # Pass 0 allocates R to A; Pass 1 re-allocates R to B from actual sales [0.0, 0.10] -> $489.60 exact ($0 gap).
    i_googl = rd.ticker_to_idx["GOOGL"]
    rd.metadata.loc["GOOGL", "last_close"] = 100.0
    rd.metadata.loc["GOOG", "last_close"] = 100.0
    assert str(rd.wash_sale_group_id[i_googl]) == str(rd.wash_sale_group_id[rd.ticker_to_idx["GOOG"]])
    rep_p1_cik = [
        ReplacementLot(
            lot_id="EXT_R_CIK", ticker="GOOGL", wash_sale_group_id=str(rd.wash_sale_group_id[i_googl]),
            side="LONG", acquired_date=date(2026, 11, 10), shares=40.0, cost_basis=102.0,
            account_id="OUTSIDE", account_type="TAXABLE",
        )
    ]
    fillers = [f"STK{k}" for k in range(20, 28)]
    lots_p1_full = pd.DataFrame(
        [
            {"lot_id": "A", "ticker": "GOOGL", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"},
            {"lot_id": "B", "ticker": "GOOG", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-06-01"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )
    cfg_p1 = _no_cost_cfg(nav_usd=nav, max_weight=0.25)
    cfg_p1.constraints.do_not_sell = ["GOOGL"]
    cfg_p1.constraints.asset_bounds = {"GOOG": (0.0, 0.0)}
    res_p1 = run_optimization(rd, cfg_p1, tax_lots=lots_p1_full, extra_replacements=rep_p1_cik)
    assert abs(res_p1.tax_audit["objective_tax_value_usd"] - 489.60) < 1e-3
    assert abs(res_p1.tax_audit["exact_tax_value_usd"] - 489.60) < 1e-3
    assert abs(res_p1.tax_audit["objective_vs_exact_gap_usd"]) < 1e-3

    # Probes P2 (T-12a [0.10, 0.05] and T-12b [0.10, 0.02]): objective and statutory ledger agree
    lots_t12 = pd.DataFrame([
        {"lot_id": "LOT_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 150.0, "acquired_date": "2026-05-24"},
        {"lot_id": "LOT_RECENT", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
    ])
    book_t12 = prepare_tax_lot_book(lots_t12, rd, nav, tax_cfg)

    aud_p2a = audit_tax_and_wash_sales(book_t12, np.array([0.10, 0.05]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_p2a["exact_tax_value_usd"] - 2142.00) < 1e-6
    assert abs(aud_p2a["objective_tax_value_usd"] - 2142.00) < 1e-6
    assert abs(aud_p2a["objective_vs_exact_gap_usd"]) < 1e-6

    aud_p2b = audit_tax_and_wash_sales(book_t12, np.array([0.10, 0.02]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_p2b["exact_tax_value_usd"] - 1468.80) < 1e-6
    assert abs(aud_p2b["objective_tax_value_usd"] - 1468.80) < 1e-6
    assert abs(aud_p2b["objective_vs_exact_gap_usd"]) < 1e-6

    # Full solve forcing full exit of both T-12 lots (tests F3 fixed-point re-allocation pass!)
    lots_t12_full = pd.DataFrame(
        [
            {"lot_id": "LOT_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 150.0, "acquired_date": "2026-05-24"},
            {"lot_id": "LOT_RECENT", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
        ]
        + _flat_filler_lots(rd, [f"STK{k}" for k in range(20, 28)], nav=nav, weight_each=0.10)
        + _flat_filler_lots(rd, ["STK28"], nav=nav, weight_each=0.05)
    )
    cfg_t12 = _no_cost_cfg(nav_usd=nav, max_weight=0.25)
    cfg_t12.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    res_t12a = run_optimization(rd, cfg_t12, tax_lots=lots_t12_full)
    assert abs(res_t12a.tax_audit["exact_tax_value_usd"] - 2142.00) < 1e-2
    assert abs(res_t12a.tax_audit["objective_tax_value_usd"] - 2142.00) < 1e-2
    assert abs(res_t12a.tax_audit["objective_vs_exact_gap_usd"]) < 1e-2


# ------------------------------------------------------------------
# F4 (TA-4, Probe P3 + T-12a/b): Statutory statutory sequencing invariant to row order
# ------------------------------------------------------------------
def test_ta4_statutory_pc_d20_sequencing_and_order_invariance_p3(synthetic_risk_data):
    rd = synthetic_risk_data
    i10 = rd.ticker_to_idx["STK10"]
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    rep_p3 = [
        ReplacementLot(
            lot_id="R", ticker="STK10", wash_sale_group_id=str(rd.wash_sale_group_id[i10]),
            side="LONG", acquired_date=date(2026, 11, 10), shares=40.0, cost_basis=102.0,
            account_id="ACC", account_type="TAXABLE",
        )
    ]
    row_new = {"lot_id": "NEW", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 110.0, "acquired_date": "2026-08-01"}
    row_old = {"lot_id": "OLD", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"}

    for rows in ([row_new, row_old], [row_old, row_new]):
        book = prepare_tax_lot_book(pd.DataFrame(rows), rd, nav, tax_cfg, extra_replacements=rep_p3)
        aud = audit_tax_and_wash_sales(book, np.array([0.05, 0.05]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
        assert abs(aud["disallowed_loss_usd"] - 1200.0) < 1e-6
        ba = aud["wash_sale_basis_adjustments"]
        assert len(ba) == 1
        assert str(ba.iloc[0]["source_lot_id"]) == "OLD"
        assert abs(float(ba.iloc[0]["matched_shares"]) - 40.0) < 1e-6
        assert abs(float(ba.iloc[0]["adjusted_cost_basis"]) - 132.0) < 1e-6
        assert abs(aud["net_realized_gain_usd"] - (-800.0)) < 1e-6


# ------------------------------------------------------------------
# F5 (TA-6, Probe P9): Household replacement shares consumed once
# ------------------------------------------------------------------
def test_ta6_household_replacement_consumed_once_p9(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 29)]

    lots_a = pd.DataFrame(
        [{"lot_id": "A_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )
    lots_b = pd.DataFrame(
        [{"lot_id": "B_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )

    cfg_a = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_a.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_b = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_b.constraints.asset_bounds = {"STK10": (0.0, 0.0)}

    hh = HouseholdSpec(
        household_id="HH_TA6_P9",
        accounts=[
            AccountSpec(account_id="A", name="Account A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_a, tax_lots=lots_a, priority_order=1),
            AccountSpec(account_id="B", name="Account B", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_b, tax_lots=lots_b, priority_order=2),
        ],
        outside_holdings=[
            OutsideHolding(
                account_label="OUT_R",
                ticker="STK10",
                side="LONG",
                shares=40.0,
                cost_basis=102.0,
                acquired_date="2026-11-10",
                account_type=AccountType.TAXABLE,
            )
        ],
    )
    res_hh = solve_household(rd, hh)

    assert res_hh.audit_passed is True
    assert abs(res_hh.account_results["A"].tax_audit["disallowed_loss_usd"] - 1200.0) < 1e-3
    assert abs(res_hh.account_results["B"].tax_audit["disallowed_loss_usd"] - 0.0) < 1e-3
    assert abs(res_hh.household_kpis["total_disallowed_loss_usd"] - 1200.0) < 1e-3
    assert len(res_hh.basis_adjustments_df) == 1
    ba0 = res_hh.basis_adjustments_df.iloc[0]
    assert str(ba0["source_account_id"]) == "A"
    assert abs(float(ba0["matched_shares"]) - 40.0) < 1e-4
    assert abs(float(ba0["adjusted_cost_basis"]) - 132.0) < 1e-4


# ------------------------------------------------------------------
# F6 (TA-7, Probes P4 & P5): §1091(e)(1) long-SELL trigger & unclipped short basis
# ------------------------------------------------------------------
def test_ta7_short_side_1091e1_trigger_and_unclipped_basis_p4_p5(synthetic_risk_data):
    rd = synthetic_risk_data
    i10 = rd.ticker_to_idx["STK10"]
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # Probe P4: short 100 sh @ $80 opened 2026-08-01, cover all at $100; recent ordinary SELL of 30 long sh on 2026-11-10 (still_held=False)
    short_p4 = pd.DataFrame([
        {"lot_id": "SH_P4", "ticker": "STK10", "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-01"},
    ])
    recent_p4 = pd.DataFrame([
        {"ticker": "STK10", "side": "SELL", "trade_date": "2026-11-10", "shares": 30.0, "price": 100.0, "still_held": False},
    ])
    book_p4 = prepare_tax_lot_book(short_p4, rd, nav, tax_cfg, recent_trades=recent_p4)
    assert len(book_p4.prior_short_replacements) == 1
    assert book_p4.prior_short_replacements[0].trigger_type == "LONG_SELL_1091E1"

    aud_p4 = audit_tax_and_wash_sales(
        book_p4, None, np.zeros(rd.n_assets), rd, nav, tax_cfg,
        c_lot=np.array([0.10]), sh_new_ticker=np.zeros(rd.n_assets),
    )
    assert aud_p4["audit_passed"] is True
    assert abs(aud_p4["disallowed_loss_usd"] - 600.0) < 1e-6
    assert abs(aud_p4["net_realized_gain_usd"] - (-1400.0)) < 1e-6
    assert abs(aud_p4["net_tax_alpha_usd"] - 571.20) < 1e-6

    # Probe P5: 1 short share loses $80 (open $20, cover $100); replacement short opened at $50 -> adjusted open proceeds = -$30 (no zero clip!)
    short_p5 = pd.DataFrame([
        {"lot_id": "SH_P5", "ticker": "STK10", "side": "SHORT", "shares": 1.0, "cost_basis": 20.0, "acquired_date": "2026-08-01"},
    ])
    rep_p5 = [
        ReplacementLot(
            lot_id="REP_SH_P5", ticker="STK10", wash_sale_group_id=str(rd.wash_sale_group_id[i10]),
            side="SHORT", acquired_date=date(2026, 11, 10), shares=1.0, cost_basis=50.0,
            account_id="ACC", account_type="TAXABLE",
        )
    ]
    book_p5 = prepare_tax_lot_book(short_p5, rd, nav, tax_cfg, extra_replacements=rep_p5)
    aud_p5 = audit_tax_and_wash_sales(
        book_p5, None, np.zeros(rd.n_assets), rd, nav, tax_cfg,
        c_lot=np.array([100.0 / nav]), sh_new_ticker=np.zeros(rd.n_assets),
    )
    assert abs(aud_p5["disallowed_loss_usd"] - 80.0) < 1e-6
    ba5 = aud_p5["wash_sale_basis_adjustments"].iloc[0]
    assert abs(float(ba5["adjusted_cost_basis"]) - (-30.0)) < 1e-6
    assert abs(float(ba5["deferred_loss_per_share"]) - 80.0) < 1e-6


# ------------------------------------------------------------------
# F7 (TA-8, Probe P11): Gain and tax budgets enforce ALLOWED amounts
# ------------------------------------------------------------------
def test_ta8_gain_and_tax_budgets_use_allowed_amounts_p11(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    rd.metadata.loc["STK11", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 28)]

    lots_p11 = pd.DataFrame(
        [
            {"lot_id": "L10_LOSS", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 110.0, "acquired_date": "2026-05-01"},
            {"lot_id": "L11_GAIN", "ticker": "STK11", "side": "LONG", "shares": 100.0, "cost_basis": 90.0, "acquired_date": "2026-05-01"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )
    recent_p11 = pd.DataFrame([
        {"ticker": "STK10", "side": "BUY", "trade_date": "2026-11-10", "shares": 100.0, "price": 105.0, "still_held": True},
    ])

    # Case A: STK10 forced out, STK11 free -> zero gain/tax caps prevent selling STK11 for an unoffset $1,000 gain
    cfg_free = _no_cost_cfg(nav_usd=nav, max_weight=0.25)
    cfg_free.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_free.tax.max_net_realized_gain_usd = 0.0
    cfg_free.tax.max_tax_liability_usd = 0.0
    cfg_free.constraints.auto_relax_on_infeasible = False
    alpha = pd.Series(0.0, index=rd.tickers)
    alpha["STK11"] = -0.20  # strong incentive to sell STK11 if budget allowed it
    res_free = run_optimization(rd, cfg_free, custom_alpha=alpha, tax_lots=lots_p11, recent_trades=recent_p11)
    assert res_free.used_elastic_relaxation is False
    assert res_free.tax_audit["net_realized_gain_usd"] <= 1e-3
    assert res_free.tax_audit["net_tax_liability_usd"] <= 1e-3

    # Case B: Exact Probe P11 (force BOTH STK10 and STK11 to 0 with both caps at 0):
    # hard solve must NOT falsely claim optimal with zero violation!
    cfg_forced = _no_cost_cfg(nav_usd=nav, max_weight=0.25)
    cfg_forced.constraints.asset_bounds = {"STK10": (0.0, 0.0), "STK11": (0.0, 0.0)}
    cfg_forced.tax.max_net_realized_gain_usd = 0.0
    cfg_forced.tax.max_tax_liability_usd = 0.0
    cfg_forced.constraints.auto_relax_on_infeasible = False
    with pytest.raises(RuntimeError):
        run_optimization(rd, cfg_forced, tax_lots=lots_p11, recent_trades=recent_p11)

    # With elastic relaxation enabled, violation is explicitly reported (not hidden as 0)
    cfg_forced.constraints.auto_relax_on_infeasible = True
    res_el = run_optimization(rd, cfg_forced, tax_lots=lots_p11, recent_trades=recent_p11)
    assert res_el.used_elastic_relaxation is True
    cr = res_el.constraints_report
    tax_rows = cr[cr["group"] == "tax"]
    assert not tax_rows.empty
    assert float(tax_rows["violation"].max()) > 0.004  # at least $408 / $100k tax violation and $1,000 / $100k gain violation


# ------------------------------------------------------------------
# F8 (TA-10, Probe P7 / T-13g): Reverse leap-year month-end holding period
# ------------------------------------------------------------------
def test_ta10_month_end_holding_period_reverse_leap_year_p7():
    # Probe P7 / T-13g: acquired 2023-02-28 (month-end) -> 1-yr anniversary 2024-02-29 (ST); first LT day 2024-03-01
    assert anniversary_date(date(2023, 2, 28)) == date(2024, 2, 29)
    assert is_long_term(date(2023, 2, 28), date(2024, 2, 29)) is False
    assert days_until_long_term(date(2023, 2, 28), date(2024, 2, 29)) == 1
    assert is_long_term(date(2023, 2, 28), date(2024, 3, 1)) is True
    assert days_until_long_term(date(2023, 2, 28), date(2024, 3, 1)) == 0

    # Opposite leap-day direction T-13e/f preserved
    assert anniversary_date(date(2024, 2, 29)) == date(2025, 2, 28)
    assert is_long_term(date(2024, 2, 29), date(2025, 2, 28)) is False
    assert is_long_term(date(2024, 2, 29), date(2025, 3, 1)) is True

    # Non-month-end Feb 28 in a leap year stays Feb 28
    assert anniversary_date(date(2024, 2, 28)) == date(2025, 2, 28)
    assert is_long_term(date(2024, 2, 28), date(2025, 2, 28)) is False
    assert is_long_term(date(2024, 2, 28), date(2025, 3, 1)) is True


# ------------------------------------------------------------------
# F9 (TA-9, Probe P12): Reported tax liability with ST/LT netting & labelled marginal value
# ------------------------------------------------------------------
def test_ta9_netted_reported_tax_liability_and_labelled_marginal_p12(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    rd.metadata.loc["STK11", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # Probe P12: -$1,000 ST loss + +$1,000 LT gain -> netted liability = $0; marginal modeling value = +$170
    lots_p12 = pd.DataFrame([
        {"lot_id": "ST_LOSS", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 110.0, "acquired_date": "2026-08-01"},
        {"lot_id": "LT_GAIN", "ticker": "STK11", "side": "LONG", "shares": 100.0, "cost_basis": 90.0, "acquired_date": "2024-01-10"},
    ])
    book_p12 = prepare_tax_lot_book(lots_p12, rd, nav, tax_cfg)
    aud_p12 = audit_tax_and_wash_sales(book_p12, np.array([0.10, 0.10]), np.zeros(rd.n_assets), rd, nav, tax_cfg)

    assert abs(aud_p12["net_st_gain_usd"] - (-1000.0)) < 1e-6
    assert abs(aud_p12["net_lt_gain_usd"] - 1000.0) < 1e-6
    assert abs(aud_p12["net_tax_liability_usd"] - 0.0) < 1e-6
    assert abs(aud_p12["netted_tax_liability_usd"] - 0.0) < 1e-6
    assert abs(aud_p12["net_tax_alpha_usd"] - 0.0) < 1e-6
    assert abs(aud_p12["modeled_marginal_tax_liability_usd"] - (-170.0)) < 1e-6
    assert abs(aud_p12["modeled_marginal_tax_value_usd"] - 170.0) < 1e-6
    note = aud_p12["tax_liability_basis_note"]
    assert "1211" in note and "1212" in note and "NIIT" in note

    # Asymmetric opposite-sign check: -$1,000 ST loss + +$400 LT gain -> -$600 net ST loss valued at ST rate (-$244.80)
    aud_asym = audit_tax_and_wash_sales(book_p12, np.array([0.10, 0.04]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_asym["net_tax_liability_usd"] - (-600.0 * 0.408)) < 1e-6
    assert abs(aud_asym["modeled_marginal_tax_value_usd"] - (1000.0 * 0.408 - 400.0 * 0.238)) < 1e-6


# ------------------------------------------------------------------
# F10 (TA-5): Literal `direction` column in constraints_report & T-08 expiry
# ------------------------------------------------------------------
def test_ta5_constraints_report_direction_and_t08_expiry(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 100_000.0
    cfg = _no_cost_cfg(book_type=BookType.ACTIVE_EXTENSION, nav_usd=nav, max_weight=0.20)
    cfg.constraints.gross_exposure_max = 1.60
    cfg.constraints.max_short_exposure = 0.30
    cfg.constraints.net_exposure_min = 0.99
    cfg.constraints.net_exposure_max = 1.01

    i10 = rd.ticker_to_idx["STK10"]
    i11 = rd.ticker_to_idx["STK11"]
    res = run_optimization(
        rd,
        cfg,
        extra_appreciated_long_ciks={str(rd.wash_sale_group_id[i10]): "Held long STK10"},
        extra_appreciated_short_ciks={str(rd.wash_sale_group_id[i11]): "Held short STK11"},
    )
    cr = res.constraints_report
    assert "direction" in cr.columns
    cs_rows = cr[cr["group"] == "constructive_sale"]
    assert not cs_rows.empty
    assert "BLOCK_NEW_SHORT" in set(cs_rows["direction"])
    assert "BLOCK_NEW_LONG" in set(cs_rows["direction"])

    # T-08: prior loss sale 10 days before as_of (2026-11-10 vs 2026-11-20) expires as_of + 20d (2026-12-10)
    tax_cfg = TaxConfig(enabled=True)
    recent_ls = pd.DataFrame([{"ticker": "STK10", "sale_date": "2026-11-10", "side": "LONG"}])
    book = prepare_tax_lot_book(None, rd, nav, tax_cfg, recent_loss_sales=recent_ls)
    aud = audit_tax_and_wash_sales(book, None, np.zeros(rd.n_assets), rd, nav, tax_cfg)
    lo = aud["wash_sale_lockout_30d"]
    assert not lo.empty
    assert str(lo.iloc[0]["lockout_expires"]) == "2026-12-10"


# ------------------------------------------------------------------
# F11 (TA-11): Limits and assumptions documented in case table & spec
# ------------------------------------------------------------------
def test_ta11_limits_and_assumptions_documented():
    ct_text = (DOCS_DIR / "TAX_RULE_CASE_TABLE.md").read_text(encoding="utf-8")
    spec_text = (DOCS_DIR / "MANUAL_AND_TECHNICAL_SPEC.md").read_text(encoding="utf-8")

    for text in (ct_text, spec_text):
        assert "Limits and assumptions" in text
        assert "1233(d)" in text
        assert "2008-5" in text
        assert "30-day" in text
        assert "do not constitute tax or legal advice" in text.lower()

    # T-02a wording must not assert unconditional ST without the newly-purchased-cover qualification
    assert "unconditional ST" not in ct_text
    # T-08 expiry in case table corrected to +20d for the sale 10 days prior to as_of
    assert "as_of + 20d" in ct_text or "+20d" in ct_text


# ------------------------------------------------------------------
# F12 (Audit §3, v1.1): statutory binary / fallback / F2 / F3 on MAX_SHARPE / MAX_IR ratio-search path
# ------------------------------------------------------------------
def test_f12_ratio_search_applies_po_d28_handling(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0

    fillers = [f"STK{k}" for k in range(20, 29)]
    lots_df = pd.DataFrame(
        [{"lot_id": "L_STK10", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 103.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )
    recent_tr = pd.DataFrame(
        [{"ticker": "STK10", "side": "BUY", "trade_date": "2026-11-10", "shares": 40.0, "price": 102.0, "still_held": True}]
    )

    alpha = pd.Series(0.04, index=rd.tickers)
    alpha["STK10"] = -0.05  # encourage trimming/selling STK10 in MAX_SHARPE

    cfg = _no_cost_cfg(
        book_type=BookType.LONG_ONLY,
        mode=ObjectiveMode.MAX_SHARPE,
        nav_usd=nav,
        max_weight=0.20,
    )
    cfg.objective.risk_free_rate = 0.0
    cfg.tax.wash_sale_mode = WashSaleMode.TWO_PASS_CONVEX

    # 1. MAX_SHARPE with statutory per-lot binary selection active
    res = run_optimization(rd, cfg, custom_alpha=alpha, tax_lots=lots_df, recent_trades=recent_tr)
    ta = res.tax_audit
    assert "Ratio-Search" in res.solver_used
    assert ta["audit_passed"] is True
    assert ta["conflicted_lot_count"] == 1
    assert ta["partial_disallowance_mode"] == "EXACT_BINARY_MILP"
    assert ta["partial_disallowance_fallback_triggered"] is False
    diag_rows = [d for d in ta["partial_disallowance_diagnostics"] if d["lot_id"] == "L_STK10"]
    assert len(diag_rows) == 1
    diag0 = diag_rows[0]
    assert diag0["regime"] in ("Z0_ZERO_REGIME", "Z1_EXACT_MIN")
    if diag0["regime"] == "Z0_ZERO_REGIME":
        assert float(diag0["shares_sold"]) <= 40.0 + 1e-5
    assert abs(float(ta["objective_vs_exact_gap_usd"])) < 1e-4

    # 2. MAX_SHARPE with statutory cap fallback (max_mip_lots=0) -> ZERO_BENEFIT_FALLBACK + honest true gap
    cfg_fb = OptimizationConfig.from_dict(cfg.to_dict())
    cfg_fb.tax.partial_disallowance_max_mip_lots = 0
    res_fb = run_optimization(rd, cfg_fb, custom_alpha=alpha, tax_lots=lots_df, recent_trades=recent_tr)
    ta_fb = res_fb.tax_audit
    assert "Ratio-Search" in res_fb.solver_used
    assert ta_fb["partial_disallowance_mode"] == "ZERO_BENEFIT_FALLBACK"
    assert ta_fb["partial_disallowance_fallback_triggered"] is True
    assert abs(float(ta_fb["objective_tax_value_usd"])) < 1e-6
    assert abs(float(ta_fb["objective_vs_exact_gap_usd"]) - (-float(ta_fb["exact_tax_value_usd"]))) < 1e-4

    # 3. MAX_IR with F3 multi-lot allocation refinement on same-CIK GOOGL (held) / GOOG (sold)
    i_googl = rd.ticker_to_idx["GOOGL"]
    rd.metadata.loc["GOOGL", "last_close"] = 100.0
    rd.metadata.loc["GOOG", "last_close"] = 100.0
    rep_cik = [
        ReplacementLot(
            lot_id="EXT_R_F12", ticker="GOOGL", wash_sale_group_id=str(rd.wash_sale_group_id[i_googl]),
            side="LONG", acquired_date=date(2026, 11, 10), shares=40.0, cost_basis=102.0,
            account_id="OUTSIDE", account_type="TAXABLE",
        )
    ]
    lots_ir = pd.DataFrame(
        [
            {"lot_id": "A", "ticker": "GOOGL", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"},
            {"lot_id": "B", "ticker": "GOOG", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-06-01"},
        ]
        + _flat_filler_lots(rd, [f"STK{k}" for k in range(20, 28)], nav=nav, weight_each=0.10)
    )
    cfg_ir = _no_cost_cfg(book_type=BookType.LONG_ONLY, mode=ObjectiveMode.MAX_IR, nav_usd=nav, max_weight=0.25)
    cfg_ir.constraints.do_not_sell = ["GOOGL"]
    cfg_ir.constraints.asset_bounds = {"GOOG": (0.0, 0.0)}
    res_ir = run_optimization(rd, cfg_ir, custom_alpha=alpha, tax_lots=lots_ir, extra_replacements=rep_cik)
    assert "Ratio-Search" in res_ir.solver_used
    assert res_ir.tax_audit["audit_passed"] is True
    assert abs(float(res_ir.tax_audit["objective_tax_value_usd"]) - 489.60) < 1e-3
    assert abs(float(res_ir.tax_audit["exact_tax_value_usd"]) - 489.60) < 1e-3
    assert abs(float(res_ir.tax_audit["objective_vs_exact_gap_usd"])) < 1e-3


# ------------------------------------------------------------------
# G1 (TR-1, Probe P4 / statutory): §1091(e)(1) sale triggers emit deferred-loss item, no phantom replacement
# ------------------------------------------------------------------
def test_tr1_sale_trigger_deferred_loss_no_phantom_replacement_p4(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    short_p4 = pd.DataFrame([
        {"lot_id": "SH_P4", "ticker": "STK10", "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-01"},
    ])
    recent_p4 = pd.DataFrame([
        {"lot_id": "LONG_SALE", "ticker": "STK10", "side": "SELL", "trade_date": "2026-11-10", "shares": 30.0, "price": 100.0, "still_held": False},
    ])
    book_p4 = prepare_tax_lot_book(short_p4, rd, nav, tax_cfg, recent_trades=recent_p4)
    aud_p4 = audit_tax_and_wash_sales(
        book_p4, None, np.zeros(rd.n_assets), rd, nav, tax_cfg,
        c_lot=np.array([0.10]), sh_new_ticker=np.zeros(rd.n_assets),
    )

    assert aud_p4["audit_passed"] is True
    assert abs(aud_p4["disallowed_loss_usd"] - 600.0) < 1e-6
    assert abs(aud_p4["net_realized_gain_usd"] - (-1400.0)) < 1e-6
    assert abs(aud_p4["net_tax_alpha_usd"] - 571.20) < 1e-6
    # No phantom held replacement / no basis-adjustment row
    assert aud_p4["wash_sale_basis_adjustments"].empty
    # Separate sale-trigger deferred-loss table populated (list of dicts, JSON-serializable for export)
    st_def = aud_p4["sale_trigger_deferred_losses"]
    assert len(st_def) == 1
    row0 = st_def[0]
    assert str(row0["source_lot_id"]) == "SH_P4"
    assert str(row0["trigger_trade_id"]) == "LONG_SALE"
    assert str(row0["ticker"]) == "STK10"
    assert abs(float(row0["shares_matched"]) - 30.0) < 1e-6
    assert abs(float(row0["deferred_loss_usd"]) - 600.0) < 1e-6
    assert str(row0["status"]) == "RECOVERY_UNASSIGNED"
    # Review-desk exception emitted
    exc_codes = [e["code"] for e in aud_p4["review_desk_exceptions"]]
    assert "SALE_TRIGGER_DEFERRED_LOSS_UNASSIGNED" in exc_codes
    exc_row = [e for e in aud_p4["review_desk_exceptions"] if e["code"] == "SALE_TRIGGER_DEFERRED_LOSS_UNASSIGNED"][0]
    assert abs(float(exc_row["deferred_loss_usd"]) - 600.0) < 1e-6

    # Case table documents T-09b and statutory limits disclosure
    ct_text = (DOCS_DIR / "TAX_RULE_CASE_TABLE.md").read_text(encoding="utf-8")
    assert "T-09b" in ct_text
    assert "RECOVERY_UNASSIGNED" in ct_text


# ------------------------------------------------------------------
# G2 (TR-2, Probe R1): Negative adjusted short open price survives re-import when wash_sale_adjusted=True
# ------------------------------------------------------------------
def test_tr2_negative_adjusted_short_open_survives_reimport_r1(synthetic_risk_data):
    rd = synthetic_risk_data
    i10 = rd.ticker_to_idx["STK10"]
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # Start from Probe P5: 1 short share loses $80 -> replacement short opened at $50 adjusts to -$30
    short_p5 = pd.DataFrame([
        {"lot_id": "SH_P5", "ticker": "STK10", "side": "SHORT", "shares": 1.0, "cost_basis": 20.0, "acquired_date": "2026-08-01"},
    ])
    rep_p5 = [
        ReplacementLot(
            lot_id="REP_SH_P5", ticker="STK10", wash_sale_group_id=str(rd.wash_sale_group_id[i10]),
            side="SHORT", acquired_date=date(2026, 11, 10), shares=1.0, cost_basis=50.0,
            account_id="ACC", account_type="TAXABLE",
        )
    ]
    book_p5 = prepare_tax_lot_book(short_p5, rd, nav, tax_cfg, extra_replacements=rep_p5)
    aud_p5 = audit_tax_and_wash_sales(
        book_p5, None, np.zeros(rd.n_assets), rd, nav, tax_cfg,
        c_lot=np.array([100.0 / nav]), sh_new_ticker=np.zeros(rd.n_assets),
    )
    ba5 = aud_p5["wash_sale_basis_adjustments"].iloc[0]
    assert abs(float(ba5["adjusted_cost_basis"]) - (-30.0)) < 1e-6
    assert bool(ba5["wash_sale_adjusted"]) is True

    # Probe R1: re-import the -$30 adjusted short lot with wash_sale_adjusted=True and cover at $100 -> -$130 loss
    reimport_df = pd.DataFrame([
        {
            "lot_id": str(ba5["replacement_lot_id"]),
            "ticker": "STK10",
            "side": "SHORT",
            "shares": 1.0,
            "cost_basis": float(ba5["adjusted_cost_basis"]),
            "acquired_date": str(ba5["adjusted_acquired_date"]),
            "wash_sale_adjusted": bool(ba5["wash_sale_adjusted"]),
        }
    ])
    book_r1 = prepare_tax_lot_book(reimport_df, rd, nav, tax_cfg)
    assert abs(float(book_r1.short_lots_df.iloc[0]["cost_basis"]) - (-30.0)) < 1e-6
    aud_r1 = audit_tax_and_wash_sales(
        book_r1, None, np.zeros(rd.n_assets), rd, nav, tax_cfg,
        c_lot=np.array([0.001]), sh_new_ticker=np.zeros(rd.n_assets),
    )
    assert abs(aud_r1["net_realized_gain_usd"] - (-130.0)) < 1e-6
    assert abs(float(aud_r1["tax_lots_trades"].iloc[0]["realized_gain_usd"]) - (-130.0)) < 1e-6

    # Unmarked negative / missing basis still safely falls back to current market price ($100)
    unmarked_df = pd.DataFrame([
        {"lot_id": "BAD_SH", "ticker": "STK10", "side": "SHORT", "shares": 1.0, "cost_basis": -30.0, "acquired_date": "2026-08-12"},
    ])
    book_unmarked = prepare_tax_lot_book(unmarked_df, rd, nav, tax_cfg)
    assert abs(float(book_unmarked.short_lots_df.iloc[0]["cost_basis"]) - 100.0) < 1e-6


# ------------------------------------------------------------------
# G3 (TR-3, Probe R2): Mixed adjusted/unadjusted tranches realize separate ST/LT character
# ------------------------------------------------------------------
def test_tr3_mixed_tranche_separate_st_lt_character_r2(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    lots_r2 = pd.DataFrame([
        {"lot_id": "OLD_LT", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 150.0, "acquired_date": "2025-07-08"},
        {"lot_id": "REC_ST", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
    ])
    book_r2 = prepare_tax_lot_book(lots_r2, rd, nav, tax_cfg)
    aud_r2 = audit_tax_and_wash_sales(book_r2, np.array([0.05, 0.10]), np.zeros(rd.n_assets), rd, nav, tax_cfg)

    assert abs(aud_r2["disallowed_loss_usd"] - 2500.0) < 1e-6
    assert abs(aud_r2["net_lt_gain_usd"] - (-2750.0)) < 1e-6
    assert abs(aud_r2["net_st_gain_usd"] - (-250.0)) < 1e-6
    assert abs(aud_r2["net_realized_gain_usd"] - (-3000.0)) < 1e-6
    assert abs(aud_r2["modeled_marginal_tax_value_usd"] - 756.50) < 1e-6
    assert abs(aud_r2["net_tax_alpha_usd"] - 756.50) < 1e-6

    lt = aud_r2["tax_lots_trades"]
    assert len(lt) == 3  # OLD_LT + REC_ST adjusted LT tranche + REC_ST unadjusted ST tranche
    lt_tranche = lt[(lt["term"] == "LT") & (lt["allowed_realized_gain_usd"] < -1.0)]
    st_tranche = lt[(lt["term"] == "ST") & (lt["allowed_realized_gain_usd"] < -1.0)]
    assert len(lt_tranche) == 1
    assert len(st_tranche) == 1
    assert abs(float(lt_tranche.iloc[0]["allowed_realized_gain_usd"]) - (-2750.0)) < 1e-6
    assert abs(float(lt_tranche.iloc[0]["cost_basis"]) - 155.0) < 1e-6
    assert abs(float(st_tranche.iloc[0]["allowed_realized_gain_usd"]) - (-250.0)) < 1e-6
    assert abs(float(st_tranche.iloc[0]["cost_basis"]) - 105.0) < 1e-6


# ------------------------------------------------------------------
# G4 (TR-4, Probe R3): Household recent_trades replacements consumed once across accounts
# ------------------------------------------------------------------
def test_tr4_household_recent_trades_replacements_consumed_once_r3(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 29)]

    lots_a = pd.DataFrame(
        [{"lot_id": "A_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )
    lots_b = pd.DataFrame(
        [{"lot_id": "B_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )

    cfg_a = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_a.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_b = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_b.constraints.asset_bounds = {"STK10": (0.0, 0.0)}

    hh = HouseholdSpec(
        household_id="HH_TR4_R3",
        accounts=[
            AccountSpec(account_id="A", name="Account A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_a, tax_lots=lots_a, priority_order=1),
            AccountSpec(account_id="B", name="Account B", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_b, tax_lots=lots_b, priority_order=2),
        ],
        recent_trades=pd.DataFrame([
            {
                "lot_id": "REP",
                "ticker": "STK10",
                "side": "BUY",
                "trade_date": "2026-11-10",
                "shares": 40.0,
                "price": 102.0,
                "still_held": True,
                "account_id": "OUT_R",
                "account_type": "TAXABLE",
            }
        ]),
    )
    res_hh = solve_household(rd, hh)

    assert res_hh.audit_passed is True
    assert abs(res_hh.account_results["A"].tax_audit["disallowed_loss_usd"] - 1200.0) < 1e-3
    assert abs(res_hh.account_results["B"].tax_audit["disallowed_loss_usd"] - 0.0) < 1e-3
    assert abs(res_hh.household_kpis["total_disallowed_loss_usd"] - 1200.0) < 1e-3
    assert len(res_hh.basis_adjustments_df) == 1
    ba0 = res_hh.basis_adjustments_df.iloc[0]
    assert str(ba0["source_account_id"]) == "A"
    assert str(ba0["replacement_lot_id"]) == "REP"
    assert abs(float(ba0["matched_shares"]) - 40.0) < 1e-4
    assert abs(float(ba0["adjusted_cost_basis"]) - 132.0) < 1e-4


# ------------------------------------------------------------------
# G5 (TR-5, Probe R4 / statutory): Max tax liability caps max(ST_rate*net, LT_rate*net) and reports both
# ------------------------------------------------------------------
def test_tr5_max_tax_liability_pc_d24_bound_and_report_r4(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    rd.metadata.loc["STK11", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 28)]

    lots_r4 = pd.DataFrame(
        [
            {"lot_id": "L10_ST_LOSS", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 110.0, "acquired_date": "2026-05-01"},
            {"lot_id": "L11_LT_GAIN", "ticker": "STK11", "side": "LONG", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2024-01-10"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )

    # Case A: Exact Probe R4 (force both STK10 and STK11 to 0, auto_relax=False, max_tax_liability_usd=100)
    # Netted liability is $238 > $100 -> MUST be infeasible (never report compliant!)
    cfg_hard = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_hard.constraints.asset_bounds = {"STK10": (0.0, 0.0), "STK11": (0.0, 0.0)}
    cfg_hard.tax.max_tax_liability_usd = 100.0
    cfg_hard.constraints.auto_relax_on_infeasible = False
    with pytest.raises(RuntimeError):
        run_optimization(rd, cfg_hard, tax_lots=lots_r4)

    # Case B: Elastic relaxation enabled -> explicitly relaxed, constraints_report shows BOTH statutory bound ($408) and statutory netted ($238)
    cfg_el = OptimizationConfig.from_dict(cfg_hard.to_dict())
    cfg_el.constraints.auto_relax_on_infeasible = True
    res_el = run_optimization(rd, cfg_el, tax_lots=lots_r4)
    assert res_el.used_elastic_relaxation is True
    assert abs(res_el.tax_audit["net_tax_liability_usd"] - 238.0) < 1e-2
    cr = res_el.constraints_report.set_index("constraint")
    assert "Max Tax Liability (% NAV)" in cr.index
    assert "Max Tax Liability — Netted (% NAV)" in cr.index
    assert abs(float(cr.loc["Max Tax Liability (% NAV)", "realized"]) - 0.00408) < 1e-5
    assert float(cr.loc["Max Tax Liability (% NAV)", "violation"]) > 0.003
    assert abs(float(cr.loc["Max Tax Liability — Netted (% NAV)", "realized"]) - 0.00238) < 1e-5
    assert float(cr.loc["Max Tax Liability — Netted (% NAV)", "violation"]) > 0.001

    # Case C: STK10 forced out, STK11 free -> solver enforces statutory bound and keeps netted liability <= $100
    cfg_free = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_free.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_free.tax.max_tax_liability_usd = 100.0
    cfg_free.constraints.auto_relax_on_infeasible = False
    alpha = pd.Series(0.0, index=rd.tickers)
    alpha["STK11"] = -0.25
    res_free = run_optimization(rd, cfg_free, custom_alpha=alpha, tax_lots=lots_r4)
    assert res_free.used_elastic_relaxation is False
    assert res_free.tax_audit["net_tax_liability_usd"] <= 100.0 + 1e-3
    cr_f = res_free.constraints_report.set_index("constraint")
    assert float(cr_f.loc["Max Tax Liability (% NAV)", "realized"]) <= 0.001 + 1e-6
    assert float(cr_f.loc["Max Tax Liability — Netted (% NAV)", "realized"]) <= 0.001 + 1e-6


# ------------------------------------------------------------------
# G6 (TR-6): Short replacement formula zero floor removed in case table & manual
# ------------------------------------------------------------------
def test_tr6_short_replacement_docs_remove_zero_floor():
    ct_text = (DOCS_DIR / "TAX_RULE_CASE_TABLE.md").read_text(encoding="utf-8")
    spec_text = (DOCS_DIR / "MANUAL_AND_TECHNICAL_SPEC.md").read_text(encoding="utf-8")

    assert r"\max(0, \text{RepOpenPrice} - \text{LossPerShare})" not in ct_text
    assert "max(0, original_cost_basis - loss_per_share)" not in spec_text
    assert "wash_sale_adjusted=True" in ct_text
    assert "wash_sale_adjusted=True" in spec_text


# ------------------------------------------------------------------
# H1 (TS-1): Household deducts all sold shares of a split lot by parent_lot_id
# ------------------------------------------------------------------
def test_ts1_household_fully_sold_split_lot_leaves_zero_capacity(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 29)]

    lots_a = pd.DataFrame(
        [
            {"lot_id": "OLD_LT", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 150.0, "acquired_date": "2025-07-08"},
            {"lot_id": "REC_ST", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.85 / 9.0)
    )
    lots_b = pd.DataFrame(
        [{"lot_id": "B_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.10)
    )

    cfg_a = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_a.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_b = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg_b.constraints.asset_bounds = {"STK10": (0.0, 0.0)}

    hh = HouseholdSpec(
        household_id="HH_TS1",
        accounts=[
            AccountSpec(account_id="A", name="A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_a, tax_lots=lots_a, priority_order=1),
            AccountSpec(account_id="B", name="B", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_b, tax_lots=lots_b, priority_order=2),
        ],
    )
    res_hh = solve_household(rd, hh)

    assert res_hh.audit_passed is True
    assert abs(res_hh.account_results["A"].tax_audit["disallowed_loss_usd"] - 2500.0) < 1e-2
    assert abs(res_hh.account_results["B"].tax_audit["disallowed_loss_usd"] - 0.0) < 1e-6
    assert res_hh.account_results["B"].tax_audit["wash_sale_basis_adjustments"].empty
    assert abs(res_hh.account_results["B"].tax_audit["net_realized_gain_usd"] - (-2000.0)) < 1e-2


# ------------------------------------------------------------------
# H2 (TS-2): "Max Tax Liability — Netted (% NAV)" row matches final post-tranche ledger
# ------------------------------------------------------------------
def test_ts2_netted_constraint_row_matches_final_tranche_ledger(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 29)]

    lots_a = pd.DataFrame(
        [
            {"lot_id": "OLD_LT", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 150.0, "acquired_date": "2025-07-08"},
            {"lot_id": "REC_ST", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.85 / 9.0)
    )
    cfg = _no_cost_cfg(nav_usd=nav, max_weight=0.20)
    cfg.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg.tax.max_tax_liability_usd = 100.0

    res = run_optimization(rd, cfg, tax_lots=lots_a)
    assert abs(float(res.tax_audit["net_tax_liability_usd"]) - (-756.50)) < 1e-2

    cr = res.constraints_report.set_index("constraint")
    assert "Max Tax Liability — Netted (% NAV)" in cr.index
    netted_row_usd = float(cr.loc["Max Tax Liability — Netted (% NAV)", "realized"]) * nav
    assert abs(netted_row_usd - float(res.tax_audit["net_tax_liability_usd"])) < 1e-4
    assert abs(netted_row_usd - (-756.50)) < 1e-2


# ------------------------------------------------------------------
# H3 (TS-3): Direct-audit reconstruction uses parent's original rate on split tranches
# ------------------------------------------------------------------
def test_ts3_direct_audit_reconstruction_uses_parent_original_rate(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    lots_r2 = pd.DataFrame([
        {"lot_id": "OLD_LT", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 150.0, "acquired_date": "2025-07-08"},
        {"lot_id": "REC_ST", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
    ])
    book = prepare_tax_lot_book(lots_r2, rd, nav, tax_cfg)

    aud_direct = audit_tax_and_wash_sales(
        book, np.array([0.05, 0.10]), np.zeros(rd.n_assets), rd, nav, tax_cfg, partial_disallowance_meta=None
    )
    aud_eval = audit_tax_and_wash_sales(
        book,
        np.array([0.05, 0.10]),
        np.zeros(rd.n_assets),
        rd,
        nav,
        tax_cfg,
        partial_disallowance_meta={"evaluated_lot_obj_usd": {"OLD_LT": 595.0, "REC_ST": 204.0}},
    )

    for aud in (aud_direct, aud_eval):
        assert abs(aud["objective_tax_value_usd"] - 799.00) < 1e-6
        assert abs(aud["exact_tax_value_usd"] - 756.50) < 1e-6
        assert abs(aud["objective_vs_exact_gap_usd"] - 42.50) < 1e-6


# ------------------------------------------------------------------
# J1 (TT-1): Closure cleanup preserves LONG_SELL_1091E1 sale triggers for later accounts
# ------------------------------------------------------------------
def test_tt1_closure_cleanup_preserves_sale_trigger_for_later_account(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    lots_a = pd.DataFrame(_flat_filler_lots(rd, fillers, nav=nav, weight_each=1.0 / 11.0))
    lots_b = pd.DataFrame(
        [{"lot_id": "B_SHORT", "ticker": "STK10", "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-01"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=1.1 / 11.0)
    )
    recent_trades = pd.DataFrame(
        [
            {
                "lot_id": "LONG_SALE",
                "ticker": "STK10",
                "side": "SELL",
                "trade_date": "2026-11-10",
                "shares": 30.0,
                "price": 100.0,
                "still_held": False,
                "account_id": "A",
                "account_type": "TAXABLE",
            }
        ]
    )

    cfg_a = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
    cfg_a.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_b = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_SHORT)
    cfg_b.constraints.asset_bounds = {"STK10": (0.0, 0.0)}

    hh = HouseholdSpec(
        household_id="HH_TT1",
        accounts=[
            AccountSpec(account_id="A", name="A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_a, tax_lots=lots_a, priority_order=1),
            AccountSpec(account_id="B", name="B", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_b, tax_lots=lots_b, priority_order=2),
        ],
        recent_trades=recent_trades,
    )
    res_hh = solve_household(rd, hh)

    assert res_hh.audit_passed is True
    b_aud = res_hh.account_results["B"].tax_audit
    assert abs(float(b_aud["disallowed_loss_usd"]) - 600.0) < 1e-2
    assert abs(float(b_aud["net_realized_gain_usd"]) - (-1400.0)) < 1e-2
    assert abs(float(b_aud["net_tax_alpha_usd"]) - 571.20) < 1e-2
    assert b_aud["wash_sale_basis_adjustments"].empty

    st_def = b_aud["sale_trigger_deferred_losses"]
    assert len(st_def) == 1
    assert st_def[0]["source_lot_id"] == "B_SHORT"
    assert st_def[0]["trigger_trade_id"] == "LONG_SALE"
    assert abs(float(st_def[0]["shares_matched"]) - 30.0) < 1e-4
    assert abs(float(st_def[0]["deferred_loss_usd"]) - 600.0) < 1e-2
    assert st_def[0]["status"] == "RECOVERY_UNASSIGNED"


# ------------------------------------------------------------------
# J2 (TT-2): Consumed replacement shares (split, full, and re-imported) never re-enter matching
# ------------------------------------------------------------------
def test_tt2_propagated_adjusted_shares_excluded_from_matching(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    # Part A: Exact TT-2 probe (partial split of B_REC into B_REC__WSADJ_A + unused 50 sh B_REC)
    lots_a = pd.DataFrame(
        [{"lot_id": "A_LOSS", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 130.0, "acquired_date": "2026-11-15"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.95 / 11.0)
    )
    lots_b = pd.DataFrame(
        [
            {"lot_id": "B_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"},
            {"lot_id": "B_REC", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 50.0, "acquired_date": "2026-11-18"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.80 / 11.0)
    )

    cfg_a = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
    cfg_a.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
    cfg_b = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
    cfg_b.constraints.asset_bounds = {"STK10": (0.10, 0.10)}

    hh = HouseholdSpec(
        household_id="HH_TT2",
        accounts=[
            AccountSpec(account_id="A", name="A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_a, tax_lots=lots_a, priority_order=1),
            AccountSpec(account_id="B", name="B", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_b, tax_lots=lots_b, priority_order=2),
        ],
    )
    res_hh = solve_household(rd, hh)

    assert res_hh.audit_passed is True
    a_ba = res_hh.account_results["A"].tax_audit["wash_sale_basis_adjustments"]
    assert len(a_ba) == 1
    assert abs(float(a_ba.iloc[0]["adjusted_cost_basis"]) - 80.0) < 1e-4
    assert str(a_ba.iloc[0]["adjusted_acquired_date"]) == "2026-11-13"
    assert bool(a_ba.iloc[0]["consumed_as_replacement"]) is True

    b_aud = res_hh.account_results["B"].tax_audit
    assert abs(float(b_aud["disallowed_loss_usd"]) - 1000.0) < 1e-2
    assert abs(float(b_aud["net_realized_gain_usd"]) - (-1000.0)) < 1e-2
    assert abs(float(b_aud["net_tax_alpha_usd"]) - 408.0) < 1e-2

    b_ba = b_aud["wash_sale_basis_adjustments"]
    assert len(b_ba) == 1
    assert str(b_ba.iloc[0]["source_lot_id"]) == "B_OLD"
    assert str(b_ba.iloc[0]["replacement_lot_id"]) == "B_REC"
    assert abs(float(b_ba.iloc[0]["matched_shares"]) - 50.0) < 1e-4
    assert abs(float(b_ba.iloc[0]["original_cost_basis"]) - 50.0) < 1e-4
    assert abs(float(b_ba.iloc[0]["adjusted_cost_basis"]) - 70.0) < 1e-4
    # Previously matched 50 shares (B_REC__WSADJ_A at $80) must never be re-matched or further adjusted
    assert "B_REC__WSADJ_A" not in set(b_ba["replacement_lot_id"].astype(str))

    # Part B: Fully adjusted lot (50/50 sh consumed by A, tacked date still within 30d) must also be excluded in B
    lots_b_full = pd.DataFrame(
        [
            {"lot_id": "B_OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"},
            {"lot_id": "B_REC_FULL", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 50.0, "acquired_date": "2026-11-18"},
        ]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.85 / 11.0)
    )
    cfg_b_full = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
    cfg_b_full.constraints.asset_bounds = {"STK10": (0.05, 0.05)}
    hh_full = HouseholdSpec(
        household_id="HH_TT2_FULL",
        accounts=[
            AccountSpec(account_id="A", name="A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_a, tax_lots=lots_a, priority_order=1),
            AccountSpec(account_id="B", name="B", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_b_full, tax_lots=lots_b_full, priority_order=2),
        ],
    )
    res_full = solve_household(rd, hh_full)
    assert res_full.audit_passed is True
    assert abs(float(res_full.account_results["B"].tax_audit["disallowed_loss_usd"]) - 0.0) < 1e-6
    assert res_full.account_results["B"].tax_audit["wash_sale_basis_adjustments"].empty

    # Part C: Later single-account call re-importing a consumed_as_replacement=True lot excludes it from the pool
    reimport_lots = pd.DataFrame(
        [
            {"lot_id": "L_LOSS", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"},
            {
                "lot_id": "B_REC__WSADJ_A",
                "ticker": "STK10",
                "side": "LONG",
                "shares": 50.0,
                "cost_basis": 80.0,
                "acquired_date": "2026-11-13",
                "wash_sale_adjusted": True,
                "consumed_as_replacement": True,
            },
        ]
    )
    book_re = prepare_tax_lot_book(reimport_lots, rd, nav, TaxConfig(enabled=True))
    assert bool(book_re.lots_df.loc[book_re.lots_df["lot_id"] == "B_REC__WSADJ_A", "consumed_as_replacement"].iloc[0]) is True
    assert len(book_re.prior_long_replacements) == 0


# ------------------------------------------------------------------
# K1 (TU-1): History and extra replacements capped by unconsumed shares in the account's ledger
# ------------------------------------------------------------------
def test_tu1_history_and_extras_capped_by_ledger_unconsumed_shares(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    def _lot(lid, shares, basis, acquired, **extra):
        return {"lot_id": lid, "ticker": "STK10", "side": "LONG", "shares": shares, "cost_basis": basis, "acquired_date": acquired, **extra}

    def _acc(aid, rows, target):
        cfg = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        cfg.constraints.asset_bounds = {"STK10": (target, target)}
        return AccountSpec(
            account_id=aid,
            name=aid,
            account_type=AccountType.TAXABLE,
            nav_usd=nav,
            config=cfg,
            tax_lots=pd.DataFrame(rows),
            priority_order=1 if aid == "A" else 2,
        )

    # Part A: Exact TU-1 household probe (fully consumed USED in B + original BUY in history)
    used_full = _lot("USED", 50.0, 80.0, "2026-11-13", wash_sale_adjusted=True, consumed_as_replacement=True)
    orig_buy_50 = pd.DataFrame(
        [
            {
                "lot_id": "USED",
                "ticker": "STK10",
                "side": "BUY",
                "shares": 50.0,
                "price": 50.0,
                "trade_date": "2026-11-18",
                "still_held": True,
                "account_id": "B",
                "account_type": "TAXABLE",
            }
        ]
    )
    for label, hist in (("LEDGER_ONLY", None), ("ORIGINAL_BUY", orig_buy_50)):
        hh = HouseholdSpec(
            household_id=f"HH_TU1_{label}",
            accounts=[
                _acc("A", [_lot("OLD", 100.0, 130.0, "2026-05-01")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0), 0.0),
                _acc("B", [used_full] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.95 / 11.0), 0.05),
            ],
            recent_trades=hist,
        )
        res = solve_household(rd, hh)
        assert res.audit_passed is True
        a_aud = res.account_results["A"].tax_audit
        assert abs(float(a_aud["disallowed_loss_usd"]) - 0.0) < 1e-6
        assert abs(float(a_aud["net_realized_gain_usd"]) - (-3000.0)) < 1e-2
        assert abs(float(a_aud["net_tax_alpha_usd"]) - 1224.0) < 1e-2
        assert a_aud["wash_sale_basis_adjustments"].empty

    # Part B: K1 partial case (B holds 60 unflagged USED + 40 flagged USED__WSADJ_A; history has 100-share BUY)
    orig_buy_100 = pd.DataFrame(
        [
            {
                "lot_id": "USED",
                "ticker": "STK10",
                "side": "BUY",
                "shares": 100.0,
                "price": 50.0,
                "trade_date": "2026-11-18",
                "still_held": True,
                "account_id": "B",
                "account_type": "TAXABLE",
            }
        ]
    )
    hh_partial = HouseholdSpec(
        household_id="HH_TU1_PARTIAL",
        accounts=[
            _acc("A", [_lot("OLD", 100.0, 130.0, "2026-05-01")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0), 0.0),
            _acc(
                "B",
                [
                    _lot("USED", 60.0, 50.0, "2026-11-18"),
                    _lot("USED__WSADJ_A", 40.0, 80.0, "2026-11-13", wash_sale_adjusted=True, consumed_as_replacement=True),
                ]
                + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0),
                0.10,
            ),
        ],
        recent_trades=orig_buy_100,
    )
    res_p = solve_household(rd, hh_partial)
    assert res_p.audit_passed is True
    a_aud_p = res_p.account_results["A"].tax_audit
    assert abs(float(a_aud_p["disallowed_loss_usd"]) - 1800.0) < 1e-2
    assert abs(float(a_aud_p["net_realized_gain_usd"]) - (-1200.0)) < 1e-2
    assert abs(float(a_aud_p["net_tax_alpha_usd"]) - 489.60) < 1e-2
    a_ba_p = a_aud_p["wash_sale_basis_adjustments"]
    assert len(a_ba_p) == 1
    assert str(a_ba_p.iloc[0]["replacement_lot_id"]) == "USED"
    assert abs(float(a_ba_p.iloc[0]["matched_shares"]) - 60.0) < 1e-4

    # Part C: Direct prepare_tax_lot_book() / resolve_prior_window_replacements() cap on current-account extras
    ws_id = str(rd.wash_sale_group_id[rd.ticker_to_idx["STK10"]])
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)
    extra_full = ReplacementLot(
        lot_id="USED", ticker="STK10", wash_sale_group_id=ws_id, side="LONG",
        acquired_date=date(2026, 11, 18), shares=50.0, cost_basis=50.0, account_id="B",
    )
    book_zero = prepare_tax_lot_book(
        pd.DataFrame([_lot("OLD", 100.0, 130.0, "2026-05-01"), used_full]),
        rd, nav, tax_cfg, account_id="B", extra_replacements=[extra_full],
    )
    assert len(book_zero.prior_long_replacements) == 0

    extra_100 = ReplacementLot(
        lot_id="USED", ticker="STK10", wash_sale_group_id=ws_id, side="LONG",
        acquired_date=date(2026, 11, 18), shares=100.0, cost_basis=50.0, account_id="B",
    )
    book_cap = prepare_tax_lot_book(
        pd.DataFrame(
            [
                _lot("USED", 60.0, 50.0, "2026-11-18"),
                _lot("USED__WSADJ_A", 40.0, 80.0, "2026-11-13", wash_sale_adjusted=True, consumed_as_replacement=True),
            ]
        ),
        rd, nav, tax_cfg, account_id="B", extra_replacements=[extra_100],
    )
    assert len(book_cap.prior_long_replacements) == 1
    assert abs(float(book_cap.prior_long_replacements[0].shares) - 60.0) < 1e-6


# ------------------------------------------------------------------
# K2 (TU-2): Ordinary SELL / LONG_SELL §1091(e)(1) triggers preserved regardless of acquisition flags
# ------------------------------------------------------------------
def test_tu2_flagged_ordinary_sale_trigger_preserved(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    zero = np.zeros(rd.n_assets)
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    short_lots = pd.DataFrame(
        [{"lot_id": "SH_P4", "ticker": "STK10", "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-01"}]
    )
    for flags in ({}, {"wash_sale_adjusted": True}, {"consumed_as_replacement": True}):
        sell_rt = pd.DataFrame(
            [
                {
                    "lot_id": "LONG_SALE",
                    "ticker": "STK10",
                    "side": "SELL",
                    "shares": 30.0,
                    "price": 100.0,
                    "trade_date": "2026-11-10",
                    "still_held": False,
                    **flags,
                }
            ]
        )
        book = prepare_tax_lot_book(short_lots, rd, nav, tax_cfg, recent_trades=sell_rt)
        aud = audit_tax_and_wash_sales(book, None, zero, rd, nav, tax_cfg, c_lot=np.array([0.1]), sh_new_ticker=zero)
        assert abs(float(aud["disallowed_loss_usd"]) - 600.0) < 1e-6
        assert abs(float(aud["net_tax_alpha_usd"]) - 571.20) < 1e-6
        assert aud["wash_sale_basis_adjustments"].empty
        assert len(aud["sale_trigger_deferred_losses"]) == 1
        assert aud["sale_trigger_deferred_losses"][0]["status"] == "RECOVERY_UNASSIGNED"
        assert abs(float(aud["sale_trigger_deferred_losses"][0]["deferred_loss_usd"]) - 600.0) < 1e-6


# ------------------------------------------------------------------
# K3 (TU-3): Numeric CSV consumption & wash-adjusted flags (float 1.0 / '1.0') parsed as True
# ------------------------------------------------------------------
def test_tu3_numeric_csv_consumption_flags_parsed_as_true(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    zero = np.zeros(rd.n_assets)
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    base_rows = [
        {"lot_id": "OLD", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"},
        {"lot_id": "RP_USED", "ticker": "STK10", "side": "LONG", "shares": 40.0, "cost_basis": 110.0, "acquired_date": "2026-11-13"},
    ]
    for token in ("1", "1.0", "True"):
        df = pd.DataFrame(base_rows)
        df["consumed_as_replacement"] = ["", token]
        book = prepare_tax_lot_book(df.to_csv(index=False).encode("utf-8"), rd, nav, tax_cfg)
        flags_map = dict(zip(book.lots_df["lot_id"], book.lots_df["consumed_as_replacement"]))
        assert bool(flags_map["OLD"]) is False
        assert bool(flags_map["RP_USED"]) is True
        assert len(book.prior_long_replacements) == 0
        aud = audit_tax_and_wash_sales(book, np.array([0.1, 0.0]), zero, rd, nav, tax_cfg)
        assert abs(float(aud["disallowed_loss_usd"]) - 0.0) < 1e-6

    # Zero / blank remain False; numeric 1.0 on wash_sale_adjusted is also True
    df_zero = pd.DataFrame(base_rows)
    df_zero["consumed_as_replacement"] = ["", "0"]
    df_zero["wash_sale_adjusted"] = ["", "0.0"]
    book_zero = prepare_tax_lot_book(df_zero.to_csv(index=False).encode("utf-8"), rd, nav, tax_cfg)
    assert all(not bool(v) for v in book_zero.lots_df["consumed_as_replacement"])
    assert len(book_zero.prior_long_replacements) == 1

    df_ws = pd.DataFrame(base_rows)
    df_ws["wash_sale_adjusted"] = ["", "1"]
    book_ws = prepare_tax_lot_book(df_ws.to_csv(index=False).encode("utf-8"), rd, nav, tax_cfg)
    ws_map = dict(zip(book_ws.lots_df["lot_id"], book_ws.lots_df["wash_sale_adjusted"]))
    assert bool(ws_map["OLD"]) is False
    assert bool(ws_map["RP_USED"]) is True


# ------------------------------------------------------------------
# L1 (TV-1): Household cap uses one running remainder per (account_id, base lot_id) acquisition
# ------------------------------------------------------------------
def test_tv1_household_running_remainder_per_acquisition(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    def _lot(lid, shares, basis, acquired, **flags):
        return {"lot_id": lid, "ticker": "STK10", "side": "LONG", "shares": shares, "cost_basis": basis, "acquired_date": acquired, **flags}

    def _acc(aid, rows, target, order):
        cfg = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        cfg.constraints.asset_bounds = {"STK10": (target, target)}
        return AccountSpec(
            account_id=aid,
            name=aid,
            account_type=AccountType.TAXABLE,
            nav_usd=nav,
            config=cfg,
            tax_lots=pd.DataFrame(rows),
            priority_order=order,
        )

    def _buy(lid, shares):
        return {
            "lot_id": lid,
            "ticker": "STK10",
            "side": "BUY",
            "shares": shares,
            "price": 50.0,
            "trade_date": "2026-11-18",
            "still_held": True,
            "account_id": "B",
            "account_type": "TAXABLE",
        }

    old_rows = [_lot("OLD", 100.0, 130.0, "2026-05-01")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0)
    b_rows = [
        _lot("USED", 60.0, 50.0, "2026-11-18"),
        _lot("USED__WSADJ_A", 40.0, 80.0, "2026-11-13", wash_sale_adjusted=True, consumed_as_replacement=True),
    ] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0)

    # Compare one-record control vs two-record split history (both orders)
    for label, hist in (
        ("TV1_ONE", [_buy("USED", 100.0)]),
        ("TV1_SPLIT", [_buy("USED", 60.0), _buy("USED__WSADJ_A", 40.0)]),
        ("TV1_SPLIT_REV", [_buy("USED__WSADJ_A", 40.0), _buy("USED", 60.0)]),
    ):
        hh = HouseholdSpec(
            household_id=label,
            accounts=[_acc("A", old_rows, 0.0, 1), _acc("B", b_rows, 0.10, 2)],
            recent_trades=pd.DataFrame(hist),
        )
        res = solve_household(rd, hh)
        assert res.audit_passed is True
        a_aud = res.account_results["A"].tax_audit
        assert abs(float(a_aud["disallowed_loss_usd"]) - 1800.0) < 1e-2
        assert abs(float(a_aud["net_realized_gain_usd"]) - (-1200.0)) < 1e-2
        assert abs(float(a_aud["net_tax_alpha_usd"]) - 489.60) < 1e-2
        a_ba = a_aud["wash_sale_basis_adjustments"]
        assert abs(float(a_ba["matched_shares"].sum()) - 60.0) < 1e-4


# ------------------------------------------------------------------
# L2 (TV-2): Distinct accounts sharing local lot_id stay separate through pool, matching, and propagation
# ------------------------------------------------------------------
def test_tv2_same_lot_id_across_accounts_kept_distinct(synthetic_risk_data, monkeypatch):
    import portfolio_optimizer.household as hm

    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    def _lot(lid, shares, basis, acquired, **flags):
        return {"lot_id": lid, "ticker": "STK10", "side": "LONG", "shares": shares, "cost_basis": basis, "acquired_date": acquired, **flags}

    def _acc(aid, rows, target, order):
        cfg = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        cfg.constraints.asset_bounds = {"STK10": (target, target)}
        return AccountSpec(
            account_id=aid,
            name=aid,
            account_type=AccountType.TAXABLE,
            nav_usd=nav,
            config=cfg,
            tax_lots=pd.DataFrame(rows),
            priority_order=order,
        )

    old_rows = [_lot("OLD", 100.0, 130.0, "2026-05-01")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0)
    orig_run_opt = hm.run_optimization

    for same_id in (True, False):
        bid, cid = ("REC", "REC") if same_id else ("REC_B", "REC_C")
        snapshots: dict[str, dict] = {}

        def _capture(*args, **kw):
            snapshots[kw["account_id"]] = {
                "pool": [(r.account_id, r.lot_id, float(r.shares)) for r in kw["extra_replacements"] if r.ticker == "STK10"],
                "lots": kw["tax_lots"].query("ticker == 'STK10'").to_dict("records"),
            }
            return orig_run_opt(*args, **kw)

        monkeypatch.setattr(hm, "run_optimization", _capture)
        hh = HouseholdSpec(
            household_id="TV2_SAME" if same_id else "TV2_UNIQUE",
            accounts=[
                _acc("A", old_rows, 0.0, 1),
                _acc("B", [_lot(bid, 40.0, 102.0, "2026-11-10")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.96 / 11.0), 0.04, 2),
                _acc("C", [_lot(cid, 40.0, 104.0, "2026-11-11")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.96 / 11.0), 0.04, 3),
            ],
        )
        res = solve_household(rd, hh)
        assert res.audit_passed is True

        # A receives 80 replacement shares across B and C
        assert snapshots["A"]["pool"] == [("B", bid, 40.0), ("C", cid, 40.0)]
        a_aud = res.account_results["A"].tax_audit
        assert abs(float(a_aud["disallowed_loss_usd"]) - 2400.0) < 1e-2
        assert abs(float(a_aud["net_realized_gain_usd"]) - (-600.0)) < 1e-2
        assert abs(float(a_aud["net_tax_alpha_usd"]) - 244.80) < 1e-2

        a_ba = a_aud["wash_sale_basis_adjustments"].sort_values("replacement_account_id").reset_index(drop=True)
        assert len(a_ba) == 2
        assert list(a_ba["replacement_account_id"]) == ["B", "C"]
        assert list(a_ba["replacement_lot_id"]) == [bid, cid]
        assert abs(float(a_ba.loc[0, "matched_shares"]) - 40.0) < 1e-4
        assert abs(float(a_ba.loc[1, "matched_shares"]) - 40.0) < 1e-4
        assert abs(float(a_ba.loc[0, "adjusted_cost_basis"]) - 132.0) < 1e-4
        assert abs(float(a_ba.loc[1, "adjusted_cost_basis"]) - 134.0) < 1e-4
        assert str(a_ba.loc[0, "adjusted_acquired_date"]) == "2026-04-21"
        assert str(a_ba.loc[1, "adjusted_acquired_date"]) == "2026-04-22"

        # Downstream accounts each receive ONLY their own basis/date adjustment
        assert len(snapshots["B"]["lots"]) == 1
        assert abs(float(snapshots["B"]["lots"][0]["cost_basis"]) - 132.0) < 1e-4
        assert str(snapshots["B"]["lots"][0]["acquired_date"]) == "2026-04-21"
        assert bool(snapshots["B"]["lots"][0]["consumed_as_replacement"]) is True

        assert len(snapshots["C"]["lots"]) == 1
        assert abs(float(snapshots["C"]["lots"][0]["cost_basis"]) - 134.0) < 1e-4
        assert str(snapshots["C"]["lots"][0]["acquired_date"]) == "2026-04-22"
        assert bool(snapshots["C"]["lots"][0]["consumed_as_replacement"]) is True


# ------------------------------------------------------------------
# M1 (TW-1, statutory item 1, A-9): Strict account_id validation & single-account default
# ------------------------------------------------------------------
def test_tw1_account_id_validation_and_single_account_default(synthetic_risk_data, monkeypatch):
    import portfolio_optimizer.household as hm
    from portfolio_optimizer.data_loader import parse_recent_trades_csv

    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    source_lots = pd.DataFrame(
        [{"lot_id": "REC", "ticker": "STK10", "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-11-10"}]
        + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0)
    )
    cfg = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
    cfg.constraints.asset_bounds = {"STK10": (0.0, 0.0)}

    # 1. Column absent in single-account run -> belongs to run's account (0 disallowed, -$3,000 allowed)
    rec_absent = pd.DataFrame(
        [{"lot_id": "REC", "ticker": "STK10", "side": "BUY", "shares": 100.0, "price": 130.0, "trade_date": "2026-11-10", "still_held": True}]
    )
    res_absent = run_optimization(rd, cfg, tax_lots=source_lots, recent_trades=rec_absent, account_id="LOCAL")
    assert res_absent.tax_audit["audit_passed"] is True
    assert abs(float(res_absent.tax_audit["disallowed_loss_usd"]) - 0.0) < 1e-6
    assert abs(float(res_absent.tax_audit["net_realized_gain_usd"]) - (-3000.0)) < 1e-2

    # Same via CSV bytes passed through parse_recent_trades_csv() (must NOT fill absent column with "DEFAULT")
    rt_csv_absent, _ = parse_recent_trades_csv(rec_absent.to_csv(index=False).encode("utf-8"))
    assert "account_id" not in rt_csv_absent.columns
    res_csv_absent = run_optimization(rd, cfg, tax_lots=source_lots, recent_trades=rt_csv_absent, account_id="LOCAL")
    assert abs(float(res_csv_absent.tax_audit["disallowed_loss_usd"]) - 0.0) < 1e-6
    assert abs(float(res_csv_absent.tax_audit["net_realized_gain_usd"]) - (-3000.0)) < 1e-2

    # 2. Explicit matching run account ("LOCAL") -> same ($0 disallowed, -$3,000 allowed)
    rec_explicit = rec_absent.copy()
    rec_explicit["account_id"] = "LOCAL"
    res_explicit = run_optimization(rd, cfg, tax_lots=source_lots, recent_trades=rec_explicit, account_id="LOCAL")
    assert abs(float(res_explicit.tax_audit["disallowed_loss_usd"]) - 0.0) < 1e-6
    assert abs(float(res_explicit.tax_audit["net_realized_gain_usd"]) - (-3000.0)) < 1e-2

    # 3. Present column with NaN, None, "" -> raises ValueError (DataFrame AND CSV bytes via parse_recent_trades_csv)
    for bad_val in (np.nan, None, "", "   "):
        rec_bad = rec_absent.copy()
        rec_bad["account_id"] = [bad_val]
        with pytest.raises(ValueError, match="REC.*STK10.*2026-11-10"):
            run_optimization(rd, cfg, tax_lots=source_lots, recent_trades=rec_bad, account_id="LOCAL")

        rt_csv_bad, _ = parse_recent_trades_csv(rec_bad.to_csv(index=False).encode("utf-8"))
        with pytest.raises(ValueError, match="REC.*STK10.*2026-11-10"):
            run_optimization(rd, cfg, tax_lots=source_lots, recent_trades=rt_csv_bad, account_id="LOCAL")

    # Present-but-blank account_id on tax_lots and recent_loss_sales also raises ValueError
    bad_lots = source_lots.copy()
    bad_lots["account_id"] = ["LOCAL"] * len(bad_lots)
    bad_lots.loc[0, "account_id"] = ""
    with pytest.raises(ValueError, match="REC.*STK10.*2026-11-10"):
        prepare_tax_lot_book(bad_lots, rd, nav, TaxConfig(enabled=True), account_id="LOCAL")

    bad_rls = pd.DataFrame([{"ticker": "STK10", "sale_date": "2026-11-10", "account_id": np.nan}])
    with pytest.raises(ValueError, match="STK10.*2026-11-10"):
        prepare_tax_lot_book(source_lots, rd, nav, TaxConfig(enabled=True), recent_loss_sales=bad_rls, account_id="LOCAL")

    # 4. Household recent_trades with empty account_id raises BEFORE any account is solved
    solve_calls: list[str] = []

    def _spy(*args, **kw):
        solve_calls.append(kw.get("account_id", ""))
        raise AssertionError("solve_household must reject blank account_id before solving any account")

    monkeypatch.setattr(hm, "run_optimization", _spy)
    hh_bad = HouseholdSpec(
        household_id="HH_TW1_BAD",
        accounts=[
            AccountSpec(account_id="A", name="A", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg, tax_lots=source_lots, priority_order=1),
        ],
        recent_trades=pd.DataFrame(
            [{"lot_id": "REC", "ticker": "STK10", "side": "BUY", "shares": 100.0, "price": 130.0, "trade_date": "2026-11-10", "still_held": True, "account_id": ""}]
        ),
    )
    with pytest.raises(ValueError, match="REC.*STK10.*2026-11-10"):
        hm.solve_household(rd, hh_bad)
    assert solve_calls == []


# ------------------------------------------------------------------
# M2 (TW-2): Solver capacity map keyed by (account_id, lot_id) enforces hard caps identically
# ------------------------------------------------------------------
def test_tw2_solver_capacity_keyed_by_account_and_lot_id(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc[["STK10", "STK11"], "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    def _lot(lid, shares, basis, acquired, ticker="STK10"):
        return {"lot_id": lid, "ticker": ticker, "side": "LONG", "shares": shares, "cost_basis": basis, "acquired_date": acquired}

    def _cfg(bounds, caps=False):
        c = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        c.constraints.asset_bounds = bounds
        if caps:
            c.tax.max_net_realized_gain_usd = 0.0
            c.tax.max_tax_liability_usd = 0.0
            c.constraints.auto_relax_on_infeasible = False
        return c

    rows_a = [
        _lot("OLD", 100.0, 130.0, "2026-05-01", "STK10"),
        _lot("GAIN", 50.0, 80.0, "2026-05-01", "STK11"),
    ] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.85 / 11.0)

    def _make_hh(same_id: bool, caps: bool) -> HouseholdSpec:
        rows_b = [_lot("REC" if same_id else "REC_B", 60.0, 102.0, "2026-11-10")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.94 / 11.0)
        rows_c = [_lot("REC" if same_id else "REC_C", 20.0, 104.0, "2026-11-11")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.98 / 11.0)
        return HouseholdSpec(
            household_id=f"HH_TW2_{same_id}_{caps}",
            accounts=[
                AccountSpec("A", "A", AccountType.TAXABLE, nav, _cfg({"STK10": (0.0, 0.0), "STK11": (0.0, 0.0)}, caps=caps), tax_lots=pd.DataFrame(rows_a), priority_order=1),
                AccountSpec("B", "B", AccountType.TAXABLE, nav, _cfg({"STK10": (0.06, 0.06)}), tax_lots=pd.DataFrame(rows_b), priority_order=2),
                AccountSpec("C", "C", AccountType.TAXABLE, nav, _cfg({"STK10": (0.02, 0.02)}), tax_lots=pd.DataFrame(rows_c), priority_order=3),
            ],
        )

    # 1. With hard zero gain/tax caps: BOTH same-ID and unique-ID runs must be infeasible
    for same_id in (True, False):
        with pytest.raises(RuntimeError, match="infeasible"):
            solve_household(rd, _make_hh(same_id=same_id, caps=True))

    # 2. Without the two caps: same-ID and unique-ID runs give identical A results (80 rep shares, +$400 gain, $163.20 tax)
    results = {}
    for same_id in (True, False):
        res = solve_household(rd, _make_hh(same_id=same_id, caps=False))
        assert res.audit_passed is True
        a_aud = res.account_results["A"].tax_audit
        assert abs(float(a_aud["disallowed_loss_usd"]) - 2400.0) < 1e-2
        assert abs(float(a_aud["net_realized_gain_usd"]) - 400.0) < 1e-2
        assert abs(float(a_aud["net_tax_liability_usd"]) - 163.20) < 1e-2
        assert abs(float(a_aud["objective_vs_exact_gap_usd"])) < 1e-2
        assert abs(float(a_aud["wash_sale_basis_adjustments"]["matched_shares"].sum()) - 80.0) < 1e-4
        results[same_id] = a_aud

    assert abs(float(results[True]["net_realized_gain_usd"]) - float(results[False]["net_realized_gain_usd"])) < 1e-4
    assert abs(float(results[True]["net_tax_liability_usd"]) - float(results[False]["net_tax_liability_usd"])) < 1e-4


# ------------------------------------------------------------------
# P1: Mandatory lot_id on tax lots & id-less BUY collision check
# ------------------------------------------------------------------
def test_lot_id_required_on_lots_and_idless_buy_collision(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # Blank lot_id raises ValueError naming ticker and acquired date
    lots_blank = pd.DataFrame([{"lot_id": "", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"}])
    with pytest.raises(ValueError, match="STK10.*2026-05-01"):
        prepare_tax_lot_book(lots_blank, rd, nav, tax_cfg)

    # Missing lot_id column also raises ValueError naming ticker and acquired date
    lots_no_col = pd.DataFrame([{"ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 120.0, "acquired_date": "2026-05-01"}])
    with pytest.raises(ValueError, match="STK10.*2026-05-01"):
        prepare_tax_lot_book(lots_no_col, rd, nav, tax_cfg)

    # ID-less BUY with same account, ticker, side, and date as a held lot raises ValueError
    held_lots = pd.DataFrame([{"lot_id": "HELD_1", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 100.0, "acquired_date": "2026-11-10"}])
    idless_same = pd.DataFrame([{"ticker": "STK10", "side": "BUY", "trade_date": "2026-11-10", "shares": 50.0, "price": 100.0, "still_held": True}])
    with pytest.raises(ValueError, match="HELD_1.*lot_id"):
        prepare_tax_lot_book(held_lots, rd, nav, tax_cfg, recent_trades=idless_same, account_id="A")

    # Household id-less BUY matching a held lot also raises ValueError
    fillers = [f"STK{k}" for k in range(20, 31)]
    cfg = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
    hh_idless = HouseholdSpec(
        household_id="HH_P1_IDLESS",
        accounts=[
            AccountSpec("A", "A", AccountType.TAXABLE, nav, cfg, tax_lots=pd.concat([held_lots, pd.DataFrame(_flat_filler_lots(rd, fillers, nav=nav, weight_each=0.95 / 11.0))], ignore_index=True)),
        ],
        recent_trades=pd.DataFrame([{"account_id": "A", "ticker": "STK10", "side": "BUY", "trade_date": "2026-11-10", "shares": 50.0, "price": 100.0, "still_held": True}]),
    )
    with pytest.raises(ValueError, match="HELD_1.*lot_id"):
        solve_household(rd, hh_idless)


# ------------------------------------------------------------------
# P2: One purchase, one row — ledger stands over conflicting history BUY
# ------------------------------------------------------------------
def test_ledger_stands_for_purchase_over_history(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    def _lot(lid, shares, basis, acquired, **flags):
        return {"lot_id": lid, "ticker": "STK10", "side": "LONG", "shares": shares, "cost_basis": basis, "acquired_date": acquired, **flags}

    def _acc(aid, rows, target, order):
        c = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        c.constraints.asset_bounds = {"STK10": (target, target)}
        return AccountSpec(aid, aid, AccountType.TAXABLE, nav, c, tax_lots=pd.DataFrame(rows), priority_order=order)

    old_rows = [_lot("OLD", 100.0, 130.0, "2026-05-01")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0)
    b_rows = [
        _lot("USED", 60.0, 50.0, "2026-11-18"),
        _lot("USED__WSADJ_A", 40.0, 80.0, "2026-11-13", wash_sale_adjusted=True, consumed_as_replacement=True),
    ] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.90 / 11.0)

    # Control: NO history
    res_no_hist = solve_household(rd, HouseholdSpec("P2_NO_HIST", accounts=[_acc("A", old_rows, 0.0, 1), _acc("B", b_rows, 0.10, 2)]))
    a_ctrl = res_no_hist.account_results["A"].tax_audit
    ba_ctrl = a_ctrl["wash_sale_basis_adjustments"].iloc[0]

    # Conflicting history BUY with the held lot's id but a different price ($40) and different date (2026-11-12)
    conflicting_hist = pd.DataFrame(
        [
            {
                "lot_id": "USED",
                "ticker": "STK10",
                "side": "BUY",
                "shares": 100.0,
                "price": 40.0,
                "trade_date": "2026-11-12",
                "still_held": True,
                "account_id": "B",
                "account_type": "TAXABLE",
            }
        ]
    )
    res_hist = solve_household(
        rd,
        HouseholdSpec("P2_CONFLICT_HIST", accounts=[_acc("A", old_rows, 0.0, 1), _acc("B", b_rows, 0.10, 2)], recent_trades=conflicting_hist),
    )
    assert res_hist.audit_passed is True
    a_hist = res_hist.account_results["A"].tax_audit
    ba_hist = a_hist["wash_sale_basis_adjustments"].iloc[0]

    assert abs(float(a_hist["disallowed_loss_usd"]) - float(a_ctrl["disallowed_loss_usd"])) < 1e-4
    assert abs(float(a_hist["disallowed_loss_usd"]) - 1800.0) < 1e-2
    assert abs(float(a_hist["net_realized_gain_usd"]) - float(a_ctrl["net_realized_gain_usd"])) < 1e-4
    assert abs(float(ba_hist["original_cost_basis"]) - 50.0) < 1e-6
    assert abs(float(ba_hist["adjusted_cost_basis"]) - float(ba_ctrl["adjusted_cost_basis"])) < 1e-4
    assert str(ba_hist["original_acquired_date"]) == "2026-11-18"
    assert str(ba_hist["adjusted_acquired_date"]) == str(ba_ctrl["adjusted_acquired_date"])


# ------------------------------------------------------------------
# P4: Same-day replacement ordering by acquired_time / trade_time
# ------------------------------------------------------------------
def test_same_day_replacement_order_by_timestamp(synthetic_risk_data):
    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    fillers = [f"STK{k}" for k in range(20, 31)]

    def _lot(lid, shares, basis, acquired, acq_time=None):
        d = {"lot_id": lid, "ticker": "STK10", "side": "LONG", "shares": shares, "cost_basis": basis, "acquired_date": acquired}
        if acq_time is not None:
            d["acquired_time"] = acq_time
        return d

    def _make_hh(loss_shares: float, b_time=None, c_time=None) -> HouseholdSpec:
        ca = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        ca.constraints.asset_bounds = {"STK10": (0.0, 0.0)}
        cb = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        cb.constraints.asset_bounds = {"STK10": (0.03, 0.03)}
        cc = _no_cost_cfg(nav_usd=nav, book_type=BookType.LONG_ONLY)
        cc.constraints.asset_bounds = {"STK10": (0.03, 0.03)}

        rows_a = [_lot("A_LOSS", loss_shares, 130.0, "2026-05-01")] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=(1.0 - loss_shares * 100.0 / nav) / 11.0)
        rows_b = [_lot("B_REP", 30.0, 102.0, "2026-11-10", b_time)] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.97 / 11.0)
        rows_c = [_lot("C_REP", 30.0, 104.0, "2026-11-10", c_time)] + _flat_filler_lots(rd, fillers, nav=nav, weight_each=0.97 / 11.0)
        return HouseholdSpec(
            household_id=f"HH_P4_{loss_shares}_{b_time}_{c_time}",
            accounts=[
                AccountSpec("A", "A", AccountType.TAXABLE, nav, ca, tax_lots=pd.DataFrame(rows_a), priority_order=1),
                AccountSpec("B", "B", AccountType.TAXABLE, nav, cb, tax_lots=pd.DataFrame(rows_b), priority_order=2),
                AccountSpec("C", "C", AccountType.IRA, nav, cc, tax_lots=pd.DataFrame(rows_c), priority_order=3),
            ],
        )

    # 1. 40-share loss with two 30-share same-date replacements and NO times -> raises ValueError naming loss lot and replacements
    with pytest.raises(ValueError, match="A_LOSS.*B_REP.*C_REP"):
        solve_household(rd, _make_hh(loss_shares=40.0, b_time=None, c_time=None))

    # 2. With times: B earlier (09:30) than C (10:15) -> B used first (30 sh taxable), then C (10 sh IRA)
    res_b_first = solve_household(rd, _make_hh(loss_shares=40.0, b_time="09:30", c_time="10:15"))
    ba_bf = res_b_first.account_results["A"].tax_audit["wash_sale_basis_adjustments"].set_index("replacement_account_id")
    assert abs(float(ba_bf.loc["B", "matched_shares"]) - 30.0) < 1e-4
    assert bool(ba_bf.loc["B", "permanent_disallowance"]) is False
    assert abs(float(ba_bf.loc["C", "matched_shares"]) - 10.0) < 1e-4
    assert bool(ba_bf.loc["C", "permanent_disallowance"]) is True

    # 3. With reversed times: C earlier (09:30:00) than B (10:15:00) -> C used first (30 sh IRA), then B (10 sh taxable)
    res_c_first = solve_household(rd, _make_hh(loss_shares=40.0, b_time="10:15:00", c_time="09:30:00"))
    ba_cf = res_c_first.account_results["A"].tax_audit["wash_sale_basis_adjustments"].set_index("replacement_account_id")
    assert abs(float(ba_cf.loc["C", "matched_shares"]) - 30.0) < 1e-4
    assert bool(ba_cf.loc["C", "permanent_disallowance"]) is True
    assert abs(float(ba_cf.loc["B", "matched_shares"]) - 10.0) < 1e-4
    assert bool(ba_cf.loc["B", "permanent_disallowance"]) is False

    # 4. 60-share loss uses BOTH replacements fully with NO times -> NO error
    res_full = solve_household(rd, _make_hh(loss_shares=60.0, b_time=None, c_time=None))
    ba_full = res_full.account_results["A"].tax_audit["wash_sale_basis_adjustments"].set_index("replacement_account_id")
    assert abs(float(ba_full.loc["B", "matched_shares"]) - 30.0) < 1e-4
    assert abs(float(ba_full.loc["C", "matched_shares"]) - 30.0) < 1e-4


# ------------------------------------------------------------------
# P5: Unified strict Boolean parser across loaders
# ------------------------------------------------------------------
def test_unified_boolean_flag_reader(synthetic_risk_data):
    from portfolio_optimizer.data_loader import parse_locate_csv, parse_recent_trades_csv

    rd = synthetic_risk_data
    rd.metadata.loc["STK10", "last_close"] = 100.0
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # 1. CSV still_held of 1 with a blank elsewhere -> 1 reads True, blank reads False
    rt_csv = (
        "ticker,trade_date,side,shares,price,lot_id,still_held\n"
        "STK10,2026-11-10,BUY,40,100,R1,1\n"
        "STK11,2026-11-10,BUY,20,100,R2,\n"
    ).encode("utf-8")
    rt_df, _ = parse_recent_trades_csv(rt_csv)
    assert list(rt_df["still_held"]) == [True, False]

    # 2. Locate CSV recall of 1 with a blank elsewhere -> 1 reads True; 'recall'/'recalled' also True
    loc_csv = (
        "ticker,max_short_usd,recall\n"
        "STK10,50000,1\n"
        "STK11,50000,\n"
        "STK12,50000,recalled\n"
    ).encode("utf-8")
    loc = parse_locate_csv(loc_csv, rd, nav)
    assert set(loc["recalled_tickers"]) == {"STK10", "STK12"}

    # 3. Non-0/1 numbers (2 and -1) raise ValueError across all loaders
    for bad_num in ("2", "-1"):
        bad_rt_csv = f"ticker,trade_date,side,shares,price,lot_id,still_held\nSTK10,2026-11-10,BUY,40,100,R1,{bad_num}\n".encode("utf-8")
        with pytest.raises(ValueError, match="still_held"):
            parse_recent_trades_csv(bad_rt_csv)

        bad_loc_csv = f"ticker,max_short_usd,recall\nSTK10,50000,{bad_num}\n".encode("utf-8")
        with pytest.raises(ValueError, match="recall"):
            parse_locate_csv(bad_loc_csv, rd, nav)

        bad_lot_df = pd.DataFrame(
            [{"lot_id": "L1", "ticker": "STK10", "side": "LONG", "shares": 50.0, "cost_basis": 120.0, "acquired_date": "2026-05-01", "consumed_as_replacement": int(bad_num)}]
        )
        with pytest.raises(ValueError, match="consumed_as_replacement"):
            prepare_tax_lot_book(bad_lot_df, rd, nav, tax_cfg)


# ------------------------------------------------------------------
# Q1 (P5 completion): Every is_synthetic_demo value is validated without short-circuiting
# ------------------------------------------------------------------
def test_q1_is_synthetic_demo_validates_every_row(synthetic_risk_data):
    from types import SimpleNamespace
    from portfolio_optimizer.transition import _normalize_legacy_lots, _roll_forward_lots

    rd = synthetic_risk_data
    nav = 100_000.0
    tax_cfg = TaxConfig(enabled=True)
    fake_res = SimpleNamespace(tax_audit={}, trades_df=pd.DataFrame())

    for bad in (2, -1):
        for vals in ([True, bad], [bad, True]):
            for set_attr in (False, True):
                frame = pd.DataFrame(
                    [
                        {
                            "lot_id": "L1",
                            "ticker": "STK10",
                            "side": "LONG",
                            "shares": 50.0,
                            "cost_basis": 120.0,
                            "acquired_date": "2026-05-01",
                            "is_synthetic_demo": vals[0],
                        },
                        {
                            "lot_id": "L2",
                            "ticker": "STK10",
                            "side": "LONG",
                            "shares": 50.0,
                            "cost_basis": 120.0,
                            "acquired_date": "2026-05-02",
                            "is_synthetic_demo": vals[1],
                        },
                    ]
                )
                if set_attr:
                    frame.attrs["is_synthetic_demo_lots"] = True

                with pytest.raises(ValueError, match="is_synthetic_demo"):
                    prepare_tax_lot_book(frame, rd, nav, tax_cfg)

                with pytest.raises(ValueError, match="is_synthetic_demo"):
                    _normalize_legacy_lots(rd, frame, nav)

                with pytest.raises(ValueError, match="is_synthetic_demo"):
                    _roll_forward_lots(frame, fake_res, "2026-11-20", 1)


# ------------------------------------------------------------------
# Statutory wash-sale rule: Selling an already-consumed adjusted tranche keeps unused capacity
# ------------------------------------------------------------------
def test_consumed_tranche_sale_keeps_unused_capacity():
    from portfolio_optimizer.tax_engine import ReplacementLot, match_wash_sale_disallowance

    as_of = date(2026, 11, 20)
    fill_px = 100.0
    pool = [
        ReplacementLot(
            lot_id="R",
            ticker="X",
            wash_sale_group_id="X",
            side="LONG",
            acquired_date=date(2026, 11, 1),
            shares=30.0,
            cost_basis=60.0,
            account_id="T",
            account_type=AccountType.TAXABLE.value,
            acquired_time="10:00:00",
        )
    ]

    def _ev(lid: str, acq: str, sh: float, basis: float) -> dict:
        acq_d = date.fromisoformat(acq)
        return {
            "lot_id": lid,
            "account_id": "T",
            "ticker": "X",
            "side": "LONG",
            "wash_sale_group_id": "X",
            "term": "ST",
            "acquired_date": acq,
            "holding_days": (as_of - acq_d).days,
            "shares_sold": sh,
            "cost_basis": basis,
            "last_close": fill_px,
            "proceeds_usd": sh * fill_px,
            "realized_gain_usd": sh * (fill_px - basis),
            "sell_weight": 0.0,
            "pct_lot_sold": 100.0,
            "statutory_rate": 0.408,
        }

    events = [
        _ev("L1", "2026-01-02", 10.0, 120.0),
        _ev("R", "2026-11-01", 10.0, 60.0),
        _ev("L3", "2026-11-05", 20.0, 130.0),
    ]
    out_events, basis_adj, _ = match_wash_sale_disallowance(events, pool, as_of_date=as_of)
    by_lot = {str(e["lot_id"]): e for e in out_events}

    # L1: 10 sh @ $120 sold @ $100 -> -$200 loss, fully disallowed against 10 sh of R
    assert by_lot["L1"]["disallowed_shares"] == pytest.approx(10.0)
    assert by_lot["L1"]["disallowed_loss_usd"] == pytest.approx(200.0)
    assert by_lot["L1"]["allowed_realized_gain_usd"] == pytest.approx(0.0)

    # R: 10 sh sold from its $80 adjusted tranche -> +$200 realized gain, leaving 20 unadjusted sh of R
    assert by_lot["R"]["cost_basis"] == pytest.approx(80.0)
    assert by_lot["R"]["realized_gain_usd"] == pytest.approx(200.0)
    assert by_lot["R"]["disallowed_loss_usd"] == pytest.approx(0.0)

    # L3: 20 sh @ $130 sold @ $100 -> -$600 loss, matches all 20 remaining unadjusted shares of R
    assert by_lot["L3"]["disallowed_shares"] == pytest.approx(20.0)
    assert by_lot["L3"]["disallowed_loss_usd"] == pytest.approx(600.0)
    assert by_lot["L3"]["allowed_realized_gain_usd"] == pytest.approx(0.0)
    assert len(basis_adj) == 2

