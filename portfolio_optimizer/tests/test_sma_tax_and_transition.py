"""Comprehensive acceptance tests for OPEN_ITEMS_AND_CHANGES.md (C1 through C7, incl. all T-01..T-14 tax cases)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import (
    AccountSpec,
    AccountType,
    BenchmarkType,
    BookType,
    ConstraintConfig,
    CostConfig,
    DEFAULT_PRESETS_DIR,
    DEFAULT_RISK_MODEL_RESULTS_DIR,
    HouseholdSpec,
    IntradayConfig,
    IntradaySessionManager,
    IntradayTrigger,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    OutsideHolding,
    ReplacementLot,
    TaxConfig,
    WashSaleMode,
    anniversary_date,
    audit_tax_and_wash_sales,
    build_proxy_benchmark,
    build_synthetic_tax_lots_demo,
    compute_loss_benefit_multiplier,
    days_until_long_term,
    is_long_term,
    load_risk_model,
    load_treasury_reference_rate,
    match_wash_sale_disallowance,
    prepare_tax_lot_book,
    run_hypothetical_review_sweep,
    run_optimization,
    run_transition_path,
    solve_household,
)
from portfolio_optimizer.solver import _compute_partial_disallowance_lot_coeffs

LIVE_MEDIUM = DEFAULT_RISK_MODEL_RESULTS_DIR / "us_risk_medium_latest"
LIVE_SHORT = DEFAULT_RISK_MODEL_RESULTS_DIR / "us_risk_short_latest"


# ------------------------------------------------------------------
# C1: SMA Presets Hold Their Extension Band on Both Risk Models
# ------------------------------------------------------------------
@pytest.mark.skipif(not (LIVE_MEDIUM.exists() and LIVE_SHORT.exists()), reason="Rebuilt medium/short risk models not present.")
@pytest.mark.parametrize("run_dir", [LIVE_MEDIUM, LIVE_SHORT], ids=["medium", "short"])
def test_c1_sma_presets_hold_extension_band_on_both_risk_models(run_dir):
    rd = load_risk_model(run_dir)

    # 130/30 SMA: Long in [125%, 130%], Short in [25%, 30%], Gross in [150%, 160%], <=200L/<=75S
    cfg130 = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
    bm = build_proxy_benchmark(rd, cfg130.benchmark_type)
    res130 = run_optimization(rd, cfg130, initial_weights=bm)
    k130 = res130.kpis
    assert 1.25 - 1e-3 <= k130["long_exposure"] <= 1.30 + 1e-3
    assert 0.25 - 1e-3 <= abs(k130["short_exposure"]) <= 0.30 + 1e-3
    assert 1.50 - 1e-3 <= k130["gross_exposure"] <= 1.60 + 1e-3
    assert 0 < k130["n_long"] <= 200
    assert 0 < k130["n_short"] <= 75
    assert res130.reconciliation["total_vol_abs_diff"] < 1e-6
    ext_rows = res130.constraints_report[res130.constraints_report["group"] == "extension_floor"]
    assert not ext_rows.empty
    assert np.isfinite(float(ext_rows["shadow_price"].iloc[0]))

    # 140/40 SMA: Long in [135%, 140%], Short in [35%, 40%], Gross in [170%, 180%], <=200L/<=100S
    cfg140 = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_140_40.json")
    res140 = run_optimization(rd, cfg140, initial_weights=bm)
    k140 = res140.kpis
    assert 1.35 - 1e-3 <= k140["long_exposure"] <= 1.40 + 1e-3
    assert 0.35 - 1e-3 <= abs(k140["short_exposure"]) <= 0.40 + 1e-3
    assert 1.70 - 1e-3 <= k140["gross_exposure"] <= 1.80 + 1e-3
    assert 0 < k140["n_long"] <= 200
    assert 0 < k140["n_short"] <= 100
    assert res140.reconciliation["total_vol_abs_diff"] < 1e-6


# ------------------------------------------------------------------
# C2: Separate One-Time Tax Value from Annual Pre-Tax Net Return + Synthetic Tag
# ------------------------------------------------------------------
def test_c2_one_time_tax_value_separated_from_annual_net_return(synthetic_risk_data):
    rd = synthetic_risk_data
    bm = build_proxy_benchmark(rd, BenchmarkType.FULL_CAP)
    lots = build_synthetic_tax_lots_demo(rd, bm, nav_usd=1_000_000.0)
    assert lots.attrs.get("is_synthetic_demo_lots") is True
    assert bool(lots["is_synthetic_demo"].all())

    cfg = OptimizationConfig(
        name="c2_sep",
        nav_usd=1_000_000.0,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.10, max_tracking_error=0.05),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=5.0),
        tax=TaxConfig(enabled=True, tax_aversion=1.0),
    )
    res = run_optimization(rd, cfg, tax_lots=lots)
    k = res.kpis
    assert k["is_synthetic_lots"] is True
    assert k["rebalance_tax_value_bps"] > 0.0

    # Net Expected Return must strictly exclude one-time tax value
    expected_pretax_net = (
        k["expected_alpha"]
        - (k["linear_tc_bps"] + k["market_impact_bps"] + k["net_financing_and_borrow_bps"]) / 10_000.0
    )
    assert abs(k["net_expected_return"] - expected_pretax_net) < 1e-10

    metrics = set(res.summary_table["Metric"])
    assert "Net Expected Return (Pre-Tax, Ann %)" in metrics
    assert any(m.startswith("Tax Value of This Rebalance (One-Time, bps of NAV)") and "SYNTHETIC" in m for m in metrics)
    assert "Net Tax Alpha (bps)" not in metrics


# ------------------------------------------------------------------
# C3: Time-Varying 3-Month Treasury Reference Rate (2009–2026)
# ------------------------------------------------------------------
def test_c3_time_varying_3m_treasury_reference_rate(tmp_path):
    pd.DataFrame(
        {
            "date": ["2012-06-14", "2020-06-15", "2023-06-15", "2026-11-19"],
            "yield_3_month": [0.09, 0.18, 5.33, 4.34],
        }
    ).to_parquet(tmp_path / "treasury_yields.parquet")

    r_2012, src_2012 = load_treasury_reference_rate("2012-06-15", data_dir=tmp_path)
    r_2020, src_2020 = load_treasury_reference_rate("2020-06-15", data_dir=tmp_path)
    r_2023, src_2023 = load_treasury_reference_rate("2023-06-15", data_dir=tmp_path)
    r_2026, src_2026 = load_treasury_reference_rate("2026-11-20", data_dir=tmp_path)

    assert r_2012 is not None and 0.0 <= r_2012 < 0.005    # Near-zero rate regime (~0.09%)
    assert r_2020 is not None and 0.0 <= r_2020 < 0.005    # Near-zero rate regime (~0.18%)
    assert r_2023 is not None and 0.045 < r_2023 < 0.060   # High-rate regime (~5.33%)
    assert r_2026 is not None and 0.030 < r_2026 < 0.060   # Current regime (~4.34%)
    assert "3M Treasury" in src_2012 and "3M Treasury" in src_2026

    # Verify rebate is floored at 0 in near-zero rate regime (0.09% - 0.50% -> 0.0%, NOT negative!)
    cc = CostConfig(enable_financing=True, use_risk_model_reference_rate=True, debit_spread_bps=60.0, rebate_spread_bps=50.0)
    assert cc.effective_rebate_rate(r_2012) == 0.0
    assert abs(cc.effective_debit_rate(r_2012) - (r_2012 + 0.0060)) < 1e-12
    assert abs(cc.effective_rebate_rate(r_2026) - (r_2026 - 0.0050)) < 1e-12

def test_load_treasury_reference_rate_before_earliest_row_no_lookahead(tmp_path):
    # statutory: as_of_date before the earliest synthetic row must return
    # (None, "") instead of falling back to a future observation.
    pd.DataFrame(
        {"date": ["2020-01-02", "2020-01-03"], "yield_3_month": [1.50, 1.60]}
    ).to_parquet(tmp_path / "treasury_yields.parquet")
    assert load_treasury_reference_rate("2019-01-01", data_dir=tmp_path) == (None, "")
    r, src = load_treasury_reference_rate("2020-01-03", data_dir=tmp_path)
    assert r is not None and abs(r - 0.016) < 1e-12
    assert "3M Treasury" in src


# ------------------------------------------------------------------
# C4: Hand-Worked Tax Rule Case Table (Cases T-01 through T-14)
# ------------------------------------------------------------------
def test_c4_hand_worked_tax_rule_case_table(synthetic_risk_data):
    rd = synthetic_risk_data
    t0 = rd.tickers[0]
    i0 = rd.ticker_to_idx[t0]
    rd.metadata.loc[t0, "last_close"] = 100.0
    nav = 100_000.0  # $100k NAV -> 100 shares at $100 = 10% weight
    as_of = date(2026, 11, 20)
    rd.as_of_date = "2026-11-20"
    tax_cfg = TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, state_tax_rate=0.0)

    # T-01: Long lot selection (4 lots, sell 150 shares -> L1 100sh ST loss + L2 50sh LT loss = -$3,000, tax value +$1,054)
    lots_t01 = pd.DataFrame([
        {"lot_id": "L1", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-08-12"},
        {"lot_id": "L2", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2025-07-08"},
        {"lot_id": "L3", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2025-07-08"},
        {"lot_id": "L4", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-12"},
    ])
    book_t01 = prepare_tax_lot_book(lots_t01, rd, nav, tax_cfg)
    s_lot_t01 = np.array([0.10, 0.05, 0.0, 0.0])  # 100 sh L1 + 50 sh L2
    aud_t01 = audit_tax_and_wash_sales(book_t01, s_lot_t01, np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t01["net_st_gain_usd"] - (-2000.0)) < 1e-6
    assert abs(aud_t01["net_lt_gain_usd"] - (-1000.0)) < 1e-6
    assert abs(aud_t01["net_tax_alpha_usd"] - 1054.0) < 1e-6

    # T-02a: Short cover gain & loss (IRC §1233 unconditionally ST; short_gain_always_st=False removed per statutory)
    lots_t02 = pd.DataFrame([
        {"lot_id": "S_GAIN", "ticker": t0, "side": "SHORT", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2025-07-08"},
        {"lot_id": "S_LOSS", "ticker": t0, "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2025-07-08"},
    ])
    book_t02a = prepare_tax_lot_book(lots_t02, rd, nav, TaxConfig(enabled=True))
    assert list(book_t02a.short_lots_df["term"]) == ["ST", "ST"]
    aud_t02a = audit_tax_and_wash_sales(book_t02a, None, np.zeros(rd.n_assets), rd, nav, TaxConfig(enabled=True), c_lot=np.array([0.10, 0.10]))
    assert abs(aud_t02a["st_realized_gain_usd"] - 2000.0) < 1e-6
    assert abs(aud_t02a["st_realized_loss_usd"] - (-2000.0)) < 1e-6
    assert abs(aud_t02a["net_tax_liability_usd"]) < 1e-6

    # T-03: Partial short cover across 2 lots (100 sh S1 loss + 20 sh S2 gain -> net -$1,600 -> +$652.80)
    lots_t03 = pd.DataFrame([
        {"lot_id": "S1", "ticker": t0, "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-01"},
        {"lot_id": "S2", "ticker": t0, "side": "SHORT", "shares": 100.0, "cost_basis": 120.0, "acquired_date": "2026-08-01"},
    ])
    book_t03 = prepare_tax_lot_book(lots_t03, rd, nav, tax_cfg)
    aud_t03 = audit_tax_and_wash_sales(book_t03, None, np.zeros(rd.n_assets), rd, nav, tax_cfg, c_lot=np.array([0.10, 0.02]))
    assert abs(aud_t03["net_realized_gain_usd"] - (-1600.0)) < 1e-6
    assert abs(aud_t03["net_tax_alpha_usd"] - 652.80) < 1e-6

    # T-07a & T-07b & T-14: Partial wash sale earliest-first (R1 25sh + R2 15sh = 40sh) + statutory exact binary / diagnostic
    lots_t07 = pd.DataFrame([
        {"lot_id": "L_OLD", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"},
    ])
    recent_t07 = pd.DataFrame([
        {"trade_date": "2026-10-25", "ticker": t0, "side": "BUY", "shares": 25.0, "price": 104.0, "lot_id": "R1", "still_held": True},
        {"trade_date": "2026-11-10", "ticker": t0, "side": "BUY", "shares": 15.0, "price": 102.0, "lot_id": "R2", "still_held": True},
    ])
    book_t07 = prepare_tax_lot_book(lots_t07, rd, nav, tax_cfg, recent_trades=recent_t07)
    # T-07a: Full sale of 100 shares -> disallowed 40 sh ($1,200), allowed 60 sh (-$1,800), tax value +$734.40
    aud_t07a = audit_tax_and_wash_sales(book_t07, np.array([0.10]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t07a["disallowed_loss_usd"] - 1200.0) < 1e-6
    assert abs(aud_t07a["net_realized_gain_usd"] - (-1800.0)) < 1e-6
    assert abs(aud_t07a["net_tax_alpha_usd"] - 734.40) < 1e-6
    assert abs(aud_t07a["objective_tax_value_usd"] - 734.40) < 1e-6
    assert abs(aud_t07a["objective_vs_exact_gap_usd"]) < 1e-6
    assert aud_t07a["conflicted_lot_count"] == 1
    ba = aud_t07a["wash_sale_basis_adjustments"]
    assert len(ba) == 2
    r1_row = ba[ba["replacement_lot_id"] == "R1"].iloc[0]
    r2_row = ba[ba["replacement_lot_id"] == "R2"].iloc[0]
    assert abs(float(r1_row["adjusted_cost_basis"]) - 134.0) < 1e-6
    assert str(r1_row["adjusted_acquired_date"]) == "2026-04-05"
    assert abs(float(r2_row["adjusted_cost_basis"]) - 132.0) < 1e-6
    assert str(r2_row["adjusted_acquired_date"]) == "2026-04-21"

    # T-14: keeps full statutory rate and exact matched_rep weight = 0.04 (40 sh)
    eff_c, matched_r, hard_l = _compute_partial_disallowance_lot_coeffs(
        book_t07.long_lots_df, book_t07.prior_long_replacement_weight_by_cik, book_t07.prior_long_replacements, rd, nav, hard_block=False
    )
    assert not bool(hard_l[0])
    assert abs(float(matched_r[0]) - 0.04) < 1e-9
    # Exact binary formulation rate * max(0, s - r): $734.40 at s=100, $122.40 at s=50, $0.00 at s=20
    assert abs(float(-eff_c[0] * max(0.0, 0.10 - matched_r[0]) * nav) - 734.40) < 1e-6
    assert abs(float(-eff_c[0] * max(0.0, 0.05 - matched_r[0]) * nav) - 122.40) < 1e-6
    assert abs(float(-eff_c[0] * max(0.0, 0.02 - matched_r[0]) * nav) - 0.0) < 1e-6

    # T-07b: Partial sale of 50 shares -> exact post-trade allows 10 sh (-$300, tax value +$122.40), objective gap = $0.00!
    aud_t07b = audit_tax_and_wash_sales(book_t07, np.array([0.05]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t07b["disallowed_loss_usd"] - 1200.0) < 1e-6
    assert abs(aud_t07b["net_realized_gain_usd"] - (-300.0)) < 1e-6
    assert abs(aud_t07b["net_tax_alpha_usd"] - 122.40) < 1e-6
    assert abs(aud_t07b["objective_tax_value_usd"] - 122.40) < 1e-6
    assert abs(aud_t07b["objective_vs_exact_gap_usd"]) < 1e-6

    # T-07c: Partial sale of 20 shares (< 40 rep) -> 0 allowed ($0.00), objective = $0.00, gap = $0.00!
    aud_t07c = audit_tax_and_wash_sales(book_t07, np.array([0.02]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t07c["disallowed_loss_usd"] - 600.0) < 1e-6
    assert abs(aud_t07c["net_realized_gain_usd"]) < 1e-6
    assert abs(aud_t07c["net_tax_alpha_usd"]) < 1e-6
    assert abs(aud_t07c["objective_tax_value_usd"]) < 1e-6
    assert abs(aud_t07c["objective_vs_exact_gap_usd"]) < 1e-6

    # T-09a: Short-side partial wash sale (prior 30d short open RS1 30sh @ $95; cover 100sh @ -$20/sh -> 30sh disallowed, RS1 adj to $75)
    lots_t09 = pd.DataFrame([
        {"lot_id": "S_OLD", "ticker": t0, "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-22"},
    ])
    rec_t09 = pd.DataFrame([
        {"trade_date": "2026-11-08", "ticker": t0, "side": "SHORT_OPEN", "shares": 30.0, "price": 95.0, "lot_id": "RS1", "still_held": True},
    ])
    book_t09 = prepare_tax_lot_book(lots_t09, rd, nav, tax_cfg, recent_trades=rec_t09)
    aud_t09 = audit_tax_and_wash_sales(book_t09, None, np.zeros(rd.n_assets), rd, nav, tax_cfg, c_lot=np.array([0.10]))
    assert abs(aud_t09["disallowed_loss_usd"] - 600.0) < 1e-6
    assert abs(aud_t09["net_realized_gain_usd"] - (-1400.0)) < 1e-6
    assert abs(aud_t09["net_tax_alpha_usd"] - 571.20) < 1e-6
    rs1_adj = aud_t09["wash_sale_basis_adjustments"].iloc[0]
    assert abs(float(rs1_adj["adjusted_cost_basis"]) - 75.0) < 1e-6
    assert int(rs1_adj["tacked_holding_days"]) == 90

    # T-11a: IRA permanent disallowance (Rev. Rul. 2008-5)
    ira_rep = [
        ReplacementLot(
            lot_id="IRA_R1", ticker=t0, wash_sale_group_id=str(rd.wash_sale_group_id[i0]),
            side="LONG", acquired_date=date(2026, 11, 15), shares=40.0, cost_basis=101.0,
            account_id="IRA_01", account_type="IRA",
        )
    ]
    book_t11 = prepare_tax_lot_book(lots_t07, rd, nav, tax_cfg, extra_replacements=ira_rep)
    aud_t11 = audit_tax_and_wash_sales(book_t11, np.array([0.10]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t11["disallowed_loss_usd"] - 1200.0) < 1e-6
    assert abs(aud_t11["net_tax_alpha_usd"] - 734.40) < 1e-6
    ba11 = aud_t11["wash_sale_basis_adjustments"].iloc[0]
    assert bool(ba11["permanent_disallowance"]) is True
    assert abs(float(ba11["adjusted_cost_basis"]) - 101.0) < 1e-6
    assert int(ba11["tacked_holding_days"]) == 0
    assert len(aud_t11["review_desk_exceptions"]) == 1
    assert aud_t11["review_desk_exceptions"][0]["code"] == "IRA_WASH_SALE_PERMANENT_DISALLOWANCE"

    # T-12a & T-12b: Statutory statutory sequencing (LOT_OLD processed first -> LOT_RECENT basis steps up to $155 -> LOT_RECENT sale realizes adjusted loss)
    lots_t12 = pd.DataFrame([
        {"lot_id": "LOT_OLD", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 150.0, "acquired_date": "2026-05-24"},
        {"lot_id": "LOT_RECENT", "ticker": t0, "side": "LONG", "shares": 50.0, "cost_basis": 105.0, "acquired_date": "2026-11-10"},
    ])
    book_t12 = prepare_tax_lot_book(lots_t12, rd, nav, tax_cfg)
    # T-12a: Sell ALL 100 sh of LOT_OLD (0.10) AND ALL 50 sh of LOT_RECENT (0.05)
    # Statutory ledger: LOT_OLD has $2,500 matched to 50 recent sh (basis $155, $2,500 allowed);
    # LOT_RECENT sale of 50 adjusted sh at $100 realizes -$2,750 loss -> total allowed -$5,250 ($2,142.00).
    aud_t12a = audit_tax_and_wash_sales(book_t12, np.array([0.10, 0.05]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t12a["disallowed_loss_usd"] - 2500.0) < 1e-6
    assert abs(aud_t12a["net_realized_gain_usd"] - (-5250.0)) < 1e-6
    assert abs(aud_t12a["net_tax_alpha_usd"] - 2142.0) < 1e-6
    ba12a = aud_t12a["wash_sale_basis_adjustments"]
    assert len(ba12a) == 1
    assert abs(float(ba12a.iloc[0]["matched_shares"]) - 50.0) < 1e-6
    assert abs(float(ba12a.iloc[0]["adjusted_cost_basis"]) - 155.0) < 1e-6
    assert abs(float(ba12a.iloc[0]["remaining_shares_after_rebalance"]) - 0.0) < 1e-6
    lt12a = aud_t12a["tax_lots_trades"].set_index("lot_id")
    assert abs(float(lt12a.loc["LOT_OLD", "allowed_realized_gain_usd"]) - (-2500.0)) < 1e-6
    assert abs(float(lt12a.loc["LOT_RECENT", "allowed_realized_gain_usd"]) - (-2750.0)) < 1e-6

    # T-12b: Sell ALL 100 sh of LOT_OLD (0.10) AND 20 of 50 sh of LOT_RECENT (0.02) -> 30 adjusted sh remain at $155!
    # Statutory ledger: LOT_OLD has $2,500 disallowed and $2,500 allowed; 20 adjusted sh realize -$1,100 -> total allowed -$3,600 ($1,468.80).
    aud_t12b = audit_tax_and_wash_sales(book_t12, np.array([0.10, 0.02]), np.zeros(rd.n_assets), rd, nav, tax_cfg)
    assert abs(aud_t12b["disallowed_loss_usd"] - 2500.0) < 1e-6
    assert abs(aud_t12b["net_realized_gain_usd"] - (-3600.0)) < 1e-6
    assert abs(aud_t12b["net_tax_alpha_usd"] - 1468.80) < 1e-6
    ba12 = aud_t12b["wash_sale_basis_adjustments"]
    assert len(ba12) == 1
    assert abs(float(ba12.iloc[0]["matched_shares"]) - 50.0) < 1e-6
    assert abs(float(ba12.iloc[0]["adjusted_cost_basis"]) - 155.0) < 1e-6
    assert abs(float(ba12.iloc[0]["remaining_shares_after_rebalance"]) - 30.0) < 1e-6
    assert str(ba12.iloc[0]["adjusted_acquired_date"]) == "2026-05-14"
    lt12b = aud_t12b["tax_lots_trades"].set_index("lot_id")
    assert abs(float(lt12b.loc["LOT_OLD", "allowed_realized_gain_usd"]) - (-2500.0)) < 1e-6
    assert abs(float(lt12b.loc["LOT_RECENT", "allowed_realized_gain_usd"]) - (-1100.0)) < 1e-6

    # T-13: All 7 exact calendar-anniversary boundaries including reverse leap-year month-end T-13g (IRC §1222 / Rev. Rul. 66-7)
    assert is_long_term(date(2025, 11, 21), date(2026, 11, 20)) is False
    assert days_until_long_term(date(2025, 11, 21), date(2026, 11, 20)) == 2
    assert is_long_term(date(2025, 11, 20), date(2026, 11, 20)) is False
    assert days_until_long_term(date(2025, 11, 20), date(2026, 11, 20)) == 1
    assert is_long_term(date(2025, 11, 19), date(2026, 11, 20)) is True
    assert days_until_long_term(date(2025, 11, 19), date(2026, 11, 20)) == 0
    assert is_long_term(date(2023, 6, 15), date(2024, 6, 15)) is False
    assert is_long_term(date(2023, 6, 15), date(2024, 6, 16)) is True
    assert anniversary_date(date(2024, 2, 29)) == date(2025, 2, 28)
    assert is_long_term(date(2024, 2, 29), date(2025, 2, 28)) is False
    assert is_long_term(date(2024, 2, 29), date(2025, 3, 1)) is True
    # T-13g: Reverse leap-year month-end (2023-02-28 -> anniversary 2024-02-29, ST on 2024-02-29, LT on 2024-03-01)
    assert anniversary_date(date(2023, 2, 28)) == date(2024, 2, 29)
    assert is_long_term(date(2023, 2, 28), date(2024, 2, 29)) is False
    assert days_until_long_term(date(2023, 2, 28), date(2024, 2, 29)) == 1
    assert is_long_term(date(2023, 2, 28), date(2024, 3, 1)) is True
    assert days_until_long_term(date(2023, 2, 28), date(2024, 3, 1)) == 0


# ------------------------------------------------------------------
# C5: Multi-Year Transition Path & Hypothetical Review Budget Sweep
# ------------------------------------------------------------------
@pytest.mark.skipif(not LIVE_MEDIUM.exists(), reason="Rebuilt medium risk model not present.")
def test_c5_multi_year_transition_path_and_budget_sweep():
    rd = load_risk_model(LIVE_MEDIUM)
    cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_transition.json")
    bm = build_proxy_benchmark(rd, cfg.benchmark_type)
    top25 = bm.sort_values(ascending=False).head(25)
    top25 = top25 / top25.sum()
    legacy_lots = pd.DataFrame([
        {
            "lot_id": f"LEG_{t}",
            "ticker": t,
            "side": "LONG",
            "weight": float(w),
            "cost_basis": float(rd.last_close[rd.ticker_to_idx[t]]) * 0.50,
            "acquired_date": "2022-01-10",
            "is_synthetic_demo": True,
        }
        for t, w in top25.items()
    ])
    legacy_lots.attrs["is_synthetic_demo_lots"] = True

    sweep = run_hypothetical_review_sweep(rd, cfg, legacy_lots, budgets=(0.0, 0.02, 0.05, None), years=3)
    assert len(sweep.summary_df) == 4
    s = sweep.summary_df.set_index("Gain Budget")

    # 0% budget realizes ~0% gain ($0 tax); 2% budget obeys <=2%/yr cap and reduces TE across Years 0..3
    p0 = sweep.paths_by_budget["0.0% / yr"].path_df
    assert (p0[p0["year"] >= 1]["annual_realized_gain_pct"] <= 0.05).all()
    assert float(s.loc["0.0% / yr", "Cum Tax Paid Y1-3 ($)"]) < 50.0

    p2 = sweep.paths_by_budget["2.0% / yr"].path_df
    assert (p2[p2["year"] >= 1]["annual_realized_gain_pct"] <= 2.0 + 0.05).all()
    assert float(p2[p2["year"] == 3]["active_te_pct"].iloc[0]) < float(p2[p2["year"] == 0]["active_te_pct"].iloc[0])

    # Year-1 TE is strictly monotonic in gain budget; Year-1 tax paid is strictly positive for 2%/5%/No Limit vs 0%
    assert float(s.loc["No Limit", "Year 1 TE (%)"]) < float(s.loc["5.0% / yr", "Year 1 TE (%)"]) < float(s.loc["2.0% / yr", "Year 1 TE (%)"]) < float(s.loc["0.0% / yr", "Year 1 TE (%)"])
    assert float(s.loc["No Limit", "Year 3 TE (%)"]) < float(s.loc["2.0% / yr", "Year 3 TE (%)"]) < float(s.loc["0.0% / yr", "Year 3 TE (%)"])
    assert float(s.loc["No Limit", "Cum Tax Paid Y1-3 ($)"]) > float(s.loc["0.0% / yr", "Cum Tax Paid Y1-3 ($)"]) + 1000.0
    assert float(s.loc["2.0% / yr", "Cum Tax Paid Y1-3 ($)"]) > float(s.loc["0.0% / yr", "Cum Tax Paid Y1-3 ($)"]) + 1000.0


# ------------------------------------------------------------------
# C6: Transparent Loss-Benefit Multiplier + Explicit Carryforward Ledger
# ------------------------------------------------------------------
def test_c6_loss_benefit_multiplier_and_explicit_carryforward_ledger(synthetic_risk_data):
    rd = synthetic_risk_data
    # Default rule: always 1.0 (no arbitrary 0.55 floor or $250k decay), carryforward shown on explicit ledger
    assert compute_loss_benefit_multiplier(0.0, 0.0, 1_000_000.0) == 1.0
    assert compute_loss_benefit_multiplier(200_000.0, 0.0, 50_000.0) == 1.0
    # Optional explicit PV discount 1/(1+r)^t when carryforward > outside gains
    m = compute_loss_benefit_multiplier(0.0, 0.0, 200_000.0, carryforward_discount_rate=0.06, carryforward_utilization_years=2.0)
    assert abs(m - 1.0 / (1.06 ** 2)) < 1e-12

    cfg = OptimizationConfig(
        name="hh_c6",
        nav_usd=500_000.0,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        tax=TaxConfig(enabled=True),
    )
    bm = build_proxy_benchmark(rd, BenchmarkType.FULL_CAP)
    lots = build_synthetic_tax_lots_demo(rd, bm, nav_usd=500_000.0)
    hh = HouseholdSpec(
        household_id="HH_C6",
        accounts=[AccountSpec("TAX_1", "Taxable", AccountType.TAXABLE, 500_000.0, cfg, tax_lots=lots)],
        outside_realized_st_gain_usd=10_000.0,
        loss_carryforward_usd=50_000.0,
    )
    hh_res = solve_household(rd, hh)
    assert hh_res.household_kpis["loss_benefit_multiplier_applied"] == 1.0
    assert hh_res.household_kpis["starting_loss_carryforward_usd"] == 50_000.0
    assert hh_res.household_kpis["ending_loss_carryforward_usd"] >= 40_000.0
    assert "Ending Loss Carryforward ($)" in set(hh_res.tax_ledger_df["Item"])


# ------------------------------------------------------------------
# C7: Intraday Candidate Pool Size Exact Match to A-4 (250 names on SMA)
# ------------------------------------------------------------------
@pytest.mark.skipif(not LIVE_MEDIUM.exists(), reason="Rebuilt medium risk model not present.")
def test_c7_intraday_pool_matches_a4_on_account_sized_sma():
    rd = load_risk_model(LIVE_MEDIUM)
    cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
    cfg.cardinality.mode = cfg.cardinality.mode.NONE
    cfg.intraday = IntradayConfig(enabled=True, candidate_pool_size=250, min_interval_seconds=300, use_warm_start=True)

    # Realistic account-sized 130/30 SMA (~180 holdings including NVDA short -> well under 250 pool!)
    bm = build_proxy_benchmark(rd, cfg.benchmark_type)
    top180 = bm.sort_values(ascending=False).head(180)
    top180 = top180 / top180.sum()
    w0 = pd.Series(0.0, index=rd.tickers)
    w0.loc[top180.index] = top180.values
    w0["NVDA"] = -0.02

    mgr = IntradaySessionManager(rd)
    prop = mgr.propose(
        "SMA_A4",
        cfg,
        IntradayTrigger("RECALL", "NVDA recall", affected_tickers=["NVDA"]),
        initial_weights=w0,
        recalled_tickers=["NVDA"],
    )
    assert prop.rate_limited is False
    assert prop.reduced_universe_size == 250
    assert prop.full_universe_size == rd.n_assets
    assert prop.solve_time_sec < 3.0
    assert prop.result is not None
    assert prop.result.w_opt[prop.result.w_opt.shape[0] and 0] >= -1.0  # sanity
    nvda_w = float(prop.result.weights_df.set_index("ticker").loc["NVDA", "optimal_weight"]) if "NVDA" in set(prop.result.weights_df["ticker"]) else 0.0
    assert nvda_w >= -1e-6


# ------------------------------------------------------------------
# statutory: Symmetric Household §1233/§1259 CIK Block (Both Directions, Gain or Loss)
# ------------------------------------------------------------------
def test_po_d27_symmetric_household_1233_1259_block_both_directions(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 2_000_000.0
    p_googl = float(rd.last_close[rd.ticker_to_idx["GOOGL"]])
    p_stk15 = float(rd.last_close[rd.ticker_to_idx["STK15"]])

    # Account 1 (TAXABLE) holds:
    #   - UNDERWATER LONG in GOOGL (cost = 1.35 * p -> unrealized LOSS, NOT appreciated!)
    #   - UNDERWATER SHORT in STK15 (open = 0.70 * p -> unrealized LOSS, NOT appreciated!)
    # Both MUST still trigger the symmetric household §1233/§1259 CIK block!
    lots_tax = pd.DataFrame(
        [
            {"lot_id": "G_LOSS_L", "ticker": "GOOGL", "side": "LONG", "shares": 80_000.0 / p_googl, "cost_basis": p_googl * 1.35, "acquired_date": "2026-06-01"},
            {"lot_id": "S15_LOSS_S", "ticker": "STK15", "side": "SHORT", "shares": 80_000.0 / p_stk15, "cost_basis": p_stk15 * 0.70, "acquired_date": "2026-06-01"},
        ]
        + [
            {"lot_id": f"{rd.tickers[i]}_L", "ticker": rd.tickers[i], "side": "LONG", "shares": 100_000.0 / float(rd.last_close[i]), "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-01-10"}
            for i in range(16, 36)
        ]
    )

    # Account 2 (JOINT 130/30) starts in cash/other stocks with huge negative alpha on GOOG/GOOGL
    # (wants to short them -> MUST be blocked by T-02b-L!) and huge positive alpha on STK15
    # (wants to buy STK15 long -> MUST be blocked by T-02b-S!).
    alpha_tax = np.zeros(rd.n_assets)
    # Also test that TAXABLE itself CAN cover its underwater STK15 short (recall), while NOT opening a new long!
    alpha_joint = np.zeros(rd.n_assets)
    alpha_joint[rd.ticker_to_idx["GOOG"]] = -0.80
    alpha_joint[rd.ticker_to_idx["GOOGL"]] = -0.80
    alpha_joint[rd.ticker_to_idx["STK15"]] = +0.80

    # Lock GOOGL and STK15 in TAXABLE so they remain held post-trade for downstream JOINT check
    cfg_tax = OptimizationConfig(
        name="cik_sym_tax",
        nav_usd=nav,
        benchmark_type=BenchmarkType.NONE,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_total_factor=3.0, risk_aversion_total_specific=3.0, risk_aversion_active_factor=0.0, risk_aversion_active_specific=0.0),
        constraints=ConstraintConfig(
            book_type=BookType.ACTIVE_EXTENSION,
            net_exposure_min=1.0,
            net_exposure_max=1.0,
            gross_exposure_max=1.60,
            max_short_exposure=0.30,
            max_weight=0.10,
            max_short_weight=0.05,
            locked_weights={"GOOGL": 0.04, "STK15": -0.04},
        ),
        costs=CostConfig(enable_linear_tc=False, enable_borrow_cost=False),
        tax=TaxConfig(enabled=True, enforce_constructive_sale_1259=True),
    )

    cfg_joint = OptimizationConfig(
        name="cik_sym_joint",
        nav_usd=nav,
        benchmark_type=BenchmarkType.NONE,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_total_factor=3.0, risk_aversion_total_specific=3.0, risk_aversion_active_factor=0.0, risk_aversion_active_specific=0.0),
        constraints=ConstraintConfig(
            book_type=BookType.ACTIVE_EXTENSION,
            net_exposure_min=1.0,
            net_exposure_max=1.0,
            gross_exposure_max=1.60,
            max_short_exposure=0.30,
            max_weight=0.10,
            max_short_weight=0.05,
        ),
        costs=CostConfig(enable_linear_tc=False, enable_borrow_cost=False),
        tax=TaxConfig(enabled=True, enforce_constructive_sale_1259=True),
    )

    hh = HouseholdSpec(
        household_id="HH_CIK_SYM",
        accounts=[
            AccountSpec(account_id="ACC_TAX", name="Taxable", account_type=AccountType.TAXABLE, nav_usd=nav, config=cfg_tax, tax_lots=lots_tax, custom_alpha=alpha_tax),
            AccountSpec(account_id="ACC_JOINT", name="Joint", account_type=AccountType.JOINT, nav_usd=nav, config=cfg_joint, custom_alpha=alpha_joint),
        ],
    )
    hh_res = solve_household(rd, hh)
    res_joint = hh_res.account_results["ACC_JOINT"]

    # T-02b-L: Underwater long GOOGL in TAXABLE blocks shorting BOTH GOOGL and CIK peer GOOG in JOINT!
    assert res_joint.w_opt[rd.ticker_to_idx["GOOGL"]] >= -1e-7
    assert res_joint.w_opt[rd.ticker_to_idx["GOOG"]] >= -1e-7
    # T-02b-S: Underwater short STK15 in TAXABLE blocks buying STK15 long in JOINT!
    assert res_joint.w_opt[rd.ticker_to_idx["STK15"]] <= 1e-7
    assert res_joint.tax_audit["audit_passed"] is True

    cs_rows = res_joint.constraints_report[res_joint.constraints_report["group"] == "constructive_sale"]
    assert any("GOOG" in c for c in cs_rows["constraint"])
    assert any("STK15" in c for c in cs_rows["constraint"])

    # Also verify TAXABLE itself CAN still cover its own underwater short STK15 (e.g. recall -> 0) without violating the new-long block
    cfg_cover = OptimizationConfig.from_dict(cfg_tax.to_dict())
    cfg_cover.constraints.locked_weights = {}
    cfg_cover.constraints.recalled_tickers = ["STK15"]
    res_cover = run_optimization(rd, cfg_cover, tax_lots=lots_tax)
    assert abs(float(res_cover.w_opt[rd.ticker_to_idx["STK15"]])) < 1e-6
    assert res_cover.tax_audit["audit_passed"] is True


# ------------------------------------------------------------------
# statutory: Exact Per-Lot HiGHS Binaries in Both Modes + Cap/Time Fallbacks + Audit Gap
# ------------------------------------------------------------------
def test_po_d28_exact_per_lot_binaries_both_modes_and_fallbacks(synthetic_risk_data):
    rd = synthetic_risk_data
    t0 = rd.tickers[0]
    rd.metadata.loc[t0, "last_close"] = 100.0
    rd.as_of_date = "2026-11-20"
    nav = 100_000.0  # 100 sh @ $100 = 10% wt; 40 rep sh = 4% wt

    # Hold 100 sh of L_OLD (loss -$30/sh -> -$3,000 total) + 9 other flat lots totaling 100% NAV
    rows = [
        {"lot_id": "L_OLD", "ticker": t0, "side": "LONG", "shares": 100.0, "cost_basis": 130.0, "acquired_date": "2026-05-01"},
    ]
    for i in range(1, 10):
        ti = rd.tickers[i]
        px = float(rd.last_close[i])
        rows.append({"lot_id": f"{ti}_L", "ticker": ti, "side": "LONG", "shares": 10_000.0 / px, "cost_basis": px, "acquired_date": "2024-01-10"})
    lots_df = pd.DataFrame(rows)

    recent_t07 = pd.DataFrame([
        {"trade_date": "2026-10-25", "ticker": t0, "side": "BUY", "shares": 25.0, "price": 104.0, "lot_id": "R1", "still_held": True},
        {"trade_date": "2026-11-10", "ticker": t0, "side": "BUY", "shares": 15.0, "price": 102.0, "lot_id": "R2", "still_held": True},
    ])

    def _make_cfg(mode: WashSaleMode, t0_bound: list[float] | None = None, max_mip_lots: int = 25, time_limit: float = 5.0) -> OptimizationConfig:
        ab = {t0: t0_bound} if t0_bound is not None else {}
        return OptimizationConfig(
            name=f"partial_ws_{mode.value.lower()}",
            nav_usd=nav,
            benchmark_type=BenchmarkType.FULL_CAP,
            objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
            constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.20, asset_bounds=ab),
            costs=CostConfig(enable_linear_tc=False),
            tax=TaxConfig(
                enabled=True,
                st_tax_rate=0.408,
                lt_tax_rate=0.238,
                wash_sale_mode=mode,
                partial_disallowance_max_mip_lots=max_mip_lots,
                partial_disallowance_mip_time_limit_sec=time_limit,
            ),
        )

    # 1. TWO_PASS_CONVEX & EXACT_MIP: T-07a (full 100 sh), T-07b (partial 50 sh), T-07c (partial 20 sh < 40 rep)
    for ws_mode in (WashSaleMode.TWO_PASS_CONVEX, WashSaleMode.EXACT_MIP):
        # T-07a: forced full sale -> $734.40 exact, gap = $0.00, mode = EXACT_BINARY_MILP
        res_full = run_optimization(rd, _make_cfg(ws_mode, [0.0, 0.0]), tax_lots=lots_df, recent_trades=recent_t07)
        assert res_full.tax_audit["conflicted_lot_count"] == 1
        assert res_full.tax_audit["partial_disallowance_mode"] == "EXACT_BINARY_MILP"
        assert res_full.tax_audit["partial_disallowance_fallback_triggered"] is False
        assert res_full.kpis["conflicted_lot_count"] == 1
        assert res_full.kpis["partial_disallowance_fallback_triggered"] is False
        assert abs(res_full.tax_audit["net_tax_alpha_usd"] - 734.40) < 1.0
        assert abs(res_full.tax_audit["objective_vs_exact_gap_usd"]) < 1e-4

        # T-07b: forced partial 50 sh sale (w_t0 = 0.05) -> $122.40 exact, gap = $0.00 (NO 3x chord overstatement!)
        res_50 = run_optimization(rd, _make_cfg(ws_mode, [0.05, 0.05]), tax_lots=lots_df, recent_trades=recent_t07)
        assert res_50.tax_audit["partial_disallowance_mode"] == "EXACT_BINARY_MILP"
        assert abs(res_50.tax_audit["net_tax_alpha_usd"] - 122.40) < 1.0
        assert abs(res_50.tax_audit["objective_tax_value_usd"] - 122.40) < 1.0
        assert abs(res_50.tax_audit["objective_vs_exact_gap_usd"]) < 1e-4

        # T-07c: forced partial 20 sh sale (w_t0 = 0.08 -> sold 20 sh < 40 rep) -> $0.00 exact, $0.00 objective, gap = $0.00
        res_20 = run_optimization(rd, _make_cfg(ws_mode, [0.08, 0.08]), tax_lots=lots_df, recent_trades=recent_t07)
        assert res_20.tax_audit["partial_disallowance_mode"] == "EXACT_BINARY_MILP"
        assert abs(res_20.tax_audit["net_tax_alpha_usd"]) < 1e-4
        assert abs(res_20.tax_audit["objective_tax_value_usd"]) < 1e-4
        assert abs(res_20.tax_audit["objective_vs_exact_gap_usd"]) < 1e-4

    # 2. Cap fallback: max_mip_lots=0 with 1 conflicted lot -> ZERO_BENEFIT_FALLBACK logged in tax_audit, kpis, warnings
    res_cap_fb = run_optimization(rd, _make_cfg(WashSaleMode.TWO_PASS_CONVEX, [0.0, 0.0], max_mip_lots=0), tax_lots=lots_df, recent_trades=recent_t07)
    assert res_cap_fb.tax_audit["conflicted_lot_count"] == 1
    assert res_cap_fb.tax_audit["partial_disallowance_mode"] == "ZERO_BENEFIT_FALLBACK"
    assert res_cap_fb.tax_audit["partial_disallowance_fallback_triggered"] is True
    assert "EXCEEDED_MAX_CONFLICTED_LOTS" in str(res_cap_fb.tax_audit["partial_disallowance_fallback_reason"])
    assert res_cap_fb.kpis["conflicted_lot_count"] == 1
    assert res_cap_fb.kpis["partial_disallowance_fallback_triggered"] is True
    assert abs(res_cap_fb.tax_audit["objective_tax_value_usd"]) < 1e-4
    assert abs(res_cap_fb.tax_audit["exact_tax_value_usd"] - 734.40) < 1.0
    assert abs(res_cap_fb.tax_audit["objective_vs_exact_gap_usd"] - (-734.40)) < 1.0
    assert any("Partial-disallowance binary MILP fell back" in w for w in res_cap_fb.warnings)

    # 3. Time-budget fallback: time_limit=0.0 -> ZERO_BENEFIT_FALLBACK with TIME_LIMIT_EXCEEDED
    res_time_fb = run_optimization(rd, _make_cfg(WashSaleMode.TWO_PASS_CONVEX, [0.0, 0.0], time_limit=0.0), tax_lots=lots_df, recent_trades=recent_t07)
    assert res_time_fb.tax_audit["partial_disallowance_mode"] == "ZERO_BENEFIT_FALLBACK"
    assert res_time_fb.tax_audit["partial_disallowance_fallback_triggered"] is True
    assert "TIME_LIMIT_EXCEEDED" in str(res_time_fb.tax_audit["partial_disallowance_fallback_reason"])

    # 4. Short-side conflicted loss lot (T-09a) end-to-end in ACTIVE_EXTENSION + TWO_PASS_CONVEX
    lots_short = pd.DataFrame(
        [{"lot_id": "S_OLD", "ticker": t0, "side": "SHORT", "shares": 100.0, "cost_basis": 80.0, "acquired_date": "2026-08-22"}]
        + [
            {"lot_id": f"{rd.tickers[i]}_L", "ticker": rd.tickers[i], "side": "LONG", "shares": 11_000.0 / float(rd.last_close[i]), "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-01-10"}
            for i in range(1, 11)
        ]
    )
    rec_short = pd.DataFrame([
        {"trade_date": "2026-11-08", "ticker": t0, "side": "SHORT_OPEN", "shares": 30.0, "price": 95.0, "lot_id": "RS1", "still_held": True},
    ])
    cfg_short = OptimizationConfig(
        name="partial_ws_short",
        nav_usd=nav,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(
            book_type=BookType.ACTIVE_EXTENSION,
            net_exposure_min=1.0,
            net_exposure_max=1.0,
            gross_exposure_max=1.60,
            max_short_exposure=0.30,
            max_weight=0.20,
            max_short_weight=0.15,
            asset_bounds={t0: [0.0, 0.0]},
        ),
        costs=CostConfig(enable_linear_tc=False, enable_borrow_cost=False),
        tax=TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, wash_sale_mode=WashSaleMode.TWO_PASS_CONVEX),
    )
    res_s = run_optimization(rd, cfg_short, tax_lots=lots_short, recent_trades=rec_short)
    assert res_s.tax_audit["conflicted_lot_count"] == 1
    assert res_s.tax_audit["partial_disallowance_mode"] == "EXACT_BINARY_MILP"
    assert res_s.tax_audit["partial_disallowance_fallback_triggered"] is False
    assert abs(res_s.tax_audit["net_tax_alpha_usd"] - 571.20) < 1.0
    assert abs(res_s.tax_audit["objective_vs_exact_gap_usd"]) < 1e-4
