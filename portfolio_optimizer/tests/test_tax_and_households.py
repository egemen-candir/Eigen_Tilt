"""Hand-worked acceptance tests for O1 (short tax lots), O2 (§1259 constructive sales), O3 (partial §1091 wash sales & IRA trap), O4 (households), and O7 (NIIT & holding-period boundaries)."""

from __future__ import annotations

from datetime import date
import io

import numpy as np
import pandas as pd

from portfolio_optimizer import (
    AccountSpec,
    AccountType,
    BenchmarkType,
    BookType,
    ConstraintConfig,
    CostConfig,
    HouseholdSpec,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    OutsideHolding,
    TaxConfig,
    anniversary_date,
    compute_loss_benefit_multiplier,
    is_long_term,
    run_optimization,
    solve_household,
)


# ------------------------------------------------------------------
# O7: NIIT Defaults & Exact IRC §1222 Holding-Period Boundary Cases
# ------------------------------------------------------------------
def test_o7_niit_defaults_and_calendar_anniversary_boundaries():
    cfg = TaxConfig()
    assert abs(cfg.st_tax_rate - 0.408) < 1e-12
    assert abs(cfg.lt_tax_rate - 0.238) < 1e-12

    # Standard non-leap year: bought 2025-06-15 -> anniversary 2026-06-15
    acq = date(2025, 6, 15)
    assert anniversary_date(acq) == date(2026, 6, 15)
    assert is_long_term(acq, date(2026, 6, 14)) is False  # day before anniversary -> ST
    assert is_long_term(acq, date(2026, 6, 15)) is False  # day of anniversary -> ST
    assert is_long_term(acq, date(2026, 6, 16)) is True   # day after anniversary -> LT

    # Spanning leap year (2024 has 366 days!): bought 2023-06-15 -> 2024-06-15 is 366 days yet STILL ST!
    acq_leap_span = date(2023, 6, 15)
    assert (date(2024, 6, 15) - acq_leap_span).days == 366
    assert is_long_term(acq_leap_span, date(2024, 6, 15)) is False
    assert is_long_term(acq_leap_span, date(2024, 6, 16)) is True

    # Leap-day purchase (Feb 29, 2024) per Rev. Rul. 66-7: anniversary is Feb 28, 2025 -> LT starts Mar 1, 2025
    acq_feb29 = date(2024, 2, 29)
    assert anniversary_date(acq_feb29) == date(2025, 2, 28)
    assert is_long_term(acq_feb29, date(2025, 2, 27)) is False  # day before anniversary -> ST
    assert is_long_term(acq_feb29, date(2025, 2, 28)) is False  # day of anniversary -> ST
    assert is_long_term(acq_feb29, date(2025, 3, 1)) is True    # day after anniversary -> LT


# ------------------------------------------------------------------
# O1: Hand-Worked Short-Side Tax Lots (Loss Cover, Gain Cover, Partial Multi-Lot)
# ------------------------------------------------------------------
def test_o1_short_tax_lots_hand_worked_loss_gain_and_partial_cover(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 1_000_000.0
    # Use STK06 (price P), STK07 (price P2), STK08 (price P3)
    p6 = float(rd.last_close[rd.ticker_to_idx["STK06"]])
    p7 = float(rd.last_close[rd.ticker_to_idx["STK07"]])
    p8 = float(rd.last_close[rd.ticker_to_idx["STK08"]])

    # Hand-worked cases:
    # 1) STK06 short opened at 0.80 * p6 (rallied -> unrealized LOSS of -20% * current_mv = -$10,000 on $50,000 short)
    #    Cover 100% -> expected realized = -$10,000.00, character = ST, tax_alpha = +$4,080.00 (at 40.8%)
    # 2) STK07 short opened at 1.25 * p7 (fell -> unrealized GAIN of +25% * current_mv = +$12,500 on $50,000 short)
    #    Force full cover (recall) -> expected realized = +$12,500.00, character = ST, tax_impact = +$5,100.00
    # 3) STK08 has TWO short lots of $50,000 each ($100,000 total short = -10% weight):
    #    - Lot A opened at 0.85 * p8 -> LOSS of -$7,500 (unit_gain = -0.15)
    #    - Lot B opened at 1.20 * p8 -> GAIN of +$10,000 (unit_gain = +0.20)
    #    Force STK08 short to -5% ($50,000, covering $50,000): optimizer MUST cover Lot A (the -$7,500 loss lot) first!
    sh6 = 50_000.0 / p6
    sh7 = 50_000.0 / p7
    sh8 = 50_000.0 / p8

    rows = [
        {"lot_id": "S6_LOSS", "ticker": "STK06", "side": "SHORT", "shares": sh6, "cost_basis": p6 * 0.80, "acquired_date": "2024-01-10"},
        {"lot_id": "S7_GAIN", "ticker": "STK07", "side": "SHORT", "shares": sh7, "cost_basis": p7 * 1.25, "acquired_date": "2024-01-10"},
        {"lot_id": "S8_LOSS_LOT", "ticker": "STK08", "side": "SHORT", "shares": sh8, "cost_basis": p8 * 0.85, "acquired_date": "2026-06-01"},
        {"lot_id": "S8_GAIN_LOT", "ticker": "STK08", "side": "SHORT", "shares": sh8, "cost_basis": p8 * 1.20, "acquired_date": "2026-06-01"},
    ]
    # Long leg (120% across STK10..STK29 at flat basis)
    for i in range(10, 30):
        t = rd.tickers[i]
        px = float(rd.last_close[i])
        rows.append({"lot_id": f"{t}_L", "ticker": t, "side": "LONG", "shares": 60_000.0 / px, "cost_basis": px, "acquired_date": "2024-01-10"})
    lots_df = pd.DataFrame(rows)

    cfg = OptimizationConfig(
        name="o1_short_lots",
        nav_usd=nav,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=4.0, risk_aversion_active_specific=4.0),
        constraints=ConstraintConfig(
            book_type=BookType.ACTIVE_EXTENSION,
            net_exposure_min=1.0,
            net_exposure_max=1.0,
            gross_exposure_max=1.60,
            max_short_exposure=0.30,
            max_weight=0.10,
            max_short_weight=0.10,
            # Force exact covers on STK06 (to 0), STK07 (recall -> 0), STK08 (from -0.10 to -0.05 -> partial 50% cover)
            asset_bounds={"STK06": [0.0, 0.0], "STK08": [-0.05, -0.05]},
            recalled_tickers=["STK07"],
        ),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=1.0, enable_borrow_cost=False),
        tax=TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, tax_aversion=2.0),
    )

    res = run_optimization(rd, cfg, tax_lots=lots_df)
    lt = res.tax_audit["tax_lots_trades"].set_index("lot_id")

    # Case 1: S6_LOSS covered at exact -$10,000 ST loss (even though acquired in 2024 -> IRC §1233 forces ST!)
    assert "S6_LOSS" in lt.index
    assert lt.loc["S6_LOSS", "term"] == "ST"
    assert abs(float(lt.loc["S6_LOSS", "realized_gain_usd"]) - (-10_000.0)) < 5.0
    assert abs(float(lt.loc["S6_LOSS", "tax_alpha_usd"]) - 4_080.0) < 5.0

    # Case 2: S7_GAIN forced cover via recall at exact +$12,500 ST gain
    assert "S7_GAIN" in lt.index
    assert lt.loc["S7_GAIN", "term"] == "ST"
    assert abs(float(lt.loc["S7_GAIN", "realized_gain_usd"]) - 12_500.0) < 5.0
    assert abs(float(lt.loc["S7_GAIN", "tax_impact_usd"]) - 5_100.0) < 5.0

    # Case 3: Partial cover of STK08 (-0.10 -> -0.05) MUST cover S8_LOSS_LOT (-$7,500) and leave S8_GAIN_LOT untouched!
    assert "S8_LOSS_LOT" in lt.index
    assert abs(float(lt.loc["S8_LOSS_LOT", "realized_gain_usd"]) - (-7_500.0)) < 5.0
    assert ("S8_GAIN_LOT" not in lt.index) or float(lt.loc["S8_GAIN_LOT", "sell_weight"]) < 1e-5

    # statutory: short_gain_always_st=False path removed; legacy JSON containing the old key loads safely and still enforces ST
    raw_legacy = cfg.to_dict()
    raw_legacy["tax"]["short_gain_always_st"] = False
    cfg_leg = OptimizationConfig.from_dict(raw_legacy)
    assert not hasattr(cfg_leg.tax, "short_gain_always_st")
    res_leg = run_optimization(rd, cfg_leg, tax_lots=lots_df)
    lt_leg = res_leg.tax_audit["tax_lots_trades"].set_index("lot_id")
    assert lt_leg.loc["S6_LOSS", "term"] == "ST"
    assert lt_leg.loc["S7_GAIN", "term"] == "ST"


# ------------------------------------------------------------------
# O2: Hand-Worked IRC §1259 Constructive-Sale Guard (Both Directions + Outside Holding)
# ------------------------------------------------------------------
def test_o2_constructive_sale_1259_both_directions_and_outside_holding(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 2_000_000.0
    p_googl = float(rd.last_close[rd.ticker_to_idx["GOOGL"]])
    p_stk15 = float(rd.last_close[rd.ticker_to_idx["STK15"]])

    # Account holds an appreciated SHORT in STK15 (open_price = 1.40 * p -> unrealized gain!)
    # Household OUTSIDE holding has an appreciated LONG in GOOGL (shares=100, basis=0.50*p -> blocks shorting BOTH GOOGL and GOOG!)
    lots_df = pd.DataFrame(
        [
            {"lot_id": "S15_APP", "ticker": "STK15", "side": "SHORT", "shares": 80_000.0 / p_stk15, "cost_basis": p_stk15 * 1.40, "acquired_date": "2026-07-01"},
        ]
        + [
            {"lot_id": f"{rd.tickers[i]}_L", "ticker": rd.tickers[i], "side": "LONG", "shares": 104_000.0 / float(rd.last_close[i]), "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-01-10"}
            for i in range(16, 36)
        ]
    )

    # Give GOOG/GOOGL massive negative alpha (wants to short) and STK15 massive positive alpha (wants to buy long)
    alpha = np.zeros(rd.n_assets)
    alpha[rd.ticker_to_idx["GOOG"]] = -0.60
    alpha[rd.ticker_to_idx["GOOGL"]] = -0.60
    alpha[rd.ticker_to_idx["STK15"]] = +0.60

    cfg = OptimizationConfig(
        name="o2_cs_test",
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
        household_id="HH_CS",
        accounts=[
            AccountSpec(
                account_id="ACC_TAX",
                name="Taxable 130/30",
                account_type=AccountType.TAXABLE,
                nav_usd=nav,
                config=cfg,
                tax_lots=lots_df,
                custom_alpha=alpha,
            )
        ],
        outside_holdings=[
            OutsideHolding(ticker="GOOGL", shares=100.0, cost_basis=p_googl * 0.50, side="LONG", account_label="LEGACY_TRUST"),
        ],
    )

    hh_res = solve_household(rd, hh)
    res = hh_res.account_results["ACC_TAX"]

    # Direction 1: Outside appreciated long GOOGL strictly blocks shorting BOTH GOOGL and GOOG!
    assert res.w_opt[rd.ticker_to_idx["GOOGL"]] >= -1e-7
    assert res.w_opt[rd.ticker_to_idx["GOOG"]] >= -1e-7
    # Direction 2: Appreciated short STK15 strictly blocks opening a new long in STK15!
    assert res.w_opt[rd.ticker_to_idx["STK15"]] <= 1e-7

    # Reported explicitly in constraints_report with reason
    cs_rows = res.constraints_report[res.constraints_report["group"] == "constructive_sale"]
    assert any("GOOG" in c for c in cs_rows["constraint"])
    assert any("STK15" in c for c in cs_rows["constraint"])
    assert any("LEGACY_TRUST" in r for r in cs_rows["reason"])
    assert res.tax_audit["audit_passed"] is True


# ------------------------------------------------------------------
# O3: Partial Wash-Sale Disallowance (30d Before), Basis Ledger, Short §1091(e), & IRA Trap
# ------------------------------------------------------------------
def test_o3_partial_wash_sale_disallowance_and_basis_ledger(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 1_000_000.0
    p_googl = float(rd.last_close[rd.ticker_to_idx["GOOGL"]])
    p_goog = float(rd.last_close[rd.ticker_to_idx["GOOG"]])

    # Hand-worked case:
    # Account holds 400 shares of GOOGL bought 2026-06-01 at $300/sh (p_googl = $265 -> -$35/sh loss = -$14,000 total loss)
    # 10 days ago (2026-11-10), household bought 100 replacement shares of GOOG (same CIK!) at $260/sh (still held)
    # Sell all 400 shares of GOOGL ->
    #   Disallowed shares = min(400, 100) = 100 shares -> Disallowed loss = 100 * $35 = $3,500
    #   Allowed shares    = 400 - 100     = 300 shares -> Allowed loss    = 300 * $35 = $10,500
    #   Replacement lot GOOG basis adjusted from $260 -> $260 + $35 = $295/sh, holding period tacked!
    googl_mv = 400.0 * p_googl
    rest_mv = nav - googl_mv
    rows = [
        {"lot_id": "GOOGL_L1", "ticker": "GOOGL", "side": "LONG", "shares": 400.0, "cost_basis": p_googl + 35.0, "acquired_date": "2026-06-01"},
    ]
    for i in range(10, 28):
        t = rd.tickers[i]
        px = float(rd.last_close[i])
        rows.append({"lot_id": f"{t}_L", "ticker": t, "side": "LONG", "shares": (rest_mv / 18.0) / px, "cost_basis": px, "acquired_date": "2024-01-10"})
    lots_df = pd.DataFrame(rows)

    recent_trades = pd.DataFrame(
        [
            {
                "ticker": "GOOG",
                "trade_date": "2026-11-10",
                "side": "BUY",
                "shares": 100.0,
                "price": p_goog - 4.0,
                "account_id": "JOINT_ACC",
                "account_type": "JOINT",
                "lot_id": "GOOG_REP_1",
                "still_held": True,
            }
        ]
    )

    cfg = OptimizationConfig(
        name="o3_partial_ws",
        nav_usd=nav,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(
            book_type=BookType.LONG_ONLY,
            max_weight=0.15,
            asset_bounds={"GOOGL": [0.0, 0.0]},  # Force full sale of the 400-share loss lot
        ),
        costs=CostConfig(enable_linear_tc=False),
        tax=TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, hard_block_prior_30d_buys=False),
    )

    res = run_optimization(rd, cfg, tax_lots=lots_df, recent_trades=recent_trades)
    lt = res.tax_audit["tax_lots_trades"].set_index("lot_id")
    ba = res.tax_audit["wash_sale_basis_adjustments"]

    assert abs(float(lt.loc["GOOGL_L1", "shares_sold"]) - 400.0) < 0.05
    assert abs(float(lt.loc["GOOGL_L1", "disallowed_shares"]) - 100.0) < 0.05
    assert abs(float(lt.loc["GOOGL_L1", "allowed_shares"]) - 300.0) < 0.05
    assert abs(float(lt.loc["GOOGL_L1", "disallowed_loss_usd"]) - 3_500.0) < 5.0
    assert abs(float(lt.loc["GOOGL_L1", "allowed_realized_gain_usd"]) - (-10_500.0)) < 5.0
    # Immediate tax alpha strictly on the 300 allowed shares ($10,500 * 40.8% = $4,284)
    assert abs(float(lt.loc["GOOGL_L1", "tax_alpha_usd"]) - (10_500.0 * 0.408)) < 5.0

    # Basis adjustment ledger: GOOG_REP_1 gets +$35/sh basis step-up and tacked holding period
    assert len(ba) == 1
    assert ba.iloc[0]["replacement_lot_id"] == "GOOG_REP_1"
    assert abs(float(ba.iloc[0]["basis_adjustment_per_share"]) - 35.0) < 0.05
    assert abs(float(ba.iloc[0]["adjusted_cost_basis"]) - (p_goog - 4.0 + 35.0)) < 0.05
    assert int(ba.iloc[0]["tacked_holding_days"]) == (date(2026, 11, 20) - date(2026, 6, 1)).days
    assert bool(ba.iloc[0]["permanent_disallowance"]) is False

    # Now test IRA replacement lot -> Rev. Rul. 2008-5 permanent disallowance + review desk exception!
    recent_ira = recent_trades.copy()
    recent_ira["account_id"] = "IRA_ACC"
    recent_ira["account_type"] = "IRA"
    res_ira = run_optimization(rd, cfg, tax_lots=lots_df, recent_trades=recent_ira)
    ba_ira = res_ira.tax_audit["wash_sale_basis_adjustments"]
    excs = res_ira.tax_audit["review_desk_exceptions"]
    assert bool(ba_ira.iloc[0]["permanent_disallowance"]) is True
    assert float(ba_ira.iloc[0]["basis_adjustment_per_share"]) == 0.0
    assert len(excs) == 1
    assert excs[0]["code"] == "IRA_WASH_SALE_PERMANENT_DISALLOWANCE"
    assert "permanently disallowed" in excs[0]["message"].lower()


def test_o3_short_side_wash_sale_30d_lookback_and_same_rebalance(synthetic_risk_data):
    rd = synthetic_risk_data
    # 1) 30d prior short loss cover on GOOGL -> blocks re-shorting BOTH GOOGL and GOOG
    recent_trades = pd.DataFrame(
        [{"ticker": "GOOGL", "trade_date": "2026-11-05", "side": "SHORT_COVER_LOSS", "shares": 200.0, "account_id": "TAX1", "account_type": "TAXABLE"}]
    )
    alpha = np.zeros(rd.n_assets)
    alpha[rd.ticker_to_idx["GOOG"]] = -0.50
    alpha[rd.ticker_to_idx["GOOGL"]] = -0.50

    cfg = OptimizationConfig(
        name="o3_short_ws",
        nav_usd=2_000_000.0,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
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
        tax=TaxConfig(enabled=True, enforce_wash_sale_30d=True),
    )
    res = run_optimization(rd, cfg, custom_alpha=alpha, recent_trades=recent_trades)
    assert res.w_opt[rd.ticker_to_idx["GOOGL"]] >= -1e-7
    assert res.w_opt[rd.ticker_to_idx["GOOG"]] >= -1e-7
    assert res.tax_audit["audit_passed"] is True


# ------------------------------------------------------------------
# O4: Multi-Account Household Sequential Solve (Taxable + Joint + IRA Trap Prevention)
# ------------------------------------------------------------------
def test_o4_household_sequential_taxable_joint_ira_blocks_ira_trap(synthetic_risk_data):
    rd = synthetic_risk_data
    nav_tax = 2_000_000.0
    nav_ira = 500_000.0
    p_googl = float(rd.last_close[rd.ticker_to_idx["GOOGL"]])

    # Taxable account holds 10% GOOGL at deep ST loss (-30%) and harvests it
    tax_lots = pd.DataFrame(
        [{"lot_id": "T_GOOGL_LOSS", "ticker": "GOOGL", "side": "LONG", "shares": (0.10 * nav_tax) / p_googl, "cost_basis": p_googl * 1.45, "acquired_date": "2026-09-01"}]
        + [
            {"lot_id": f"T_{rd.tickers[i]}", "ticker": rd.tickers[i], "side": "LONG", "shares": (0.05 * nav_tax) / float(rd.last_close[i]), "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-01-10"}
            for i in range(10, 28)
        ]
    )

    # IRA account wants to buy GOOG (massive +35% alpha!) -> MUST BE BLOCKED because Taxable just harvested GOOGL!
    ira_alpha = np.zeros(rd.n_assets)
    ira_alpha[rd.ticker_to_idx["GOOG"]] = 0.35
    ira_alpha[rd.ticker_to_idx["GOOGL"]] = 0.35

    cfg_tax = OptimizationConfig(
        name="hh_taxable",
        nav_usd=nav_tax,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=4.0, risk_aversion_active_specific=4.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=2.0),
        tax=TaxConfig(enabled=True),
    )
    cfg_ira = OptimizationConfig(
        name="hh_ira",
        nav_usd=nav_ira,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=False),
        tax=TaxConfig(enabled=False),
    )

    hh = HouseholdSpec(
        household_id="HH_3ACCT",
        accounts=[
            # Pass IRA first in list to verify sequential ordering automatically solves TAXABLE before IRA!
            AccountSpec(account_id="ACC_IRA", name="Traditional IRA", account_type=AccountType.IRA, nav_usd=nav_ira, config=cfg_ira, custom_alpha=ira_alpha),
            AccountSpec(account_id="ACC_TAX", name="Individual Taxable", account_type=AccountType.TAXABLE, nav_usd=nav_tax, config=cfg_tax, tax_lots=tax_lots),
        ],
        outside_realized_st_gain_usd=150_000.0,
        loss_carryforward_usd=0.0,
    )

    hh_res = solve_household(rd, hh)
    assert hh_res.solve_order == ["ACC_TAX", "ACC_IRA"]
    assert hh_res.audit_passed is True
    assert hh_res.household_kpis["loss_benefit_multiplier_applied"] == 1.0

    # Taxable harvested GOOGL
    tax_res = hh_res.account_results["ACC_TAX"]
    assert tax_res.kpis["net_tax_alpha_usd"] > 0.0

    # IRA strictly blocked from buying GOOG or GOOGL (zero IRA wash-sale trap!)
    ira_res = hh_res.account_results["ACC_IRA"]
    assert ira_res.w_opt[rd.ticker_to_idx["GOOG"]] < 1e-7
    assert ira_res.w_opt[rd.ticker_to_idx["GOOGL"]] < 1e-7

    # Verify C6 transparent loss_benefit_multiplier rule: 1.0 default (explicit ledger) + optional PV discount
    assert compute_loss_benefit_multiplier(0.0, 0.0, 500_000.0) == 1.0
    m_pv = compute_loss_benefit_multiplier(0.0, 0.0, 500_000.0, carryforward_discount_rate=0.05, carryforward_utilization_years=3.0)
    assert abs(m_pv - (1.0 / (1.05 ** 3))) < 1e-12
    assert not hh_res.tax_ledger_df.empty

def test_household_csv_tax_lots_propagate_cross_account_wash_sale_basis(synthetic_risk_data, tmp_path, monkeypatch):
    # statutory: account #2 supplies tax_lots as a CSV file path. Account #1's
    # GOOGL loss sale must still propagate the §1091(d) basis step-up (and
    # tacked acquired_date) into account #2's working lots before #2 solves.
    rd = synthetic_risk_data
    p_googl = float(rd.last_close[rd.ticker_to_idx["GOOGL"]])
    p_goog = float(rd.last_close[rd.ticker_to_idx["GOOG"]])
    nav_tax, nav_joint = 1_000_000.0, 500_000.0

    tax_lots = pd.DataFrame(
        [{"lot_id": "GOOGL_L1", "ticker": "GOOGL", "side": "LONG", "shares": 400.0,
          "cost_basis": p_googl + 35.0, "acquired_date": "2026-06-01"}]
        + [
            {"lot_id": f"{rd.tickers[i]}_L", "ticker": rd.tickers[i], "side": "LONG",
             "shares": ((nav_tax - 400.0 * p_googl) / 18.0) / float(rd.last_close[i]),
             "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-01-10"}
            for i in range(10, 28)
        ]
    )
    joint_lots = pd.DataFrame(
        [{"lot_id": "GOOG_REP_1", "ticker": "GOOG", "side": "LONG", "shares": 100.0,
          "cost_basis": p_goog - 4.0, "acquired_date": "2026-11-10"}]
        + [
            {"lot_id": f"J_{rd.tickers[i]}", "ticker": rd.tickers[i], "side": "LONG",
             "shares": ((nav_joint - 100.0 * (p_goog - 4.0)) / 18.0) / float(rd.last_close[i]),
             "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-01-10"}
            for i in range(10, 28)
        ]
    )
    csv_path = tmp_path / "joint_tax_lots.csv"
    joint_lots.to_csv(csv_path, index=False)

    cfg_tax = OptimizationConfig(
        name="csv_ws_tax",
        nav_usd=nav_tax,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15, asset_bounds={"GOOGL": [0.0, 0.0]}),
        costs=CostConfig(enable_linear_tc=False),
        tax=TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, hard_block_prior_30d_buys=False),
    )
    cfg_joint = OptimizationConfig(
        name="csv_ws_joint",
        nav_usd=nav_joint,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15, asset_bounds={"GOOG": [0.0, 0.0]}),
        costs=CostConfig(enable_linear_tc=False),
        tax=TaxConfig(enabled=True, st_tax_rate=0.408, lt_tax_rate=0.238, hard_block_prior_30d_buys=False),
    )
    hh = HouseholdSpec(
        household_id="HH_CSV_WS",
        accounts=[
            AccountSpec(account_id="ACC_TAX", name="Taxable", account_type=AccountType.TAXABLE,
                        nav_usd=nav_tax, config=cfg_tax, tax_lots=tax_lots),
            AccountSpec(account_id="ACC_JOINT", name="Joint", account_type=AccountType.JOINT,
                        nav_usd=nav_joint, config=cfg_joint, tax_lots=str(csv_path)),
        ],
    )
    # Capture ACC_JOINT's pre-solve tax_lots (the propagated working copy)
    # to assert the §1091(d) step-up and consumed_as_replacement flag reach
    # account #2 before it solves.
    captured_joint_lots: list[pd.DataFrame] = []
    import portfolio_optimizer.household as _hh_module

    _orig_run_optimization = _hh_module.run_optimization

    def _capturing_run_optimization(*args, **kwargs):
        if kwargs.get("account_id") == "ACC_JOINT" and isinstance(kwargs.get("tax_lots"), pd.DataFrame):
            captured_joint_lots.append(kwargs["tax_lots"].copy(deep=True))
        return _orig_run_optimization(*args, **kwargs)

    monkeypatch.setattr(
        "portfolio_optimizer.household.run_optimization", _capturing_run_optimization
    )

    hh_res = solve_household(rd, hh)
    assert hh_res.solve_order == ["ACC_TAX", "ACC_JOINT"]

    ba = hh_res.basis_adjustments_df
    assert not ba.empty
    row = ba[ba["replacement_lot_id"] == "GOOG_REP_1"].iloc[0]
    assert row["replacement_account_id"] == "ACC_JOINT"
    assert abs(float(row["adjusted_cost_basis"]) - (p_goog - 4.0 + 35.0)) < 0.05

    # Account #2 solved from the propagated working lot: adjusted basis and
    # tacked acquired_date (replacement date minus the sold lot's holding
    # period), not the CSV's original basis / 2026-11-10.
    joint_trades = hh_res.account_results["ACC_JOINT"].tax_audit["tax_lots_trades"]
    rep = joint_trades[joint_trades["lot_id"] == "GOOG_REP_1"].iloc[0]
    assert abs(float(rep["cost_basis"]) - (p_goog - 4.0 + 35.0)) < 0.05
    expected_tacked = (date(2026, 11, 10) - (date(2026, 11, 20) - date(2026, 6, 1))).isoformat()
    assert str(rep["acquired_date"])[:10] == expected_tacked
    assert abs(float(rep["realized_gain_usd"]) - 100.0 * (p_goog - (p_goog - 4.0 + 35.0))) < 5.0

    # Pre-solve working lots for ACC_JOINT: the §1091(d) adjusted basis and
    # consumed_as_replacement flag must already be present before #2 solves.
    assert len(captured_joint_lots) == 1
    pre_solve = captured_joint_lots[0]
    pre_row = pre_solve[pre_solve["lot_id"] == "GOOG_REP_1"].iloc[0]
    assert bool(pre_row["consumed_as_replacement"]) is True
    assert abs(float(pre_row["cost_basis"]) - (p_goog - 4.0 + 35.0)) < 0.05

    # Regression check for the file-like double-read: ACC_JOINT tax_lots as
    # io.BytesIO must complete without EmptyDataError and propagate the
    # same adjusted basis and consumed_as_replacement flag.
    captured_joint_lots.clear()
    hh_bytesio = HouseholdSpec(
        household_id="HH_CSV_WS_BYTESIO",
        accounts=[
            AccountSpec(account_id="ACC_TAX", name="Taxable", account_type=AccountType.TAXABLE,
                        nav_usd=nav_tax, config=cfg_tax, tax_lots=tax_lots),
            AccountSpec(account_id="ACC_JOINT", name="Joint", account_type=AccountType.JOINT,
                        nav_usd=nav_joint, config=cfg_joint,
                        tax_lots=io.BytesIO(csv_path.read_bytes())),
        ],
    )
    hh_res_bytesio = solve_household(rd, hh_bytesio)
    assert hh_res_bytesio.solve_order == ["ACC_TAX", "ACC_JOINT"]
    ba_bytesio = hh_res_bytesio.basis_adjustments_df
    assert not ba_bytesio.empty
    row_bytesio = ba_bytesio[ba_bytesio["replacement_lot_id"] == "GOOG_REP_1"].iloc[0]
    assert abs(float(row_bytesio["adjusted_cost_basis"]) - (p_goog - 4.0 + 35.0)) < 0.05
    assert len(captured_joint_lots) == 1
    pre_row_bytesio = captured_joint_lots[0][
        captured_joint_lots[0]["lot_id"] == "GOOG_REP_1"
    ].iloc[0]
    assert bool(pre_row_bytesio["consumed_as_replacement"]) is True
    assert abs(float(pre_row_bytesio["cost_basis"]) - (p_goog - 4.0 + 35.0)) < 0.05
