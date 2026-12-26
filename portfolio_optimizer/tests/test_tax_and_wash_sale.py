"""Unit tests for Tax-Lot selection (ST vs LT), capital gain budgets, and IRS §1091 CIK wash-sale enforcement."""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_optimizer import (
    BenchmarkType,
    BookType,
    ConstraintConfig,
    CostConfig,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    TaxConfig,
    WashSaleMode,
    run_optimization,
)


def test_lot_selection_prefers_st_loss_over_lt_loss_and_avoids_st_gain(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 10_000_000.0
    px_stk04 = float(rd.last_close[rd.ticker_to_idx["STK04"]])
    px_stk05 = float(rd.last_close[rd.ticker_to_idx["STK05"]])

    # STK04 has TWO loss lots of equal -20% loss: one ST (37% tax benefit), one LT (20% tax benefit)
    # STK05 has TWO gain lots of equal +50% gain: one ST (37% tax drag), one LT (20% tax drag)
    # Rest of portfolio spread across STK06..STK25 at flat basis
    rows = [
        {"lot_id": "STK04_ST_LOSS", "ticker": "STK04", "weight": 0.04, "cost_basis": px_stk04 * 1.25, "acquired_date": "2026-08-01"},
        {"lot_id": "STK04_LT_LOSS", "ticker": "STK04", "weight": 0.04, "cost_basis": px_stk04 * 1.25, "acquired_date": "2024-01-10"},
        {"lot_id": "STK05_ST_GAIN", "ticker": "STK05", "weight": 0.04, "cost_basis": px_stk05 * 0.50, "acquired_date": "2026-08-01"},
        {"lot_id": "STK05_LT_GAIN", "ticker": "STK05", "weight": 0.04, "cost_basis": px_stk05 * 0.50, "acquired_date": "2024-01-10"},
    ]
    for i in range(6, 27):
        t = rd.tickers[i]
        px = float(rd.last_close[i])
        rows.append({"lot_id": f"{t}_FLAT", "ticker": t, "weight": 0.04, "cost_basis": px, "acquired_date": "2025-01-01"})

    lots_df = pd.DataFrame(rows)

    # Cap STK04 at 0.04 (must sell 0.04) and cap STK05 at 0.04 (must sell 0.04)
    cfg = OptimizationConfig(
        name="lot_order_test",
        nav_usd=nav,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=5.0, risk_aversion_active_specific=5.0),
        constraints=ConstraintConfig(
            book_type=BookType.LONG_ONLY,
            max_weight=0.10,
            asset_bounds={"STK04": [0.04, 0.04], "STK05": [0.04, 0.04]},
        ),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=2.0),
        tax=TaxConfig(enabled=True, st_tax_rate=0.37, lt_tax_rate=0.20, tax_aversion=2.0),
    )
    res = run_optimization(rd, cfg, tax_lots=lots_df)
    lt = res.tax_audit["tax_lots_trades"].set_index("lot_id")

    # Must sell the ST loss lot of STK04 (NOT the LT loss lot)
    assert "STK04_ST_LOSS" in lt.index
    assert float(lt.loc["STK04_ST_LOSS", "sell_weight"]) > 0.039
    assert ("STK04_LT_LOSS" not in lt.index) or float(lt.loc["STK04_LT_LOSS", "sell_weight"]) < 1e-5

    # Must sell the LT gain lot of STK05 (NOT the high-tax ST gain lot)
    assert "STK05_LT_GAIN" in lt.index
    assert float(lt.loc["STK05_LT_GAIN", "sell_weight"]) > 0.039
    assert ("STK05_ST_GAIN" not in lt.index) or float(lt.loc["STK05_ST_GAIN", "sell_weight"]) < 1e-5
    assert res.tax_audit["audit_passed"]


def test_30d_lookback_wash_sale_blocks_both_googl_and_goog(synthetic_risk_data):
    rd = synthetic_risk_data
    # Give GOOG and GOOGL huge positive alpha so optimizer desperately wants to buy both
    alpha = np.zeros(rd.n_assets, dtype=np.float64)
    alpha[rd.ticker_to_idx["GOOG"]] = 0.25
    alpha[rd.ticker_to_idx["GOOGL"]] = 0.25

    # Recent loss sale of GOOGL 10 days before as_of_date (2026-11-20)
    recent_sales = pd.DataFrame([{"ticker": "GOOGL", "sale_date": "2026-11-10"}])

    # Initial portfolio holds zero GOOG/GOOGL
    w0 = np.zeros(rd.n_assets)
    w0[4:24] = 0.05

    cfg = OptimizationConfig(
        name="ws_30d_lookback",
        nav_usd=10_000_000.0,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=1.0, risk_aversion_active_specific=1.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=False),
        tax=TaxConfig(enabled=True, enforce_wash_sale_30d=True),
    )
    res = run_optimization(rd, cfg, initial_weights=w0, custom_alpha=alpha, recent_loss_sales=recent_sales)

    assert res.w_opt[rd.ticker_to_idx["GOOGL"]] < 1e-8
    assert res.w_opt[rd.ticker_to_idx["GOOG"]] < 1e-8
    assert res.tax_audit["audit_passed"] is True
    lock_df = res.tax_audit["wash_sale_lockout_30d"]
    assert "CIK:0001652044" in set(lock_df["wash_sale_group_id"])


def test_same_rebalance_cross_cik_wash_sale_guard_both_modes(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 10_000_000.0
    px_googl = float(rd.last_close[rd.ticker_to_idx["GOOGL"]])

    # Portfolio holds 10% GOOGL at a steep ST loss (-30%) + 90% spread across 18 other stocks
    rows = [
        {"lot_id": "GOOGL_LOSS", "ticker": "GOOGL", "weight": 0.10, "cost_basis": px_googl * 1.43, "acquired_date": "2026-09-15"},
    ]
    for i in range(4, 22):
        t = rd.tickers[i]
        rows.append({"lot_id": f"{t}_L1", "ticker": t, "weight": 0.05, "cost_basis": float(rd.last_close[i]), "acquired_date": "2024-05-01"})
    lots_df = pd.DataFrame(rows)

    # Benchmark has 10% weight in GOOG (identical exposures to GOOGL!) so naive optimizer would harvest GOOGL loss & buy GOOG!
    bm = np.zeros(rd.n_assets)
    bm[rd.ticker_to_idx["GOOG"]] = 0.10
    bm[4:22] = 0.05

    for ws_mode in (WashSaleMode.TWO_PASS_CONVEX, WashSaleMode.EXACT_MIP):
        cfg = OptimizationConfig(
            name=f"ws_same_rebal_{ws_mode.value}",
            nav_usd=nav,
            benchmark_type=BenchmarkType.CUSTOM,
            objective=ObjectiveConfig(mode=ObjectiveMode.TAX_LOSS_HARVEST, risk_aversion_active_factor=4.0, risk_aversion_active_specific=4.0),
            constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
            costs=CostConfig(enable_linear_tc=True, linear_tc_bps=2.0),
            tax=TaxConfig(
                enabled=True,
                st_tax_rate=0.37,
                lt_tax_rate=0.20,
                tax_aversion=2.0,
                enforce_wash_sale_30d=True,
                wash_sale_mode=ws_mode,
            ),
        )
        res = run_optimization(rd, cfg, benchmark_weights=bm, tax_lots=lots_df)
        assert res.tax_audit["audit_passed"] is True
        assert len(res.tax_audit["violations"]) == 0

        # Verify: cannot simultaneously sell GOOGL loss lot AND buy GOOG or GOOGL
        lt = res.tax_audit["tax_lots_trades"]
        sold_googl = float(lt.loc[lt["ticker"] == "GOOGL", "sell_weight"].sum()) if not lt.empty else 0.0
        bought_goog = float(res.w_opt[rd.ticker_to_idx["GOOG"]])
        assert not (sold_googl > 1e-6 and bought_goog > 1e-6)
        # In TLH mode with huge ST loss, it should harvest GOOGL and lock GOOG to 0 (and produce positive tax alpha!)
        if sold_googl > 1e-6:
            assert bought_goog < 1e-7
            assert res.tax_audit["net_tax_alpha_usd"] > 0
            assert "CIK:0001652044" in set(res.tax_audit["wash_sale_lockout_30d"]["wash_sale_group_id"])
