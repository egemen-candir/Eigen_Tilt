"""Unit tests for 130/30 Active Extension, Dollar/Beta-Neutral L/S, Short Crowding, DTC, and Liquidity caps."""

from __future__ import annotations

import numpy as np

from portfolio_optimizer import (
    AlphaConfig,
    BenchmarkType,
    BookType,
    ConstraintConfig,
    CostConfig,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    run_optimization,
)


def test_active_extension_130_30_book_and_crowding(synthetic_risk_data):
    rd = synthetic_risk_data
    # Give Extreme Squeeze names massive negative alpha to verify short block strictly holds
    alpha = np.linspace(0.04, -0.04, rd.n_assets)
    extreme_mask = rd.crowding_tier == "Extreme Squeeze Risk"
    alpha[extreme_mask] = -0.50

    cfg = OptimizationConfig(
        name="test_130_30",
        nav_usd=25_000_000.0,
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
            block_extreme_squeeze_shorts=True,
            max_crowded_short_pct=0.15,
            max_weighted_short_dtc=5.0,
            max_days_to_liquidate=2.0,
            adv_participation=0.10,
        ),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=4.0, enable_borrow_cost=True),
    )
    res = run_optimization(rd, cfg, custom_alpha=alpha)
    k = res.kpis

    assert abs(k["net_exposure"] - 1.0) < 1e-4
    assert k["gross_exposure"] <= 1.60 + 1e-4
    assert abs(k["short_exposure"]) <= 0.30 + 1e-4
    assert k["n_short"] > 0

    # Zero short exposure on Extreme Squeeze Risk tickers despite -50% alpha
    extreme_shorts = np.maximum(-res.w_opt[extreme_mask], 0.0)
    assert float(np.max(extreme_shorts)) < 1e-7

    # Crowded short % and weighted short DTC strictly respected
    assert k["crowded_short_pct"] <= 15.0 + 1e-2
    assert k["weighted_short_dtc"] <= 5.0 + 1e-2
    assert k["max_days_to_liquidate"] <= 2.0 + 1e-2


def test_beta_neutral_long_short_mandate(synthetic_risk_data):
    rd = synthetic_risk_data
    cfg = OptimizationConfig(
        name="test_beta_neutral_ls",
        nav_usd=50_000_000.0,
        benchmark_type=BenchmarkType.NONE,
        objective=ObjectiveConfig(
            mode=ObjectiveMode.ALPHA_MAX,
            risk_aversion_total_factor=4.0,
            risk_aversion_total_specific=2.0,
            risk_aversion_active_factor=0.0,
            risk_aversion_active_specific=0.0,
        ),
        constraints=ConstraintConfig(
            book_type=BookType.LONG_SHORT,
            net_exposure_min=-0.01,
            net_exposure_max=0.01,
            gross_exposure_max=2.00,
            max_short_exposure=1.01,
            beta_min=-0.03,
            beta_max=0.03,
            max_weight=0.06,
            max_short_weight=0.06,
            max_total_vol=0.08,
            block_extreme_squeeze_shorts=True,
            max_weighted_short_dtc=4.5,
        ),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=3.0, enable_borrow_cost=True),
        alpha=AlphaConfig(source="factor_composite", factor_weights={"Momentum": 0.5, "Profitability": 0.5}, alpha_scale=0.05),
    )
    res = run_optimization(rd, cfg)
    k = res.kpis

    assert -0.01 - 1e-4 <= k["net_exposure"] <= 0.01 + 1e-4
    assert -0.03 - 1e-4 <= k["beta_adjusted_net"] <= 0.03 + 1e-4
    assert k["gross_exposure"] <= 2.00 + 1e-4
    assert k["total_vol"] <= 0.08 + 1e-4
    assert k["n_long"] > 5 and k["n_short"] > 5
    assert k["weighted_short_dtc"] <= 4.5 + 1e-2
    assert res.reconciliation["total_vol_abs_diff"] < 1e-6
