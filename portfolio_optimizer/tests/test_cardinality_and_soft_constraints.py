"""Unit tests for Cardinality (2-Stage Convex Polish + MIP Candidate Pool), Soft Constraints, and Elastic Relaxation."""

from __future__ import annotations

import numpy as np

from portfolio_optimizer import (
    AlphaConfig,
    BenchmarkType,
    BookType,
    CardinalityConfig,
    CardinalityMode,
    ConstraintConfig,
    ConstraintPriority,
    CostConfig,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    run_optimization,
)


def test_cardinality_two_stage_convex_polish(synthetic_risk_data):
    rd = synthetic_risk_data
    cfg = OptimizationConfig(
        name="card_polish",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(
            book_type=BookType.LONG_ONLY,
            max_weight=0.10,
            locked_weights={"STK10": 0.05},
        ),
        costs=CostConfig(enable_linear_tc=False),
        cardinality=CardinalityConfig(
            mode=CardinalityMode.CONVEX_POLISH,
            max_names=18,
            min_holding_weight=0.015,
            reweighted_l1_iters=1,
        ),
        alpha=AlphaConfig(source="factor_composite", factor_weights={"Value": 0.5, "Profitability": 0.5}, alpha_scale=0.03),
    )
    res = run_optimization(rd, cfg)
    held = res.w_opt[res.w_opt > 1e-6]
    assert len(held) <= 18
    assert float(np.min(held)) >= 0.015 - 1e-5
    assert abs(float(res.w_opt[rd.ticker_to_idx["STK10"]]) - 0.05) < 1e-5


def test_cardinality_exact_mip_candidate_pool(synthetic_risk_data):
    rd = synthetic_risk_data
    cfg = OptimizationConfig(
        name="card_mip",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.12),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=2.0),
        cardinality=CardinalityConfig(
            mode=CardinalityMode.MIP_CANDIDATE_POOL,
            max_names=15,
            min_holding_weight=0.02,
            mip_candidate_pool=60,
        ),
        alpha=AlphaConfig(source="factor_composite", factor_weights={"Momentum": 0.5, "Value": 0.5}, alpha_scale=0.04),
    )
    res = run_optimization(rd, cfg)
    assert "MIP" in res.solver_used
    held = res.w_opt[res.w_opt > 1e-6]
    assert len(held) <= 15
    assert float(np.min(held)) >= 0.02 - 1e-5
    assert abs(float(np.sum(res.w_opt)) - 1.0) < 1e-5


def test_soft_constraint_hierarchy_and_infeasible_elastic_fallback(synthetic_risk_data):
    rd = synthetic_risk_data
    # Deliberately impossible HARD sector constraint:
    # Technology has only ~11 stocks in synthetic_risk_data, max_weight = 0.04 => max possible Tech weight ~0.44 < 0.70!
    cfg = OptimizationConfig(
        name="elastic_conflict",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=2.0, risk_aversion_active_specific=2.0),
        constraints=ConstraintConfig(
            book_type=BookType.LONG_ONLY,
            max_weight=0.04,
            sector_bounds={"Information Technology": [0.70, 0.90]},
            auto_relax_on_infeasible=True,
        ),
        costs=CostConfig(enable_linear_tc=False),
        alpha=AlphaConfig(source="factor_composite", factor_weights={"Momentum": 1.0}, alpha_scale=0.03),
    )
    res = run_optimization(rd, cfg)
    assert res.used_elastic_relaxation is True
    assert abs(float(np.sum(res.w_opt)) - 1.0) < 1e-4

    # Report must identify the exact violated sector constraint and non-zero slack
    rep = res.constraints_report
    tech_row = rep[rep["constraint"].str.contains("Sector Abs Min: Information Technology")]
    assert len(tech_row) == 1
    assert float(tech_row["slack_used"].iloc[0]) > 0.15
    assert float(tech_row["violation"].iloc[0]) > 0.15

    # Explicit SOFT constraint test (no auto-relax fallback needed)
    cfg_soft = OptimizationConfig.from_dict(cfg.to_dict())
    cfg_soft.constraints.priorities["sector"] = ConstraintPriority.SOFT_LOW.value
    res_soft = run_optimization(rd, cfg_soft)
    assert res_soft.used_elastic_relaxation is False
    tech_soft = res_soft.constraints_report[res_soft.constraints_report["constraint"].str.contains("Sector Abs Min: Information Technology")]
    assert float(tech_soft["slack_used"].iloc[0]) > 0.15
