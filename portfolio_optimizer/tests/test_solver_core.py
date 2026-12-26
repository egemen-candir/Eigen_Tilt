"""Unit tests for core low-rank conic solver, exact null-mode PSD root, Charnes-Cooper Max-IR, TC, and market impact."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from portfolio_optimizer import (
    AlphaConfig,
    BenchmarkType,
    BookType,
    ConstraintConfig,
    CostConfig,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    TaxConfig,
    build_proxy_benchmark,
    compute_transfer_coefficient,
    neutralize_alpha,
    parse_benchmark_csv,
    run_optimization,
)
from portfolio_optimizer.solver import compute_cost_vectors


def test_exact_null_mode_psd_and_reconciliation(synthetic_risk_data):
    rd = synthetic_risk_data
    assert rd.factor_cov_rank == rd.n_factors - 1
    assert abs(rd.factor_cov_min_eig) < 1e-13
    # Verify L @ L.T reproduces F to machine precision
    assert np.allclose(rd.L @ rd.L.T, rd.F, atol=1e-12)

    cfg = OptimizationConfig(
        name="min_te_test",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.MIN_TE),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.25),
        costs=CostConfig(enable_linear_tc=False),
    )
    res = run_optimization(rd, cfg)
    assert res.status in ("optimal", "optimal_inaccurate")
    assert res.reconciliation["total_vol_abs_diff"] < 1e-7
    assert res.reconciliation["active_te_abs_diff"] < 1e-7
    # Unconstrained MIN_TE replicating FULL_CAP should achieve ~0 TE
    assert res.kpis["active_te"] < 1e-4


def test_socp_tracking_error_and_vol_caps(synthetic_risk_data):
    rd = synthetic_risk_data
    cfg = OptimizationConfig(
        name="te_cap_test",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(
            mode=ObjectiveMode.ALPHA_MAX,
            risk_aversion_active_factor=0.5,
            risk_aversion_active_specific=0.5,
        ),
        constraints=ConstraintConfig(
            book_type=BookType.LONG_ONLY,
            max_weight=0.15,
            max_tracking_error=0.025,
        ),
        costs=CostConfig(enable_linear_tc=False),
        alpha=AlphaConfig(source="factor_composite", factor_weights={"Momentum": 0.6, "Value": 0.4}, alpha_scale=0.05),
    )
    res = run_optimization(rd, cfg)
    assert res.kpis["active_te"] <= 0.025 + 1e-5
    assert res.kpis["expected_active_alpha"] > 0.0

    # Test MIN_VOL strictly reduces total vol relative to benchmark
    cfg_mv = OptimizationConfig(
        name="min_vol_test",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.MIN_VOL),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=False),
    )
    res_mv = run_optimization(rd, cfg_mv)
    bm_vol = rd.portfolio_vol(res_mv.w_bm)
    assert res_mv.kpis["total_vol"] < bm_vol


def test_charnes_cooper_max_ir_and_transfer_coefficient(synthetic_risk_data):
    rd = synthetic_risk_data
    rng = np.random.default_rng(7)
    alpha = rng.normal(0.0, 0.03, size=rd.n_assets)

    cfg_ir = OptimizationConfig(
        name="max_ir_cc",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.MAX_IR),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=False),
    )
    res_ir = run_optimization(rd, cfg_ir, custom_alpha=alpha)
    assert "Charnes-Cooper" in res_ir.solver_used
    assert res_ir.kpis["ex_ante_ir"] > 0.3

    # Compare against fixed-lambda ALPHA_MAX across multiple risk aversions -> MAX_IR must dominate all
    for lam in (0.5, 2.0, 10.0):
        cfg_mv = OptimizationConfig(
            name=f"fixed_lam_{lam}",
            benchmark_type=BenchmarkType.FULL_CAP,
            objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=lam, risk_aversion_active_specific=lam),
            constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
            costs=CostConfig(enable_linear_tc=False),
        )
        res_mv = run_optimization(rd, cfg_mv, custom_alpha=alpha)
        assert res_ir.kpis["ex_ante_ir"] >= res_mv.kpis["ex_ante_ir"] - 1e-4

    # Verify Woodbury Transfer Coefficient == 1.000 on unconstrained active optimum
    sig_inv_a = rd.sigma_inv_times(alpha)
    ones = np.ones(rd.n_assets)
    sig_inv_1 = rd.sigma_inv_times(ones)
    mu = float(ones @ sig_inv_a) / float(ones @ sig_inv_1)
    wa_unconstrained = sig_inv_a - mu * sig_inv_1
    tc_unconstrained = compute_transfer_coefficient(rd, alpha, wa_unconstrained, budget_neutral=True)
    assert abs(tc_unconstrained - 1.0) < 1e-9


def test_power_cone_market_impact_and_etf_csv_parser(synthetic_risk_data):
    rd = synthetic_risk_data
    bm = build_proxy_benchmark(rd, BenchmarkType.FULL_CAP)

    cfg_no_mi = OptimizationConfig(
        name="no_mi",
        nav_usd=500_000_000.0,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=1.5, risk_aversion_active_specific=1.5),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=2.0, enable_market_impact=False),
        alpha=AlphaConfig(source="factor_composite", factor_weights={"Momentum": 1.0}, alpha_scale=0.04),
    )
    cfg_hi_mi = OptimizationConfig.from_dict(cfg_no_mi.to_dict())
    cfg_hi_mi.costs.enable_market_impact = True
    cfg_hi_mi.costs.market_impact_kappa = 0.40

    r0 = run_optimization(rd, cfg_no_mi, initial_weights=bm)
    r1 = run_optimization(rd, cfg_hi_mi, initial_weights=bm)
    assert r1.kpis["market_impact_bps"] > 0.0
    assert r1.kpis["turnover_1way"] < r0.kpis["turnover_1way"]

    # ETF holdings CSV percentage parsing + unmapped warning
    csv_bytes = b"Symbol,Weight (%)\nGOOGL,25.0%\nBRK.B,25.0%\nSTK05,50.0%\nUNKNOWN_ETF,5.0%\n"
    parsed = parse_benchmark_csv(csv_bytes, rd)
    assert abs(float(parsed["weights"].sum()) - 1.0) < 1e-12
    assert "UNKNOWN_ETF" in parsed["unmapped"]
    assert abs(float(parsed["weights"]["STK05"]) - 0.5) < 1e-12

    # Alpha neutralization removes sector & style exposure
    rng = np.random.default_rng(99)
    raw_a = rng.normal(0.0, 0.03, size=rd.n_assets)
    neut_a = neutralize_alpha(raw_a, rd, neutralize_market=True, neutralize_sectors=True, neutralize_styles=["Beta"])
    assert abs(float(neut_a.mean())) < 1e-12
    assert abs(float(rd.B[:, rd.factors.index("Beta")] @ neut_a)) < 1e-10


def test_market_impact_dollar_invariance_to_nav(synthetic_risk_data):
    rd = synthetic_risk_data
    costs = CostConfig(enable_linear_tc=False, enable_market_impact=True, market_impact_kappa=0.40)
    i = 10
    q = 100_000.0
    adv = max(float(rd.adv_usd_21d[i]), float(costs.adv_floor_usd))
    expected = float(costs.market_impact_kappa) * float(rd.total_vol_daily[i]) * q * np.sqrt(q / adv)
    dollar_costs = []

    for nav in (10_000_000.0, 100_000_000.0):
        _, mi_coeff, _, _, _ = compute_cost_vectors(rd, costs, nav_usd=nav)
        dollar_impact = nav * mi_coeff[i] * (q / nav) ** 1.5
        assert np.isclose(dollar_impact, expected, rtol=1e-12, atol=1e-8)
        dollar_costs.append(dollar_impact)

    assert np.isclose(dollar_costs[0], dollar_costs[1], rtol=1e-12, atol=1e-8)


def test_open23_same_cik_share_classes_never_opposite_sides(synthetic_risk_data):
    rd = deepcopy(synthetic_risk_data)
    rd.tickers[0] = "PBR"
    rd.tickers[1] = "PBR.A"
    rd.ticker_to_idx = {tk: i for i, tk in enumerate(rd.tickers)}
    rd.metadata.index = rd.tickers
    rd.specific_df.index = rd.tickers
    rd.metadata.loc[["PBR", "PBR.A"], "market_cap_usd"] = 1_000_000_000.0
    rd.metadata.loc[["PBR", "PBR.A"], "wash_sale_group_id"] = "CIK:0001652044"

    cfg = OptimizationConfig(
        name="open23_same_cik",
        nav_usd=10_000_000.0,
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=0.5, risk_aversion_active_specific=0.5),
        constraints=ConstraintConfig(
            book_type=BookType.ACTIVE_EXTENSION,
            net_exposure_min=1.0,
            net_exposure_max=1.0,
            gross_exposure_min=1.5,
            gross_exposure_max=1.6,
            min_long_exposure=1.25,
            max_long_exposure=1.30,
            min_short_exposure=0.25,
            max_short_exposure=0.30,
            max_weight=0.05,
            max_short_weight=0.05,
        ),
        costs=CostConfig(enable_linear_tc=False),
        tax=TaxConfig(enabled=True, enforce_constructive_sale_1259=True),
    )
    alpha = np.zeros(rd.n_assets, dtype=np.float64)
    alpha[0] = -0.30
    alpha[1] = 0.30

    result = run_optimization(rd, cfg, custom_alpha=alpha)
    assert result.status in ("optimal", "optimal_inaccurate")
    pbr, pbr_a = result.w_opt[0], result.w_opt[1]
    assert not ((pbr > 1e-6 and pbr_a < -1e-6) or (pbr < -1e-6 and pbr_a > 1e-6))

def test_max_sharpe_bailout_to_ratio_search_and_reference_rate(synthetic_risk_data):
    # statutory: with w0 == 0 (no initial weights) and linear TC enabled, the
    # Charnes-Cooper path must bail out to ratio-search, and the ratio-search
    # output must carry the resolved reference rate.
    rd = synthetic_risk_data
    rng = np.random.default_rng(7)
    alpha = rng.normal(0.0, 0.03, size=rd.n_assets)
    cfg = OptimizationConfig(
        name="max_sharpe_tc_bailout",
        benchmark_type=BenchmarkType.FULL_CAP,
        objective=ObjectiveConfig(mode=ObjectiveMode.MAX_SHARPE),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(
            enable_linear_tc=True,
            linear_tc_bps=5.0,
            use_risk_model_reference_rate=False,
            reference_rate=0.045,
        ),
    )
    res = run_optimization(rd, cfg, custom_alpha=alpha)
    assert res.status in ("optimal", "optimal_inaccurate")
    assert "Charnes-Cooper" not in res.solver_used
    assert "Ratio-Search" in res.solver_used
    assert abs(float(res.w_opt.sum()) - 1.0) < 1e-6
    assert res.kpis["reference_rate_source"] == "Manual config (4.50%)"
    assert abs(float(res.kpis["reference_rate_pct"]) - 4.5) < 1e-9


def test_standalone_demo_risk_csv_contract_and_cli_export(tmp_path):
    from portfolio_optimizer.cli import main as opt_cli_main
    from portfolio_optimizer.data_loader import load_risk_model
    from portfolio_optimizer.risk_attribution import find_tax_loss_substitutes_from_risk_data

    demo_dir = tmp_path / "demo_risk"
    csv_only_dir = tmp_path / "csv_only_risk"
    bundle_out = tmp_path / "opt_bundle"

    rc_demo = opt_cli_main(
        [
            "build-demo-risk",
            "--output",
            str(demo_dir),
            "--run-id",
            "standalone_demo",
            "--n-stocks",
            "80",
        ]
    )
    assert rc_demo == 0

    # Verify CSV-only risk snapshot loading works with zero Parquet files
    csv_only_dir.mkdir(parents=True, exist_ok=True)
    for stem in ("exposures_B", "factor_covariance_F", "specific_risk_D", "asset_metadata"):
        (csv_only_dir / f"{stem}.csv").write_bytes((demo_dir / f"{stem}.csv").read_bytes())

    rd_csv = load_risk_model(csv_only_dir)
    assert rd_csv.n_assets == 80
    sub = find_tax_loss_substitutes_from_risk_data(rd_csv, "GOOGL", top_n=5, min_adv_usd=0.0, min_mcap_usd=0.0)
    assert "GOOG" in sub["excluded_wash_sale_tickers"]
    assert not sub["single_substitutes"].empty

    rc_solve = opt_cli_main(
        [
            "solve",
            "--risk-run",
            str(csv_only_dir),
            "--preset",
            "quality_value_tilt",
            "--init-from-benchmark",
            "--nav",
            "5000000",
            "--output",
            str(bundle_out),
        ]
    )
    assert rc_solve == 0
    for expected in ("summary.json", "weights.csv", "trades.csv", "attribution_groups.csv", "attribution_factors.csv"):
        assert (bundle_out / expected).exists(), f"Missing bundle file {expected}"
    grp_df = pd.read_csv(bundle_out / "attribution_groups.csv")
    assert abs(float(grp_df["optimal_pct"].sum()) - 100.0) < 1e-4
