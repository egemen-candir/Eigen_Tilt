"""End-to-end integration tests against the rebuilt live US Equity Fundamental Risk Model."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import (
    DEFAULT_PRESETS_DIR,
    DEFAULT_RISK_MODEL_RESULTS_DIR,
    OptimizationConfig,
    ROOT_DIR,
    build_proxy_benchmark,
    build_synthetic_tax_lots_demo,
    discover_risk_model_runs,
    generate_sweep_grid,
    load_risk_model,
    load_saved_opt_run,
    run_optimization,
    save_optimization_bundle,
    sweep_frontier,
)

LIVE_MEDIUM_RUN = DEFAULT_RISK_MODEL_RESULTS_DIR / "us_risk_medium_latest"
LIVE_SHORT_RUN = DEFAULT_RISK_MODEL_RESULTS_DIR / "us_risk_short_latest"

pytestmark = pytest.mark.skipif(not LIVE_MEDIUM_RUN.exists(), reason="Rebuilt live risk model snapshot (us_risk_medium_latest) not present.")


@pytest.fixture(scope="module")
def live_risk_data():
    return load_risk_model(LIVE_MEDIUM_RUN)


def test_live_both_horizons_load_and_reconcile(live_risk_data):
    """Verify both rebuilt medium (22-factor) and short (23-factor incl. Short-Term Reversal) snapshots."""
    rd_med = live_risk_data
    assert rd_med.run_id == "us_risk_medium_latest"
    assert rd_med.n_assets >= 4000
    assert rd_med.n_factors == 22

    if LIVE_SHORT_RUN.exists():
        rd_short = load_risk_model(LIVE_SHORT_RUN)
        assert rd_short.run_id == "us_risk_short_latest"
        assert rd_short.n_assets >= 4000
        assert rd_short.n_factors == 23
        assert "Short-Term Reversal" in rd_short.style_factors
        cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "beta_neutral_ls.json")
        res = run_optimization(rd_short, cfg)
        assert res.status in ("optimal", "optimal_inaccurate")
        assert res.solve_time_sec < 5.0
        assert res.reconciliation["total_vol_abs_diff"] < 1e-6


def test_live_full_universe_speed_and_math_reconciliation(live_risk_data):
    rd = live_risk_data
    assert rd.n_assets >= 4000

    for preset_name in ("sp500_enhanced_index.json", "active_extension_130_30.json", "beta_neutral_ls.json"):
        cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / preset_name)
        bm = build_proxy_benchmark(rd, cfg.benchmark_type, cfg.deduplicate_benchmark_cik)
        init_w = bm if cfg.constraints.book_type.value == "LONG_ONLY" else None
        res = run_optimization(rd, cfg, initial_weights=init_w)

        assert res.status in ("optimal", "optimal_inaccurate")
        assert res.solve_time_sec < 5.0, f"{preset_name} took {res.solve_time_sec:.2f}s (> 5s limit)"
        assert res.reconciliation["total_vol_abs_diff"] < 1e-6
        assert res.reconciliation["active_te_abs_diff"] < 1e-6
        # Verify exact Euler group attribution sums to 100.0%
        assert abs(float(res.group_attribution_total["optimal_pct"].sum()) - 100.0) < 1e-4


def test_live_tlh_and_real_cik_wash_sale_googl_goog(live_risk_data):
    rd = live_risk_data
    assert "GOOGL" in rd.ticker_to_idx and "GOOG" in rd.ticker_to_idx
    assert rd.metadata.loc["GOOGL", "wash_sale_group_id"] == rd.metadata.loc["GOOG", "wash_sale_group_id"]

    cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "direct_indexing_tlh.json")
    bm = build_proxy_benchmark(rd, cfg.benchmark_type)
    top60 = bm.sort_values(ascending=False).head(60)
    top60 = top60 / top60.sum()
    lots_df = build_synthetic_tax_lots_demo(rd, top60, cfg.nav_usd, seed=42)

    # Also simulate a recent 30-day loss sale on BRK.A -> must strictly block buying BRK.A AND BRK.B
    recent_sales = pd.DataFrame([{"ticker": "BRK.A", "sale_date": "2026-11-12"}])

    res = run_optimization(rd, cfg, tax_lots=lots_df, recent_loss_sales=recent_sales)
    assert res.tax_audit["audit_passed"] is True
    assert res.kpis["net_tax_alpha_usd"] > 0.0
    assert res.reconciliation["total_vol_abs_diff"] < 1e-6
    assert res.reconciliation["active_te_abs_diff"] < 1e-6

    # Check BRK.A and BRK.B received zero buys
    tdf = res.trades_df
    if not tdf.empty:
        brk_buys = tdf[(tdf["ticker"].isin(["BRK.A", "BRK.B"])) & (tdf["weight_delta"] > 1e-6)]
        assert len(brk_buys) == 0


def test_live_atomic_export_frontier_and_app_smoke(live_risk_data, tmp_path):
    rd = live_risk_data
    cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "quality_value_tilt.json")
    res = run_optimization(rd, cfg)

    out_dir = save_optimization_bundle(res, output_dir=tmp_path / "audit_bundle_test")
    expected_files = [
        "weights.csv",
        "trades.csv",
        "tax_lots_trades.csv",
        "wash_sale_lockout_30d.csv",
        "attribution_factors.csv",
        "constraints_report.csv",
        "summary.json",
    ]
    for fn in expected_files:
        assert (out_dir / fn).exists(), f"Missing audit bundle file: {fn}"

    # Verify strictly valid JSON and SHA-256 fingerprints
    loaded = load_saved_opt_run(out_dir)
    assert loaded["summary"]["risk_model_run_id"] == rd.run_id
    assert "risk_model_bundle.npz" in loaded["summary"]["diagnostics"]["input_sha256"]

    # Mini frontier sweep (3 points on live universe)
    cfg_fr = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sp500_enhanced_index.json")
    cfg_fr.costs.enable_market_impact = False  # fast sweep
    bm = build_proxy_benchmark(rd, cfg_fr.benchmark_type)
    grid = generate_sweep_grid("te_cap", 0.008, 0.024, 3)
    f_df, f_res = sweep_frontier(rd, cfg_fr, "te_cap", grid, initial_weights=bm)
    assert len(f_df) == 3
    assert len(f_res) == 3
    # Higher TE cap allows >= expected alpha
    assert f_df["expected_alpha_pct"].iloc[-1] >= f_df["expected_alpha_pct"].iloc[0] - 1e-4

    # Smoke-check app.py syntax compilation and Streamlit AppTest headless render
    py_compile.compile(str(ROOT_DIR / "app.py"), doraise=True)
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception on initial render: {at.exception}"
