"""Acceptance tests for O5 (net financing), O6 (locates/recalls/short dividends), O8 (SMA presets per-book limits), and O9 (fast intraday re-solve)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer import (
    AlphaConfig,
    BenchmarkType,
    BookType,
    ConstraintConfig,
    CostConfig,
    DEFAULT_PRESETS_DIR,
    DEFAULT_RISK_MODEL_RESULTS_DIR,
    IntradayConfig,
    IntradaySessionManager,
    IntradayTrigger,
    ObjectiveConfig,
    ObjectiveMode,
    OptimizationConfig,
    build_proxy_benchmark,
    build_synthetic_tax_lots_demo,
    load_risk_model,
    parse_locate_csv,
    run_optimization,
)

LIVE_RUN = DEFAULT_RISK_MODEL_RESULTS_DIR / "us_risk_medium_latest"


# ------------------------------------------------------------------
# O5: Net Financing Math (60 bps, 152 bps, No Rebate, Net Leverage > 100%, Separate Borrow)
# ------------------------------------------------------------------
def test_o5_net_financing_debit_rebate_borrow_separation(synthetic_risk_data):
    rd = synthetic_risk_data
    rng = np.random.default_rng(11)
    alpha = rng.normal(0.0, 0.06, size=rd.n_assets)

    def _run_scenario(debit_spread: float, rebate_spread: float, no_rebate: bool, net_target: float = 1.0, gross_max: float = 1.60, short_max: float = 0.30):
        cfg = OptimizationConfig(
            name="fin_test",
            nav_usd=10_000_000.0,
            benchmark_type=BenchmarkType.FULL_CAP,
            objective=ObjectiveConfig(mode=ObjectiveMode.ALPHA_MAX, risk_aversion_active_factor=1.0, risk_aversion_active_specific=1.0),
            constraints=ConstraintConfig(
                book_type=BookType.ACTIVE_EXTENSION,
                net_exposure_min=net_target,
                net_exposure_max=net_target,
                gross_exposure_max=gross_max,
                max_short_exposure=short_max,
                max_weight=0.10,
                max_short_weight=0.05,
            ),
            costs=CostConfig(
                enable_linear_tc=False,
                enable_borrow_cost=True,
                enable_financing=True,
                use_risk_model_reference_rate=False,
                reference_rate=0.045,
                debit_spread_bps=debit_spread,
                rebate_spread_bps=rebate_spread,
                no_short_rebate=no_rebate,
                enable_short_dividend_cost=True,
            ),
        )
        return run_optimization(rd, cfg, custom_alpha=alpha)

    # Scenario 1: 60 bps debit spread, 50 bps rebate spread (debit=5.10%, rebate=4.00%)
    r_60 = _run_scenario(60.0, 50.0, False)
    k60 = r_60.kpis
    ext_long = max(k60["long_exposure"] - 1.0, 0.0)
    sh_mag = abs(k60["short_exposure"])
    assert abs(k60["financing_debit_bps"] - (510.0 * ext_long)) < 1e-3
    assert abs(k60["financing_rebate_bps"] - (400.0 * sh_mag)) < 1e-3
    # Borrow is reported separately and NOT double-netted inside rebate
    assert k60["borrow_cost_bps"] > 0.0
    assert abs(
        k60["net_financing_and_borrow_bps"]
        - (k60["financing_debit_bps"] - k60["financing_rebate_bps"] + k60["borrow_cost_bps"] + k60["short_dividend_bps"])
    ) < 1e-6

    # Scenario 2: 152 bps debit spread, no rebate (retail/SMA case: debit=6.02%, rebate=0%)
    r_152_noreb = _run_scenario(152.0, 50.0, True)
    k152 = r_152_noreb.kpis
    assert k152["financing_rebate_bps"] == 0.0
    assert abs(k152["financing_debit_bps"] - (602.0 * max(k152["long_exposure"] - 1.0, 0.0))) < 1e-3
    assert k152["net_financing_and_borrow_bps"] > k60["net_financing_and_borrow_bps"]

    # Scenario 3: Net leverage > 100% (140% long / 20% short -> 120% net) pays FULL debit rate on entire 40% long extension
    r_lev = _run_scenario(60.0, 50.0, False, net_target=1.20, gross_max=1.60, short_max=0.20)
    kl = r_lev.kpis
    assert abs(kl["net_exposure"] - 1.20) < 1e-4
    assert abs(kl["financing_debit_bps"] - (510.0 * (kl["long_exposure"] - 1.0))) < 1e-2
    # Summary table reports financing debit, rebate, borrow, and short dividends as separate visible lines
    metrics = set(r_60.summary_table["Metric"])
    assert "Financing Debit Paid (Ann bps)" in metrics
    assert "Short Cash Rebate Earned (Ann bps)" in metrics
    assert "Short Borrow Paid (Ann bps)" in metrics
    assert "Short Dividends Owed (Ann bps)" in metrics


# ------------------------------------------------------------------
# O6: Locate Caps, Forced Recalls & Expected Short Dividends
# ------------------------------------------------------------------
def test_o6_locates_recalls_and_short_dividends(synthetic_risk_data):
    rd = synthetic_risk_data
    nav = 10_000_000.0
    # Inject synthetic dividend yields so short dividend cost is strictly measurable
    rd.metadata["dividend_yield"] = 0.03

    locate_csv = (
        b"ticker,max_short_usd,recall,borrow_bps\n"
        b"STK12,100000,FALSE,45\n"
        b"STK13,0,TRUE,150\n"
        b"STK14,50000,FALSE,800\n"
    )
    loc = parse_locate_csv(locate_csv, rd, nav)
    assert abs(loc["locate_caps"]["STK12"] - 0.01) < 1e-9
    assert "STK13" in loc["recalled_tickers"]
    assert abs(float(loc["borrow_rates"]["STK14"]) - 0.08) < 1e-9

    # Initial portfolio holds -4% short in STK13 (recalled!) and -3% short in STK12 (capped at 1%)
    w0 = np.zeros(rd.n_assets)
    w0[rd.ticker_to_idx["STK13"]] = -0.04
    w0[rd.ticker_to_idx["STK12"]] = -0.03
    w0[20:40] = 1.07 / 20.0

    alpha = np.zeros(rd.n_assets)
    alpha[rd.ticker_to_idx["STK12"]] = -0.40
    alpha[rd.ticker_to_idx["STK13"]] = -0.40
    alpha[rd.ticker_to_idx["STK14"]] = -0.40

    cfg = OptimizationConfig(
        name="o6_locate_test",
        nav_usd=nav,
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
        costs=CostConfig(enable_linear_tc=False, enable_borrow_cost=True, enable_short_dividend_cost=True),
    )

    res = run_optimization(
        rd,
        cfg,
        initial_weights=w0,
        custom_alpha=alpha,
        custom_borrow=loc["borrow_rates"],
        locate_caps=loc["locate_caps"],
        recalled_tickers=loc["recalled_tickers"],
    )
    # STK13 MUST be covered 100% due to recall
    assert res.w_opt[rd.ticker_to_idx["STK13"]] >= -1e-7
    # STK12 short magnitude MUST be <= 1.0% ($100k locate cap)
    assert res.w_opt[rd.ticker_to_idx["STK12"]] >= -0.01 - 1e-5
    # STK14 short magnitude MUST be <= 0.5% ($50k locate cap)
    assert res.w_opt[rd.ticker_to_idx["STK14"]] >= -0.005 - 1e-5
    # Short dividend cost is positive (~300 bps * short_exposure)
    assert abs(res.kpis["short_dividend_bps"] - (300.0 * abs(res.kpis["short_exposure"]))) < 1e-2
    assert "Custom Locate" in res.kpis["borrow_model_label"]
    # Recall reported in constraints_report
    assert any("Short Recall Forced Cover: STK13" in c for c in res.constraints_report["constraint"])


# ------------------------------------------------------------------
# O8: Account-Sized SMA Presets (Per-Book Long/Short Name Limits)
# ------------------------------------------------------------------
@pytest.mark.skipif(not LIVE_RUN.exists(), reason="Live rebuilt risk model snapshot not present.")
def test_o8_sma_presets_per_book_limits_on_live_universe():
    rd = load_risk_model(LIVE_RUN)

    # 1) Tax-Aware 130/30: <= 200L, <= 75S, min_holding >= 0.15%
    cfg_130 = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
    bm = build_proxy_benchmark(rd, cfg_130.benchmark_type)
    res_130 = run_optimization(rd, cfg_130, initial_weights=bm)
    assert 0 < res_130.kpis["n_long"] <= 200
    assert 0 < res_130.kpis["n_short"] <= 75
    assert res_130.kpis["financing_debit_bps"] > 0.0
    assert res_130.kpis["financing_rebate_bps"] > 0.0
    assert res_130.kpis["short_dividend_bps"] >= 0.0

    # 2) Tax-Aware 140/40: <= 200L, <= 100S, gross <= 180%
    cfg_140 = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_140_40.json")
    res_140 = run_optimization(rd, cfg_140, initial_weights=bm)
    assert 0 < res_140.kpis["n_long"] <= 200
    assert 0 < res_140.kpis["n_short"] <= 100
    assert res_140.kpis["financing_debit_bps"] > 0.0
    assert res_140.kpis["gross_exposure"] <= 1.80 + 1e-3

    # 3) Transition (year one): <= 200L, 0S, realized gain <= 2% of NAV
    cfg_tr = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_transition.json")
    top30 = bm.sort_values(ascending=False).head(30)
    top30 = top30 / top30.sum()
    # Appreciated legacy portfolio (cost basis = 50% of current price -> big embedded gains!)
    legacy_rows = [
        {
            "lot_id": f"LEG_{t}",
            "ticker": t,
            "side": "LONG",
            "weight": float(w),
            "cost_basis": float(rd.last_close[rd.ticker_to_idx[t]]) * 0.50,
            "acquired_date": "2022-01-10",
        }
        for t, w in top30.items()
    ]
    res_tr = run_optimization(rd, cfg_tr, tax_lots=pd.DataFrame(legacy_rows))
    assert res_tr.kpis["n_long"] <= 200
    assert res_tr.kpis["n_short"] == 0
    assert res_tr.tax_audit["net_realized_gain_pct"] <= 0.02 + 1e-4


# ------------------------------------------------------------------
# O9: Fast Intraday Re-Solve, Proposal Object & Per-Account Rate Limit
# ------------------------------------------------------------------
@pytest.mark.skipif(not LIVE_RUN.exists(), reason="Live rebuilt risk model snapshot not present.")
def test_o9_intraday_fast_resolve_proposal_and_rate_limit():
    rd = load_risk_model(LIVE_RUN)
    cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
    cfg.cardinality.mode = cfg.cardinality.mode.NONE  # Single-shot fast intraday solve
    cfg.intraday = IntradayConfig(enabled=True, candidate_pool_size=250, min_interval_seconds=300, use_warm_start=True)

    # Start from a realistic 130/30 portfolio where NVDA is short and gets recalled!
    bm = build_proxy_benchmark(rd, cfg.benchmark_type)
    w0 = bm.copy()
    w0["NVDA"] = -0.02

    mgr = IntradaySessionManager(rd)
    trig = IntradayTrigger(
        trigger_type="RECALL",
        description="Prime broker recall on NVDA short position",
        affected_tickers=["NVDA"],
    )

    prop = mgr.propose(
        account_id="SMA_001",
        cfg=cfg,
        trigger=trig,
        initial_weights=w0,
        recalled_tickers=["NVDA"],
        now_monotonic=1000.0,
    )
    assert prop.rate_limited is False
    assert prop.reduced_universe_size < rd.n_assets
    assert prop.solve_time_sec < 2.0, f"Intraday solve took {prop.solve_time_sec:.2f}s"
    assert prop.trigger.trigger_type == "RECALL"
    assert not prop.trades_proposal_df.empty
    assert {"ticker", "side", "trading_cost_usd", "tax_cost_usd", "marginal_vol_change_bps"}.issubset(prop.trades_proposal_df.columns)
    # NVDA short must be covered!
    nvda_row = prop.trades_proposal_df[prop.trades_proposal_df["ticker"] == "NVDA"]
    assert len(nvda_row) == 1
    assert float(nvda_row["weight_delta"].iloc[0]) >= 0.019

    # A9 / statutory: six attribution-gap summary keys present, gap identities to 1e-9,
    # and full-weight-change midpoint identity (s1^2 - s0^2) / (2 * s_mid) * 10,000 to 1e-8
    s = prop.summary
    six_keys = (
        "attrib_vol_sum_bps",
        "exact_vol_change_bps",
        "attrib_vol_gap_bps",
        "attrib_te_sum_bps",
        "exact_te_change_bps",
        "attrib_te_gap_bps",
    )
    for k in six_keys:
        assert k in s, f"Missing summary key: {k}"
        assert np.isfinite(float(s[k])), f"Expected finite {k}, got {s[k]}"

    assert abs(s["attrib_vol_gap_bps"] - (s["attrib_vol_sum_bps"] - s["exact_vol_change_bps"])) < 1e-9
    assert abs(s["attrib_te_gap_bps"] - (s["attrib_te_sum_bps"] - s["exact_te_change_bps"])) < 1e-9
    assert abs(s["exact_vol_change_bps"] - (s["post_vol_pct"] - s["initial_vol_pct"]) * 100.0) / 10_000.0 <= 1e-10
    assert abs(s["exact_te_change_bps"] - (s["post_te_pct"] - s["initial_te_pct"]) * 100.0) / 10_000.0 <= 1e-10

    # Verify exact midpoint algebraic identity over the full weight change w_opt - w0 on rd_sub
    from portfolio_optimizer.intraday import _select_intraday_universe

    pool_idx = _select_intraday_universe(
        rd, cfg, w0.to_numpy(dtype=np.float64), bm.to_numpy(dtype=np.float64), None,
        trig.affected_tickers, ["NVDA"], pool_size=max(50, int(cfg.intraday.candidate_pool_size)),
    )
    rd_sub = rd.subset(pool_idx)
    res = prop.result
    assert res is not None and len(res.w_opt) == rd_sub.n_assets
    dw_full = res.w_opt - res.w_init
    w_mid = 0.5 * (res.w_init + res.w_opt)
    s0 = rd_sub.portfolio_vol(res.w_init)
    s1 = rd_sub.portfolio_vol(res.w_opt)
    s_mid = rd_sub.portfolio_vol(w_mid)
    full_vol_mid_bps = float(((rd_sub.sigma_times(w_mid) / s_mid) @ dw_full) * 10_000.0)
    expected_vol_mid_bps = float(((s1 ** 2 - s0 ** 2) / (2.0 * s_mid)) * 10_000.0)
    assert abs(full_vol_mid_bps - expected_vol_mid_bps) < 1e-8

    wa0 = res.w_init - res.w_bm
    wa1 = res.w_opt - res.w_bm
    wa_mid = w_mid - res.w_bm
    te0 = rd_sub.portfolio_vol(wa0)
    te1 = rd_sub.portfolio_vol(wa1)
    te_mid = rd_sub.portfolio_vol(wa_mid)
    full_te_mid_bps = float(((rd_sub.sigma_times(wa_mid) / te_mid) @ dw_full) * 10_000.0)
    expected_te_mid_bps = float(((te1 ** 2 - te0 ** 2) / (2.0 * te_mid)) * 10_000.0)
    assert abs(full_te_mid_bps - expected_te_mid_bps) < 1e-8

    # Immediate second request inside 300s cooldown MUST be rate-limited
    prop2 = mgr.propose(
        account_id="SMA_001",
        cfg=cfg,
        trigger=trig,
        initial_weights=w0,
        now_monotonic=1100.0,
    )
    assert prop2.rate_limited is True
    assert "200.0s remaining" in prop2.rate_limit_reason

    # After 300s cooldown expires -> allowed again
    prop3 = mgr.propose(
        account_id="SMA_001",
        cfg=cfg,
        trigger=trig,
        initial_weights=w0,
        now_monotonic=1305.0,
    )
    assert prop3.rate_limited is False


def test_o9_intraday_attribution_gap_no_benchmark_returns_nan(synthetic_risk_data):
    """A9 / statutory: no-benchmark intraday solve returns NaN for the three TE attribution keys and satisfies vol identities."""
    rd = synthetic_risk_data
    rng = np.random.default_rng(77)
    alpha = pd.Series(rng.normal(0.0, 0.04, size=rd.n_assets), index=rd.tickers)
    w0 = pd.Series(0.0, index=rd.tickers)
    w0.iloc[:10] = 0.10

    cfg = OptimizationConfig(
        name="intraday_no_bm",
        nav_usd=2_000_000.0,
        benchmark_type=BenchmarkType.NONE,
        objective=ObjectiveConfig(
            mode=ObjectiveMode.ALPHA_MAX,
            risk_aversion_total_factor=3.0,
            risk_aversion_total_specific=3.0,
            risk_aversion_active_factor=0.0,
            risk_aversion_active_specific=0.0,
        ),
        constraints=ConstraintConfig(book_type=BookType.LONG_ONLY, max_weight=0.15),
        costs=CostConfig(enable_linear_tc=True, linear_tc_bps=2.0),
        intraday=IntradayConfig(enabled=True, candidate_pool_size=60, min_interval_seconds=60, use_warm_start=False),
    )

    mgr = IntradaySessionManager(rd)
    prop = mgr.propose(
        account_id="NO_BM_ACC",
        cfg=cfg,
        trigger=IntradayTrigger(trigger_type="MANUAL", description="Rebalance without benchmark"),
        initial_weights=w0,
        custom_alpha=alpha,
        now_monotonic=500.0,
    )
    assert prop.rate_limited is False
    s = prop.summary
    for k in (
        "attrib_vol_sum_bps",
        "exact_vol_change_bps",
        "attrib_vol_gap_bps",
        "attrib_te_sum_bps",
        "exact_te_change_bps",
        "attrib_te_gap_bps",
    ):
        assert k in s

    # Vol keys finite & exact gap identity
    assert np.isfinite(s["attrib_vol_sum_bps"])
    assert np.isfinite(s["exact_vol_change_bps"])
    assert np.isfinite(s["attrib_vol_gap_bps"])
    assert abs(s["attrib_vol_gap_bps"] - (s["attrib_vol_sum_bps"] - s["exact_vol_change_bps"])) < 1e-9

    # Full weight change midpoint identity for volatility to 1e-8 (pool >= n_assets so rd_sub == rd)
    res = prop.result
    assert res is not None and len(res.w_opt) == rd.n_assets
    dw_full = res.w_opt - res.w_init
    w_mid = 0.5 * (res.w_init + res.w_opt)
    s0 = rd.portfolio_vol(res.w_init)
    s1 = rd.portfolio_vol(res.w_opt)
    s_mid = rd.portfolio_vol(w_mid)
    full_vol_mid_bps = float(((rd.sigma_times(w_mid) / s_mid) @ dw_full) * 10_000.0)
    expected_vol_mid_bps = float(((s1 ** 2 - s0 ** 2) / (2.0 * s_mid)) * 10_000.0)
    assert abs(full_vol_mid_bps - expected_vol_mid_bps) < 1e-8

    # Three TE keys strictly NaN when there is no benchmark
    assert np.isnan(s["attrib_te_sum_bps"])
    assert np.isnan(s["exact_te_change_bps"])
    assert np.isnan(s["attrib_te_gap_bps"])
