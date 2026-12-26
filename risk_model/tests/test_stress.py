"""Tests for R5 historical stress episode replay and named factor shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from us_risk_model.portfolio_tools import RiskModelSnapshot, compute_short_crowding_scores, estimate_borrow_tiers_with_fallback
from us_risk_model.stress import (
    StressEpisode,
    detect_sharpest_drawdown_rebound,
    replay_historical_episode,
    run_factor_shocks,
)
from us_risk_model.universe import assign_wash_sale_groups


def _make_stress_snapshot() -> RiskModelSnapshot:
    factors = ["Market", "Information Technology", "Financials", "Beta", "Profitability", "Short Interest"]
    tickers = ["QUAL_A", "QUAL_B", "JUNK_S1", "JUNK_S2"]
    B = pd.DataFrame(
        [
            [1.0, 1.0, 0.0, 0.8, 1.8, -0.5],   # High quality long
            [1.0, 0.0, 1.0, 0.9, 1.5, -0.4],   # High quality long
            [1.0, 1.0, 0.0, 2.2, -2.0, 2.5],   # Low prof, high beta, crowded short
            [1.0, 0.0, 1.0, 2.0, -1.8, 2.2],   # Low prof, high beta, crowded short
        ],
        index=tickers,
        columns=factors,
    )
    # Correlated covariance (Beta and Market positively correlated; Profitability negatively with Beta)
    corr = np.array(
        [
            [1.0, 0.2, 0.1, 0.5, -0.2, 0.1],
            [0.2, 1.0, -0.2, 0.2, 0.1, 0.0],
            [0.1, -0.2, 1.0, 0.1, 0.0, 0.0],
            [0.5, 0.2, 0.1, 1.0, -0.4, 0.3],
            [-0.2, 0.1, 0.0, -0.4, 1.0, -0.3],
            [0.1, 0.0, 0.0, 0.3, -0.3, 1.0],
        ],
        dtype=np.float64,
    )
    vols = np.array([0.16, 0.08, 0.08, 0.12, 0.04, 0.04])
    F_ann = pd.DataFrame(corr * np.outer(vols, vols), index=factors, columns=factors)
    spec_vols = np.array([0.18, 0.18, 0.55, 0.50])
    spec_df = pd.DataFrame(
        {
            "specific_vol_daily": spec_vols / np.sqrt(252.0),
            "specific_vol_annual": spec_vols,
            "specific_var_daily": (spec_vols ** 2) / 252.0,
            "specific_var_annual": spec_vols ** 2,
        },
        index=tickers,
    )
    meta = pd.DataFrame(
        {
            "ticker": tickers,
            "cik": ["0000000001", "0000000002", "0000000003", "0000000004"],
            "gics_sector": ["Information Technology", "Financials", "Information Technology", "Financials"],
            "days_to_cover": [1.0, 1.2, 12.0, 10.5],
            "short_interest_pct_shares": [0.01, 0.01, 0.22, 0.18],
            "short_interest_change_pct": [0.0, 0.0, 0.25, 0.15],
        }
    )
    meta["wash_sale_group_id"] = assign_wash_sale_groups(meta)
    meta = compute_short_crowding_scores(meta.set_index("ticker"), spec_df)
    dates = pd.bdate_range("2025-01-02", periods=3)
    return RiskModelSnapshot(
        run_id="stress_test",
        as_of_date="2025-01-06",
        exposures_B=B,
        F_annual=F_ann,
        F_pre_era_annual=F_ann.copy(),
        specific_df=spec_df,
        metadata=meta,
        factor_returns=pd.DataFrame(0.0, index=dates, columns=factors),
        factor_tstats=pd.DataFrame(0.0, index=dates, columns=factors),
        daily_diagnostics=pd.DataFrame({"r2_wls": 0.25}, index=dates),
        era_diagnostics=pd.DataFrame(),
    )


def test_factor_shocks_standalone_and_correlated():
    snap = _make_stress_snapshot()
    # Long quality, short low-prof/high-beta junk (dollar-neutral)
    weights = {"QUAL_A": 0.5, "QUAL_B": 0.5, "JUNK_S1": -0.5, "JUNK_S2": -0.5}

    # 2009 dash-for-trash shock: Profitability -3 sigma, Beta +3 sigma over 5 days
    res_std = run_factor_shocks(
        snap,
        weights=weights,
        shocks_sigma={"Profitability": -3.0, "Beta": 3.0},
        horizon_days=5,
        propagate_correlations=False,
    )
    # Exact long + short == total identity
    assert np.isclose(res_std["long_pnl"] + res_std["short_pnl"], res_std["total_pnl"], atol=1e-12)
    # Short book suffers severe loss from Beta +3sigma & Profitability -3sigma
    assert res_std["short_pnl"] < -0.05
    assert res_std["total_pnl"] < -0.05

    # Correlated shock propagates to Short Interest (positively correlated with Beta)
    res_corr = run_factor_shocks(
        snap,
        weights=weights,
        shocks_sigma={"Profitability": -3.0, "Beta": 3.0},
        horizon_days=5,
        propagate_correlations=True,
    )
    assert np.isclose(res_corr["long_pnl"] + res_corr["short_pnl"], res_corr["total_pnl"], atol=1e-12)
    si_row = res_corr["factor_breakdown"].set_index("factor").loc["Short Interest"]
    assert si_row["shock_return"] > 0.0  # Propagated squeeze into Short Interest


def test_historical_episode_replay_and_squeeze_scenario():
    snap = _make_stress_snapshot()
    weights = {"QUAL_A": 0.65, "QUAL_B": 0.65, "JUNK_S1": -0.15, "JUNK_S2": -0.15}

    ep_dates = pd.bdate_range("2009-03-09", periods=20)
    f_ep = pd.DataFrame(
        {
            "Market": 0.012,
            "Information Technology": 0.002,
            "Financials": 0.004,
            "Beta": 0.015,
            "Profitability": -0.006,
            "Short Interest": 0.008,
        },
        index=ep_dates,
    )
    ep = StressEpisode("gfc_2009", "2009 Junk Rally", "2009-03-09", "2009-04-03", "Test 2009")

    rep_pure = replay_historical_episode(snap, weights, f_ep, episode=ep, specific_scenario="none")
    rep_sq = replay_historical_episode(snap, weights, f_ep, episode=ep, specific_scenario="crowded_short_squeeze", specific_squeeze_sigma=3.0)

    # Long book gains in rally, short book loses heavily
    assert rep_pure["summary"]["long"]["cumulative_return"] > 0.20
    assert rep_pure["summary"]["short"]["cumulative_return"] < -0.10
    # Crowded short squeeze scenario makes short book strictly worse
    assert rep_sq["summary"]["short"]["cumulative_return"] < rep_pure["summary"]["short"]["cumulative_return"]


def test_detect_sharpest_drawdown_rebound():
    dates = pd.bdate_range("2024-01-02", periods=100)
    rets = np.full(100, 0.001)
    rets[40:50] = -0.025   # Sharp -22% drawdown
    rets[50:65] = 0.018    # Sharp +30% snapback
    s = pd.Series(rets, index=dates)

    ep = detect_sharpest_drawdown_rebound(s, start_date="2024-01-01")
    assert pd.Timestamp(ep.start_date) <= dates[40]
    assert pd.Timestamp(ep.end_date) >= dates[60]


def test_pre2018_replay_applies_labeled_price_vol_borrow_fallback():
    from us_risk_model.portfolio_tools import estimate_borrow_tiers_with_fallback

    snap = _make_stress_snapshot()
    snap.metadata["last_close"] = [120.0, 95.0, 1.50, 3.80]
    snap.metadata["adv_usd_21d"] = [2e8, 1.5e8, 5e5, 3e6]
    snap.specific_df["specific_vol_annual"] = [0.22, 0.25, 1.25, 0.72]

    bdf = estimate_borrow_tiers_with_fallback(snap.metadata, snap.specific_df, as_of_date="2009-03-09")
    assert all("price_vol_fallback" in s for s in bdf["borrow_source"])
    assert bdf.loc["JUNK_S1", "estimated_borrow_fee_bps"] == 1500.0
    assert bdf.loc["JUNK_S2", "estimated_borrow_fee_bps"] == 500.0
    assert bdf.loc["QUAL_A", "estimated_borrow_fee_bps"] == 35.0

    weights = {"QUAL_A": 0.65, "QUAL_B": 0.65, "JUNK_S1": -0.15, "JUNK_S2": -0.15}
    ep_dates = pd.bdate_range("2009-03-09", periods=20)
    f_ep = pd.DataFrame(
        {"Market": 0.01, "Information Technology": 0.0, "Financials": 0.0, "Beta": 0.01, "Profitability": 0.0, "Short Interest": 0.0},
        index=ep_dates,
    )
    ep = StressEpisode("gfc_2009", "2009 Junk Rally", "2009-03-09", "2009-04-03", "Test 2009")
    rep = replay_historical_episode(snap, weights, f_ep, episode=ep)
    assert "price_vol_fallback" in rep["borrow"]["borrow_source"]
    assert np.isclose(rep["borrow"]["weighted_avg_borrow_fee_bps"], 1000.0)
    assert rep["borrow"]["episode_borrow_drag"] < 0.0
    assert rep["borrow"]["short_cum_ret_net_of_borrow"] < rep["summary"]["short"]["cumulative_return"]

def test_pre2018_future_splitter_borrow_fallback_split_safe():
    # statutory: a pre-2018 mega-cap future splitter with a tiny split-adjusted
    # last_close must not be priced off that adjusted close when no raw_close
    # column is present; split-invariant inputs classify it as General Collateral.
    tickers = ["SPLITTER", "DISTRESSED", "LOW_RAW", "MID_RAW"]
    meta = pd.DataFrame(
        {
            "last_close": [0.25, 50.0, 0.25, 0.25],
            "raw_close": [np.nan, np.nan, 1.50, 3.00],
            "market_cap_usd": [5e9, 1e9, 5e9, 5e9],
            "adv_usd_21d": [1.5e8, 1e8, 1.5e8, 1.5e8],
        },
        index=tickers,
    )
    spec = pd.DataFrame({"specific_vol_annual": [0.30, 1.20, 0.30, 0.30]}, index=tickers)
    bdf = estimate_borrow_tiers_with_fallback(meta, spec, as_of_date="2009-03-09")
    assert bdf.loc["SPLITTER", "borrow_tier"] == "General Collateral (Price/Vol Fallback)"
    assert bdf.loc["SPLITTER", "estimated_borrow_fee_bps"] == 35.0
    # Distressed / high-vol name still maps to Special.
    assert bdf.loc["DISTRESSED", "borrow_tier"] == "Special (Price/Vol Fallback)"
    assert bdf.loc["DISTRESSED", "estimated_borrow_fee_bps"] == 1500.0
    # Explicit unadjusted raw_close drives the raw price floors.
    assert bdf.loc["LOW_RAW", "borrow_tier"] == "Special (Price/Vol Fallback)"
    assert bdf.loc["LOW_RAW", "estimated_borrow_fee_bps"] == 1500.0
    assert bdf.loc["MID_RAW", "borrow_tier"] == "Hard-to-Borrow (Price/Vol Fallback)"
    assert bdf.loc["MID_RAW", "estimated_borrow_fee_bps"] == 500.0

    # Without a raw_close column at all, the same tiny adjusted close is split-safe.
    meta_no_raw = meta.drop(columns=["raw_close"])
    bdf_no_raw = estimate_borrow_tiers_with_fallback(meta_no_raw, spec, as_of_date="2009-03-09")
    assert bdf_no_raw.loc["SPLITTER", "estimated_borrow_fee_bps"] == 35.0
    assert bdf_no_raw.loc["DISTRESSED", "estimated_borrow_fee_bps"] == 1500.0
