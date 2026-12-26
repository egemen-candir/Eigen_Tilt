"""Tests for R1 dynamic factor availability & coverage report, R2 dated snapshot store, and R3 short-book validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us_risk_model.config import (
    DEFAULT_STYLE_FACTORS,
    EstimationConfig,
    RiskModelConfig,
    UniverseConfig,
)
from us_risk_model.pipeline import build_risk_model
from us_risk_model.snapshot_store import DatedSnapshotStore, build_dated_snapshot_series

# Reuse synthetic market generator from existing synthetic pipeline test
from tests.test_pipeline_synthetic import _generate_synthetic_market


def test_r2_dated_snapshot_series_strict_causal_as_of(tmp_path):
    raw = _generate_synthetic_market(n_stocks=60, n_days=150)
    cfg = RiskModelConfig(
        results_dir=tmp_path,
        universe=UniverseConfig(
            est_min_market_cap_usd=10_000_000.0,
            est_min_adv_usd=10_000.0,
            est_min_price_usd=1.0,
            cov_min_market_cap_usd=10_000_000.0,
            cov_min_adv_usd=10_000.0,
            cov_min_price_usd=1.0,
            min_history_days=20,
        ),
        estimation=EstimationConfig(
            start_date=raw.prices["date"].min().date() + pd.Timedelta(days=30),
            end_date=raw.prices["date"].max().date(),
            style_factors=["Size", "Beta", "Momentum", "Value", "Profitability", "Short Interest"],
            era_simulations=80,
            rebuild_freq="monthly",
            run_validation=False,
        ),
    )

    store = build_dated_snapshot_series(cfg, series_id="test_monthly", raw_data=raw, min_warmup_days=30)
    reloaded = DatedSnapshotStore(tmp_path / "series" / "test_monthly")

    # Verify strict causality: snapshot_as_of(dt) NEVER returns data dated on or after dt
    first_dt = reloaded.available_dates[0]
    mid_dt = reloaded.available_dates[len(reloaded.available_dates) // 2]
    last_dt = reloaded.available_dates[-1]

    with pytest.raises(KeyError):
        reloaded.snapshot_as_of(first_dt)

    snap_mid = reloaded.snapshot_as_of(mid_dt)
    assert pd.Timestamp(snap_mid.as_of_date) < mid_dt
    assert snap_mid.factor_returns.index.max() <= pd.Timestamp(snap_mid.as_of_date)
    assert snap_mid.exposures_B.isna().sum().sum() == 0
    assert snap_mid.F_annual.shape == (len(reloaded.factor_names), len(reloaded.factor_names))

    snap_after = reloaded.snapshot_as_of(last_dt + pd.Timedelta(days=1))
    assert pd.Timestamp(snap_after.as_of_date) == last_dt
    assert reloaded.manifest["rebuild_freq"] == "monthly"
    assert reloaded.manifest["n_full_rebuilds"] >= 2


def test_r1_dynamic_factor_availability_and_r3_short_book_validation(tmp_path):
    raw = _generate_synthetic_market(n_stocks=90, n_days=220)
    # Simulate early-history missing Short Interest (completely absent before mid-sample)
    # and mark 10 stocks as delisted (active=False)
    cutoff_si = raw.prices["date"].sort_values().unique()[140]
    raw.short_interest = raw.short_interest[pd.to_datetime(raw.short_interest["settlement_date"]) >= cutoff_si].copy()
    raw.tickers.loc[:9, "active"] = False
    raw.tickers.loc[:9, "delisted_utc"] = "2026-01-15T00:00:00Z"

    cfg = RiskModelConfig(
        results_dir=tmp_path,
        universe=UniverseConfig(
            est_min_market_cap_usd=10_000_000.0,
            est_min_adv_usd=10_000.0,
            est_min_price_usd=1.0,
            cov_min_market_cap_usd=10_000_000.0,
            cov_min_adv_usd=10_000.0,
            cov_min_price_usd=1.0,
            min_history_days=25,
        ),
        estimation=EstimationConfig.from_preset(
            "short",
            start_date=raw.prices["date"].min().date() + pd.Timedelta(days=45),
            end_date=raw.prices["date"].max().date(),
            era_simulations=80,
            min_factor_coverage=0.40,
            oos_backtest_days=60,
            oos_windows=(30, 60),
            include_short_book_validation=True,
        ),
    )

    snap = build_risk_model(cfg, raw_data=raw, run_id="r1_r3_test", save=True)

    # R1: Early dates before Short Interest exists must have exact 0.0 factor return (dynamically deactivated)
    early_si = snap.factor_returns.loc[snap.factor_returns.index < pd.Timestamp(cutoff_si), "Short Interest"]
    assert len(early_si) > 10
    assert np.allclose(early_si.to_numpy(), 0.0)

    # R1: Yearly coverage report includes delisted ticker counts and imputed %
    assert not snap.yearly_coverage_report.empty
    assert int(snap.yearly_coverage_report["delisted_tickers_in_year"].max()) == 10
    assert "imputed_pct_short_interest" in snap.yearly_coverage_report.columns

    # R3: Short-book test portfolios and multi-window tables are populated
    port_set = set(snap.validation_table["portfolio"])
    assert "Crowded Short Basket" in port_set
    assert "Low-Prof High-Beta Short" in port_set
    assert "Optimizer 130/30 Book" in port_set
    assert "trailing_60d" in snap.validation_windows
    assert "Short-Term Reversal" in snap.factor_names


def test_open10_si_lag_12d_and_optimizer_130_30_with_missing_pre2011_factors(tmp_path):
    # A-8: default FINRA short-interest lag is +12 calendar days
    assert EstimationConfig().short_interest_lag_days == 12

    # A-13: Optimizer 130/30 Book works cleanly when Value, Profitability, and Short Interest are completely absent
    raw = _generate_synthetic_market(n_stocks=45, n_days=180)
    raw.balance_sheets = raw.balance_sheets.iloc[0:0].copy()
    raw.income_statements = raw.income_statements.iloc[0:0].copy()
    raw.ratios = raw.ratios.iloc[0:0].copy()
    raw.short_interest = raw.short_interest.iloc[0:0].copy()
    # Under statutory (static anchor fallback removed), pre-2011 share counts come from dated share_class_history
    first_px_date = pd.Timestamp(raw.prices["date"].min()).date().isoformat()
    raw.share_class_history = pd.DataFrame(
        [
            {
                "queried_ticker": str(r["ticker"]),
                "queried_date": first_px_date,
                "quarter": f"{pd.Timestamp(first_px_date).year}Q{(pd.Timestamp(first_px_date).month - 1) // 3 + 1}",
                "status": "ok",
                "share_class_shares_outstanding": float(r["weighted_shares_outstanding"]),
                "weighted_shares_outstanding": float(r["weighted_shares_outstanding"]),
                "lake_cik": str(r["cik"]),
                "returned_cik": str(r["cik"]),
            }
            for r in raw.tickers.to_dict(orient="records")
        ]
    )

    cfg = RiskModelConfig(
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        universe=UniverseConfig(
            est_min_market_cap_usd=1e6,
            est_min_adv_usd=1e3,
            est_min_price_usd=1.0,
            cov_min_market_cap_usd=1e5,
            cov_min_adv_usd=1e2,
            cov_min_price_usd=1.0,
            min_history_days=20,
        ),
        estimation=EstimationConfig.from_preset(
            "medium",
            start_date=raw.prices["date"].min().date() + pd.Timedelta(days=45),
            end_date=raw.prices["date"].max().date(),
            era_simulations=50,
            min_factor_coverage=0.40,
            oos_backtest_days=40,
            oos_windows=(40,),
            include_short_book_validation=True,
        ),
    )
    snap = build_risk_model(cfg, raw_data=raw, run_id="pre2011_opt130_test", save=False)
    vt = snap.validation_table.set_index("portfolio")
    assert "Optimizer 130/30 Book" in vt.index
    assert np.isfinite(float(vt.loc["Optimizer 130/30 Book", "bias_stat"]))
    assert float(vt.loc["Optimizer 130/30 Book", "bias_stat"]) > 0.2
    # All three missing factors must have strictly zero factor returns
    for missing_f in ("Value", "Profitability", "Short Interest"):
        assert np.allclose(snap.factor_returns[missing_f].to_numpy(), 0.0)
    # A-9: sanity counts persisted in validation_summary
    assert "mcap_sanity_counts" in snap.validation_summary
