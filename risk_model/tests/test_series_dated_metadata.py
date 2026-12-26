"""Synthetic tests for statutory point-in-time dated series metadata."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_pipeline_synthetic import _generate_synthetic_market
from us_risk_model.config import EstimationConfig, RiskModelConfig, UniverseConfig
from us_risk_model.portfolio_tools import compute_asset_risk_summary
from us_risk_model.snapshot_store import (
    DATED_METADATA_COLUMNS,
    METADATA_LAYOUT_DATED_V1,
    REFERENCE_METADATA_COLUMNS,
    STATIC_METADATA_COLUMNS,
    DatedSnapshotStore,
    build_dated_snapshot_series,
)


def _make_series_config(tmp_path, raw) -> RiskModelConfig:
    return RiskModelConfig(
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
            era_simulations=40,
            rebuild_freq="monthly",
            run_validation=False,
        ),
    )


def test_dated_metadata_as_of_snapshot_date(tmp_path) -> None:
    """R6.1: snapshot_as_of returns each snapshot's own dated metadata, static columns unchanged, exact 38+risk schema."""
    raw = _generate_synthetic_market(n_stocks=50, n_days=180)
    cfg = _make_series_config(tmp_path, raw)

    series_id = "synth_dated_meta"
    build_dated_snapshot_series(cfg, series_id=series_id, raw_data=raw, min_warmup_days=30)
    series_dir = tmp_path / "series" / series_id
    store = DatedSnapshotStore(series_dir)

    # Manifest carries layout tag and exact column group lists
    assert store.manifest["metadata_layout"] == METADATA_LAYOUT_DATED_V1
    assert store.manifest["dated_metadata_columns"] == list(DATED_METADATA_COLUMNS)
    assert store.manifest["static_metadata_columns"] == list(STATIC_METADATA_COLUMNS)
    assert store.manifest["reference_metadata_columns"] == list(REFERENCE_METADATA_COLUMNS)
    assert len(DATED_METADATA_COLUMNS) == 18
    assert len(STATIC_METADATA_COLUMNS) == 13
    assert len(REFERENCE_METADATA_COLUMNS) == 7

    # Static asset_metadata.parquet holds only static + reference columns (no dated columns)
    static_df = pd.read_parquet(series_dir / "asset_metadata.parquet")
    assert static_df.index.name == "ticker"
    assert set(static_df.columns) == set(STATIC_METADATA_COLUMNS) | set(REFERENCE_METADATA_COLUMNS)
    assert set(static_df.columns).isdisjoint(set(DATED_METADATA_COLUMNS))

    # Pick two well-separated requested dates after the first available snapshot
    avail = store.available_dates
    assert len(avail) >= 40
    req1 = avail[5]
    req2 = avail[-1]

    snap1 = store.snapshot_as_of(req1)
    snap2 = store.snapshot_as_of(req2)
    dt1 = pd.Timestamp(snap1.as_of_date)
    dt2 = pd.Timestamp(snap2.as_of_date)
    assert dt1 < req1
    assert dt2 < req2
    assert dt1 < dt2

    # Exact 38 metadata columns + risk-summary columns from compute_asset_risk_summary
    expected_38 = set(DATED_METADATA_COLUMNS) | set(STATIC_METADATA_COLUMNS) | set(REFERENCE_METADATA_COLUMNS)
    risk_cols1 = set(compute_asset_risk_summary(snap1).columns)
    risk_cols2 = set(compute_asset_risk_summary(snap2).columns)
    assert set(snap1.metadata.columns) == expected_38 | risk_cols1
    assert set(snap2.metadata.columns) == expected_38 | risk_cols2

    # Compare each snapshot's dated columns against its own metadata_dated partition rows
    for snap, dt in ((snap1, dt1), (snap2, dt2)):
        m_part = pd.read_parquet(
            series_dir / "metadata_dated" / f"year={dt.year}" / "part.parquet",
            filters=[("date", "==", dt)],
        )
        m_expected = m_part.drop(columns=["date"]).set_index("ticker").reindex(snap.exposures_B.index)
        for col in DATED_METADATA_COLUMNS:
            if col in ("mcap_is_proxied", "is_crowded_short"):
                assert (snap.metadata[col].to_numpy(dtype=bool) == m_expected[col].fillna(False).to_numpy(dtype=bool)).all()
            elif col == "crowding_tier":
                assert snap.metadata[col].tolist() == m_expected[col].tolist()
            else:
                np.testing.assert_allclose(
                    snap.metadata[col].to_numpy(dtype=np.float64),
                    m_expected[col].to_numpy(dtype=np.float64),
                    rtol=1e-6,
                    atol=1e-8,
                    equal_nan=True,
                )

    # market_cap_usd, raw_beta, and last_close genuinely change across the two dates (no future end-of-series leak)
    common = snap1.metadata.index.intersection(snap2.metadata.index)
    assert len(common) >= 20
    for col in ("last_close", "market_cap_usd", "raw_beta"):
        v1 = snap1.metadata.loc[common, col].to_numpy(dtype=np.float64)
        v2 = snap2.metadata.loc[common, col].to_numpy(dtype=np.float64)
        both_fin = np.isfinite(v1) & np.isfinite(v2)
        assert int(both_fin.sum()) >= 20
        assert int(np.sum(np.abs(v1[both_fin] - v2[both_fin]) > 1e-6)) >= 10, f"{col} did not vary between {dt1} and {dt2}"

    # last_close matches the synthetic adjusted close on each snapshot date (never a later date's close)
    px_piv = raw.prices.pivot(index="date", columns="ticker", values="close")
    for snap, dt in ((snap1, dt1), (snap2, dt2)):
        expected_close = px_piv.loc[dt].reindex(snap.metadata.index).to_numpy(dtype=np.float64)
        actual_close = snap.metadata["last_close"].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(actual_close, expected_close, rtol=1e-5, atol=1e-6)

    # Static and reference columns equal asset_metadata.parquet on both dates
    static_ref_cols = list(STATIC_METADATA_COLUMNS) + list(REFERENCE_METADATA_COLUMNS)
    for snap in (snap1, snap2):
        expected_static = static_df.reindex(snap.metadata.index)[static_ref_cols]
        pd.testing.assert_frame_equal(
            snap.metadata[static_ref_cols],
            expected_static,
            check_dtype=False,
        )


def test_dated_metadata_written_per_year(tmp_path) -> None:
    """R6.2: multi-year series writes one metadata_dated/year=YYYY/part.parquet per year matching exposures_B, and refuses overwrite."""
    # 560 business days from 2025-01-02 spans 2025, 2026, and early 2027 (3 calendar years)
    raw = _generate_synthetic_market(n_stocks=35, n_days=560)
    cfg = _make_series_config(tmp_path, raw)

    series_id = "synth_multi_year"
    build_dated_snapshot_series(cfg, series_id=series_id, raw_data=raw, min_warmup_days=30)
    series_dir = tmp_path / "series" / series_id

    m_year_dirs = sorted((series_dir / "metadata_dated").glob("year=*"))
    b_year_dirs = sorted((series_dir / "exposures_B").glob("year=*"))
    assert len(m_year_dirs) >= 3
    assert [p.name for p in m_year_dirs] == [p.name for p in b_year_dirs]

    for m_dir, b_dir in zip(m_year_dirs, b_year_dirs):
        yr = int(m_dir.name.split("=")[1])
        m_part = pd.read_parquet(m_dir / "part.parquet")
        b_part = pd.read_parquet(b_dir / "part.parquet", columns=["date", "ticker"])
        assert not m_part.empty
        assert set(pd.to_datetime(m_part["date"]).dt.year.unique().tolist()) == {yr}
        assert len(m_part) == len(b_part)
        assert list(m_part.columns) == ["date", "ticker"] + list(DATED_METADATA_COLUMNS)
        pd.testing.assert_frame_equal(
            m_part[["date", "ticker"]].reset_index(drop=True),
            b_part[["date", "ticker"]].reset_index(drop=True),
        )

    # Re-building with the same series_id raises FileExistsError and leaves the folder untouched
    manifest_before = (series_dir / "series_manifest.json").read_bytes()
    static_before = (series_dir / "asset_metadata.parquet").read_bytes()
    files_before = sorted(str(p.relative_to(series_dir)) for p in series_dir.rglob("*"))

    with pytest.raises(FileExistsError):
        build_dated_snapshot_series(cfg, series_id=series_id, raw_data=raw, min_warmup_days=30)

    assert (series_dir / "series_manifest.json").read_bytes() == manifest_before
    assert (series_dir / "asset_metadata.parquet").read_bytes() == static_before
    assert sorted(str(p.relative_to(series_dir)) for p in series_dir.rglob("*")) == files_before
