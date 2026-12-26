"""Tests for Euler risk attribution, CIK wash-sale tax substitutes, short crowding, and B/F/D export."""

from __future__ import annotations

import numpy as np
import pandas as pd

from us_risk_model.portfolio_tools import (
    RiskModelSnapshot,
    compute_short_crowding_scores,
    decompose_portfolio_risk,
    find_tax_loss_substitutes,
)
from us_risk_model.universe import assign_wash_sale_groups


def _make_mock_snapshot() -> RiskModelSnapshot:
    factors = ["Market", "Communication Services", "Information Technology", "Size", "Beta", "Momentum"]
    tickers = ["GOOGL", "GOOG", "META", "MSFT", "AAPL", "NVDA", "GME"]

    B = pd.DataFrame(
        [
            [1.0, 1.0, 0.0, 2.1, 1.1, 0.8],   # GOOGL
            [1.0, 1.0, 0.0, 2.1, 1.1, 0.8],   # GOOG (identical exposures, SAME CIK!)
            [1.0, 1.0, 0.0, 1.9, 1.2, 0.9],   # META (closest legal substitute to GOOGL!)
            [1.0, 0.0, 1.0, 2.3, 0.9, 0.5],   # MSFT
            [1.0, 0.0, 1.0, 2.4, 1.0, 0.4],   # AAPL
            [1.0, 0.0, 1.0, 2.2, 1.7, 1.8],   # NVDA
            [1.0, 0.0, 1.0, -1.2, 1.9, -0.7], # GME (crowded short!)
        ],
        index=tickers,
        columns=factors,
    )
    F_ann = pd.DataFrame(
        np.diag([0.025, 0.012, 0.014, 0.006, 0.010, 0.011]),
        index=factors,
        columns=factors,
    )
    spec_vols = np.array([0.18, 0.18, 0.22, 0.16, 0.17, 0.30, 0.65])
    spec_df = pd.DataFrame(
        {
            "specific_vol_daily": spec_vols / np.sqrt(252.0),
            "specific_vol_annual": spec_vols,
            "specific_var_daily": (spec_vols ** 2) / 252.0,
            "specific_var_annual": spec_vols ** 2,
            "empirical_vol_annual": spec_vols,
            "structural_vol_annual": spec_vols,
            "shrinkage_weight": 0.8,
            "obs_count": 200,
        },
        index=tickers,
    )
    meta = pd.DataFrame(
        {
            "ticker": tickers,
            "name": ["Alphabet A", "Alphabet C", "Meta Platforms", "Microsoft", "Apple", "NVIDIA", "GameStop"],
            "cik": ["0001652044", "0001652044", "0001326801", "0000789019", "0000320193", "0001045810", "0001326380"],
            "gics_sector": [
                "Communication Services",
                "Communication Services",
                "Communication Services",
                "Information Technology",
                "Information Technology",
                "Information Technology",
                "Information Technology",
            ],
            "market_cap_usd": [2.2e12, 2.2e12, 1.4e12, 3.1e12, 3.4e12, 3.0e12, 1.0e10],
            "adv_usd_21d": [4e9, 3e9, 4e9, 5e9, 6e9, 15e9, 2e8],
            "raw_beta": [1.1, 1.1, 1.2, 0.9, 1.0, 1.7, 1.9],
            "days_to_cover": [1.2, 1.3, 1.5, 1.1, 1.0, 1.4, 14.5],
            "short_interest_pct_shares": [0.008, 0.007, 0.011, 0.007, 0.006, 0.012, 0.24],
            "short_interest_change_pct": [0.02, 0.01, -0.03, 0.01, 0.00, 0.05, 0.35],
        }
    )
    meta["wash_sale_group_id"] = assign_wash_sale_groups(meta)
    meta = meta.set_index("ticker")
    meta = compute_short_crowding_scores(meta, spec_df, high_crowding_dtc=8.0, high_crowding_si_pct=0.10)

    dates = pd.bdate_range("2025-01-02", periods=5)
    return RiskModelSnapshot(
        run_id="mock_run",
        as_of_date="2025-01-08",
        exposures_B=B,
        F_annual=F_ann,
        F_pre_era_annual=F_ann.copy(),
        specific_df=spec_df,
        metadata=meta,
        factor_returns=pd.DataFrame(0.0, index=dates, columns=factors),
        factor_tstats=pd.DataFrame(0.0, index=dates, columns=factors),
        daily_diagnostics=pd.DataFrame({"r2_wls": 0.4}, index=dates),
        era_diagnostics=pd.DataFrame({"rank": [1], "scale_gamma": [1.0]}),
    )


def test_euler_risk_decomposition_exact_for_long_short():
    snap = _make_mock_snapshot()
    # 130/30 Long/Short portfolio with a crowded short (GME)
    weights = {"GOOGL": 0.45, "MSFT": 0.45, "AAPL": 0.40, "GME": -0.30}
    bm = {"MSFT": 0.50, "AAPL": 0.50}

    res = decompose_portfolio_risk(snap, weights=weights, benchmark_weights=bm)
    tot = res["total"]
    book = res["book"]

    # Exact Euler sum invariants
    assert np.isclose(tot["group_attribution"]["vol_contrib"].sum(), tot["total_vol"], atol=1e-10)
    assert np.isclose(tot["group_attribution"]["pct_of_total_risk"].sum(), 100.0, atol=1e-8)
    assert np.isclose(tot["asset_attribution"]["component_risk"].sum(), tot["total_vol"], atol=1e-10)

    # Long/Short book stats
    assert np.isclose(book["gross_exposure"], 1.60)
    assert np.isclose(book["net_exposure"], 1.00)
    assert np.isclose(book["crowded_short_pct"], 100.0)  # Entire short leg is GME (crowded)
    assert res["active"] is not None
    assert res["active"]["total_vol"] > 0.0


def test_tax_loss_substitutes_strictly_exclude_same_cik_wash_sale_group():
    snap = _make_mock_snapshot()
    res = find_tax_loss_substitutes(snap, "GOOGL", top_n=5, same_sector_only=False, include_two_stock_baskets=True)

    # GOOG MUST be excluded even though it has 0% factor TE to GOOGL!
    assert "GOOG" in res["excluded_wash_sale_tickers"]
    assert "GOOGL" in res["excluded_wash_sale_tickers"]
    singles = res["single_substitutes"]
    assert "GOOG" not in set(singles["ticker"])
    assert "GOOGL" not in set(singles["ticker"])
    # META should be the #1 IRS-safe single-stock substitute
    assert singles.iloc[0]["ticker"] == "META"

    # Optimal 2-stock basket should achieve strictly lower TE than best single substitute
    baskets = res["basket_substitutes"]
    assert not baskets.empty
    assert baskets.iloc[0]["tracking_error_ann"] < singles.iloc[0]["tracking_error_ann"]


def test_snapshot_save_load_and_npz_bundle(tmp_path):
    snap = _make_mock_snapshot()
    out_dir = snap.save(tmp_path / "run_001")
    reloaded = RiskModelSnapshot.load(out_dir)

    assert reloaded.run_id == snap.run_id
    assert list(reloaded.exposures_B.index) == list(snap.exposures_B.index)
    assert np.allclose(reloaded.F_annual.to_numpy(), snap.F_annual.to_numpy())

    npz = np.load(out_dir / "risk_model_bundle.npz", allow_pickle=False)
    assert set(["tickers", "factors", "B", "F_annual", "D_annual"]).issubset(set(npz.files))
    assert npz["B"].shape == snap.exposures_B.shape
    assert npz["F_annual"].shape == snap.F_annual.shape
    assert npz["D_annual"].shape == (len(snap.exposures_B),)
