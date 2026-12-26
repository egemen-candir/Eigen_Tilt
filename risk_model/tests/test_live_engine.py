"""Tests for R4 fast vectorized LiveRiskEngine (agreement to 1e-10 and sub-second benchmark)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from us_risk_model.live_engine import LiveRiskEngine
from us_risk_model.portfolio_tools import (
    RiskModelSnapshot,
    compute_short_crowding_scores,
    decompose_portfolio_risk,
)
from us_risk_model.universe import assign_wash_sale_groups


def _build_synthetic_snapshot(n_assets: int = 1000, n_factors: int = 22) -> RiskModelSnapshot:
    rng = np.random.default_rng(77)
    tickers = [f"T{i:04d}" for i in range(n_assets)]
    factors = ["Market"] + [f"Sec{k}" for k in range(11)] + [f"Sty{s}" for s in range(n_factors - 12)]

    B_arr = np.zeros((n_assets, n_factors), dtype=np.float64)
    B_arr[:, 0] = 1.0
    for i in range(n_assets):
        B_arr[i, 1 + (i % 11)] = 1.0
    B_arr[:, 12:] = rng.standard_normal((n_assets, n_factors - 12))
    B = pd.DataFrame(B_arr, index=tickers, columns=factors)

    A = rng.normal(0.0, 0.04, size=(n_factors, n_factors))
    F_arr = A @ A.T + np.diag(np.linspace(0.025, 0.002, n_factors))
    F_ann = pd.DataFrame(F_arr, index=factors, columns=factors)

    spec_vols = rng.uniform(0.12, 0.55, size=n_assets)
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
            "cik": [f"{i:010d}" for i in range(n_assets)],
            "gics_sector": [f"Sec{i % 11}" for i in range(n_assets)],
            "raw_beta": rng.uniform(0.5, 1.8, size=n_assets),
            "adv_usd_21d": rng.uniform(1e6, 5e8, size=n_assets),
            "days_to_cover": rng.uniform(0.5, 15.0, size=n_assets),
            "short_interest_pct_shares": rng.uniform(0.005, 0.22, size=n_assets),
            "short_interest_change_pct": rng.normal(0.0, 0.1, size=n_assets),
        }
    )
    meta["wash_sale_group_id"] = assign_wash_sale_groups(meta)
    meta = meta.set_index("ticker")
    meta = compute_short_crowding_scores(meta, spec_df)

    dates = pd.bdate_range("2026-01-02", periods=3)
    return RiskModelSnapshot(
        run_id="live_test",
        as_of_date="2026-01-06",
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


def test_live_engine_matches_decompose_portfolio_risk_to_1e10():
    snap = _build_synthetic_snapshot(n_assets=200)
    engine = LiveRiskEngine(snap)

    w_acc1 = {f"T{i:04d}": 0.04 for i in range(30)}
    w_acc1.update({f"T{i:04d}": -0.02 for i in range(30, 50)})
    w_bm = {f"T{i:04d}": 1.0 / 100.0 for i in range(100)}

    batch = engine.evaluate_books({"ACC_1": w_acc1}, benchmark_weights=w_bm, top_n_contributors=20)
    ev = batch["accounts"]["ACC_1"]

    ref_tot = decompose_portfolio_risk(snap, weights=w_acc1, benchmark_weights=w_bm)
    ref_long = decompose_portfolio_risk(snap, weights={k: v for k, v in w_acc1.items() if v > 0})
    ref_short = decompose_portfolio_risk(snap, weights={k: v for k, v in w_acc1.items() if v < 0})

    # Exact agreement to 1e-10 across total, long, short, active TE, beta, and factor exposures
    assert abs(ev.total_book.total_vol_ann - ref_tot["total"]["total_vol"]) < 1e-10
    assert abs(ev.total_book.factor_vol_ann - ref_tot["total"]["factor_vol"]) < 1e-10
    assert abs(ev.total_book.specific_vol_ann - ref_tot["total"]["specific_vol"]) < 1e-10
    assert abs(ev.total_book.tracking_error_ann - ref_tot["active"]["total_vol"]) < 1e-10
    assert abs(ev.total_book.beta - ref_tot["book"]["beta_adjusted_net"]) < 1e-10
    assert abs(ev.crowded_short_pct - ref_tot["book"]["crowded_short_pct"]) < 1e-10

    assert abs(ev.long_book.total_vol_ann - ref_long["total"]["total_vol"]) < 1e-10
    assert abs(ev.short_book.total_vol_ann - ref_short["total"]["total_vol"]) < 1e-10

    ref_f = ref_tot["total"]["factor_attribution"].set_index("factor")["exposure"]
    for fname, val in ev.total_book.factor_exposures.items():
        assert abs(val - float(ref_f.loc[fname])) < 1e-10

    # Top contributor matches reference CTR to 1e-10
    ref_top = ref_tot["total"]["asset_attribution"].iloc[0]
    assert ev.total_book.top_contributors[0]["ticker"] == ref_top["ticker"]
    assert abs(ev.total_book.top_contributors[0]["component_risk"] - float(ref_top["component_risk"])) < 1e-10


def test_live_engine_50_accounts_1000_stocks_under_one_second():
    snap = _build_synthetic_snapshot(n_assets=1000)
    engine = LiveRiskEngine(snap)
    rng = np.random.default_rng(12)

    accounts = {}
    for a in range(50):
        long_idx = rng.choice(1000, size=60, replace=False)
        short_idx = rng.choice(1000, size=40, replace=False)
        w = {f"T{i:04d}": 1.30 / 60.0 for i in long_idx}
        for i in short_idx:
            t = f"T{i:04d}"
            w[t] = w.get(t, 0.0) - 0.30 / 40.0
        accounts[f"ACCT_{a:03d}"] = w

    bm = {f"T{i:04d}": 1.0 / 500.0 for i in range(500)}
    t0 = time.perf_counter()
    res = engine.evaluate_books(accounts, benchmark_weights=bm, top_n_contributors=10)
    elapsed_s = time.perf_counter() - t0

    assert len(res["accounts"]) == 50
    assert len(res["summary_table"]) == 50
    assert elapsed_s < 1.0


def test_live_engine_intraday_share_positions():
    snap = _build_synthetic_snapshot(n_assets=50)
    engine = LiveRiskEngine(snap)
    shares = {"ACCT_LIVE": {"T0000": 1000, "T0001": 500, "T0002": -400}}
    prices = {"T0000": 100.0, "T0001": 200.0, "T0002": 100.0}
    res = engine.evaluate_share_positions(shares, live_prices=prices, account_navs={"ACCT_LIVE": 200_000.0})
    ev = res["accounts"]["ACCT_LIVE"]
    # Long = (100k + 100k) / 200k = 1.0, Short = -40k / 200k = -0.2
    assert np.isclose(ev.long_book.exposure_sum, 1.0)
    assert np.isclose(ev.short_book.exposure_sum, -0.2)
    assert np.isclose(ev.total_book.exposure_sum, 0.8)


def test_live_engine_desk_short_tail_addon_scales_total_risk_and_preserves_official_te():
    from us_risk_model.live_engine import DeskShortTailAddon

    snap = _build_synthetic_snapshot(n_assets=100)
    # Name two style columns Beta and Profitability so junk_short_score is active
    cols = list(snap.exposures_B.columns)
    cols[12] = "Beta"
    cols[13] = "Profitability"
    snap.exposures_B.columns = cols
    snap.F_annual.index = cols
    snap.F_annual.columns = cols

    engine = LiveRiskEngine(snap)
    q90 = float(np.quantile(engine.junk_short_score, 0.90))
    junk_tickers = [t for t, sc in zip(engine.tickers, engine.junk_short_score) if sc >= q90][:10]
    safe_tickers = [t for t, sc in zip(engine.tickers, engine.junk_short_score) if sc < q90][:10]
    assert len(junk_tickers) > 0

    w = {t: 0.10 for t in safe_tickers}
    w.update({t: -0.05 for t in junk_tickers})
    bm = {t: 1.0 / len(safe_tickers) for t in safe_tickers}

    base = engine.evaluate_books({"ACC": w}, benchmark_weights=bm)["accounts"]["ACC"]
    addon = DeskShortTailAddon.recommended()
    stressed = engine.evaluate_books({"ACC": w}, benchmark_weights=bm, desk_addon=addon)["accounts"]["ACC"]

    assert not base.addon_applied
    assert stressed.addon_applied
    assert stressed.addon_basis == "total_risk_factor_plus_specific"
    # Long book untouched (short_positions_only=True)
    assert np.isclose(stressed.long_book.total_vol_ann, base.long_book.total_vol_ann)
    # Pure junk short book scales BOTH factor vol AND specific vol (and total vol) by exact 1.09x
    assert np.isclose(stressed.short_book.factor_vol_ann, base.short_book.factor_vol_ann * 1.09, rtol=1e-10)
    assert np.isclose(stressed.short_book.specific_vol_ann, base.short_book.specific_vol_ann * 1.09, rtol=1e-10)
    assert np.isclose(stressed.short_book.total_vol_ann, base.short_book.total_vol_ann * 1.09, rtol=1e-10)
    # Official active tracking error MUST remain strictly untouched by desk add-on
    assert np.isclose(stressed.total_book.tracking_error_ann, base.total_book.tracking_error_ann, atol=1e-12)
    # Reported exposures & beta remain unscaled
    assert np.isclose(stressed.short_book.beta, base.short_book.beta, atol=1e-12)
    assert np.isclose(stressed.base_total_vol_ann, base.total_book.total_vol_ann, atol=1e-12)
    # Base engine untouched on subsequent call
    base_again = engine.evaluate_books({"ACC": w}, benchmark_weights=bm)["accounts"]["ACC"]
    assert np.isclose(base_again.total_book.total_vol_ann, base.total_book.total_vol_ann, atol=1e-12)


def test_check_regime_alerts_triggers_when_short_exceeds_medium():
    from us_risk_model.live_engine import check_regime_alerts

    snap_med = _build_synthetic_snapshot(n_assets=80)
    snap_short = _build_synthetic_snapshot(n_assets=80)
    # Scale short F up by 1.30^2 so short Market vol = 1.30x medium Market vol
    snap_short.F_annual = snap_med.F_annual * (1.30 ** 2)
    snap_short.specific_df = snap_med.specific_df.copy()

    med_eng = LiveRiskEngine(snap_med)
    sht_eng = LiveRiskEngine(snap_short)
    acc = {"ACC_1": {f"T{i:04d}": 0.05 for i in range(20)}}

    res = check_regime_alerts(med_eng, sht_eng, accounts=acc, vol_ratio_threshold=1.15)
    assert res["any_triggered"] is True
    mkt_alert = [a for a in res["alerts"] if a.scope == "market_factor"][0]
    assert mkt_alert.triggered is True
    assert np.isclose(mkt_alert.ratio, 1.30, rtol=1e-6)
    # Higher threshold (1.50x) should not trigger
    res_hi = check_regime_alerts(med_eng, sht_eng, accounts=acc, vol_ratio_threshold=1.50)
    assert res_hi["any_triggered"] is False
