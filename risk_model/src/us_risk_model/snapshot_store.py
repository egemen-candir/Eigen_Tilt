"""Date-partitioned historical snapshot series store and overnight refresh engine (R2).

Maintains a strictly causal dated series of risk model snapshots:
- Full rebuild of factor covariance F (Dual-HL EWMA + NW + ERA) and structural specific-risk
  regression coefficients on a configurable schedule ('monthly' default, or 'weekly').
- Daily refresh of coverage exposures B, EWMA+Bayesian specific risk D, and VRA multipliers.
- Compact year-partitioned Parquet storage (`exposures_B/year=YYYY/part.parquet` and
  `specific_D/year=YYYY/part.parquet`) with PyArrow predicate pushdown.
- Strict causal loader `snapshot_as_of(dt)` returning the latest snapshot with date < dt.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, EstimationConfig, RiskModelConfig
from .corporate_actions import (
    build_pit_balance_sheet_events,
    build_pit_income_statement_events,
    build_return_panels,
    compute_pit_market_cap_and_shares,
)
from .covariance import (
    _dual_half_life_cov,
    apply_eigenfactor_risk_adjustment,
    compute_factor_vra_series,
)
from .descriptors import build_style_exposures, build_yearly_coverage_report
from .pipeline import RawDataBundle, load_raw_data
from .portfolio_tools import (
    RiskModelSnapshot,
    compute_asset_risk_summary,
    compute_short_crowding_scores,
)
from .regression import build_exposure_matrix_for_date, run_cross_sectional_regressions
from .specific_risk import compute_specific_vra_series
from .stress import DEFAULT_STRESS_EPISODES, detect_sharpest_drawdown_rebound, save_episode_archive
from .universe import build_universe

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]

METADATA_LAYOUT_DATED_V1 = "dated_v1"

DATED_METADATA_COLUMNS: tuple[str, ...] = (
    "last_close",
    "market_cap_usd",
    "shares_outstanding",
    "mcap_is_proxied",
    "adv_usd_21d",
    "short_interest_shares",
    "short_interest_pct_shares",
    "days_to_cover",
    "short_interest_change_pct",
    "raw_beta",
    "raw_hsigma_ann",
    "dividend_yield",
    "book_to_price",
    "earnings_to_price",
    "roe",
    "crowding_score",
    "is_crowded_short",
    "crowding_tier",
)

STATIC_METADATA_COLUMNS: tuple[str, ...] = (
    "name",
    "primary_exchange",
    "type",
    "cik",
    "composite_figi",
    "share_class_figi",
    "ticker_root",
    "list_date",
    "wash_sale_group_id",
    "wash_sale_group_size",
    "sic_code",
    "sic_description",
    "gics_sector",
)

REFERENCE_METADATA_COLUMNS: tuple[str, ...] = (
    "active",
    "delisted_utc",
    "detail_market_cap",
    "weighted_shares_outstanding",
    "share_class_shares_outstanding",
    "total_employees",
    "currency_name",
)

_DATED_PANEL_COLUMNS: tuple[str, ...] = (
    "last_close",
    "market_cap_usd",
    "shares_outstanding",
    "adv_usd_21d",
    "short_interest_shares",
    "short_interest_pct_shares",
    "days_to_cover",
    "short_interest_change_pct",
    "raw_beta",
    "raw_hsigma_ann",
    "dividend_yield",
    "book_to_price",
    "earnings_to_price",
    "roe",
)

_NUMERIC_REFERENCE_COLUMNS: frozenset[str] = frozenset(
    {
        "detail_market_cap",
        "weighted_shares_outstanding",
        "share_class_shares_outstanding",
        "total_employees",
    }
)


def _is_rebuild_boundary(prev_dt: pd.Timestamp | None, cur_dt: pd.Timestamp, freq: str) -> bool:
    """Return True if `cur_dt` triggers a scheduled full F + structural rebuild."""
    if prev_dt is None:
        return True
    f = freq.strip().lower()
    if f == "weekly":
        return (cur_dt.isocalendar().year, cur_dt.isocalendar().week) != (
            prev_dt.isocalendar().year,
            prev_dt.isocalendar().week,
        )
    # Default: monthly
    return (cur_dt.year, cur_dt.month) != (prev_dt.year, prev_dt.month)


def _fit_structural_beta(
    B_mat: np.ndarray,
    emp_vol: np.ndarray,
    obs_counts: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit cross-sectional ridge log-linear structural specific-risk model ln(sigma_u) ~ B."""
    N, K = B_mat.shape
    fit_mask = np.isfinite(emp_vol) & (emp_vol > 1e-5) & (obs_counts >= 40)
    if int(fit_mask.sum()) < max(K + 10, 20):
        fit_mask = np.isfinite(emp_vol) & (emp_vol > 1e-5) & (obs_counts >= 10)
    if int(fit_mask.sum()) < max(K + 5, 15):
        med = float(np.nanmedian(emp_vol)) if np.any(np.isfinite(emp_vol)) else 0.02
        beta = np.zeros(K, dtype=np.float64)
        beta[0] = np.log(max(med, 1e-3))
        return beta, 0.0

    X_fit = np.where(np.isfinite(B_mat[fit_mask]), B_mat[fit_mask], 0.0)
    y_fit = np.log(emp_vol[fit_mask])

    ridge = 1e-2 * np.eye(K, dtype=np.float64)
    ridge[0, 0] = 0.0
    try:
        beta = np.linalg.solve(X_fit.T @ X_fit + ridge, X_fit.T @ y_fit)
    except np.linalg.LinAlgError:
        beta, _, _, _ = np.linalg.lstsq(X_fit, y_fit, rcond=None)

    resid = y_fit - X_fit @ beta
    resid_var = float(np.sum(resid * resid)) / max(int(fit_mask.sum()) - K, 1)
    return beta, min(resid_var, 0.5)


class DatedSnapshotStore:
    """Reader/manager for a date-partitioned risk model snapshot series."""

    def __init__(self, series_dir: Path) -> None:
        self.series_dir = Path(series_dir)
        manifest_path = self.series_dir / "series_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Snapshot series manifest not found at {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.metadata_layout: str | None = self.manifest.get("metadata_layout")
        self.factor_names: list[str] = list(self.manifest["factor_names"])
        self.daily_vra: pd.DataFrame = pd.read_parquet(self.series_dir / "daily_vra.parquet")
        self.daily_vra.index = pd.to_datetime(self.daily_vra.index)
        self.daily_vra = self.daily_vra.sort_index()
        self.available_dates: pd.DatetimeIndex = self.daily_vra.index

        self._F_schedule: pd.DataFrame | None = None
        self._metadata: pd.DataFrame | None = None
        self._factor_returns: pd.DataFrame | None = None
        self._factor_tstats: pd.DataFrame | None = None
        self._daily_diag: pd.DataFrame | None = None

    def available_range(self) -> tuple[str, str]:
        return (
            self.available_dates[0].strftime("%Y-%m-%d"),
            self.available_dates[-1].strftime("%Y-%m-%d"),
        )

    def _load_shared(self) -> None:
        if self._F_schedule is None:
            self._F_schedule = pd.read_parquet(self.series_dir / "factor_cov_F_schedule.parquet")
            self._F_schedule["rebuild_date"] = pd.to_datetime(self._F_schedule["rebuild_date"])
        if self._metadata is None:
            self._metadata = pd.read_parquet(self.series_dir / "asset_metadata.parquet")
        if self._factor_returns is None:
            self._factor_returns = pd.read_parquet(self.series_dir / "factor_returns.parquet")
            self._factor_returns.index = pd.to_datetime(self._factor_returns.index)
        if self._factor_tstats is None:
            self._factor_tstats = pd.read_parquet(self.series_dir / "factor_tstats.parquet")
            self._factor_tstats.index = pd.to_datetime(self._factor_tstats.index)
        if self._daily_diag is None:
            self._daily_diag = pd.read_parquet(self.series_dir / "daily_diagnostics.parquet")
            self._daily_diag.index = pd.to_datetime(self._daily_diag.index)

    def snapshot_as_of(self, requested_date: date | pd.Timestamp | str) -> RiskModelSnapshot:
        """Return the latest risk model snapshot whose data ends STRICTLY BEFORE `requested_date`.

        Guarantees zero look-ahead: `pd.Timestamp(snap.as_of_date) < pd.Timestamp(requested_date)`.
        """
        req_ts = pd.Timestamp(requested_date).normalize()
        pos = int(np.searchsorted(self.available_dates.to_numpy(dtype="datetime64[ns]"), req_ts.to_datetime64(), side="left")) - 1
        if pos < 0:
            raise KeyError(
                f"No snapshot exists strictly before {req_ts.strftime('%Y-%m-%d')} "
                f"(earliest available snapshot is {self.available_dates[0].strftime('%Y-%m-%d')})."
            )
        snap_dt = self.available_dates[pos]
        return self.load_exact_date(snap_dt)

    def load_exact_date(self, snap_dt: date | pd.Timestamp | str) -> RiskModelSnapshot:
        """Load the risk model snapshot for an exact stored as-of date."""
        self._load_shared()
        assert self._F_schedule is not None
        assert self._metadata is not None
        assert self._factor_returns is not None
        assert self._factor_tstats is not None
        assert self._daily_diag is not None

        dt = pd.Timestamp(snap_dt).normalize()
        if dt not in self.daily_vra.index:
            raise KeyError(f"Exact snapshot date {dt.strftime('%Y-%m-%d')} not found in series.")

        yr = dt.year
        b_part = self.series_dir / "exposures_B" / f"year={yr}" / "part.parquet"
        d_part = self.series_dir / "specific_D" / f"year={yr}" / "part.parquet"

        b_df = pd.read_parquet(b_part, filters=[("date", "==", dt)])
        b_df = b_df.drop(columns=["date"]).set_index("ticker").astype(np.float64)
        b_df = b_df.reindex(columns=self.factor_names).fillna(0.0)

        d_df = pd.read_parquet(d_part, filters=[("date", "==", dt)])
        d_df = d_df.drop(columns=["date"]).set_index("ticker")
        for col in d_df.columns:
            if col != "obs_count":
                d_df[col] = d_df[col].astype(np.float64)
        d_df = d_df.reindex(b_df.index)

        vra_row = self.daily_vra.loc[dt]
        rebuild_dt = pd.Timestamp(vra_row["rebuild_date"])
        f_vra = float(vra_row["factor_vra_scale"])

        # Reconstruct F_annual on date dt = (f_vra^2) * F_base(rebuild_dt)
        f_slice = self._F_schedule[self._F_schedule["rebuild_date"] == rebuild_dt]
        f_base = f_slice.drop(columns=["rebuild_date"]).set_index("factor").reindex(
            index=self.factor_names, columns=self.factor_names
        ).astype(np.float64)
        F_annual = f_base * (f_vra ** 2)

        # Slice historical factor returns strictly <= dt so callers can never peek past dt
        f_ret_causal = self._factor_returns.loc[:dt]
        f_tst_causal = self._factor_tstats.loc[:dt]
        diag_causal = self._daily_diag.loc[:dt]
        meta_sub = self._metadata.reindex(b_df.index).copy()

        if self.metadata_layout == METADATA_LAYOUT_DATED_V1:
            m_part = self.series_dir / "metadata_dated" / f"year={yr}" / "part.parquet"
            m_df = pd.read_parquet(m_part, filters=[("date", "==", dt)])
            m_df = m_df.drop(columns=["date"]).set_index("ticker").reindex(b_df.index)
            dated_cols = self.manifest.get("dated_metadata_columns", list(DATED_METADATA_COLUMNS))
            for col in dated_cols:
                if col not in m_df.columns:
                    continue
                if col in ("mcap_is_proxied", "is_crowded_short"):
                    meta_sub[col] = m_df[col].fillna(False).astype(bool)
                elif col == "crowding_tier":
                    meta_sub[col] = m_df[col]
                else:
                    meta_sub[col] = m_df[col].astype(np.float64)

        dt_str = dt.strftime("%Y-%m-%d")
        snap = RiskModelSnapshot(
            run_id=f"{self.manifest['series_id']}_{dt_str}",
            as_of_date=dt_str,
            exposures_B=b_df,
            F_annual=F_annual,
            F_pre_era_annual=f_base,
            specific_df=d_df,
            metadata=meta_sub,
            factor_returns=f_ret_causal,
            factor_tstats=f_tst_causal,
            daily_diagnostics=diag_causal,
            era_diagnostics=pd.DataFrame(),
            validation_summary={
                "factor_vra_scale": f_vra,
                "specific_vra_scale": float(vra_row["specific_vra_scale"]),
                "rebuild_date": rebuild_dt.strftime("%Y-%m-%d"),
            },
            config_dict=self.manifest.get("config", {}),
        )
        risk_cols = compute_asset_risk_summary(snap)
        for col in risk_cols.columns:
            snap.metadata[col] = risk_cols[col]
        return snap


def build_dated_snapshot_series(
    config: RiskModelConfig,
    series_id: str | None = None,
    raw_data: RawDataBundle | None = None,
    min_warmup_days: int = 60,
    progress_cb: ProgressCallback | None = None,
) -> DatedSnapshotStore:
    """Build a complete date-partitioned risk model snapshot series (R2).

    Full rebuild of F (Dual-HL + NW + ERA) and structural specific-risk regression runs
    on the configured schedule (`config.estimation.rebuild_freq`: 'monthly' or 'weekly'),
    while exposures B, EWMA+Bayesian specific risk D, and VRA multipliers refresh daily.
    """
    t0 = time.perf_counter()

    # Refuse overwriting any existing series folder before any computation
    if series_id is not None:
        early_series_dir = Path(config.results_dir) / "series" / series_id
        if early_series_dir.exists():
            raise FileExistsError(
                f"Snapshot series folder already exists and will not be overwritten: {early_series_dir}. "
                "Choose a new series_id."
            )

    def _report(msg: str, frac: float) -> None:
        logger.info("[%.0f%%] %s", frac * 100.0, msg)
        if progress_cb is not None:
            progress_cb(msg, frac)

    _report("Loading data lake for dated snapshot series...", 0.05)
    data = raw_data if raw_data is not None else load_raw_data(config.data_dir)

    _report("Computing split-adjusted total returns and PIT fundamentals...", 0.14)
    panels = build_return_panels(
        prices_df=data.prices,
        dividends_df=data.dividends,
        splits_df=data.splits,
        treasury_df=data.treasury_yields,
    )
    pit_bs = build_pit_balance_sheet_events(data.balance_sheets)
    pit_is = build_pit_income_statement_events(data.income_statements)
    pit_mcap, pit_shares = compute_pit_market_cap_and_shares(
        close=panels.close,
        pit_is_events=pit_is,
        ratios_df=data.ratios,
        tickers_df=data.tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
        share_class_history=data.share_class_history,
        edgar_pit_shares=data.edgar_pit_shares,
        splits_df=data.splits,
    )
    mcap_sanity_counts = dict(pit_mcap.attrs.get("mcap_sanity_counts", {}))
    mcap_is_proxied = pit_mcap.attrs.get("mcap_is_proxied")
    if mcap_sanity_counts:
        logger.info("PIT MCap sanity & proxy counts: %s", mcap_sanity_counts)

    _report("Building estimation & coverage universes...", 0.24)
    est_cfg = config.estimation
    ret_for_model = panels.excess_returns if est_cfg.use_excess_returns else panels.total_returns
    univ = build_universe(
        tickers_df=data.tickers,
        close=panels.close,
        dollar_volume=panels.dollar_volume,
        pit_mcap=pit_mcap,
        returns=ret_for_model,
        config=config.universe,
        raw_close=panels.raw_close,
        mcap_is_proxied=mcap_is_proxied,
    )

    # Prune tickers that never enter coverage on a single day (cuts ~40-50% RAM on 20-year delisted histories)
    ever_cov = univ.coverage_mask.any(axis=0)
    if ever_cov.any() and not ever_cov.all():
        keep_cols = univ.coverage_mask.columns[ever_cov]
        logger.info("Pruned universe from %d to %d ever-covered tickers for descriptor & regression memory efficiency.", len(univ.coverage_mask.columns), len(keep_cols))
        univ.estimation_mask = univ.estimation_mask[keep_cols]
        univ.coverage_mask = univ.coverage_mask[keep_cols]
        univ.adv_usd_21d = univ.adv_usd_21d[keep_cols]
        univ.metadata = univ.metadata.reindex(keep_cols)
        pit_mcap = pit_mcap.reindex(columns=keep_cols)
        pit_shares = pit_shares.reindex(columns=keep_cols)
        ret_for_model = ret_for_model.reindex(columns=keep_cols)
        if mcap_is_proxied is not None:
            mcap_is_proxied = mcap_is_proxied.reindex(columns=keep_cols).fillna(False)
    gc.collect()

    _report("Computing standardized PIT style exposures...", 0.36)
    sector_map = (
        univ.metadata["gics_sector"]
        if "gics_sector" in univ.metadata.columns
        else pd.Series("Industrials", index=univ.metadata.index)
    )
    exp_bundle = build_style_exposures(
        panels=panels,
        pit_mcap=pit_mcap,
        pit_shares=pit_shares,
        est_mask=univ.estimation_mask,
        sector_map=sector_map,
        pit_bs_events=pit_bs,
        pit_is_events=pit_is,
        short_interest_df=data.short_interest,
        ratios_df=data.ratios,
        style_factors=est_cfg.style_factors,
        winsor_sigma=est_cfg.descriptor_winsor_sigma,
        use_excess_returns=est_cfg.use_excess_returns,
        short_interest_lag_days=est_cfg.short_interest_lag_days,
        include_dated_diagnostics=True,
        descriptor_standardization=est_cfg.descriptor_standardization,
        splits_df=data.splits,
    )
    # Free heavy market panels no longer needed after exposures are built
    all_dates = panels.close.index
    del panels, pit_shares, pit_bs, pit_is
    gc.collect()

    _report("Running daily constrained WLS regressions across history...", 0.50)
    reg_res = run_cross_sectional_regressions(
        returns=ret_for_model,
        pit_mcap=pit_mcap,
        est_mask=univ.estimation_mask,
        cov_mask=univ.coverage_mask,
        exposure_bundle=exp_bundle,
        config=est_cfg,
    )
    del ret_for_model, pit_mcap
    gc.collect()

    est_dates = reg_res.factor_returns.index
    date_to_all_pos = {d: i for i, d in enumerate(all_dates)}
    tickers = univ.estimation_mask.columns
    N = len(tickers)
    factor_names = reg_res.factor_names
    industry_factors = reg_res.industry_factors
    style_factors = reg_res.style_factors
    K = len(factor_names)

    # Precompute static sector dummies and aligned float32 style views
    sec_series = exp_bundle.sector_map.reindex(tickers).fillna("Industrials")
    sector_dummies = np.zeros((N, len(industry_factors)), dtype=np.float64)
    if est_cfg.include_industries:
        sec_to_idx = {sec: j for j, sec in enumerate(industry_factors)}
        for i, sec in enumerate(sec_series.tolist()):
            j = sec_to_idx.get(sec)
            if j is not None:
                sector_dummies[i, j] = 1.0

    style_arrays = {
        s: exp_bundle.style_exposures[s].reindex(index=all_dates, columns=tickers).to_numpy(dtype=np.float32, copy=False)
        for s in style_factors
    }
    assert exp_bundle.dated_diagnostics is not None

    def _to_f32_panel_view(df: pd.DataFrame) -> np.ndarray:
        if df.index.equals(all_dates) and df.columns.equals(tickers):
            return df.to_numpy(dtype=np.float32, copy=False)
        return df.reindex(index=all_dates, columns=tickers).to_numpy(dtype=np.float32, copy=False)

    dated_arrays: dict[str, np.ndarray] = {
        col: _to_f32_panel_view(exp_bundle.dated_diagnostics[col])
        for col in _DATED_PANEL_COLUMNS
    }
    exp_bundle.dated_diagnostics = None
    if mcap_is_proxied is not None and isinstance(mcap_is_proxied, pd.DataFrame) and not mcap_is_proxied.empty:
        prox_arr = (
            mcap_is_proxied.reindex(index=all_dates, columns=tickers)
            .fillna(False)
            .to_numpy(dtype=bool, copy=False)
        )
    else:
        prox_arr = np.zeros((len(all_dates), N), dtype=bool)

    raw_cov_df = exp_bundle.raw_coverage
    style_cov_arrays = {
        s: (
            raw_cov_df[s].reindex(all_dates).fillna(1.0).to_numpy(dtype=np.float64)
            if (not raw_cov_df.empty and s in raw_cov_df.columns)
            else np.ones(len(all_dates), dtype=np.float64)
        )
        for s in style_factors
    }
    cov_arr = univ.coverage_mask.reindex(index=all_dates, columns=tickers).fillna(False).to_numpy(dtype=bool, copy=False)

    # Causal daily EWMA specific variance & observation counts (strictly <= t) in float32
    u_df = reg_res.specific_returns.reindex(index=est_dates, columns=tickers)
    u_var_ewm = u_df.pow(2).ewm(halflife=est_cfg.specific_vol_half_life, min_periods=5).mean().to_numpy(dtype=np.float32)
    u_obs_cnt = u_df.notna().cumsum().to_numpy(dtype=np.int32)

    # Causal daily Factor VRA & Specific VRA series
    f_clean = reg_res.factor_returns.fillna(0.0)
    f_arr = f_clean.to_numpy(dtype=np.float64)
    f_vra_series = (
        compute_factor_vra_series(
            f_clean,
            vol_half_life=est_cfg.factor_vol_half_life,
            vra_half_life=est_cfg.vra_half_life,
            min_scale=est_cfg.vra_min_scale,
            max_scale=est_cfg.vra_max_scale,
            z2_clip=est_cfg.factor_vra_z2_clip,
        )
        if est_cfg.use_vra
        else pd.Series(1.0, index=est_dates)
    )
    spec_vra_series = (
        compute_specific_vra_series(
            u_df,
            specific_vol_half_life=est_cfg.specific_vol_half_life,
            vra_half_life=est_cfg.vra_half_life,
            min_scale=est_cfg.specific_vra_min_scale,
            max_scale=est_cfg.vra_max_scale,
            z2_clip=est_cfg.specific_vra_z2_clip,
        )
        if (est_cfg.use_vra and est_cfg.use_specific_vra)
        else pd.Series(1.0, index=est_dates)
    )

    T_est = len(est_dates)
    warmup = min(max(int(min_warmup_days), 20), max(T_est - 1, 1))
    resolved_series_id = series_id or f"series_{est_cfg.rebuild_freq}_{est_dates[-1].strftime('%Y-%m-%d')}"
    series_dir = Path(config.results_dir) / "series" / resolved_series_id
    if series_dir.exists():
        raise FileExistsError(
            f"Snapshot series folder already exists and will not be overwritten: {series_dir}. "
            "Choose a new series_id."
        )
    series_dir.mkdir(parents=True, exist_ok=False)
    (series_dir / "exposures_B").mkdir(exist_ok=False)
    (series_dir / "specific_D").mkdir(exist_ok=False)
    (series_dir / "metadata_dated").mkdir(exist_ok=False)

    _report(f"Materializing daily partitioned snapshots ({est_cfg.rebuild_freq} F + structural rebuild)...", 0.62)

    f_schedule_frames: list[pd.DataFrame] = []
    vra_rows: list[dict[str, Any]] = []
    b_by_year: dict[int, list[pd.DataFrame]] = {}
    d_by_year: dict[int, list[pd.DataFrame]] = {}
    m_by_year: dict[int, list[pd.DataFrame]] = {}

    last_rebuild_dt: pd.Timestamp | None = None
    active_rebuild_dt: pd.Timestamp | None = None
    struct_beta: np.ndarray = np.zeros(K, dtype=np.float64)
    struct_resid_var: float = 0.0
    kappa = max(float(est_cfg.specific_prior_strength), 0.0)
    style_start_col = 1 + len(industry_factors)
    n_rebuilds = 0

    for t_idx in range(warmup, T_est):
        dt = pd.Timestamp(est_dates[t_idx]).normalize()
        all_pos = date_to_all_pos[est_dates[t_idx]]

        B_t = build_exposure_matrix_for_date(
            idx=all_pos,
            tickers=tickers,
            style_arrays=style_arrays,
            style_names=style_factors,
            sector_dummy_matrix=sector_dummies,
            include_industries=est_cfg.include_industries,
        )
        # Apply dynamic factor availability mask to B_t as of date t
        for s_i, s_name in enumerate(style_factors):
            if style_cov_arrays[s_name][all_pos] < est_cfg.min_factor_coverage:
                B_t[:, style_start_col + s_i] = 0.0

        # Active coverage universe over recent 5 trading days up to t
        recent_cov = np.any(cov_arr[max(0, all_pos - 4) : all_pos + 1], axis=0)
        if not np.any(recent_cov):
            recent_cov = np.ones(N, dtype=bool)
        cov_idx = np.flatnonzero(recent_cov)

        emp_vol_t = np.sqrt(np.maximum(u_var_ewm[t_idx, cov_idx], 1e-8))
        emp_vol_t = np.where(np.isfinite(u_var_ewm[t_idx, cov_idx]), emp_vol_t, np.nan)
        obs_t = u_obs_cnt[t_idx, cov_idx]
        B_cov = B_t[cov_idx]

        # Scheduled full rebuild of F (Dual-HL + NW + ERA) and structural specific-risk coefficients
        if _is_rebuild_boundary(last_rebuild_dt, dt, est_cfg.rebuild_freq):
            F_hist = f_arr[: t_idx + 1]
            cov_b, _, _ = _dual_half_life_cov(
                F_hist,
                vol_half_life=est_cfg.factor_vol_half_life,
                corr_half_life=est_cfg.factor_corr_half_life,
                newey_west_lags=est_cfg.newey_west_lags,
            )
            if est_cfg.use_era and (t_idx + 1) >= 30:
                cov_b, _ = apply_eigenfactor_risk_adjustment(
                    cov_b,
                    T_obs=t_idx + 1,
                    corr_half_life=est_cfg.factor_corr_half_life,
                    n_simulations=est_cfg.era_simulations,
                    alpha=est_cfg.era_shrinkage_alpha,
                    seed=est_cfg.era_seed + n_rebuilds,
                )
            f_ann_base = cov_b * ANNUALIZATION
            f_df = pd.DataFrame(f_ann_base, index=factor_names, columns=factor_names)
            f_df.insert(0, "factor", factor_names)
            f_df.insert(0, "rebuild_date", dt)
            f_schedule_frames.append(f_df.reset_index(drop=True))

            if est_cfg.use_structural_specific_shrinkage:
                struct_beta, struct_resid_var = _fit_structural_beta(B_cov, emp_vol_t, obs_t)
            else:
                med = float(np.nanmedian(emp_vol_t)) if np.any(np.isfinite(emp_vol_t)) else 0.02
                struct_beta = np.zeros(K, dtype=np.float64)
                struct_beta[0] = np.log(max(med, 1e-3))
                struct_resid_var = 0.0

            last_rebuild_dt = dt
            active_rebuild_dt = dt
            n_rebuilds += 1

        # Daily specific risk D_t via Bayesian shrinkage + Specific VRA
        log_struct = np.clip(B_cov @ struct_beta, np.log(1e-3), np.log(float(est_cfg.specific_daily_vol_cap)))
        struct_vol = np.exp(log_struct + 0.25 * struct_resid_var)
        if est_cfg.use_structural_specific_shrinkage and kappa > 0.0:
            w_emp = np.where(np.isfinite(emp_vol_t), obs_t / (obs_t + kappa), 0.0)
            vol_shrunk = np.where(np.isfinite(emp_vol_t), w_emp * emp_vol_t + (1.0 - w_emp) * struct_vol, struct_vol)
        else:
            w_emp = np.where(np.isfinite(emp_vol_t), 1.0, 0.0)
            vol_shrunk = np.where(np.isfinite(emp_vol_t), emp_vol_t, struct_vol)

        f_vra_t = float(f_vra_series.iloc[t_idx])
        s_vra_t = float(spec_vra_series.iloc[t_idx])
        vol_daily = np.clip(vol_shrunk * s_vra_t, 1e-4, float(est_cfg.specific_daily_vol_cap))
        var_daily = vol_daily ** 2
        vol_ann = vol_daily * np.sqrt(ANNUALIZATION)
        var_ann = var_daily * ANNUALIZATION

        yr = dt.year
        cov_tickers_arr = tickers[cov_idx].to_numpy(dtype=str)

        b_day = pd.DataFrame(B_cov.astype(np.float32), columns=factor_names)
        b_day.insert(0, "ticker", cov_tickers_arr)
        b_day.insert(0, "date", dt)
        b_by_year.setdefault(yr, []).append(b_day)

        d_day = pd.DataFrame(
            {
                "date": dt,
                "ticker": cov_tickers_arr,
                "specific_vol_daily": vol_daily.astype(np.float32),
                "specific_vol_annual": vol_ann.astype(np.float32),
                "specific_var_daily": var_daily.astype(np.float32),
                "specific_var_annual": var_ann.astype(np.float32),
                "empirical_vol_annual": np.where(np.isfinite(emp_vol_t), emp_vol_t * np.sqrt(ANNUALIZATION), np.nan).astype(np.float32),
                "structural_vol_annual": (struct_vol * np.sqrt(ANNUALIZATION)).astype(np.float32),
                "shrinkage_weight": w_emp.astype(np.float32),
                "obs_count": obs_t.astype(np.int32),
            }
        )
        d_by_year.setdefault(yr, []).append(d_day)

        m_day_df = pd.DataFrame(
            {
                "last_close": dated_arrays["last_close"][all_pos, cov_idx],
                "market_cap_usd": dated_arrays["market_cap_usd"][all_pos, cov_idx],
                "shares_outstanding": dated_arrays["shares_outstanding"][all_pos, cov_idx],
                "mcap_is_proxied": prox_arr[all_pos, cov_idx],
                "adv_usd_21d": dated_arrays["adv_usd_21d"][all_pos, cov_idx],
                "short_interest_shares": dated_arrays["short_interest_shares"][all_pos, cov_idx],
                "short_interest_pct_shares": dated_arrays["short_interest_pct_shares"][all_pos, cov_idx],
                "days_to_cover": dated_arrays["days_to_cover"][all_pos, cov_idx],
                "short_interest_change_pct": dated_arrays["short_interest_change_pct"][all_pos, cov_idx],
                "raw_beta": dated_arrays["raw_beta"][all_pos, cov_idx],
                "raw_hsigma_ann": dated_arrays["raw_hsigma_ann"][all_pos, cov_idx],
                "dividend_yield": dated_arrays["dividend_yield"][all_pos, cov_idx],
                "book_to_price": dated_arrays["book_to_price"][all_pos, cov_idx],
                "earnings_to_price": dated_arrays["earnings_to_price"][all_pos, cov_idx],
                "roe": dated_arrays["roe"][all_pos, cov_idx],
            },
            index=pd.Index(cov_tickers_arr, name="ticker"),
        )
        d_day_idx = pd.DataFrame(
            {"specific_vol_annual": vol_ann.astype(np.float64)},
            index=m_day_df.index,
        )
        m_day_df = compute_short_crowding_scores(
            metadata_df=m_day_df,
            specific_df=d_day_idx,
            high_crowding_dtc=est_cfg.high_crowding_dtc,
            high_crowding_si_pct=est_cfg.high_crowding_si_pct,
        )
        m_day_df["crowding_score"] = m_day_df["crowding_score"].astype(np.float32)
        m_day_df["is_crowded_short"] = m_day_df["is_crowded_short"].astype(bool)
        m_day_df = m_day_df[list(DATED_METADATA_COLUMNS)].reset_index()
        m_day_df.insert(0, "date", dt)
        m_by_year.setdefault(yr, []).append(m_day_df)

        vra_rows.append(
            {
                "date": dt,
                "rebuild_date": active_rebuild_dt,
                "factor_vra_scale": f_vra_t,
                "specific_vra_scale": s_vra_t,
            }
        )

        # Flush completed year partitions promptly to keep peak memory low over 19-year histories
        is_last = t_idx == T_est - 1
        next_yr = pd.Timestamp(est_dates[t_idx + 1]).year if not is_last else -1
        if is_last or next_yr != yr:
            b_yr_dir = series_dir / "exposures_B" / f"year={yr}"
            d_yr_dir = series_dir / "specific_D" / f"year={yr}"
            m_yr_dir = series_dir / "metadata_dated" / f"year={yr}"
            b_yr_dir.mkdir(parents=True, exist_ok=True)
            d_yr_dir.mkdir(parents=True, exist_ok=True)
            m_yr_dir.mkdir(parents=True, exist_ok=True)
            pd.concat(b_by_year.pop(yr), ignore_index=True).to_parquet(b_yr_dir / "part.parquet", index=False)
            pd.concat(d_by_year.pop(yr), ignore_index=True).to_parquet(d_yr_dir / "part.parquet", index=False)
            pd.concat(m_by_year.pop(yr), ignore_index=True).to_parquet(m_yr_dir / "part.parquet", index=False)
            frac = 0.62 + 0.30 * ((t_idx - warmup + 1) / max(T_est - warmup, 1))
            _report(f"Wrote year={yr} partitioned B, D & dated metadata snapshots ({n_rebuilds} F rebuilds so far)...", frac)

    del dated_arrays, prox_arr
    gc.collect()

    # Save F schedule, VRA table, factor returns, diagnostics, metadata, coverage report, and episodes
    _report("Writing F schedule, metadata, yearly coverage report & stress episodes...", 0.94)
    pd.concat(f_schedule_frames, ignore_index=True).to_parquet(
        series_dir / "factor_cov_F_schedule.parquet", index=False
    )
    vra_df = pd.DataFrame(vra_rows).set_index("date")
    vra_df.to_parquet(series_dir / "daily_vra.parquet")

    reg_res.factor_returns.to_parquet(series_dir / "factor_returns.parquet")
    reg_res.factor_tstats.to_parquet(series_dir / "factor_tstats.parquet")

    daily_diag = reg_res.daily_diagnostics.copy()
    daily_diag["factor_vra_scale"] = f_vra_series.reindex(daily_diag.index)
    daily_diag["specific_vra_scale"] = spec_vra_series.reindex(daily_diag.index)
    daily_diag.to_parquet(series_dir / "daily_diagnostics.parquet")

    # Save yearly coverage & imputation report (R1 & statutory/A-14)
    cov_report = build_yearly_coverage_report(
        prices_df=data.prices,
        tickers_df=data.tickers,
        balance_sheets_df=data.balance_sheets,
        income_statements_df=data.income_statements,
        short_interest_df=data.short_interest,
        raw_coverage=exp_bundle.raw_coverage,
        mcap_is_proxied=mcap_is_proxied,
        coverage_mask=univ.coverage_mask,
    )
    cov_report.to_parquet(series_dir / "yearly_coverage_report.parquet", index=False)
    cov_report.to_csv(series_dir / "yearly_coverage_report.csv", index=False)

    # Save stress episode archive (R5)
    episodes = dict(DEFAULT_STRESS_EPISODES)
    if "Market" in reg_res.factor_returns.columns:
        recent_ep = detect_sharpest_drawdown_rebound(reg_res.factor_returns["Market"], start_date="2024-01-01")
        episodes["recent_sharpest_drawdown_rebound"] = recent_ep
    save_episode_archive(series_dir / "episodes", reg_res.factor_returns, episodes=episodes)

    # Static + current-reference asset metadata only (no date-varying columns; statutory / R1)
    static_ref_cols = list(STATIC_METADATA_COLUMNS) + list(REFERENCE_METADATA_COLUMNS)
    meta_static = univ.metadata.drop(
        columns=[c for c in DATED_METADATA_COLUMNS if c in univ.metadata.columns]
    ).copy()
    for col in static_ref_cols:
        if col not in meta_static.columns:
            if col == "active":
                meta_static[col] = True
            elif col in _NUMERIC_REFERENCE_COLUMNS:
                meta_static[col] = np.nan
            else:
                meta_static[col] = None
    extra_static = [c for c in meta_static.columns if c not in static_ref_cols]
    meta_static = meta_static[static_ref_cols + extra_static]
    meta_static.to_parquet(series_dir / "asset_metadata.parquet")

    elapsed_s = time.perf_counter() - t0
    manifest = {
        "series_id": resolved_series_id,
        "built_utc": datetime.utcnow().isoformat() + "Z",
        "elapsed_seconds": round(elapsed_s, 2),
        "rebuild_freq": est_cfg.rebuild_freq,
        "metadata_layout": METADATA_LAYOUT_DATED_V1,
        "dated_metadata_columns": list(DATED_METADATA_COLUMNS),
        "static_metadata_columns": list(STATIC_METADATA_COLUMNS),
        "reference_metadata_columns": list(REFERENCE_METADATA_COLUMNS),
        "n_snapshot_dates": int(len(vra_df)),
        "n_full_rebuilds": int(n_rebuilds),
        "first_snapshot_date": vra_df.index[0].strftime("%Y-%m-%d"),
        "last_snapshot_date": vra_df.index[-1].strftime("%Y-%m-%d"),
        "factor_names": factor_names,
        "mcap_sanity_counts": mcap_sanity_counts,
        "config": config.to_dict(),
    }
    (series_dir / "series_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    _report(
        f"Dated snapshot series complete: {len(vra_df)} daily snapshots ({n_rebuilds} {est_cfg.rebuild_freq} rebuilds) in {elapsed_s:.1f}s.",
        1.0,
    )
    return DatedSnapshotStore(series_dir)
