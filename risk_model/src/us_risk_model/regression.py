"""Constrained WLS + Huber IRLS cross-sectional factor return regression.

On each trading day t:
    r_{i,t} = f_{M,t} + sum_k B^{ind}_{i,k,t-1} f^{ind}_{k,t} + sum_s B^{sty}_{i,s,t-1} f^{sty}_{s,t} + u_{i,t}
subject to the exact cap-weighted industry identification constraint:
    sum_k W_{k,t-1} f^{ind}_{k,t} = 0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import EstimationConfig, GICS_SECTORS
from .descriptors import ExposureBundle


@dataclass
class RegressionResult:
    """Outputs of the daily cross-sectional factor return estimation."""

    factor_names: list[str]
    industry_factors: list[str]
    style_factors: list[str]
    factor_returns: pd.DataFrame          # (est_dates x K)
    factor_tstats: pd.DataFrame           # (est_dates x K)
    specific_returns: pd.DataFrame        # (est_dates x N_tickers) residuals u_{i,t}
    daily_diagnostics: pd.DataFrame       # (est_dates x [r2_wls, r2_ew, n_est, n_cov, cs_disp])
    latest_exposures_B: pd.DataFrame      # (N_cov_latest x K) end-of-day T exposures


def build_exposure_matrix_for_date(
    idx: int,
    tickers: pd.Index,
    style_arrays: dict[str, np.ndarray],
    style_names: list[str],
    sector_dummy_matrix: np.ndarray,
    include_industries: bool,
) -> np.ndarray:
    """Assemble (N x K) exposure matrix B at integer time index `idx`."""
    N = len(tickers)
    n_ind = sector_dummy_matrix.shape[1] if include_industries else 0
    n_sty = len(style_names)
    K = 1 + n_ind + n_sty
    B = np.empty((N, K), dtype=np.float64)
    B[:, 0] = 1.0  # Market intercept
    col = 1
    if include_industries:
        B[:, col : col + n_ind] = sector_dummy_matrix
        col += n_ind
    for s_name in style_names:
        arr = style_arrays[s_name][idx]
        B[:, col] = np.where(np.isfinite(arr), arr, 0.0)
        col += 1
    return B


def solve_constrained_wls_day(
    B: np.ndarray,
    r: np.ndarray,
    mcap: np.ndarray,
    industry_col_slice: slice | None,
    use_huber: bool = True,
    huber_delta: float = 3.0,
    weight_cap_quantile: float = 0.95,
    return_winsor_sigma: float = 5.0,
    max_irls_iter: int = 6,
    active_col_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve single-day constrained WLS / Huber-IRLS cross-sectional regression.

    Returns:
        f_hat: (K,) estimated factor returns
        t_stats: (K,) heteroskedasticity-robust sandwich t-statistics
        r2_wls: weighted R^2
        r2_ew: equal-weighted R^2
    """
    N, K = B.shape
    if N < max(K + 5, 15):
        return np.zeros(K, dtype=np.float64), np.zeros(K, dtype=np.float64), np.nan, np.nan

    # Base WLS weights proportional to capped sqrt(market_cap)
    w_raw = np.sqrt(np.maximum(mcap, 1.0))
    if 0.0 < weight_cap_quantile < 1.0 and N >= 20:
        cap = float(np.quantile(w_raw, weight_cap_quantile))
        if cap > 0.0:
            w_raw = np.minimum(w_raw, cap)
    w_base = w_raw / float(np.sum(w_raw))

    # Cross-sectional return winsorization for factor-return stability
    r_fit = r.copy()
    if return_winsor_sigma > 0.0:
        med_r = float(np.median(r_fit))
        mad_r = float(np.median(np.abs(r_fit - med_r)))
        if mad_r > 1e-12:
            rob_sd = 1.4826 * mad_r
            r_fit = np.clip(r_fit, med_r - return_winsor_sigma * rob_sd, med_r + return_winsor_sigma * rob_sd)

    col_active = np.ones(K, dtype=bool) if active_col_mask is None else np.asarray(active_col_mask, dtype=bool)
    # Also drop any non-intercept column with zero cross-sectional variance on this day
    for c in range(1, K):
        if col_active[c] and float(np.std(B[:, c])) < 1e-12:
            col_active[c] = False

    # Build exact restriction matrix R: f = R @ theta
    if industry_col_slice is not None:
        ind_start = industry_col_slice.start
        ind_stop = industry_col_slice.stop
        ind_block = B[:, ind_start:ind_stop]
        # Market-cap weight of each sector in the estimation universe
        sec_mcap = ind_block.T @ mcap
        active_inds = [j for j in range(ind_block.shape[1]) if sec_mcap[j] > 0.0 and col_active[ind_start + j]]

        if len(active_inds) >= 2:
            # Eliminate the largest-cap active industry for numerical stability
            pivot_local = max(active_inds, key=lambda j: sec_mcap[j])
            pivot_global = ind_start + pivot_local
            free_cols: list[int] = []
            for c in range(K):
                if not col_active[c]:
                    continue
                if ind_start <= c < ind_stop:
                    loc = c - ind_start
                    if loc in active_inds and loc != pivot_local:
                        free_cols.append(c)
                else:
                    free_cols.append(c)

            R = np.zeros((K, len(free_cols)), dtype=np.float64)
            for p_idx, c in enumerate(free_cols):
                R[c, p_idx] = 1.0
                if ind_start <= c < ind_stop:
                    loc = c - ind_start
                    R[pivot_global, p_idx] = -float(sec_mcap[loc] / sec_mcap[pivot_local])
        else:
            # 0 or 1 active industries: industry factors cannot be separated from Market
            free_cols = [c for c in range(K) if col_active[c] and not (ind_start <= c < ind_stop)]
            R = np.zeros((K, len(free_cols)), dtype=np.float64)
            for p_idx, c in enumerate(free_cols):
                R[c, p_idx] = 1.0
    else:
        free_cols = [c for c in range(K) if col_active[c]]
        R = np.zeros((K, len(free_cols)), dtype=np.float64)
        for p_idx, c in enumerate(free_cols):
            R[c, p_idx] = 1.0

    B_red = B @ R
    P = B_red.shape[1]

    def _solve_weighted(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sw = np.sqrt(weights)
        Bw = B_red * sw[:, None]
        rw = r_fit * sw
        xtx = Bw.T @ Bw
        # Tiny Tikhonov stabilizer only if near-singular
        diag_scale = float(np.mean(np.diag(xtx))) if P > 0 else 1.0
        ridge = max(1e-12, 1e-10 * diag_scale)
        xtx_reg = xtx + ridge * np.eye(P, dtype=np.float64)
        try:
            theta = np.linalg.solve(xtx_reg, Bw.T @ rw)
            inv_xtx = np.linalg.inv(xtx_reg)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(Bw, rw, rcond=None)
            inv_xtx = np.linalg.pinv(xtx_reg)
        return theta, inv_xtx

    w_cur = w_base.copy()
    theta, inv_xtx = _solve_weighted(w_cur)

    if use_huber:
        for _ in range(max_irls_iter):
            resid = r_fit - B_red @ theta
            med_e = float(np.median(resid))
            mad_e = float(np.median(np.abs(resid - med_e)))
            scale = 1.4826 * mad_e
            if scale < 1e-10:
                break
            thresh = huber_delta * scale
            abs_e = np.abs(resid)
            psi = np.where(abs_e <= thresh, 1.0, thresh / np.maximum(abs_e, 1e-12))
            w_new = w_base * psi
            w_sum = float(np.sum(w_new))
            if w_sum <= 0.0:
                break
            w_new /= w_sum
            theta_new, inv_xtx_new = _solve_weighted(w_new)
            delta = float(np.max(np.abs(theta_new - theta)))
            theta, inv_xtx, w_cur = theta_new, inv_xtx_new, w_new
            if delta < 1e-8:
                break

    f_hat = R @ theta
    fitted = B @ f_hat
    resid = r_fit - fitted

    # Heteroskedasticity-consistent sandwich covariance for WLS/IRLS factor returns
    # Cov(theta) = inv_xtx @ (B_red^T diag(w_cur^2 * resid^2) B_red) @ inv_xtx
    meat_weights = (w_cur * resid) ** 2
    meat = (B_red.T * meat_weights[None, :]) @ B_red
    dof_corr = N / max(N - P, 1)
    cov_theta = dof_corr * (inv_xtx @ meat @ inv_xtx)
    cov_f = R @ cov_theta @ R.T
    se_f = np.sqrt(np.maximum(np.diag(cov_f), 0.0))
    t_stats = np.divide(f_hat, se_f, out=np.zeros_like(f_hat), where=se_f > 1e-12)

    # Weighted & equal-weighted R^2 (centered around weighted/EW mean)
    mu_w = float(np.dot(w_base, r_fit))
    tss_w = float(np.dot(w_base, (r_fit - mu_w) ** 2))
    rss_w = float(np.dot(w_base, resid ** 2))
    r2_wls = float(1.0 - rss_w / tss_w) if tss_w > 1e-16 else np.nan

    tss_ew = float(np.sum((r_fit - np.mean(r_fit)) ** 2))
    rss_ew = float(np.sum(resid ** 2))
    r2_ew = float(1.0 - rss_ew / tss_ew) if tss_ew > 1e-16 else np.nan

    return f_hat, t_stats, r2_wls, r2_ew


def run_cross_sectional_regressions(
    returns: pd.DataFrame,
    pit_mcap: pd.DataFrame,
    est_mask: pd.DataFrame,
    cov_mask: pd.DataFrame,
    exposure_bundle: ExposureBundle,
    config: EstimationConfig,
) -> RegressionResult:
    """Run daily lag-1 constrained cross-sectional regressions over the estimation window."""
    all_dates = returns.index
    tickers = est_mask.columns

    ret = returns.reindex(index=all_dates, columns=tickers)
    mcap = pit_mcap.reindex(index=all_dates, columns=tickers)
    est = est_mask.reindex(index=all_dates, columns=tickers).fillna(False)
    cov = cov_mask.reindex(index=all_dates, columns=tickers).fillna(False)

    # Determine estimation date window
    end_ts = pd.Timestamp(config.end_date) if config.end_date is not None else all_dates[-1]
    if config.start_date is not None:
        start_ts = pd.Timestamp(config.start_date)
    else:
        start_ts = end_ts - pd.Timedelta(days=int(2.5 * 365.25))

    # Need idx >= 1 so lag-1 exposures B_{t-1} exist
    valid_pos = [i for i, d in enumerate(all_dates) if i >= 1 and start_ts <= d <= end_ts]
    if len(valid_pos) < 20:
        # Fallback to available tail if custom history is shorter (e.g. unit tests)
        valid_pos = list(range(1, len(all_dates)))

    est_dates = all_dates[valid_pos]
    T_est = len(valid_pos)
    N = len(tickers)

    industry_factors = list(GICS_SECTORS) if config.include_industries else []
    style_factors = [s for s in config.style_factors if s in exposure_bundle.style_exposures]
    factor_names = ["Market"] + industry_factors + style_factors
    K = len(factor_names)

    # Precompute static (N x n_ind) GICS sector dummy matrix
    sec_series = exposure_bundle.sector_map.reindex(tickers).fillna("Industrials")
    n_ind = len(industry_factors)
    sector_dummies = np.zeros((N, n_ind), dtype=np.float64)
    if config.include_industries:
        sec_to_idx = {sec: j for j, sec in enumerate(industry_factors)}
        for i, sec in enumerate(sec_series.tolist()):
            j = sec_to_idx.get(sec)
            if j is not None:
                sector_dummies[i, j] = 1.0
        ind_slice: slice | None = slice(1, 1 + n_ind)
    else:
        ind_slice = None

    # Keep aligned arrays as float32 views to minimize RAM on 20-year histories; cast daily slices to float64
    style_arrays = {
        s: exposure_bundle.style_exposures[s].reindex(index=all_dates, columns=tickers).to_numpy(dtype=np.float32, copy=False)
        for s in style_factors
    }
    ret_arr = ret.to_numpy(dtype=np.float32, copy=False)
    mcap_arr = mcap.to_numpy(dtype=np.float32, copy=False)
    est_arr = est.to_numpy(dtype=bool, copy=False)
    cov_arr = cov.to_numpy(dtype=bool, copy=False)

    # Raw pre-imputation coverage per (date x style_factor) for dynamic factor availability (R1)
    raw_cov_df = getattr(exposure_bundle, "raw_coverage", pd.DataFrame())
    style_cov_arrays = {
        s: (
            raw_cov_df[s].reindex(all_dates).fillna(1.0).to_numpy(dtype=np.float64)
            if (not raw_cov_df.empty and s in raw_cov_df.columns)
            else np.ones(len(all_dates), dtype=np.float64)
        )
        for s in style_factors
    }
    min_cov_thresh = float(getattr(config, "min_factor_coverage", 0.0))

    f_mat = np.full((T_est, K), np.nan, dtype=np.float64)
    t_mat = np.full((T_est, K), np.nan, dtype=np.float64)
    u_mat = np.full((T_est, N), np.nan, dtype=np.float32)
    diag_rows: list[dict[str, float]] = []
    style_start_col = 1 + n_ind

    for row_i, date_pos in enumerate(valid_pos):
        # Strictly lag-1 exposures and lag-1 market cap predict day date_pos returns
        B_lag = build_exposure_matrix_for_date(
            idx=date_pos - 1,
            tickers=tickers,
            style_arrays=style_arrays,
            style_names=style_factors,
            sector_dummy_matrix=sector_dummies,
            include_industries=config.include_industries,
        )
        r_today = ret_arr[date_pos].astype(np.float64, copy=False)
        mc_lag = mcap_arr[date_pos - 1].astype(np.float64, copy=False)

        e_idx = est_arr[date_pos] & np.isfinite(r_today) & np.isfinite(mc_lag) & (mc_lag > 0.0)
        c_idx = cov_arr[date_pos] & np.isfinite(r_today)

        # Dynamic factor availability mask (strictly lag-1 coverage)
        active_cols = np.ones(K, dtype=bool)
        for s_i, s_name in enumerate(style_factors):
            if style_cov_arrays[s_name][date_pos - 1] < min_cov_thresh:
                col_idx = style_start_col + s_i
                active_cols[col_idx] = False
                B_lag[:, col_idx] = 0.0

        f_hat, t_stats, r2_wls, r2_ew = solve_constrained_wls_day(
            B=B_lag[e_idx],
            r=r_today[e_idx],
            mcap=mc_lag[e_idx],
            industry_col_slice=ind_slice,
            use_huber=config.use_huber_wls,
            huber_delta=config.huber_delta,
            weight_cap_quantile=config.weight_cap_quantile,
            return_winsor_sigma=config.return_winsor_sigma,
            active_col_mask=active_cols,
        )
        f_mat[row_i] = f_hat
        t_mat[row_i] = t_stats

        # Specific residuals for ALL coverage stocks using raw (unwinsorized) realized returns
        if np.any(c_idx):
            u_mat[row_i, c_idx] = r_today[c_idx] - B_lag[c_idx] @ f_hat

        cs_disp = float(np.nanstd(r_today[e_idx])) if int(e_idx.sum()) > 2 else np.nan
        diag_rows.append(
            {
                "r2_wls": r2_wls,
                "r2_ew": r2_ew,
                "n_est": float(int(e_idx.sum())),
                "n_cov": float(int(c_idx.sum())),
                "n_active_styles": float(int(active_cols[style_start_col:].sum())),
                "cs_return_dispersion": cs_disp,
            }
        )

    # Latest end-of-day exposure matrix B_T (for forward-looking risk forecasting)
    last_pos = valid_pos[-1]
    B_latest_full = build_exposure_matrix_for_date(
        idx=last_pos,
        tickers=tickers,
        style_arrays=style_arrays,
        style_names=style_factors,
        sector_dummy_matrix=sector_dummies,
        include_industries=config.include_industries,
    )
    # Include every ticker active in coverage universe over the last 5 trading days
    recent_window = cov_arr[max(0, last_pos - 4) : last_pos + 1]
    active_cov_latest = np.any(recent_window, axis=0)
    if not np.any(active_cov_latest):
        active_cov_latest = np.ones(N, dtype=bool)

    latest_B_df = pd.DataFrame(
        B_latest_full[active_cov_latest],
        index=tickers[active_cov_latest],
        columns=factor_names,
        dtype=np.float64,
    )
    latest_B_df.index.name = "ticker"

    return RegressionResult(
        factor_names=factor_names,
        industry_factors=industry_factors,
        style_factors=style_factors,
        factor_returns=pd.DataFrame(f_mat, index=est_dates, columns=factor_names),
        factor_tstats=pd.DataFrame(t_mat, index=est_dates, columns=factor_names),
        specific_returns=pd.DataFrame(u_mat, index=est_dates, columns=tickers),
        daily_diagnostics=pd.DataFrame(diag_rows, index=est_dates),
        latest_exposures_B=latest_B_df,
    )
