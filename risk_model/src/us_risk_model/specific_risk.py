"""Institutional Specific Risk (Idiosyncratic Variance D) estimator.

Implements multi-stage specific-risk estimation:
1. Per-stock EWMA specific variance + Newey-West lag adjustment (floored against bid-ask bounce collapse)
2. Cross-sectional log-linear structural specific-risk model on exposures B (Size, ResVol, Beta, Sectors...)
3. Bayesian shrinkage blending empirical EWMA vol with structural prior (handles IPOs & short histories)
4. Specific Volatility Regime Adjustment (Specific VRA)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, EstimationConfig


@dataclass
class SpecificRiskResult:
    """Estimated per-ticker specific risk table and VRA diagnostics."""

    specific_df: pd.DataFrame        # indexed by ticker: specific_vol_daily, specific_vol_annual,
                                     # specific_var_daily, specific_var_annual, empirical_vol_annual,
                                     # structural_vol_annual, shrinkage_weight, obs_count
    specific_vra_scale: float
    specific_vra_series: pd.Series
    structural_r2: float


def _ewma_specific_var_per_stock(
    U: np.ndarray,
    half_life: float,
    newey_west_lags: int = 1,
    mad_cap_sigma: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-stock EWMA + Newey-West specific variance and observation counts."""
    T, N = U.shape
    lam = np.power(0.5, 1.0 / max(float(half_life), 1.0))
    exponents = np.arange(T - 1, -1, -1, dtype=np.float64)
    base_w = np.power(lam, exponents)

    var_out = np.full(N, np.nan, dtype=np.float64)
    obs_out = np.zeros(N, dtype=np.int64)

    for j in range(N):
        col = U[:, j]
        fin = np.isfinite(col)
        cnt = int(fin.sum())
        obs_out[j] = cnt
        if cnt < 5:
            continue

        u = col[fin]
        w = base_w[fin]
        w = w / float(np.sum(w))

        # Mild MAD-based cap so single buyout/delist glitch doesn't blow up vol
        if mad_cap_sigma > 0.0:
            med = float(np.median(u))
            mad = float(np.median(np.abs(u - med)))
            cap = max(mad_cap_sigma * 1.4826 * mad, 0.15)
            u_clean = np.clip(u, med - cap, med + cap)
        else:
            u_clean = u

        mu = float(np.dot(w, u_clean))
        uc = u_clean - mu
        v0 = float(np.dot(w, uc * uc))

        v_nw = v0
        max_lag = min(int(newey_west_lags), max(cnt - 2, 0))
        for lag in range(1, max_lag + 1):
            bartlett = 1.0 - lag / (max_lag + 1.0)
            wl = w[lag:]
            wl_sum = float(np.sum(wl))
            if wl_sum <= 0.0:
                continue
            wl = wl / wl_sum
            gamma_l = float(np.dot(wl, uc[lag:] * uc[:-lag]))
            v_nw += 2.0 * bartlett * gamma_l

        # Floor NW variance at 50% of lag-0 variance (protects against micro-cap bid-ask bounce)
        var_out[j] = max(v_nw, 0.5 * v0, 1e-8)

    return var_out, obs_out


def compute_specific_vra_series(
    specific_returns: pd.DataFrame,
    specific_vol_half_life: float,
    vra_half_life: float,
    min_scale: float = 0.70,
    max_scale: float = 1.60,
    z2_clip: float = 9.0,
) -> pd.Series:
    """Compute daily Specific Volatility Regime Adjustment (Specific VRA) series."""
    # Lagged per-stock EWMA specific volatility
    lag_vol = (
        specific_returns.ewm(halflife=max(specific_vol_half_life, 5), min_periods=20)
        .std()
        .shift(1)
    )
    valid = (lag_vol > 1e-5) & specific_returns.notna()
    z2 = (specific_returns / lag_vol.where(valid)) ** 2
    if z2_clip > 0.0:
        z2 = z2.clip(upper=z2_clip)
    # Cross-sectional mean standardized squared specific return
    cs_b2 = z2.mean(axis=1).fillna(1.0)
    ew_b2 = cs_b2.ewm(halflife=max(vra_half_life, 3), min_periods=5).mean()
    vra = np.sqrt(ew_b2.clip(lower=0.1)).clip(lower=min_scale, upper=max_scale)
    vra.name = "specific_vra_scale"
    return vra


def estimate_specific_risk(
    specific_returns: pd.DataFrame,
    latest_exposures_B: pd.DataFrame,
    config: EstimationConfig,
) -> SpecificRiskResult:
    """Estimate annualized specific risk vector D for every ticker in latest_exposures_B."""
    tickers = latest_exposures_B.index
    U_df = specific_returns.reindex(columns=tickers)
    U_arr = U_df.to_numpy(dtype=np.float64)

    emp_var, obs_counts = _ewma_specific_var_per_stock(
        U_arr,
        half_life=config.specific_vol_half_life,
        newey_west_lags=config.specific_newey_west_lags,
        mad_cap_sigma=config.specific_residual_mad_cap,
    )
    emp_vol = np.sqrt(np.maximum(emp_var, 1e-8))

    # ------------------------------------------------------------------
    # Bayesian Structural Specific Risk Model: ln(sigma_u) ~ B
    # ------------------------------------------------------------------
    B_mat = latest_exposures_B.to_numpy(dtype=np.float64)
    B_mat = np.where(np.isfinite(B_mat), B_mat, 0.0)
    N, K = B_mat.shape

    fit_mask = np.isfinite(emp_vol) & (emp_vol > 1e-5) & (obs_counts >= 40)
    if int(fit_mask.sum()) < max(K + 10, 20):
        fit_mask = np.isfinite(emp_vol) & (emp_vol > 1e-5) & (obs_counts >= 10)

    structural_r2 = 0.0
    if config.use_structural_specific_shrinkage and int(fit_mask.sum()) >= max(K + 5, 15):
        X_fit = B_mat[fit_mask]
        y_fit = np.log(emp_vol[fit_mask])

        # Ridge regression (handles exact collinearity between Market intercept and GICS dummies)
        ridge_pen = 1e-2 * np.eye(K, dtype=np.float64)
        ridge_pen[0, 0] = 0.0  # Do not penalize Market intercept
        xtx = X_fit.T @ X_fit + ridge_pen
        xty = X_fit.T @ y_fit
        try:
            beta_struct = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            beta_struct, _, _, _ = np.linalg.lstsq(X_fit, y_fit, rcond=None)

        y_pred_fit = X_fit @ beta_struct
        tss = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
        rss = float(np.sum((y_fit - y_pred_fit) ** 2))
        structural_r2 = float(1.0 - rss / tss) if tss > 1e-12 else 0.0

        log_struct = np.clip(B_mat @ beta_struct, np.log(1e-3), np.log(float(config.specific_daily_vol_cap)))
        # Jensen convexity correction: E[exp(y)] = exp(mu + 0.5*s^2), lightly damped
        resid_var = rss / max(int(fit_mask.sum()) - K, 1)
        struct_vol = np.exp(log_struct + 0.25 * min(resid_var, 0.5))
    else:
        median_vol = float(np.nanmedian(emp_vol)) if np.any(np.isfinite(emp_vol)) else 0.02
        struct_vol = np.full(N, median_vol, dtype=np.float64)

    # Bayesian shrinkage weight w_i = N_obs / (N_obs + prior_strength)
    kappa = max(float(config.specific_prior_strength), 0.0)
    if config.use_structural_specific_shrinkage and kappa > 0.0:
        w_emp = np.where(np.isfinite(emp_vol), obs_counts / (obs_counts + kappa), 0.0)
        vol_shrunk = np.where(
            np.isfinite(emp_vol),
            w_emp * emp_vol + (1.0 - w_emp) * struct_vol,
            struct_vol,
        )
    else:
        w_emp = np.where(np.isfinite(emp_vol), 1.0, 0.0)
        vol_shrunk = np.where(np.isfinite(emp_vol), emp_vol, struct_vol)

    # ------------------------------------------------------------------
    # Specific Volatility Regime Adjustment (VRA)
    # ------------------------------------------------------------------
    vra_series = compute_specific_vra_series(
        U_df,
        specific_vol_half_life=config.specific_vol_half_life,
        vra_half_life=config.vra_half_life,
        min_scale=config.specific_vra_min_scale,
        max_scale=config.vra_max_scale,
        z2_clip=config.specific_vra_z2_clip,
    )
    use_spec_vra = bool(config.use_vra and config.use_specific_vra)
    spec_vra = float(vra_series.iloc[-1]) if (use_spec_vra and len(vra_series) > 0) else 1.0

    vol_final_daily = np.clip(vol_shrunk * spec_vra, 1e-4, float(config.specific_daily_vol_cap))
    var_final_daily = vol_final_daily ** 2
    vol_final_ann = vol_final_daily * np.sqrt(ANNUALIZATION)
    var_final_ann = var_final_daily * ANNUALIZATION

    spec_df = pd.DataFrame(
        {
            "specific_vol_daily": vol_final_daily,
            "specific_vol_annual": vol_final_ann,
            "specific_var_daily": var_final_daily,
            "specific_var_annual": var_final_ann,
            "empirical_vol_annual": np.where(np.isfinite(emp_vol), emp_vol * np.sqrt(ANNUALIZATION), np.nan),
            "structural_vol_annual": struct_vol * np.sqrt(ANNUALIZATION),
            "shrinkage_weight": w_emp,
            "obs_count": obs_counts,
        },
        index=tickers,
    )
    spec_df.index.name = "ticker"

    return SpecificRiskResult(
        specific_df=spec_df,
        specific_vra_scale=spec_vra,
        specific_vra_series=vra_series,
        structural_r2=structural_r2,
    )
