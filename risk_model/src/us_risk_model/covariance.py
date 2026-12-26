"""Cross-Sectional Factor Covariance Matrix (F) estimator.

Implements:
1. Dual-half-life EWMA covariance (fast volatility half-life, slow correlation half-life)
2. Newey-West autocorrelation & cross-autocorrelation adjustment
3. Eigenfactor Risk Adjustment (ERA; Menchero, Orr & Wang 2011)
4. Volatility Regime Adjustment (VRA)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, EstimationConfig


@dataclass
class FactorCovarianceResult:
    """Estimated daily & annualized factor covariance matrices and calibration diagnostics."""

    F_daily: pd.DataFrame
    F_annual: pd.DataFrame
    F_pre_era_annual: pd.DataFrame
    factor_vol_annual: pd.Series
    factor_corr: pd.DataFrame
    era_diagnostics: pd.DataFrame   # rank, eig_raw, eig_era, vol_bias_v, scale_gamma
    vra_scale: float
    vra_series: pd.Series           # daily VRA multiplier over estimation window


def _ewma_weights(length: int, half_life: float) -> np.ndarray:
    """Normalized exponentially decaying weights with newest observation at index -1."""
    if length <= 0:
        return np.array([], dtype=np.float64)
    if half_life <= 0:
        return np.full(length, 1.0 / length, dtype=np.float64)
    lam = np.power(0.5, 1.0 / float(half_life))
    exponents = np.arange(length - 1, -1, -1, dtype=np.float64)
    w = np.power(lam, exponents)
    return w / float(np.sum(w))


def ewma_newey_west_cov(
    X: np.ndarray,
    half_life: float,
    newey_west_lags: int = 2,
) -> np.ndarray:
    """Compute PSD-enforced EWMA covariance matrix with Bartlett Newey-West lag adjustment."""
    T, K = X.shape
    if T < 3:
        return np.eye(K, dtype=np.float64) * 1e-6

    w = _ewma_weights(T, half_life)
    mu = w @ X
    Xc = X - mu[None, :]

    # Lag-0 EWMA covariance
    cov = (Xc.T * w[None, :]) @ Xc

    # Newey-West lag adjustments with Bartlett kernel
    max_lag = min(int(newey_west_lags), max(T - 2, 0))
    for lag in range(1, max_lag + 1):
        bartlett = 1.0 - lag / (max_lag + 1.0)
        w_lag = w[lag:]
        w_lag_sum = float(np.sum(w_lag))
        if w_lag_sum <= 0.0:
            continue
        w_lag_norm = w_lag / w_lag_sum
        gamma_l = (Xc[lag:].T * w_lag_norm[None, :]) @ Xc[:-lag]
        cov = cov + bartlett * (gamma_l + gamma_l.T)

    # Symmetrize & project onto PSD cone
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals_clipped = np.maximum(eigvals, 0.0)
    cov_psd = (eigvecs * eigvals_clipped[None, :]) @ eigvecs.T
    return 0.5 * (cov_psd + cov_psd.T)


def _dual_half_life_cov(
    X: np.ndarray,
    vol_half_life: float,
    corr_half_life: float,
    newey_west_lags: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine fast-half-life volatilities with slow-half-life correlations."""
    cov_fast = ewma_newey_west_cov(X, half_life=vol_half_life, newey_west_lags=newey_west_lags)
    cov_slow = ewma_newey_west_cov(X, half_life=corr_half_life, newey_west_lags=newey_west_lags)

    vol_fast = np.sqrt(np.maximum(np.diag(cov_fast), 0.0))
    vol_slow = np.sqrt(np.maximum(np.diag(cov_slow), 0.0))

    inv_slow = np.divide(1.0, vol_slow, out=np.zeros_like(vol_slow), where=vol_slow > 1e-12)
    corr = cov_slow * np.outer(inv_slow, inv_slow)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, np.where(vol_slow > 1e-12, 1.0, 0.0))
    corr = np.clip(corr, -1.0, 1.0)

    # Ensure correlation matrix is PSD
    ev, evec = np.linalg.eigh(corr)
    ev = np.maximum(ev, 0.0)
    corr_psd = (evec * ev[None, :]) @ evec.T
    d_c = np.sqrt(np.maximum(np.diag(corr_psd), 0.0))
    inv_dc = np.divide(1.0, d_c, out=np.zeros_like(d_c), where=d_c > 1e-12)
    corr_psd = corr_psd * np.outer(inv_dc, inv_dc)
    corr_psd = 0.5 * (corr_psd + corr_psd.T)

    cov_comb = corr_psd * np.outer(vol_fast, vol_fast)
    return 0.5 * (cov_comb + cov_comb.T), vol_fast, corr_psd


def apply_eigenfactor_risk_adjustment(
    cov_raw: np.ndarray,
    T_obs: int,
    corr_half_life: float,
    n_simulations: int = 600,
    alpha: float = 1.2,
    seed: int = 20260101,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Menchero, Orr & Wang (2011) Eigenfactor Risk Adjustment (ERA).

    Corrects downward bias in small eigenfactor variances caused by finite-sample
    EWMA estimation noise—crucial for long/short mean-variance optimizers.
    Null-space modes (e.g. exact industry linear constraint) are left strictly at 0.
    """
    K = cov_raw.shape[0]
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_raw + cov_raw.T))
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    max_eig = float(eigvals[0]) if K > 0 else 0.0
    if max_eig <= 0.0 or n_simulations <= 0:
        diag_df = pd.DataFrame(
            {
                "rank": np.arange(1, K + 1),
                "eig_raw_ann": eigvals * ANNUALIZATION,
                "eig_era_ann": eigvals * ANNUALIZATION,
                "vol_bias_v": np.ones(K),
                "scale_gamma": np.ones(K),
            }
        )
        return cov_raw.copy(), diag_df

    # Only adjust non-null eigenmodes above numerical tolerance
    active_mask = eigvals > (1e-9 * max_eig)
    r = int(np.sum(active_mask))
    if r <= 1:
        diag_df = pd.DataFrame(
            {
                "rank": np.arange(1, K + 1),
                "eig_raw_ann": eigvals * ANNUALIZATION,
                "eig_era_ann": eigvals * ANNUALIZATION,
                "vol_bias_v": np.ones(K),
                "scale_gamma": np.ones(K),
            }
        )
        return cov_raw.copy(), diag_df

    lam_act = eigvals[:r]
    sqrt_lam = np.sqrt(lam_act)

    # Use effective EWMA window length (cap at 5x corr_half_life for speed while retaining ~97% weight mass)
    T_sim = min(max(int(T_obs), r + 15), max(int(round(5.0 * corr_half_life)), r + 30))
    w_sim = _ewma_weights(T_sim, corr_half_life)
    sqrt_w = np.sqrt(w_sim)

    rng = np.random.default_rng(seed)
    ratio_accum = np.zeros(r, dtype=np.float64)

    for _ in range(n_simulations):
        # Simulated weighted factor returns in true eigenbasis
        Z = rng.standard_normal((T_sim, r))
        Y_w = (Z * sqrt_w[:, None]) * sqrt_lam[None, :]
        # Demean slightly for finite-sample consistency
        Y_w = Y_w - (sqrt_w[:, None] * (sqrt_w @ Y_w)[None, :])
        S_sim = Y_w.T @ Y_w
        ev_s, U_s = np.linalg.eigh(S_sim)
        ev_s = np.maximum(ev_s[::-1], 1e-16)
        U_s = U_s[:, ::-1]
        # True variance of each estimated eigenportfolio u_k^T diag(lam_act) u_k
        true_var = (U_s ** 2).T @ lam_act
        ratio_accum += true_var / ev_s

    v_act = np.sqrt(ratio_accum / float(n_simulations))
    # Menchero-Orr-Wang scaling: gamma_k = alpha * (v_k - 1) + 1
    gamma_act = alpha * (v_act - 1.0) + 1.0
    # Bound adjustments cleanly so top eigenfactor isn't overly shrunk and tail doesn't explode
    gamma_act = np.clip(gamma_act, 0.85, 2.50)

    vol_bias_full = np.ones(K, dtype=np.float64)
    gamma_full = np.ones(K, dtype=np.float64)
    vol_bias_full[:r] = v_act
    gamma_full[:r] = gamma_act

    eigvals_era = eigvals * (gamma_full ** 2)
    cov_era = (eigvecs * eigvals_era[None, :]) @ eigvecs.T
    cov_era = 0.5 * (cov_era + cov_era.T)

    diag_df = pd.DataFrame(
        {
            "rank": np.arange(1, K + 1),
            "eig_raw_ann": eigvals * ANNUALIZATION,
            "eig_era_ann": eigvals_era * ANNUALIZATION,
            "vol_bias_v": vol_bias_full,
            "scale_gamma": gamma_full,
        }
    )
    return cov_era, diag_df


def compute_factor_vra_series(
    factor_returns: pd.DataFrame,
    vol_half_life: float,
    vra_half_life: float,
    min_scale: float = 0.70,
    max_scale: float = 1.60,
    z2_clip: float = 16.0,
) -> pd.Series:
    """Compute daily Volatility Regime Adjustment (VRA) multiplier series from factor surprises."""
    # Lagged per-factor EWMA volatility forecast
    f_df = factor_returns.fillna(0.0)
    lag_vol = f_df.ewm(halflife=max(vol_half_life, 5), min_periods=15).std().shift(1)

    # Standardized squared factor returns (capped per factor to guard against single outlier days)
    valid = lag_vol > 1e-10
    z2 = (f_df / lag_vol.where(valid)) ** 2
    if z2_clip > 0.0:
        z2 = z2.clip(upper=z2_clip)
    # Cross-sectional mean standardized squared surprise B_t^2
    b2_t = z2.mean(axis=1).fillna(1.0)

    # EWMA regime variance multiplier
    ew_b2 = b2_t.ewm(halflife=max(vra_half_life, 3), min_periods=5).mean()
    vra = np.sqrt(ew_b2.clip(lower=0.1)).clip(lower=min_scale, upper=max_scale)
    vra.name = "factor_vra_scale"
    return vra


def estimate_factor_covariance(
    factor_returns: pd.DataFrame,
    config: EstimationConfig,
) -> FactorCovarianceResult:
    """Estimate full factor covariance matrix F from daily factor returns."""
    f_clean = factor_returns.fillna(0.0)
    factors = list(f_clean.columns)
    X = f_clean.to_numpy(dtype=np.float64)
    T = X.shape[0]

    # Step 1 & 2: Dual-half-life EWMA + Newey-West
    cov_base, _, _ = _dual_half_life_cov(
        X,
        vol_half_life=config.factor_vol_half_life,
        corr_half_life=config.factor_corr_half_life,
        newey_west_lags=config.newey_west_lags,
    )

    # Step 3: Eigenfactor Risk Adjustment (ERA)
    if config.use_era and T >= 30:
        cov_era, era_diag = apply_eigenfactor_risk_adjustment(
            cov_base,
            T_obs=T,
            corr_half_life=config.factor_corr_half_life,
            n_simulations=config.era_simulations,
            alpha=config.era_shrinkage_alpha,
            seed=config.era_seed,
        )
    else:
        cov_era = cov_base.copy()
        ev = np.sort(np.maximum(np.linalg.eigvalsh(cov_base), 0.0))[::-1]
        era_diag = pd.DataFrame(
            {
                "rank": np.arange(1, len(factors) + 1),
                "eig_raw_ann": ev * ANNUALIZATION,
                "eig_era_ann": ev * ANNUALIZATION,
                "vol_bias_v": np.ones(len(factors)),
                "scale_gamma": np.ones(len(factors)),
            }
        )

    # Step 4: Volatility Regime Adjustment (VRA)
    vra_series = compute_factor_vra_series(
        f_clean,
        vol_half_life=config.factor_vol_half_life,
        vra_half_life=config.vra_half_life,
        min_scale=config.vra_min_scale,
        max_scale=config.vra_max_scale,
        z2_clip=config.factor_vra_z2_clip,
    )
    vra_scale = float(vra_series.iloc[-1]) if (config.use_vra and len(vra_series) > 0) else 1.0

    F_daily_arr = cov_era * (vra_scale ** 2)
    F_daily_arr = 0.5 * (F_daily_arr + F_daily_arr.T)
    F_annual_arr = F_daily_arr * ANNUALIZATION

    # Extract final vols and correlation matrix
    vol_ann = np.sqrt(np.maximum(np.diag(F_annual_arr), 0.0))
    inv_v = np.divide(1.0, vol_ann, out=np.zeros_like(vol_ann), where=vol_ann > 1e-12)
    corr_arr = np.clip(F_annual_arr * np.outer(inv_v, inv_v), -1.0, 1.0)
    corr_arr = 0.5 * (corr_arr + corr_arr.T)

    return FactorCovarianceResult(
        F_daily=pd.DataFrame(F_daily_arr, index=factors, columns=factors),
        F_annual=pd.DataFrame(F_annual_arr, index=factors, columns=factors),
        F_pre_era_annual=pd.DataFrame(cov_base * ANNUALIZATION, index=factors, columns=factors),
        factor_vol_annual=pd.Series(vol_ann, index=factors, name="factor_vol_annual"),
        factor_corr=pd.DataFrame(corr_arr, index=factors, columns=factors),
        era_diagnostics=era_diag,
        vra_scale=vra_scale,
        vra_series=vra_series,
    )
