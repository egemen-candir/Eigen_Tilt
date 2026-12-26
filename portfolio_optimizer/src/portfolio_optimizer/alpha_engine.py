"""Alpha ingestion, Grinold-Kahn score-to-alpha scaling, factor-tilt builder, and neutralization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import AlphaConfig
from .data_loader import RiskModelData


FACTOR_ALIASES: dict[str, dict[str, float]] = {
    "Quality": {"Profitability": 0.65, "Leverage": -0.35},
    "Low Volatility": {"Residual Volatility": -1.0},
    "Low Beta": {"Beta": -1.0},
    "Small Cap": {"Size": -1.0},
    "Large Cap": {"Size": 1.0},
}


def scores_to_alpha(
    scores: pd.Series | np.ndarray,
    risk_data: RiskModelData,
    ic: float = 0.05,
    vol_scale: str = "specific",
    clip_z: float = 3.5,
) -> np.ndarray:
    """Convert raw cross-sectional scores to annualized alphas via Grinold-Kahn: alpha_i = IC * vol_i * z_i."""
    if isinstance(scores, pd.Series):
        raw = pd.to_numeric(scores.reindex(risk_data.tickers), errors="coerce").to_numpy(dtype=np.float64)
    else:
        raw = np.asarray(scores, dtype=np.float64)
        if len(raw) != risk_data.n_assets:
            raise ValueError(f"Expected score vector of length {risk_data.n_assets}, got {len(raw)}.")

    finite = np.isfinite(raw)
    z = np.zeros(risk_data.n_assets, dtype=np.float64)
    if np.sum(finite) >= 2:
        mu = float(np.mean(raw[finite]))
        sd = float(np.std(raw[finite]))
        if sd > 1e-12:
            z[finite] = np.clip((raw[finite] - mu) / sd, -clip_z, clip_z)

    vols = risk_data.specific_vol_annual if vol_scale == "specific" else risk_data.total_vol_annual
    return float(ic) * vols * z


def build_factor_composite_alpha(
    risk_data: RiskModelData,
    factor_weights: dict[str, float],
    alpha_scale: float = 0.02,
    use_vol_scaling: bool = False,
    ic: float = 0.05,
) -> np.ndarray:
    """Build expected return alpha from weighted risk-model style/sector exposures in B."""
    if not factor_weights:
        return np.zeros(risk_data.n_assets, dtype=np.float64)

    factor_idx = {f: i for i, f in enumerate(risk_data.factors)}
    raw = np.zeros(risk_data.n_assets, dtype=np.float64)
    total_abs = 0.0

    for name, w in factor_weights.items():
        w_f = float(w)
        if abs(w_f) < 1e-12:
            continue
        if name in factor_idx:
            raw += w_f * risk_data.B[:, factor_idx[name]]
            total_abs += abs(w_f)
        elif name in FACTOR_ALIASES:
            for sub_name, sub_w in FACTOR_ALIASES[name].items():
                if sub_name in factor_idx:
                    raw += (w_f * sub_w) * risk_data.B[:, factor_idx[sub_name]]
                    total_abs += abs(w_f * sub_w)

    if total_abs < 1e-12:
        return np.zeros(risk_data.n_assets, dtype=np.float64)

    sd = float(np.std(raw))
    if sd < 1e-12:
        return np.zeros(risk_data.n_assets, dtype=np.float64)

    z = (raw - float(np.mean(raw))) / sd
    if use_vol_scaling:
        return float(ic) * risk_data.specific_vol_annual * np.clip(z, -3.5, 3.5)
    return float(alpha_scale) * np.clip(z, -3.5, 3.5)


def neutralize_alpha(
    alpha: np.ndarray,
    risk_data: RiskModelData,
    neutralize_market: bool = False,
    neutralize_sectors: bool = False,
    neutralize_styles: list[str] | None = None,
) -> np.ndarray:
    """Project out Market, GICS Sector, and/or Style exposures from alpha via OLS."""
    cols: list[np.ndarray] = []
    factor_idx = {f: i for i, f in enumerate(risk_data.factors)}

    if neutralize_market:
        cols.append(np.ones(risk_data.n_assets, dtype=np.float64))
    if neutralize_sectors:
        _, sec_mat = risk_data.sector_matrix()
        for r in range(sec_mat.shape[0]):
            cols.append(sec_mat[r])
    if neutralize_styles:
        for s_name in neutralize_styles:
            if s_name in factor_idx:
                cols.append(risk_data.B[:, factor_idx[s_name]])

    if not cols:
        return alpha.copy()

    X = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(X, alpha, rcond=None)
    return alpha - X @ coef


def build_alpha_vector(
    risk_data: RiskModelData,
    alpha_cfg: AlphaConfig,
    custom_alpha: pd.Series | np.ndarray | None = None,
    custom_scores: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Produce aligned annualized alpha vector (N,) and summary diagnostics."""
    n = risk_data.n_assets
    if custom_alpha is not None:
        if isinstance(custom_alpha, pd.Series):
            vec = pd.to_numeric(custom_alpha.reindex(risk_data.tickers), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        else:
            vec = np.asarray(custom_alpha, dtype=np.float64).copy()
        source_used = "custom_alpha"
    elif custom_scores is not None:
        vec = scores_to_alpha(custom_scores, risk_data, ic=alpha_cfg.ic, vol_scale=alpha_cfg.vol_scale)
        source_used = "score_to_alpha"
    elif alpha_cfg.source == "factor_composite" or alpha_cfg.factor_weights:
        vec = build_factor_composite_alpha(
            risk_data,
            alpha_cfg.factor_weights,
            alpha_scale=alpha_cfg.alpha_scale,
            use_vol_scaling=False,
            ic=alpha_cfg.ic,
        )
        source_used = "factor_composite"
    else:
        vec = np.zeros(n, dtype=np.float64)
        source_used = "none"

    if alpha_cfg.neutralize_market or alpha_cfg.neutralize_sectors or alpha_cfg.neutralize_styles:
        if np.any(np.abs(vec) > 1e-12):
            vec = neutralize_alpha(
                vec,
                risk_data,
                neutralize_market=alpha_cfg.neutralize_market,
                neutralize_sectors=alpha_cfg.neutralize_sectors,
                neutralize_styles=alpha_cfg.neutralize_styles,
            )

    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    info = {
        "source": source_used,
        "mean": float(np.mean(vec)),
        "std": float(np.std(vec)),
        "min": float(np.min(vec)),
        "max": float(np.max(vec)),
        "nonzero_count": int(np.sum(np.abs(vec) > 1e-12)),
        "neutralized": bool(alpha_cfg.neutralize_market or alpha_cfg.neutralize_sectors or alpha_cfg.neutralize_styles),
    }
    return vec, info
