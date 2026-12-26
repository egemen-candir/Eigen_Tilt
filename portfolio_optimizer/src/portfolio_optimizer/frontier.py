"""Efficient frontier and multi-parameter trade-off sweeper."""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np
import pandas as pd

from .analytics import OptimizationResult, run_optimization
from .config import OptimizationConfig
from .data_loader import RiskModelData


SWEEP_PARAM_LABELS: dict[str, str] = {
    "risk_aversion": "Risk Aversion (λ)",
    "te_cap": "Tracking Error Cap (Ann)",
    "vol_cap": "Total Vol Cap (Ann)",
    "turnover_cap": "One-Way Turnover Cap",
    "tax_aversion": "Tax Aversion (γ_tax)",
    "tax_gain_budget": "Max Realized Gain (% NAV)",
    "gross_cap": "Gross Exposure Cap",
}


def generate_sweep_grid(
    sweep_param: str,
    min_val: float,
    max_val: float,
    n_points: int = 10,
) -> np.ndarray:
    n_points = max(2, int(n_points))
    if sweep_param == "risk_aversion" and min_val > 0 and max_val / min_val >= 5.0:
        return np.geomspace(float(min_val), float(max_val), n_points)
    return np.linspace(float(min_val), float(max_val), n_points)


def sweep_frontier(
    risk_data: RiskModelData,
    base_cfg: OptimizationConfig,
    sweep_param: str,
    values: list[float] | np.ndarray,
    initial_weights: Any = None,
    benchmark_weights: Any = None,
    custom_alpha: Any = None,
    custom_scores: Any = None,
    tax_lots: Any = None,
    recent_loss_sales: pd.DataFrame | None = None,
    custom_tc: Any = None,
    custom_borrow: Any = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[pd.DataFrame, list[OptimizationResult]]:
    """Sweep a single optimization lever across grid points and return (frontier_df, results_list)."""
    if sweep_param not in SWEEP_PARAM_LABELS:
        raise ValueError(f"Unknown sweep_param '{sweep_param}'. Choose from: {list(SWEEP_PARAM_LABELS)}")

    vals = [float(v) for v in values]
    rows: list[dict[str, Any]] = []
    results: list[OptimizationResult] = []

    for idx, val in enumerate(vals):
        if progress_cb is not None:
            progress_cb(f"Solving point {idx + 1}/{len(vals)} ({sweep_param}={val:.4g})...", idx / max(len(vals), 1))

        cfg = copy.deepcopy(base_cfg)
        if sweep_param == "risk_aversion":
            if cfg.objective.risk_aversion_active_factor > 0 or cfg.objective.risk_aversion_active_specific > 0:
                cfg.objective.risk_aversion_active_factor = val
                cfg.objective.risk_aversion_active_specific = val
            else:
                cfg.objective.risk_aversion_total_factor = val
                cfg.objective.risk_aversion_total_specific = val
        elif sweep_param == "te_cap":
            cfg.constraints.max_tracking_error = val
        elif sweep_param == "vol_cap":
            cfg.constraints.max_total_vol = val
        elif sweep_param == "turnover_cap":
            cfg.constraints.max_turnover = val
        elif sweep_param == "tax_aversion":
            cfg.tax.enabled = True
            cfg.tax.tax_aversion = val
        elif sweep_param == "tax_gain_budget":
            cfg.tax.enabled = True
            cfg.tax.max_net_realized_gain_pct = val
        elif sweep_param == "gross_cap":
            cfg.constraints.gross_exposure_max = val
            cfg.constraints.max_short_exposure = max(0.0, 0.5 * (val - cfg.constraints.net_exposure_max))

        try:
            res = run_optimization(
                risk_data,
                cfg,
                initial_weights=initial_weights,
                benchmark_weights=benchmark_weights,
                custom_alpha=custom_alpha,
                custom_scores=custom_scores,
                tax_lots=tax_lots,
                recent_loss_sales=recent_loss_sales,
                custom_tc=custom_tc,
                custom_borrow=custom_borrow,
            )
            results.append(res)
            k = res.kpis
            rows.append(
                {
                    "point_idx": idx,
                    "sweep_param": sweep_param,
                    "param_value": val,
                    "status": res.status,
                    "solve_time_sec": res.solve_time_sec,
                    "total_vol_pct": k["total_vol"] * 100.0,
                    "active_te_pct": k["active_te"] * 100.0 if np.isfinite(k["active_te"]) else np.nan,
                    "expected_alpha_pct": k["expected_alpha"] * 100.0,
                    "expected_active_alpha_pct": k["expected_active_alpha"] * 100.0 if np.isfinite(k["expected_active_alpha"]) else np.nan,
                    "net_expected_return_pct": k["net_expected_return"] * 100.0,
                    "linear_tc_bps": k["linear_tc_bps"],
                    "market_impact_bps": k["market_impact_bps"],
                    "borrow_cost_bps": k["borrow_cost_bps"],
                    "net_tax_alpha_bps": k["net_tax_alpha_bps"],
                    "net_tax_alpha_usd": k["net_tax_alpha_usd"],
                    "net_realized_gain_usd": k["net_realized_gain_usd"],
                    "ex_ante_ir": k["ex_ante_ir"],
                    "ex_ante_sharpe": k["ex_ante_sharpe"],
                    "transfer_coefficient": k["transfer_coefficient"],
                    "turnover_pct": k["turnover_1way"] * 100.0,
                    "active_share_pct": k["active_share"] * 100.0 if np.isfinite(k["active_share"]) else np.nan,
                    "n_positions": k["n_positions"],
                    "used_elastic": res.used_elastic_relaxation,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "point_idx": idx,
                    "sweep_param": sweep_param,
                    "param_value": val,
                    "status": f"failed: {exc}",
                    "solve_time_sec": np.nan,
                    "total_vol_pct": np.nan,
                    "active_te_pct": np.nan,
                    "expected_alpha_pct": np.nan,
                    "expected_active_alpha_pct": np.nan,
                    "net_expected_return_pct": np.nan,
                    "linear_tc_bps": np.nan,
                    "market_impact_bps": np.nan,
                    "borrow_cost_bps": np.nan,
                    "net_tax_alpha_bps": np.nan,
                    "net_tax_alpha_usd": np.nan,
                    "net_realized_gain_usd": np.nan,
                    "ex_ante_ir": np.nan,
                    "ex_ante_sharpe": np.nan,
                    "transfer_coefficient": np.nan,
                    "turnover_pct": np.nan,
                    "active_share_pct": np.nan,
                    "n_positions": np.nan,
                    "used_elastic": False,
                }
            )

    if progress_cb is not None:
        progress_cb("Frontier sweep complete.", 1.0)

    return pd.DataFrame(rows), results
