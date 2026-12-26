"""Multi-year tax-aware transition path and hypothetical review budget sweep engine (C5)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from .analytics import OptimizationResult, run_optimization
from .config import OptimizationConfig
from .data_loader import RiskModelData, parse_bool_flag


@dataclass
class TransitionPathResult:
    """Multi-year sequential annual transition trajectory under a single realized-gain budget."""

    budget_label: str
    gain_budget_pct: float | None
    years: int
    path_df: pd.DataFrame
    yearly_results: list[OptimizationResult]
    final_lots_df: pd.DataFrame


@dataclass
class HypotheticalReviewSweep:
    """Comparison of multi-year transition trajectories across gain budgets (0%, 2%, 5%, No Limit)."""

    budgets: list[float | None]
    years: int
    paths_df: pd.DataFrame
    summary_df: pd.DataFrame
    paths_by_budget: dict[str, TransitionPathResult]


def _advance_iso_date_years(iso_date: str, add_years: int) -> str:
    d = date.fromisoformat(str(iso_date)[:10])
    target_year = d.year + int(add_years)
    try:
        return date(target_year, d.month, d.day).isoformat()
    except ValueError:
        # Feb 29 -> Feb 28 in non-leap years
        return date(target_year, 2, 28).isoformat()


def _format_budget_label(gain_budget_pct: float | None) -> str:
    if gain_budget_pct is None:
        return "No Limit"
    return f"{float(gain_budget_pct) * 100.0:.1f}% / yr"


def _normalize_legacy_lots(
    risk_data: RiskModelData,
    lots_df: pd.DataFrame,
    nav_usd: float,
) -> pd.DataFrame:
    """Ensure legacy lots DataFrame has explicit shares, cost_basis, acquired_date, side, and lot_id."""
    df = lots_df.copy()
    synth_col_flags = (
        [
            parse_bool_flag(v, default=False, column="is_synthetic_demo", row_ref=i)
            for i, v in df["is_synthetic_demo"].items()
        ]
        if "is_synthetic_demo" in df.columns
        else []
    )
    is_synth = bool(df.attrs.get("is_synthetic_demo_lots", False) or any(synth_col_flags))
    rows: list[dict[str, Any]] = []
    px = risk_data.last_close
    for idx, row in df.iterrows():
        t = str(row["ticker"]).strip().upper()
        if t not in risk_data.ticker_to_idx:
            continue
        ti = risk_data.ticker_to_idx[t]
        p = float(px[ti])
        side = str(row.get("side", "LONG")).strip().upper() or "LONG"
        if "shares" in row and pd.notna(row["shares"]):
            sh = abs(float(row["shares"]))
        elif "weight" in row and pd.notna(row["weight"]):
            sh = abs(float(row["weight"])) * float(nav_usd) / max(p, 1e-9)
        else:
            continue
        if sh <= 1e-8:
            continue
        cb = float(row.get("cost_basis", p))
        acq = str(row.get("acquired_date", "2022-01-10"))[:10]
        lid = str(row.get("lot_id", f"LEG_{t}_{idx}"))
        rows.append(
            {
                "lot_id": lid,
                "ticker": t,
                "side": side,
                "shares": sh,
                "cost_basis": cb,
                "acquired_date": acq,
                "is_synthetic_demo": is_synth,
            }
        )
    out = pd.DataFrame(rows)
    if is_synth:
        out.attrs["is_synthetic_demo_lots"] = True
    return out


def _roll_forward_lots(
    curr_lots: pd.DataFrame,
    res: OptimizationResult,
    as_of_date: str,
    year_num: int,
) -> pd.DataFrame:
    """Update lot ledger after a rebalance: deduct sold/covered shares and add newly purchased/shorted lots."""
    synth_col_flags = (
        [
            parse_bool_flag(v, default=False, column="is_synthetic_demo", row_ref=i)
            for i, v in curr_lots["is_synthetic_demo"].items()
        ]
        if "is_synthetic_demo" in curr_lots.columns
        else []
    )
    is_synth = bool(curr_lots.attrs.get("is_synthetic_demo_lots", False) or any(synth_col_flags))
    sold_by_lot: dict[str, float] = {}
    lot_trades = res.tax_audit.get("tax_lots_trades", pd.DataFrame())
    if isinstance(lot_trades, pd.DataFrame) and not lot_trades.empty:
        for _, tr in lot_trades.iterrows():
            lid = str(tr["lot_id"])
            sold_by_lot[lid] = sold_by_lot.get(lid, 0.0) + max(0.0, float(tr["shares_sold"]))

    next_rows: list[dict[str, Any]] = []
    for _, lot in curr_lots.iterrows():
        lid = str(lot["lot_id"])
        rem_sh = float(lot["shares"]) - sold_by_lot.get(lid, 0.0)
        if rem_sh > 1e-6:
            next_rows.append(
                {
                    "lot_id": lid,
                    "ticker": str(lot["ticker"]),
                    "side": str(lot["side"]),
                    "shares": rem_sh,
                    "cost_basis": float(lot["cost_basis"]),
                    "acquired_date": str(lot["acquired_date"]),
                    "is_synthetic_demo": is_synth,
                }
            )

    # Append newly purchased longs or newly opened shorts as fresh lots at current last_close
    tdf = res.trades_df
    if isinstance(tdf, pd.DataFrame) and not tdf.empty:
        for t_i, tr in tdf.iterrows():
            side_tr = str(tr["side"]).upper()
            sh_tr = abs(float(tr["est_shares"]))
            if sh_tr <= 1e-6:
                continue
            if side_tr == "BUY":
                next_rows.append(
                    {
                        "lot_id": f"Y{year_num}_BUY_{tr['ticker']}_{t_i}",
                        "ticker": str(tr["ticker"]),
                        "side": "LONG",
                        "shares": sh_tr,
                        "cost_basis": float(tr["last_close"]),
                        "acquired_date": as_of_date,
                        "is_synthetic_demo": is_synth,
                    }
                )
            elif side_tr == "SHORT":
                next_rows.append(
                    {
                        "lot_id": f"Y{year_num}_SH_{tr['ticker']}_{t_i}",
                        "ticker": str(tr["ticker"]),
                        "side": "SHORT",
                        "shares": sh_tr,
                        "cost_basis": float(tr["last_close"]),
                        "acquired_date": as_of_date,
                        "is_synthetic_demo": is_synth,
                    }
                )

    out = pd.DataFrame(next_rows)
    if is_synth:
        out.attrs["is_synthetic_demo_lots"] = True
    return out


def run_transition_path(
    risk_data: RiskModelData,
    base_cfg: OptimizationConfig,
    legacy_lots: pd.DataFrame,
    years: int = 5,
    gain_budget_pct: float | None = 0.02,
    benchmark_weights: pd.Series | np.ndarray | dict[str, float] | None = None,
) -> TransitionPathResult:
    """Run a multi-year sequence of annual rebalances starting from an appreciated legacy lot book.

    Each annual step holds market prices constant (static-price tax transition analysis) while
    advancing the tax-lot calendar by one year and enforcing `gain_budget_pct` of NAV per year.
    """
    n_years = max(1, int(years))
    budget_label = _format_budget_label(gain_budget_pct)
    nav = float(base_cfg.nav_usd)
    curr_lots = _normalize_legacy_lots(risk_data, legacy_lots, nav)

    yearly_results: list[OptimizationResult] = []
    rows: list[dict[str, Any]] = []
    cum_realized_usd = 0.0
    cum_tax_paid_usd = 0.0

    for yr in range(1, n_years + 1):
        step_date = _advance_iso_date_years(risk_data.as_of_date, yr - 1)
        rd_step = copy.copy(risk_data)
        rd_step.as_of_date = step_date

        cfg_y = copy.deepcopy(base_cfg)
        cfg_y.tax.enabled = True
        cfg_y.tax.max_net_realized_gain_pct = None if gain_budget_pct is None else float(gain_budget_pct)
        cfg_y.tax.max_net_realized_gain_usd = None
        if gain_budget_pct is not None:
            # Grandfather existing legacy weights above max_weight so a tight (e.g., 0%) gain budget is never
            # forced into elastic relaxation by single-name or sector/style caps.
            cfg_y.constraints.priorities["tax"] = "HARD"
            cfg_y.constraints.priorities["sector"] = "SOFT_LOW"
            cfg_y.constraints.priorities["style"] = "SOFT_LOW"
            cfg_y.constraints.priorities["tracking_error"] = "SOFT_MEDIUM"
            if not curr_lots.empty:
                px_arr = rd_step.last_close
                for t_grp, grp in curr_lots.groupby("ticker"):
                    tu = str(t_grp).strip().upper()
                    if tu in rd_step.ticker_to_idx:
                        ti = rd_step.ticker_to_idx[tu]
                        w_leg = float(grp["shares"].sum()) * float(px_arr[ti]) / max(nav, 1e-12)
                        if w_leg > float(cfg_y.constraints.max_weight) + 1e-6:
                            cfg_y.constraints.asset_bounds[tu] = [0.0, w_leg + 1e-4]

        res = run_optimization(
            rd_step,
            cfg_y,
            benchmark_weights=benchmark_weights,
            tax_lots=curr_lots,
        )
        yearly_results.append(res)
        k = res.kpis
        ta = res.tax_audit

        # Record Year 0 initial legacy baseline once from Year 1's initial analytics
        if yr == 1:
            init_long_n = int((res.w_init > 1e-6).sum())
            init_short_n = int((res.w_init < -1e-6).sum())
            rows.append(
                {
                    "budget_label": budget_label,
                    "gain_budget_pct": np.nan if gain_budget_pct is None else float(gain_budget_pct) * 100.0,
                    "year": 0,
                    "as_of_date": step_date,
                    "status": "initial",
                    "active_te_pct": float(k["initial_active_te"]) * 100.0 if np.isfinite(k["initial_active_te"]) else np.nan,
                    "total_vol_pct": float(k["initial_total_vol"]) * 100.0,
                    "n_long": init_long_n,
                    "n_short": init_short_n,
                    "turnover_1way_pct": 0.0,
                    "annual_realized_gain_pct": 0.0,
                    "cumulative_realized_gain_pct": 0.0,
                    "annual_tax_paid_usd": 0.0,
                    "cumulative_tax_paid_usd": 0.0,
                    "cumulative_tax_paid_bps": 0.0,
                    "conflicted_lot_count": 0,
                    "partial_disallowance_fallback_triggered": False,
                }
            )

        ann_realized_usd = float(ta.get("net_realized_gain_usd", 0.0))
        ann_tax_paid_usd = float(ta.get("net_tax_liability_usd", 0.0))
        cum_realized_usd += ann_realized_usd
        cum_tax_paid_usd += ann_tax_paid_usd

        rows.append(
            {
                "budget_label": budget_label,
                "gain_budget_pct": np.nan if gain_budget_pct is None else float(gain_budget_pct) * 100.0,
                "year": yr,
                "as_of_date": step_date,
                "status": res.status,
                "active_te_pct": float(k["active_te"]) * 100.0 if np.isfinite(k["active_te"]) else np.nan,
                "total_vol_pct": float(k["total_vol"]) * 100.0,
                "n_long": int(k["n_long"]),
                "n_short": int(k["n_short"]),
                "turnover_1way_pct": float(k["turnover_1way"]) * 100.0,
                "annual_realized_gain_pct": 100.0 * ann_realized_usd / max(nav, 1e-12),
                "cumulative_realized_gain_pct": 100.0 * cum_realized_usd / max(nav, 1e-12),
                "annual_tax_paid_usd": ann_tax_paid_usd,
                "cumulative_tax_paid_usd": cum_tax_paid_usd,
                "cumulative_tax_paid_bps": 10_000.0 * cum_tax_paid_usd / max(nav, 1e-12),
                "conflicted_lot_count": int(k.get("conflicted_lot_count", 0)),
                "partial_disallowance_fallback_triggered": bool(k.get("partial_disallowance_fallback_triggered", False)),
            }
        )

        curr_lots = _roll_forward_lots(curr_lots, res, step_date, yr)

    return TransitionPathResult(
        budget_label=budget_label,
        gain_budget_pct=gain_budget_pct,
        years=n_years,
        path_df=pd.DataFrame(rows),
        yearly_results=yearly_results,
        final_lots_df=curr_lots,
    )


def run_hypothetical_review_sweep(
    risk_data: RiskModelData,
    base_cfg: OptimizationConfig,
    legacy_lots: pd.DataFrame,
    budgets: tuple[float | None, ...] | list[float | None] = (0.0, 0.02, 0.05, None),
    years: int = 5,
    benchmark_weights: pd.Series | np.ndarray | dict[str, float] | None = None,
) -> HypotheticalReviewSweep:
    """Compare multi-year transition trajectories across 0%, 2%, 5%, and No-Limit gain budgets."""
    paths_by_budget: dict[str, TransitionPathResult] = {}
    all_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for b in budgets:
        tp = run_transition_path(
            risk_data,
            base_cfg,
            legacy_lots,
            years=years,
            gain_budget_pct=b,
            benchmark_weights=benchmark_weights,
        )
        paths_by_budget[tp.budget_label] = tp
        all_frames.append(tp.path_df)

        y0 = tp.path_df[tp.path_df["year"] == 0].iloc[0]
        y1 = tp.path_df[tp.path_df["year"] == 1].iloc[0]
        yf = tp.path_df[tp.path_df["year"] == tp.years].iloc[0]
        summary_rows.append(
            {
                "Gain Budget": tp.budget_label,
                "Initial TE (%)": float(y0["active_te_pct"]),
                "Year 1 TE (%)": float(y1["active_te_pct"]),
                f"Year {tp.years} TE (%)": float(yf["active_te_pct"]),
                "Initial Names": int(y0["n_long"] + y0["n_short"]),
                "Year 1 Names": int(y1["n_long"] + y1["n_short"]),
                f"Year {tp.years} Names": int(yf["n_long"] + yf["n_short"]),
                f"Cum Realized Gain Y1-{tp.years} (%)": float(yf["cumulative_realized_gain_pct"]),
                f"Cum Tax Paid Y1-{tp.years} ($)": float(yf["cumulative_tax_paid_usd"]),
                f"Cum Tax Paid Y1-{tp.years} (bps)": float(yf["cumulative_tax_paid_bps"]),
            }
        )

    return HypotheticalReviewSweep(
        budgets=list(budgets),
        years=int(years),
        paths_df=pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame(),
        summary_df=pd.DataFrame(summary_rows),
        paths_by_budget=paths_by_budget,
    )
