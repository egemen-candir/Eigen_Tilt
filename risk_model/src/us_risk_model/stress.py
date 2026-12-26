"""Historical stress episode replay and named factor shock engine for Long/Short books.

Supports:
1. Historical Episode Replay: applies stored daily factor returns (plus optional specific
   return scenarios) from named market episodes to a current portfolio, reporting daily
   and cumulative P&L paths separately for the Long book, Short book, and Total book.
2. Named Factor Shocks: shocks specified factors by z standard deviations over any horizon
   (1d, 5d, 21d, 252d), with both standalone and conditional correlation-propagated modes.
3. Episode Detection & Registry: standard 2009, 2020, 2022, and data-driven 2024-2026
   sharpest drawdown + snapback episode helper.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import ANNUALIZATION
from .portfolio_tools import RiskModelSnapshot, estimate_borrow_tiers_with_fallback


@dataclass(frozen=True)
class StressEpisode:
    """Named historical stress episode definition."""

    episode_id: str
    name: str
    start_date: str
    end_date: str
    description: str


DEFAULT_STRESS_EPISODES: dict[str, StressEpisode] = {
    "gfc_2009_rebound": StressEpisode(
        episode_id="gfc_2009_rebound",
        name="2009 Junk Rally / Short Squeeze",
        start_date="2009-03-09",
        end_date="2009-06-01",
        description="Post-GFC low-quality, high-beta dash-for-trash rally that severely squeezed short books.",
    ),
    "covid_2020_shock": StressEpisode(
        episode_id="covid_2020_shock",
        name="2020 COVID Crash & Rebound",
        start_date="2020-02-19",
        end_date="2020-04-30",
        description="Pandemic liquidity crash followed by rapid policy-driven snapback.",
    ),
    "rates_2022_selloff": StressEpisode(
        episode_id="rates_2022_selloff",
        name="2022 Rate & Growth Selloff",
        start_date="2022-01-03",
        end_date="2022-10-14",
        description="Fed tightening cycle driving duration/growth compression and energy/value rotation.",
    ),
    "recent_2025_tariff_shock": StressEpisode(
        episode_id="recent_2025_tariff_shock",
        name="2025 Sharp Drawdown & Snapback (Feb–Jun 2025)",
        start_date="2025-02-18",
        end_date="2025-06-12",
        description="Sharpest peak-to-trough drawdown (-19.1% to 2025-04-08) and +23.6% snapback in the 2024-2026 sample.",
    ),
}


def detect_sharpest_drawdown_rebound(
    market_returns: pd.Series,
    start_date: str = "2024-01-01",
    end_date: str | None = None,
    min_rebound_days: int = 10,
    max_rebound_days: int = 45,
) -> StressEpisode:
    """Identify the sharpest peak-to-trough drawdown plus subsequent snapback in a return series."""
    s = market_returns.dropna().sort_index()
    s = s[s.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        s = s[s.index <= pd.Timestamp(end_date)]
    if len(s) < 15:
        return DEFAULT_STRESS_EPISODES["recent_2025_tariff_shock"]

    wealth = (1.0 + s).cumprod()
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0

    trough_dt = drawdown.idxmin()
    max_dd = float(drawdown.loc[trough_dt])
    # Peak date immediately preceding trough
    pre_trough = wealth.loc[:trough_dt]
    peak_dt = pre_trough.idxmax()

    # Rebound end date: highest wealth within [min_rebound_days, max_rebound_days] trading days after trough
    trough_pos = int(wealth.index.get_loc(trough_dt))
    hi_pos = min(len(wealth) - 1, trough_pos + max_rebound_days)
    lo_pos = min(hi_pos, trough_pos + min_rebound_days)
    post_slice = wealth.iloc[lo_pos : hi_pos + 1]
    rebound_dt = post_slice.idxmax() if len(post_slice) > 0 else wealth.index[hi_pos]
    rebound_ret = float(wealth.loc[rebound_dt] / wealth.loc[trough_dt] - 1.0)

    return StressEpisode(
        episode_id="recent_sharpest_drawdown_rebound",
        name=f"Recent Drop & Rebound ({peak_dt.strftime('%b %Y')}–{rebound_dt.strftime('%b %Y')})",
        start_date=peak_dt.strftime("%Y-%m-%d"),
        end_date=rebound_dt.strftime("%Y-%m-%d"),
        description=(
            f"Sharpest peak-to-trough drawdown ({max_dd*100:.1f}%) from {peak_dt.strftime('%Y-%m-%d')} "
            f"to {trough_dt.strftime('%Y-%m-%d')} followed by {rebound_ret*100:+.1f}% rebound through "
            f"{rebound_dt.strftime('%Y-%m-%d')}."
        ),
    )


def _align_weights(snapshot: RiskModelSnapshot, weights: Mapping[str, float] | pd.Series) -> tuple[np.ndarray, list[str]]:
    w_s = pd.Series(weights, dtype=np.float64)
    w_s.index = w_s.index.astype(str).str.strip().str.upper()
    w_s = w_s.groupby(level=0).sum()
    covered = snapshot.exposures_B.index
    missing = [t for t in w_s.index if t not in covered]
    w_vec = w_s.reindex(covered).fillna(0.0).to_numpy(dtype=np.float64)
    return w_vec, missing


def _summarize_path(daily_ret: pd.Series) -> dict[str, Any]:
    if daily_ret.empty:
        return {
            "cumulative_return": 0.0,
            "max_drawdown": 0.0,
            "worst_day": 0.0,
            "best_day": 0.0,
            "n_days": 0,
        }
    wealth = (1.0 + daily_ret).cumprod()
    dd = wealth / wealth.cummax() - 1.0
    return {
        "cumulative_return": float(wealth.iloc[-1] - 1.0),
        "max_drawdown": float(dd.min()),
        "worst_day": float(daily_ret.min()),
        "best_day": float(daily_ret.max()),
        "n_days": int(len(daily_ret)),
    }


def replay_historical_episode(
    snapshot: RiskModelSnapshot,
    weights: Mapping[str, float] | pd.Series,
    episode_factor_returns: pd.DataFrame,
    episode: StressEpisode | None = None,
    specific_scenario: str = "none",
    historical_specific_returns: pd.DataFrame | None = None,
    specific_squeeze_sigma: float = 2.0,
) -> dict[str, Any]:
    """Replay a historical episode's daily factor returns through current portfolio exposures.

    Args:
        snapshot: Current risk model snapshot providing exposures B and specific risk D.
        weights: Portfolio weights (negative for short positions).
        episode_factor_returns: Daily factor returns covering the episode dates.
        episode: Optional StressEpisode defining [start_date, end_date] slice.
        specific_scenario:
            - "none": pure factor replay (specific return = 0)
            - "historical_matched": adds historical specific residuals for tickers present in both
            - "crowded_short_squeeze": applies an adverse +specific_squeeze_sigma idiosyncratic
              shock distributed evenly across the episode to crowded short positions
        historical_specific_returns: Optional (date x ticker) specific residuals for "historical_matched".
        specific_squeeze_sigma: Total idiosyncratic sigma shock on crowded shorts in squeeze scenario.
    """
    f_ep = episode_factor_returns.copy()
    f_ep.index = pd.to_datetime(f_ep.index)
    f_ep = f_ep.sort_index()
    if episode is not None:
        f_ep = f_ep.loc[pd.Timestamp(episode.start_date) : pd.Timestamp(episode.end_date)]

    if f_ep.empty:
        raise ValueError("Episode factor return slice is empty for the requested date window.")

    common_factors = [f for f in snapshot.factor_names if f in f_ep.columns]
    if not common_factors:
        raise ValueError("No overlapping factor names between snapshot and episode_factor_returns.")

    B = snapshot.exposures_B[common_factors].to_numpy(dtype=np.float64)
    F_mat = f_ep[common_factors].fillna(0.0).to_numpy(dtype=np.float64)  # (T_ep, K_c)
    dates = f_ep.index
    T_ep = len(dates)

    w_tot, missing = _align_weights(snapshot, weights)
    w_long = np.maximum(w_tot, 0.0)
    w_short = np.minimum(w_tot, 0.0)

    x_long = B.T @ w_long
    x_short = B.T @ w_short
    x_tot = B.T @ w_tot

    r_long_fac = F_mat @ x_long
    r_short_fac = F_mat @ x_short
    r_tot_fac = F_mat @ x_tot

    # Optional specific-return scenario
    r_long_spec = np.zeros(T_ep, dtype=np.float64)
    r_short_spec = np.zeros(T_ep, dtype=np.float64)

    if specific_scenario == "historical_matched" and historical_specific_returns is not None:
        u_ep = historical_specific_returns.copy()
        u_ep.index = pd.to_datetime(u_ep.index)
        u_ep = u_ep.reindex(index=dates, columns=snapshot.exposures_B.index).fillna(0.0).to_numpy(dtype=np.float64)
        r_long_spec = u_ep @ w_long
        r_short_spec = u_ep @ w_short
    elif specific_scenario == "crowded_short_squeeze":
        meta = snapshot.metadata.reindex(snapshot.exposures_B.index)
        is_crowd = (
            meta["is_crowded_short"].fillna(False).to_numpy(dtype=bool)
            if "is_crowded_short" in meta.columns
            else np.zeros(len(w_tot), dtype=bool)
        )
        spec_vol_daily = snapshot.specific_df.reindex(snapshot.exposures_B.index)["specific_vol_daily"].fillna(0.0).to_numpy(dtype=np.float64)
        # Adverse positive return on shorted crowded stocks = loss for short book
        adv_stock_ret = np.where(is_crowd & (w_short < -1e-12), specific_squeeze_sigma * spec_vol_daily / np.sqrt(max(T_ep, 1)), 0.0)
        r_short_spec = np.full(T_ep, float(np.dot(w_short, adv_stock_ret)), dtype=np.float64)

    r_tot_spec = r_long_spec + r_short_spec
    r_long = pd.Series(r_long_fac + r_long_spec, index=dates, name="long_daily_ret")
    r_short = pd.Series(r_short_fac + r_short_spec, index=dates, name="short_daily_ret")
    r_tot = pd.Series(r_tot_fac + r_tot_spec, index=dates, name="total_daily_ret")

    paths = pd.DataFrame(
        {
            "long_daily_ret": r_long,
            "short_daily_ret": r_short,
            "total_daily_ret": r_tot,
            "long_cum_ret": (1.0 + r_long).cumprod() - 1.0,
            "short_cum_ret": (1.0 + r_short).cumprod() - 1.0,
            "total_cum_ret": (1.0 + r_tot).cumprod() - 1.0,
            "total_factor_daily_ret": r_tot_fac,
            "total_specific_daily_ret": r_tot_spec,
        },
        index=dates,
    )
    paths.index.name = "date"

    # Additive per-factor P&L attribution across episode
    cum_f = np.sum(F_mat, axis=0)
    factor_attrib = pd.DataFrame(
        {
            "factor": common_factors,
            "episode_factor_return": cum_f,
            "long_exposure": x_long,
            "short_exposure": x_short,
            "total_exposure": x_tot,
            "long_pnl": x_long * cum_f,
            "short_pnl": x_short * cum_f,
            "total_pnl": x_tot * cum_f,
        }
    ).sort_values("total_pnl", ascending=True).reset_index(drop=True)

    # Indicative short-book borrow cost with labeled pre-2018 price/vol fallback
    ep_ref_date = episode.start_date if episode is not None else dates[0].strftime("%Y-%m-%d")
    borrow_df = estimate_borrow_tiers_with_fallback(
        snapshot.metadata.reindex(snapshot.exposures_B.index),
        snapshot.specific_df.reindex(snapshot.exposures_B.index),
        as_of_date=ep_ref_date,
    )
    abs_short = np.abs(w_short)
    short_gross = float(np.sum(abs_short))
    if short_gross > 1e-12:
        fees_arr = borrow_df["estimated_borrow_fee_bps"].to_numpy(dtype=np.float64)
        wavg_fee_bps = float(np.dot(abs_short, fees_arr) / short_gross)
        ep_borrow_drag = -(short_gross * (wavg_fee_bps / 10_000.0) * (T_ep / float(ANNUALIZATION)))
        tier_weights: dict[str, float] = {}
        for t_lbl, wt in zip(borrow_df["borrow_tier"].tolist(), abs_short):
            if wt > 1e-12:
                tier_weights[t_lbl] = tier_weights.get(t_lbl, 0.0) + float(wt / short_gross * 100.0)
    else:
        wavg_fee_bps = 0.0
        ep_borrow_drag = 0.0
        tier_weights = {}

    borrow_source = str(borrow_df["borrow_source"].iloc[0]) if len(borrow_df) > 0 else "none"
    short_sum = _summarize_path(r_short)
    tot_sum = _summarize_path(r_tot)
    borrow_summary = {
        "borrow_source": borrow_source,
        "short_gross_exposure": short_gross,
        "weighted_avg_borrow_fee_bps": round(wavg_fee_bps, 1),
        "episode_borrow_drag": float(ep_borrow_drag),
        "short_cum_ret_net_of_borrow": float(short_sum["cumulative_return"] + ep_borrow_drag),
        "total_cum_ret_net_of_borrow": float(tot_sum["cumulative_return"] + ep_borrow_drag),
        "short_tier_weights_pct": {k: round(v, 1) for k, v in sorted(tier_weights.items())},
    }

    return {
        "episode": asdict(episode) if episode is not None else None,
        "specific_scenario": specific_scenario,
        "missing_tickers": missing,
        "summary": {
            "long": _summarize_path(r_long),
            "short": short_sum,
            "total": tot_sum,
        },
        "borrow": borrow_summary,
        "paths": paths,
        "factor_attribution": factor_attrib,
    }


def run_factor_shocks(
    snapshot: RiskModelSnapshot,
    weights: Mapping[str, float] | pd.Series,
    shocks_sigma: Mapping[str, float],
    horizon_days: int = 1,
    propagate_correlations: bool = False,
) -> dict[str, Any]:
    """Shock named factors by z standard deviations and report Long / Short / Total P&L.

    Args:
        snapshot: Risk model snapshot providing exposures B and factor covariance F.
        weights: Portfolio weights (negative for short positions).
        shocks_sigma: Mapping of factor_name -> shock size in standard deviations
            (e.g., {"Profitability": -3.0, "Beta": +3.0}).
        horizon_days: Volatility scaling horizon in trading days (1 = daily, 5 = weekly,
            21 = monthly, 252 = annualized).
        propagate_correlations: If False, only shocked factors move (standalone shock).
            If True, unshocked factors move by their conditional expectation under F:
                E[df_U | df_S = s] = F_{U, S} F_{S, S}^{-1} s.
    """
    factors = snapshot.factor_names
    unknown = [f for f in shocks_sigma if f not in factors]
    if unknown:
        raise ValueError(f"Unknown factor(s) in shocks_sigma: {unknown}")
    if not shocks_sigma:
        raise ValueError("shocks_sigma must contain at least one factor shock.")

    scale = float(horizon_days) / float(ANNUALIZATION)
    F_h = snapshot.F_annual.loc[factors, factors].to_numpy(dtype=np.float64) * scale
    sigma_h = np.sqrt(np.maximum(np.diag(F_h), 0.0))

    K = len(factors)
    s_idx = [factors.index(f) for f in shocks_sigma]
    df_S = np.array([float(shocks_sigma[factors[i]]) * sigma_h[i] for i in s_idx], dtype=np.float64)

    delta_f = np.zeros(K, dtype=np.float64)
    if propagate_correlations:
        F_SS = F_h[np.ix_(s_idx, s_idx)]
        F_all_S = F_h[:, s_idx]
        # Pseudoinverse safely handles near-singular subsets (e.g. collinear industry sets)
        inv_F_SS = np.linalg.pinv(F_SS, rcond=1e-10)
        delta_f = F_all_S @ (inv_F_SS @ df_S)
        # Preserve exact specified shock values on shocked factors
        for loc, idx in enumerate(s_idx):
            delta_f[idx] = df_S[loc]
    else:
        for loc, idx in enumerate(s_idx):
            delta_f[idx] = df_S[loc]

    w_tot, missing = _align_weights(snapshot, weights)
    w_long = np.maximum(w_tot, 0.0)
    w_short = np.minimum(w_tot, 0.0)

    B = snapshot.exposures_B[factors].to_numpy(dtype=np.float64)
    x_long = B.T @ w_long
    x_short = B.T @ w_short
    x_tot = B.T @ w_tot

    long_contrib = x_long * delta_f
    short_contrib = x_short * delta_f
    tot_contrib = x_tot * delta_f

    breakdown = pd.DataFrame(
        {
            "factor": factors,
            "is_directly_shocked": [f in shocks_sigma for f in factors],
            "shock_sigma": np.divide(delta_f, sigma_h, out=np.zeros(K), where=sigma_h > 1e-12),
            "shock_return": delta_f,
            "long_exposure": x_long,
            "short_exposure": x_short,
            "total_exposure": x_tot,
            "long_pnl": long_contrib,
            "short_pnl": short_contrib,
            "total_pnl": tot_contrib,
        }
    )

    return {
        "horizon_days": int(horizon_days),
        "propagate_correlations": bool(propagate_correlations),
        "missing_tickers": missing,
        "long_pnl": float(np.sum(long_contrib)),
        "short_pnl": float(np.sum(short_contrib)),
        "total_pnl": float(np.sum(tot_contrib)),
        "factor_breakdown": breakdown,
    }


def save_episode_archive(
    out_dir: Path,
    factor_returns: pd.DataFrame,
    episodes: Mapping[str, StressEpisode] | None = None,
) -> Path:
    """Persist named stress episode factor-return slices and registry JSON to disk."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_map = dict(episodes) if episodes is not None else dict(DEFAULT_STRESS_EPISODES)

    f_ret = factor_returns.copy()
    f_ret.index = pd.to_datetime(f_ret.index)
    f_ret = f_ret.sort_index()

    saved_meta: dict[str, Any] = {}
    for ep_id, ep in ep_map.items():
        sl = f_ret.loc[pd.Timestamp(ep.start_date) : pd.Timestamp(ep.end_date)]
        if sl.empty:
            continue
        sl.to_parquet(out_dir / f"episode_{ep_id}.parquet")
        info = asdict(ep)
        info["n_days"] = int(len(sl))
        info["actual_start"] = sl.index[0].strftime("%Y-%m-%d")
        info["actual_end"] = sl.index[-1].strftime("%Y-%m-%d")
        saved_meta[ep_id] = info

    (out_dir / "episodes.json").write_text(json.dumps(saved_meta, indent=2), encoding="utf-8")
    return out_dir
