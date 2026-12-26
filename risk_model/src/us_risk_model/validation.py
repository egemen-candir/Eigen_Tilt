"""Out-of-sample (OOS) rolling Bias-Statistic backtest and factor diagnostics (R3).

Evaluates ex-ante 1-day risk forecasts strictly causally (using data <= t-1 to forecast day t)
across Market, Long-Only, Long/Short Factor, Crowded Short, Low-Profitability/High-Beta Short,
and Optimizer-built 130/30 portfolios across multiple rolling and historical stress windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, EstimationConfig
from .covariance import (
    _dual_half_life_cov,
    apply_eigenfactor_risk_adjustment,
    compute_factor_vra_series,
)
from .descriptors import ExposureBundle
from .regression import RegressionResult, build_exposure_matrix_for_date


STRESS_VALIDATION_WINDOWS: dict[str, tuple[str, str]] = {
    "stress_2008_2009": ("2008-09-01", "2009-06-01"),
    "stress_2020_covid": ("2020-02-19", "2020-04-30"),
    "stress_2022_selloff": ("2022-01-03", "2022-10-14"),
    "stress_2025_rebound": ("2025-02-18", "2025-06-12"),
}


@dataclass
class ValidationResult:
    """Summary metrics, per-portfolio bias statistics, multi-window tables, and daily OOS series."""

    summary: dict[str, Any]
    portfolio_table: pd.DataFrame     # primary window table (portfolio, bias_stat, lower_ci, upper_ci, ...)
    daily_series: pd.DataFrame        # Multi-column daily realized & forecast vol for key test portfolios
    factor_quality: pd.DataFrame      # factor, mean_abs_t, pct_sig_t2, ann_ret, ann_vol, sharpe, vif
    window_tables: dict[str, pd.DataFrame] = field(default_factory=dict)


def compute_exposure_vif(latest_exposures_B: pd.DataFrame, style_factors: list[str]) -> pd.Series:
    """Compute Variance Inflation Factors (VIF) across style exposures."""
    cols = [c for c in style_factors if c in latest_exposures_B.columns]
    if len(cols) < 2:
        return pd.Series(1.0, index=cols, name="vif")
    X = latest_exposures_B[cols].fillna(0.0).to_numpy(dtype=np.float64)
    stds = np.std(X, axis=0)
    active = stds > 1e-10
    out = np.ones(len(cols), dtype=np.float64)
    if int(active.sum()) >= 2:
        corr = np.corrcoef(X[:, active], rowvar=False)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        np.fill_diagonal(corr, 1.0)
        try:
            inv_corr = np.linalg.inv(corr + 1e-8 * np.eye(int(active.sum())))
            out[active] = np.maximum(np.diag(inv_corr), 1.0)
        except np.linalg.LinAlgError:
            pass
    return pd.Series(out, index=cols, name="vif")


def _woodbury_optimizer_130_30(
    B_sub: np.ndarray,
    F_t: np.ndarray,
    D_sub: np.ndarray,
    alpha: np.ndarray,
    max_abs_weight: float = 0.04,
) -> np.ndarray:
    """Solve exact low-rank MVO w* ~ (B F B^T + D)^{-1} alpha via Woodbury and project to 130/30."""
    N, K = B_sub.shape
    D_safe = np.maximum(D_sub, 1e-6)
    inv_D = 1.0 / D_safe

    # Regularized Woodbury: Sigma^{-1} a = D^{-1} a - D^{-1} B (F^{-1} + B^T D^{-1} B)^{-1} B^T D^{-1} a
    eigvals, eigvecs = np.linalg.eigh(0.5 * (F_t + F_t.T))
    max_ev = float(np.max(eigvals)) if K > 0 else 1e-6
    F_reg = (eigvecs * np.maximum(eigvals, max(1e-9, 1e-6 * max_ev))[None, :]) @ eigvecs.T
    inv_F = np.linalg.inv(F_reg)

    invD_B = B_sub * inv_D[:, None]
    invD_a = alpha * inv_D
    cap_mat = inv_F + B_sub.T @ invD_B
    try:
        mid = np.linalg.solve(cap_mat, B_sub.T @ invD_a)
    except np.linalg.LinAlgError:
        mid, _, _, _ = np.linalg.lstsq(cap_mat, B_sub.T @ invD_a, rcond=None)
    w_raw = invD_a - invD_B @ mid

    # Project onto 130/30 book: positive leg sums to +1.30, negative leg sums to -0.30
    w_pos = np.maximum(w_raw, 0.0)
    w_neg = np.minimum(w_raw, 0.0)
    if float(np.sum(w_pos)) > 1e-12:
        w_pos = np.minimum(w_pos / float(np.sum(w_pos)) * 1.30, max_abs_weight)
        w_pos = w_pos / float(np.sum(w_pos)) * 1.30
    if float(np.sum(np.abs(w_neg))) > 1e-12:
        w_neg = -np.minimum(np.abs(w_neg) / float(np.sum(np.abs(w_neg))) * 0.30, max_abs_weight)
        w_neg = w_neg / float(np.sum(np.abs(w_neg))) * 0.30
    return w_pos + w_neg


def _summarize_window(
    portfolio_names: list[str],
    z_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    fvol_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for p_name in portfolio_names:
        if p_name not in z_df.columns:
            continue
        z_arr = z_df[p_name].to_numpy(dtype=np.float64)
        r_arr = ret_df[p_name].to_numpy(dtype=np.float64)
        fv_arr = fvol_df[p_name].to_numpy(dtype=np.float64)
        valid = np.isfinite(z_arr) & np.isfinite(r_arr) & np.isfinite(fv_arr)
        n_v = int(valid.sum())
        if n_v < 10:
            continue
        b_stat = float(np.std(z_arr[valid], ddof=1))
        ci_half = 1.96 / np.sqrt(2.0 * n_v)
        lo_ci = max(0.0, 1.0 - ci_half)
        hi_ci = 1.0 + ci_half
        rows.append(
            {
                "portfolio": p_name,
                "bias_stat": b_stat,
                "lower_ci": lo_ci,
                "upper_ci": hi_ci,
                "in_band": bool(lo_ci <= b_stat <= hi_ci),
                "realized_vol_ann": float(np.std(r_arr[valid], ddof=1) * np.sqrt(ANNUALIZATION)),
                "forecast_vol_ann": float(np.mean(fv_arr[valid]) * np.sqrt(ANNUALIZATION)),
                "n_days": n_v,
            }
        )
    return pd.DataFrame(rows)


def run_oos_validation(
    returns: pd.DataFrame,
    pit_mcap: pd.DataFrame,
    est_mask: pd.DataFrame,
    exposure_bundle: ExposureBundle,
    reg_result: RegressionResult,
    config: EstimationConfig,
) -> ValidationResult:
    """Run strictly causal rolling OOS bias-statistic validation over trailing & stress windows."""
    f_ret = reg_result.factor_returns
    u_ret = reg_result.specific_returns
    est_dates = f_ret.index
    tickers = est_mask.columns

    # Factor quality summary
    t_abs = reg_result.factor_tstats.abs()
    mean_abs_t = t_abs.mean(axis=0)
    pct_sig_t2 = (t_abs > 2.0).mean(axis=0) * 100.0
    ann_ret = f_ret.mean(axis=0) * ANNUALIZATION
    ann_vol = f_ret.std(axis=0) * np.sqrt(ANNUALIZATION)
    sharpe = (ann_ret / ann_vol.replace(0.0, np.nan)).fillna(0.0)
    vif_s = compute_exposure_vif(reg_result.latest_exposures_B, reg_result.style_factors)

    factor_quality = pd.DataFrame(
        {
            "factor": reg_result.factor_names,
            "mean_abs_t": mean_abs_t.reindex(reg_result.factor_names).to_numpy(),
            "pct_sig_t2": pct_sig_t2.reindex(reg_result.factor_names).to_numpy(),
            "ann_return": ann_ret.reindex(reg_result.factor_names).to_numpy(),
            "ann_vol": ann_vol.reindex(reg_result.factor_names).to_numpy(),
            "sharpe": sharpe.reindex(reg_result.factor_names).to_numpy(),
            "vif": vif_s.reindex(reg_result.factor_names).to_numpy(),
        }
    )

    T_total = len(est_dates)
    min_warmup = min(80, max(30, T_total // 3))
    max_req_window = max([int(config.oos_backtest_days)] + [int(w) for w in config.oos_windows])
    n_oos_max = min(max_req_window, max(0, T_total - min_warmup))
    primary_days = min(int(config.oos_backtest_days), n_oos_max)

    if not config.run_validation or n_oos_max < 15:
        empty_port = pd.DataFrame(
            columns=[
                "portfolio",
                "bias_stat",
                "lower_ci",
                "upper_ci",
                "in_band",
                "realized_vol_ann",
                "forecast_vol_ann",
                "n_days",
            ]
        )
        return ValidationResult(
            summary={
                "oos_days": int(n_oos_max),
                "mean_r2_wls": float(reg_result.daily_diagnostics["r2_wls"].mean()),
                "median_r2_wls": float(reg_result.daily_diagnostics["r2_wls"].median()),
                "mean_n_est": float(reg_result.daily_diagnostics["n_est"].mean()),
                "mean_n_cov": float(reg_result.daily_diagnostics["n_cov"].mean()),
                "in_band_pct": np.nan,
            },
            portfolio_table=empty_port,
            daily_series=pd.DataFrame(),
            factor_quality=factor_quality,
            window_tables={},
        )

    all_dates = returns.index
    date_to_all_pos = {d: i for i, d in enumerate(all_dates)}

    ret_arr = returns.reindex(index=all_dates, columns=tickers).to_numpy(dtype=np.float32, copy=False)
    mcap_arr = pit_mcap.reindex(index=all_dates, columns=tickers).to_numpy(dtype=np.float32, copy=False)
    est_arr = est_mask.reindex(index=all_dates, columns=tickers).fillna(False).to_numpy(dtype=bool, copy=False)

    style_factors = reg_result.style_factors
    industry_factors = reg_result.industry_factors
    style_arrays = {
        s: exposure_bundle.style_exposures[s].reindex(index=all_dates, columns=tickers).to_numpy(dtype=np.float32, copy=False)
        for s in style_factors
    }
    sec_series = exposure_bundle.sector_map.reindex(tickers).fillna("Industrials")
    sector_dummies = np.zeros((len(tickers), len(industry_factors)), dtype=np.float64)
    if config.include_industries:
        sec_to_idx = {sec: j for j, sec in enumerate(industry_factors)}
        for i, sec in enumerate(sec_series.tolist()):
            j = sec_to_idx.get(sec)
            if j is not None:
                sector_dummies[i, j] = 1.0

    # Causal daily EWMA specific variance (strictly lagged by 1 day)
    spec_var_cap = float(config.specific_daily_vol_cap) ** 2
    u_aligned = u_ret.reindex(index=est_dates, columns=tickers)
    u_var_ewm = (u_aligned.pow(2).ewm(halflife=config.specific_vol_half_life, min_periods=15).mean()).shift(1)
    cs_med_var = u_var_ewm.median(axis=1).fillna(0.0004)
    u_var_filled = u_var_ewm.T.fillna(cs_med_var).T.clip(lower=1e-7, upper=spec_var_cap).to_numpy(dtype=np.float32)

    # Causal daily VRA series (strictly lagged by 1 day)
    f_arr = f_ret.fillna(0.0).to_numpy(dtype=np.float64)
    f_vra_s = (
        compute_factor_vra_series(
            f_ret.fillna(0.0),
            vol_half_life=config.factor_vol_half_life,
            vra_half_life=config.vra_half_life,
            min_scale=config.vra_min_scale,
            max_scale=config.vra_max_scale,
            z2_clip=config.factor_vra_z2_clip,
        )
        .shift(1)
        .fillna(1.0)
        .to_numpy(dtype=np.float64)
    )

    lag_u_vol = np.sqrt(np.maximum(u_var_filled.astype(np.float64), 1e-8))
    u_raw_arr = u_aligned.to_numpy(dtype=np.float64)
    z2_raw = np.where(np.isfinite(u_raw_arr), (u_raw_arr / lag_u_vol) ** 2, np.nan)
    if config.specific_vra_z2_clip > 0.0:
        z2_spec = np.where(np.isfinite(z2_raw), np.minimum(z2_raw, float(config.specific_vra_z2_clip)), np.nan)
    else:
        z2_spec = z2_raw
    cs_spec_b2 = pd.Series(np.nanmean(z2_spec, axis=1), index=est_dates).fillna(1.0)
    spec_vra_s = (
        np.sqrt(cs_spec_b2.ewm(halflife=config.vra_half_life, min_periods=5).mean().clip(lower=0.1))
        .clip(lower=config.specific_vra_min_scale, upper=config.vra_max_scale)
        .shift(1)
        .fillna(1.0)
        .to_numpy(dtype=np.float64)
    )

    rng = np.random.default_rng(config.era_seed + 7)
    rand_score_ls = rng.standard_normal(len(tickers))
    rand_score_lo = rng.random(len(tickers))

    portfolio_names = [
        "Cap-Weighted Market",
        "Equal-Weighted Market",
        "L/S Momentum (Q5-Q1)",
        "L/S Value (Q5-Q1)",
        "L/S Size (Small-Big)",
        "L/S Low vs High Short Interest",
        "Random Beta-Neutral L/S",
        "Random Long-Only (100)",
    ]
    if config.include_short_book_validation:
        portfolio_names.extend(
            [
                "Crowded Short Basket",
                "Low-Prof High-Beta Short",
                "Optimizer 130/30 Book",
            ]
        )

    z_records: dict[str, list[float]] = {p: [] for p in portfolio_names}
    ret_records: dict[str, list[float]] = {p: [] for p in portfolio_names}
    fvol_records: dict[str, list[float]] = {p: [] for p in portfolio_names}
    oos_dates_list: list[pd.Timestamp] = []

    style_idx = {s: (1 + len(industry_factors) + i) for i, s in enumerate(style_factors)}
    raw_cov_df = exposure_bundle.raw_coverage
    style_cov_arrays = {
        s: (
            raw_cov_df[s].reindex(all_dates).fillna(0.0).to_numpy(dtype=np.float64)
            if (raw_cov_df is not None and not raw_cov_df.empty and s in raw_cov_df.columns)
            else np.ones(len(all_dates), dtype=np.float64)
        )
        for s in style_factors
    }

    start_oos_idx = T_total - n_oos_max
    cached_F_base: np.ndarray | None = None
    cached_opt_weights_full: np.ndarray | None = None
    refresh_step = 10

    for step_offset, t_idx in enumerate(range(start_oos_idx, T_total)):
        dt = est_dates[t_idx]
        all_pos = date_to_all_pos[dt]
        if all_pos < 1:
            continue

        # Strictly causal covariance estimate using f_arr[:t_idx] (up to t-1)
        if cached_F_base is None or (step_offset % refresh_step == 0):
            F_hist = f_arr[:t_idx]
            cov_b, _, _ = _dual_half_life_cov(
                F_hist,
                vol_half_life=config.factor_vol_half_life,
                corr_half_life=config.factor_corr_half_life,
                newey_west_lags=config.newey_west_lags,
            )
            if config.use_era and t_idx >= 30:
                cov_b, _ = apply_eigenfactor_risk_adjustment(
                    cov_b,
                    T_obs=t_idx,
                    corr_half_life=config.factor_corr_half_life,
                    n_simulations=min(config.era_simulations, 200),
                    alpha=config.era_shrinkage_alpha,
                    seed=config.era_seed + step_offset,
                )
            cached_F_base = cov_b

        fv_scale = float(f_vra_s[t_idx]) if config.use_vra else 1.0
        sv_scale = float(spec_vra_s[t_idx]) if (config.use_vra and config.use_specific_vra) else 1.0

        F_t = cached_F_base * (fv_scale ** 2)
        D_t = u_var_filled[t_idx].astype(np.float64, copy=False) * (sv_scale ** 2)

        B_lag = build_exposure_matrix_for_date(
            idx=all_pos - 1,
            tickers=tickers,
            style_arrays=style_arrays,
            style_names=style_factors,
            sector_dummy_matrix=sector_dummies,
            include_industries=config.include_industries,
        )
        # Apply dynamic factor availability mask so inactive pre-2011/pre-2018 styles are strictly 0
        for s_name in style_factors:
            if style_cov_arrays[s_name][all_pos - 1] < config.min_factor_coverage:
                B_lag[:, style_idx[s_name]] = 0.0

        r_today = ret_arr[all_pos].astype(np.float64, copy=False)
        mc_lag = mcap_arr[all_pos - 1].astype(np.float64, copy=False)
        active = est_arr[all_pos] & np.isfinite(r_today) & np.isfinite(mc_lag) & (mc_lag > 0.0)
        n_act = int(active.sum())
        if n_act < 25:
            continue

        B_a = B_lag[active]
        r_a = r_today[active]
        mc_a = mc_lag[active]
        D_a = D_t[active]

        def _make_quintile_ls(signal: np.ndarray, invert: bool = False) -> np.ndarray:
            s = -signal if invert else signal
            q_hi = np.quantile(s, 0.80)
            q_lo = np.quantile(s, 0.20)
            w = np.zeros(n_act, dtype=np.float64)
            long_m = s >= q_hi
            short_m = s <= q_lo
            if np.any(long_m):
                w[long_m] = 1.0 / float(long_m.sum())
            if np.any(short_m):
                w[short_m] = -1.0 / float(short_m.sum())
            return w

        def _make_short_decile(signal: np.ndarray) -> np.ndarray:
            q90 = np.quantile(signal, 0.90)
            m = signal >= q90
            w = np.zeros(n_act, dtype=np.float64)
            if np.any(m):
                w[m] = -1.0 / float(m.sum())
            return w

        portfolios_w: dict[str, np.ndarray] = {}
        portfolios_w["Cap-Weighted Market"] = mc_a / float(np.sum(mc_a))
        portfolios_w["Equal-Weighted Market"] = np.full(n_act, 1.0 / n_act, dtype=np.float64)

        if "Momentum" in style_idx:
            portfolios_w["L/S Momentum (Q5-Q1)"] = _make_quintile_ls(B_a[:, style_idx["Momentum"]])
        if "Value" in style_idx:
            portfolios_w["L/S Value (Q5-Q1)"] = _make_quintile_ls(B_a[:, style_idx["Value"]])
        if "Size" in style_idx:
            portfolios_w["L/S Size (Small-Big)"] = _make_quintile_ls(B_a[:, style_idx["Size"]], invert=True)
        if "Short Interest" in style_idx:
            portfolios_w["L/S Low vs High Short Interest"] = _make_quintile_ls(
                B_a[:, style_idx["Short Interest"]], invert=True
            )

        # Random Beta-Neutral L/S
        rs_act = rand_score_ls[active]
        k_pick = min(100, n_act // 2)
        ord_idx = np.argsort(rs_act)
        w_bn = np.zeros(n_act, dtype=np.float64)
        w_bn[ord_idx[-k_pick:]] = 1.0 / k_pick
        w_bn[ord_idx[:k_pick]] = -1.0 / k_pick
        if "Beta" in style_idx:
            beta_vec = B_a[:, style_idx["Beta"]]
            long_mask = w_bn > 0
            short_mask = w_bn < 0
            b_l = float(np.dot(w_bn[long_mask], beta_vec[long_mask]))
            b_s = float(np.dot(-w_bn[short_mask], beta_vec[short_mask]))
            if abs(b_s) > 0.2 and abs(b_l) > 0.2:
                w_bn[short_mask] *= float(np.clip(b_l / b_s, 0.7, 1.4))
        portfolios_w["Random Beta-Neutral L/S"] = w_bn

        # Random Long-Only (100 names)
        rlo_act = rand_score_lo[active]
        k_lo = min(100, n_act)
        lo_idx = np.argsort(rlo_act)[:k_lo]
        w_lo = np.zeros(n_act, dtype=np.float64)
        w_lo[lo_idx] = 1.0 / k_lo
        portfolios_w["Random Long-Only (100)"] = w_lo

        # R3 Short-Book Test Portfolios
        if config.include_short_book_validation:
            # 1. Crowded Short Basket (top-decile Short Interest exposure = high DTC + high SI %)
            if "Short Interest" in style_idx:
                portfolios_w["Crowded Short Basket"] = _make_short_decile(B_a[:, style_idx["Short Interest"]])
            # 2. Low-Profitability, High-Beta Short Basket (2009 dash-for-trash short profile)
            if "Beta" in style_idx and "Profitability" in style_idx:
                junk_score = B_a[:, style_idx["Beta"]] - B_a[:, style_idx["Profitability"]]
                portfolios_w["Low-Prof High-Beta Short"] = _make_short_decile(junk_score)
            elif "Beta" in style_idx:
                portfolios_w["Low-Prof High-Beta Short"] = _make_short_decile(B_a[:, style_idx["Beta"]])

            # 3. Optimizer-built 130/30 Book (rebalanced every 21d; ~200 longs + 75 shorts matching SMA scale)
            # Uses ONLY active non-zero style factors (renormalized weights) so pre-2011/pre-2018 runs are clean (A-13)
            if cached_opt_weights_full is None or (step_offset % 21 == 0):
                k_opt = min(275, n_act)
                top_mc_loc = np.argsort(mc_a)[-k_opt:]
                alpha_vec = np.zeros(k_opt, dtype=np.float64)
                active_wt_sum = 0.0
                for fname, wt in (("Momentum", 0.40), ("Value", 0.30), ("Profitability", 0.30), ("Short Interest", -0.30)):
                    if fname in style_idx:
                        col_vals = B_a[top_mc_loc, style_idx[fname]]
                        if float(np.std(col_vals)) > 1e-6:
                            alpha_vec += wt * col_vals
                            active_wt_sum += abs(wt)
                if active_wt_sum > 1e-8:
                    alpha_vec = alpha_vec / active_wt_sum
                if float(np.std(alpha_vec)) < 1e-8:
                    alpha_vec = rand_score_ls[active][top_mc_loc]
                # Shift alpha quantile so ~200/275 (~73%) are positive (long) and ~75/275 (~27%) negative (short)
                short_frac = 75.0 / 275.0
                alpha_vec = alpha_vec - float(np.quantile(alpha_vec, short_frac))
                w_opt_sub = _woodbury_optimizer_130_30(
                    B_a[top_mc_loc], F_t, D_a[top_mc_loc], alpha_vec, max_abs_weight=0.025
                )
                w_full = np.zeros(len(tickers), dtype=np.float64)
                act_global = np.flatnonzero(active)
                w_full[act_global[top_mc_loc]] = w_opt_sub
                cached_opt_weights_full = w_full

            portfolios_w["Optimizer 130/30 Book"] = cached_opt_weights_full[active]

        oos_dates_list.append(dt)
        for p_name in portfolio_names:
            w = portfolios_w.get(p_name)
            if w is None or float(np.sum(np.abs(w))) < 1e-8:
                ret_records[p_name].append(np.nan)
                fvol_records[p_name].append(np.nan)
                z_records[p_name].append(np.nan)
                continue
            rp = float(np.dot(w, r_a))
            exp_p = B_a.T @ w
            f_var = float(exp_p @ F_t @ exp_p)
            s_var = float(np.dot(w * w, D_a))
            sig_p = float(np.sqrt(max(f_var + s_var, 1e-14)))
            ret_records[p_name].append(rp)
            fvol_records[p_name].append(sig_p)
            z_records[p_name].append(rp / sig_p)

    z_all_df = pd.DataFrame(z_records, index=oos_dates_list)
    ret_all_df = pd.DataFrame(ret_records, index=oos_dates_list)
    fvol_all_df = pd.DataFrame(fvol_records, index=oos_dates_list)

    # Primary table over trailing `primary_days`
    port_table = _summarize_window(
        portfolio_names,
        z_all_df.tail(primary_days),
        ret_all_df.tail(primary_days),
        fvol_all_df.tail(primary_days),
    )

    # Multi-window tables (126d, 252d, 504d + any covered historical stress windows)
    window_tables: dict[str, pd.DataFrame] = {}
    for w_len in sorted(set(list(config.oos_windows) + [primary_days])):
        if len(z_all_df) >= w_len and w_len >= 15:
            wt = _summarize_window(
                portfolio_names,
                z_all_df.tail(w_len),
                ret_all_df.tail(w_len),
                fvol_all_df.tail(w_len),
            )
            if not wt.empty:
                window_tables[f"trailing_{w_len}d"] = wt

    for stress_name, (s_start, s_end) in STRESS_VALIDATION_WINDOWS.items():
        z_sl = z_all_df.loc[pd.Timestamp(s_start) : pd.Timestamp(s_end)]
        if len(z_sl) >= 15:
            st_tbl = _summarize_window(
                portfolio_names,
                z_sl,
                ret_all_df.loc[z_sl.index],
                fvol_all_df.loc[z_sl.index],
            )
            if not st_tbl.empty:
                window_tables[stress_name] = st_tbl

    # Daily time-series for charting
    series_dict: dict[str, Any] = {}
    for key_p, slug in (
        ("Cap-Weighted Market", "mkt"),
        ("L/S Momentum (Q5-Q1)", "ls_mom"),
        ("Random Beta-Neutral L/S", "ls_bn"),
        ("Crowded Short Basket", "short_crowd"),
        ("Optimizer 130/30 Book", "opt_130_30"),
    ):
        if key_p in ret_all_df.columns:
            r_s = ret_all_df[key_p].tail(primary_days)
            fv_s = fvol_all_df[key_p].tail(primary_days) * np.sqrt(ANNUALIZATION)
            rv_s = r_s.rolling(21, min_periods=10).std() * np.sqrt(ANNUALIZATION)
            series_dict[f"{slug}_realized_ret"] = r_s
            series_dict[f"{slug}_forecast_vol_ann"] = fv_s
            series_dict[f"{slug}_realized_vol_21d_ann"] = rv_s
    daily_series = pd.DataFrame(series_dict)
    daily_series.index.name = "date"

    in_band_pct = float(port_table["in_band"].mean() * 100.0) if not port_table.empty else np.nan
    in_band_count = int(port_table["in_band"].sum()) if not port_table.empty else 0
    summary = {
        "oos_days": int(min(primary_days, len(oos_dates_list))),
        "oos_total_evaluated_days": int(len(oos_dates_list)),
        "mean_r2_wls": float(reg_result.daily_diagnostics["r2_wls"].mean()),
        "median_r2_wls": float(reg_result.daily_diagnostics["r2_wls"].median()),
        "mean_r2_ew": float(reg_result.daily_diagnostics["r2_ew"].mean()),
        "mean_n_est": float(reg_result.daily_diagnostics["n_est"].mean()),
        "mean_n_cov": float(reg_result.daily_diagnostics["n_cov"].mean()),
        "mean_bias_stat": float(port_table["bias_stat"].mean()) if not port_table.empty else np.nan,
        "in_band_count": in_band_count,
        "total_test_portfolios": int(len(port_table)),
        "in_band_pct": in_band_pct,
        "available_windows": list(window_tables.keys()),
    }

    return ValidationResult(
        summary=summary,
        portfolio_table=port_table,
        daily_series=daily_series,
        factor_quality=factor_quality,
        window_tables=window_tables,
    )
