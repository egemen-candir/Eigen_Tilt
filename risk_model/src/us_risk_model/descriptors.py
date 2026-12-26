"""Vectorized Point-in-Time (PIT) descriptor and cross-sectional factor exposure engine.

Computes end-of-day standardized style exposures (10 default + optional Short-Term Reversal)
and 11 GICS sector dummy indicators across the entire US coverage universe.
All exposures at date t use strictly data available on or before date t; regressions on day t
consume lag-1 exposures B_{t-1} to predict day t returns.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ALL_STYLE_FACTORS, DESCRIPTOR_STANDARDIZATION_METHODS, GICS_SECTORS
from .corporate_actions import ReturnPanels, align_events_to_daily


@dataclass
class ExposureBundle:
    """Standardized daily style factor panels plus latest PIT fundamental & short-interest diagnostics."""

    style_exposures: dict[str, pd.DataFrame]  # factor_name -> (date x ticker) float64
    market_return: pd.Series                  # cap-weighted estimation-universe excess return
    sector_map: pd.Series                     # ticker -> GICS-like sector string
    latest_diagnostics: pd.DataFrame          # ticker-indexed latest raw PIT metrics (SI, DTC, DivYield, etc.)
    raw_coverage: pd.DataFrame                # (date x style_factor) fraction non-missing before imputation in est univ
    dated_diagnostics: dict[str, pd.DataFrame] | None = None  # optional (date x ticker) float32 PIT panels


def _cross_sectional_standardize(
    raw: pd.DataFrame,
    est_mask: pd.DataFrame,
    mcap: pd.DataFrame,
    sector_map: pd.Series,
    winsor_sigma: float = 3.0,
    impute_sector_median: bool = True,
    method: str = "two_pass",
) -> pd.DataFrame:
    """Standardize a (date x ticker) descriptor cross-sectionally on every day.

    Supported `method` values:
    - `robust_clip_once`: clip raw values at median +/- winsor_sigma * 1.4826 * MAD
      (fallback equal-weighted std if MAD <= 1e-12; coverage at +0.5 sigma), impute
      missing with sector median of clipped values (fallback global clipped median),
      then apply one affine step to cap-weighted mean 0 and equal-weighted std 1 over
      estimation names with no clip afterwards.
    - `single_pass`: first pass (cap-weighted mean, MAD-protected std, winsorize,
      impute), followed by an additive cap-weighted zero-mean shift only (no second
      division, no second clip).
    - `two_pass`: legacy two-pass standardization and second winsorization (exact
      reproduction of the pre-statutory behavior).
    """
    if method not in DESCRIPTOR_STANDARDIZATION_METHODS:
        raise ValueError(
            f"Unknown descriptor standardization method '{method}'. "
            f"Choose one of {DESCRIPTOR_STANDARDIZATION_METHODS}."
        )

    vals = raw.to_numpy(dtype=np.float32, copy=False)
    est = est_mask.to_numpy(dtype=bool, copy=False)
    mc_raw = mcap.to_numpy(dtype=np.float32, copy=False)

    T, N = vals.shape
    out = np.full((T, N), np.nan, dtype=np.float32)

    # Precompute column indices per sector for fast imputation
    sec_to_cols: dict[str, np.ndarray] = {}
    sec_vals = sector_map.reindex(raw.columns).fillna("Industrials").to_numpy()
    for sec in GICS_SECTORS:
        idxs = np.where(sec_vals == sec)[0]
        if len(idxs) > 0:
            sec_to_cols[sec] = idxs

    cov_cap = winsor_sigma + 0.5

    for t in range(T):
        row = vals[t].astype(np.float64, copy=False)
        finite = np.isfinite(row)
        e_valid = est[t] & finite
        n_est = int(e_valid.sum())
        if n_est < 5:
            # Fallback to all finite observations if estimation mask is sparse during early warm-up
            e_valid = finite
            n_est = int(e_valid.sum())
            if n_est < 3:
                out[t, :] = 0.0
                continue

        mc_row = mc_raw[t].astype(np.float64, copy=False)
        mc_row = np.where(np.isfinite(mc_row) & (mc_row > 0.0), mc_row, 0.0)

        x_est = row[e_valid]

        if method == "robust_clip_once":
            centre = float(np.median(x_est))
            mad = float(np.median(np.abs(x_est - centre)))
            if mad > 1e-12:
                scale = 1.4826 * mad
            else:
                scale = float(np.std(x_est, ddof=0))

            if not np.isfinite(scale) or scale < 1e-12:
                out[t, :] = 0.0
                continue

            est_lo, est_hi = centre - winsor_sigma * scale, centre + winsor_sigma * scale
            cov_lo, cov_hi = centre - cov_cap * scale, centre + cov_cap * scale
            clipped = np.where(
                est[t],
                np.clip(row, est_lo, est_hi),
                np.clip(row, cov_lo, cov_hi),
            )

            if impute_sector_median and np.any(~finite):
                fin_clipped = clipped[finite]
                all_med = float(np.median(fin_clipped)) if len(fin_clipped) > 0 else centre
                for cols_idx in sec_to_cols.values():
                    sec_slice = clipped[cols_idx]
                    sec_fin = np.isfinite(sec_slice)
                    if np.any(~sec_fin):
                        fill_val = float(np.median(sec_slice[sec_fin])) if np.any(sec_fin) else all_med
                        clipped[cols_idx] = np.where(sec_fin, sec_slice, fill_val)
                clipped = np.where(np.isfinite(clipped), clipped, all_med)

            e_now = est[t] & np.isfinite(clipped)
            if int(e_now.sum()) < 3:
                e_now = np.isfinite(clipped)
            if np.any(e_now):
                w_e = mc_row[e_now]
                ws = float(w_e.sum())
                mu_r = float(np.dot(w_e, clipped[e_now]) / ws) if ws > 0.0 else float(np.mean(clipped[e_now]))
                sd_r = float(np.std(clipped[e_now], ddof=0))
                if np.isfinite(sd_r) and sd_r >= 1e-12:
                    z_out = (clipped - mu_r) / sd_r
                else:
                    z_out = np.where(np.isfinite(clipped), 0.0, np.nan)
            else:
                z_out = np.zeros_like(clipped)

            out[t] = z_out.astype(np.float32, copy=False)
            continue

        w_est = mc_row[e_valid]
        w_sum = float(w_est.sum())
        if w_sum > 0.0:
            mu = float(np.dot(w_est, x_est) / w_sum)
        else:
            mu = float(np.mean(x_est))

        # Robust initial MAD-assisted winsorization before final std to prevent single extreme outliers
        med = float(np.median(x_est))
        mad = float(np.median(np.abs(x_est - med)))
        if mad > 1e-12:
            rob_sigma = 1.4826 * mad
            x_est_clean = np.clip(x_est, med - 5.0 * rob_sigma, med + 5.0 * rob_sigma)
            sd = float(np.std(x_est_clean, ddof=0))
        else:
            sd = float(np.std(x_est, ddof=0))

        if not np.isfinite(sd) or sd < 1e-12:
            out[t, :] = 0.0
            continue

        z = (row - mu) / sd
        # Winsorize estimation names at +/- winsor_sigma, coverage names at +/- (winsor_sigma + 0.5)
        z_wins = np.where(est[t], np.clip(z, -winsor_sigma, winsor_sigma), np.clip(z, -cov_cap, cov_cap))

        if impute_sector_median and np.any(~finite):
            for cols_idx in sec_to_cols.values():
                sec_slice = z_wins[cols_idx]
                sec_fin = np.isfinite(sec_slice)
                if np.any(~sec_fin):
                    fill_val = float(np.median(sec_slice[sec_fin])) if np.any(sec_fin) else 0.0
                    sec_slice = np.where(sec_fin, sec_slice, fill_val)
                    z_wins[cols_idx] = sec_slice
            z_wins = np.where(np.isfinite(z_wins), z_wins, 0.0)

        # Final re-centering so cap-weighted mean over estimation universe is exactly 0
        e_now = est[t] & np.isfinite(z_wins)
        if np.any(e_now):
            w_e = mc_row[e_now]
            ws = float(w_e.sum())
            if method == "single_pass":
                mu3 = float(np.dot(w_e, z_wins[e_now]) / ws) if ws > 0 else float(np.mean(z_wins[e_now]))
                z_wins = z_wins - mu3
            else:
                mu2 = float(np.dot(w_e, z_wins[e_now]) / ws) if ws > 0 else float(np.mean(z_wins[e_now]))
                sd2 = float(np.std(z_wins[e_now], ddof=0))
                if sd2 > 1e-12:
                    z_wins = (z_wins - mu2) / sd2
                    z_wins = np.where(est[t], np.clip(z_wins, -winsor_sigma, winsor_sigma), np.clip(z_wins, -cov_cap, cov_cap))
                    # Exact zero cap-weighted mean polish
                    mu3 = float(np.dot(w_e, z_wins[e_now]) / ws) if ws > 0 else float(np.mean(z_wins[e_now]))
                    z_wins = z_wins - mu3

        out[t] = z_wins.astype(np.float32, copy=False)

    return pd.DataFrame(out, index=raw.index, columns=raw.columns, dtype=np.float32)


def _combine_descriptors(
    parts: list[tuple[pd.DataFrame, float]],
    est_mask: pd.DataFrame,
    mcap: pd.DataFrame,
    sector_map: pd.Series,
    winsor_sigma: float,
    method: str = "two_pass",
) -> pd.DataFrame:
    """Standardize each sub-descriptor without imputing, blend available weights, then standardize & impute."""
    num: np.ndarray | None = None
    den: np.ndarray | None = None
    idx = parts[0][0].index
    cols = parts[0][0].columns
    for df, weight in parts:
        z_part = _cross_sectional_standardize(
            df,
            est_mask=est_mask,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            impute_sector_median=False,
            method=method,
        )
        arr = z_part.to_numpy(dtype=np.float32, copy=False)
        fin = np.isfinite(arr)
        w32 = np.float32(weight)
        if num is None:
            num = np.where(fin, arr * w32, np.float32(0.0)).astype(np.float32)
            den = np.where(fin, w32, np.float32(0.0)).astype(np.float32)
        else:
            num += np.where(fin, arr * w32, np.float32(0.0))
            den += np.where(fin, w32, np.float32(0.0))
        del z_part, arr, fin

    assert num is not None and den is not None
    comp_arr = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0.0)
    del num, den
    composite = pd.DataFrame(comp_arr, index=idx, columns=cols, dtype=np.float32)
    res = _cross_sectional_standardize(
        composite,
        est_mask=est_mask,
        mcap=mcap,
        sector_map=sector_map,
        winsor_sigma=winsor_sigma,
        impute_sector_median=True,
        method=method,
    )
    del composite, comp_arr
    return res


def build_style_exposures(
    panels: ReturnPanels,
    pit_mcap: pd.DataFrame,
    pit_shares: pd.DataFrame,
    est_mask: pd.DataFrame,
    sector_map: pd.Series,
    pit_bs_events: pd.DataFrame,
    pit_is_events: pd.DataFrame,
    short_interest_df: pd.DataFrame | None = None,
    ratios_df: pd.DataFrame | None = None,
    style_factors: list[str] | None = None,
    winsor_sigma: float = 3.0,
    use_excess_returns: bool = True,
    short_interest_lag_days: int = 12,
    include_dated_diagnostics: bool = False,
    descriptor_standardization: str = "robust_clip_once",
    splits_df: pd.DataFrame | None = None,
) -> ExposureBundle:
    """Compute standardized daily cross-sectional exposures for all requested style factors."""
    if descriptor_standardization not in DESCRIPTOR_STANDARDIZATION_METHODS:
        raise ValueError(
            f"Unknown descriptor_standardization '{descriptor_standardization}'. "
            f"Choose one of {DESCRIPTOR_STANDARDIZATION_METHODS}."
        )
    requested = list(style_factors) if style_factors is not None else list(ALL_STYLE_FACTORS)
    tickers = est_mask.columns
    dates = est_mask.index

    close = panels.close.reindex(index=dates, columns=tickers)
    high = panels.high.reindex(index=dates, columns=tickers)
    low = panels.low.reindex(index=dates, columns=tickers)
    vol = panels.volume.reindex(index=dates, columns=tickers)
    dv = panels.dollar_volume.reindex(index=dates, columns=tickers)
    divs = panels.adj_dividends.reindex(index=dates, columns=tickers).fillna(0.0)
    ret = (panels.excess_returns if use_excess_returns else panels.total_returns).reindex(index=dates, columns=tickers)
    tot_ret = panels.total_returns.reindex(index=dates, columns=tickers)

    mcap = pit_mcap.reindex(index=dates, columns=tickers)
    shares = pit_shares.reindex(index=dates, columns=tickers)
    est = est_mask.reindex(index=dates, columns=tickers).fillna(False)

    # Cap-weighted market return (using lag-1 market cap on estimation universe)
    lag_mc = mcap.shift(1).where(est & ret.notna(), 0.0)
    mc_sum = lag_mc.sum(axis=1).replace(0.0, np.nan)
    mkt_ret = (ret.fillna(0.0) * lag_mc).sum(axis=1) / mc_sum
    mkt_ret = mkt_ret.fillna(ret.where(est).mean(axis=1)).fillna(0.0)
    mkt_ret.name = "Market"

    # ------------------------------------------------------------------
    # Align PIT fundamentals to daily grid (strictly by filing_date)
    # ------------------------------------------------------------------
    book_eq = align_events_to_daily(pit_bs_events, "filing_date", "book_equity", dates, tickers)
    tot_assets = align_events_to_daily(pit_bs_events, "filing_date", "total_assets", dates, tickers)
    tot_debt = align_events_to_daily(pit_bs_events, "filing_date", "total_debt", dates, tickers)
    tot_liab = align_events_to_daily(pit_bs_events, "filing_date", "total_liabilities", dates, tickers)

    ttm_rev = align_events_to_daily(pit_is_events, "filing_date", "ttm_revenue", dates, tickers)
    ttm_gp = align_events_to_daily(pit_is_events, "filing_date", "ttm_gross_profit", dates, tickers)
    ttm_oi = align_events_to_daily(pit_is_events, "filing_date", "ttm_operating_income", dates, tickers)
    ttm_ni = align_events_to_daily(pit_is_events, "filing_date", "ttm_net_income", dates, tickers)

    # Fallback static ratios ONLY within 365 days of ratios snapshot date (never leaks 2026 ratios into 2009!)
    ratios_idx = pd.DataFrame(index=tickers)
    ratios_max_date: pd.Timestamp | None = None
    if ratios_df is not None and not ratios_df.empty:
        rdf = ratios_df.copy()
        rdf["ticker"] = rdf["ticker"].astype(str).str.strip().str.upper()
        if "date" in rdf.columns:
            r_dates = pd.to_datetime(rdf["date"], errors="coerce")
            if r_dates.notna().any():
                ratios_max_date = r_dates.max()
        rdf = rdf.drop_duplicates("ticker", keep="last").set_index("ticker").reindex(tickers)
        ratios_idx = rdf
    if ratios_max_date is None and len(dates) > 0:
        ratios_max_date = dates[-1]

    recent_ratio_mask = (
        (dates >= (ratios_max_date - pd.Timedelta(days=365)))
        if ratios_max_date is not None
        else np.zeros(len(dates), dtype=bool)
    )

    def _ratio_fallback(col: str, invert: bool = False) -> pd.DataFrame:
        if col not in ratios_idx.columns or not np.any(recent_ratio_mask):
            return pd.DataFrame(np.nan, index=dates, columns=tickers)
        s = pd.to_numeric(ratios_idx[col], errors="coerce")
        if invert:
            s = (1.0 / s).where(s.abs() > 1e-6)
        arr = np.broadcast_to(s.to_numpy(dtype=np.float64), (len(dates), len(tickers))).copy()
        arr[~np.asarray(recent_ratio_mask, dtype=bool), :] = np.nan
        return pd.DataFrame(arr, index=dates, columns=tickers)

    # ------------------------------------------------------------------
    # Align FINRA Short Interest with publication lag (PIT)
    # ------------------------------------------------------------------
    si_shares = pd.DataFrame(np.nan, index=dates, columns=tickers)
    si_dtc = pd.DataFrame(np.nan, index=dates, columns=tickers)
    si_change = pd.Series(np.nan, index=tickers, dtype=np.float64)
    si_change_panel: pd.DataFrame | None = (
        pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=np.float32)
        if include_dated_diagnostics
        else None
    )

    if short_interest_df is not None and not short_interest_df.empty:
        si = short_interest_df.copy().reset_index(drop=True)
        si["ticker"] = si["ticker"].astype(str).str.strip().str.upper()
        si["settlement_date"] = pd.to_datetime(si["settlement_date"], errors="coerce")
        si["short_interest"] = pd.to_numeric(si["short_interest"], errors="coerce")
        si = si.dropna(subset=["ticker", "settlement_date"])

        if splits_df is not None and not splits_df.empty:
            split_work = splits_df.copy()
            split_work["ticker"] = split_work["ticker"].astype(str).str.strip().str.upper()
            split_work["execution_date"] = pd.to_datetime(split_work["execution_date"], errors="coerce")
            split_work["split_from"] = pd.to_numeric(split_work["split_from"], errors="coerce")
            split_work["split_to"] = pd.to_numeric(split_work["split_to"], errors="coerce")
            split_work = split_work.dropna(subset=["ticker", "execution_date", "split_from", "split_to"])
            split_work = split_work[(split_work["split_from"] > 0.0) & (split_work["split_to"] > 0.0)].copy()
            if not split_work.empty:
                split_work["ratio"] = split_work["split_to"] / split_work["split_from"]
                split_ids = (
                    split_work["id"].fillna("").astype(str).str.strip().str.upper()
                    if "id" in split_work.columns
                    else pd.Series("", index=split_work.index)
                )
                is_fractional_p = split_ids.str.startswith("P") & (split_work["ratio"] > 1.0) & (
                    np.abs(split_work["ratio"] - np.round(split_work["ratio"]))
                    / np.maximum(np.round(split_work["ratio"]), 1.0)
                    >= 0.01
                )
                split_work = split_work.loc[~is_fractional_p]
                split_index = {
                    str(tk): (
                        grp["execution_date"].to_numpy(dtype="datetime64[ns]"),
                        grp["ratio"].to_numpy(dtype=np.float64),
                    )
                    for tk, grp in split_work.groupby("ticker", sort=False)
                }
                for tk, si_rows in si.groupby("ticker", sort=False):
                    ent = split_index.get(str(tk))
                    if ent is None:
                        continue
                    split_dates, ratios = ent
                    settlement_dates = si_rows["settlement_date"].to_numpy(dtype="datetime64[ns]")
                    factors = [
                        float(np.prod(ratios[split_dates > settle]))
                        for settle in settlement_dates
                    ]
                    si.loc[si_rows.index, "short_interest"] *= np.asarray(factors, dtype=np.float64)

        si_shares = align_events_to_daily(
            si, "settlement_date", "short_interest", dates, tickers, lag_calendar_days=short_interest_lag_days
        )
        si_dtc = align_events_to_daily(
            si, "settlement_date", "days_to_cover", dates, tickers, lag_calendar_days=short_interest_lag_days
        )

        # Latest period-over-period short interest % change for squeeze monitoring
        si_sorted = si[si["ticker"].isin(tickers)].copy()
        if len(dates) > 0:
            si_sorted = si_sorted.loc[
                si_sorted["settlement_date"] + pd.Timedelta(days=short_interest_lag_days) <= dates[-1]
            ]
        si_sorted = (
            si_sorted.dropna(subset=["short_interest"])
            .sort_values(["ticker", "settlement_date"], kind="mergesort")
            .drop_duplicates(subset=["ticker", "settlement_date"], keep="last")
        )
        last2 = si_sorted.groupby("ticker")["short_interest"].tail(2)
        si_tail = si_sorted.loc[last2.index]
        for t, grp in si_tail.groupby("ticker", sort=False):
            vals = grp["short_interest"].to_numpy(dtype=np.float64)
            if len(vals) >= 2 and vals[-2] > 0:
                si_change.loc[t] = (vals[-1] - vals[-2]) / vals[-2]

        if include_dated_diagnostics and not si_sorted.empty:
            si_chg_df = si_sorted[["ticker", "settlement_date", "short_interest"]].copy()
            si_chg_df["si_val"] = si_chg_df["short_interest"]
            if not si_chg_df.empty:
                prev_si = si_chg_df.groupby("ticker", sort=False)["si_val"].shift(1)
                si_chg_df["si_change_pct"] = np.where(
                    prev_si > 0.0,
                    (si_chg_df["si_val"] - prev_si) / prev_si,
                    np.nan,
                )
                si_change_panel = align_events_to_daily(
                    si_chg_df,
                    "settlement_date",
                    "si_change_pct",
                    dates,
                    tickers,
                    lag_calendar_days=short_interest_lag_days,
                ).astype(np.float32, copy=False)

    si_pct_shares = (si_shares / shares).where((si_shares >= 0) & (shares > 0)).clip(0.0, 1.0)

    def _last_valid(df: pd.DataFrame) -> pd.Series:
        return df.ffill().iloc[-1].astype(np.float64) if len(df) > 0 else pd.Series(np.nan, index=tickers)

    def _ffill_f32(df: pd.DataFrame) -> pd.DataFrame:
        return df.astype(np.float32, copy=False).ffill().astype(np.float32, copy=False)

    adv_21d_panel = dv.rolling(21, min_periods=5).mean()

    # Capture latest diagnostics incrementally so wide intermediates can be freed immediately
    diag_cols: dict[str, pd.Series] = {
        "last_close": _last_valid(close),
        "market_cap_usd": _last_valid(mcap),
        "shares_outstanding": _last_valid(shares),
        "adv_usd_21d": _last_valid(adv_21d_panel),
        "short_interest_shares": _last_valid(si_shares),
        "short_interest_pct_shares": _last_valid(si_pct_shares),
        "days_to_cover": _last_valid(si_dtc),
        "short_interest_change_pct": si_change.reindex(tickers),
    }

    dated_panels: dict[str, pd.DataFrame] | None = None
    if include_dated_diagnostics:
        assert si_change_panel is not None
        dated_panels = {
            "last_close": _ffill_f32(close),
            "market_cap_usd": _ffill_f32(mcap),
            "shares_outstanding": _ffill_f32(shares),
            "adv_usd_21d": _ffill_f32(adv_21d_panel),
            "short_interest_shares": _ffill_f32(si_shares),
            "short_interest_pct_shares": _ffill_f32(si_pct_shares),
            "days_to_cover": _ffill_f32(si_dtc),
            "short_interest_change_pct": _ffill_f32(si_change_panel),
        }
    del adv_21d_panel, si_change_panel

    # ------------------------------------------------------------------
    # Compute shared market-model Beta & Residual Volatility
    # ------------------------------------------------------------------
    ret_clean = ret.clip(-0.50, 0.50).astype(np.float32)
    rm = mkt_ret.clip(-0.20, 0.20).astype(np.float32)
    rm_frame = pd.DataFrame(
        np.broadcast_to(rm.to_numpy(dtype=np.float32)[:, None], ret_clean.shape),
        index=dates,
        columns=tickers,
    )
    valid_ret = ret_clean.notna()
    rm_masked = rm_frame.where(valid_ret)
    del valid_ret

    hl_beta = 63
    ew_r = ret_clean.ewm(halflife=hl_beta, min_periods=30).mean().astype(np.float32)
    ew_m = rm_masked.ewm(halflife=hl_beta, min_periods=30).mean().astype(np.float32)
    ew_rm = (ret_clean * rm_masked).ewm(halflife=hl_beta, min_periods=30).mean().astype(np.float32)
    ew_mm = (rm_masked * rm_masked).ewm(halflife=hl_beta, min_periods=30).mean().astype(np.float32)
    del rm_masked

    cov_rm = ew_rm - ew_r * ew_m
    var_m = (ew_mm - ew_m * ew_m).clip(lower=1e-8)
    del ew_r, ew_m, ew_rm, ew_mm

    raw_beta = (cov_rm / var_m).clip(-1.5, 4.5).astype(np.float32)
    del cov_rm, var_m
    beta_shrunk = (0.70 * raw_beta + 0.30).astype(np.float32)
    del raw_beta
    diag_cols["raw_beta"] = _last_valid(beta_shrunk)
    if dated_panels is not None:
        dated_panels["raw_beta"] = _ffill_f32(beta_shrunk)

    # Market-model residual for HSIGMA
    mkt_resid = (ret_clean - beta_shrunk.shift(1).fillna(1.0) * rm_frame).astype(np.float32)
    del rm_frame
    hsigma = mkt_resid.ewm(halflife=63, min_periods=30).std().astype(np.float32)
    del mkt_resid
    diag_cols["raw_hsigma_ann"] = _last_valid(hsigma) * np.sqrt(252.0)
    if dated_panels is not None:
        dated_panels["raw_hsigma_ann"] = _ffill_f32(hsigma * np.float32(np.sqrt(252.0)))

    dastd = ret_clean.ewm(halflife=42, min_periods=20).std().astype(np.float32)
    del ret_clean
    roll_hi = high.rolling(63, min_periods=20).max()
    roll_lo = low.rolling(63, min_periods=20).min().clip(lower=1e-6)
    cmra = np.log((roll_hi / roll_lo).clip(lower=1.0)).astype(np.float32)
    del roll_hi, roll_lo

    # Trailing 12-month split-adjusted dividend yield
    ttm_divs = divs.rolling(252, min_periods=1).sum()
    div_yield_raw = (ttm_divs / close).where(close > 0).clip(0.0, 0.25).astype(np.float32)
    del ttm_divs
    div_yield_raw = div_yield_raw.where(div_yield_raw > 0).combine_first(
        _ratio_fallback("dividend_yield").clip(0.0, 0.25)
    ).fillna(0.0).astype(np.float32)
    diag_cols["dividend_yield"] = _last_valid(div_yield_raw)
    if dated_panels is not None:
        dated_panels["dividend_yield"] = _ffill_f32(div_yield_raw)

    # ------------------------------------------------------------------
    # Build Requested Style Factors + Pre-Imputation Raw Coverage
    # ------------------------------------------------------------------
    exposures: dict[str, pd.DataFrame] = {}
    est_np = est.to_numpy(dtype=bool, copy=False)
    est_denom = np.maximum(est_np.sum(axis=1), 1).astype(np.float64)
    raw_cov_dict: dict[str, np.ndarray] = {}

    def _track_coverage(name: str, dfs: list[pd.DataFrame]) -> None:
        any_fin = np.zeros(est_np.shape, dtype=bool)
        for d in dfs:
            any_fin |= np.isfinite(d.to_numpy(dtype=np.float32, copy=False))
        raw_cov_dict[name] = (est_np & any_fin).sum(axis=1) / est_denom

    if "Size" in requested:
        ln_mcap = np.log(mcap.where(mcap > 0)).astype(np.float32)
        _track_coverage("Size", [ln_mcap])
        exposures["Size"] = _cross_sectional_standardize(
            ln_mcap, est, mcap, sector_map, winsor_sigma=winsor_sigma, method=descriptor_standardization
        )
        del ln_mcap

    if "Beta" in requested:
        _track_coverage("Beta", [beta_shrunk])
        exposures["Beta"] = _cross_sectional_standardize(
            beta_shrunk, est, mcap, sector_map, winsor_sigma=winsor_sigma, method=descriptor_standardization
        )
    del beta_shrunk

    if "Momentum" in requested:
        log_r = np.log1p(tot_ret.clip(-0.90, 5.0)).astype(np.float32)
        mom_12_1 = log_r.shift(21).rolling(231, min_periods=100).sum()
        mom_6_1 = log_r.shift(21).rolling(105, min_periods=40).sum()
        del log_r
        mom_raw = mom_12_1.combine_first(mom_6_1).astype(np.float32)
        del mom_12_1, mom_6_1
        _track_coverage("Momentum", [mom_raw])
        exposures["Momentum"] = _cross_sectional_standardize(
            mom_raw, est, mcap, sector_map, winsor_sigma=winsor_sigma, method=descriptor_standardization
        )
        del mom_raw

    if "Residual Volatility" in requested:
        _track_coverage("Residual Volatility", [hsigma, dastd, cmra])
        exposures["Residual Volatility"] = _combine_descriptors(
            [(hsigma, 0.50), (dastd, 0.30), (cmra, 0.20)],
            est_mask=est,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            method=descriptor_standardization,
        )
    del hsigma, dastd, cmra
    gc.collect()

    btp_pit = (book_eq / mcap).where((book_eq > 0) & (mcap > 0)).astype(np.float32)
    etp_pit = (ttm_ni / mcap).where(mcap > 0).astype(np.float32)
    diag_cols["book_to_price"] = _last_valid(btp_pit)
    diag_cols["earnings_to_price"] = _last_valid(etp_pit)
    roe_pit = (ttm_ni / book_eq).where(book_eq > 0).clip(-3.0, 3.0).astype(np.float32)
    diag_cols["roe"] = _last_valid(roe_pit)
    if dated_panels is not None:
        dated_panels["book_to_price"] = _ffill_f32(btp_pit)
        dated_panels["earnings_to_price"] = _ffill_f32(etp_pit)
        dated_panels["roe"] = _ffill_f32(roe_pit)

    if "Value" in requested:
        stp_pit = (ttm_rev / mcap).where((ttm_rev > 0) & (mcap > 0)).astype(np.float32)
        _track_coverage("Value", [btp_pit, etp_pit, stp_pit])
        btp = btp_pit.combine_first(_ratio_fallback("price_to_book", invert=True))
        etp = etp_pit.combine_first(_ratio_fallback("price_to_earnings", invert=True))
        stp = stp_pit.combine_first(_ratio_fallback("price_to_sales", invert=True))
        del stp_pit
        exposures["Value"] = _combine_descriptors(
            [(btp, 0.40), (etp, 0.35), (stp, 0.25)],
            est_mask=est,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            method=descriptor_standardization,
        )
        del btp, etp, stp
    del btp_pit, etp_pit

    if "Profitability" in requested:
        roa_pit = (ttm_ni / tot_assets).where(tot_assets > 0).clip(-1.5, 1.5).astype(np.float32)
        gpa = (ttm_gp / tot_assets).where(tot_assets > 0).clip(-1.0, 2.0).astype(np.float32)
        opm = (ttm_oi / ttm_rev).where(ttm_rev > 0).clip(-2.0, 1.0).astype(np.float32)
        _track_coverage("Profitability", [roe_pit, roa_pit, gpa, opm])
        roe = roe_pit.combine_first(_ratio_fallback("return_on_equity").clip(-3.0, 3.0))
        roa = roa_pit.combine_first(_ratio_fallback("return_on_assets").clip(-1.5, 1.5))
        del roa_pit
        exposures["Profitability"] = _combine_descriptors(
            [(roe, 0.30), (roa, 0.30), (gpa, 0.25), (opm, 0.15)],
            est_mask=est,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            method=descriptor_standardization,
        )
        del roe, roa, gpa, opm
    del roe_pit, ttm_rev, ttm_gp, ttm_oi, ttm_ni

    if "Leverage" in requested:
        debt_eff = tot_debt.combine_first(tot_liab)
        mkt_lev = (debt_eff / mcap).where((debt_eff >= 0) & (mcap > 0)).clip(0.0, 20.0).astype(np.float32)
        book_lev = (debt_eff / tot_assets).where((debt_eff >= 0) & (tot_assets > 0)).clip(0.0, 2.0).astype(np.float32)
        dte_pit = (debt_eff / book_eq).where((debt_eff >= 0) & (book_eq > 0)).clip(0.0, 20.0).astype(np.float32)
        _track_coverage("Leverage", [mkt_lev, book_lev, dte_pit])
        dte = dte_pit.combine_first(_ratio_fallback("debt_to_equity").clip(0.0, 20.0))
        del debt_eff, dte_pit
        exposures["Leverage"] = _combine_descriptors(
            [(mkt_lev, 0.40), (book_lev, 0.35), (dte, 0.25)],
            est_mask=est,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            method=descriptor_standardization,
        )
        del mkt_lev, book_lev, dte
    del book_eq, tot_assets, tot_debt, tot_liab
    gc.collect()

    if "Liquidity" in requested:
        turnover = (vol / shares).where(shares > 0).clip(lower=0.0).astype(np.float32)
        stom = np.log(turnover.rolling(21, min_periods=5).sum().clip(lower=1e-6)).astype(np.float32)
        stoq = np.log(turnover.rolling(63, min_periods=20).sum().clip(lower=1e-6)).astype(np.float32)
        stoa = np.log(turnover.rolling(252, min_periods=60).sum().clip(lower=1e-6)).astype(np.float32)
        del turnover
        amihud = (tot_ret.abs() / dv.clip(lower=1.0)).rolling(63, min_periods=20).mean()
        neg_amihud = (-np.log(amihud.clip(lower=1e-14))).astype(np.float32)
        del amihud
        _track_coverage("Liquidity", [stom, stoq, stoa, neg_amihud])
        exposures["Liquidity"] = _combine_descriptors(
            [(stom, 0.35), (stoq, 0.25), (stoa, 0.20), (neg_amihud, 0.20)],
            est_mask=est,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            method=descriptor_standardization,
        )
        del stom, stoq, stoa, neg_amihud

    if "Short Interest" in requested:
        log_dtc = np.log1p(si_dtc.clip(lower=0.0, upper=100.0)).astype(np.float32)
        log_si_pct = np.log1p((si_pct_shares * 100.0).clip(lower=0.0, upper=100.0)).astype(np.float32)
        _track_coverage("Short Interest", [log_dtc, log_si_pct])
        exposures["Short Interest"] = _combine_descriptors(
            [(log_dtc, 0.50), (log_si_pct, 0.50)],
            est_mask=est,
            mcap=mcap,
            sector_map=sector_map,
            winsor_sigma=winsor_sigma,
            method=descriptor_standardization,
        )
        del log_dtc, log_si_pct
    del si_shares, si_dtc, si_pct_shares

    if "Dividend Yield" in requested:
        _track_coverage("Dividend Yield", [div_yield_raw])
        exposures["Dividend Yield"] = _cross_sectional_standardize(
            div_yield_raw, est, mcap, sector_map, winsor_sigma=winsor_sigma, method=descriptor_standardization
        )
    del div_yield_raw

    if "Short-Term Reversal" in requested:
        st_rev = (-tot_ret.clip(-0.50, 0.50).ewm(halflife=10, min_periods=5).mean()).astype(np.float32)
        _track_coverage("Short-Term Reversal", [st_rev])
        exposures["Short-Term Reversal"] = _cross_sectional_standardize(
            st_rev, est, mcap, sector_map, winsor_sigma=winsor_sigma, method=descriptor_standardization
        )
        del st_rev

    gc.collect()
    raw_coverage_df = pd.DataFrame(raw_cov_dict, index=dates)
    raw_coverage_df.index.name = "date"
    latest_diag = pd.DataFrame(diag_cols, index=tickers)

    return ExposureBundle(
        style_exposures=exposures,
        market_return=mkt_ret,
        sector_map=sector_map.reindex(tickers).fillna("Industrials"),
        latest_diagnostics=latest_diag,
        raw_coverage=raw_coverage_df,
        dated_diagnostics=dated_panels,
    )


def build_yearly_coverage_report(
    prices_df: pd.DataFrame,
    tickers_df: pd.DataFrame,
    balance_sheets_df: pd.DataFrame | None = None,
    income_statements_df: pd.DataFrame | None = None,
    short_interest_df: pd.DataFrame | None = None,
    raw_coverage: pd.DataFrame | None = None,
    mcap_is_proxied: pd.DataFrame | None = None,
    coverage_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build annual coverage, imputation, and proxied-MCap report (R1 & statutory/A-14)."""
    if prices_df is None or prices_df.empty:
        return pd.DataFrame()

    px = prices_df[["date", "ticker"]].copy()
    px["date"] = pd.to_datetime(px["date"])
    px["year"] = px["date"].dt.year
    years = sorted(px["year"].dropna().unique().astype(int).tolist())

    # Identify inactive/delisted tickers from reference directory
    tdf = tickers_df.copy() if tickers_df is not None else pd.DataFrame()
    delisted_set: set[str] = set()
    if not tdf.empty and "ticker" in tdf.columns:
        tdf["ticker"] = tdf["ticker"].astype(str).str.strip().str.upper()
        if "active" in tdf.columns:
            delisted_set = set(tdf.loc[~tdf["active"].fillna(True).astype(bool), "ticker"])
        if "delisted_utc" in tdf.columns:
            delisted_set |= set(tdf.loc[tdf["delisted_utc"].notna() & (tdf["delisted_utc"].astype(str).str.strip() != ""), "ticker"])

    def _yearly_unique_tickers(df: pd.DataFrame | None, date_col: str) -> dict[int, int]:
        if df is None or df.empty or date_col not in df.columns or "ticker" not in df.columns:
            return {}
        d = pd.to_datetime(df[date_col], errors="coerce")
        sub = pd.DataFrame({"year": d.dt.year, "ticker": df["ticker"]}).dropna()
        return {int(y): int(n) for y, n in sub.groupby("year")["ticker"].nunique().items()}

    bs_cnt = _yearly_unique_tickers(balance_sheets_df, "filing_date")
    is_cnt = _yearly_unique_tickers(income_statements_df, "filing_date")
    si_cnt = _yearly_unique_tickers(short_interest_df, "settlement_date")

    rows: list[dict[str, float | int]] = []
    px_by_year = px.groupby("year")["ticker"].unique()

    for yr in years:
        yr_tickers = set(px_by_year.get(yr, []))
        rec: dict[str, float | int] = {
            "year": yr,
            "tickers_with_prices": len(yr_tickers),
            "tickers_with_balance_sheets": bs_cnt.get(yr, 0),
            "tickers_with_income_statements": is_cnt.get(yr, 0),
            "tickers_with_short_interest": si_cnt.get(yr, 0),
            "delisted_tickers_in_year": len(yr_tickers & delisted_set),
        }
        if mcap_is_proxied is not None and not mcap_is_proxied.empty:
            p_yr = mcap_is_proxied[mcap_is_proxied.index.year == yr]
            if not p_yr.empty:
                if coverage_mask is not None and not coverage_mask.empty:
                    c_yr = coverage_mask.reindex(index=p_yr.index, columns=p_yr.columns).fillna(False)
                    prox_in_cov = p_yr & c_yr
                    rec["proxied_mcap_tickers_in_year"] = int(prox_in_cov.any(axis=0).sum())
                    cov_days = float(c_yr.to_numpy().sum())
                    rec["proxied_mcap_pct_of_coverage"] = (
                        round(100.0 * float(prox_in_cov.to_numpy().sum()) / cov_days, 1) if cov_days > 0 else 0.0
                    )
                else:
                    rec["proxied_mcap_tickers_in_year"] = int(p_yr.any(axis=0).sum())
                    rec["proxied_mcap_pct_of_coverage"] = np.nan
            else:
                rec["proxied_mcap_tickers_in_year"] = 0
                rec["proxied_mcap_pct_of_coverage"] = 0.0
        if raw_coverage is not None and not raw_coverage.empty:
            rc_yr = raw_coverage[raw_coverage.index.year == yr]
            for col in raw_coverage.columns:
                slug = col.lower().replace(" ", "_").replace("-", "_")
                if not rc_yr.empty:
                    rec[f"imputed_pct_{slug}"] = round(float((1.0 - rc_yr[col].mean()) * 100.0), 1)
                else:
                    rec[f"imputed_pct_{slug}"] = np.nan
        rows.append(rec)

    return pd.DataFrame(rows)
