"""Corporate actions, split-adjusted total returns, PIT fundamentals, and PIT market cap.

Key institutional safeguards implemented here:
1. Massive `/v2/aggs/grouped/...?adjusted=true` is split-adjusted ONLY (not dividend-adjusted).
   Massive `/v3/reference/dividends` returns UNADJUSTED `cash_amount`.
   We forward-adjust every dividend by dividing by the product of all splits with
   `execution_date > ex_dividend_date`, then compute exact daily total returns:
       r_t = (P_t + D_adj_t) / P_{t-1} - 1
2. Point-in-Time (PIT) balance sheets and income statements use `filing_date` strictly
   and guard against SEC comparative rows (older `period_end` reported on a newer
   `filing_date`) by indexing state by `period_end` and always selecting the latest
   `period_end` (or 4 latest distinct quarterly `period_end`s for TTM).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

# Tickers with legitimately >$10,000 unadjusted share prices (derived from the full
# 2007-2026 lake: only BRK.A is a real >$10,000 share; all other >$10,000 raw closes
# are missing reverse splits or single-day bad quotes).
REAL_HIGH_PRICE_TICKERS: frozenset[str] = frozenset({"BRK.A"})

_WEIGHTED_START_DATE = pd.Timestamp("2022-01-01")
_DAY_NS = np.int64(86_400_000_000_000)
_NAT_I64 = np.int64(np.datetime64("NaT", "ns").view("int64"))

_COMPANY_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "THE",
        "CORPORATION",
        "CORP",
        "INCORPORATED",
        "INC",
        "COMPANY",
        "CO",
        "HOLDINGS",
        "HOLDING",
        "GROUP",
        "LTD",
        "PLC",
        "LP",
        "LLC",
    }
)


def adjust_dividends_for_splits(
    dividends_df: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> pd.DataFrame:
    """Adjust unadjusted dividend `cash_amount` forward to the split-adjusted price basis.

    For each dividend on `ex_dividend_date`, any subsequent split (`execution_date > ex_dividend_date`)
    with ratio `split_to / split_from` has already divided historical split-adjusted prices by that
    ratio, so `cash_amount` must be divided by the cumulative product of all subsequent split ratios.
    """
    cols = ["ticker", "ex_dividend_date", "cash_amount", "adj_cash_amount", "forward_split_factor"]
    if dividends_df is None or dividends_df.empty:
        return pd.DataFrame(columns=cols)

    divs = dividends_df.copy()
    divs["ticker"] = divs["ticker"].astype(str).str.strip().str.upper()
    divs["ex_dividend_date"] = pd.to_datetime(divs["ex_dividend_date"], errors="coerce")
    divs["cash_amount"] = pd.to_numeric(divs["cash_amount"], errors="coerce")
    divs = divs.dropna(subset=["ticker", "ex_dividend_date", "cash_amount"])
    divs = divs[divs["cash_amount"] > 0.0].copy()
    if "currency" in divs.columns:
        cur = divs["currency"].fillna("USD").astype(str).str.upper()
        divs = divs[cur.isin(["USD", ""])].copy()

    if divs.empty:
        return pd.DataFrame(columns=cols)

    divs["forward_split_factor"] = 1.0

    if splits_df is not None and not splits_df.empty:
        spl = splits_df.copy()
        spl["ticker"] = spl["ticker"].astype(str).str.strip().str.upper()
        spl["execution_date"] = pd.to_datetime(spl["execution_date"], errors="coerce")
        spl["split_from"] = pd.to_numeric(spl["split_from"], errors="coerce")
        spl["split_to"] = pd.to_numeric(spl["split_to"], errors="coerce")
        spl = spl.dropna(subset=["ticker", "execution_date", "split_from", "split_to"])
        spl = spl[(spl["split_from"] > 0.0) & (spl["split_to"] > 0.0)].copy()
        spl["ratio"] = spl["split_to"] / spl["split_from"]

        if not spl.empty:
            spl_grouped = {
                t: (g["execution_date"].to_numpy(dtype="datetime64[ns]"), g["ratio"].to_numpy(dtype=np.float64))
                for t, g in spl.groupby("ticker", sort=False)
            }
            factors = np.ones(len(divs), dtype=np.float64)
            tickers_arr = divs["ticker"].to_numpy()
            ex_dates_arr = divs["ex_dividend_date"].to_numpy(dtype="datetime64[ns]")
            for idx, (t, ex_dt) in enumerate(zip(tickers_arr, ex_dates_arr)):
                entry = spl_grouped.get(t)
                if entry is not None:
                    s_dates, s_ratios = entry
                    mask = s_dates > ex_dt
                    if np.any(mask):
                        factors[idx] = float(np.prod(s_ratios[mask]))
            divs["forward_split_factor"] = factors

    divs["adj_cash_amount"] = divs["cash_amount"] / divs["forward_split_factor"]

    # Aggregate multiple distributions (e.g., regular + special) on the same ex-date
    agg = (
        divs.groupby(["ticker", "ex_dividend_date"], as_index=False)
        .agg(
            cash_amount=("cash_amount", "sum"),
            adj_cash_amount=("adj_cash_amount", "sum"),
            forward_split_factor=("forward_split_factor", "first"),
        )
        .sort_values(["ex_dividend_date", "ticker"])
        .reset_index(drop=True)
    )
    return agg[cols]


def align_risk_free_rate(
    trading_dates: pd.DatetimeIndex,
    treasury_df: pd.DataFrame | None,
) -> pd.Series:
    """Map US Treasury 3M (fallback 1M/1Y) yields to daily risk-free return on trading_dates."""
    if treasury_df is None or treasury_df.empty:
        return pd.Series(0.0, index=trading_dates, name="rf_daily", dtype=np.float64)

    tsy = treasury_df.copy()
    tsy["date"] = pd.to_datetime(tsy["date"], errors="coerce")
    tsy = tsy.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    tsy = tsy.set_index("date")

    annual_pct = pd.Series(np.nan, index=tsy.index, dtype=np.float64)
    for col in ("yield_3_month", "yield_1_month", "yield_1_year", "yield_2_year"):
        if col in tsy.columns:
            annual_pct = annual_pct.fillna(pd.to_numeric(tsy[col], errors="coerce"))

    # Align to trading calendar with forward-fill (then backward-fill leading gap)
    aligned_pct = annual_pct.reindex(trading_dates.union(annual_pct.index)).sort_index().ffill().bfill()
    aligned_pct = aligned_pct.reindex(trading_dates).fillna(0.0)
    rf_daily = np.power(1.0 + np.clip(aligned_pct.to_numpy(dtype=np.float64) / 100.0, -0.05, 0.30), 1.0 / 252.0) - 1.0
    return pd.Series(rf_daily, index=trading_dates, name="rf_daily", dtype=np.float64)


def compute_forward_split_factors(
    trading_dates: pd.DatetimeIndex,
    tickers: pd.Index,
    splits_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Compute cumulative forward split factor matrix (date x ticker).

    For each date t and ticker i:
        factor[t, i] = prod(split_to / split_from for all splits with execution_date > t)
    Multiplying split-adjusted prices by this factor recovers actual historical
    unadjusted trading prices:
        raw_close[t, i] = close_split_adj[t, i] * factor[t, i]
    """
    T = len(trading_dates)
    N = len(tickers)
    factors = np.ones((T, N), dtype=np.float64)
    if splits_df is None or splits_df.empty or T == 0 or N == 0:
        return pd.DataFrame(factors, index=trading_dates, columns=tickers, dtype=np.float64)

    spl = splits_df.copy()
    spl["ticker"] = spl["ticker"].astype(str).str.strip().str.upper()
    spl["execution_date"] = pd.to_datetime(spl["execution_date"], errors="coerce")
    spl["split_from"] = pd.to_numeric(spl["split_from"], errors="coerce")
    spl["split_to"] = pd.to_numeric(spl["split_to"], errors="coerce")
    spl = spl.dropna(subset=["ticker", "execution_date", "split_from", "split_to"])
    spl = spl[(spl["split_from"] > 0.0) & (spl["split_to"] > 0.0)].copy()
    if spl.empty:
        return pd.DataFrame(factors, index=trading_dates, columns=tickers, dtype=np.float64)

    col_map = {t: i for i, t in enumerate(tickers)}
    spl = spl[spl["ticker"].isin(col_map)].copy()
    if spl.empty:
        return pd.DataFrame(factors, index=trading_dates, columns=tickers, dtype=np.float64)

    spl["ratio"] = spl["split_to"] / spl["split_from"]
    dates_np = trading_dates.to_numpy(dtype="datetime64[ns]")

    for t, grp in spl.groupby("ticker", sort=False):
        col_i = col_map[t]
        for ex_dt, ratio in zip(grp["execution_date"].to_numpy(dtype="datetime64[ns]"), grp["ratio"].to_numpy(dtype=np.float64)):
            # Splits executing strictly AFTER date t affect historical dates < ex_dt
            cutoff = int(np.searchsorted(dates_np, ex_dt, side="left"))
            if cutoff > 0:
                factors[:cutoff, col_i] *= ratio

    return pd.DataFrame(factors, index=trading_dates, columns=tickers, dtype=np.float64)


@dataclass
class ReturnPanels:
    """Wide daily price, unadjusted price, volume, dividend, total-return, and excess-return matrices."""

    close: pd.DataFrame
    raw_close: pd.DataFrame
    forward_split_factors: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame
    adj_dividends: pd.DataFrame
    total_returns: pd.DataFrame
    excess_returns: pd.DataFrame
    rf_daily: pd.Series


def build_return_panels(
    prices_df: pd.DataFrame,
    dividends_df: pd.DataFrame | None = None,
    splits_df: pd.DataFrame | None = None,
    treasury_df: pd.DataFrame | None = None,
    tickers: list[str] | None = None,
) -> ReturnPanels:
    """Construct wide (date x ticker) market panels and exact split-adjusted total/excess returns."""
    px = prices_df.copy()
    px["date"] = pd.to_datetime(px["date"])
    px["ticker"] = px["ticker"].astype(str).str.strip().str.upper()
    if tickers is not None:
        t_set = set(tickers)
        px = px[px["ticker"].isin(t_set)]

    px = px.drop_duplicates(subset=["date", "ticker"], keep="last")

    close = px.pivot(index="date", columns="ticker", values="close").sort_index().astype(np.float64)
    close = close.where(close > 0.0)

    high = (
        px.pivot(index="date", columns="ticker", values="high").reindex(index=close.index, columns=close.columns).astype(np.float64)
        if "high" in px.columns
        else close.copy()
    )
    low = (
        px.pivot(index="date", columns="ticker", values="low").reindex(index=close.index, columns=close.columns).astype(np.float64)
        if "low" in px.columns
        else close.copy()
    )
    volume = (
        px.pivot(index="date", columns="ticker", values="volume").reindex(index=close.index, columns=close.columns).astype(np.float64)
        if "volume" in px.columns
        else pd.DataFrame(0.0, index=close.index, columns=close.columns)
    )
    volume = volume.fillna(0.0).clip(lower=0.0)
    dollar_volume = close * volume

    # Forward split-adjust dividends and map onto trading calendar
    adj_divs = adjust_dividends_for_splits(dividends_df, splits_df)
    div_wide = pd.DataFrame(0.0, index=close.index, columns=close.columns, dtype=np.float64)
    if not adj_divs.empty:
        adj_divs = adj_divs[adj_divs["ticker"].isin(close.columns)].copy()
        if not adj_divs.empty:
            trade_dates_np = close.index.to_numpy(dtype="datetime64[ns]")
            ex_np = adj_divs["ex_dividend_date"].to_numpy(dtype="datetime64[ns]")
            pos = np.searchsorted(trade_dates_np, ex_np, side="left")
            valid_mask = pos < len(trade_dates_np)
            if np.any(valid_mask):
                mapped_dates = trade_dates_np[pos[valid_mask]]
                # Only map ex-dates within 4 calendar days of the matched trading day
                gap_days = (mapped_dates - ex_np[valid_mask]) / np.timedelta64(1, "D")
                within = gap_days <= 4.0
                if np.any(within):
                    sub = adj_divs.loc[adj_divs.index[valid_mask][within]].copy()
                    sub["trade_date"] = pd.to_datetime(mapped_dates[within])
                    piv = sub.groupby(["trade_date", "ticker"])["adj_cash_amount"].sum().unstack(fill_value=0.0)
                    div_wide = div_wide.add(piv, fill_value=0.0).reindex(index=close.index, columns=close.columns, fill_value=0.0)

    # Exact total return: (P_t + D_adj_t) / P_{t-1} - 1 (computed in float64, stored in float32 for RAM efficiency)
    prev_close = close.shift(1)
    total_returns = (close + div_wide) / prev_close - 1.0
    total_returns = total_returns.replace([np.inf, -np.inf], np.nan)
    # Guard only against impossible corrupted quotes (< -99.5% or > +1000% in a single day)
    total_returns = total_returns.where((total_returns > -0.995) & (total_returns < 10.0))

    rf_daily = align_risk_free_rate(close.index, treasury_df)
    excess_returns = total_returns.sub(rf_daily, axis=0)

    fwd_split_factors = compute_forward_split_factors(close.index, close.columns, splits_df)
    raw_close = (close * fwd_split_factors).where(close > 0.0)

    return ReturnPanels(
        close=close.astype(np.float32),
        raw_close=raw_close.astype(np.float32),
        forward_split_factors=fwd_split_factors.astype(np.float32),
        high=high.astype(np.float32),
        low=low.astype(np.float32),
        volume=volume.astype(np.float32),
        dollar_volume=dollar_volume.astype(np.float32),
        adj_dividends=div_wide.astype(np.float32),
        total_returns=total_returns.astype(np.float32),
        excess_returns=excess_returns.astype(np.float32),
        rf_daily=rf_daily,
    )


def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Return numeric Series aligned to df.index even if `col` is absent."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    return pd.Series(np.nan, index=df.index, dtype=np.float64)


def build_pit_balance_sheet_events(balance_sheets_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw Massive balance sheets into strict PIT event table guarded against comparative rows.

    At each `filing_date` for a ticker, updates a per-`period_end` map and emits the state of the
    MOST RECENT `period_end` known on or before `filing_date`. Comparative prior-year rows sharing
    the same `filing_date` can never overwrite a newer `period_end`.
    """
    out_cols = [
        "ticker",
        "filing_date",
        "period_end",
        "book_equity",
        "total_assets",
        "total_debt",
        "total_liabilities",
        "cash",
    ]
    if balance_sheets_df is None or balance_sheets_df.empty:
        return pd.DataFrame(columns=out_cols)

    df = balance_sheets_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
    df = df.dropna(subset=["ticker", "filing_date", "period_end"])
    # Strict sanity check: filing cannot precede period end
    df = df[df["filing_date"] >= df["period_end"]].copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    # Derive clean accounting aggregates
    eq_parent = _num_col(df, "total_equity_attributable_to_parent")
    eq_total = _num_col(df, "total_equity")
    df["bs_book_equity"] = eq_parent.combine_first(eq_total)

    df["bs_total_assets"] = _num_col(df, "total_assets")
    df["bs_total_liabilities"] = _num_col(df, "total_liabilities")

    debt_cur = _num_col(df, "debt_current")
    debt_lt = _num_col(df, "long_term_debt_and_capital_lease_obligations")
    has_debt = debt_cur.notna() | debt_lt.notna()
    df["bs_total_debt"] = np.where(has_debt, debt_cur.fillna(0.0) + debt_lt.fillna(0.0), np.nan)

    cash_eq = _num_col(df, "cash_and_equivalents")
    st_inv = _num_col(df, "short_term_investments")
    has_cash = cash_eq.notna() | st_inv.notna()
    df["bs_cash"] = np.where(has_cash, cash_eq.fillna(0.0) + st_inv.fillna(0.0), np.nan)

    df = df.sort_values(["ticker", "filing_date", "period_end"])

    events: list[tuple] = []
    for ticker, grp in df.groupby("ticker", sort=False):
        state_by_period: dict[pd.Timestamp, tuple[float, float, float, float, float]] = {}
        for fdate, fgrp in grp.groupby("filing_date", sort=True):
            for pe, be, ta, td, tl, ca in zip(
                fgrp["period_end"],
                fgrp["bs_book_equity"],
                fgrp["bs_total_assets"],
                fgrp["bs_total_debt"],
                fgrp["bs_total_liabilities"],
                fgrp["bs_cash"],
            ):
                state_by_period[pe] = (be, ta, td, tl, ca)
            latest_pe = max(state_by_period.keys())
            be, ta, td, tl, ca = state_by_period[latest_pe]
            events.append((ticker, fdate, latest_pe, be, ta, td, tl, ca))

    return pd.DataFrame(events, columns=out_cols)


def build_pit_income_statement_events(income_statements_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw Massive income statements into strict PIT TTM event table.

    Guards against comparative rows by indexing quarterly and annual filings by `period_end`
    as they arrive chronologically by `filing_date`. At each `filing_date`:
    - Sums the 4 most recent distinct quarterly `period_end`s (within 460 days of latest quarter).
    - Falls back to the latest `annual` statement (or annualized 2-3 quarters) when 4 quarters
      are not yet available.
    - Extracts latest `period_end` diluted/basic shares outstanding.
    """
    out_cols = [
        "ticker",
        "filing_date",
        "period_end",
        "ttm_revenue",
        "ttm_gross_profit",
        "ttm_operating_income",
        "ttm_net_income",
        "ttm_ebitda",
        "shares_outstanding",
    ]
    if income_statements_df is None or income_statements_df.empty:
        return pd.DataFrame(columns=out_cols)

    df = income_statements_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
    df["timeframe"] = df.get("timeframe", pd.Series("", index=df.index)).fillna("").astype(str).str.lower().str.strip()
    df = df.dropna(subset=["ticker", "filing_date", "period_end"])
    df = df[df["filing_date"] >= df["period_end"]].copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    df["is_rev"] = _num_col(df, "revenue")
    df["is_gp"] = _num_col(df, "gross_profit")
    df["is_oi"] = _num_col(df, "operating_income")
    ni_common = _num_col(df, "net_income_loss_attributable_common_shareholders")
    ni_cons = _num_col(df, "consolidated_net_income_loss")
    df["is_ni"] = ni_common.combine_first(ni_cons)
    df["is_ebitda"] = _num_col(df, "ebitda")

    sh_dil = _num_col(df, "diluted_shares_outstanding")
    sh_bas = _num_col(df, "basic_shares_outstanding")
    df["is_shares"] = sh_dil.where(sh_dil > 0).combine_first(sh_bas.where(sh_bas > 0))

    # Drop ~1e3/~1e6 unit-scale glitches in raw income statements before TTM assembly via causal forward pass
    raw_stats: dict[str, int] = {"unit_scale_resets": 0}
    raw_reset_keys: set[tuple[str, pd.Timestamp]] = set()
    raw_drops = _find_causal_unit_scale_drop_keys(
        df["ticker"],
        df["filing_date"],
        df["is_shares"],
        period_ends_col=df["period_end"],
        stats=raw_stats,
        out_reset_keys=raw_reset_keys,
    )
    raw_drop_keys = set(raw_drops.keys())
    raw_pending_keys = {k for k, kind in raw_drops.items() if kind == "pending"}
    raw_unit_scale_dropped = len(raw_drop_keys)
    raw_unit_scale_pending_dropped = len(raw_pending_keys)
    raw_unit_scale_resets = int(raw_stats["unit_scale_resets"])
    raw_dropped_values: dict[tuple[str, pd.Timestamp], float] = {}
    if raw_drop_keys:
        # Preserve raw values and drop kinds so the reference-aware pass can reconsider every raw drop.
        p_sub = df[df["is_shares"].notna() & np.isfinite(df["is_shares"]) & (df["is_shares"] > 0.0)].sort_values(
            ["ticker", "filing_date", "period_end"]
        ).drop_duplicates(subset=["ticker", "filing_date"], keep="last")
        for tk_v, fdt_v, sh_v in zip(
            p_sub["ticker"].tolist(), p_sub["filing_date"].tolist(), p_sub["is_shares"].to_numpy(dtype=np.float64).tolist()
        ):
            key_p = (str(tk_v), pd.Timestamp(fdt_v))
            if key_p in raw_drop_keys:
                raw_dropped_values[key_p] = float(sh_v)
    raw_pending_values = {key: raw_dropped_values[key] for key in raw_pending_keys if key in raw_dropped_values}
    if raw_drop_keys:
        bad_raw_mask = [
            (str(tk), pd.Timestamp(fdt)) in raw_drop_keys
            for tk, fdt in zip(df["ticker"].tolist(), df["filing_date"].tolist())
        ]
        df.loc[np.asarray(bad_raw_mask, dtype=bool), "is_shares"] = np.nan

    df = df.sort_values(["ticker", "filing_date", "period_end"])

    def _sum_metric(rows_list: list[tuple[float, ...]], idx: int, scale: float = 1.0) -> float:
        vals = [r[idx] for r in rows_list if np.isfinite(r[idx])]
        if not vals:
            return np.nan
        if len(vals) == len(rows_list):
            return float(sum(vals) * scale)
        # If at least half the quarters report the metric, scale proportionally
        if len(vals) >= max(2, len(rows_list) - 1):
            return float(sum(vals) * (len(rows_list) / len(vals)) * scale)
        return np.nan

    events: list[tuple] = []
    for ticker, grp in df.groupby("ticker", sort=False):
        q_by_pe: dict[pd.Timestamp, tuple[float, float, float, float, float, float]] = {}
        a_by_pe: dict[pd.Timestamp, tuple[float, float, float, float, float, float]] = {}
        ttm_by_pe: dict[pd.Timestamp, tuple[float, float, float, float, float, float]] = {}

        for fdate, fgrp in grp.groupby("filing_date", sort=True):
            for pe, tf, r_rev, r_gp, r_oi, r_ni, r_eb, r_sh in zip(
                fgrp["period_end"],
                fgrp["timeframe"],
                fgrp["is_rev"],
                fgrp["is_gp"],
                fgrp["is_oi"],
                fgrp["is_ni"],
                fgrp["is_ebitda"],
                fgrp["is_shares"],
            ):
                rec = (r_rev, r_gp, r_oi, r_ni, r_eb, r_sh)
                if tf == "quarterly":
                    q_by_pe[pe] = rec
                elif tf == "annual":
                    a_by_pe[pe] = rec
                elif "trailing" in tf or tf == "ttm":
                    ttm_by_pe[pe] = rec
                else:
                    q_by_pe[pe] = rec

            # Determine best TTM as of fdate
            latest_q_pe = max(q_by_pe.keys()) if q_by_pe else None
            latest_a_pe = max(a_by_pe.keys()) if a_by_pe else None
            latest_ttm_pe = max(ttm_by_pe.keys()) if ttm_by_pe else None

            chosen_pe: pd.Timestamp | None = None
            rev = gp = oi = ni = ebitda = shares = np.nan

            # Prefer explicit 4 recent quarterly periods if available
            recent_qs: list[tuple[float, ...]] = []
            if latest_q_pe is not None:
                cutoff = latest_q_pe - pd.Timedelta(days=460)
                valid_q_pes = sorted([pe for pe in q_by_pe if pe >= cutoff], reverse=True)[:4]
                recent_qs = [q_by_pe[pe] for pe in valid_q_pes]

            if len(recent_qs) == 4 and latest_q_pe is not None:
                chosen_pe = latest_q_pe
                rev = _sum_metric(recent_qs, 0)
                gp = _sum_metric(recent_qs, 1)
                oi = _sum_metric(recent_qs, 2)
                ni = _sum_metric(recent_qs, 3)
                ebitda = _sum_metric(recent_qs, 4)
                # Use most recent positive share count
                for r in recent_qs:
                    if np.isfinite(r[5]) and r[5] > 0:
                        shares = r[5]
                        break
            elif latest_ttm_pe is not None and (latest_a_pe is None or latest_ttm_pe >= latest_a_pe):
                chosen_pe = latest_ttm_pe
                rev, gp, oi, ni, ebitda, shares = ttm_by_pe[latest_ttm_pe]
            elif latest_a_pe is not None:
                chosen_pe = latest_a_pe
                rev, gp, oi, ni, ebitda, shares = a_by_pe[latest_a_pe]
                if latest_q_pe is not None and latest_q_pe > latest_a_pe:
                    # Prefer newer quarterly share count if available
                    q_sh = q_by_pe[latest_q_pe][5]
                    if np.isfinite(q_sh) and q_sh > 0:
                        shares = q_sh
            elif len(recent_qs) >= 2 and latest_q_pe is not None:
                chosen_pe = latest_q_pe
                scale = 4.0 / len(recent_qs)
                rev = _sum_metric(recent_qs, 0, scale=scale)
                gp = _sum_metric(recent_qs, 1, scale=scale)
                oi = _sum_metric(recent_qs, 2, scale=scale)
                ni = _sum_metric(recent_qs, 3, scale=scale)
                ebitda = _sum_metric(recent_qs, 4, scale=scale)
                for r in recent_qs:
                    if np.isfinite(r[5]) and r[5] > 0:
                        shares = r[5]
                        break

            if chosen_pe is not None:
                # Pending filing dates carry no filed share count
                if raw_pending_keys and (str(ticker), pd.Timestamp(fdate)) in raw_pending_keys:
                    shares = np.nan
                events.append((ticker, fdate, chosen_pe, rev, gp, oi, ni, ebitda, shares))

    res_df = pd.DataFrame(events, columns=out_cols)
    res_df.attrs["raw_unit_scale_dropped_events"] = raw_unit_scale_dropped
    res_df.attrs["raw_unit_scale_pending_dropped_events"] = raw_unit_scale_pending_dropped
    res_df.attrs["raw_unit_scale_pending_keys"] = raw_pending_keys
    res_df.attrs["raw_unit_scale_pending_values"] = raw_pending_values
    res_df.attrs["raw_unit_scale_dropped_values"] = raw_dropped_values
    res_df.attrs["raw_unit_scale_drop_kinds"] = dict(raw_drops)
    res_df.attrs["raw_unit_scale_resets"] = raw_unit_scale_resets
    res_df.attrs["raw_unit_scale_reset_keys"] = raw_reset_keys
    return res_df


def align_events_to_daily(
    events_df: pd.DataFrame,
    date_col: str,
    value_col: str,
    trading_dates: pd.DatetimeIndex,
    tickers: pd.Index,
    lag_calendar_days: int = 0,
) -> pd.DataFrame:
    """Pivot sparse PIT event series onto daily (trading_dates x tickers) grid with forward-fill."""
    out = pd.DataFrame(np.nan, index=trading_dates, columns=tickers, dtype=np.float64)
    if events_df is None or events_df.empty or value_col not in events_df.columns:
        return out

    sub = events_df[["ticker", date_col, value_col]].copy()
    sub = sub[sub["ticker"].isin(tickers)].dropna(subset=[date_col, value_col])
    if sub.empty:
        return out

    eff_dates = pd.to_datetime(sub[date_col]) + pd.Timedelta(days=lag_calendar_days)
    sub["eff_date"] = eff_dates
    sub = sub.sort_values(["eff_date", "ticker"]).drop_duplicates(subset=["eff_date", "ticker"], keep="last")
    piv = sub.pivot(index="eff_date", columns="ticker", values=value_col)

    union_idx = trading_dates.union(piv.index).sort_values()
    aligned = piv.reindex(index=union_idx).ffill().reindex(index=trading_dates, columns=tickers)
    return aligned.astype(np.float32)


def _norm_cik_str(value: object) -> str:
    """Normalize a CIK scalar to a 10-digit zero-padded string, or '' if missing/invalid."""
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return ""
    if s.upper().startswith("CIK"):
        s = s[3:].strip()
    if "." in s:
        try:
            f = float(s)
            if not np.isfinite(f) or f <= 0:
                return ""
            s = str(int(round(f)))
        except ValueError:
            return ""
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return ""
    try:
        if int(digits) <= 0:
            return ""
    except ValueError:
        return ""
    return digits.zfill(10)


def _parse_quarter_id(quarter_val: object, fallback_dt: pd.Timestamp) -> int:
    """Parse 'YYYYQ#' (or fallback to timestamp) into integer `year * 4 + (q - 1)`."""
    if quarter_val is not None and not (isinstance(quarter_val, float) and np.isnan(quarter_val)):
        s = str(quarter_val).strip().upper().replace("-", "").replace(" ", "")
        if len(s) == 6 and s[:4].isdigit() and s[4] == "Q" and s[5] in "1234":
            return int(s[:4]) * 4 + (int(s[5]) - 1)
    q = (int(fallback_dt.month) - 1) // 3 + 1
    return int(fallback_dt.year) * 4 + (q - 1)


def _normalize_company_name(name: object) -> str:
    """Normalize a company name for same-issuer CIK comparison."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).strip().upper()
    if not s or s in ("NAN", "NONE", "NULL"):
        return ""
    tokens = re.findall(r"[A-Z0-9]+", s)
    kept = [tok for tok in tokens if tok not in _COMPANY_NAME_STOPWORDS]
    return "".join(kept)


def _normalize_edgar_class_label(label: object) -> str:
    """Normalize an EDGAR share class label to a canonical token ('common', 'class_a', ...)."""
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return "common"
    s = str(label).strip().lower()
    if not s or s in ("nan", "none", "null", "common", "common stock", "common_stock", "voting common stock", "plain common", "capital stock"):
        return "common"
    m = re.search(r"\b(?:class|series)[\s_-]*([a-z0-9]+)\b", s)
    if m:
        return f"class_{m.group(1)}"
    m2 = re.match(r"^class_([a-z0-9]+)$", s)
    if m2:
        return f"class_{m2.group(1)}"
    cleaned = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return cleaned or "common"


def _passes_cap_bounds_scalar(
    shares: float,
    close_val: float,
    adv63_mean: float,
    lb_adv63: float,
    lb_k: float,
) -> bool:
    """Return True iff positive finite shares pass both 5000x ADV63_mean and lb_k * min(mean, median) bounds."""
    if not (np.isfinite(shares) and shares > 0.0):
        return False
    if not (np.isfinite(close_val) and close_val > 0.0):
        return True
    cap = close_val * shares
    if np.isfinite(adv63_mean) and adv63_mean > 0.0 and cap > 5000.0 * adv63_mean:
        return False
    if lb_k > 0.0 and np.isfinite(lb_adv63) and lb_adv63 > 0.0 and cap < lb_k * lb_adv63:
        return False
    return True


def _passes_cap_bounds_array(
    shares_arr: np.ndarray,
    close_arr: np.ndarray,
    adv63_mean_arr: np.ndarray | None,
    lb_adv63_arr: np.ndarray | None,
    lb_k: float,
) -> np.ndarray:
    """Vectorized R1.2 bounds check matching `_passes_cap_bounds_scalar`."""
    ok = np.isfinite(shares_arr) & (shares_arr > 0.0)
    if adv63_mean_arr is None or lb_adv63_arr is None or not np.any(ok):
        return ok
    has_c = ok & np.isfinite(close_arr) & (close_arr > 0.0)
    if not np.any(has_c):
        return ok
    cap = np.where(has_c, close_arr * np.where(has_c, shares_arr, 0.0), np.nan)
    has_up = has_c & np.isfinite(adv63_mean_arr) & (adv63_mean_arr > 0.0)
    fail_up = has_up & (cap > 5000.0 * adv63_mean_arr)
    if lb_k > 0.0:
        has_lo = has_c & np.isfinite(lb_adv63_arr) & (lb_adv63_arr > 0.0)
        fail_lo = has_lo & (cap < lb_k * lb_adv63_arr)
    else:
        fail_lo = np.zeros_like(ok)
    return ok & (~fail_up) & (~fail_lo)


def _apply_unit_normalization(
    daily_df: pd.DataFrame,
    anchor_shares: pd.Series,
    adr_tickers: set[str],
    dated_ref: pd.DataFrame | np.ndarray | None = None,
    ref_dates_ns: np.ndarray | None = None,
    max_ref_age_days: int = 180,
    ref_passes_bounds: np.ndarray | None = None,
    valid_close: np.ndarray | None = None,
) -> tuple[pd.DataFrame, int, dict[str, int]]:
    """Normalize ADR anchor ratios and domestic ~1e3/~1e6 unit glitches against fresh bound-passing references.

    Domestic tickers:
    - On day `t`, rescale `value(t)` ONLY when a dated reference `ref(t)` exists, is at most
      `max_ref_age_days` (default 180, A-26) calendar days old, passes both cap bounds on day `t`,
      and `_near_thousand_or_million_ratio(value(t), ref(t))` is non-zero (1000 or 1_000_000).
      Rescales by that exact power of 1,000 (dividing when `value > ref`, multiplying when
      `value < ref`), never by the raw ratio. No domestic anchor fallback.
    ADR tickers:
    - Keep the current anchor rule (`unit_ratio > 1.35` or `< 0.72`) across the whole history.

    Also computes both all-grid and traded-day (`valid_close`) cell counts, plus whole-history
    current-rule counts without applying them.
    """
    cell_counts: dict[str, int] = {
        "adr": 0,
        "adr_traded": 0,
        "domestic_dated": 0,
        "domestic_dated_traded": 0,
        "domestic_anchor": 0,
        "domestic_anchor_traded": 0,
        "old_adr": 0,
        "old_adr_traded": 0,
        "old_domestic_dated": 0,
        "old_domestic_dated_traded": 0,
        "old_domestic_anchor": 0,
        "old_domestic_anchor_traded": 0,
    }
    if daily_df is None or daily_df.empty:
        return daily_df, 0, cell_counts

    has_col = daily_df.notna().any(axis=0)
    if not has_col.any():
        return daily_df, 0, cell_counts

    vals = daily_df.to_numpy(dtype=np.float64, copy=True)
    valid = np.isfinite(vals) & (vals > 0.0)
    n_dates, n_tickers = vals.shape
    vc_arr = (
        np.asarray(valid_close, dtype=bool)
        if valid_close is not None
        else np.ones((n_dates, n_tickers), dtype=bool)
    )

    if dated_ref is not None:
        ref_arr = (
            dated_ref.reindex(index=daily_df.index, columns=daily_df.columns).to_numpy(dtype=np.float64, copy=False)
            if isinstance(dated_ref, pd.DataFrame)
            else np.asarray(dated_ref, dtype=np.float64)
        )
        has_ref = np.isfinite(ref_arr) & (ref_arr > 0.0)
    else:
        ref_arr = None
        has_ref = np.zeros((n_dates, n_tickers), dtype=bool)

    if ref_dates_ns is not None and n_dates > 0:
        dates_i64 = daily_df.index.to_numpy(dtype="datetime64[ns]").view("int64")
        max_age_ns = np.int64(int(max_ref_age_days)) * _DAY_NS
        ref_fresh = (ref_dates_ns != _NAT_I64) & ((dates_i64[:, None] - ref_dates_ns) <= max_age_ns)
    else:
        ref_fresh = np.ones((n_dates, n_tickers), dtype=bool)

    ref_ok = (
        np.asarray(ref_passes_bounds, dtype=bool)
        if ref_passes_bounds is not None
        else np.ones((n_dates, n_tickers), dtype=bool)
    )

    last_vals = daily_df.ffill().iloc[-1] if n_dates > 0 else pd.Series(np.nan, index=daily_df.columns)
    rescaled_tickers = 0

    for j, col in enumerate(daily_df.columns):
        col_valid = valid[:, j]
        if not np.any(col_valid):
            continue
        t = str(col)
        is_adr = t in adr_tickers
        vc_col = vc_arr[:, j]
        anc = float(anchor_shares.loc[t]) if (anchor_shares is not None and t in anchor_shares.index) else np.nan
        lp = float(last_vals.iloc[j])

        old_ratio = np.nan
        old_triggers = False
        if np.isfinite(anc) and anc > 0.0 and np.isfinite(lp) and lp > 0.0:
            old_ratio = lp / anc
            if (is_adr and (old_ratio > 1.35 or old_ratio < 0.72)) or (old_ratio > 3.0):
                old_triggers = True

        # Report current whole-history rule cell counts without applying it
        if old_triggers:
            if is_adr:
                cell_counts["old_adr"] += int(col_valid.sum())
                cell_counts["old_adr_traded"] += int((col_valid & vc_col).sum())
            else:
                m_od = col_valid & has_ref[:, j]
                m_oa = col_valid & (~has_ref[:, j])
                cell_counts["old_domestic_dated"] += int(m_od.sum())
                cell_counts["old_domestic_dated_traded"] += int((m_od & vc_col).sum())
                cell_counts["old_domestic_anchor"] += int(m_oa.sum())
                cell_counts["old_domestic_anchor_traded"] += int((m_oa & vc_col).sum())

        if is_adr:
            if np.isfinite(old_ratio) and (old_ratio > 1.35 or old_ratio < 0.72):
                vals[col_valid, j] = vals[col_valid, j] / old_ratio
                cell_counts["adr"] += int(col_valid.sum())
                cell_counts["adr_traded"] += int((col_valid & vc_col).sum())
                rescaled_tickers += 1
        else:
            m_elig = col_valid & has_ref[:, j] & ref_fresh[:, j] & ref_ok[:, j]
            if ref_arr is not None and np.any(m_elig):
                v_sub = vals[m_elig, j]
                r_sub = ref_arr[m_elig, j]
                hi = np.maximum(v_sub, r_sub)
                lo = np.minimum(v_sub, r_sub)
                rat = hi / lo
                is_1k = (rat >= 500.0) & (rat <= 2000.0)
                is_1m = (rat >= 500_000.0) & (rat <= 2_000_000.0)
                hit = is_1k | is_1m
                if np.any(hit):
                    idx_hit = np.flatnonzero(m_elig)[hit]
                    factor = np.where(is_1m[hit], 1_000_000.0, 1000.0)
                    v_hit = vals[idx_hit, j]
                    r_hit = ref_arr[idx_hit, j]
                    vals[idx_hit, j] = np.where(v_hit > r_hit, v_hit / factor, v_hit * factor)
                    cell_counts["domestic_dated"] += int(len(idx_hit))
                    cell_counts["domestic_dated_traded"] += int(vc_col[idx_hit].sum())
                    rescaled_tickers += 1

    out = pd.DataFrame(vals, index=daily_df.index, columns=daily_df.columns, dtype=daily_df.dtypes.iloc[0])
    return out, rescaled_tickers, cell_counts


def _near_thousand_or_million_ratio(a: float, b: float) -> int:
    """Return 1000 or 1_000_000 if max(a,b)/min(a,b) is within factor 2 of 1e3 or 1e6, else 0."""
    if not (a > 0.0 and b > 0.0):
        return 0
    r = max(a, b) / min(a, b)
    if 500.0 <= r <= 2000.0:
        return 1000
    if 500_000.0 <= r <= 2_000_000.0:
        return 1_000_000
    return 0


def _find_causal_unit_scale_drop_keys(
    tickers_col: pd.Series,
    filing_dates_col: pd.Series,
    values_col: pd.Series,
    period_ends_col: pd.Series | None = None,
    first_value_refs: dict[tuple[str, pd.Timestamp], float] | None = None,
    stats: dict[str, int] | None = None,
    prior_reset_keys: set[tuple[str, pd.Timestamp]] | None = None,
    out_reset_keys: set[tuple[str, pd.Timestamp]] | None = None,
) -> dict[tuple[str, pd.Timestamp], str]:
    """Find (ticker, filing_date) keys flagged as ~1e3/~1e6 unit-scale glitches via causal forward pass.

    Deduplicates positive values to one per (ticker, filing_date) keeping last (by period_end if
    provided), then scans per ticker in filing_date order and returns `{key: kind}`:
    - When a bound-passing reference `ref_val` exists in `first_value_refs[key]`:
      - If `_near_thousand_or_million_ratio(ref_val, v) > 0`: drop `v` (`"first_value"` if no
        accepted value yet, else `"ref_unit_scale"`), clear `pending` and `last_dropped`.
      - Else: never drop `v`; reset `accepted = [v]` if `accepted` is non-empty and
        `_near_thousand_or_million_ratio(accepted[-1], v) > 0`, else append `v`; clear `pending`
        and `last_dropped`.
    - When no bound-passing reference exists (sequence rules):
      - `n_acc == 0`: accept `v`.
      - `n_acc == 1`: hold ~1e3/~1e6 jump as `"pending"` (unless within 10% of `last_dropped`,
        which resets `accepted = [v]`); next value clears `pending` (within 10% of `p` resets
        `accepted = [v]`, within 10% of `a1` appends, else re-judges against `a1`).
      - `n_acc >= 2`: if `a1, a2` agree within 10% and both have ~1e3/~1e6 ratio to `v`, reset
        `accepted = [v]` if `v` agrees within 10% of `last_dropped`, else drop as `"unit_scale_seq"`.
    """
    work_data: dict[str, pd.Series] = {
        "_tk": tickers_col.astype(str).str.strip().str.upper(),
        "_fdt": pd.to_datetime(filing_dates_col, errors="coerce"),
        "_sh": pd.to_numeric(values_col, errors="coerce"),
    }
    sort_cols = ["_tk", "_fdt"]
    if period_ends_col is not None:
        work_data["_pe"] = pd.to_datetime(period_ends_col, errors="coerce")
        sort_cols.append("_pe")

    work = pd.DataFrame(work_data)
    valid = work[work["_fdt"].notna() & np.isfinite(work["_sh"]) & (work["_sh"] > 0.0)].copy()
    if valid.empty:
        if stats is not None:
            stats["unit_scale_resets"] = 0
        return {}

    valid = valid.sort_values(sort_cols).drop_duplicates(subset=["_tk", "_fdt"], keep="last")

    drop_keys: dict[tuple[str, pd.Timestamp], str] = {}
    reset_count = 0
    for tk, grp in valid.groupby("_tk", sort=False):
        tk_str = str(tk)
        fdts = grp["_fdt"].tolist()
        vals = grp["_sh"].to_numpy(dtype=np.float64)
        accepted: list[float] = []
        pending: float | None = None
        last_dropped: float | None = None
        for fdt, v_raw in zip(fdts, vals):
            fdt_ts = pd.Timestamp(fdt)
            v = float(v_raw)
            ref_val = first_value_refs.get((tk_str, fdt_ts)) if first_value_refs is not None else None
            if ref_val is not None and np.isfinite(ref_val) and float(ref_val) > 0.0:
                rv = float(ref_val)
                if _near_thousand_or_million_ratio(rv, v) > 0:
                    drop_keys[(tk_str, fdt_ts)] = "first_value" if len(accepted) == 0 else "ref_unit_scale"
                    pending = None
                    last_dropped = None
                else:
                    if accepted and _near_thousand_or_million_ratio(accepted[-1], v) > 0:
                        accepted = [v]
                    else:
                        accepted.append(v)
                    pending = None
                    last_dropped = None
                continue

            # Sequence rules (no bound-passing reference on this filing date)
            if prior_reset_keys is not None and (tk_str, fdt_ts) in prior_reset_keys:
                accepted = [v]
                pending = None
                last_dropped = None
                continue
            n_acc = len(accepted)
            if n_acc == 0:
                accepted = [v]
                pending = None
                last_dropped = None
            elif n_acc == 1:
                a1 = accepted[0]
                if pending is None:
                    if _near_thousand_or_million_ratio(a1, v) > 0:
                        if last_dropped is not None and max(v, last_dropped) / min(v, last_dropped) <= 1.10:
                            accepted = [v]
                            pending = None
                            last_dropped = None
                            reset_count += 1
                            if out_reset_keys is not None:
                                out_reset_keys.add((tk_str, fdt_ts))
                        else:
                            pending = v
                            last_dropped = v
                            drop_keys[(tk_str, fdt_ts)] = "pending"
                    else:
                        accepted.append(v)
                        last_dropped = None
                else:
                    p = pending
                    pending = None
                    if max(v, p) / min(v, p) <= 1.10:
                        accepted = [v]
                        last_dropped = None
                        reset_count += 1
                        if out_reset_keys is not None:
                            out_reset_keys.add((tk_str, fdt_ts))
                    elif max(v, a1) / min(v, a1) <= 1.10:
                        accepted.append(v)
                        last_dropped = None
                    else:
                        if _near_thousand_or_million_ratio(a1, v) > 0:
                            pending = v
                            last_dropped = v
                            drop_keys[(tk_str, fdt_ts)] = "pending"
                        else:
                            accepted.append(v)
                            last_dropped = None
            else:
                a1, a2 = accepted[-2], accepted[-1]
                if (
                    max(a1, a2) / min(a1, a2) <= 1.10
                    and _near_thousand_or_million_ratio(a1, v) > 0
                    and _near_thousand_or_million_ratio(a2, v) > 0
                ):
                    if last_dropped is not None and max(v, last_dropped) / min(v, last_dropped) <= 1.10:
                        accepted = [v]
                        last_dropped = None
                        reset_count += 1
                        if out_reset_keys is not None:
                            out_reset_keys.add((tk_str, fdt_ts))
                    else:
                        drop_keys[(tk_str, fdt_ts)] = "unit_scale_seq"
                        last_dropped = v
                else:
                    accepted.append(v)
                    last_dropped = None
    if stats is not None:
        stats["unit_scale_resets"] = reset_count
    return drop_keys


def _drop_unit_scale_outliers(
    pit_is_events: pd.DataFrame | None,
    first_value_refs: dict[tuple[str, pd.Timestamp], float] | None = None,
    prior_reset_keys: set[tuple[str, pd.Timestamp]] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Drop ~1,000x or ~1,000,000x unit-scale glitches in filed events via causal forward pass."""
    if (
        pit_is_events is None
        or pit_is_events.empty
        or "shares_outstanding" not in pit_is_events.columns
        or "ticker" not in pit_is_events.columns
        or "filing_date" not in pit_is_events.columns
    ):
        empty = pit_is_events.copy() if pit_is_events is not None else pd.DataFrame()
        empty.attrs["unit_scale_pending_keys"] = set()
        empty.attrs["unit_scale_pending_dropped_events"] = 0
        empty.attrs["first_value_dropped_events"] = 0
        empty.attrs["ref_unit_scale_dropped_events"] = 0
        empty.attrs["unit_scale_resets"] = 0
        return empty, 0

    df = pit_is_events.copy()
    pe_col = df["period_end"] if "period_end" in df.columns else None
    stats: dict[str, int] = {"unit_scale_resets": 0}
    drop_map = _find_causal_unit_scale_drop_keys(
        df["ticker"],
        df["filing_date"],
        df["shares_outstanding"],
        period_ends_col=pe_col,
        first_value_refs=first_value_refs,
        stats=stats,
        prior_reset_keys=prior_reset_keys,
    )
    pending_keys = {k for k, kind in drop_map.items() if kind == "pending"}
    n_pending = len(pending_keys)
    n_first = sum(1 for kind in drop_map.values() if kind == "first_value")
    n_ref = sum(1 for kind in drop_map.values() if kind == "ref_unit_scale")
    n_resets = int(stats["unit_scale_resets"])

    if not drop_map:
        df.attrs["unit_scale_pending_keys"] = pending_keys
        df.attrs["unit_scale_pending_dropped_events"] = 0
        df.attrs["first_value_dropped_events"] = 0
        df.attrs["ref_unit_scale_dropped_events"] = 0
        df.attrs["unit_scale_resets"] = n_resets
        return df, 0

    tks = df["ticker"].astype(str).str.strip().str.upper().tolist()
    fdts = pd.to_datetime(df["filing_date"], errors="coerce").tolist()
    drop_mask = [
        (str(tk), pd.Timestamp(fdt)) in drop_map if pd.notna(fdt) else False
        for tk, fdt in zip(tks, fdts)
    ]
    cleaned = df.loc[~np.asarray(drop_mask, dtype=bool)].copy()
    cleaned.attrs["unit_scale_pending_keys"] = pending_keys
    cleaned.attrs["unit_scale_pending_dropped_events"] = n_pending
    cleaned.attrs["first_value_dropped_events"] = n_first
    cleaned.attrs["ref_unit_scale_dropped_events"] = n_ref
    cleaned.attrs["unit_scale_resets"] = n_resets
    return cleaned, len(drop_map)


def _select_spinoff_splits(
    splits_df: pd.DataFrame | None,
    pit_is_events: pd.DataFrame | None,
    tickers: pd.Index,
    edgar_by_cik: dict[str, pd.DataFrame] | None = None,
    lake_cik_by_ticker: dict[str, str] | None = None,
    sch_ok_ciks_by_ticker: dict[str, tuple[np.ndarray, list[str]]] | None = None,
    adr_tickers: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Identify P-prefix fractional spin-off price adjustments using EDGAR counts first, filed as fallback.

    Note: Comparing raw non-rejected class-matched EDGAR
    share counts (falling back to filed counts only when EDGAR has no before+after pair) around
    `execution_date` is split-basis alignment, not a trading-day decision look-ahead — the post-ex-date
    count only identifies whether Massive's backward-adjusted close reflects a spin-off price factor
    without an accompanying share-count change, so `close * shares == raw_close * raw_shares` holds.
    """
    empty_df = pd.DataFrame(columns=["ticker", "execution_date", "split_from", "split_to"])
    stats: dict[str, int] = {
        "spinoff_splits_selected": 0,
        "spinoff_splits_checked_edgar": 0,
        "spinoff_splits_rejected_edgar": 0,
        "spinoff_splits_checked_filed_fallback": 0,
    }
    if splits_df is None or splits_df.empty or "id" not in splits_df.columns:
        return empty_df, stats

    spl = splits_df.copy()
    spl["ticker"] = spl["ticker"].astype(str).str.strip().str.upper()
    spl = spl[spl["ticker"].isin(tickers)].copy()
    if spl.empty:
        return empty_df, stats

    id_str = spl["id"].fillna("").astype(str).str.strip().str.upper()
    spl = spl[id_str.str.startswith("P")].copy()
    if spl.empty:
        return empty_df, stats

    spl["execution_date"] = pd.to_datetime(spl["execution_date"], errors="coerce")
    spl["split_from"] = pd.to_numeric(spl["split_from"], errors="coerce")
    spl["split_to"] = pd.to_numeric(spl["split_to"], errors="coerce")
    spl = spl.dropna(subset=["ticker", "execution_date", "split_from", "split_to"])
    spl = spl[(spl["split_from"] > 0.0) & (spl["split_to"] > 0.0)].copy()
    if spl.empty:
        return empty_df, stats

    spl["ratio"] = spl["split_to"] / spl["split_from"]
    spl = spl[spl["ratio"] > 1.0].copy()
    if spl.empty:
        return empty_df, stats

    nearest_int = np.round(spl["ratio"].to_numpy(dtype=np.float64))
    not_near_int = np.abs(spl["ratio"].to_numpy(dtype=np.float64) - nearest_int) / np.maximum(nearest_int, 1.0) >= 0.01
    spl = spl.loc[not_near_int].copy()
    if spl.empty:
        return empty_df, stats

    # Cache class-matched raw EDGAR (eff_asof, shares_num) per (ticker, cik)
    adr_set = adr_tickers or set()
    lake_map = lake_cik_by_ticker or {}
    sch_map = sch_ok_ciks_by_ticker or {}
    edgar_series_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray] | None] = {}

    def _get_edgar_pair_series(tk_s: str, cik_s: str) -> tuple[np.ndarray, np.ndarray] | None:
        if not edgar_by_cik or not cik_s or tk_s in adr_set:
            return None
        ck = (tk_s, cik_s)
        if ck in edgar_series_cache:
            return edgar_series_cache[ck]
        c_df = edgar_by_cik.get(cik_s)
        if c_df is None or c_df.empty:
            edgar_series_cache[ck] = None
            return None
        matched = _match_edgar_class_rows(tk_s, c_df)
        if matched.empty:
            edgar_series_cache[ck] = None
            return None
        m = matched.copy()
        m["eff_asof"] = m["as_of_date_dt"].where(m["as_of_date_dt"].notna(), m["filing_date_dt"])
        m = m[m["eff_asof"].notna() & np.isfinite(m["shares_num"]) & (m["shares_num"] > 0.0)]
        if m.empty:
            edgar_series_cache[ck] = None
            return None
        m = m.sort_values(["eff_asof", "filing_date_dt"]).drop_duplicates(subset=["eff_asof"], keep="last")
        res = (
            m["eff_asof"].to_numpy(dtype="datetime64[ns]"),
            m["shares_num"].to_numpy(dtype=np.float64),
        )
        edgar_series_cache[ck] = res
        return res

    # Index filed share events per ticker by filing_date (fallback when EDGAR lacks a before+after pair)
    filed_by_tk: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if (
        pit_is_events is not None
        and not pit_is_events.empty
        and "ticker" in pit_is_events.columns
        and "filing_date" in pit_is_events.columns
        and "shares_outstanding" in pit_is_events.columns
    ):
        ev = pit_is_events[["ticker", "filing_date", "shares_outstanding"]].copy()
        ev["ticker"] = ev["ticker"].astype(str).str.strip().str.upper()
        ev["filing_date"] = pd.to_datetime(ev["filing_date"], errors="coerce")
        ev["shares_outstanding"] = pd.to_numeric(ev["shares_outstanding"], errors="coerce")
        ev = ev.dropna(subset=["ticker", "filing_date", "shares_outstanding"])
        ev = ev[ev["shares_outstanding"] > 0.0].sort_values(["ticker", "filing_date"]).drop_duplicates(
            subset=["ticker", "filing_date"], keep="last"
        )
        for tk, grp in ev.groupby("ticker", sort=False):
            filed_by_tk[str(tk)] = (
                grp["filing_date"].to_numpy(dtype="datetime64[ns]"),
                grp["shares_outstanding"].to_numpy(dtype=np.float64),
            )

    accepted_idx: list[int] = []
    for idx, row in spl.iterrows():
        tk = str(row["ticker"])
        ex_ns = np.datetime64(pd.Timestamp(row["execution_date"]).to_datetime64(), "ns")
        ratio = float(row["ratio"])

        # Step 1: compare raw non-rejected class-matched EDGAR counts around execution_date (S3)
        active_cik = lake_map.get(tk, "")
        sch_ent = sch_map.get(tk)
        if sch_ent is not None:
            q_dts_ns, q_ciks = sch_ent
            q_pos = int(np.searchsorted(q_dts_ns, ex_ns, side="right")) - 1
            if q_pos >= 0:
                active_cik = q_ciks[q_pos]
        edg_ent = _get_edgar_pair_series(tk, active_cik)
        if edg_ent is not None:
            e_asofs, e_shs = edg_ent
            e_pos = int(np.searchsorted(e_asofs, ex_ns, side="left"))
            if 0 < e_pos < len(e_asofs):
                stats["spinoff_splits_checked_edgar"] += 1
                before_val = float(e_shs[e_pos - 1])
                after_val = float(e_shs[e_pos])
                if abs(np.log(after_val / before_val)) < 0.5 * np.log(ratio):
                    accepted_idx.append(idx)
                else:
                    stats["spinoff_splits_rejected_edgar"] += 1
                continue

        # Step 2: fall back to filed counts only when EDGAR has no before+after pair
        entry = filed_by_tk.get(tk)
        if entry is None:
            accepted_idx.append(idx)
            continue
        fdts, shs = entry
        pos = int(np.searchsorted(fdts, ex_ns, side="left"))
        if pos == 0 or pos >= len(fdts):
            # One side has no filed event -> accept on ratio alone (S3)
            accepted_idx.append(idx)
            continue
        stats["spinoff_splits_checked_filed_fallback"] += 1
        before_val = float(shs[pos - 1])
        after_val = float(shs[pos])
        if abs(np.log(after_val / before_val)) < 0.5 * np.log(ratio):
            accepted_idx.append(idx)

    stats["spinoff_splits_selected"] = len(accepted_idx)
    if not accepted_idx:
        return empty_df, stats
    return spl.loc[accepted_idx, ["ticker", "execution_date", "split_from", "split_to"]].copy(), stats


def _resolve_edgar_table(
    edgar_pit_shares: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, tuple[np.ndarray, list[str]]]]:
    """Resolve per-accession S6 dei/cover preference and extract dated CIK->normalized company name events."""
    name_events_by_cik: dict[str, tuple[np.ndarray, list[str]]] = {}
    if edgar_pit_shares is None or edgar_pit_shares.empty:
        return {}, name_events_by_cik

    edf = edgar_pit_shares.copy()
    if "cik" not in edf.columns:
        return {}, name_events_by_cik
    edf["cik_norm"] = edf["cik"].map(_norm_cik_str)
    edf["filing_date_dt"] = (
        pd.to_datetime(edf["filing_date"], errors="coerce") if "filing_date" in edf.columns else pd.NaT
    )

    # Dated EDGAR company names from all rows (rejected or not, statutory / S11)
    if "company_name" in edf.columns:
        nm_df = pd.DataFrame(
            {
                "cik_norm": edf["cik_norm"],
                "fdt": edf["filing_date_dt"],
                "norm_nm": edf["company_name"].map(_normalize_company_name),
            }
        )
        nm_df = nm_df[(nm_df["cik_norm"] != "") & nm_df["fdt"].notna() & (nm_df["norm_nm"] != "")]
        if not nm_df.empty:
            nm_df = nm_df.sort_values(["cik_norm", "fdt"], kind="mergesort").drop_duplicates(
                subset=["cik_norm", "fdt"], keep="last"
            )
            for c_val, grp in nm_df.groupby("cik_norm", sort=False):
                name_events_by_cik[str(c_val)] = (
                    grp["fdt"].to_numpy(dtype="datetime64[ns]"),
                    grp["norm_nm"].tolist(),
                )

    if "rejected" in edf.columns:
        rej = edf["rejected"].fillna(False).astype(bool)
        edf = edf.loc[~rej].copy()
    if edf.empty:
        return {}, name_events_by_cik

    edf["as_of_date_dt"] = pd.to_datetime(edf["as_of_date"], errors="coerce") if "as_of_date" in edf.columns else pd.NaT
    edf["shares_num"] = pd.to_numeric(edf["shares_raw"], errors="coerce") if "shares_raw" in edf.columns else np.nan
    edf = edf[
        (edf["cik_norm"] != "")
        & edf["filing_date_dt"].notna()
        & np.isfinite(edf["shares_num"])
        & (edf["shares_num"] > 0.0)
    ].copy()
    if edf.empty:
        return {}, name_events_by_cik

    edf["source_norm"] = (
        edf["source"].fillna("cover").astype(str).str.strip().str.lower()
        if "source" in edf.columns
        else "cover"
    )
    edf["class_norm"] = (
        edf["class_label"].map(_normalize_edgar_class_label)
        if "class_label" in edf.columns
        else "common"
    )
    if "accession" in edf.columns:
        edf["accn_norm"] = edf["accession"].fillna("").astype(str).str.strip()
    else:
        edf["accn_norm"] = [f"row_{i}" for i in range(len(edf))]

    # Apply S6 per (cik_norm, accn_norm)
    resolved_rows: list[pd.DataFrame] = []
    for (cik_n, accn_n), grp in edf.groupby(["cik_norm", "accn_norm"], sort=False):
        if accn_n == "":
            resolved_rows.append(grp)
            continue
        dei_rows = grp[grp["source_norm"] == "xbrl_dei"]
        cov_rows = grp[grp["source_norm"] != "xbrl_dei"]
        cov_classes = sorted(set(cov_rows["class_norm"].tolist())) if not cov_rows.empty else []

        if len(dei_rows) == 1 and len(cov_classes) <= 1:
            picked = dei_rows.copy()
            if len(cov_classes) == 1 and cov_classes[0] != "common":
                picked["class_norm"] = cov_classes[0]
            resolved_rows.append(picked)
        elif not cov_rows.empty:
            resolved_rows.append(cov_rows)
        elif len(dei_rows) == 1:
            resolved_rows.append(dei_rows)
        # Multiple dei rows with no cover are ambiguous -> dropped

    if not resolved_rows:
        return {}, name_events_by_cik

    res_df = pd.concat(resolved_rows, ignore_index=True)
    by_cik: dict[str, pd.DataFrame] = {}
    for cik_n, grp in res_df.groupby("cik_norm", sort=False):
        if not grp.empty:
            by_cik[str(cik_n)] = grp.copy()
    return by_cik, name_events_by_cik


def _match_edgar_class_rows(ticker: str, cik_rows: pd.DataFrame) -> pd.DataFrame:
    """Apply multi-class dei filter and A-22 class matching for one ticker against one CIK's resolved rows."""
    if cik_rows.empty:
        return cik_rows
    if "source_norm" in cik_rows.columns:
        cov_only = cik_rows[cik_rows["source_norm"] != "xbrl_dei"]
        if len(set(cov_only["class_norm"].tolist())) >= 2:
            cik_rows = cik_rows[cik_rows["source_norm"] != "xbrl_dei"]
            if cik_rows.empty:
                return cik_rows

    m = re.search(r"\.([A-Z])$", ticker)
    if m:
        target = f"class_{m.group(1).lower()}"
        return cik_rows[cik_rows["class_norm"] == target]

    classes = set(cik_rows["class_norm"].tolist())
    if len(classes) == 1:
        return cik_rows
    has_a = "class_a" in classes
    has_common = "common" in classes
    if has_a and not has_common:
        return cik_rows[cik_rows["class_norm"] == "class_a"]
    if has_common and not has_a:
        return cik_rows[cik_rows["class_norm"] == "common"]
    # Neither Class A nor plain common, or ambiguous both -> undeterminable (A-22)
    return cik_rows.iloc[0:0]


def _build_edgar_daily_shares(
    edgar_by_cik: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    tickers: pd.Index,
    lake_cik_by_ticker: dict[str, str],
    sch_ok_ciks_by_ticker: dict[str, tuple[np.ndarray, list[str]]],
    fsf_arr: np.ndarray | None,
    adr_tickers: set[str],
    ord_splits_by_tk: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, str]]],
    dict[str, np.datetime64],
    tuple[np.ndarray, np.ndarray],
]:
    """Build daily ordinary-split-adjusted PIT EDGAR share counts, active metadata, and causal events (non-ADR).

    Applies ordinary-split factors at `eff_asof` ONLY (excluding spin-offs, statutory / R2.4 / S4);
    daily spin-off factors are applied by day `t` by the caller alongside R3 stale expiry.
    Evaluates the multi-class `dei` filter and A-22 class matching causally at each CIK filing date
    using only rows with `filing_date <= date`.
    """
    n_dates, n_tickers = len(dates), len(tickers)
    edgar_arr = np.full((n_dates, n_tickers), np.nan, dtype=np.float64)
    edgar_asof_ns = np.full((n_dates, n_tickers), _NAT_I64, dtype=np.int64)
    edgar_source_is_cover = np.zeros((n_dates, n_tickers), dtype=bool)
    dei_arr = np.full((n_dates, n_tickers), np.nan, dtype=np.float64)
    dei_asof_ns = np.full((n_dates, n_tickers), _NAT_I64, dtype=np.int64)
    edgar_events_by_ticker: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, str]]] = {}
    edgar_first_multiclass_fdt_by_cik: dict[str, np.datetime64] = {}
    if not edgar_by_cik or n_dates == 0 or n_tickers == 0:
        return (
            edgar_arr,
            edgar_asof_ns,
            edgar_source_is_cover,
            edgar_events_by_ticker,
            edgar_first_multiclass_fdt_by_cik,
            (dei_arr, dei_asof_ns),
        )

    # Precompute earliest filing_date on which each CIK reaches >= 2 distinct class_norm values (causal, R3.1 / S10)
    for c_key, c_rows in edgar_by_cik.items():
        if c_rows.empty or "class_norm" not in c_rows.columns:
            continue
        if c_rows["class_norm"].nunique() < 2:
            continue
        sorted_c = c_rows.sort_values("filing_date_dt", kind="mergesort")
        seen_cls: set[str] = set()
        for fdt_val, fgrp in sorted_c.groupby("filing_date_dt", sort=True):
            seen_cls.update(fgrp["class_norm"].tolist())
            if len(seen_cls) >= 2:
                edgar_first_multiclass_fdt_by_cik[c_key] = np.datetime64(pd.Timestamp(fdt_val).to_datetime64(), "ns")
                break

    dates_ns = dates.to_numpy(dtype="datetime64[ns]")

    for col_i, tk in enumerate(tickers):
        tk_str = str(tk)
        if tk_str in adr_tickers:
            continue

        lake_c = lake_cik_by_ticker.get(tk_str, "")
        sch_entry = sch_ok_ciks_by_ticker.get(tk_str)

        cand_ciks: set[str] = set()
        if lake_c and lake_c in edgar_by_cik:
            cand_ciks.add(lake_c)
        if sch_entry is not None:
            for rc in sch_entry[1]:
                if rc in edgar_by_cik:
                    cand_ciks.add(rc)
        if not cand_ciks:
            continue

        # Build causal active CIK index per trading day (R3.4 / S3)
        if sch_entry is None:
            active_ciks_per_day = None
            single_cik = lake_c
        else:
            q_dts_ns, q_ciks = sch_entry
            pos = np.searchsorted(q_dts_ns, dates_ns, side="right") - 1
            active_ciks_per_day = [q_ciks[p] if p >= 0 else lake_c for p in pos]
            unique_active = set(active_ciks_per_day) - {""}
            if not (unique_active & cand_ciks):
                continue
            single_cik = None

        ord_ent = ord_splits_by_tk.get(tk_str) if ord_splits_by_tk is not None else None

        # Precompute causal ordinary-split-adjusted EDGAR series, metadata, events, and dei series per relevant CIK
        series_by_cik: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        events_by_cik: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float, str]]] = {}
        dei_by_cik: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for c in cand_ciks:
            c_df = edgar_by_cik[c].copy()
            eff_asof = c_df["as_of_date_dt"].where(c_df["as_of_date_dt"].notna(), c_df["filing_date_dt"])
            c_df["eff_asof"] = eff_asof
            eff_asof_ns = eff_asof.to_numpy(dtype="datetime64[ns]")
            if ord_splits_by_tk is not None:
                if ord_ent is not None:
                    o_ex_ns, o_rs = ord_ent
                    f_vals = np.array(
                        [float(np.prod(o_rs[o_ex_ns > d])) if np.any(o_ex_ns > d) else 1.0 for d in eff_asof_ns],
                        dtype=np.float64,
                    )
                else:
                    f_vals = np.ones(len(c_df), dtype=np.float64)
            elif fsf_arr is not None:
                f_pos = np.clip(np.searchsorted(dates_ns, eff_asof_ns, side="left"), 0, n_dates - 1)
                f_vals = fsf_arr[f_pos, col_i]
                f_vals = np.where(np.isfinite(f_vals) & (f_vals > 0.0), f_vals, 1.0)
            else:
                f_vals = np.ones(len(c_df), dtype=np.float64)

            c_df["adj_shares"] = c_df["shares_num"].to_numpy(dtype=np.float64) * f_vals
            c_df["src_prio"] = np.where(c_df["source_norm"] == "xbrl_dei", 1, 0)
            c_df = c_df.sort_values(["filing_date_dt", "as_of_date_dt", "src_prio"]).reset_index(drop=True)

            # Independent xbrl_dei series for R6.3(b) / S11
            dei_sub = c_df[c_df["source_norm"] == "xbrl_dei"]
            if not dei_sub.empty:
                d_dedup = dei_sub.drop_duplicates(subset=["filing_date_dt"], keep="last")
                d_fdts_ns = d_dedup["filing_date_dt"].to_numpy(dtype="datetime64[ns]")
                d_vals = d_dedup["adj_shares"].to_numpy(dtype=np.float64)
                d_asofs_i64 = d_dedup["eff_asof"].to_numpy(dtype="datetime64[ns]").view("int64")
                dd_pos = np.searchsorted(d_fdts_ns, dates_ns, side="right") - 1
                dei_by_cik[c] = (
                    np.where(dd_pos >= 0, d_vals[np.maximum(dd_pos, 0)], np.nan),
                    np.where(dd_pos >= 0, d_asofs_i64[np.maximum(dd_pos, 0)], _NAT_I64),
                )

            all_classes = set(c_df["class_norm"].tolist())
            cik_events: list[tuple[pd.Timestamp, pd.Timestamp, float, str]] = []
            if len(all_classes) == 1:
                # Single class across all rows: prefix class set is invariant
                matched = _match_edgar_class_rows(tk_str, c_df)
                if matched.empty:
                    continue
                m_dedup = matched.drop_duplicates(subset=["filing_date_dt"], keep="last")
                ev_fdts_ns = m_dedup["filing_date_dt"].to_numpy(dtype="datetime64[ns]")
                ev_vals = m_dedup["adj_shares"].to_numpy(dtype=np.float64)
                ev_asofs_i64 = m_dedup["eff_asof"].to_numpy(dtype="datetime64[ns]").view("int64")
                ev_is_cov = (m_dedup["source_norm"].to_numpy() != "xbrl_dei")
                d_pos = np.searchsorted(ev_fdts_ns, dates_ns, side="right") - 1
                vec = np.where(d_pos >= 0, ev_vals[np.maximum(d_pos, 0)], np.nan)
                asof_vec = np.where(d_pos >= 0, ev_asofs_i64[np.maximum(d_pos, 0)], _NAT_I64)
                cov_vec = np.where(d_pos >= 0, ev_is_cov[np.maximum(d_pos, 0)], False)
                for fdt_v, asof_v, adj_v in zip(
                    m_dedup["filing_date_dt"].tolist(),
                    m_dedup["eff_asof"].tolist(),
                    ev_vals.tolist(),
                ):
                    cik_events.append((pd.Timestamp(fdt_v), pd.Timestamp(asof_v), float(adj_v), c))
            else:
                # Multi-class CIK: evaluate multi-class dei filter and A-22 matching causally at each filing date
                fdt_arr_ns = c_df["filing_date_dt"].to_numpy(dtype="datetime64[ns]")
                u_fdts_ns, first_idx = np.unique(fdt_arr_ns, return_index=True)
                end_indices = list(first_idx[1:]) + [len(c_df)]
                step_vals = np.full(len(u_fdts_ns), np.nan, dtype=np.float64)
                step_asofs = np.full(len(u_fdts_ns), _NAT_I64, dtype=np.int64)
                step_is_cov = np.zeros(len(u_fdts_ns), dtype=bool)
                prev_sig: tuple[pd.Timestamp, pd.Timestamp, float] | None = None
                had_valid = False
                for s_i, (u_fdt_ns, end_i) in enumerate(zip(u_fdts_ns, end_indices)):
                    matched = _match_edgar_class_rows(tk_str, c_df.iloc[:end_i])
                    fdt_ts = pd.Timestamp(u_fdt_ns)
                    if matched.empty:
                        if had_valid:
                            cik_events.append((fdt_ts, pd.NaT, np.nan, c))
                            had_valid = False
                            prev_sig = None
                        continue
                    last_r = matched.iloc[-1]
                    adj_v = float(last_r["adj_shares"])
                    asof_ts = pd.Timestamp(last_r["eff_asof"])
                    step_vals[s_i] = adj_v
                    step_asofs[s_i] = np.int64(np.datetime64(asof_ts.to_datetime64(), "ns").view("int64"))
                    step_is_cov[s_i] = str(last_r["source_norm"]) != "xbrl_dei"
                    row_sig = (pd.Timestamp(last_r["filing_date_dt"]), asof_ts, adj_v)
                    if row_sig != prev_sig:
                        cik_events.append((fdt_ts, asof_ts, adj_v, c))
                        prev_sig = row_sig
                        had_valid = True
                if not np.isfinite(step_vals).any():
                    continue
                d_pos = np.searchsorted(u_fdts_ns, dates_ns, side="right") - 1
                vec = np.where(d_pos >= 0, step_vals[np.maximum(d_pos, 0)], np.nan)
                asof_vec = np.where(d_pos >= 0, step_asofs[np.maximum(d_pos, 0)], _NAT_I64)
                cov_vec = np.where(d_pos >= 0, step_is_cov[np.maximum(d_pos, 0)], False)

            series_by_cik[c] = (vec, asof_vec, cov_vec)
            events_by_cik[c] = cik_events

        if single_cik is not None:
            d_ent = dei_by_cik.get(single_cik)
            if d_ent is not None:
                dei_arr[:, col_i] = d_ent[0]
                dei_asof_ns[:, col_i] = d_ent[1]
            s_ent = series_by_cik.get(single_cik)
            if s_ent is not None:
                edgar_arr[:, col_i] = s_ent[0]
                edgar_asof_ns[:, col_i] = s_ent[1]
                edgar_source_is_cover[:, col_i] = s_ent[2]
                edgar_events_by_ticker[tk_str] = events_by_cik.get(single_cik, [])
        else:
            assert active_ciks_per_day is not None and sch_entry is not None
            active_arr = np.asarray(active_ciks_per_day, dtype=object)
            if dei_by_cik:
                d_col = np.full(n_dates, np.nan, dtype=np.float64)
                d_asof_col = np.full(n_dates, _NAT_I64, dtype=np.int64)
                for c, (dv, da) in dei_by_cik.items():
                    c_mask = active_arr == c
                    if np.any(c_mask):
                        d_col[c_mask] = dv[c_mask]
                        d_asof_col[c_mask] = da[c_mask]
                dei_arr[:, col_i] = d_col
                dei_asof_ns[:, col_i] = d_asof_col

            if not series_by_cik:
                continue
            col_vec = np.full(n_dates, np.nan, dtype=np.float64)
            col_asof = np.full(n_dates, _NAT_I64, dtype=np.int64)
            col_cov = np.zeros(n_dates, dtype=bool)
            for c, (vec, asof_v, cov_v) in series_by_cik.items():
                c_mask = active_arr == c
                if np.any(c_mask):
                    col_vec[c_mask] = vec[c_mask]
                    col_asof[c_mask] = asof_v[c_mask]
                    col_cov[c_mask] = cov_v[c_mask]
            edgar_arr[:, col_i] = col_vec
            edgar_asof_ns[:, col_i] = col_asof
            edgar_source_is_cover[:, col_i] = col_cov

            # Assemble causal per-ticker EDGAR events across active CIK transitions
            q_dts_ns, q_ciks = sch_entry

            def _active_cik_at(dt_ns: np.datetime64) -> str:
                p = int(np.searchsorted(q_dts_ns, dt_ns, side="right")) - 1
                return q_ciks[p] if p >= 0 else lake_c

            tk_evs: list[tuple[pd.Timestamp, pd.Timestamp, float, str]] = []
            for c, evs in events_by_cik.items():
                for fdt_v, asof_v, adj_v, cik_v in evs:
                    if _active_cik_at(np.datetime64(fdt_v.to_datetime64(), "ns")) == c:
                        tk_evs.append((fdt_v, asof_v, adj_v, cik_v))
            prev_c = lake_c
            for q_dt_ns, q_c in zip(q_dts_ns, q_ciks):
                if q_c != prev_c:
                    q_ts = pd.Timestamp(q_dt_ns)
                    c_evs = events_by_cik.get(q_c, [])
                    latest_ev = None
                    for ev in c_evs:
                        if ev[0] <= q_ts:
                            latest_ev = ev
                        else:
                            break
                    if latest_ev is not None:
                        tk_evs.append((q_ts, latest_ev[1], latest_ev[2], q_c))
                    else:
                        tk_evs.append((q_ts, pd.NaT, np.nan, q_c))
                    prev_c = q_c
            if tk_evs:
                tk_evs.sort(key=lambda x: x[0])
                dedup_evs: dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp, float, str]] = {}
                for ev in tk_evs:
                    dedup_evs[ev[0]] = ev
                edgar_events_by_ticker[tk_str] = [dedup_evs[k] for k in sorted(dedup_evs.keys())]

    return (
        edgar_arr,
        edgar_asof_ns,
        edgar_source_is_cover,
        edgar_events_by_ticker,
        edgar_first_multiclass_fdt_by_cik,
        (dei_arr, dei_asof_ns),
    )


def compute_pit_market_cap_and_shares(
    close: pd.DataFrame,
    pit_is_events: pd.DataFrame,
    ratios_df: pd.DataFrame | None = None,
    tickers_df: pd.DataFrame | None = None,
    forward_split_factors: pd.DataFrame | None = None,
    raw_close: pd.DataFrame | None = None,
    dollar_volume: pd.DataFrame | None = None,
    share_class_history: pd.DataFrame | None = None,
    edgar_pit_shares: pd.DataFrame | None = None,
    splits_df: pd.DataFrame | None = None,
    a23_pair_window_days: int = 45,
    lower_bound_k: float = 0.25,
    domestic_unit_ref_max_age_days: int = 180,
    edgar_max_age_days: int = 540,
    a23_median_window_pairs: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily point-in-time shares outstanding and market cap (USD) across all tickers.

    Strict causal source waterfall per stock-day:
    1. `edgar` (code 5): latest non-rejected `edgar_pit_shares` row with `filing_date <= date`
       for the ticker's class (A-22, S6, causal multi-class dei filter and class matching using
       filings with `filing_date <= date`), non-ADR only, expiring after `edgar_max_age_days`
       (default 540, A-27) from `as_of_date`, multiplied by ordinary-split factor at `as_of_date`
       and spin-off factor by day `t`.
       Cross-checked against `filed` per causal A-23: multi-class issuers are skipped causally; otherwise
       EDGAR is excluded on day `t` only when the last-8-pair median ratio (`filed_ord / edgar_ord`)
       lies outside `[0.67, 1.5]` AND the most recently paired filed count passes both cap bounds
       and agrees within `[0.67, 1.5]` with pre-rescaling `share_class` or an independent `xbrl_dei`
       count (when active EDGAR came from `cover`). Disagreements on other overlap days keep `edgar`
       first (`edgar_filed_disagree_cells`).
    2. `filed` (code 1): PIT shares from SEC income statements (`filing_date` ffill only, no
       pre-filing backfill), multiplied by ordinary-split factor at `filing_date` and spin-off
       factor by day `t` (EDGAR-first spin-off selection, filed fallback), with causal unit-scale
       checks settled against bound-passing dated references (or 2-consecutive-dropped 10% reset
       sequence rules where no reference exists), raw-pass pending restoration when confirmed by
       a bound-passing reference, dated-name CIK-change check, and domestic ~1e3/~1e6 unit
       rescaling against fresh (<= `domestic_unit_ref_max_age_days`, default 180 / A-26)
       bound-passing EDGAR references (ADRs keep today's anchor).
    3. `share_class` (code 2): latest valid dated Massive `share_class_shares_outstanding`
       with `queried_date <= date`, split-adjusted on `queried_date`, with domestic ~1e3/~1e6
       rescaling against fresh bound-passing `filed` else `edgar` (ADRs keep today's anchor).
       Rejected vs `weighted` (100x) only for `queried_date >= 2022-01-01`.
    4. `weighted` (code 3): latest valid dated Massive `weighted_shares_outstanding` with
       `queried_date >= 2022-01-01` and `queried_date <= date`, split-adjusted on
       `queried_date`, with domestic ~1e3/~1e6 rescaling against fresh bound-passing `filed`
       else `edgar`. Never used before 2022-01-01.
    5. `proxy` (code 4): strictly causal per-stock-day ADV-to-MCap fallback (`ADV_63d * med_mult`
       clipped to `[1e6, 5e11]`, `med_mult` forward-filled only and defaulting to `140.0`
       before the first valid daily median), leaving `pit_shares` as `NaN` and flagging
       `mcap_is_proxied`.

    Per-day guards: share sources giving `close * shares > 5,000 * ADV63_mean` or
    `close * shares < lower_bound_k * min(ADV63_mean, ADV63_median)` (provisional default
    `lower_bound_k = 0.25`, A-29; inactive where `ADV63` is undefined; never applied to `proxy`)
    fall through to the next source; non-`REAL_HIGH_PRICE_TICKERS` days with `raw_close > $10,000`
    skip all share sources and fall through to `proxy`.
    """
    tickers = close.columns
    dates = close.index
    n_dates, n_tickers = len(dates), len(tickers)
    dates_ns = dates.to_numpy(dtype="datetime64[ns]") if n_dates > 0 else np.array([], dtype="datetime64[ns]")
    dates_ns_i64 = dates_ns.view("int64") if n_dates > 0 else np.array([], dtype=np.int64)
    col_map = {str(t): idx for idx, t in enumerate(tickers)}
    lb_k = float(lower_bound_k)

    # Precompute causal close & rolling 63-day dollar volume (mean + median) once for all rules
    close_f64 = close.to_numpy(dtype=np.float64, copy=False)
    valid_close = np.isfinite(close_f64) & (close_f64 > 0.0)
    close_ffill_arr = (
        close.where(close > 0.0).ffill().to_numpy(dtype=np.float64, copy=False)
        if n_dates > 0 and n_tickers > 0
        else np.full((n_dates, n_tickers), np.nan, dtype=np.float64)
    )
    adv63_all: pd.DataFrame | None = None
    adv63_arr: np.ndarray | None = None
    adv63_med_arr: np.ndarray | None = None
    lb_adv63_arr: np.ndarray | None = None
    has_adv63: np.ndarray | None = None
    has_lb_adv63: np.ndarray | None = None
    if dollar_volume is not None and not dollar_volume.empty and n_dates > 0 and n_tickers > 0:
        dv_full = dollar_volume.reindex(index=dates, columns=tickers).astype(np.float64)
        adv63_all = dv_full.rolling(63, min_periods=15).mean()
        adv63_med = dv_full.rolling(63, min_periods=15).median()
        adv63_arr = adv63_all.to_numpy(dtype=np.float64, copy=False)
        adv63_med_arr = adv63_med.to_numpy(dtype=np.float64, copy=False)
        lb_adv63_arr = np.minimum(adv63_arr, adv63_med_arr)
        has_adv63 = np.isfinite(adv63_arr) & (adv63_arr > 0.0)
        has_lb_adv63 = np.isfinite(lb_adv63_arr) & (lb_adv63_arr > 0.0)
        del dv_full, adv63_med

    # Reference current split-adjusted ADS/share anchor per ticker (ADR normalization only; statutory item 3)
    anchor_shares = pd.Series(np.nan, index=tickers, dtype=np.float64)
    adr_tickers: set[str] = set()
    lake_cik_by_ticker: dict[str, str] = {}
    lake_name_by_ticker: dict[str, str] = {}
    tickers_name_by_cik: dict[str, str] = {}

    if ratios_df is not None and not ratios_df.empty:
        r = ratios_df.copy()
        r["ticker"] = r["ticker"].astype(str).str.strip().str.upper()
        r = r.drop_duplicates("ticker", keep="last").set_index("ticker")
        mcap = _num_col(r, "market_cap")
        px = _num_col(r, "price")
        implied = (mcap / px).where((mcap > 0) & (px > 0))
        anchor_shares = anchor_shares.combine_first(implied.reindex(tickers))

    if tickers_df is not None and not tickers_df.empty:
        tdf = tickers_df.copy()
        tdf["ticker"] = tdf["ticker"].astype(str).str.strip().str.upper()
        if "cik" in tdf.columns and "name" in tdf.columns:
            for c_val, nm_val in zip(tdf["cik"].tolist(), tdf["name"].tolist()):
                c_norm = _norm_cik_str(c_val)
                if c_norm and c_norm not in tickers_name_by_cik:
                    nm_norm = _normalize_company_name(nm_val)
                    if nm_norm:
                        tickers_name_by_cik[c_norm] = nm_norm
        tdf = tdf.drop_duplicates("ticker", keep="last").set_index("ticker")
        if "type" in tdf.columns:
            adr_tickers = set(
                tdf.index[tdf["type"].fillna("").astype(str).str.upper().str.startswith("ADR")]
            )
        if "cik" in tdf.columns:
            for tk_k, c_val in tdf["cik"].items():
                c_norm = _norm_cik_str(c_val)
                if c_norm:
                    lake_cik_by_ticker[str(tk_k)] = c_norm
        if "name" in tdf.columns:
            for tk_k, nm_val in tdf["name"].items():
                nm_norm = _normalize_company_name(nm_val)
                if nm_norm:
                    lake_name_by_ticker[str(tk_k)] = nm_norm
        for col in ("weighted_shares_outstanding", "share_class_shares_outstanding"):
            if col in tdf.columns:
                sh = _num_col(tdf, col)
                anchor_shares = anchor_shares.combine_first(sh.where(sh > 0).reindex(tickers))
        if "detail_market_cap" in tdf.columns:
            last_px = close.ffill().iloc[-1] if n_dates > 0 else pd.Series(np.nan, index=tickers)
            det_mc = _num_col(tdf, "detail_market_cap").reindex(tickers)
            imp2 = (det_mc / last_px).where((det_mc > 0) & (last_px > 0))
            anchor_shares = anchor_shares.combine_first(imp2)

    tickers_per_cik: dict[str, int] = {}
    for c_norm in lake_cik_by_ticker.values():
        tickers_per_cik[c_norm] = tickers_per_cik.get(c_norm, 0) + 1

    # Pre-align forward_split_factors once (used by share_class, weighted, and fallback ord_factor when splits_df omitted)
    fsf_arr: np.ndarray | None = None
    if forward_split_factors is not None and not forward_split_factors.empty and n_dates > 0 and n_tickers > 0:
        fsf_aligned = forward_split_factors.reindex(index=dates, columns=tickers).fillna(1.0)
        fsf_arr = fsf_aligned.to_numpy(dtype=np.float64, copy=False)

    # Resolve EDGAR table early (per-accession S6 + dated company names)
    edgar_by_cik, edgar_name_events_by_cik = (
        _resolve_edgar_table(edgar_pit_shares)
        if (edgar_pit_shares is not None and not edgar_pit_shares.empty)
        else ({}, {})
    )

    # Parse share_class_history (before spin-off selection & EDGAR build so active CIKs and share_class refs are ready)
    share_class_history_rows = 0
    share_class_rejected_rows = 0
    share_class_unit_normalized_tickers = 0
    weighted_unit_normalized_tickers = 0
    cik_differ_rows = 0
    cik_differ_filed_skipped_cells = 0
    cik_same_company_kept_cells = 0

    sc_daily = pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=np.float32)
    w_daily = pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=np.float32)
    sch_ok_ciks_by_ticker: dict[str, tuple[np.ndarray, list[str]]] = {}
    sc_events_by_ticker: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sch_filtered: pd.DataFrame | None = None

    if share_class_history is not None and not share_class_history.empty and n_dates > 0 and n_tickers > 0:
        share_class_history_rows = int(len(share_class_history))
        sch = share_class_history.copy()
        sch["ticker"] = sch["queried_ticker"].astype(str).str.strip().str.upper()
        sch["queried_date"] = pd.to_datetime(sch["queried_date"], errors="coerce")
        sch = sch.dropna(subset=["ticker", "queried_date"])
        # Keep only tickers in panel and rows dated on or before panel end (strict causality)
        sch = sch[sch["ticker"].isin(tickers) & (sch["queried_date"] <= dates[-1])].copy()

        if "status" in sch.columns:
            st_lower = sch["status"].fillna("").astype(str).str.strip().str.lower()
            sch = sch[~st_lower.isin({"not_found", "error"})].copy()

        if not sch.empty:
            sch_filtered = sch
            # Build causal returned_cik map from status == "ok" rows for EDGAR lookup (R3.4 / S3)
            if "returned_cik" in sch.columns:
                ok_mask = (
                    sch["status"].fillna("").astype(str).str.strip().str.lower() == "ok"
                    if "status" in sch.columns
                    else pd.Series(True, index=sch.index)
                )
                ok_sub = sch.loc[ok_mask, ["ticker", "queried_date", "returned_cik"]].copy()
                ok_sub["ret_cik_norm"] = ok_sub["returned_cik"].map(_norm_cik_str)
                ok_sub = ok_sub[ok_sub["ret_cik_norm"] != ""].sort_values(
                    ["ticker", "queried_date"]
                ).drop_duplicates(subset=["ticker", "queried_date"], keep="last")
                for tk_k, grp in ok_sub.groupby("ticker", sort=False):
                    sch_ok_ciks_by_ticker[str(tk_k)] = (
                        grp["queried_date"].to_numpy(dtype="datetime64[ns]"),
                        grp["ret_cik_norm"].tolist(),
                    )

            sc_raw = _num_col(sch, "share_class_shares_outstanding")
            w_raw = _num_col(sch, "weighted_shares_outstanding")
            sc_raw = sc_raw.where(np.isfinite(sc_raw) & (sc_raw > 0.0))
            w_raw = w_raw.where(np.isfinite(w_raw) & (w_raw > 0.0))

            # Cause 1 & 1b: 100x sc/w rejection and weighted source apply ONLY from 2022-01-01
            is_post_2022 = sch["queried_date"] >= _WEIGHTED_START_DATE
            both_pos_post22 = is_post_2022 & sc_raw.notna() & w_raw.notna()
            if both_pos_post22.any():
                ratio = sc_raw[both_pos_post22] / w_raw[both_pos_post22]
                rejected = (ratio > 100.0) | (ratio < 0.01)
                share_class_rejected_rows = int(rejected.sum())
                if share_class_rejected_rows > 0:
                    sc_raw.loc[rejected[rejected].index] = np.nan

            # Pre-2022 weighted rows are never used
            w_raw = w_raw.where(is_post_2022)

            # Multiply raw Massive counts by forward_split_factors on queried_date
            factors = np.ones(len(sch), dtype=np.float64)
            if fsf_arr is not None:
                q_dts_ns = sch["queried_date"].to_numpy(dtype="datetime64[ns]")
                q_tks = sch["ticker"].tolist()
                row_positions = np.searchsorted(dates_ns, q_dts_ns, side="left")
                row_positions = np.clip(row_positions, 0, n_dates - 1)
                for i, (r_pos, tk) in enumerate(zip(row_positions, q_tks)):
                    c_pos = col_map.get(tk)
                    if c_pos is not None:
                        f_val = fsf_arr[r_pos, c_pos]
                        if np.isfinite(f_val) and f_val > 0.0:
                            factors[i] = f_val

            sch["sc_adj"] = sc_raw.to_numpy(dtype=np.float64) * factors
            sch["w_adj"] = w_raw.to_numpy(dtype=np.float64) * factors

            sc_events = sch[np.isfinite(sch["sc_adj"]) & (sch["sc_adj"] > 0.0)][
                ["ticker", "queried_date", "sc_adj"]
            ]
            if not sc_events.empty:
                sc_dedup = sc_events.sort_values(["ticker", "queried_date"]).drop_duplicates(
                    subset=["ticker", "queried_date"], keep="last"
                )
                for tk_k, grp in sc_dedup.groupby("ticker", sort=False):
                    sc_events_by_ticker[str(tk_k)] = (
                        grp["queried_date"].to_numpy(dtype="datetime64[ns]"),
                        grp["sc_adj"].to_numpy(dtype=np.float64),
                    )
                sc_daily = align_events_to_daily(
                    sc_events,
                    date_col="queried_date",
                    value_col="sc_adj",
                    trading_dates=dates,
                    tickers=tickers,
                )

            w_events = sch[np.isfinite(sch["w_adj"]) & (sch["w_adj"] > 0.0)][
                ["ticker", "queried_date", "w_adj"]
            ]
            if not w_events.empty:
                w_daily = align_events_to_daily(
                    w_events,
                    date_col="queried_date",
                    value_col="w_adj",
                    trading_dates=dates,
                    tickers=tickers,
                )

    # Separate spin-offs (EDGAR-first selection, filed fallback; R2.1 / S3) from ordinary splits (R2.2 / S4)
    spinoff_rows = pd.DataFrame(columns=["ticker", "execution_date", "split_from", "split_to"])
    spinoff_sel_stats: dict[str, int] = {
        "spinoff_splits_selected": 0,
        "spinoff_splits_checked_edgar": 0,
        "spinoff_splits_rejected_edgar": 0,
        "spinoff_splits_checked_filed_fallback": 0,
    }
    has_splits_df = splits_df is not None and not splits_df.empty and n_dates > 0 and n_tickers > 0
    ord_splits_by_tk: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    spinoff_by_tk: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fsf_spinoff_df: pd.DataFrame | None = None
    fsf_spinoff_arr: np.ndarray | None = None

    if has_splits_df:
        splits_work = splits_df.reset_index(drop=True)
        spinoff_rows, spinoff_sel_stats = _select_spinoff_splits(
            splits_work,
            pit_is_events,
            tickers,
            edgar_by_cik=edgar_by_cik,
            lake_cik_by_ticker=lake_cik_by_ticker,
            sch_ok_ciks_by_ticker=sch_ok_ciks_by_ticker,
            adr_tickers=adr_tickers,
        )
        ordinary_splits_df = splits_work.drop(index=spinoff_rows.index) if not spinoff_rows.empty else splits_work
        ord_splits_by_tk = {}
        if not ordinary_splits_df.empty:
            ospl = ordinary_splits_df.copy()
            ospl["ticker"] = ospl["ticker"].astype(str).str.strip().str.upper()
            ospl = ospl[ospl["ticker"].isin(tickers)].copy()
            ospl["execution_date"] = pd.to_datetime(ospl["execution_date"], errors="coerce")
            ospl["split_from"] = pd.to_numeric(ospl["split_from"], errors="coerce")
            ospl["split_to"] = pd.to_numeric(ospl["split_to"], errors="coerce")
            ospl = ospl.dropna(subset=["ticker", "execution_date", "split_from", "split_to"])
            ospl = ospl[(ospl["split_from"] > 0.0) & (ospl["split_to"] > 0.0)].copy()
            if not ospl.empty:
                ospl["ratio"] = ospl["split_to"] / ospl["split_from"]
                for tk_o, grp_o in ospl.groupby("ticker", sort=False):
                    ord_splits_by_tk[str(tk_o)] = (
                        grp_o["execution_date"].to_numpy(dtype="datetime64[ns]"),
                        grp_o["ratio"].to_numpy(dtype=np.float64),
                    )
        if not spinoff_rows.empty:
            fsf_spinoff_df = compute_forward_split_factors(dates, tickers, spinoff_rows)
            fsf_spinoff_arr = fsf_spinoff_df.to_numpy(dtype=np.float64, copy=False)
            sp_tmp = spinoff_rows.copy()
            sp_tmp["ratio"] = sp_tmp["split_to"].to_numpy(dtype=np.float64) / sp_tmp["split_from"].to_numpy(dtype=np.float64)
            for tk_s, grp_s in sp_tmp.groupby("ticker", sort=False):
                spinoff_by_tk[str(tk_s)] = (
                    pd.to_datetime(grp_s["execution_date"]).to_numpy(dtype="datetime64[ns]"),
                    grp_s["ratio"].to_numpy(dtype=np.float64),
                )

    def _ord_factor(tk_s: str, dt_ns: np.datetime64) -> float:
        if ord_splits_by_tk is not None:
            ent_o = ord_splits_by_tk.get(tk_s)
            if ent_o is None:
                return 1.0
            o_ex_ns, o_rs = ent_o
            m_o = o_ex_ns > dt_ns
            return float(np.prod(o_rs[m_o])) if np.any(m_o) else 1.0
        if fsf_arr is not None and n_dates > 0:
            c_pos = col_map.get(tk_s)
            if c_pos is not None:
                pos_f = int(np.clip(np.searchsorted(dates_ns, dt_ns, side="left"), 0, n_dates - 1))
                f_val = float(fsf_arr[pos_f, c_pos])
                if np.isfinite(f_val) and f_val > 0.0:
                    return f_val
        return 1.0

    def _spinoff_factor(tk_s: str, dt_ns: np.datetime64) -> float:
        ent_s = spinoff_by_tk.get(tk_s)
        if ent_s is None:
            return 1.0
        s_ex_ns, s_rs = ent_s
        m_s = s_ex_ns > dt_ns
        return float(np.prod(s_rs[m_s])) if np.any(m_s) else 1.0

    # Build ordinary-split-adjusted EDGAR daily shares, metadata, causal events, and independent dei series (R2.4, R3.1)
    (
        edgar_arr_ord,
        edgar_asof_ns,
        edgar_source_is_cover,
        edgar_events_by_ticker,
        edgar_first_multiclass_fdt_by_cik,
        (dei_arr_ord, dei_asof_ns),
    ) = _build_edgar_daily_shares(
        edgar_by_cik=edgar_by_cik,
        dates=dates,
        tickers=tickers,
        lake_cik_by_ticker=lake_cik_by_ticker,
        sch_ok_ciks_by_ticker=sch_ok_ciks_by_ticker,
        fsf_arr=fsf_arr,
        adr_tickers=adr_tickers,
        ord_splits_by_tk=ord_splits_by_tk,
    )

    # R3: Stale EDGAR expiry (> edgar_max_age_days after as_of_date, default 540 / A-27)
    edgar_max_age_ns = np.int64(int(edgar_max_age_days)) * _DAY_NS
    edgar_expired_cells = 0
    edgar_expired_cells_traded = 0
    edgar_expired_cells_by_year: dict[str, int] = {}
    edgar_expired_cells_traded_by_year: dict[str, int] = {}
    if n_dates > 0 and n_tickers > 0:
        has_edg_ord = np.isfinite(edgar_arr_ord) & (edgar_arr_ord > 0.0) & (edgar_asof_ns != _NAT_I64)
        edg_age_ns = np.where(has_edg_ord, dates_ns_i64[:, None] - edgar_asof_ns, np.int64(0))
        expired_mask = has_edg_ord & (edg_age_ns > edgar_max_age_ns)
        edgar_expired_cells = int(expired_mask.sum())
        edgar_expired_cells_traded = int((expired_mask & valid_close).sum())
        yr_arr = dates.year.to_numpy(dtype=np.int32)
        for yr in sorted(set(yr_arr.tolist())):
            yr_m = yr_arr == yr
            edgar_expired_cells_by_year[str(yr)] = int(expired_mask[yr_m].sum())
            edgar_expired_cells_traded_by_year[str(yr)] = int((expired_mask[yr_m] & valid_close[yr_m]).sum())
        if edgar_expired_cells > 0:
            edgar_arr_ord[expired_mask] = np.nan
            edgar_asof_ns[expired_mask] = _NAT_I64
            edgar_source_is_cover[expired_mask] = False

        # Apply same expiry to independent xbrl_dei series (R6.3 / S11)
        has_dei_ord = np.isfinite(dei_arr_ord) & (dei_arr_ord > 0.0) & (dei_asof_ns != _NAT_I64)
        dei_age_ns = np.where(has_dei_ord, dates_ns_i64[:, None] - dei_asof_ns, np.int64(0))
        dei_expired = has_dei_ord & (dei_age_ns > edgar_max_age_ns)
        if np.any(dei_expired):
            dei_arr_ord[dei_expired] = np.nan
            dei_asof_ns[dei_expired] = _NAT_I64

    # R2.4: Apply spin-off factor by day t to daily EDGAR (and independent dei) after R3 expiry
    edgar_spinoff_adjusted_tickers = 0
    edgar_spinoff_adjusted_cells = 0
    edgar_spinoff_adjusted_cells_traded = 0
    if fsf_spinoff_arr is not None:
        edg_sp_mask = np.isfinite(edgar_arr_ord) & (edgar_arr_ord > 0.0) & (np.abs(fsf_spinoff_arr - 1.0) > 1e-9)
        edgar_spinoff_adjusted_tickers = int(edg_sp_mask.any(axis=0).sum())
        edgar_spinoff_adjusted_cells = int(edg_sp_mask.sum())
        edgar_spinoff_adjusted_cells_traded = int((edg_sp_mask & valid_close).sum())
        edgar_arr_pre_a23 = edgar_arr_ord * fsf_spinoff_arr
        dei_arr = dei_arr_ord * fsf_spinoff_arr
    else:
        edgar_arr_pre_a23 = edgar_arr_ord.copy()
        dei_arr = dei_arr_ord.copy()

    # Massive filed shares are already on the ordinary-split-adjusted basis used by close.
    filed_ordinary_split_adjusted_events = 0
    filed_ordinary_split_adjusted_tickers = 0
    pit_is_work = pit_is_events.copy() if (pit_is_events is not None and not pit_is_events.empty) else pit_is_events

    # Raw-pass unit-scale attrs from build_pit_income_statement_events
    raw_is_dropped = int(pit_is_events.attrs.get("raw_unit_scale_dropped_events", 0)) if pit_is_events is not None else 0
    raw_is_pending_dropped = (
        int(pit_is_events.attrs.get("raw_unit_scale_pending_dropped_events", 0)) if pit_is_events is not None else 0
    )
    raw_is_resets = int(pit_is_events.attrs.get("raw_unit_scale_resets", 0)) if pit_is_events is not None else 0
    raw_pending_keys: set[tuple[str, pd.Timestamp]] = (
        set(pit_is_events.attrs.get("raw_unit_scale_pending_keys", set())) if pit_is_events is not None else set()
    )
    raw_pending_values: dict[tuple[str, pd.Timestamp], float] = (
        dict(pit_is_events.attrs.get("raw_unit_scale_pending_values", {})) if pit_is_events is not None else {}
    )
    raw_dropped_keys: set[tuple[str, pd.Timestamp]] = (
        set(pit_is_events.attrs.get("raw_unit_scale_dropped_values", raw_pending_keys))
        if pit_is_events is not None
        else set()
    )
    raw_dropped_values: dict[tuple[str, pd.Timestamp], float] = (
        dict(pit_is_events.attrs.get("raw_unit_scale_dropped_values", raw_pending_values))
        if pit_is_events is not None
        else {}
    )
    raw_reset_keys: set[tuple[str, pd.Timestamp]] = (
        set(pit_is_events.attrs.get("raw_unit_scale_reset_keys", set())) if pit_is_events is not None else set()
    )

    # R5.1: Build bound-passing value_refs for filed events and all raw-pass drops (S8)
    value_refs: dict[tuple[str, pd.Timestamp], float] = {}
    first_value_ref_skipped_bounds = 0
    if (edgar_events_by_ticker or sc_events_by_ticker) and (
        (
            pit_is_work is not None
            and not pit_is_work.empty
            and "ticker" in pit_is_work.columns
            and "filing_date" in pit_is_work.columns
            and "shares_outstanding" in pit_is_work.columns
        )
        or raw_dropped_keys
    ):
        edg_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for tk_k, evs in edgar_events_by_ticker.items():
            if evs:
                edg_lookup[tk_k] = (
                    np.array([np.datetime64(e[0].to_datetime64(), "ns") for e in evs], dtype="datetime64[ns]"),
                    np.array(
                        [
                            np.int64(np.datetime64(e[1].to_datetime64(), "ns").view("int64"))
                            if pd.notna(e[1])
                            else _NAT_I64
                            for e in evs
                        ],
                        dtype=np.int64,
                    ),
                    np.array([e[2] for e in evs], dtype=np.float64),
                )

        candidate_keys: list[tuple[str, pd.Timestamp]] = []
        seen_keys: set[tuple[str, pd.Timestamp]] = set()
        if (
            pit_is_work is not None
            and not pit_is_work.empty
            and "ticker" in pit_is_work.columns
            and "filing_date" in pit_is_work.columns
            and "shares_outstanding" in pit_is_work.columns
        ):
            is_tks = pit_is_work["ticker"].astype(str).str.strip().str.upper()
            is_fdts = pd.to_datetime(pit_is_work["filing_date"], errors="coerce")
            is_shs = pd.to_numeric(pit_is_work["shares_outstanding"], errors="coerce")
            valid_is = is_fdts.notna() & np.isfinite(is_shs) & (is_shs > 0.0)
            for tk_k, fdt_v in zip(is_tks[valid_is].tolist(), is_fdts[valid_is].tolist()):
                key = (tk_k, pd.Timestamp(fdt_v))
                if key not in seen_keys:
                    seen_keys.add(key)
                    candidate_keys.append(key)
        for tk_k, fdt_ts in sorted(raw_dropped_keys):
            key = (str(tk_k), pd.Timestamp(fdt_ts))
            if key not in seen_keys:
                seen_keys.add(key)
                candidate_keys.append(key)

        for tk_k, fdt_ts in candidate_keys:
            fdt_ns = np.datetime64(fdt_ts.to_datetime64(), "ns")
            fdt_i64 = np.int64(fdt_ns.view("int64"))
            c_idx = col_map.get(tk_k)
            if c_idx is not None and n_dates > 0:
                d_pos = int(np.searchsorted(dates_ns, fdt_ns, side="right")) - 1
            else:
                d_pos = -1
            if d_pos >= 0 and c_idx is not None:
                c_val = float(close_ffill_arr[d_pos, c_idx])
                a_mean = float(adv63_arr[d_pos, c_idx]) if adv63_arr is not None else np.nan
                a_lb = float(lb_adv63_arr[d_pos, c_idx]) if lb_adv63_arr is not None else np.nan
            else:
                c_val = np.nan
                a_mean = np.nan
                a_lb = np.nan
            sp_fdt = _spinoff_factor(tk_k, fdt_ns)

            ref_val = np.nan
            e_ent = edg_lookup.get(tk_k)
            if e_ent is not None:
                e_fdts_ns, e_asofs_i64, e_vals = e_ent
                pos = int(np.searchsorted(e_fdts_ns, fdt_ns, side="right")) - 1
                if pos >= 0 and np.isfinite(e_vals[pos]) and e_vals[pos] > 0.0 and e_asofs_i64[pos] != _NAT_I64:
                    if (fdt_i64 - e_asofs_i64[pos]) <= edgar_max_age_ns:
                        cand_e = float(e_vals[pos])
                        if _passes_cap_bounds_scalar(cand_e * sp_fdt, c_val, a_mean, a_lb, lb_k):
                            ref_val = cand_e
                        else:
                            first_value_ref_skipped_bounds += 1

            if not (np.isfinite(ref_val) and ref_val > 0.0):
                sc_ent = sc_events_by_ticker.get(tk_k)
                if sc_ent is not None:
                    sc_dts_ns, sc_vals = sc_ent
                    pos = int(np.searchsorted(sc_dts_ns, fdt_ns, side="right")) - 1
                    if pos >= 0 and np.isfinite(sc_vals[pos]) and sc_vals[pos] > 0.0:
                        sp_sc = _spinoff_factor(tk_k, sc_dts_ns[pos])
                        cand_sc_ord = float(sc_vals[pos]) / sp_sc if sp_sc > 0.0 else float(sc_vals[pos])
                        if _passes_cap_bounds_scalar(cand_sc_ord * sp_fdt, c_val, a_mean, a_lb, lb_k):
                            ref_val = cand_sc_ord
                        else:
                            first_value_ref_skipped_bounds += 1

            if np.isfinite(ref_val) and ref_val > 0.0:
                value_refs[(tk_k, fdt_ts)] = ref_val

    # R5.2: Restore raw-pass drops confirmed within [0.67, 1.5] by a bound-passing reference (S9)
    raw_pending_restored_by_ref = 0
    if (
        raw_dropped_keys
        and raw_dropped_values
        and value_refs
        and pit_is_work is not None
        and not pit_is_work.empty
        and "ticker" in pit_is_work.columns
        and "filing_date" in pit_is_work.columns
        and "shares_outstanding" in pit_is_work.columns
    ):
        work_tks_s = pit_is_work["ticker"].astype(str).str.strip().str.upper()
        work_fdts_s = pd.to_datetime(pit_is_work["filing_date"], errors="coerce")
        restored_keys: set[tuple[str, pd.Timestamp]] = set()
        for key_p in sorted(raw_dropped_keys):
            tk_p, fdt_p = key_p
            raw_sh = raw_dropped_values.get(key_p)
            ref_val = value_refs.get(key_p)
            if (
                raw_sh is None
                or not (np.isfinite(raw_sh) and raw_sh > 0.0)
                or ref_val is None
                or not (np.isfinite(ref_val) and ref_val > 0.0)
            ):
                continue
            if 0.67 <= (float(raw_sh) / float(ref_val)) <= 1.5:
                m_row = (work_tks_s == tk_p) & (work_fdts_s == fdt_p)
                if m_row.any():
                    pit_is_work.loc[m_row, "shares_outstanding"] = float(raw_sh)
                    restored_keys.add(key_p)
                    raw_pending_restored_by_ref += 1
        if restored_keys:
            restored_pending_count = len(restored_keys & raw_pending_keys)
            raw_dropped_keys -= restored_keys
            raw_pending_keys -= restored_keys
            raw_is_pending_dropped = max(0, raw_is_pending_dropped - restored_pending_count)
            raw_is_dropped = max(0, raw_is_dropped - len(restored_keys))

    pit_is_clean, post_is_dropped = _drop_unit_scale_outliers(
        pit_is_work, first_value_refs=value_refs, prior_reset_keys=raw_reset_keys or None
    )
    post_pending_keys: set[tuple[str, pd.Timestamp]] = set(pit_is_clean.attrs.get("unit_scale_pending_keys", set()))
    post_pending_dropped = int(pit_is_clean.attrs.get("unit_scale_pending_dropped_events", 0))
    first_value_dropped_events = int(pit_is_clean.attrs.get("first_value_dropped_events", 0))
    ref_unit_scale_dropped_events = int(pit_is_clean.attrs.get("ref_unit_scale_dropped_events", 0))
    post_is_resets = int(pit_is_clean.attrs.get("unit_scale_resets", 0))

    unit_scale_dropped_events = raw_is_dropped + post_is_dropped
    unit_scale_pending_dropped_events = raw_is_pending_dropped + post_pending_dropped
    unit_scale_resets = raw_is_resets + post_is_resets
    all_pending_keys = raw_pending_keys | post_pending_keys

    # Insert -1.0 sentinels on pending filing dates so [pending_fdt, next_filed_fdt) becomes NaN
    if all_pending_keys:
        if pit_is_clean is not None and not pit_is_clean.empty:
            cols_f = ["ticker", "filing_date", "shares_outstanding"]
            if "period_end" in pit_is_clean.columns:
                cols_f.append("period_end")
            f_sub = pit_is_clean[cols_f].copy()
            f_sub["ticker"] = f_sub["ticker"].astype(str).str.strip().str.upper()
            f_sub["filing_date"] = pd.to_datetime(f_sub["filing_date"], errors="coerce")
            is_pend_row = [
                (str(tk), pd.Timestamp(fdt)) in all_pending_keys if pd.notna(fdt) else False
                for tk, fdt in zip(f_sub["ticker"].tolist(), f_sub["filing_date"].tolist())
            ]
            f_sub = f_sub.loc[~np.asarray(is_pend_row, dtype=bool)]
        else:
            f_sub = pd.DataFrame(columns=["ticker", "filing_date", "shares_outstanding", "period_end"])
        sent_df = pd.DataFrame(
            [
                {"ticker": tk, "filing_date": fdt, "shares_outstanding": -1.0, "period_end": pd.NaT}
                for tk, fdt in sorted(all_pending_keys)
            ]
        )
        filed_for_align = pd.concat([f_sub, sent_df], ignore_index=True)
    else:
        filed_for_align = pit_is_clean

    pit_shares_filed = align_events_to_daily(
        filed_for_align,
        date_col="filing_date",
        value_col="shares_outstanding",
        trading_dates=dates,
        tickers=tickers,
    )
    pit_shares_filed = pit_shares_filed.where(pit_shares_filed > 0.0)

    # Align filed period_end timestamps onto daily grid (exact int64 ns, for R4 180-day reference freshness)
    filed_pe_ns = np.full((n_dates, n_tickers), _NAT_I64, dtype=np.int64)
    if (
        filed_for_align is not None
        and not filed_for_align.empty
        and n_dates > 0
        and n_tickers > 0
        and "ticker" in filed_for_align.columns
        and "filing_date" in filed_for_align.columns
        and "shares_outstanding" in filed_for_align.columns
    ):
        pe_sub = pd.DataFrame(
            {
                "ticker": filed_for_align["ticker"].astype(str).str.strip().str.upper(),
                "filing_date": pd.to_datetime(filed_for_align["filing_date"], errors="coerce"),
                "shares_outstanding": pd.to_numeric(filed_for_align["shares_outstanding"], errors="coerce"),
                "period_end": (
                    pd.to_datetime(filed_for_align["period_end"], errors="coerce")
                    if "period_end" in filed_for_align.columns
                    else pd.NaT
                ),
            }
        )
        pe_sub = pe_sub[
            pe_sub["ticker"].isin(tickers) & pe_sub["filing_date"].notna() & pe_sub["shares_outstanding"].notna()
        ].sort_values(["ticker", "filing_date"]).drop_duplicates(subset=["ticker", "filing_date"], keep="last")
        if not pe_sub.empty:
            eff_pe = pe_sub["period_end"].where(pe_sub["period_end"].notna(), pe_sub["filing_date"])
            eff_pe_i64 = eff_pe.to_numpy(dtype="datetime64[ns]").view("int64").copy()
            eff_pe_i64[pe_sub["shares_outstanding"].to_numpy(dtype=np.float64) <= 0.0] = _NAT_I64
            pe_sub["_pe_i64"] = eff_pe_i64
            for tk_p, grp_p in pe_sub.groupby("ticker", sort=False):
                c_i = col_map.get(str(tk_p))
                if c_i is None:
                    continue
                f_ns = grp_p["filing_date"].to_numpy(dtype="datetime64[ns]")
                p_i64 = grp_p["_pe_i64"].to_numpy(dtype=np.int64)
                d_pos = np.searchsorted(f_ns, dates_ns, side="right") - 1
                filed_pe_ns[:, c_i] = np.where(d_pos >= 0, p_i64[np.maximum(d_pos, 0)], _NAT_I64)

    # Cause 4: multiply daily filed counts by P-prefix spin-off forward factors by day t (R2.3)
    spinoff_adjusted_tickers = 0
    if fsf_spinoff_df is not None:
        spinoff_adjusted_tickers = int(
            (pit_shares_filed.notna() & (fsf_spinoff_df > 1.0)).any(axis=0).sum()
        )
        pit_shares_filed = (pit_shares_filed.astype(np.float64) * fsf_spinoff_df).astype(np.float32)

    # Cause 5 CIK change:
    # applied before R4 unit normalization so skipped CIK-differ filed days are not used as R4 references (S10).
    if sch_filtered is not None and "lake_cik" in sch_filtered.columns and "returned_cik" in sch_filtered.columns:
        lake_ciks = sch_filtered["lake_cik"].map(_norm_cik_str)
        ret_ciks = sch_filtered["returned_cik"].map(_norm_cik_str)
        differ_mask_rows = (lake_ciks != "") & (ret_ciks != "") & (lake_ciks != ret_ciks)
        cik_differ_rows = int(differ_mask_rows.sum())
        if cik_differ_rows > 0:
            skip_filed = np.zeros((n_dates, n_tickers), dtype=bool)
            same_company_mask = np.zeros((n_dates, n_tickers), dtype=bool)
            date_qids = dates.year.to_numpy(dtype=np.int32) * 4 + (
                (dates.month.to_numpy(dtype=np.int32) - 1) // 3
            )
            differ_sub = sch_filtered.loc[differ_mask_rows]
            differ_lake = lake_ciks.loc[differ_mask_rows].tolist()
            differ_ret = ret_ciks.loc[differ_mask_rows].tolist()
            has_q_col = "quarter" in differ_sub.columns
            q_vals = differ_sub["quarter"].tolist() if has_q_col else [None] * len(differ_sub)
            for tk, q_dt, q_val, lc, rc in zip(
                differ_sub["ticker"].tolist(),
                differ_sub["queried_date"].tolist(),
                q_vals,
                differ_lake,
                differ_ret,
            ):
                c_pos = col_map.get(tk)
                if c_pos is None:
                    continue
                qid = _parse_quarter_id(q_val, pd.Timestamp(q_dt))
                q_dt_ns = np.datetime64(pd.Timestamp(q_dt).to_datetime64(), "ns")
                row_match = (date_qids == qid) & (dates_ns >= q_dt_ns)
                match_idxs = np.flatnonzero(row_match)
                if len(match_idxs) == 0:
                    continue

                lake_nm = tickers_name_by_cik.get(lc) or lake_name_by_ticker.get(tk, "")
                fallback_ret_nm = tickers_name_by_cik.get(rc, "")
                nm_ev = edgar_name_events_by_cik.get(rc)
                if nm_ev is None:
                    if lake_nm and fallback_ret_nm and lake_nm == fallback_ret_nm:
                        same_company_mask[match_idxs, c_pos] = True
                    else:
                        skip_filed[match_idxs, c_pos] = True
                else:
                    nm_fdts_ns, nm_vals = nm_ev
                    nm_pos = np.searchsorted(nm_fdts_ns, dates_ns[match_idxs], side="right") - 1
                    for r_i, p_i in zip(match_idxs.tolist(), nm_pos.tolist()):
                        ret_nm = nm_vals[p_i] if p_i >= 0 else fallback_ret_nm
                        if lake_nm and ret_nm and lake_nm == ret_nm:
                            same_company_mask[r_i, c_pos] = True
                        else:
                            skip_filed[r_i, c_pos] = True

            filed_present = pit_shares_filed.notna().to_numpy(dtype=bool, copy=False)
            cik_same_company_kept_cells = int((same_company_mask & (~skip_filed) & filed_present).sum())
            cik_differ_filed_skipped_cells = int((skip_filed & filed_present).sum())
            if cik_differ_filed_skipped_cells > 0:
                pit_shares_filed = pit_shares_filed.mask(
                    pd.DataFrame(skip_filed, index=dates, columns=tickers)
                )
                filed_pe_ns[skip_filed] = _NAT_I64

    # Save pre-rescaling arrays for lower_bound_rejections flags (R1.4 / S2) and A-23 confirmation (R6.3)
    filed_pre_norm_arr = pit_shares_filed.to_numpy(dtype=np.float64, copy=True)
    sc_pre_norm_arr = sc_daily.to_numpy(dtype=np.float64, copy=True)

    # R4: Domestic unit normalization (~1e3/~1e6 only, fresh <= 180d, bound-passing ref; no domestic anchor; ADRs keep anchor)
    max_ref_age_ns = np.int64(int(domestic_unit_ref_max_age_days)) * _DAY_NS
    edgar_passes_bounds = _passes_cap_bounds_array(
        edgar_arr_pre_a23, close_ffill_arr, adv63_arr, lb_adv63_arr, lb_k
    )
    pit_shares_filed, adr_normalized_count, filed_u_counts = _apply_unit_normalization(
        pit_shares_filed,
        anchor_shares,
        adr_tickers,
        dated_ref=edgar_arr_pre_a23,
        ref_dates_ns=edgar_asof_ns,
        max_ref_age_days=domestic_unit_ref_max_age_days,
        ref_passes_bounds=edgar_passes_bounds,
        valid_close=valid_close,
    )
    pit_shares_filed = pit_shares_filed.where(pit_shares_filed > 0.0)
    filed_arr = pit_shares_filed.to_numpy(dtype=np.float64, copy=True)

    # R4.3 / S7: For share_class & weighted, prefer fresh bound-passing filed, else fresh bound-passing edgar
    if n_dates > 0 and n_tickers > 0:
        filed_passes_bounds = _passes_cap_bounds_array(
            filed_arr, close_ffill_arr, adv63_arr, lb_adv63_arr, lb_k
        )
        filed_fresh = (filed_pe_ns != _NAT_I64) & ((dates_ns_i64[:, None] - filed_pe_ns) <= max_ref_age_ns)
        filed_usable_ref = np.isfinite(filed_arr) & (filed_arr > 0.0) & filed_fresh & filed_passes_bounds

        edgar_fresh = (edgar_asof_ns != _NAT_I64) & ((dates_ns_i64[:, None] - edgar_asof_ns) <= max_ref_age_ns)
        edgar_usable_ref = (
            np.isfinite(edgar_arr_pre_a23) & (edgar_arr_pre_a23 > 0.0) & edgar_fresh & edgar_passes_bounds
        )
        sc_w_ref = np.where(filed_usable_ref, filed_arr, np.where(edgar_usable_ref, edgar_arr_pre_a23, np.nan))
        sc_w_ref_dates_ns = np.where(filed_usable_ref, filed_pe_ns, np.where(edgar_usable_ref, edgar_asof_ns, _NAT_I64))
        sc_w_ref_passes = filed_usable_ref | edgar_usable_ref
    else:
        sc_w_ref = None
        sc_w_ref_dates_ns = None
        sc_w_ref_passes = None

    sc_daily, share_class_unit_normalized_tickers, sc_u_counts = _apply_unit_normalization(
        sc_daily,
        anchor_shares,
        adr_tickers,
        dated_ref=sc_w_ref,
        ref_dates_ns=sc_w_ref_dates_ns,
        max_ref_age_days=domestic_unit_ref_max_age_days,
        ref_passes_bounds=sc_w_ref_passes,
        valid_close=valid_close,
    )
    sc_daily = sc_daily.where(sc_daily > 0.0)
    w_daily, weighted_unit_normalized_tickers, w_u_counts = _apply_unit_normalization(
        w_daily,
        anchor_shares,
        adr_tickers,
        dated_ref=sc_w_ref,
        ref_dates_ns=sc_w_ref_dates_ns,
        max_ref_age_days=domestic_unit_ref_max_age_days,
        ref_passes_bounds=sc_w_ref_passes,
        valid_close=valid_close,
    )
    w_daily = w_daily.where(w_daily > 0.0)

    unit_rescaled_cells_adr = filed_u_counts["adr"] + sc_u_counts["adr"] + w_u_counts["adr"]
    unit_rescaled_cells_adr_traded = (
        filed_u_counts["adr_traded"] + sc_u_counts["adr_traded"] + w_u_counts["adr_traded"]
    )
    unit_rescaled_cells_domestic_dated = (
        filed_u_counts["domestic_dated"] + sc_u_counts["domestic_dated"] + w_u_counts["domestic_dated"]
    )
    unit_rescaled_cells_domestic_dated_traded = (
        filed_u_counts["domestic_dated_traded"]
        + sc_u_counts["domestic_dated_traded"]
        + w_u_counts["domestic_dated_traded"]
    )
    unit_rescaled_cells_domestic_anchor = (
        filed_u_counts["domestic_anchor"] + sc_u_counts["domestic_anchor"] + w_u_counts["domestic_anchor"]
    )
    unit_rescaled_cells_domestic_anchor_traded = (
        filed_u_counts["domestic_anchor_traded"]
        + sc_u_counts["domestic_anchor_traded"]
        + w_u_counts["domestic_anchor_traded"]
    )
    unit_rescaled_cells_old_adr = filed_u_counts["old_adr"] + sc_u_counts["old_adr"] + w_u_counts["old_adr"]
    unit_rescaled_cells_old_adr_traded = (
        filed_u_counts["old_adr_traded"] + sc_u_counts["old_adr_traded"] + w_u_counts["old_adr_traded"]
    )
    unit_rescaled_cells_old_domestic_dated = (
        filed_u_counts["old_domestic_dated"] + sc_u_counts["old_domestic_dated"] + w_u_counts["old_domestic_dated"]
    )
    unit_rescaled_cells_old_domestic_dated_traded = (
        filed_u_counts["old_domestic_dated_traded"]
        + sc_u_counts["old_domestic_dated_traded"]
        + w_u_counts["old_domestic_dated_traded"]
    )
    unit_rescaled_cells_old_domestic_anchor = (
        filed_u_counts["old_domestic_anchor"] + sc_u_counts["old_domestic_anchor"] + w_u_counts["old_domestic_anchor"]
    )
    unit_rescaled_cells_old_domestic_anchor_traded = (
        filed_u_counts["old_domestic_anchor_traded"]
        + sc_u_counts["old_domestic_anchor_traded"]
        + w_u_counts["old_domestic_anchor_traded"]
    )

    sc_arr = sc_daily.to_numpy(dtype=np.float64, copy=False)
    w_arr = w_daily.to_numpy(dtype=np.float64, copy=False)

    # R6: Causal A-23 cross-check:
    # - Skip multi-class issuers causally (class suffix, tickers_per_cik >= 2, or EDGAR >= 2 class_norm <= t).
    # - Rolling median over last `a23_median_window_pairs` (default 8, A-28) pairs within `a23_pair_window_days` (45).
    # - Exclude EDGAR on day t only while median outside [0.67, 1.5] AND recent paired filed passes both bounds
    #   AND agrees within [0.67, 1.5] with pre-norm share_class or independent xbrl_dei (active EDGAR is cover).
    edgar_arr = edgar_arr_pre_a23.copy()
    edgar_cross_check_cells_excluded = 0
    edgar_cross_check_cells_excluded_traded = 0
    edgar_filed_disagree_cells = 0
    edgar_filed_disagree_cells_traded = 0
    a23_pairs = 0
    a23_multiclass_skipped_tickers = 0

    if n_dates > 0 and n_tickers > 0 and edgar_events_by_ticker:
        filed_ev_by_tk: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if (
            pit_is_clean is not None
            and not pit_is_clean.empty
            and "ticker" in pit_is_clean.columns
            and "filing_date" in pit_is_clean.columns
            and "period_end" in pit_is_clean.columns
            and "shares_outstanding" in pit_is_clean.columns
        ):
            fev = pit_is_clean[["ticker", "filing_date", "period_end", "shares_outstanding"]].copy()
            fev["ticker"] = fev["ticker"].astype(str).str.strip().str.upper()
            fev["filing_date"] = pd.to_datetime(fev["filing_date"], errors="coerce")
            fev["period_end"] = pd.to_datetime(fev["period_end"], errors="coerce")
            fev["shares_outstanding"] = pd.to_numeric(fev["shares_outstanding"], errors="coerce")
            fev = fev[
                fev["ticker"].isin(edgar_events_by_ticker)
                & fev["filing_date"].notna()
                & fev["period_end"].notna()
                & np.isfinite(fev["shares_outstanding"])
                & (fev["shares_outstanding"] > 0.0)
            ].sort_values(["ticker", "filing_date", "period_end"]).drop_duplicates(
                subset=["ticker", "filing_date"], keep="last"
            )
            for tk_f, grp_f in fev.groupby("ticker", sort=False):
                filed_ev_by_tk[str(tk_f)] = (
                    grp_f["filing_date"].to_numpy(dtype="datetime64[ns]"),
                    grp_f["period_end"].to_numpy(dtype="datetime64[ns]"),
                    grp_f["shares_outstanding"].to_numpy(dtype=np.float64),
                )

        if filed_ev_by_tk:
            last_dt_ns = dates_ns[-1]
            w_ns = np.int64(int(a23_pair_window_days)) * _DAY_NS
            med_win = max(1, int(a23_median_window_pairs))

            for tk_k, (f_fdts, f_pes, f_vals) in filed_ev_by_tk.items():
                col_i = col_map.get(tk_k)
                if col_i is None:
                    continue
                raw_evs = [
                    e for e in edgar_events_by_ticker.get(tk_k, [])
                    if pd.notna(e[1]) and np.isfinite(e[2]) and e[2] > 0.0
                ]
                if not raw_evs:
                    continue
                e_fdts = np.array([np.datetime64(e[0].to_datetime64(), "ns") for e in raw_evs], dtype="datetime64[ns]")
                e_asofs = np.array([np.datetime64(e[1].to_datetime64(), "ns") for e in raw_evs], dtype="datetime64[ns]")
                e_vals = np.array([float(e[2]) for e in raw_evs], dtype=np.float64)

                # Causal multi-class mask per day t (R6.1 / S10)
                has_suffix = bool(re.search(r"\.([A-Z])$", tk_k))
                lake_c = lake_cik_by_ticker.get(tk_k, "")
                has_multi_tk_cik = bool(lake_c and tickers_per_cik.get(lake_c, 0) >= 2)
                if has_suffix or has_multi_tk_cik:
                    is_multiclass_day = np.ones(n_dates, dtype=bool)
                else:
                    sch_ent = sch_ok_ciks_by_ticker.get(tk_k)
                    if sch_ent is None:
                        mc_fdt = edgar_first_multiclass_fdt_by_cik.get(lake_c)
                        is_multiclass_day = (dates_ns >= mc_fdt) if mc_fdt is not None else np.zeros(n_dates, dtype=bool)
                    else:
                        q_dts_ns, q_ciks = sch_ent
                        q_pos = np.searchsorted(q_dts_ns, dates_ns, side="right") - 1
                        is_multiclass_day = np.zeros(n_dates, dtype=bool)
                        for d_i, qp in enumerate(q_pos.tolist()):
                            c_t = q_ciks[qp] if qp >= 0 else lake_c
                            mc_fdt = edgar_first_multiclass_fdt_by_cik.get(c_t)
                            if mc_fdt is not None and dates_ns[d_i] >= mc_fdt:
                                is_multiclass_day[d_i] = True
                if np.any(is_multiclass_day):
                    a23_multiclass_skipped_tickers += 1

                # Pairwise |as_of_date - period_end| (ns) and ordinary-split pair ratios (S5: spin-off cancels)
                diff_ns = np.abs(
                    f_pes.astype(np.int64)[:, None] - e_asofs.astype(np.int64)[None, :]
                )
                ratio_mat = f_vals[:, None] / e_vals[None, :]
                f_fdts_i64 = f_fdts.view("int64")
                e_fdts_i64 = e_fdts.view("int64")

                change_dts = np.unique(np.concatenate([f_fdts, e_fdts]))
                change_dts = change_dts[change_dts <= last_dt_ns]
                if len(change_dts) == 0:
                    continue

                meds = np.full(len(change_dts), np.nan, dtype=np.float64)
                rec_f_ord_steps = np.full(len(change_dts), np.nan, dtype=np.float64)
                last_n_pairs = 0
                for c_idx, u_dt in enumerate(change_dts):
                    nf = int(np.searchsorted(f_fdts, u_dt, side="right"))
                    ne = int(np.searchsorted(e_fdts, u_dt, side="right"))
                    if nf == 0 or ne == 0:
                        continue
                    sub_diff = diff_ns[:nf, :ne]
                    # e_fdts is strictly increasing, so argmin breaks ties to earlier filing_date
                    best_j = np.argmin(sub_diff, axis=1)
                    row_idx = np.arange(nf)
                    best_d = sub_diff[row_idx, best_j]
                    within = best_d <= w_ns
                    n_p = int(within.sum())
                    if n_p > 0:
                        i_w = row_idx[within]
                        j_w = best_j[within]
                        entry_w = np.maximum(f_fdts_i64[i_w], e_fdts_i64[j_w])
                        order = np.lexsort((e_fdts_i64[j_w], f_fdts_i64[i_w], entry_w))
                        tail = order[-med_win:]
                        meds[c_idx] = float(np.median(ratio_mat[i_w[tail], j_w[tail]]))
                        rec_f_ord_steps[c_idx] = float(f_vals[i_w[order[-1]]])
                    if c_idx == len(change_dts) - 1:
                        last_n_pairs = n_p

                a23_pairs += last_n_pairs
                c_pos = np.searchsorted(change_dts, dates_ns, side="right") - 1
                run_med = np.where(c_pos >= 0, meds[np.maximum(c_pos, 0)], np.nan)
                rec_f_ord = np.where(c_pos >= 0, rec_f_ord_steps[np.maximum(c_pos, 0)], np.nan)
                f_recent = rec_f_ord * fsf_spinoff_arr[:, col_i] if fsf_spinoff_arr is not None else rec_f_ord

                med_out = np.isfinite(run_med) & ((run_med < 0.67) | (run_med > 1.5))
                if not np.any((~is_multiclass_day) & med_out):
                    continue

                f_recent_ok = _passes_cap_bounds_array(
                    f_recent,
                    close_ffill_arr[:, col_i],
                    adv63_arr[:, col_i] if adv63_arr is not None else None,
                    lb_adv63_arr[:, col_i] if lb_adv63_arr is not None else None,
                    lb_k,
                )
                sc_col = sc_pre_norm_arr[:, col_i]
                has_sc = np.isfinite(sc_col) & (sc_col > 0.0) & np.isfinite(f_recent) & (f_recent > 0.0)
                sc_rat = np.where(has_sc, f_recent / np.where(has_sc, sc_col, 1.0), np.nan)
                agree_sc = has_sc & (sc_rat >= 0.67) & (sc_rat <= 1.5)

                dei_col = dei_arr[:, col_i]
                has_indep_dei = (
                    edgar_source_is_cover[:, col_i]
                    & np.isfinite(dei_col)
                    & (dei_col > 0.0)
                    & np.isfinite(f_recent)
                    & (f_recent > 0.0)
                )
                dei_rat = np.where(has_indep_dei, f_recent / np.where(has_indep_dei, dei_col, 1.0), np.nan)
                agree_dei = has_indep_dei & (dei_rat >= 0.67) & (dei_rat <= 1.5)

                excl_days = (~is_multiclass_day) & med_out & f_recent_ok & (agree_sc | agree_dei)
                removed_edgar = excl_days & np.isfinite(edgar_arr[:, col_i]) & (edgar_arr[:, col_i] > 0.0)
                n_excl = int(removed_edgar.sum())
                if n_excl > 0:
                    edgar_arr[removed_edgar, col_i] = np.nan
                    edgar_cross_check_cells_excluded += n_excl
                    edgar_cross_check_cells_excluded_traded += int((removed_edgar & valid_close[:, col_i]).sum())

        # Count disagreement days after case (a); neither EDGAR nor filed is removed
        both_fe = (
            np.isfinite(filed_arr)
            & (filed_arr > 0.0)
            & np.isfinite(edgar_arr)
            & (edgar_arr > 0.0)
        )
        if np.any(both_fe):
            day_ratio = np.where(both_fe, filed_arr / np.where(both_fe, edgar_arr, 1.0), 1.0)
            disagree_mask = both_fe & ((day_ratio < 0.67) | (day_ratio > 1.5))
            edgar_filed_disagree_cells = int(disagree_mask.sum())
            edgar_filed_disagree_cells_traded = int((disagree_mask & valid_close).sum())

    # Cause 5 high-price guard (S8): raw_close > $10,000 for unlisted ticker skips all share sources -> proxy
    high_price_mask = np.zeros((n_dates, n_tickers), dtype=bool)
    if raw_close is not None and n_dates > 0 and n_tickers > 0:
        rc_arr = raw_close.reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64, copy=False)
        not_real_high = np.array([str(t) not in REAL_HIGH_PRICE_TICKERS for t in tickers], dtype=bool)
        high_price_mask = np.isfinite(rc_arr) & (rc_arr > 10_000.0) & not_real_high[None, :]

    any_share_src = (
        (np.isfinite(edgar_arr) & (edgar_arr > 0.0))
        | (np.isfinite(filed_arr) & (filed_arr > 0.0))
        | (np.isfinite(sc_arr) & (sc_arr > 0.0))
        | (np.isfinite(w_arr) & (w_arr > 0.0))
    )
    high_price_skipped_cells = int((high_price_mask & any_share_src).sum())

    # Combine waterfall: 5=edgar -> 1=filed -> 2=share_class -> 3=weighted
    # with per-day 5000x ADV63_mean upper cap and lower_bound_k * min(ADV63_mean, ADV63_median) lower bound
    pit_shares_arr = np.full((n_dates, n_tickers), np.nan, dtype=np.float64)
    source_codes = np.zeros((n_dates, n_tickers), dtype=np.int8)
    extreme_cap_skipped_cells = 0
    lower_bound_rejected_cells: dict[str, int] = {
        "edgar": 0,
        "filed": 0,
        "share_class": 0,
        "weighted": 0,
    }
    lb_reject_frames: list[pd.DataFrame] = []

    for code, src_label, src_arr in (
        (5, "edgar", edgar_arr),
        (1, "filed", filed_arr),
        (2, "share_class", sc_arr),
        (3, "weighted", w_arr),
    ):
        cand = (~high_price_mask) & (source_codes == 0) & valid_close & np.isfinite(src_arr) & (src_arr > 0.0)
        if not np.any(cand):
            continue
        if (
            adv63_arr is not None
            and adv63_med_arr is not None
            and lb_adv63_arr is not None
            and has_adv63 is not None
            and has_lb_adv63 is not None
        ):
            cand_mcap = close_f64 * np.where(cand, src_arr, 0.0)
            too_extreme = cand & has_adv63 & (cand_mcap > 5000.0 * adv63_arr)
            n_ext = int(too_extreme.sum())
            if n_ext > 0:
                extreme_cap_skipped_cells += n_ext
            too_low = cand & (~too_extreme) & has_lb_adv63 & (lb_k > 0.0) & (cand_mcap < lb_k * lb_adv63_arr)
            n_low = int(too_low.sum())
            if n_low > 0:
                lower_bound_rejected_cells[src_label] += n_low
                r_idx, c_idx = np.nonzero(too_low)
                f_vals_rej = filed_pre_norm_arr[r_idx, c_idx]
                f_vals_rej = np.where(np.isfinite(f_vals_rej) & (f_vals_rej > 0.0), f_vals_rej, np.nan)
                e_vals_rej = edgar_arr[r_idx, c_idx]
                e_vals_rej = np.where(np.isfinite(e_vals_rej) & (e_vals_rej > 0.0), e_vals_rej, np.nan)
                lb_reject_frames.append(
                    pd.DataFrame(
                        {
                            "date": dates[r_idx],
                            "ticker": tickers[c_idx].astype(str),
                            "source": src_label,
                            "shares": src_arr[r_idx, c_idx],
                            "close": close_f64[r_idx, c_idx],
                            "cap": cand_mcap[r_idx, c_idx],
                            "adv63": adv63_arr[r_idx, c_idx],
                            "adv63_median": adv63_med_arr[r_idx, c_idx],
                            "adv63_min": lb_adv63_arr[r_idx, c_idx],
                            "filed_shares": f_vals_rej,
                            "edgar_shares": e_vals_rej,
                        }
                    )
                )
            accept = cand & (~too_extreme) & (~too_low)
        else:
            accept = cand
        pit_shares_arr[accept] = src_arr[accept]
        source_codes[accept] = code

    lb_cols = [
        "date",
        "ticker",
        "source",
        "shares",
        "close",
        "cap",
        "adv63",
        "adv63_median",
        "adv63_min",
        "filed_shares",
        "edgar_shares",
    ]
    lower_bound_rejections = (
        pd.concat(lb_reject_frames, ignore_index=True) if lb_reject_frames else pd.DataFrame(columns=lb_cols)
    )

    pit_shares = pd.DataFrame(pit_shares_arr, index=dates, columns=tickers, dtype=np.float64)
    pit_mcap = pd.DataFrame(close_f64 * pit_shares_arr, index=dates, columns=tickers, dtype=np.float64)

    # Step 5: Strictly causal per-stock-day ADV-to-MCap fallback
    mcap_is_proxied = pd.DataFrame(False, index=dates, columns=tickers, dtype=bool)
    if adv63_all is not None:
        needs_proxy = pit_mcap.isna() & (close.astype(np.float64) > 0.0)
        if needs_proxy.to_numpy().any():
            ratio_known = pit_mcap / adv63_all.where(adv63_all > 1e4)
            known_count_day = ratio_known.notna().sum(axis=1)
            raw_med = ratio_known.median(axis=1).where(known_count_day >= 20)
            # Causal fill ONLY (no .bfill()): dates before the first valid median take 140.0
            med_mult = raw_med.ffill().clip(lower=40.0, upper=400.0).fillna(140.0)

            proxy_mc = adv63_all.mul(med_mult, axis=0).where(needs_proxy & (adv63_all > 0.0))
            proxy_mc = proxy_mc.clip(lower=1e6, upper=5e11)
            proxy_valid = proxy_mc.notna()
            pit_mcap = pit_mcap.where(~proxy_valid, proxy_mc)
            mcap_is_proxied = proxy_valid
            source_codes[proxy_valid.to_numpy(dtype=bool, copy=False)] = 4
            del ratio_known, known_count_day, raw_med, proxy_mc, proxy_valid
        del adv63_all

    # Final sanity guard against corrupted reverse-split / penny-stock MCap artifacts (A-9)
    penny_corrupt_masked = 0
    if raw_close is not None:
        rc = raw_close.reindex(index=dates, columns=tickers)
        penny_corrupt = (rc < 1.0) & (pit_mcap > 5e9)
        penny_corrupt_masked = int(penny_corrupt.to_numpy().sum())
        pit_mcap = pit_mcap.mask(penny_corrupt)
        mcap_is_proxied = mcap_is_proxied & (~penny_corrupt)
        source_codes[penny_corrupt.to_numpy(dtype=bool, copy=False)] = 0

    above_ceiling = pit_mcap >= 2e13
    above_ceiling_masked = int(above_ceiling.to_numpy().sum())
    pit_mcap = pit_mcap.where((pit_mcap > 0.0) & (pit_mcap < 2e13))
    mcap_valid_final = pit_mcap.notna().to_numpy(dtype=bool, copy=False)
    mcap_is_proxied = mcap_is_proxied & pit_mcap.notna()
    source_codes[~mcap_valid_final] = 0

    proxied_cells_count = int(mcap_is_proxied.to_numpy().sum())
    proxied_tickers_count = int(mcap_is_proxied.any(axis=0).sum())

    code_labels = np.array(["none", "filed", "share_class", "weighted", "proxy", "edgar"], dtype=object)
    share_source_df = pd.DataFrame(code_labels[source_codes], index=dates, columns=tickers)

    cells_by_source = {
        "edgar": int((source_codes == 5).sum()),
        "filed": int((source_codes == 1).sum()),
        "share_class": int((source_codes == 2).sum()),
        "weighted": int((source_codes == 3).sum()),
        "proxy": int((source_codes == 4).sum()),
        "none": int((source_codes == 0).sum()),
    }

    out_mcap = pit_mcap.astype(np.float32)
    out_mcap.attrs["mcap_is_proxied"] = mcap_is_proxied
    out_mcap.attrs["share_source"] = share_source_df
    out_mcap.attrs["lower_bound_rejections"] = lower_bound_rejections
    out_mcap.attrs["mcap_sanity_counts"] = {
        "adr_or_unit_normalized_tickers": adr_normalized_count,
        "share_class_unit_normalized_tickers": share_class_unit_normalized_tickers,
        "weighted_unit_normalized_tickers": weighted_unit_normalized_tickers,
        "unit_rescaled_cells_adr": unit_rescaled_cells_adr,
        "unit_rescaled_cells_adr_traded": unit_rescaled_cells_adr_traded,
        "unit_rescaled_cells_domestic_dated": unit_rescaled_cells_domestic_dated,
        "unit_rescaled_cells_domestic_dated_traded": unit_rescaled_cells_domestic_dated_traded,
        "unit_rescaled_cells_domestic_anchor": unit_rescaled_cells_domestic_anchor,
        "unit_rescaled_cells_domestic_anchor_traded": unit_rescaled_cells_domestic_anchor_traded,
        "unit_rescaled_cells_old_adr": unit_rescaled_cells_old_adr,
        "unit_rescaled_cells_old_adr_traded": unit_rescaled_cells_old_adr_traded,
        "unit_rescaled_cells_old_domestic_dated": unit_rescaled_cells_old_domestic_dated,
        "unit_rescaled_cells_old_domestic_dated_traded": unit_rescaled_cells_old_domestic_dated_traded,
        "unit_rescaled_cells_old_domestic_anchor": unit_rescaled_cells_old_domestic_anchor,
        "unit_rescaled_cells_old_domestic_anchor_traded": unit_rescaled_cells_old_domestic_anchor_traded,
        "spinoff_adjusted_tickers": spinoff_adjusted_tickers,
        "spinoff_splits_selected": spinoff_sel_stats["spinoff_splits_selected"],
        "spinoff_splits_checked_edgar": spinoff_sel_stats["spinoff_splits_checked_edgar"],
        "spinoff_splits_rejected_edgar": spinoff_sel_stats["spinoff_splits_rejected_edgar"],
        "spinoff_splits_checked_filed_fallback": spinoff_sel_stats["spinoff_splits_checked_filed_fallback"],
        "filed_ordinary_split_adjusted_events": filed_ordinary_split_adjusted_events,
        "filed_ordinary_split_adjusted_tickers": filed_ordinary_split_adjusted_tickers,
        "edgar_spinoff_adjusted_tickers": edgar_spinoff_adjusted_tickers,
        "edgar_spinoff_adjusted_cells": edgar_spinoff_adjusted_cells,
        "edgar_spinoff_adjusted_cells_traded": edgar_spinoff_adjusted_cells_traded,
        "edgar_expired_cells": edgar_expired_cells,
        "edgar_expired_cells_traded": edgar_expired_cells_traded,
        "edgar_expired_cells_by_year": edgar_expired_cells_by_year,
        "edgar_expired_cells_traded_by_year": edgar_expired_cells_traded_by_year,
        "unit_scale_dropped_events": unit_scale_dropped_events,
        "unit_scale_pending_dropped_events": unit_scale_pending_dropped_events,
        "first_value_dropped_events": first_value_dropped_events,
        "ref_unit_scale_dropped_events": ref_unit_scale_dropped_events,
        "first_value_ref_skipped_bounds": first_value_ref_skipped_bounds,
        "unit_scale_resets": unit_scale_resets,
        "raw_pending_restored_by_ref": raw_pending_restored_by_ref,
        "a23_pairs": a23_pairs,
        "a23_multiclass_skipped_tickers": a23_multiclass_skipped_tickers,
        "edgar_cross_check_cells_excluded": edgar_cross_check_cells_excluded,
        "edgar_cross_check_cells_excluded_traded": edgar_cross_check_cells_excluded_traded,
        "edgar_filed_disagree_cells": edgar_filed_disagree_cells,
        "edgar_filed_disagree_cells_traded": edgar_filed_disagree_cells_traded,
        "extreme_cap_skipped_cells": extreme_cap_skipped_cells,
        "lower_bound_rejected_cells": lower_bound_rejected_cells,
        "high_price_skipped_cells": high_price_skipped_cells,
        "penny_corrupt_masked_cells": penny_corrupt_masked,
        "above_ceiling_masked_cells": above_ceiling_masked,
        "proxied_mcap_tickers": proxied_tickers_count,
        "proxied_mcap_cells": proxied_cells_count,
        "share_class_history_rows": share_class_history_rows,
        "share_class_rejected_rows": share_class_rejected_rows,
        "cik_differ_rows": cik_differ_rows,
        "cik_differ_filed_skipped_cells": cik_differ_filed_skipped_cells,
        "cik_same_company_kept_cells": cik_same_company_kept_cells,
        "cells_by_source": cells_by_source,
    }
    return out_mcap, pit_shares.astype(np.float32)
