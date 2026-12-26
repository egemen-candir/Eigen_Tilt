"""Incremental Massive data ingestion into a local Parquet data lake.

Uses only verified Massive endpoints:
- /v2/aggs/grouped/locale/us/market/stocks/{date}?adjusted=true (split-adjusted only)
- /v3/reference/tickers & /v3/reference/tickers/{ticker}
- /v3/reference/dividends (unadjusted cash_amount)
- /v3/reference/splits
- /stocks/financials/v1/ratios
- /stocks/financials/v1/balance-sheets (filing_date PIT)
- /stocks/financials/v1/income-statements (filing_date PIT)
- /stocks/v1/short-interest
- /fed/v1/treasury-yields
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import IngestConfig
from .massive_client import MassiveClient
from .sic_to_gics import map_series_to_gics

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]

EQUITY_TYPES_CS = ("CS",)
EQUITY_TYPES_WITH_ADR = ("CS", "ADRC")

BS_KEEP_COLS = [
    "ticker",
    "cik",
    "period_end",
    "filing_date",
    "fiscal_quarter",
    "fiscal_year",
    "timeframe",
    "cash_and_equivalents",
    "short_term_investments",
    "total_current_assets",
    "total_assets",
    "debt_current",
    "total_current_liabilities",
    "long_term_debt_and_capital_lease_obligations",
    "total_liabilities",
    "total_equity",
    "total_equity_attributable_to_parent",
    "preferred_stock",
]

IS_KEEP_COLS = [
    "ticker",
    "cik",
    "period_end",
    "filing_date",
    "fiscal_quarter",
    "fiscal_year",
    "timeframe",
    "revenue",
    "gross_profit",
    "operating_income",
    "ebitda",
    "consolidated_net_income_loss",
    "net_income_loss_attributable_common_shareholders",
    "basic_shares_outstanding",
    "diluted_shares_outstanding",
    "basic_earnings_per_share",
    "diluted_earnings_per_share",
]


def _date_chunks(start: date, end: date, chunk_days: int = 180) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=chunk_days - 1), end)
        chunks.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return chunks


def _weekdays_between(start: date, end: date) -> list[date]:
    out: list[date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _explode_financial_rows(rows: list[dict[str, Any]], keep_cols: list[str]) -> pd.DataFrame:
    """Flatten Massive financial statement rows (which carry `tickers: list[str]`) to per-ticker rows."""
    if not rows:
        return pd.DataFrame(columns=keep_cols)

    expanded: list[dict[str, Any]] = []
    scalar_cols = [c for c in keep_cols if c != "ticker"]

    for row in rows:
        tickers = row.get("tickers")
        if isinstance(tickers, str):
            tickers = [tickers]
        if not tickers:
            continue
        base = {c: row.get(c) for c in scalar_cols}
        for t in tickers:
            if not t:
                continue
            rec = {"ticker": str(t).strip().upper()}
            rec.update(base)
            expanded.append(rec)

    if not expanded:
        return pd.DataFrame(columns=keep_cols)

    df = pd.DataFrame(expanded)
    for c in keep_cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[keep_cols]

    for dcol in ("period_end", "filing_date"):
        df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    df = df.dropna(subset=["ticker", "period_end", "filing_date"])

    numeric_cols = [
        c
        for c in keep_cols
        if c not in ("ticker", "cik", "period_end", "filing_date", "timeframe")
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["cik"] = df["cik"].fillna("").astype(str).str.strip()
    df["timeframe"] = df["timeframe"].fillna("").astype(str).str.lower().str.strip()
    df = df.drop_duplicates(subset=["ticker", "period_end", "filing_date", "timeframe"], keep="last")
    return df.reset_index(drop=True)


def _load_manifest(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "ingest_manifest.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_manifest(data_dir: Path, manifest: dict[str, Any]) -> None:
    path = data_dir / "ingest_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def get_cache_status(data_dir: Path) -> dict[str, Any]:
    """Return summary of local Parquet cache freshness and row counts."""
    manifest = _load_manifest(data_dir)
    files = [
        "tickers.parquet",
        "prices_daily.parquet",
        "dividends.parquet",
        "splits.parquet",
        "ratios.parquet",
        "balance_sheets.parquet",
        "income_statements.parquet",
        "short_interest.parquet",
        "treasury_yields.parquet",
    ]
    file_stats: dict[str, dict[str, Any]] = {}
    for fname in files:
        fpath = data_dir / fname
        if fpath.exists():
            file_stats[fname] = {
                "exists": True,
                "size_mb": round(fpath.stat().st_size / (1024 * 1024), 2),
                "modified_utc": datetime.utcfromtimestamp(fpath.stat().st_mtime).isoformat() + "Z",
            }
        else:
            file_stats[fname] = {"exists": False, "size_mb": 0.0, "modified_utc": None}
    return {
        "data_dir": str(data_dir),
        "manifest": manifest,
        "files": file_stats,
        "ready": all(file_stats[f]["exists"] for f in files),
    }


def ingest_all(
    config: IngestConfig,
    client: MassiveClient | None = None,
    force_refresh: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Incrementally ingest all Massive datasets required by the US equity risk model."""

    def _report(msg: str, frac: float) -> None:
        logger.info("[%.0f%%] %s", frac * 100.0, msg)
        if progress_cb is not None:
            progress_cb(msg, frac)

    data_dir = Path(config.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {} if force_refresh else _load_manifest(data_dir)

    if client is None:
        client = MassiveClient(
            seahorse_application=config.seahorse_application,
            seahorse_credential=config.seahorse_credential,
        )

    end_date = config.resolved_end_date()
    start_date = config.resolved_start_date()
    # Fundamentals need 4+ prior quarters before start_date for TTM warm-up
    fund_start = start_date - timedelta(days=420)

    # ------------------------------------------------------------------
    # 1. Reference Tickers (CS + optional ADRC)
    # ------------------------------------------------------------------
    _report("Fetching US equity reference directory...", 0.04)
    ticker_types = EQUITY_TYPES_WITH_ADR if config.include_adrs else EQUITY_TYPES_CS
    ref_rows = client.get_reference_tickers(active=True, ticker_types=ticker_types)
    if config.include_inactive:
        ref_rows.extend(client.get_reference_tickers(active=False, ticker_types=ticker_types))

    tickers_df = pd.DataFrame(ref_rows)
    if tickers_df.empty:
        raise RuntimeError("Massive /v3/reference/tickers returned no US stock records.")

    keep_ref_cols = [
        "ticker",
        "name",
        "primary_exchange",
        "type",
        "active",
        "delisted_utc",
        "currency_name",
        "cik",
        "composite_figi",
        "share_class_figi",
    ]
    for col in keep_ref_cols:
        if col not in tickers_df.columns:
            tickers_df[col] = None
    tickers_df = tickers_df[keep_ref_cols].copy()
    tickers_df["ticker"] = tickers_df["ticker"].astype(str).str.strip().str.upper()
    tickers_df["cik"] = tickers_df["cik"].fillna("").astype(str).str.strip()
    tickers_df["active"] = tickers_df["active"].fillna(True).astype(bool)
    # Prefer active record if a ticker symbol was recycled after an earlier delisting
    tickers_df = tickers_df.sort_values(["active", "delisted_utc"], ascending=[False, False], na_position="last")
    tickers_df = tickers_df.drop_duplicates(subset=["ticker"], keep="first").reset_index(drop=True)
    eligible_ticker_set = set(tickers_df["ticker"].tolist())

    # ------------------------------------------------------------------
    # 2. Ratios snapshot (gives current mcap, price, ADV, valuation fallbacks)
    # ------------------------------------------------------------------
    _report("Fetching latest financial ratios snapshot...", 0.10)
    ratios_rows = client.get_ratios()
    ratios_df = pd.DataFrame(ratios_rows)
    if not ratios_df.empty:
        ratios_df["ticker"] = ratios_df["ticker"].astype(str).str.strip().str.upper()
        ratios_df = ratios_df[ratios_df["ticker"].isin(eligible_ticker_set)].copy()
        if "date" in ratios_df.columns:
            ratios_df["date"] = pd.to_datetime(ratios_df["date"], errors="coerce")
        ratios_df = ratios_df.drop_duplicates(subset=["ticker"], keep="last").reset_index(drop=True)
    ratios_df.to_parquet(data_dir / "ratios.parquet", index=False)

    # ------------------------------------------------------------------
    # 3. Grouped Daily OHLCV (incremental per trading day)
    # ------------------------------------------------------------------
    _report("Fetching grouped daily US stock bars (incremental)...", 0.16)
    prices_path = data_dir / "prices_daily.parquet"
    empty_days: set[str] = set(manifest.get("empty_price_dates", []))
    existing_prices = pd.DataFrame()
    existing_dates: set[str] = set()

    if prices_path.exists() and not force_refresh:
        existing_prices = pd.read_parquet(prices_path)
        if not existing_prices.empty:
            existing_prices["date"] = pd.to_datetime(existing_prices["date"])
            existing_dates = set(existing_prices["date"].dt.strftime("%Y-%m-%d").unique())

    all_weekdays = _weekdays_between(start_date, end_date)
    # Re-check today/yesterday if not yet populated; skip known historical holidays
    recent_cutoff = end_date - timedelta(days=5)
    # If cache previously ingested active-only prices (include_inactive=False), re-fetch
    # any cached dates that contain zero inactive tickers so delisted names are restored.
    active_only_dates: set[str] = set()
    if (
        config.include_inactive
        and not existing_prices.empty
        and not manifest.get("prices_include_inactive", False)
    ):
        inactive_set = set(tickers_df.loc[~tickers_df["active"], "ticker"].tolist())
        if inactive_set:
            inact_counts = (
                existing_prices["ticker"]
                .isin(inactive_set)
                .groupby(existing_prices["date"].dt.strftime("%Y-%m-%d"))
                .sum()
            )
            active_only_dates = set(inact_counts[inact_counts == 0].index.tolist())
            if active_only_dates:
                logger.info(
                    "Detected %d cached price dates missing inactive/delisted tickers; scheduling re-fetch.",
                    len(active_only_dates),
                )

    missing_dates = [
        d
        for d in all_weekdays
        if (d.isoformat() not in existing_dates or d.isoformat() in active_only_dates)
        and (d >= recent_cutoff or d.isoformat() not in empty_days)
    ]

    new_price_frames: list[pd.DataFrame] = []
    if missing_dates:
        logger.info("Fetching %d missing grouped daily files (%s -> %s)", len(missing_dates), missing_dates[0], missing_dates[-1])
        completed = 0

        def _fetch_day(d: date) -> tuple[date, list[dict[str, Any]]]:
            return d, client.get_grouped_daily(d)

        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            futures = [pool.submit(_fetch_day, d) for d in missing_dates]
            for fut in as_completed(futures):
                d, rows = fut.result()
                completed += 1
                if completed % 50 == 0 or completed == len(missing_dates):
                    frac = 0.16 + 0.34 * (completed / max(len(missing_dates), 1))
                    _report(f"Fetched {completed}/{len(missing_dates)} grouped trading days...", frac)
                if not rows:
                    if d < recent_cutoff:
                        empty_days.add(d.isoformat())
                    continue
                filtered = [
                    (
                        r["T"],
                        r.get("o"),
                        r.get("h"),
                        r.get("l"),
                        r.get("c"),
                        r.get("v"),
                        r.get("vw"),
                        r.get("n"),
                    )
                    for r in rows
                    if r.get("T") in eligible_ticker_set and r.get("c") is not None
                ]
                if not filtered:
                    continue
                day_df = pd.DataFrame(
                    filtered,
                    columns=["ticker", "open", "high", "low", "close", "volume", "vwap", "transactions"],
                )
                day_df["date"] = pd.Timestamp(d)
                for col in ("open", "high", "low", "close", "vwap"):
                    day_df[col] = pd.to_numeric(day_df[col], errors="coerce").astype("float32")
                day_df["volume"] = pd.to_numeric(day_df["volume"], errors="coerce").astype("float64")
                day_df["transactions"] = pd.to_numeric(day_df["transactions"], errors="coerce").astype("float32")
                new_price_frames.append(day_df)

    if new_price_frames:
        new_prices = pd.concat(new_price_frames, ignore_index=True)
        if not existing_prices.empty:
            prices_df = pd.concat([existing_prices, new_prices], ignore_index=True)
            prices_df = prices_df.drop_duplicates(subset=["date", "ticker"], keep="last")
        else:
            prices_df = new_prices
        prices_df = prices_df.sort_values(["date", "ticker"]).reset_index(drop=True)
        prices_df.to_parquet(prices_path, index=False)
    else:
        prices_df = existing_prices

    # Persist known empty holiday dates immediately so retries skip them
    manifest["empty_price_dates"] = sorted(empty_days)
    if config.include_inactive:
        manifest["prices_include_inactive"] = True
    _save_manifest(data_dir, manifest)

    # ------------------------------------------------------------------
    # 4. Ticker Details (SIC codes, market_cap, shares) - incremental
    # ------------------------------------------------------------------
    _report("Enriching tickers with SIC codes & GICS sector mapping...", 0.52)
    details_path = data_dir / "ticker_details.parquet"
    existing_details = pd.DataFrame()
    cached_detail_tickers: set[str] = set()
    if details_path.exists() and not force_refresh:
        existing_details = pd.read_parquet(details_path)
        if not existing_details.empty:
            cached_detail_tickers = set(existing_details["ticker"].astype(str).unique())

    # Rank tickers by market cap (from ratios) and recent dollar volume (from prices)
    rank_df = pd.DataFrame({"ticker": list(eligible_ticker_set)})
    if not ratios_df.empty and "market_cap" in ratios_df.columns:
        rank_df = rank_df.merge(
            ratios_df[["ticker", "market_cap", "average_volume", "price"]].drop_duplicates("ticker"),
            on="ticker",
            how="left",
        )
    else:
        rank_df["market_cap"] = np.nan
        rank_df["average_volume"] = np.nan
        rank_df["price"] = np.nan

    if not prices_df.empty:
        max_dt = prices_df["date"].max()
        recent_px = prices_df[prices_df["date"] >= max_dt - pd.Timedelta(days=30)]
        adv_est = (
            recent_px.assign(dv=recent_px["close"].astype("float64") * recent_px["volume"].astype("float64"))
            .groupby("ticker")["dv"]
            .mean()
            .rename("recent_adv_usd")
        )
        rank_df = rank_df.merge(adv_est, on="ticker", how="left")
        if config.include_inactive:
            # Also score historical/delisted tickers by their average dollar volume while active
            hist_adv = (
                prices_df.assign(dv=prices_df["close"].astype("float64") * prices_df["volume"].astype("float64"))
                .groupby("ticker")["dv"]
                .mean()
                .rename("hist_adv_usd")
            )
            rank_df = rank_df.merge(hist_adv, on="ticker", how="left")
            rank_df["recent_adv_usd"] = rank_df["recent_adv_usd"].fillna(rank_df["hist_adv_usd"])
    else:
        rank_df["recent_adv_usd"] = np.nan

    rank_df["sort_score"] = (
        rank_df["market_cap"].fillna(0.0) + rank_df["recent_adv_usd"].fillna(0.0) * 50.0
    )
    rank_df = rank_df.sort_values("sort_score", ascending=False)
    top_candidates = rank_df.head(config.detail_cap)["ticker"].tolist()
    missing_detail_tickers = [t for t in top_candidates if t not in cached_detail_tickers]

    detail_records: list[dict[str, Any]] = []
    if missing_detail_tickers:
        logger.info("Fetching ticker details (SIC/shares) for %d tickers", len(missing_detail_tickers))
        done_det = 0

        def _fetch_detail(t: str) -> dict[str, Any] | None:
            res = client.get_ticker_detail(t)
            if not res:
                return None
            return {
                "ticker": t,
                "sic_code": res.get("sic_code"),
                "sic_description": res.get("sic_description"),
                "ticker_root": res.get("ticker_root"),
                "list_date": res.get("list_date"),
                "detail_market_cap": res.get("market_cap"),
                "weighted_shares_outstanding": res.get("weighted_shares_outstanding"),
                "share_class_shares_outstanding": res.get("share_class_shares_outstanding"),
                "total_employees": res.get("total_employees"),
                "detail_cik": res.get("cik"),
            }

        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            futures = [pool.submit(_fetch_detail, t) for t in missing_detail_tickers]
            for fut in as_completed(futures):
                rec = fut.result()
                done_det += 1
                if done_det % 250 == 0 or done_det == len(missing_detail_tickers):
                    frac = 0.52 + 0.18 * (done_det / max(len(missing_detail_tickers), 1))
                    _report(f"Fetched SIC details for {done_det}/{len(missing_detail_tickers)} tickers...", frac)
                if rec is not None:
                    detail_records.append(rec)

    if detail_records:
        new_det_df = pd.DataFrame(detail_records)
        if not existing_details.empty:
            details_df = pd.concat([existing_details, new_det_df], ignore_index=True)
            details_df = details_df.drop_duplicates(subset=["ticker"], keep="last")
        else:
            details_df = new_det_df
        details_df.to_parquet(details_path, index=False)
    else:
        details_df = existing_details

    # Merge reference + details + GICS sector
    if not details_df.empty:
        tickers_merged = tickers_df.merge(details_df, on="ticker", how="left")
        # Backfill missing CIK from detail
        empty_cik = tickers_merged["cik"].fillna("").astype(str).str.strip() == ""
        if "detail_cik" in tickers_merged.columns:
            tickers_merged.loc[empty_cik, "cik"] = (
                tickers_merged.loc[empty_cik, "detail_cik"].fillna("").astype(str).str.strip()
            )
            tickers_merged = tickers_merged.drop(columns=["detail_cik"])
    else:
        tickers_merged = tickers_df.copy()
        for col in (
            "sic_code",
            "sic_description",
            "ticker_root",
            "list_date",
            "detail_market_cap",
            "weighted_shares_outstanding",
            "share_class_shares_outstanding",
            "total_employees",
        ):
            tickers_merged[col] = np.nan

    tickers_merged["gics_sector"] = map_series_to_gics(
        tickers_merged["sic_code"],
        tickers=tickers_merged["ticker"],
        names=tickers_merged["name"],
        sic_descriptions=tickers_merged["sic_description"],
    )
    tickers_merged.to_parquet(data_dir / "tickers.parquet", index=False)

    def _fetch_chunked(
        fetch_fn: Callable[[date, date], list[dict[str, Any]]],
        chunks: list[tuple[date, date]],
        label: str,
        frac_start: float,
        frac_end: float,
    ) -> list[dict[str, Any]]:
        if not chunks:
            return []
        rows_all: list[dict[str, Any]] = []
        done = 0
        total = len(chunks)
        n_workers = min(12, max(1, config.max_workers), total)
        step = max(1, total // 6)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(fetch_fn, s, e) for s, e in chunks]
            for fut in as_completed(futs):
                rows_all.extend(fut.result())
                done += 1
                if done % step == 0 or done == total:
                    frac = frac_start + (frac_end - frac_start) * (done / total)
                    _report(f"Fetched {label}: {done}/{total} date chunks ({len(rows_all):,} raw rows)...", frac)
        return rows_all

    backfilled_from: dict[str, str] = {} if force_refresh else dict(manifest.get("backfilled_from", {}))

    def _missing_chunks(
        table_key: str,
        existing_df: pd.DataFrame,
        date_col: str,
        req_start: date,
        req_end: date,
        chunk_days: int,
        overlap_days: int = 14,
    ) -> list[tuple[date, date]]:
        """Compute both historical backfill chunks (if req_start moved earlier) and forward incremental chunks."""
        if existing_df.empty or date_col not in existing_df.columns:
            return _date_chunks(req_start, req_end, chunk_days=chunk_days)

        dt_series = pd.to_datetime(existing_df[date_col], errors="coerce").dropna()
        if dt_series.empty:
            return _date_chunks(req_start, req_end, chunk_days=chunk_days)

        min_dt = dt_series.min().date()
        max_dt = dt_series.max().date()
        chunks: list[tuple[date, date]] = []

        prev_bf_str = backfilled_from.get(table_key)
        prev_bf = date.fromisoformat(prev_bf_str) if prev_bf_str else min_dt
        effective_covered_start = min(min_dt, prev_bf)

        # Backfill older gap if caller requested an earlier start_date than previously covered
        if req_start < effective_covered_start - timedelta(days=15):
            bf_end = min(effective_covered_start + timedelta(days=overlap_days), req_end)
            if req_start <= bf_end:
                chunks.extend(_date_chunks(req_start, bf_end, chunk_days=chunk_days))

        # Forward incremental refresh at the tail
        fwd_start = max(req_start, max_dt - timedelta(days=overlap_days))
        if fwd_start <= req_end:
            chunks.extend(_date_chunks(fwd_start, req_end, chunk_days=chunk_days))

        return chunks

    # ------------------------------------------------------------------
    # 5. Dividends & Splits (parallel chunked + bidirectional incremental, bounded <= end_date)
    # ------------------------------------------------------------------
    _report("Fetching dividends (parallel date chunks)...", 0.72)
    div_path = data_dir / "dividends.parquet"
    existing_div = pd.read_parquet(div_path) if (div_path.exists() and not force_refresh) else pd.DataFrame()
    div_req_start = start_date - timedelta(days=30)
    div_chunks = _missing_chunks("dividends", existing_div, "ex_dividend_date", div_req_start, end_date, chunk_days=60, overlap_days=30)
    div_rows = _fetch_chunked(client.get_dividends, div_chunks, "dividends", 0.72, 0.76)
    new_div = pd.DataFrame(div_rows)
    if not new_div.empty:
        new_div["ticker"] = new_div["ticker"].astype(str).str.strip().str.upper()
        new_div = new_div[new_div["ticker"].isin(eligible_ticker_set)].copy()
        new_div["ex_dividend_date"] = pd.to_datetime(new_div["ex_dividend_date"], errors="coerce")
        new_div["cash_amount"] = pd.to_numeric(new_div["cash_amount"], errors="coerce")
        new_div = new_div.dropna(subset=["ticker", "ex_dividend_date", "cash_amount"])
        new_div = new_div[new_div["ex_dividend_date"] <= pd.Timestamp(end_date)]
    if not existing_div.empty and not new_div.empty:
        div_df = pd.concat([existing_div, new_div], ignore_index=True)
    elif not new_div.empty:
        div_df = new_div
    else:
        div_df = existing_div if not existing_div.empty else pd.DataFrame(
            columns=["ticker", "ex_dividend_date", "cash_amount", "dividend_type", "currency"]
        )
    if not div_df.empty and "id" in div_df.columns:
        div_df = div_df.drop_duplicates(subset=["id"], keep="last")
    div_df = div_df.reset_index(drop=True)
    div_df.to_parquet(div_path, index=False)
    backfilled_from["dividends"] = min(div_req_start.isoformat(), backfilled_from.get("dividends", div_req_start.isoformat()))

    _report("Fetching stock splits (parallel date chunks)...", 0.76)
    split_path = data_dir / "splits.parquet"
    existing_spl = pd.read_parquet(split_path) if (split_path.exists() and not force_refresh) else pd.DataFrame()
    spl_req_start = start_date - timedelta(days=30)
    spl_chunks = _missing_chunks("splits", existing_spl, "execution_date", spl_req_start, end_date, chunk_days=180, overlap_days=30)
    split_rows = _fetch_chunked(client.get_splits, spl_chunks, "splits", 0.76, 0.78)
    new_spl = pd.DataFrame(split_rows)
    if not new_spl.empty:
        new_spl["ticker"] = new_spl["ticker"].astype(str).str.strip().str.upper()
        new_spl = new_spl[new_spl["ticker"].isin(eligible_ticker_set)].copy()
        new_spl["execution_date"] = pd.to_datetime(new_spl["execution_date"], errors="coerce")
        new_spl["split_from"] = pd.to_numeric(new_spl["split_from"], errors="coerce")
        new_spl["split_to"] = pd.to_numeric(new_spl["split_to"], errors="coerce")
        new_spl = new_spl.dropna(subset=["ticker", "execution_date", "split_from", "split_to"])
        new_spl = new_spl[
            (new_spl["execution_date"] <= pd.Timestamp(end_date))
            & (new_spl["split_from"] > 0)
            & (new_spl["split_to"] > 0)
        ]
    if not existing_spl.empty and not new_spl.empty:
        split_df = pd.concat([existing_spl, new_spl], ignore_index=True)
    elif not new_spl.empty:
        split_df = new_spl
    else:
        split_df = existing_spl if not existing_spl.empty else pd.DataFrame(
            columns=["ticker", "execution_date", "split_from", "split_to"]
        )
    if not split_df.empty and "id" in split_df.columns:
        split_df = split_df.drop_duplicates(subset=["id"], keep="last")
    split_df = split_df.reset_index(drop=True)
    split_df.to_parquet(split_path, index=False)
    backfilled_from["splits"] = min(spl_req_start.isoformat(), backfilled_from.get("splits", spl_req_start.isoformat()))

    # ------------------------------------------------------------------
    # 6. PIT Balance Sheets & Income Statements (parallel filing_date chunks)
    # ------------------------------------------------------------------
    _report("Fetching PIT balance sheets (filing_date)...", 0.78)
    bs_path = data_dir / "balance_sheets.parquet"
    existing_bs = pd.read_parquet(bs_path) if (bs_path.exists() and not force_refresh) else pd.DataFrame()
    bs_req_start = max(fund_start, date(2009, 1, 1)) if fund_start < date(2009, 1, 1) else fund_start
    bs_chunks = _missing_chunks("balance_sheets", existing_bs, "filing_date", bs_req_start, end_date, chunk_days=90, overlap_days=14)
    bs_rows_all = _fetch_chunked(client.get_balance_sheets, bs_chunks, "balance sheets", 0.78, 0.84)

    new_bs = _explode_financial_rows(bs_rows_all, BS_KEEP_COLS)
    if not new_bs.empty:
        new_bs = new_bs[new_bs["ticker"].isin(eligible_ticker_set)]
    if not existing_bs.empty and not new_bs.empty:
        bs_df = pd.concat([existing_bs, new_bs], ignore_index=True)
        bs_df = bs_df.drop_duplicates(subset=["ticker", "period_end", "filing_date", "timeframe"], keep="last")
    elif not new_bs.empty:
        bs_df = new_bs
    else:
        bs_df = existing_bs
    bs_df.to_parquet(bs_path, index=False)
    backfilled_from["balance_sheets"] = min(bs_req_start.isoformat(), backfilled_from.get("balance_sheets", bs_req_start.isoformat()))

    _report("Fetching PIT income statements (filing_date)...", 0.85)
    is_path = data_dir / "income_statements.parquet"
    existing_is = pd.read_parquet(is_path) if (is_path.exists() and not force_refresh) else pd.DataFrame()
    is_req_start = max(fund_start, date(2009, 1, 1)) if fund_start < date(2009, 1, 1) else fund_start
    is_chunks = _missing_chunks("income_statements", existing_is, "filing_date", is_req_start, end_date, chunk_days=90, overlap_days=14)
    is_rows_all = _fetch_chunked(client.get_income_statements, is_chunks, "income statements", 0.85, 0.91)

    new_is = _explode_financial_rows(is_rows_all, IS_KEEP_COLS)
    if not new_is.empty:
        new_is = new_is[new_is["ticker"].isin(eligible_ticker_set)]
    if not existing_is.empty and not new_is.empty:
        is_df = pd.concat([existing_is, new_is], ignore_index=True)
        is_df = is_df.drop_duplicates(subset=["ticker", "period_end", "filing_date", "timeframe"], keep="last")
    elif not new_is.empty:
        is_df = new_is
    else:
        is_df = existing_is
    is_df.to_parquet(is_path, index=False)
    backfilled_from["income_statements"] = min(is_req_start.isoformat(), backfilled_from.get("income_statements", is_req_start.isoformat()))

    # ------------------------------------------------------------------
    # 7. Short Interest (FINRA bi-monthly; Massive history starts late 2017)
    # ------------------------------------------------------------------
    _report("Fetching FINRA short interest & days-to-cover...", 0.92)
    si_path = data_dir / "short_interest.parquet"
    existing_si = pd.read_parquet(si_path) if (si_path.exists() and not force_refresh) else pd.DataFrame()
    si_req_start = max(start_date - timedelta(days=90), date(2017, 10, 1))
    si_chunks = _missing_chunks("short_interest", existing_si, "settlement_date", si_req_start, end_date, chunk_days=60, overlap_days=30)
    si_rows_all = _fetch_chunked(client.get_short_interest, si_chunks, "short interest", 0.92, 0.96)

    new_si = pd.DataFrame(si_rows_all)
    if not new_si.empty:
        new_si["ticker"] = new_si["ticker"].astype(str).str.strip().str.upper()
        new_si = new_si[new_si["ticker"].isin(eligible_ticker_set)].copy()
        new_si["settlement_date"] = pd.to_datetime(new_si["settlement_date"], errors="coerce")
        for col in ("short_interest", "avg_daily_volume", "days_to_cover"):
            if col in new_si.columns:
                new_si[col] = pd.to_numeric(new_si[col], errors="coerce")
        new_si = new_si.dropna(subset=["ticker", "settlement_date"])
    if not existing_si.empty and not new_si.empty:
        si_df = pd.concat([existing_si, new_si], ignore_index=True)
        si_df = si_df.drop_duplicates(subset=["ticker", "settlement_date"], keep="last")
    elif not new_si.empty:
        si_df = new_si
    else:
        si_df = existing_si if not existing_si.empty else pd.DataFrame(
            columns=["ticker", "settlement_date", "short_interest", "avg_daily_volume", "days_to_cover"]
        )
    si_df.to_parquet(si_path, index=False)
    backfilled_from["short_interest"] = min(si_req_start.isoformat(), backfilled_from.get("short_interest", si_req_start.isoformat()))

    # ------------------------------------------------------------------
    # 8. Treasury Yields (daily risk-free rate)
    # ------------------------------------------------------------------
    _report("Fetching US Treasury yields...", 0.97)
    tsy_rows = client.get_treasury_yields(start_date - timedelta(days=30), end_date)
    tsy_df = pd.DataFrame(tsy_rows)
    if not tsy_df.empty:
        tsy_df["date"] = pd.to_datetime(tsy_df["date"], errors="coerce")
        for col in tsy_df.columns:
            if col != "date":
                tsy_df[col] = pd.to_numeric(tsy_df[col], errors="coerce")
        tsy_df = tsy_df.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
        tsy_df = tsy_df.sort_values("date").reset_index(drop=True)
    else:
        tsy_df = pd.DataFrame(columns=["date", "yield_3_month", "yield_1_month", "yield_1_year", "yield_10_year"])
    tsy_df.to_parquet(data_dir / "treasury_yields.parquet", index=False)

    # ------------------------------------------------------------------
    # Save manifest
    # ------------------------------------------------------------------
    manifest = {
        "updated_utc": datetime.utcnow().isoformat() + "Z",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "lookback_years": config.lookback_years,
        "include_adrs": config.include_adrs,
        "include_inactive": config.include_inactive,
        "prices_include_inactive": bool(config.include_inactive or manifest.get("prices_include_inactive", False)),
        "backfilled_from": backfilled_from,
        "empty_price_dates": sorted(empty_days),
        "counts": {
            "tickers": int(len(tickers_merged)),
            "ticker_details": int(len(details_df)),
            "prices_rows": int(len(prices_df)),
            "trading_days": int(prices_df["date"].nunique()) if not prices_df.empty else 0,
            "dividends": int(len(div_df)),
            "splits": int(len(split_df)),
            "ratios": int(len(ratios_df)),
            "balance_sheets": int(len(bs_df)),
            "income_statements": int(len(is_df)),
            "short_interest": int(len(si_df)),
            "treasury_yields": int(len(tsy_df)),
        },
    }
    _save_manifest(data_dir, manifest)
    _report("Massive data ingestion complete.", 1.0)
    return manifest
