"""Estimation-universe and coverage-universe construction with multi-class and wash-sale grouping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import UniverseConfig


@dataclass
class UniverseMasks:
    """Dynamic daily masks for estimation and coverage universes plus static ticker metadata."""

    estimation_mask: pd.DataFrame  # (date x ticker) bool
    coverage_mask: pd.DataFrame    # (date x ticker) bool
    adv_usd_21d: pd.DataFrame      # (date x ticker) float64
    metadata: pd.DataFrame         # indexed by ticker


def assign_wash_sale_groups(tickers_df: pd.DataFrame) -> pd.Series:
    """Assign IRS §1091 wash-sale group identifiers using SEC CIK (fallback ticker_root / ticker).

    Securities sharing the same SEC CIK (e.g. GOOG & GOOGL, BRK.A & BRK.B, FOX & FOXA) receive
    identical `wash_sale_group_id` values so tax-loss harvesting excludes substantially identical
    share classes of the same issuer.
    """
    df = tickers_df.copy()
    tickers = df["ticker"].astype(str).str.strip().str.upper()
    ciks = df.get("cik", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    roots = df.get("ticker_root", pd.Series("", index=df.index)).fillna("").astype(str).str.strip().str.upper()

    # Count how many tickers share each non-empty root
    root_counts = roots.value_counts()

    groups: list[str] = []
    for t, cik, root in zip(tickers, ciks, roots):
        digits = "".join(ch for ch in cik if ch.isdigit())
        if digits and int(digits) > 0:
            groups.append(f"CIK:{digits.zfill(10)}")
        elif root and root_counts.get(root, 0) > 1:
            groups.append(f"ROOT:{root}")
        else:
            groups.append(f"TICKER:{t}")

    return pd.Series(groups, index=df.index, name="wash_sale_group_id")


def build_universe(
    tickers_df: pd.DataFrame,
    close: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    pit_mcap: pd.DataFrame,
    returns: pd.DataFrame,
    config: UniverseConfig,
    raw_close: pd.DataFrame | None = None,
    mcap_is_proxied: pd.DataFrame | None = None,
) -> UniverseMasks:
    """Construct daily lag-1 estimation and coverage masks across US equities.

    When `raw_close` (unadjusted historical price) is provided, minimum-price filters
    are evaluated on `raw_close` so reverse-split penny stocks cannot bypass price floors.
    """
    tdf = tickers_df.copy()
    tdf["ticker"] = tdf["ticker"].astype(str).str.strip().str.upper()
    tdf = tdf.drop_duplicates("ticker", keep="first")

    # Filter by exchange and security type
    if "primary_exchange" in tdf.columns and config.exchanges:
        ex_set = set(config.exchanges)
        ex_vals = tdf["primary_exchange"].fillna("").astype(str).str.upper()
        # Keep rows matching allowed exchanges (or missing exchange only if in custom_tickers)
        tdf = tdf[ex_vals.isin(ex_set) | (ex_vals == "")].copy()

    if "type" in tdf.columns:
        allowed_types = {"CS", "ADRC"} if config.include_adrs else {"CS"}
        type_vals = tdf["type"].fillna("CS").astype(str).str.upper()
        tdf = tdf[type_vals.isin(allowed_types)].copy()

    if config.custom_tickers:
        custom_set = {t.strip().upper() for t in config.custom_tickers if t and str(t).strip()}
        tdf = tdf[tdf["ticker"].isin(custom_set)].copy()

    # Intersect with available price columns
    available = [t for t in tdf["ticker"].tolist() if t in close.columns]
    tdf = tdf[tdf["ticker"].isin(available)].copy().reset_index(drop=True)
    tdf["wash_sale_group_id"] = assign_wash_sale_groups(tdf)

    # Mark multi-class issuers
    grp_counts = tdf["wash_sale_group_id"].value_counts()
    tdf["wash_sale_group_size"] = tdf["wash_sale_group_id"].map(grp_counts).astype(int)

    meta = tdf.set_index("ticker")
    cols = pd.Index(meta.index)

    price_for_filter = raw_close if raw_close is not None else close
    close_sub = price_for_filter.reindex(columns=cols)
    dv_sub = dollar_volume.reindex(columns=cols)
    mcap_sub = pit_mcap.reindex(columns=cols)
    ret_sub = returns.reindex(columns=cols)

    # Lag-1 eligibility inputs (strictly causal: membership for day t uses data through t-1)
    adv_21d = dv_sub.rolling(21, min_periods=5).mean()
    lag_close = close_sub.shift(1)
    lag_mcap = mcap_sub.shift(1)
    lag_adv = adv_21d.shift(1)
    obs_count = ret_sub.notna().cumsum().shift(1).fillna(0)

    # Coverage universe eligibility
    cov_base = (
        ret_sub.notna()
        & (lag_close >= config.cov_min_price_usd)
        & (lag_mcap >= config.cov_min_market_cap_usd)
        & (lag_adv >= config.cov_min_adv_usd)
        & (obs_count >= max(10, min(20, config.min_history_days)))
    )

    # Estimation universe eligibility (proxied-MCap names excluded from estimation regression per statutory / A-14)
    prox_df = mcap_is_proxied if mcap_is_proxied is not None else pit_mcap.attrs.get("mcap_is_proxied")
    if prox_df is not None and isinstance(prox_df, pd.DataFrame) and not prox_df.empty:
        prox_sub = prox_df.reindex(index=close_sub.index, columns=cols).fillna(False).astype(bool)
        lag_proxied = prox_sub.shift(1, fill_value=False).astype(bool)
        meta["mcap_is_proxied"] = prox_sub.any(axis=0).reindex(meta.index).fillna(False).astype(bool)
    else:
        lag_proxied = pd.DataFrame(False, index=close_sub.index, columns=cols, dtype=bool)
        meta["mcap_is_proxied"] = False

    est_base = (
        cov_base
        & (~lag_proxied)
        & (lag_close >= config.est_min_price_usd)
        & (lag_mcap >= config.est_min_market_cap_usd)
        & (lag_adv >= config.est_min_adv_usd)
        & (obs_count >= config.min_history_days)
    )

    # Deduplicate multi-share-class issuers in ESTIMATION universe (keep highest-ADV class per CIK group)
    multi_groups = meta[meta["wash_sale_group_size"] > 1].groupby("wash_sale_group_id").groups
    if multi_groups:
        est_arr = est_base.to_numpy(copy=True)
        adv_arr = lag_adv.fillna(0.0).to_numpy()
        col_to_idx = {t: i for i, t in enumerate(cols)}
        for grp_tickers in multi_groups.values():
            idxs = [col_to_idx[t] for t in grp_tickers if t in col_to_idx]
            if len(idxs) < 2:
                continue
            sub_est = est_arr[:, idxs]
            multi_active = sub_est.sum(axis=1) > 1
            if not np.any(multi_active):
                continue
            sub_adv = np.where(sub_est, adv_arr[:, idxs], -1.0)
            best_local = np.argmax(sub_adv, axis=1)
            rows_idx = np.where(multi_active)[0]
            for r in rows_idx:
                keep_col = idxs[int(best_local[r])]
                for c in idxs:
                    if c != keep_col:
                        est_arr[r, c] = False
        est_base = pd.DataFrame(est_arr, index=est_base.index, columns=est_base.columns)

    # Apply max-stock cap by lag-1 market cap if exceeded
    def _cap_by_mcap(mask_df: pd.DataFrame, max_stocks: int) -> pd.DataFrame:
        if max_stocks <= 0 or mask_df.shape[1] <= max_stocks:
            return mask_df
        mcap_masked = lag_mcap.where(mask_df)
        ranks = mcap_masked.rank(axis=1, ascending=False, method="first")
        return mask_df & (ranks <= max_stocks)

    cov_mask = _cap_by_mcap(cov_base, config.cov_max_stocks)
    est_mask = _cap_by_mcap(est_base, config.est_max_stocks) & cov_mask

    return UniverseMasks(
        estimation_mask=est_mask,
        coverage_mask=cov_mask,
        adv_usd_21d=adv_21d,
        metadata=meta,
    )
