"""Two-sided tax-lot engine (long & short lots), IRC §1222 holding periods, §1259 constructive sales, and §1091 wash-sale partial disallowance."""

from __future__ import annotations

import calendar
import io
from dataclasses import dataclass, field, replace
from datetime import date, time as dt_time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import AccountType, TaxConfig
from .data_loader import (
    RiskModelData,
    _clean_numeric_series,
    _find_col,
    _find_col_exact,
    _read_csv_flexible,
    parse_bool_flag,
)


# ------------------------------------------------------------------
# IRC §1222 / Rev. Rul. 66-7 Exact Calendar-Year Holding Period Rules
# ------------------------------------------------------------------
def anniversary_date(acquired_date: date) -> date:
    """Return the exact 1-year calendar anniversary date under IRC §1222 and Rev. Rul. 66-7.

    Month-end rule (Rev. Rul. 66-7; Caspe v. United States, 694 F.2d 1116):
    a lot acquired on the last day of a month reaches its 1-year anniversary on the last
    day of that same month in the following year (e.g., 2024-02-29 -> 2025-02-28 and
    2023-02-28 -> 2024-02-29), becoming long-term on the day after (March 1).
    """
    next_year = acquired_date.year + 1
    last_day_acq_month = calendar.monthrange(acquired_date.year, acquired_date.month)[1]
    if acquired_date.day == last_day_acq_month:
        last_day_next_month = calendar.monthrange(next_year, acquired_date.month)[1]
        return date(next_year, acquired_date.month, last_day_next_month)
    return date(next_year, acquired_date.month, acquired_date.day)


def is_long_term(acquired_date: date, sale_date: date) -> bool:
    """True iff held for MORE than one calendar year, counted starting the day after acquisition (IRC §1222)."""
    return sale_date > anniversary_date(acquired_date)


def days_until_long_term(acquired_date: date, as_of_date: date) -> int:
    """Calendar days remaining until `as_of_date` strictly exceeds the 1-year anniversary (0 if already LT)."""
    if is_long_term(acquired_date, as_of_date):
        return 0
    first_lt_day = anniversary_date(acquired_date) + timedelta(days=1)
    return max(0, (first_lt_day - as_of_date).days)


@dataclass
class ReplacementLot:
    """Replacement lot (or §1091(e)(1) sale trigger) within the 61-day IRS §1091 window for exact share matching."""

    lot_id: str
    ticker: str
    wash_sale_group_id: str
    side: str               # "LONG" (buy) or "SHORT" (short open or §1091(e)(1) long-sale trigger)
    acquired_date: date
    shares: float
    cost_basis: float
    account_id: str = "DEFAULT"
    account_type: str = AccountType.TAXABLE.value
    trigger_type: str = "REPLACEMENT"  # "REPLACEMENT" or "LONG_SELL_1091E1"
    acquired_time: str | None = None   # Optional normalized HH:MM:SS time of day (P4 / statutory item 4)

    @property
    def is_ira(self) -> bool:
        return self.account_type.upper() in {
            AccountType.IRA.value,
            AccountType.ROTH_IRA.value,
            AccountType.TAX_EXEMPT.value,
        }


@dataclass
class TaxLotBook:
    """Prepared, risk-model-aligned two-sided (LONG + SHORT) tax-lot ledger ready for conic optimization."""

    lots_df: pd.DataFrame                    # Combined LONG + SHORT lots (for inspection/summary)
    long_lots_df: pd.DataFrame               # side == "LONG", reset index 0..M_L-1
    short_lots_df: pd.DataFrame              # side == "SHORT", reset index 0..M_S-1
    initial_long_weights: np.ndarray         # (N,) nonneg long weights from long lots
    initial_short_weights: np.ndarray        # (N,) nonneg short weight magnitudes from short lots
    initial_weights: np.ndarray              # (N,) net = initial_long_weights - initial_short_weights
    nav_usd: float
    as_of_date: date
    account_id: str = "DEFAULT"
    account_type: str = AccountType.TAXABLE.value

    # 30-day AFTER lookback locks (prior loss sales -> block buys; prior short loss covers -> block new shorts)
    lookback_blocked_tickers: set[str] = field(default_factory=set)
    lookback_blocked_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    lookback_short_blocked_tickers: set[str] = field(default_factory=set)
    lookback_short_blocked_groups: dict[str, dict[str, Any]] = field(default_factory=dict)

    # 30-day BEFORE replacement pools (still-held buys / short-opens in [as_of-30d, as_of]) for partial disallowance
    prior_long_replacements: list[ReplacementLot] = field(default_factory=list)
    prior_short_replacements: list[ReplacementLot] = field(default_factory=list)
    prior_long_replacement_weight_by_cik: dict[str, float] = field(default_factory=dict)
    prior_short_replacement_weight_by_cik: dict[str, float] = field(default_factory=dict)
    prior_ira_replacement_ciks: set[str] = field(default_factory=set)

    # IRC §1259 constructive-sale blocks (ticker -> reason dict)
    cs_block_new_shorts: dict[str, dict[str, Any]] = field(default_factory=dict)
    cs_block_new_longs: dict[str, dict[str, Any]] = field(default_factory=dict)

    unmapped_tickers: list[str] = field(default_factory=list)
    sha256: str | None = None
    recent_sales_sha256: str | None = None
    is_synthetic_lots: bool = False

    @property
    def n_lots(self) -> int:
        return len(self.lots_df)

    @property
    def n_long_lots(self) -> int:
        return len(self.long_lots_df)

    @property
    def n_short_lots(self) -> int:
        return len(self.short_lots_df)

    @property
    def has_lots(self) -> bool:
        return len(self.lots_df) > 0

    @property
    def has_long_lots(self) -> bool:
        return len(self.long_lots_df) > 0

    @property
    def has_short_lots(self) -> bool:
        return len(self.short_lots_df) > 0

    def loss_cik_groups(self) -> dict[str, list[int]]:
        """Map wash_sale_group_id -> list of long_lots_df row indices carrying an unrealized loss."""
        if self.long_lots_df.empty:
            return {}
        loss_df = self.long_lots_df[self.long_lots_df["is_loss"]]
        out: dict[str, list[int]] = {}
        for idx, ws in zip(loss_df.index.tolist(), loss_df["wash_sale_group_id"].tolist()):
            out.setdefault(str(ws), []).append(int(idx))
        return out

    def short_loss_cik_groups(self) -> dict[str, list[int]]:
        """Map wash_sale_group_id -> list of short_lots_df row indices carrying an unrealized loss."""
        if self.short_lots_df.empty:
            return {}
        loss_df = self.short_lots_df[self.short_lots_df["is_loss"]]
        out: dict[str, list[int]] = {}
        for idx, ws in zip(loss_df.index.tolist(), loss_df["wash_sale_group_id"].tolist()):
            out.setdefault(str(ws), []).append(int(idx))
        return out

    def embedded_summary(self) -> dict[str, float]:
        if self.lots_df.empty:
            return {
                "total_mv_usd": 0.0,
                "total_basis_usd": 0.0,
                "total_unrealized_gain_usd": 0.0,
                "st_unrealized_gain_usd": 0.0,
                "st_unrealized_loss_usd": 0.0,
                "lt_unrealized_gain_usd": 0.0,
                "lt_unrealized_loss_usd": 0.0,
                "long_unrealized_loss_usd": 0.0,
                "short_unrealized_loss_usd": 0.0,
                "harvestable_loss_usd": 0.0,
                "n_lots": 0,
                "n_long_lots": 0,
                "n_short_lots": 0,
                "n_loss_lots": 0,
            }
        df = self.lots_df
        st = df[df["term"] == "ST"]["unrealized_gain_usd"]
        lt = df[df["term"] == "LT"]["unrealized_gain_usd"]
        harv = df[df["harvest_eligible"]]["unrealized_gain_usd"]
        long_u = df[df["side"] == "LONG"]["unrealized_gain_usd"]
        short_u = df[df["side"] == "SHORT"]["unrealized_gain_usd"]
        return {
            "total_mv_usd": float(df["market_value_usd"].sum()),
            "total_basis_usd": float((df["shares"] * df["cost_basis"]).sum()),
            "total_unrealized_gain_usd": float(df["unrealized_gain_usd"].sum()),
            "st_unrealized_gain_usd": float(st[st > 0].sum()),
            "st_unrealized_loss_usd": float(st[st < 0].sum()),
            "lt_unrealized_gain_usd": float(lt[lt > 0].sum()),
            "lt_unrealized_loss_usd": float(lt[lt < 0].sum()),
            "long_unrealized_loss_usd": float(long_u[long_u < 0].sum()),
            "short_unrealized_loss_usd": float(short_u[short_u < 0].sum()),
            "harvestable_loss_usd": float(harv[harv < 0].sum()),
            "n_lots": int(len(df)),
            "n_long_lots": int(len(self.long_lots_df)),
            "n_short_lots": int(len(self.short_lots_df)),
            "n_loss_lots": int(df["is_loss"].sum()),
        }


def resolve_lookback_wash_sale_locks(
    recent_loss_sales: pd.DataFrame | None,
    risk_data: RiskModelData,
    as_of_date: date,
    window_days: int = 30,
) -> tuple[set[str], dict[str, dict[str, Any]]]:
    """Resolve recent LONG loss sales within 30 calendar days to all covered tickers in the same CIK group."""
    blocked_tickers, blocked_groups, _, _ = resolve_lookback_locks_two_sided(
        recent_loss_sales=recent_loss_sales,
        recent_trades=None,
        risk_data=risk_data,
        as_of_date=as_of_date,
        window_days=window_days,
    )
    return blocked_tickers, blocked_groups


def resolve_lookback_locks_two_sided(
    recent_loss_sales: pd.DataFrame | None,
    recent_trades: pd.DataFrame | None,
    risk_data: RiskModelData,
    as_of_date: date,
    window_days: int = 30,
) -> tuple[set[str], dict[str, dict[str, Any]], set[str], dict[str, dict[str, Any]]]:
    """Resolve both LONG loss sales (-> block buys) and SHORT loss covers (-> block new shorts) in prior 30d."""
    long_tickers: set[str] = set()
    long_groups: dict[str, dict[str, Any]] = {}
    short_tickers: set[str] = set()
    short_groups: dict[str, dict[str, Any]] = {}

    ws_series = pd.Series(risk_data.wash_sale_group_id, index=risk_data.tickers)
    group_to_tickers: dict[str, list[str]] = {}
    for t, ws in ws_series.items():
        group_to_tickers.setdefault(str(ws), []).append(str(t))

    def _register(ticker: str, sale_d: date, side: str, source_lbl: str, acc_id: str = "DEFAULT") -> None:
        days_ago = (as_of_date - sale_d).days
        if not (0 <= days_ago <= window_days):
            return
        if ticker in ws_series.index:
            ws_id = str(ws_series.loc[ticker])
            peers = group_to_tickers.get(ws_id, [ticker])
        else:
            ws_id = f"TICKER:{ticker}"
            peers = [ticker]
        expires = (sale_d + timedelta(days=window_days)).isoformat()
        target_set = short_tickers if side == "SHORT" else long_tickers
        target_map = short_groups if side == "SHORT" else long_groups
        target_set.update(peers)
        prev = target_map.get(ws_id)
        if prev is None or expires > prev["lockout_expires"]:
            target_map[ws_id] = {
                "wash_sale_group_id": ws_id,
                "trigger_ticker": ticker,
                "side": side,
                "account_id": acc_id,
                "sale_date": sale_d.isoformat(),
                "lockout_expires": expires,
                "blocked_tickers": sorted(peers),
                "source": source_lbl,
            }

    if recent_loss_sales is not None and not recent_loss_sales.empty:
        for _, row in recent_loss_sales.iterrows():
            t = str(row["ticker"]).strip().upper()
            try:
                sale_d = date.fromisoformat(str(row["sale_date"])[:10])
            except Exception:
                continue
            raw_side = str(row.get("side", "LONG")).strip().upper() if "side" in row else "LONG"
            side = "SHORT" if "SHORT" in raw_side else "LONG"
            acc = str(row.get("account_id", "DEFAULT")) if "account_id" in row else "DEFAULT"
            _register(t, sale_d, side, "30d_lookback_loss_sale", acc)

    if recent_trades is not None and not recent_trades.empty:
        for _, row in recent_trades.iterrows():
            side_raw = str(row.get("side", "")).strip().upper()
            t = str(row.get("ticker", "")).strip().upper()
            try:
                td = date.fromisoformat(str(row.get("trade_date", ""))[:10])
            except Exception:
                continue
            acc = str(row.get("account_id", "DEFAULT"))
            if side_raw in {"SELL_LOSS", "LONG_LOSS_SALE", "LOSS_SALE"}:
                _register(t, td, "LONG", "30d_lookback_loss_sale", acc)
            elif side_raw in {"SHORT_COVER_LOSS", "COVER_LOSS", "SHORT_LOSS"}:
                _register(t, td, "SHORT", "30d_lookback_short_loss_cover", acc)

    return long_tickers, long_groups, short_tickers, short_groups


def parse_time_of_day(val: Any, *, column: str = "acquired_time", row_ref: Any = None) -> str | None:
    """Parse an optional time-of-day value (`HH:MM` or `HH:MM:SS`) into normalized `HH:MM:SS`, or None if blank."""
    if val is None:
        return None
    if isinstance(val, dt_time):
        return f"{val.hour:02d}:{val.minute:02d}:{val.second:02d}"
    if isinstance(val, (float, np.floating)):
        if np.isnan(float(val)):
            return None
        raise ValueError(f"Invalid time value {val!r} in column '{column}' (row {row_ref}); expected HH:MM or HH:MM:SS.")
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    s = str(val).strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid time value {val!r} in column '{column}' (row {row_ref}); expected HH:MM or HH:MM:SS.")
    hh = int(parts[0])
    mm = int(parts[1])
    ss = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise ValueError(f"Out-of-range time value {val!r} in column '{column}' (row {row_ref}); expected HH:MM or HH:MM:SS.")
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def replacement_sort_key(rep: ReplacementLot) -> tuple[date, str, str, str]:
    """Canonical ordering key for replacements: (acquired_date, acquired_time, account_id, lot_id) (P4 / statutory item 4)."""
    return (rep.acquired_date, rep.acquired_time or "", rep.account_id, rep.lot_id)


def resolve_row_account_id(
    row: pd.Series | dict[str, Any],
    *,
    default_account_id: str | None = None,
    require_column: bool = False,
    row_index: Any = None,
    source_label: str = "input",
    col_name: str | None = None,
) -> str:
    """Read and validate `account_id` from a tax-lot, recent-trades, or recent-loss-sales row (M1 / statutory item 1 / A-9).

    - Column present with NaN, None, pandas NA, or empty/whitespace-only string: raise ValueError naming
      the row's lot_id (or index), ticker, and date.
    - Column absent and `require_column=True` (household history): raise ValueError.
    - Column absent and `require_column=False` (single-account run): return `default_account_id`.
    """
    keys = list(row.index) if isinstance(row, pd.Series) else list(row.keys())
    acc_key = col_name if (col_name is not None and col_name in keys) else _find_col_exact(keys, ("account_id", "account"))

    def _row_desc() -> str:
        lid_k = _find_col_exact(keys, ("lot_id", "lot", "id"))
        lid_v = row.get(lid_k) if lid_k is not None else None
        lid_s = str(lid_v).strip() if (lid_v is not None and pd.notna(lid_v) and str(lid_v).strip()) else f"row {row_index}"
        t_k = _find_col(keys, ("ticker", "symbol"))
        t_v = row.get(t_k) if t_k is not None else None
        t_s = str(t_v).strip() if (t_v is not None and pd.notna(t_v) and str(t_v).strip()) else "<no ticker>"
        d_k = _find_col(keys, ("trade_date", "sale_date", "acquired_date", "open_date", "purchase_date", "date"))
        d_v = row.get(d_k) if d_k is not None else None
        d_s = str(d_v).strip()[:10] if (d_v is not None and pd.notna(d_v) and str(d_v).strip()) else "<no date>"
        return f"lot_id={lid_s}, ticker={t_s}, date={d_s}"

    if acc_key is None:
        if require_column:
            raise ValueError(
                f"{source_label} requires an 'account_id' column with a non-blank value on every row ({_row_desc()})."
            )
        if default_account_id is None or not str(default_account_id).strip():
            raise ValueError(f"{source_label} row has no 'account_id' ({_row_desc()}).")
        return str(default_account_id).strip()

    raw_val = row[acc_key]
    is_missing = raw_val is None
    if not is_missing:
        try:
            is_missing = bool(pd.isna(raw_val))
        except Exception:
            is_missing = False
    if is_missing or not str(raw_val).strip():
        raise ValueError(f"Blank or missing 'account_id' in {source_label} ({_row_desc()}).")
    return str(raw_val).strip()


def base_acquisition_lot_id(lot_id: Any) -> str:
    """Map a lot_id (including `<lot_id>__WSADJ_<account>` split tranches) to its base acquisition lot_id."""
    s = str(lot_id).strip()
    return s.split("__WSADJ_", 1)[0] if "__WSADJ_" in s else s


def summarize_ledger_unconsumed_shares(lots_df: pd.DataFrame | None) -> dict[str, float]:
    """Return {base_acquisition_lot_id: unconsumed_shares} for every acquisition present in `lots_df`.

    Acquisitions present in the ledger whose rows are all flagged `consumed_as_replacement` or
    `wash_sale_adjusted` appear with value 0.0 (distinct from acquisitions absent from the ledger).
    """
    out: dict[str, float] = {}
    if lots_df is None or lots_df.empty or "lot_id" not in lots_df.columns:
        return out
    for r_i, lot in lots_df.iterrows():
        base_lid = base_acquisition_lot_id(lot.get("lot_id", ""))
        if not base_lid:
            continue
        out.setdefault(base_lid, 0.0)
        is_consumed = (
            parse_bool_flag(lot.get("consumed_as_replacement", False), default=False, column="consumed_as_replacement", row_ref=r_i)
            or parse_bool_flag(lot.get("used_as_replacement", False), default=False, column="used_as_replacement", row_ref=r_i)
            or parse_bool_flag(lot.get("wash_sale_adjusted", False), default=False, column="wash_sale_adjusted", row_ref=r_i)
            or parse_bool_flag(lot.get("is_wash_sale_adjusted", False), default=False, column="is_wash_sale_adjusted", row_ref=r_i)
            or parse_bool_flag(lot.get("ws_adjusted", False), default=False, column="ws_adjusted", row_ref=r_i)
        )
        if not is_consumed:
            sh_raw = lot.get("shares", 0.0)
            sh = float(sh_raw) if pd.notna(sh_raw) else 0.0
            if np.isfinite(sh) and sh > 0.0:
                out[base_lid] += sh
    return out


def resolve_prior_window_replacements(
    recent_trades: pd.DataFrame | None,
    lots_df: pd.DataFrame,
    risk_data: RiskModelData,
    as_of_date: date,
    nav_usd: float,
    account_id: str = "DEFAULT",
    account_type: str = AccountType.TAXABLE.value,
    extra_replacements: list[ReplacementLot] | None = None,
    window_days: int = 30,
) -> tuple[list[ReplacementLot], list[ReplacementLot], dict[str, float], dict[str, float], set[str]]:
    """Collect all still-held replacement lots acquired in [as_of - 30d, as_of] ordered earliest-first."""
    long_reps: list[ReplacementLot] = []
    short_reps: list[ReplacementLot] = []
    seen_rep_keys: set[tuple[str, str]] = set()

    ws_arr = risk_data.wash_sale_group_id
    px_arr = risk_data.last_close

    # P1 / P2: Index acquisitions and (account_id, ticker, side, acquired_date) signatures held in this account's ledger.
    local_acq_ids: set[str] = set()
    local_held_sigs: dict[tuple[str, str, str, str], str] = {}
    if lots_df is not None and not lots_df.empty and "lot_id" in lots_df.columns:
        for _, lot in lots_df.iterrows():
            lid_s = str(lot["lot_id"]).strip()
            if lid_s:
                local_acq_ids.add(base_acquisition_lot_id(lid_s))
            t_s = str(lot.get("ticker", "")).strip().upper()
            side_s = str(lot.get("side", "LONG")).strip().upper()
            d_s = str(lot.get("acquired_date", "") or "").strip()[:10]
            if t_s and d_s:
                local_held_sigs.setdefault((account_id, t_s, side_s, d_s), lid_s)

    # 1. Include any household-provided replacement lots (e.g., from other accounts or outside holdings).
    #    P2: Current-account extras naming a purchase present in `lots_df` are skipped
    #    so the ledger's own rows stand for that purchase (lot_id, basis, acquired_date, flags, time).
    #    L2 (TV-2): Deduplicate on the (account_id, lot_id) acquisition key.
    if extra_replacements:
        for rep in extra_replacements:
            if (
                rep.trigger_type == "REPLACEMENT"
                and rep.account_id == account_id
                and base_acquisition_lot_id(rep.lot_id) in local_acq_ids
            ):
                continue
            days_ago = (as_of_date - rep.acquired_date).days
            if 0 <= days_ago <= window_days and float(rep.shares) > 1e-9:
                rep_key = (rep.account_id, rep.lot_id)
                if rep_key not in seen_rep_keys:
                    seen_rep_keys.add(rep_key)
                    if rep.side == "SHORT":
                        short_reps.append(rep)
                    else:
                        long_reps.append(rep)

    # 2. Include recent_trades BUY / SHORT_OPEN entries still held, AND ordinary long SELL entries
    #    within [as_of - 30d, as_of] as IRC §1091(e)(1) triggers for short-sale closing losses.
    if recent_trades is not None and not recent_trades.empty:
        rt_cols = list(recent_trades.columns)
        rt_acc_col = _find_col_exact(rt_cols, ("account_id", "account"))
        rt_lot_col = _find_col_exact(rt_cols, ("lot_id", "lot", "id"))
        rt_time_col = _find_col_exact(rt_cols, ("trade_time", "acquired_time", "time"))
        has_still_held_col = "still_held" in rt_cols

        for r_i, row in recent_trades.iterrows():
            # M1 (TW-1 / statutory item 1 / A-9): validate account_id on every recent_trades row
            acc_id = resolve_row_account_id(
                row,
                default_account_id=account_id,
                require_column=False,
                row_index=r_i,
                source_label="recent_trades",
                col_name=rt_acc_col,
            )
            side_raw = str(row.get("side", "")).strip().upper()
            is_long_sell_trigger = side_raw in {"SELL", "LONG_SELL"}
            if side_raw not in {"BUY", "LONG_BUY", "SHORT_OPEN", "SHORT", "SELL", "LONG_SELL"}:
                continue
            if not is_long_sell_trigger:
                # K2 / P5: disregard already-consumed acquisitions only; strict unified boolean parsing
                is_cons = parse_bool_flag(
                    row.get("consumed_as_replacement", False),
                    default=False,
                    column="consumed_as_replacement",
                    row_ref=r_i,
                )
                is_ws = parse_bool_flag(
                    row.get("wash_sale_adjusted", False),
                    default=False,
                    column="wash_sale_adjusted",
                    row_ref=r_i,
                )
                if is_cons or is_ws:
                    continue
                if has_still_held_col:
                    still_held = parse_bool_flag(row["still_held"], default=False, column="still_held", row_ref=r_i)
                else:
                    still_held = True
                if not still_held:
                    continue
            t = str(row.get("ticker", "")).strip().upper()
            if t not in risk_data.ticker_to_idx:
                continue
            try:
                td = date.fromisoformat(str(row.get("trade_date", ""))[:10])
            except Exception:
                continue
            days_ago = (as_of_date - td).days
            if not (0 <= days_ago <= window_days):
                continue
            shares = float(row.get("shares", 0.0)) if pd.notna(row.get("shares", np.nan)) else 0.0
            if shares <= 1e-9:
                continue
            t_idx = risk_data.ticker_to_idx[t]
            px = float(row["price"]) if ("price" in row and pd.notna(row["price"]) and float(row["price"]) > 0) else float(px_arr[t_idx])
            raw_acc_t = row.get("account_type", account_type)
            acc_t = str(raw_acc_t).strip().upper() if (raw_acc_t is not None and pd.notna(raw_acc_t) and str(raw_acc_t).strip()) else str(account_type).upper()
            raw_lid_val = row[rt_lot_col] if rt_lot_col is not None else None
            raw_lid = "" if (raw_lid_val is None or pd.isna(raw_lid_val)) else str(raw_lid_val).strip()
            t_time = parse_time_of_day(row[rt_time_col], column=rt_time_col, row_ref=raw_lid or r_i) if rt_time_col is not None else None
            rep_side = "SHORT" if (is_long_sell_trigger or side_raw in {"SHORT_OPEN", "SHORT"}) else "LONG"

            # P1: id-less BUY / SHORT_OPEN matching a held tax lot on (account, ticker, side, date) raises
            if not is_long_sell_trigger and not raw_lid:
                sig = (acc_id, t, rep_side, td.isoformat())
                if sig in local_held_sigs:
                    raise ValueError(
                        f"Recent-trades {side_raw} row without 'lot_id' matches held tax lot '{local_held_sigs[sig]}' "
                        f"(account_id={acc_id}, ticker={t}, side={rep_side}, date={td.isoformat()}); "
                        "the history row must carry the held lot's 'lot_id'."
                    )

            lid = raw_lid or f"REC_{acc_id}_{t}_{r_i}"
            # P2: current-account history BUY/SHORT_OPEN naming a purchase in `lots_df` is ignored
            if not is_long_sell_trigger and acc_id == account_id and base_acquisition_lot_id(lid) in local_acq_ids:
                continue
            rep_key = (acc_id, lid)
            if rep_key in seen_rep_keys:
                continue
            seen_rep_keys.add(rep_key)
            trig_type = "LONG_SELL_1091E1" if is_long_sell_trigger else "REPLACEMENT"
            rep = ReplacementLot(
                lot_id=lid,
                ticker=t,
                wash_sale_group_id=str(ws_arr[t_idx]),
                side=rep_side,
                acquired_date=td,
                shares=shares,
                cost_basis=px,
                account_id=acc_id,
                account_type=acc_t,
                trigger_type=trig_type,
                acquired_time=t_time,
            )
            if rep_side == "SHORT":
                short_reps.append(rep)
            else:
                long_reps.append(rep)

    # 3. Also detect recently acquired lots ALREADY inside the current account's tax-lot ledger (within 30d)
    # Note: a loss lot itself does NOT act as a replacement for itself; replacement matching skips source_lot_id == rep.lot_id!
    # J2 (TT-2 / Treas. Reg. §1.1091-1(e)): skip lots already consumed as a wash-sale replacement.
    if lots_df is not None and not lots_df.empty:
        for l_i, lot in lots_df.iterrows():
            is_cons = parse_bool_flag(
                lot.get("consumed_as_replacement", False),
                default=False,
                column="consumed_as_replacement",
                row_ref=l_i,
            )
            is_ws = parse_bool_flag(
                lot.get("wash_sale_adjusted", False),
                default=False,
                column="wash_sale_adjusted",
                row_ref=l_i,
            )
            if is_cons or is_ws:
                continue
            acq_s = str(lot.get("acquired_date", ""))
            if not acq_s:
                continue
            try:
                acq_d = date.fromisoformat(acq_s[:10])
            except Exception:
                continue
            days_ago = (as_of_date - acq_d).days
            if not (0 <= days_ago <= window_days):
                continue
            lid = str(lot["lot_id"])
            rep_key = (account_id, lid)
            if rep_key in seen_rep_keys:
                continue
            lot_sh = float(lot["shares"])
            if lot_sh <= 1e-9:
                continue
            acq_t = parse_time_of_day(lot.get("acquired_time", None), column="acquired_time", row_ref=lid)
            seen_rep_keys.add(rep_key)
            rep = ReplacementLot(
                lot_id=lid,
                ticker=str(lot["ticker"]),
                wash_sale_group_id=str(lot["wash_sale_group_id"]),
                side=str(lot["side"]),
                acquired_date=acq_d,
                shares=lot_sh,
                cost_basis=float(lot["cost_basis"]),
                account_id=account_id,
                account_type=account_type,
                acquired_time=acq_t,
            )
            if rep.side == "SHORT":
                short_reps.append(rep)
            else:
                long_reps.append(rep)

    # Sort earliest acquired date + time first (Treas. Reg. §1.1091-1(c)/(d) / P4)
    long_reps.sort(key=replacement_sort_key)
    short_reps.sort(key=replacement_sort_key)

    long_w_by_cik: dict[str, float] = {}
    short_w_by_cik: dict[str, float] = {}
    ira_ciks: set[str] = set()

    for rep in long_reps:
        if rep.ticker in risk_data.ticker_to_idx:
            t_idx = risk_data.ticker_to_idx[rep.ticker]
            w_equiv = (rep.shares * float(px_arr[t_idx])) / max(float(nav_usd), 1e-12)
            long_w_by_cik[rep.wash_sale_group_id] = long_w_by_cik.get(rep.wash_sale_group_id, 0.0) + w_equiv
        if rep.is_ira:
            ira_ciks.add(rep.wash_sale_group_id)

    for rep in short_reps:
        if rep.ticker in risk_data.ticker_to_idx:
            t_idx = risk_data.ticker_to_idx[rep.ticker]
            w_equiv = (rep.shares * float(px_arr[t_idx])) / max(float(nav_usd), 1e-12)
            short_w_by_cik[rep.wash_sale_group_id] = short_w_by_cik.get(rep.wash_sale_group_id, 0.0) + w_equiv

    return long_reps, short_reps, long_w_by_cik, short_w_by_cik, ira_ciks


def resolve_constructive_sale_blocks(
    lots_df: pd.DataFrame,
    risk_data: RiskModelData,
    extra_appreciated_long_ciks: dict[str, str] | None = None,
    extra_appreciated_short_ciks: dict[str, str] | None = None,
    account_id: str = "DEFAULT",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Symmetric IRC §1233 / §1259 household block: ANY held lot (gain, flat, or loss) blocks opposite-side entry in the same CIK.

    - Any held LONG position in a CIK group blocks new SHORTS in every ticker of that CIK group (prevents §1259 constructive sales and §1233(b)/(d)).
    - Any held SHORT position in a CIK group blocks new LONGS in every ticker of that CIK group (prevents §1259 constructive sales and §1233(b)).
    Returns (cs_block_new_shorts, cs_block_new_longs) mapping ticker -> metadata/reason dict.
    """
    ws_arr = risk_data.wash_sale_group_id
    group_to_tickers: dict[str, list[str]] = {}
    for t, ws in zip(risk_data.tickers, ws_arr):
        group_to_tickers.setdefault(str(ws), []).append(t)

    held_long_ciks: dict[str, str] = dict(extra_appreciated_long_ciks or {})
    held_short_ciks: dict[str, str] = dict(extra_appreciated_short_ciks or {})

    if not lots_df.empty:
        for _, lot in lots_df.iterrows():
            if float(lot.get("shares", 0.0)) <= 1e-9:
                continue
            ug = float(lot["unrealized_gain_usd"])
            ws_id = str(lot["wash_sale_group_id"])
            status_lbl = f"+${ug:,.0f} gain" if ug > 1e-6 else (f"-${abs(ug):,.0f} loss" if ug < -1e-6 else "$0 flat")
            reason = f"Held {lot['side']} lot {lot['lot_id']} ({lot['ticker']}, {status_lbl}) in account {account_id}"
            if str(lot["side"]) == "LONG":
                held_long_ciks.setdefault(ws_id, reason)
            else:
                held_short_ciks.setdefault(ws_id, reason)

    block_new_shorts: dict[str, dict[str, Any]] = {}
    block_new_longs: dict[str, dict[str, Any]] = {}

    for ws_id, reason in held_long_ciks.items():
        for t in group_to_tickers.get(ws_id, []):
            block_new_shorts[t] = {
                "ticker": t,
                "wash_sale_group_id": ws_id,
                "direction": "BLOCK_NEW_SHORT",
                "reason": f"IRC §1233/§1259 Short-Against-the-Box Block: {reason}",
            }

    for ws_id, reason in held_short_ciks.items():
        for t in group_to_tickers.get(ws_id, []):
            block_new_longs[t] = {
                "ticker": t,
                "wash_sale_group_id": ws_id,
                "direction": "BLOCK_NEW_LONG",
                "reason": f"IRC §1233(b)/§1259 Opposite-Side Block: {reason}",
            }

    return block_new_shorts, block_new_longs


def prepare_tax_lot_book(
    lots_source: str | Path | bytes | io.IOBase | pd.DataFrame | None,
    risk_data: RiskModelData,
    nav_usd: float,
    tax_cfg: TaxConfig,
    recent_loss_sales: pd.DataFrame | None = None,
    recent_trades: pd.DataFrame | None = None,
    recent_sales_sha256: str | None = None,
    account_id: str = "DEFAULT",
    account_type: str = AccountType.TAXABLE.value,
    extra_replacements: list[ReplacementLot] | None = None,
    extra_long_loss_blocked_groups: dict[str, dict[str, Any]] | None = None,
    extra_short_loss_blocked_groups: dict[str, dict[str, Any]] | None = None,
    extra_appreciated_long_ciks: dict[str, str] | None = None,
    extra_appreciated_short_ciks: dict[str, str] | None = None,
) -> TaxLotBook:
    """Parse and value LONG & SHORT tax lots against last_close, apply exact §1222 holding periods, §1259 blocks, and §1091 locks."""
    as_of = date.fromisoformat(str(risk_data.as_of_date)[:10])

    # M1 (TW-1 / statutory item 1 / A-9): validate account_id when column is present on recent_loss_sales
    if recent_loss_sales is not None and not recent_loss_sales.empty:
        rls_acc_col = _find_col_exact(list(recent_loss_sales.columns), ("account_id", "account"))
        if rls_acc_col is not None:
            for r_i, r_row in recent_loss_sales.iterrows():
                resolve_row_account_id(
                    r_row,
                    default_account_id=account_id,
                    require_column=False,
                    row_index=r_i,
                    source_label="recent_loss_sales",
                    col_name=rls_acc_col,
                )

    if tax_cfg.enforce_wash_sale_30d:
        lb_long_t, lb_long_g, lb_short_t, lb_short_g = resolve_lookback_locks_two_sided(
            recent_loss_sales, recent_trades, risk_data, as_of, window_days=30
        )
    else:
        lb_long_t, lb_long_g, lb_short_t, lb_short_g = set(), {}, set(), {}

    # Merge household-level locks (e.g., from earlier accounts in sequential household solve)
    if extra_long_loss_blocked_groups:
        for ws_id, info in extra_long_loss_blocked_groups.items():
            lb_long_g[ws_id] = info
            lb_long_t.update(info.get("blocked_tickers", []))
    if extra_short_loss_blocked_groups:
        for ws_id, info in extra_short_loss_blocked_groups.items():
            lb_short_g[ws_id] = info
            lb_short_t.update(info.get("blocked_tickers", []))

    empty_long_w = np.zeros(risk_data.n_assets, dtype=np.float64)
    empty_short_w = np.zeros(risk_data.n_assets, dtype=np.float64)

    def _finish_empty(digest: str | None = None) -> TaxLotBook:
        empty_df = pd.DataFrame()
        l_reps, s_reps, l_w, s_w, ira_c = resolve_prior_window_replacements(
            recent_trades, empty_df, risk_data, as_of, nav_usd, account_id, account_type, extra_replacements
        )
        cs_sh, cs_lg = (
            resolve_constructive_sale_blocks(
                empty_df, risk_data, extra_appreciated_long_ciks, extra_appreciated_short_ciks, account_id
            )
            if tax_cfg.enforce_constructive_sale_1259
            else ({}, {})
        )
        return TaxLotBook(
            lots_df=empty_df,
            long_lots_df=empty_df,
            short_lots_df=empty_df,
            initial_long_weights=empty_long_w,
            initial_short_weights=empty_short_w,
            initial_weights=empty_long_w - empty_short_w,
            nav_usd=float(nav_usd),
            as_of_date=as_of,
            account_id=account_id,
            account_type=account_type,
            lookback_blocked_tickers=lb_long_t,
            lookback_blocked_groups=lb_long_g,
            lookback_short_blocked_tickers=lb_short_t,
            lookback_short_blocked_groups=lb_short_g,
            prior_long_replacements=l_reps,
            prior_short_replacements=s_reps,
            prior_long_replacement_weight_by_cik=l_w,
            prior_short_replacement_weight_by_cik=s_w,
            prior_ira_replacement_ciks=ira_c,
            cs_block_new_shorts=cs_sh,
            cs_block_new_longs=cs_lg,
            sha256=digest,
            recent_sales_sha256=recent_sales_sha256,
        )

    if lots_source is None:
        return _finish_empty(None)

    df, digest = _read_csv_flexible(lots_source)
    if df.empty:
        return _finish_empty(digest)

    synth_col_flags = (
        [
            parse_bool_flag(v, default=False, column="is_synthetic_demo", row_ref=i)
            for i, v in df["is_synthetic_demo"].items()
        ]
        if "is_synthetic_demo" in df.columns
        else []
    )
    is_synthetic = bool(
        (isinstance(lots_source, pd.DataFrame) and lots_source.attrs.get("is_synthetic_demo_lots", False))
        or any(synth_col_flags)
    )

    cols = list(df.columns)
    t_col = _find_col(cols, ("ticker", "symbol"))
    if t_col is None:
        raise ValueError(f"Tax lots table requires a 'ticker' column. Found: {cols}")

    lot_id_col = _find_col_exact(cols, ("lot_id", "lot", "id"))
    acc_id_col = _find_col_exact(cols, ("account_id", "account"))
    side_col = _find_col(cols, ("side", "position_side", "book"))
    sh_col = _find_col(cols, ("shares", "quantity", "qty"))
    w_col = _find_col(cols, ("weight", "portfolio_weight"))
    cb_col = _find_col(cols, ("cost_basis", "open_price", "basis", "unit_cost", "avg_cost", "cost"))
    dt_col = _find_col(cols, ("acquired_date", "open_date", "purchase_date", "date"))
    time_col = _find_col_exact(cols, ("acquired_time", "open_time", "purchase_time", "time"))
    term_col = _find_col(cols, ("term", "tax_term", "holding_term"))
    ws_adj_col = _find_col(cols, ("wash_sale_adjusted", "is_wash_sale_adjusted", "ws_adjusted"))
    consumed_rep_col = _find_col(cols, ("consumed_as_replacement", "used_as_replacement"))

    if sh_col is None and w_col is None:
        raise ValueError("Tax lots table requires either a 'shares' or 'weight' column.")
    if cb_col is None:
        raise ValueError("Tax lots table requires a 'cost_basis' (or 'open_price') column.")

    px_arr = risk_data.last_close
    ws_arr = risk_data.wash_sale_group_id
    st_rate = tax_cfg.effective_st_rate
    lt_rate = tax_cfg.effective_lt_rate

    rows: list[dict[str, Any]] = []
    unmapped: list[str] = []

    for row_i, row in df.iterrows():
        # M1 (TW-1 / statutory item 1 / A-9): validate account_id on tax_lots if column is present
        if acc_id_col is not None:
            resolve_row_account_id(
                row,
                default_account_id=account_id,
                require_column=False,
                row_index=row_i,
                source_label="tax_lots",
                col_name=acc_id_col,
            )

        ticker = str(row[t_col]).strip().upper()
        if not ticker or ticker == "NAN":
            continue
        if ticker not in risk_data.ticker_to_idx:
            unmapped.append(ticker)
            continue

        t_idx = risk_data.ticker_to_idx[ticker]
        last_px = float(px_arr[t_idx])

        raw_side = str(row[side_col]).strip().upper() if (side_col is not None and pd.notna(row[side_col])) else ""
        if sh_col is not None and pd.notna(row[sh_col]):
            signed_shares = float(_clean_numeric_series(pd.Series([row[sh_col]])).iloc[0])
            inferred_short = signed_shares < 0
            shares = abs(signed_shares)
            mv = shares * last_px
            weight = mv / max(float(nav_usd), 1e-12)
        else:
            signed_w = float(_clean_numeric_series(pd.Series([row[w_col]])).iloc[0])
            inferred_short = signed_w < 0
            weight = abs(signed_w)
            mv = weight * float(nav_usd)
            shares = mv / max(last_px, 1e-12)

        if not np.isfinite(weight) or weight <= 1e-12:
            continue

        if raw_side in {"SHORT", "S", "SHORT_SALE"} or (not raw_side and inferred_short):
            side = "SHORT"
        else:
            side = "LONG"

        is_ws_adj = (
            parse_bool_flag(row[ws_adj_col], default=False, column=ws_adj_col, row_ref=row_i)
            if ws_adj_col is not None
            else False
        )
        is_consumed_rep = (
            parse_bool_flag(row[consumed_rep_col], default=False, column=consumed_rep_col, row_ref=row_i)
            if consumed_rep_col is not None
            else False
        ) or is_ws_adj

        cost_basis = float(_clean_numeric_series(pd.Series([row[cb_col]])).iloc[0])
        # G2 (TR-2): accept non-positive open price on SHORT lots explicitly marked wash_sale_adjusted=True;
        # keep the fallback to current market price for missing/NaN inputs or unmarked non-positive bases.
        if not np.isfinite(cost_basis):
            cost_basis = last_px
        elif cost_basis <= 0 and not (side == "SHORT" and is_ws_adj):
            cost_basis = last_px

        # Exact IRC §1222 calendar-year holding period
        acq_str = ""
        acq_d: date | None = None
        holding_days = 0
        days_to_lt = 0
        if dt_col is not None and pd.notna(row[dt_col]):
            try:
                acq_d = pd.to_datetime(row[dt_col]).date()
                acq_str = acq_d.isoformat()
                holding_days = int((as_of - acq_d).days)
                days_to_lt = days_until_long_term(acq_d, as_of)
            except Exception:
                acq_d = None

        if side == "SHORT":
            # IRC §1233: short-sale gains & losses closed with newly purchased shares are always ST
            # (simultaneous household long/short positions in the same CIK are blocked by §1233/§1259 guard)
            term = "ST"
            days_to_lt = 9999
        elif term_col is not None and pd.notna(row[term_col]) and str(row[term_col]).strip():
            raw_term = str(row[term_col]).strip().upper()
            term = "LT" if raw_term.startswith("L") else "ST"
            if acq_d is None:
                holding_days = 400 if term == "LT" else 120
                days_to_lt = 0 if term == "LT" else 245
        elif acq_d is not None:
            term = "LT" if is_long_term(acq_d, as_of) else "ST"
        else:
            term = "ST"
            holding_days = 180
            days_to_lt = 186

        # P1: every tax-lot row must carry a non-blank lot_id
        raw_lid = row[lot_id_col] if lot_id_col is not None else None
        lid_missing = raw_lid is None
        if not lid_missing:
            try:
                lid_missing = bool(pd.isna(raw_lid))
            except Exception:
                lid_missing = False
        lot_id = "" if lid_missing else str(raw_lid).strip()
        if not lot_id:
            raise ValueError(
                f"Tax lot row requires a non-blank 'lot_id' (ticker={ticker}, acquired_date={acq_str or '<no date>'})."
            )

        acq_time = (
            parse_time_of_day(row[time_col], column=time_col, row_ref=lot_id)
            if time_col is not None
            else None
        )

        # Unit gain ratio per dollar of current market value:
        # LONG:  (P - cost_basis) / P   (loss when P < cost_basis)
        # SHORT: (open_price - P) / P   (loss when P > open_price)
        if side == "LONG":
            unit_gain = (last_px - cost_basis) / max(last_px, 1e-12)
            unreal_usd = (last_px - cost_basis) * shares
        else:
            unit_gain = (cost_basis - last_px) / max(last_px, 1e-12)
            unreal_usd = (cost_basis - last_px) * shares

        is_loss = unit_gain < -1e-12

        if is_loss:
            meets_pct = (-unit_gain) >= float(tax_cfg.min_harvest_loss_pct)
            meets_usd = (-unreal_usd) >= float(tax_cfg.min_harvest_loss_usd)
            harvest_eligible = bool(meets_pct and meets_usd)
        else:
            harvest_eligible = False

        # Deferral protection for LONG ST gain lots near calendar-year anniversary
        near_lt = bool(
            side == "LONG"
            and term == "ST"
            and unit_gain > 0
            and tax_cfg.defer_short_to_long_days > 0
            and 0 < days_to_lt <= int(tax_cfg.defer_short_to_long_days)
        )

        rate = st_rate if term == "ST" else lt_rate
        if is_loss:
            if harvest_eligible:
                eff_cost = float(tax_cfg.loss_benefit_multiplier) * rate * unit_gain  # negative = tax alpha
            else:
                eff_cost = 0.0
        else:
            eff_cost = rate * unit_gain
            if near_lt and not tax_cfg.defer_short_to_long_hard:
                eff_cost += float(tax_cfg.defer_short_to_long_penalty)

        rows.append(
            {
                "lot_id": lot_id,
                "ticker": ticker,
                "ticker_idx": t_idx,
                "side": side,
                "wash_sale_group_id": str(ws_arr[t_idx]),
                "shares": shares,
                "cost_basis": cost_basis,
                "last_close": last_px,
                "market_value_usd": mv,
                "weight": weight,
                "acquired_date": acq_str,
                "acquired_time": acq_time,
                "holding_days": int(holding_days),
                "days_until_lt": int(days_to_lt),
                "term": term,
                "unit_gain_ratio": unit_gain,
                "unrealized_gain_usd": unreal_usd,
                "statutory_tax_rate": rate,
                "is_loss": is_loss,
                "harvest_eligible": harvest_eligible,
                "near_lt_threshold": near_lt,
                "hard_locked_hold": bool(near_lt and tax_cfg.defer_short_to_long_hard),
                "effective_tax_cost_per_nav": eff_cost,
                "wash_sale_adjusted": is_ws_adj,
                "consumed_as_replacement": is_consumed_rep,
            }
        )

    lots_df = pd.DataFrame(rows)
    if lots_df.empty:
        return _finish_empty(digest)

    long_lots_df = lots_df[lots_df["side"] == "LONG"].reset_index(drop=True)
    short_lots_df = lots_df[lots_df["side"] == "SHORT"].reset_index(drop=True)

    init_long_w = np.zeros(risk_data.n_assets, dtype=np.float64)
    init_short_w = np.zeros(risk_data.n_assets, dtype=np.float64)
    for t_idx, w_val in zip(long_lots_df["ticker_idx"], long_lots_df["weight"]):
        init_long_w[int(t_idx)] += float(w_val)
    for t_idx, w_val in zip(short_lots_df["ticker_idx"], short_lots_df["weight"]):
        init_short_w[int(t_idx)] += float(w_val)

    # Prior 30-day window replacement pools (excluding loss lots matching themselves in share matcher)
    l_reps, s_reps, l_rep_w, s_rep_w, ira_ciks = resolve_prior_window_replacements(
        recent_trades, lots_df, risk_data, as_of, nav_usd, account_id, account_type, extra_replacements
    )

    # IRC §1259 constructive-sale blocks across account + household + outside holdings
    cs_sh, cs_lg = (
        resolve_constructive_sale_blocks(
            lots_df, risk_data, extra_appreciated_long_ciks, extra_appreciated_short_ciks, account_id
        )
        if tax_cfg.enforce_constructive_sale_1259
        else ({}, {})
    )

    return TaxLotBook(
        lots_df=lots_df,
        long_lots_df=long_lots_df,
        short_lots_df=short_lots_df,
        initial_long_weights=init_long_w,
        initial_short_weights=init_short_w,
        initial_weights=init_long_w - init_short_w,
        nav_usd=float(nav_usd),
        as_of_date=as_of,
        account_id=account_id,
        account_type=account_type,
        lookback_blocked_tickers=lb_long_t,
        lookback_blocked_groups=lb_long_g,
        lookback_short_blocked_tickers=lb_short_t,
        lookback_short_blocked_groups=lb_short_g,
        prior_long_replacements=l_reps,
        prior_short_replacements=s_reps,
        prior_long_replacement_weight_by_cik=l_rep_w,
        prior_short_replacement_weight_by_cik=s_rep_w,
        prior_ira_replacement_ciks=ira_ciks,
        cs_block_new_shorts=cs_sh,
        cs_block_new_longs=cs_lg,
        unmapped_tickers=sorted(set(unmapped)),
        sha256=digest,
        recent_sales_sha256=recent_sales_sha256,
        is_synthetic_lots=is_synthetic,
    )


def build_synthetic_tax_lots_demo(
    risk_data: RiskModelData,
    weights: pd.Series | np.ndarray,
    nav_usd: float,
    seed: int = 20261120,
) -> pd.DataFrame:
    """Create realistic multi-lot LONG and SHORT ST/LT tax lots from a portfolio weight vector."""
    rng = np.random.default_rng(seed)
    as_of = date.fromisoformat(str(risk_data.as_of_date)[:10])

    if isinstance(weights, pd.Series):
        w_arr = weights.reindex(risk_data.tickers).fillna(0.0).to_numpy(dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)

    px = risk_data.last_close
    rows: list[dict[str, Any]] = []

    # Long positions -> 2 lots each (LT core + ST recent)
    long_idx = np.where(w_arr > 1e-6)[0]
    for k, i in enumerate(long_idx):
        ticker = risk_data.tickers[int(i)]
        price = float(px[int(i)])
        total_mv = float(w_arr[int(i)]) * float(nav_usd)
        lt_days = int(rng.integers(420, 1100))
        st_days = int(rng.integers(35, 310))

        if k % 3 == 0:
            cb_st = price * float(rng.uniform(1.10, 1.28))
            cb_lt = price * float(rng.uniform(0.65, 0.90))
        elif k % 5 == 0:
            cb_st = price * float(rng.uniform(1.06, 1.18))
            cb_lt = price * float(rng.uniform(1.05, 1.15))
        else:
            cb_st = price * float(rng.uniform(0.82, 1.02))
            cb_lt = price * float(rng.uniform(0.55, 0.85))

        rows.append(
            {
                "lot_id": f"{ticker}_L_LT1",
                "ticker": ticker,
                "side": "LONG",
                "shares": (total_mv * 0.60) / max(price, 1e-6),
                "cost_basis": round(cb_lt, 4),
                "acquired_date": (as_of - timedelta(days=lt_days)).isoformat(),
            }
        )
        rows.append(
            {
                "lot_id": f"{ticker}_L_ST1",
                "ticker": ticker,
                "side": "LONG",
                "shares": (total_mv * 0.40) / max(price, 1e-6),
                "cost_basis": round(cb_st, 4),
                "acquired_date": (as_of - timedelta(days=st_days)).isoformat(),
            }
        )

    # Short positions -> 2 short lots each (some rallied = harvestable short losses!)
    short_idx = np.where(w_arr < -1e-6)[0]
    for k, i in enumerate(short_idx):
        ticker = risk_data.tickers[int(i)]
        price = float(px[int(i)])
        total_mv = abs(float(w_arr[int(i)])) * float(nav_usd)
        d1 = int(rng.integers(40, 200))
        d2 = int(rng.integers(35, 120))
        if k % 2 == 0:
            # Rallied against short -> short loss (open_price < current price)
            op1 = price * float(rng.uniform(0.78, 0.92))
            op2 = price * float(rng.uniform(1.04, 1.18))
        else:
            op1 = price * float(rng.uniform(1.05, 1.25))
            op2 = price * float(rng.uniform(0.85, 0.98))
        rows.append(
            {
                "lot_id": f"{ticker}_S_1",
                "ticker": ticker,
                "side": "SHORT",
                "shares": (total_mv * 0.55) / max(price, 1e-6),
                "cost_basis": round(op1, 4),
                "acquired_date": (as_of - timedelta(days=d1)).isoformat(),
            }
        )
        rows.append(
            {
                "lot_id": f"{ticker}_S_2",
                "ticker": ticker,
                "side": "SHORT",
                "shares": (total_mv * 0.45) / max(price, 1e-6),
                "cost_basis": round(op2, 4),
                "acquired_date": (as_of - timedelta(days=d2)).isoformat(),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["is_synthetic_demo"] = True
    out.attrs["is_synthetic_demo_lots"] = True
    return out


def match_wash_sale_disallowance(
    loss_lot_events: list[dict[str, Any]],
    replacement_pool: list[ReplacementLot],
    as_of_date: date,
    sale_trigger_deferred_out: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact IRS §1091 / Treas. Reg. §1.1091-1 share matching for wash-sale disallowance.

    Ordering:
      - Source dispositions within one rebalance (no intraday timestamps) are processed in acquisition
        order of the source lots: `(acquired_date, lot_id)` earliest first.
      - Replacement lots / §1091(e)(1) triggers are consumed in acquisition order: `(acquired_date, lot_id)`.
      - Statutory ledger sequencing: when a recent lot serves as replacement for an earlier-acquired loss
        lot and is then sold in the same rebalance, the earlier loss lot first matches against the recent
        lot (recording the §1091(a) disallowance and §1091(d) basis step-up), and the recent lot's own
        subsequent disposition then realizes each basis-adjusted / unadjusted tranche separately with its
        own basis, acquired date, holding period, and ST/LT character (G3 / TR-3).
      - §1091(e)(1) long-sale triggers (`trigger_type == "LONG_SELL_1091E1"`, statutory / G1) disallow the
        matched short loss without fabricating a held replacement basis row; instead they append to
        `sale_trigger_deferred_out` (`status="RECOVERY_UNASSIGNED"`) and emit a review-desk exception.

    Returns:
      - updated loss_lot_events (in statutory acquisition order, split into per-tranche rows when a sold lot
        mixes distinct basis/holding-period tranches) with `disallowed_shares`, `allowed_shares`,
        `disallowed_loss_usd`, `allowed_realized_gain_usd`
      - basis_adjustments list (for simulation tax ledger; excludes `LONG_SELL_1091E1` sale triggers)
      - review_desk_exceptions list (e.g., IRA permanent disallowance, sale-trigger unassigned recovery)
    """
    pool = sorted(replacement_pool, key=replacement_sort_key)
    rem_shares: dict[tuple[str, str], float] = {(r.account_id, r.lot_id): float(r.shares) for r in pool}
    rep_initial_shares: dict[tuple[str, str], float] = {(r.account_id, r.lot_id): float(r.shares) for r in pool}

    def _event_acq_key(ev: dict[str, Any]) -> tuple[str, str]:
        d_s = str(ev.get("acquired_date", "") or "").strip()[:10]
        return (d_s if d_s else "9999-12-31", str(ev.get("lot_id", "")))

    ordered_events = sorted(loss_lot_events, key=_event_acq_key)

    # Track per-replacement-lot adjusted tranches received earlier in this same rebalance:
    # (account_id, lot_id) -> list of [adj_acquired_date, remaining_tranche_shares, adjusted_cost_basis, adj_holding_days]
    received_tranches: dict[tuple[str, str], list[list[Any]]] = {}
    sold_after_adjustment_by_lot: dict[tuple[str, str], float] = {}

    emitted_events: list[dict[str, Any]] = []
    basis_adjustments: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    sale_trigger_deferred = sale_trigger_deferred_out if sale_trigger_deferred_out is not None else []

    for ev in ordered_events:
        src_acc_id = str(ev.get("account_id", "DEFAULT"))
        src_lot_id = str(ev["lot_id"])
        src_key = (src_acc_id, src_lot_id)
        side = str(ev["side"])
        sold_sh = float(ev["shares_sold"])

        # Step 1 (G3 / TR-3): If this lot received §1091(d) basis adjustment tranche(s) earlier in this
        # rebalance, expand into separate per-tranche events whenever multiple tranches or mixed adjusted
        # + unadjusted shares are sold so each tranche preserves its exact basis, acquired date, and ST/LT term.
        tranches = received_tranches.get(src_key)
        tranche_events: list[dict[str, Any]] = []
        unadjusted_sold = sold_sh
        if tranches and sold_sh > 1e-9:
            last_px = float(ev.get("last_close", 0.0))
            orig_cb = float(ev.get("cost_basis", 0.0))
            orig_acq_s = str(ev.get("acquired_date", "") or "").strip()[:10]
            try:
                orig_acq_d = date.fromisoformat(orig_acq_s) if orig_acq_s else as_of_date
            except Exception:
                orig_acq_d = as_of_date
            orig_hdays = int(ev.get("holding_days", max(0, (as_of_date - orig_acq_d).days)))
            orig_term = str(ev.get("term", "ST"))
            tranches.sort(key=lambda tr: tr[0])

            rem_to_sell = sold_sh
            consumed_specs: list[tuple[bool, float, float, date, int, str]] = []
            # Each spec: (is_adjusted, shares, cost_basis, eff_acq_date, eff_holding_days, eff_term)
            for tr in tranches:
                if rem_to_sell <= 1e-9:
                    break
                avail_tr = float(tr[1])
                if avail_tr <= 1e-9:
                    continue
                take = min(rem_to_sell, avail_tr)
                tr[1] = avail_tr - take
                rem_to_sell -= take
                tr_acq: date = tr[0]
                tr_cb = float(tr[2])
                tr_hdays = max(0, (as_of_date - tr_acq).days)
                tr_term = ("LT" if is_long_term(tr_acq, as_of_date) else "ST") if side == "LONG" else "ST"
                consumed_specs.append((True, take, tr_cb, tr_acq, tr_hdays, tr_term))
            unadjusted_sold = max(0.0, rem_to_sell)
            if rem_to_sell > 1e-9:
                consumed_specs.append((False, rem_to_sell, orig_cb, orig_acq_d, orig_hdays, orig_term))

            has_any_adj = any(sp[0] for sp in consumed_specs)
            if has_any_adj:
                sold_after_adjustment_by_lot[src_key] = sold_after_adjustment_by_lot.get(src_key, 0.0) + sold_sh
                orig_sell_w = float(ev.get("sell_weight", 0.0))
                orig_proceeds = float(ev.get("proceeds_usd", 0.0))
                orig_pct_sold = float(ev.get("pct_lot_sold", 0.0))
                orig_stat_rate = float(ev.get("statutory_rate", 0.0))

                if len(consumed_specs) == 1:
                    # Single homogeneous adjusted tranche (e.g., T-12a / T-12b): keep original lot_id
                    _, tr_sh, tr_cb, tr_acq, tr_hdays, tr_term = consumed_specs[0]
                    ev["parent_lot_id"] = src_lot_id
                    ev["tranche_type"] = "WASH_SALE_ADJUSTED"
                    ev["original_cost_basis"] = orig_cb
                    ev["cost_basis"] = tr_cb
                    ev["original_acquired_date"] = orig_acq_s
                    ev["adjusted_acquired_date"] = tr_acq.isoformat()
                    ev["original_term"] = orig_term
                    ev["original_statutory_rate"] = orig_stat_rate
                    ev["holding_days"] = tr_hdays
                    ev["term"] = tr_term
                    ev["realized_gain_usd"] = (
                        tr_sh * (last_px - tr_cb) if side == "LONG" else tr_sh * (tr_cb - last_px)
                    )
                    tranche_events = [ev]
                else:
                    # Mixed tranches (e.g., R2 LT adjusted tranche + ST unadjusted remainder): one row per tranche
                    adj_idx = 0
                    for is_adj, tr_sh, tr_cb, tr_acq, tr_hdays, tr_term in consumed_specs:
                        frac = tr_sh / max(sold_sh, 1e-12)
                        tr_ev = dict(ev)
                        tr_ev["parent_lot_id"] = src_lot_id
                        tr_ev["original_term"] = orig_term
                        tr_ev["original_statutory_rate"] = orig_stat_rate
                        if is_adj:
                            adj_idx += 1
                            tr_ev["lot_id"] = f"{src_lot_id}__ADJ_{adj_idx}"
                            tr_ev["tranche_type"] = "WASH_SALE_ADJUSTED"
                            tr_ev["original_cost_basis"] = orig_cb
                            tr_ev["original_acquired_date"] = orig_acq_s
                            tr_ev["adjusted_acquired_date"] = tr_acq.isoformat()
                            tr_ev["acquired_date"] = tr_acq.isoformat()
                        else:
                            tr_ev["lot_id"] = f"{src_lot_id}__UNADJ"
                            tr_ev["tranche_type"] = "UNADJUSTED"
                            tr_ev["original_cost_basis"] = orig_cb
                            tr_ev["acquired_date"] = orig_acq_s
                        tr_ev["cost_basis"] = tr_cb
                        tr_ev["shares_sold"] = tr_sh
                        tr_ev["sell_weight"] = orig_sell_w * frac
                        tr_ev["proceeds_usd"] = orig_proceeds * frac
                        tr_ev["pct_lot_sold"] = orig_pct_sold * frac
                        tr_ev["holding_days"] = tr_hdays
                        tr_ev["term"] = tr_term
                        tr_ev["realized_gain_usd"] = (
                            tr_sh * (last_px - tr_cb) if side == "LONG" else tr_sh * (tr_cb - last_px)
                        )
                        tranche_events.append(tr_ev)
            else:
                tranche_events = [ev]
        else:
            tranche_events = [ev]

        # Once this lot is disposed in statutory order, only shares relieved from its unadjusted remainder
        # reduce its unused replacement capacity (shares relieved from already-consumed tranches were
        # debited from rem_shares when those tranches were matched; statutory).
        if src_key in rem_shares and unadjusted_sold > 1e-9:
            rem_shares[src_key] = max(0.0, rem_shares[src_key] - unadjusted_sold)

        for cur_ev in tranche_events:
            cur_sold_sh = float(cur_ev["shares_sold"])
            cur_realized_usd = float(cur_ev["realized_gain_usd"])
            cur_ev["disallowed_shares"] = 0.0
            cur_ev["allowed_shares"] = cur_sold_sh
            cur_ev["disallowed_loss_usd"] = 0.0
            cur_ev["allowed_realized_gain_usd"] = cur_realized_usd
            emitted_events.append(cur_ev)

            if cur_realized_usd >= -1e-6 or cur_sold_sh <= 1e-9:
                continue

            ws_id = str(cur_ev["wash_sale_group_id"])
            cur_lot_id = str(cur_ev["lot_id"])
            src_holding_days = int(cur_ev.get("holding_days", 0))
            loss_per_share = abs(cur_realized_usd) / max(cur_sold_sh, 1e-12)

            unmatched = cur_sold_sh
            disallowed_sh_total = 0.0

            # P4: if matched shares end partway through two or more replacements with
            # the same acquired_date and any lacks a time-of-day timestamp, raise ValueError.
            rem_need = unmatched
            eligible_by_date: dict[date, list[ReplacementLot]] = {}
            for rep in pool:
                if rep.wash_sale_group_id != ws_id or rep.side != side:
                    continue
                if rep.account_id == src_acc_id and (rep.lot_id == cur_lot_id or rep.lot_id == src_lot_id):
                    continue
                if rem_shares.get((rep.account_id, rep.lot_id), 0.0) <= 1e-9:
                    continue
                if abs((as_of_date - rep.acquired_date).days) > 30:
                    continue
                eligible_by_date.setdefault(rep.acquired_date, []).append(rep)

            for acq_d in sorted(eligible_by_date):
                if rem_need <= 1e-9:
                    break
                day_reps = eligible_by_date[acq_d]
                day_total = sum(rem_shares[(r.account_id, r.lot_id)] for r in day_reps)
                if rem_need < day_total - 1e-9:
                    if len(day_reps) >= 2 and any(not r.acquired_time for r in day_reps):
                        rep_desc = ", ".join(
                            f"{r.account_id}:{r.lot_id} (date={r.acquired_date.isoformat()}, time={r.acquired_time or 'MISSING'})"
                            for r in day_reps
                        )
                        raise ValueError(
                            f"Ambiguous same-day replacement order for loss lot '{cur_lot_id}' "
                            f"(account_id={src_acc_id}, needed={rem_need:.4f} sh < {day_total:.4f} sh on {acq_d.isoformat()}): "
                            f"supply acquired_time/trade_time for all same-day replacements [{rep_desc}]."
                        )
                    break
                rem_need -= day_total

            for rep in pool:
                if unmatched <= 1e-9:
                    break
                if rep.wash_sale_group_id != ws_id or rep.side != side:
                    continue
                # A lot sold cannot match itself (same account and lot_id / parent lot_id; L2 / TV-2)
                if rep.account_id == src_acc_id and (rep.lot_id == cur_lot_id or rep.lot_id == src_lot_id):
                    continue
                rep_key = (rep.account_id, rep.lot_id)
                avail = rem_shares.get(rep_key, 0.0)
                if avail <= 1e-9:
                    continue
                # Verify replacement falls in 61-day window around as_of_date
                if abs((as_of_date - rep.acquired_date).days) > 30:
                    continue

                matched = min(unmatched, avail)
                rem_shares[rep_key] = avail - matched
                unmatched -= matched
                disallowed_sh_total += matched
                disallowed_usd = matched * loss_per_share

                if rep.trigger_type == "LONG_SELL_1091E1":
                    # statutory / G1 (TR-1): ordinary long sale triggers §1091(e)(1) short-loss disallowance
                    # without fabricating a held replacement position or basis adjustment row.
                    sale_trigger_deferred.append(
                        {
                            "source_lot_id": cur_lot_id,
                            "source_account_id": str(cur_ev.get("account_id", "DEFAULT")),
                            "trigger_trade_id": rep.lot_id,
                            "trigger_account_id": rep.account_id,
                            "trigger_trade_date": rep.acquired_date.isoformat(),
                            "ticker": str(cur_ev["ticker"]),
                            "trigger_ticker": rep.ticker,
                            "side": side,
                            "wash_sale_group_id": ws_id,
                            "trigger_type": rep.trigger_type,
                            "shares_matched": matched,
                            "deferred_loss_usd": disallowed_usd,
                            "deferred_loss_per_share": loss_per_share,
                            "status": "RECOVERY_UNASSIGNED",
                        }
                    )
                    exceptions.append(
                        {
                            "severity": "HIGH",
                            "code": "SALE_TRIGGER_DEFERRED_LOSS_UNASSIGNED",
                            "message": (
                                f"§1091(e)(1) sale-trigger deferred loss (recovery unassigned): "
                                f"{matched:,.2f} shares of {cur_ev['ticker']} (${disallowed_usd:,.2f}) "
                                f"matched long sale {rep.lot_id} ({rep.ticker}) on {rep.acquired_date.isoformat()}."
                            ),
                            "ticker": str(cur_ev["ticker"]),
                            "wash_sale_group_id": ws_id,
                            "source_lot_id": cur_lot_id,
                            "trigger_trade_id": rep.lot_id,
                            "deferred_loss_usd": disallowed_usd,
                            "disallowed_loss_usd": disallowed_usd,
                            "status": "RECOVERY_UNASSIGNED",
                        }
                    )
                elif rep.is_ira:
                    # Rev. Rul. 2008-5: replacement inside IRA/tax-exempt permanently disallows the loss with NO basis step-up
                    basis_adjustments.append(
                        {
                            "source_lot_id": cur_lot_id,
                            "source_account_id": str(cur_ev.get("account_id", "DEFAULT")),
                            "replacement_lot_id": rep.lot_id,
                            "replacement_account_id": rep.account_id,
                            "replacement_account_type": rep.account_type,
                            "replacement_is_ira": True,
                            "trigger_type": rep.trigger_type,
                            "ticker": str(cur_ev["ticker"]),
                            "replacement_ticker": rep.ticker,
                            "side": side,
                            "wash_sale_group_id": ws_id,
                            "matched_shares": matched,
                            "disallowed_loss_usd": disallowed_usd,
                            "basis_adjustment_per_share": 0.0,
                            "deferred_loss_per_share": 0.0,
                            "original_cost_basis": rep.cost_basis,
                            "adjusted_cost_basis": rep.cost_basis,
                            "tacked_holding_days": 0,
                            "original_acquired_date": rep.acquired_date.isoformat(),
                            "adjusted_acquired_date": rep.acquired_date.isoformat(),
                            "permanent_disallowance": True,
                            "wash_sale_adjusted": False,
                            "consumed_as_replacement": True,
                        }
                    )
                    exceptions.append(
                        {
                            "severity": "HIGH",
                            "code": "IRA_WASH_SALE_PERMANENT_DISALLOWANCE",
                            "message": (
                                f"Loss permanently disallowed (Rev. Rul. 2008-5): {matched:,.2f} shares of {cur_ev['ticker']} "
                                f"(${disallowed_usd:,.2f}) matched IRA replacement lot {rep.lot_id} ({rep.ticker}) in {rep.account_id}."
                            ),
                            "ticker": str(cur_ev["ticker"]),
                            "wash_sale_group_id": ws_id,
                            "source_lot_id": cur_lot_id,
                            "replacement_lot_id": rep.lot_id,
                            "disallowed_loss_usd": disallowed_usd,
                        }
                    )
                else:
                    # Taxable replacement: basis step-up (long: +loss/sh; short: -loss/sh without zero clip to conserve deferred dollars)
                    if side == "LONG":
                        adj_basis = rep.cost_basis + loss_per_share
                    else:
                        adj_basis = rep.cost_basis - loss_per_share
                    adj_acq = rep.acquired_date - timedelta(days=max(0, src_holding_days))
                    received_tranches.setdefault(rep_key, []).append(
                        [adj_acq, matched, adj_basis, max(0, (as_of_date - adj_acq).days)]
                    )
                    basis_adjustments.append(
                        {
                            "source_lot_id": cur_lot_id,
                            "source_account_id": str(cur_ev.get("account_id", "DEFAULT")),
                            "replacement_lot_id": rep.lot_id,
                            "replacement_account_id": rep.account_id,
                            "replacement_account_type": rep.account_type,
                            "replacement_is_ira": False,
                            "trigger_type": rep.trigger_type,
                            "ticker": str(cur_ev["ticker"]),
                            "replacement_ticker": rep.ticker,
                            "side": side,
                            "wash_sale_group_id": ws_id,
                            "matched_shares": matched,
                            "disallowed_loss_usd": disallowed_usd,
                            "basis_adjustment_per_share": loss_per_share,
                            "deferred_loss_per_share": loss_per_share,
                            "original_cost_basis": rep.cost_basis,
                            "adjusted_cost_basis": adj_basis,
                            "tacked_holding_days": max(0, src_holding_days),
                            "original_acquired_date": rep.acquired_date.isoformat(),
                            "adjusted_acquired_date": adj_acq.isoformat(),
                            "permanent_disallowance": False,
                            "wash_sale_adjusted": True,
                            "consumed_as_replacement": True,
                        }
                    )

            disallowed_loss_tot = disallowed_sh_total * loss_per_share
            allowed_sh_tot = max(0.0, cur_sold_sh - disallowed_sh_total)
            # cur_realized_usd is negative; allowed portion is less negative by +disallowed_loss_tot
            allowed_realized = cur_realized_usd + disallowed_loss_tot
            cur_ev["disallowed_shares"] = disallowed_sh_total
            cur_ev["allowed_shares"] = allowed_sh_tot
            cur_ev["disallowed_loss_usd"] = disallowed_loss_tot
            cur_ev["allowed_realized_gain_usd"] = allowed_realized

    # Annotate ending replacement shares still held after any same-rebalance disposition of the replacement lot
    for ba in basis_adjustments:
        rep_key = (str(ba["replacement_account_id"]), str(ba["replacement_lot_id"]))
        init_sh = rep_initial_shares.get(rep_key, float(ba["matched_shares"]))
        sold_rep = sold_after_adjustment_by_lot.get(rep_key, 0.0)
        ba["remaining_shares_after_rebalance"] = max(0.0, init_sh - sold_rep)

    return emitted_events, basis_adjustments, exceptions


def audit_tax_and_wash_sales(
    lot_book: TaxLotBook | None,
    s_lot: np.ndarray | None,
    b_ticker: np.ndarray,
    risk_data: RiskModelData,
    nav_usd: float,
    tax_cfg: TaxConfig,
    c_lot: np.ndarray | None = None,
    sh_new_ticker: np.ndarray | None = None,
    tol: float = 1e-7,
    partial_disallowance_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build two-sided lot trade schedule, partial-disallowance basis ledger, 30d lockouts, and §1091/§1259 audit."""
    as_of = date.fromisoformat(str(risk_data.as_of_date)[:10])
    lockout_exp = (as_of + timedelta(days=30)).isoformat()
    st_rate = tax_cfg.effective_st_rate
    lt_rate = tax_cfg.effective_lt_rate
    sh_new_arr = sh_new_ticker if sh_new_ticker is not None else np.zeros(risk_data.n_assets, dtype=np.float64)

    violations: list[dict[str, Any]] = []
    lot_trades_rows: list[dict[str, Any]] = []
    lockout_rows: list[dict[str, Any]] = []

    ws_arr = risk_data.wash_sale_group_id
    group_to_indices: dict[str, list[int]] = {}
    for idx, ws in enumerate(ws_arr):
        group_to_indices.setdefault(str(ws), []).append(idx)

    # 1. Audit 30-day AFTER lookback locks (Long loss sales -> no buys; Short loss covers -> no new shorts)
    if lot_book is not None and tax_cfg.enforce_wash_sale_30d:
        for ws_id, info in lot_book.lookback_blocked_groups.items():
            for t in info.get("blocked_tickers", []):
                if t in risk_data.ticker_to_idx:
                    j = risk_data.ticker_to_idx[t]
                    if float(b_ticker[j]) > tol:
                        violations.append(
                            {
                                "type": "30D_LOOKBACK_VIOLATION",
                                "side": "LONG",
                                "wash_sale_group_id": ws_id,
                                "ticker": t,
                                "trigger_ticker": info.get("trigger_ticker", t),
                                "bought_weight": float(b_ticker[j]),
                                "lockout_expires": info.get("lockout_expires", lockout_exp),
                            }
                        )
            lockout_rows.append(
                {
                    "wash_sale_group_id": ws_id,
                    "side": "LONG",
                    "trigger_ticker": info.get("trigger_ticker", ""),
                    "blocked_tickers": ", ".join(info.get("blocked_tickers", [])),
                    "n_blocked_tickers": len(info.get("blocked_tickers", [])),
                    "loss_sale_date": info.get("sale_date", ""),
                    "lockout_expires": info.get("lockout_expires", ""),
                    "source": "30d Lookback Loss Sale",
                    "harvested_loss_usd": np.nan,
                }
            )

        for ws_id, info in lot_book.lookback_short_blocked_groups.items():
            for t in info.get("blocked_tickers", []):
                if t in risk_data.ticker_to_idx:
                    j = risk_data.ticker_to_idx[t]
                    if float(sh_new_arr[j]) > tol:
                        violations.append(
                            {
                                "type": "30D_SHORT_LOOKBACK_VIOLATION",
                                "side": "SHORT",
                                "wash_sale_group_id": ws_id,
                                "ticker": t,
                                "trigger_ticker": info.get("trigger_ticker", t),
                                "shorted_weight": float(sh_new_arr[j]),
                                "lockout_expires": info.get("lockout_expires", lockout_exp),
                            }
                        )
            lockout_rows.append(
                {
                    "wash_sale_group_id": ws_id,
                    "side": "SHORT",
                    "trigger_ticker": info.get("trigger_ticker", ""),
                    "blocked_tickers": ", ".join(info.get("blocked_tickers", [])),
                    "n_blocked_tickers": len(info.get("blocked_tickers", [])),
                    "loss_sale_date": info.get("sale_date", ""),
                    "lockout_expires": info.get("lockout_expires", ""),
                    "source": "30d Lookback Short Loss Cover",
                    "harvested_loss_usd": np.nan,
                }
            )

    # 2. Audit IRC §1259 Constructive Sale blocks
    if lot_book is not None and tax_cfg.enforce_constructive_sale_1259:
        for t, info in lot_book.cs_block_new_shorts.items():
            if t in risk_data.ticker_to_idx and float(sh_new_arr[risk_data.ticker_to_idx[t]]) > tol:
                violations.append(
                    {
                        "type": "CONSTRUCTIVE_SALE_1259_VIOLATION",
                        "side": "SHORT",
                        "wash_sale_group_id": info["wash_sale_group_id"],
                        "ticker": t,
                        "reason": info["reason"],
                    }
                )
        for t, info in lot_book.cs_block_new_longs.items():
            if t in risk_data.ticker_to_idx and float(b_ticker[risk_data.ticker_to_idx[t]]) > tol:
                violations.append(
                    {
                        "type": "CONSTRUCTIVE_SALE_1259_VIOLATION",
                        "side": "LONG",
                        "wash_sale_group_id": info["wash_sale_group_id"],
                        "ticker": t,
                        "reason": info["reason"],
                    }
                )

    harvested_long_by_group: dict[str, dict[str, Any]] = {}
    harvested_short_by_group: dict[str, dict[str, Any]] = {}
    acc_id = lot_book.account_id if lot_book is not None else "DEFAULT"

    # Collect realized LONG lot sales
    if lot_book is not None and lot_book.has_long_lots and s_lot is not None and len(s_lot) == lot_book.n_long_lots:
        for row_idx, (_, lot) in enumerate(lot_book.long_lots_df.iterrows()):
            sold_w = float(s_lot[row_idx])
            if sold_w <= tol:
                continue
            proceeds = sold_w * float(nav_usd)
            shares_sold = proceeds / max(float(lot["last_close"]), 1e-12)
            realized_usd = proceeds * float(lot["unit_gain_ratio"])
            term = str(lot["term"])
            rate = st_rate if term == "ST" else lt_rate
            ws_id = str(lot["wash_sale_group_id"])
            if realized_usd < -1e-6:
                rec = harvested_long_by_group.setdefault(ws_id, {"triggers": set(), "loss_usd": 0.0})
                rec["triggers"].add(str(lot["ticker"]))
                rec["loss_usd"] += realized_usd

            lot_trades_rows.append(
                {
                    "lot_id": str(lot["lot_id"]),
                    "account_id": acc_id,
                    "ticker": str(lot["ticker"]),
                    "side": "LONG",
                    "action": "SELL_LONG",
                    "wash_sale_group_id": ws_id,
                    "term": term,
                    "acquired_date": str(lot["acquired_date"]),
                    "holding_days": int(lot["holding_days"]),
                    "shares_held": float(lot["shares"]),
                    "shares_sold": shares_sold,
                    "pct_lot_sold": 100.0 * min(1.0, sold_w / max(float(lot["weight"]), 1e-12)),
                    "sell_weight": sold_w,
                    "cost_basis": float(lot["cost_basis"]),
                    "last_close": float(lot["last_close"]),
                    "proceeds_usd": proceeds,
                    "realized_gain_usd": realized_usd,
                    "statutory_rate": rate,
                }
            )

    # Collect realized SHORT lot covers
    if lot_book is not None and lot_book.has_short_lots and c_lot is not None and len(c_lot) == lot_book.n_short_lots:
        for row_idx, (_, lot) in enumerate(lot_book.short_lots_df.iterrows()):
            cov_w = float(c_lot[row_idx])
            if cov_w <= tol:
                continue
            cover_notional = cov_w * float(nav_usd)
            shares_cov = cover_notional / max(float(lot["last_close"]), 1e-12)
            realized_usd = cover_notional * float(lot["unit_gain_ratio"])
            term = str(lot["term"])
            rate = st_rate if term == "ST" else lt_rate
            ws_id = str(lot["wash_sale_group_id"])
            if realized_usd < -1e-6:
                rec = harvested_short_by_group.setdefault(ws_id, {"triggers": set(), "loss_usd": 0.0})
                rec["triggers"].add(str(lot["ticker"]))
                rec["loss_usd"] += realized_usd

            lot_trades_rows.append(
                {
                    "lot_id": str(lot["lot_id"]),
                    "account_id": acc_id,
                    "ticker": str(lot["ticker"]),
                    "side": "SHORT",
                    "action": "COVER_SHORT",
                    "wash_sale_group_id": ws_id,
                    "term": term,
                    "acquired_date": str(lot["acquired_date"]),
                    "holding_days": int(lot["holding_days"]),
                    "shares_held": float(lot["shares"]),
                    "shares_sold": shares_cov,
                    "pct_lot_sold": 100.0 * min(1.0, cov_w / max(float(lot["weight"]), 1e-12)),
                    "sell_weight": cov_w,
                    "cost_basis": float(lot["cost_basis"]),
                    "last_close": float(lot["last_close"]),
                    "proceeds_usd": cover_notional,
                    "realized_gain_usd": realized_usd,
                    "statutory_rate": rate,
                }
            )

    # 3. Same-rebalance cross-CIK wash-sale checks (LONG & SHORT)
    for ws_id, rec in harvested_long_by_group.items():
        peer_indices = group_to_indices.get(ws_id, [])
        peer_tickers = [risk_data.tickers[j] for j in peer_indices]
        bought_in_group = [(risk_data.tickers[j], float(b_ticker[j])) for j in peer_indices if float(b_ticker[j]) > tol]
        for bt, bw in bought_in_group:
            violations.append(
                {
                    "type": "SAME_REBALANCE_CIK_WASH_SALE",
                    "side": "LONG",
                    "wash_sale_group_id": ws_id,
                    "ticker": bt,
                    "trigger_ticker": ", ".join(sorted(rec["triggers"])),
                    "bought_weight": bw,
                    "harvested_loss_usd": rec["loss_usd"],
                }
            )
        lockout_rows.append(
            {
                "wash_sale_group_id": ws_id,
                "side": "LONG",
                "trigger_ticker": ", ".join(sorted(rec["triggers"])),
                "blocked_tickers": ", ".join(sorted(peer_tickers)),
                "n_blocked_tickers": len(peer_tickers),
                "loss_sale_date": as_of.isoformat(),
                "lockout_expires": lockout_exp,
                "source": "Current Rebalance Long Harvest",
                "harvested_loss_usd": float(rec["loss_usd"]),
            }
        )

    for ws_id, rec in harvested_short_by_group.items():
        peer_indices = group_to_indices.get(ws_id, [])
        peer_tickers = [risk_data.tickers[j] for j in peer_indices]
        shorted_in_group = [(risk_data.tickers[j], float(sh_new_arr[j])) for j in peer_indices if float(sh_new_arr[j]) > tol]
        for st_t, sw in shorted_in_group:
            violations.append(
                {
                    "type": "SAME_REBALANCE_SHORT_CIK_WASH_SALE",
                    "side": "SHORT",
                    "wash_sale_group_id": ws_id,
                    "ticker": st_t,
                    "trigger_ticker": ", ".join(sorted(rec["triggers"])),
                    "shorted_weight": sw,
                    "harvested_loss_usd": rec["loss_usd"],
                }
            )
        lockout_rows.append(
            {
                "wash_sale_group_id": ws_id,
                "side": "SHORT",
                "trigger_ticker": ", ".join(sorted(rec["triggers"])),
                "blocked_tickers": ", ".join(sorted(peer_tickers)),
                "n_blocked_tickers": len(peer_tickers),
                "loss_sale_date": as_of.isoformat(),
                "lockout_expires": lockout_exp,
                "source": "Current Rebalance Short Harvest",
                "harvested_loss_usd": float(rec["loss_usd"]),
            }
        )

    # 4. Exact partial-disallowance share matching against prior 30d replacement pool
    combined_rep_pool: list[ReplacementLot] = []
    if lot_book is not None:
        combined_rep_pool.extend(lot_book.prior_long_replacements)
        combined_rep_pool.extend(lot_book.prior_short_replacements)

    # Also treat any same-rebalance SELL_LONG in the same CIK as a §1091(e)(1) trigger for COVER_SHORT losses
    if harvested_short_by_group:
        acc_type = lot_book.account_type if lot_book is not None else AccountType.TAXABLE.value
        for ev in lot_trades_rows:
            if ev["action"] == "SELL_LONG" and ev["wash_sale_group_id"] in harvested_short_by_group:
                combined_rep_pool.append(
                    ReplacementLot(
                        lot_id=f"SAME_REBAL_SELL_{ev['lot_id']}",
                        ticker=str(ev["ticker"]),
                        wash_sale_group_id=str(ev["wash_sale_group_id"]),
                        side="SHORT",
                        acquired_date=as_of,
                        shares=float(ev["shares_sold"]),
                        cost_basis=float(ev["last_close"]),
                        account_id=acc_id,
                        account_type=acc_type,
                        trigger_type="LONG_SELL_1091E1",
                    )
                )

    sale_trigger_deferred_rows: list[dict[str, Any]] = []
    lot_trades_rows, basis_adj_rows, review_exceptions = match_wash_sale_disallowance(
        lot_trades_rows, combined_rep_pool, as_of, sale_trigger_deferred_out=sale_trigger_deferred_rows
    )

    # Compute tax impact strictly on the ALLOWED realized amount (disallowed portion has 0 immediate tax benefit)
    st_gain_usd = 0.0
    st_loss_usd = 0.0
    lt_gain_usd = 0.0
    lt_loss_usd = 0.0
    total_disallowed_loss_usd = 0.0
    long_realized_net_usd = 0.0
    short_realized_net_usd = 0.0

    for ev in lot_trades_rows:
        allowed_realized = float(ev["allowed_realized_gain_usd"])
        disallowed_loss = float(ev["disallowed_loss_usd"])
        # Re-resolve statutory rate in case tacked holding period changed LONG lot term during same-rebalance wash sale
        rate = st_rate if str(ev["term"]) == "ST" else lt_rate
        ev["statutory_rate"] = rate
        tax_imp = allowed_realized * rate
        ev["tax_impact_usd"] = tax_imp
        ev["tax_alpha_usd"] = -tax_imp

        total_disallowed_loss_usd += disallowed_loss
        if ev["side"] == "LONG":
            long_realized_net_usd += allowed_realized
        else:
            short_realized_net_usd += allowed_realized

        if ev["term"] == "ST":
            if allowed_realized >= 0:
                st_gain_usd += allowed_realized
            else:
                st_loss_usd += allowed_realized
        else:
            if allowed_realized >= 0:
                lt_gain_usd += allowed_realized
            else:
                lt_loss_usd += allowed_realized

    net_st = st_gain_usd + st_loss_usd
    net_lt = lt_gain_usd + lt_loss_usd
    net_realized_gain = net_st + net_lt

    # Per-character marginal-rate modeling value (optimizer objective convention, statutory)
    modeled_marginal_tax_liability = st_rate * net_st + lt_rate * net_lt
    modeled_marginal_tax_value_usd = -modeled_marginal_tax_liability
    modeled_marginal_tax_value_bps = 10_000.0 * modeled_marginal_tax_value_usd / max(float(nav_usd), 1e-12)

    # Reported tax liability with IRC §1222 short-term / long-term character netting:
    # - Opposite signs: net ST and LT first, taxing/valuing the surviving net amount at the surviving character's rate.
    # - Same sign (both gains or both losses) or either zero: value each character at its own statutory rate.
    # Note: IRC §1211 capital-loss deduction limits, income/NIIT thresholds, and §1212 carryover character are not modeled.
    if (net_st > 1e-12 and net_lt < -1e-12) or (net_st < -1e-12 and net_lt > 1e-12):
        combined_net = net_st + net_lt
        if abs(combined_net) <= 1e-12:
            netted_tax_liability = 0.0
        elif (combined_net > 0.0 and net_st > 0.0) or (combined_net < 0.0 and net_st < 0.0):
            netted_tax_liability = st_rate * combined_net
        else:
            netted_tax_liability = lt_rate * combined_net
    else:
        netted_tax_liability = st_rate * net_st + lt_rate * net_lt

    net_tax_liability = netted_tax_liability
    net_tax_alpha_usd = -net_tax_liability
    net_tax_alpha_pct = net_tax_alpha_usd / max(float(nav_usd), 1e-12)

    # Option (b) diagnostic: compare the tax expression ACTUALLY evaluated in the solver
    # objective against the exact post-trade §1091 statutory ledger (diagnostic only; never conceals discrepancies).
    loss_mult = float(tax_cfg.loss_benefit_multiplier)
    obj_vs_exact_rows: list[dict[str, Any]] = []
    obj_tax_total_usd = 0.0
    exact_tax_total_usd = 0.0

    # Pre-compute statutory sale-based per-lot replacement allocation (deducting replacement lots sold in this trade)
    # as the baseline when `audit_tax_and_wash_sales()` is called directly without solver-supplied evaluations.
    rep_shares_by_lot_id: dict[str, float] = {}
    computed_conflicted_count = 0
    sold_sh_by_lot_id: dict[str, float] = {}
    for ev in lot_trades_rows:
        parent_lid = str(ev.get("parent_lot_id", ev["lot_id"]))
        sold_sh_by_lot_id[parent_lid] = sold_sh_by_lot_id.get(parent_lid, 0.0) + float(ev["shares_sold"])
    if lot_book is not None:
        for side_lbl, df_side, reps_side in (
            ("LONG", lot_book.long_lots_df, lot_book.prior_long_replacements),
            ("SHORT", lot_book.short_lots_df, lot_book.prior_short_replacements),
        ):
            if df_side.empty or not reps_side:
                continue
            sorted_reps = sorted(reps_side, key=replacement_sort_key)
            rem_rep_sh: dict[tuple[str, str], float] = {
                (rp.account_id, rp.lot_id): max(
                    0.0,
                    float(rp.shares) - (sold_sh_by_lot_id.get(rp.lot_id, 0.0) if rp.account_id == acc_id else 0.0),
                )
                for rp in sorted_reps
            }
            ordered_idx = sorted(
                range(len(df_side)),
                key=lambda idx: (
                    str(df_side.iloc[idx].get("acquired_date", "") or "").strip()[:10] or "9999-12-31",
                    str(df_side.iloc[idx]["lot_id"]),
                ),
            )
            for idx in ordered_idx:
                lrow = df_side.iloc[idx]
                if not bool(lrow["is_loss"]) or float(lrow["effective_tax_cost_per_nav"]) >= -1e-12:
                    continue
                ws_g = str(lrow["wash_sale_group_id"])
                lid = str(lrow["lot_id"])
                l_sh = float(lrow["shares"])
                s_sh = sold_sh_by_lot_id.get(lid, 0.0)
                avail_r = sum(
                    rem_rep_sh.get((rp.account_id, rp.lot_id), 0.0)
                    for rp in sorted_reps
                    if rp.wash_sale_group_id == ws_g and not (rp.account_id == acc_id and rp.lot_id == lid)
                )
                if avail_r <= 1e-9:
                    continue
                faced_sh = min(l_sh, avail_r)
                rep_shares_by_lot_id[lid] = faced_sh
                if 1e-9 < faced_sh < l_sh - 1e-9:
                    computed_conflicted_count += 1
                # Consume only actual sold shares of this lot from the pool passed to later lots
                to_consume = min(s_sh, avail_r)
                for rp in sorted_reps:
                    if to_consume <= 1e-9:
                        break
                    if rp.wash_sale_group_id != ws_g or (rp.account_id == acc_id and rp.lot_id == lid):
                        continue
                    rp_key = (rp.account_id, rp.lot_id)
                    av = rem_rep_sh.get(rp_key, 0.0)
                    if av <= 1e-9:
                        continue
                    take = min(to_consume, av)
                    rem_rep_sh[rp_key] = av - take
                    to_consume -= take

    pd_meta = partial_disallowance_meta or {}
    evaluated_lot_obj_usd: dict[str, float] | None = pd_meta.get("evaluated_lot_obj_usd")
    evaluated_lot_regime: dict[str, str] = pd_meta.get("evaluated_lot_regime") or {}
    evaluated_matched_rep_shares: dict[str, float] = pd_meta.get("evaluated_matched_rep_shares") or {}

    conflicted_lot_count = int(pd_meta.get("conflicted_lot_count", computed_conflicted_count))
    fallback_triggered = bool(pd_meta.get("fallback_triggered", False))
    fallback_reason = pd_meta.get("fallback_reason")
    mip_time_sec = float(pd_meta.get("mip_time_sec", 0.0))
    fallback_zero_lot_ids = set(pd_meta.get("fallback_zero_lot_ids", ()))
    if "mode" in pd_meta:
        pd_mode = str(pd_meta["mode"])
    elif tax_cfg.hard_block_prior_30d_buys and conflicted_lot_count > 0:
        pd_mode = "HARD_BLOCK"
    elif fallback_triggered:
        pd_mode = "ZERO_BENEFIT_FALLBACK"
    elif conflicted_lot_count > 0:
        pd_mode = "EXACT_BINARY_MILP"
    else:
        pd_mode = "NONE"

    for ev in lot_trades_rows:
        lid = str(ev["lot_id"])
        parent_lid = str(ev.get("parent_lot_id", lid))
        realized_g = float(ev["realized_gain_usd"])
        allowed_g = float(ev["allowed_realized_gain_usd"])
        rate = float(ev["statutory_rate"])
        sold_sh = float(ev["shares_sold"])
        held_sh = float(ev["shares_held"])
        parent_sold_sh = sold_sh_by_lot_id.get(parent_lid, sold_sh)
        tranche_share_frac = sold_sh / max(parent_sold_sh, 1e-12)
        r_sh = float(
            evaluated_matched_rep_shares.get(
                lid,
                evaluated_matched_rep_shares.get(parent_lid, rep_shares_by_lot_id.get(parent_lid, 0.0)),
            )
        )
        lot_regime = evaluated_lot_regime.get(lid, evaluated_lot_regime.get(parent_lid, pd_mode))

        if realized_g < -1e-6:
            exact_val = -allowed_g * rate * loss_mult
            if evaluated_lot_obj_usd is not None and lid in evaluated_lot_obj_usd:
                obj_val = float(evaluated_lot_obj_usd[lid])
            elif evaluated_lot_obj_usd is not None and parent_lid in evaluated_lot_obj_usd:
                obj_val = float(evaluated_lot_obj_usd[parent_lid]) * tranche_share_frac
            else:
                # Direct audit call without solver-evaluated terms (H3 / TS-3): reconstruct from parent's
                # pre-adjustment lot basis AND original parent term/statutory rate (not post-tacking tranche rate).
                orig_cb = float(ev.get("original_cost_basis", ev["cost_basis"]))
                orig_term_lbl = str(ev.get("original_term", ev["term"]))
                orig_rate = float(
                    ev.get("original_statutory_rate", st_rate if orig_term_lbl == "ST" else lt_rate)
                )
                last_px = float(ev["last_close"])
                pre_adj_g = sold_sh * (last_px - orig_cb) if ev["side"] == "LONG" else sold_sh * (orig_cb - last_px)
                loss_per_sh = max(0.0, -pre_adj_g) / max(sold_sh, 1e-12)
                if pre_adj_g >= -1e-12:
                    obj_val = -pre_adj_g * orig_rate
                elif r_sh <= 1e-9:
                    obj_val = (-pre_adj_g) * orig_rate * loss_mult
                elif (
                    r_sh >= held_sh - 1e-9
                    or tax_cfg.hard_block_prior_30d_buys
                    or fallback_triggered
                    or (lid in fallback_zero_lot_ids)
                    or (parent_lid in fallback_zero_lot_ids)
                ):
                    obj_val = 0.0
                else:
                    obj_val = max(0.0, sold_sh - r_sh) * loss_per_sh * orig_rate * loss_mult
            obj_tax_total_usd += obj_val
            exact_tax_total_usd += exact_val
            gap_usd = obj_val - exact_val
            if r_sh > 1e-9 or abs(gap_usd) > 1e-6 or float(ev.get("disallowed_shares", 0.0)) > 1e-9:
                obj_vs_exact_rows.append(
                    {
                        "lot_id": lid,
                        "ticker": str(ev["ticker"]),
                        "side": str(ev["side"]),
                        "mode": pd_mode,
                        "regime": lot_regime,
                        "shares_sold": sold_sh,
                        "matched_rep_shares": r_sh,
                        "objective_tax_value_usd": float(obj_val),
                        "exact_tax_value_usd": float(exact_val),
                        "gap_usd": float(gap_usd),
                    }
                )
        else:
            gain_tax = -realized_g * rate
            if evaluated_lot_obj_usd is not None and lid in evaluated_lot_obj_usd:
                obj_val = float(evaluated_lot_obj_usd[lid])
            elif evaluated_lot_obj_usd is not None and parent_lid in evaluated_lot_obj_usd:
                obj_val = float(evaluated_lot_obj_usd[parent_lid]) * tranche_share_frac
            else:
                obj_val = gain_tax
            obj_tax_total_usd += obj_val
            exact_tax_total_usd += gain_tax
            gap_usd = obj_val - gain_tax
            if abs(gap_usd) > 1e-6:
                obj_vs_exact_rows.append(
                    {
                        "lot_id": lid,
                        "ticker": str(ev["ticker"]),
                        "side": str(ev["side"]),
                        "mode": pd_mode,
                        "regime": lot_regime,
                        "shares_sold": sold_sh,
                        "matched_rep_shares": r_sh,
                        "objective_tax_value_usd": float(obj_val),
                        "exact_tax_value_usd": float(gain_tax),
                        "gap_usd": float(gap_usd),
                    }
                )

    total_gap_usd = obj_tax_total_usd - exact_tax_total_usd
    total_gap_bps = 10_000.0 * total_gap_usd / max(float(nav_usd), 1e-12)

    lot_trades_df = pd.DataFrame(lot_trades_rows)
    if not lot_trades_df.empty:
        lot_trades_df = lot_trades_df.sort_values("realized_gain_usd", ascending=True).reset_index(drop=True)

    lockout_df = pd.DataFrame(lockout_rows)
    if not lockout_df.empty:
        lockout_df = lockout_df.drop_duplicates(subset=["wash_sale_group_id", "side", "source"]).reset_index(drop=True)

    basis_adj_df = pd.DataFrame(basis_adj_rows)
    exceptions_df = pd.DataFrame(review_exceptions)

    tax_basis_note = (
        "net_tax_liability_usd / netted_tax_liability_usd apply IRC §1222 ST/LT character netting; "
        "modeled_marginal_tax_value_usd / modeled_marginal_tax_liability_usd reflect the optimizer's "
        "per-character marginal-rate modeling convention. IRC §1211 capital-loss deduction limits, "
        "taxpayer income/NIIT thresholds, and IRC §1212 carryover character are not modeled. "
        "Analytical estimate, not tax or legal advice."
    )

    return {
        "audit_passed": len(violations) == 0,
        "violations": violations,
        "n_lots_sold": int(len(lot_trades_df)),
        "st_realized_gain_usd": float(st_gain_usd),
        "st_realized_loss_usd": float(st_loss_usd),
        "lt_realized_gain_usd": float(lt_gain_usd),
        "lt_realized_loss_usd": float(lt_loss_usd),
        "net_st_gain_usd": float(net_st),
        "net_lt_gain_usd": float(net_lt),
        "long_realized_net_usd": float(long_realized_net_usd),
        "short_realized_net_usd": float(short_realized_net_usd),
        "net_realized_gain_usd": float(net_realized_gain),
        "net_realized_gain_pct": float(net_realized_gain / max(float(nav_usd), 1e-12)),
        "disallowed_loss_usd": float(total_disallowed_loss_usd),
        "net_tax_liability_usd": float(net_tax_liability),
        "netted_tax_liability_usd": float(netted_tax_liability),
        "net_tax_alpha_usd": float(net_tax_alpha_usd),
        "net_tax_alpha_bps": float(net_tax_alpha_pct * 10_000.0),
        "modeled_marginal_tax_liability_usd": float(modeled_marginal_tax_liability),
        "modeled_marginal_tax_value_usd": float(modeled_marginal_tax_value_usd),
        "modeled_marginal_tax_value_bps": float(modeled_marginal_tax_value_bps),
        "tax_liability_basis_note": tax_basis_note,
        "conflicted_lot_count": int(conflicted_lot_count),
        "partial_disallowance_mode": pd_mode,
        "partial_disallowance_fallback_triggered": bool(fallback_triggered),
        "partial_disallowance_fallback_reason": fallback_reason,
        "partial_disallowance_mip_time_sec": float(mip_time_sec),
        "objective_tax_value_usd": float(obj_tax_total_usd),
        "exact_tax_value_usd": float(exact_tax_total_usd),
        "objective_vs_exact_gap_usd": float(total_gap_usd),
        "objective_vs_exact_gap_bps": float(total_gap_bps),
        "partial_disallowance_diagnostics": obj_vs_exact_rows,
        "tax_lots_trades": lot_trades_df,
        "wash_sale_lockout_30d": lockout_df,
        "wash_sale_basis_adjustments": basis_adj_df,
        "sale_trigger_deferred_losses": sale_trigger_deferred_rows,
        "review_desk_exceptions": review_exceptions,
        "review_desk_exceptions_df": exceptions_df,
    }
