"""Multi-account household orchestration (Taxable, Joint, IRA) with shared §1091 wash-sale and §1259 constructive-sale state."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from .analytics import OptimizationResult, run_optimization
from .config import AccountType, OptimizationConfig
from .data_loader import RiskModelData, _find_col_exact, _read_csv_flexible
from .tax_engine import (
    ReplacementLot,
    base_acquisition_lot_id,
    parse_time_of_day,
    prepare_tax_lot_book,
    resolve_lookback_locks_two_sided,
    resolve_prior_window_replacements,
    resolve_row_account_id,
)


@dataclass
class OutsideHolding:
    """Fixed external household holding (never traded, participates in §1259 constructive-sale & §1091 checks)."""

    ticker: str
    shares: float
    cost_basis: float
    side: str = "LONG"
    acquired_date: str | None = None
    account_label: str = "OUTSIDE"
    account_type: AccountType = AccountType.TAXABLE
    acquired_time: str | None = None


@dataclass
class AccountSpec:
    """Single account inside a household."""

    account_id: str
    name: str
    account_type: AccountType
    nav_usd: float
    config: OptimizationConfig
    tax_lots: Any = None
    initial_weights: Any = None
    benchmark_weights: Any = None
    custom_alpha: Any = None
    custom_scores: Any = None
    custom_tc: Any = None
    custom_borrow: Any = None
    locate_caps: dict[str, float] | None = None
    recalled_tickers: list[str] | None = None
    priority_order: int | None = None


@dataclass
class HouseholdSpec:
    """Household container spanning taxable, joint, IRA/tax-exempt accounts, outside holdings, and YTD tax context."""

    household_id: str
    accounts: list[AccountSpec]
    outside_holdings: list[OutsideHolding] = field(default_factory=list)
    outside_realized_st_gain_usd: float = 0.0
    outside_realized_lt_gain_usd: float = 0.0
    loss_carryforward_usd: float = 0.0
    recent_trades: pd.DataFrame | None = None
    recent_loss_sales: pd.DataFrame | None = None
    auto_scale_loss_benefit: bool = True
    # Optional explicit time-value discount when carryforward exceeds outside gains (0.0 = multiplier 1.0, explicit ledger only)
    carryforward_discount_rate: float = 0.0
    carryforward_utilization_years: float = 0.0


@dataclass
class HouseholdResult:
    """Aggregated multi-account optimization output and household-wide tax compliance audit."""

    household_id: str
    as_of_date: str
    solve_order: list[str]
    account_results: dict[str, OptimizationResult]
    account_summary_df: pd.DataFrame
    household_kpis: dict[str, Any]
    basis_adjustments_df: pd.DataFrame
    lockouts_30d_df: pd.DataFrame
    review_desk_exceptions: list[dict[str, Any]]
    audit_passed: bool
    tax_ledger_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def compute_loss_benefit_multiplier(
    outside_realized_st_gain_usd: float,
    outside_realized_lt_gain_usd: float,
    loss_carryforward_usd: float,
    carryforward_discount_rate: float = 0.0,
    carryforward_utilization_years: float = 0.0,
) -> float:
    """Compute the household loss-benefit multiplier with a transparent, single-rule formula (no magic constants).

    - Default (`carryforward_discount_rate == 0` or `carryforward_utilization_years == 0`): returns `1.0`,
      and the household's carryforward balance is tracked explicitly on `HouseholdResult.tax_ledger_df`.
    - When carryforward exceeds outside realized gains AND explicit PV discount parameters `(r, t)` are supplied:
      discounts deferred loss value by `1 / (1 + r)^t` for the expected years until utilization.
    """
    net_gain_room = float(outside_realized_st_gain_usd) + float(outside_realized_lt_gain_usd) - max(float(loss_carryforward_usd), 0.0)
    if net_gain_room >= 0.0:
        return 1.0
    r = max(0.0, float(carryforward_discount_rate))
    t = max(0.0, float(carryforward_utilization_years))
    if r <= 0.0 or t <= 0.0:
        return 1.0
    return float(1.0 / ((1.0 + r) ** t))


def _default_account_sort_key(acc: AccountSpec, idx: int) -> tuple[int, int]:
    if acc.priority_order is not None:
        return (int(acc.priority_order), idx)
    # Taxable first -> Joint second -> IRA / Roth / Tax-Exempt last (prevents IRA trap on taxable harvests)
    order_map = {
        AccountType.TAXABLE: 10,
        AccountType.JOINT: 20,
        AccountType.IRA: 30,
        AccountType.ROTH_IRA: 35,
        AccountType.TAX_EXEMPT: 40,
    }
    return (order_map.get(acc.account_type, 25), idx)


def solve_household(
    risk_data: RiskModelData,
    household: HouseholdSpec,
) -> HouseholdResult:
    """Sequentially optimize every account in a household under shared §1091 wash-sale and §1259 constructive-sale state."""
    as_of = date.fromisoformat(str(risk_data.as_of_date)[:10])
    lockout_exp = (as_of + timedelta(days=30)).isoformat()
    px_arr = risk_data.last_close
    ws_arr = risk_data.wash_sale_group_id
    group_to_tickers: dict[str, list[str]] = {}
    for t, ws in zip(risk_data.tickers, ws_arr):
        group_to_tickers.setdefault(str(ws), []).append(t)

    ordered_accounts = [
        acc for _, acc in sorted(enumerate(household.accounts), key=lambda pair: _default_account_sort_key(pair[1], pair[0]))
    ]

    # 1. Build household-wide pre-trade symmetric §1233/§1259 held-position CIK blocks (ANY gain, flat, or loss lot)
    #    & 30d replacement pool across ALL accounts + outside holdings
    held_long_ciks: dict[str, str] = {}
    held_short_ciks: dict[str, str] = {}
    shared_replacements: list[ReplacementLot] = []
    seen_shared_rep_keys: set[tuple[str, str]] = set()
    shared_long_loss_locks: dict[str, dict[str, Any]] = {}
    shared_short_loss_locks: dict[str, dict[str, Any]] = {}

    def _add_shared_replacement(rep: ReplacementLot) -> None:
        rep_key = (rep.account_id, rep.lot_id)
        if rep_key not in seen_shared_rep_keys and float(rep.shares) > 1e-9:
            seen_shared_rep_keys.add(rep_key)
            shared_replacements.append(copy.copy(rep))

    # M1 (TW-1 / statutory item 1 / A-9): validate household-level recent_trades and recent_loss_sales BEFORE any solve.
    # Every row must carry a non-blank account_id column; any non-blank value (including outside accounts) is accepted.
    if household.recent_trades is not None and not household.recent_trades.empty:
        rt_acc_col = _find_col_exact(list(household.recent_trades.columns), ("account_id", "account"))
        for r_i, r_row in household.recent_trades.iterrows():
            resolve_row_account_id(
                r_row,
                require_column=True,
                row_index=r_i,
                source_label="household.recent_trades",
                col_name=rt_acc_col,
            )
    if household.recent_loss_sales is not None and not household.recent_loss_sales.empty:
        rls_acc_col = _find_col_exact(list(household.recent_loss_sales.columns), ("account_id", "account"))
        for r_i, r_row in household.recent_loss_sales.iterrows():
            resolve_row_account_id(
                r_row,
                require_column=True,
                row_index=r_i,
                source_label="household.recent_loss_sales",
                col_name=rls_acc_col,
            )

    # G4 (TR-4): Extract household-level 30d lookback loss locks and candidate replacement / sale-trigger records from
    # household.recent_trades; reconciliation against managed ledgers happens after pre_books are prepared (P1 / P2).
    rt_candidate_reps: list[ReplacementLot] = []
    if household.recent_trades is not None and not household.recent_trades.empty:
        _, rt_long_locks, _, rt_short_locks = resolve_lookback_locks_two_sided(
            recent_loss_sales=None,
            recent_trades=household.recent_trades,
            risk_data=risk_data,
            as_of_date=as_of,
            window_days=30,
        )
        shared_long_loss_locks.update(rt_long_locks)
        shared_short_loss_locks.update(rt_short_locks)
        rt_l_reps, rt_s_reps, _, _, _ = resolve_prior_window_replacements(
            recent_trades=household.recent_trades,
            lots_df=pd.DataFrame(),
            risk_data=risk_data,
            as_of_date=as_of,
            nav_usd=1.0,
            window_days=30,
        )
        rt_candidate_reps.extend(rt_l_reps)
        rt_candidate_reps.extend(rt_s_reps)

    # Seed from fixed outside holdings (ANY held share count, regardless of gain/loss)
    for oh_i, oh in enumerate(household.outside_holdings):
        t = oh.ticker.strip().upper()
        if t not in risk_data.ticker_to_idx:
            continue
        ti = risk_data.ticker_to_idx[t]
        last_px = float(px_arr[ti])
        ws_id = str(ws_arr[ti])
        side = "SHORT" if oh.side.strip().upper().startswith("S") else "LONG"
        sh = abs(float(oh.shares))
        if sh <= 1e-9:
            continue
        ug = (last_px - float(oh.cost_basis)) * sh if side == "LONG" else (float(oh.cost_basis) - last_px) * sh
        status_lbl = f"+${ug:,.0f} gain" if ug > 1e-6 else (f"-${abs(ug):,.0f} loss" if ug < -1e-6 else "$0 flat")
        reason = f"Outside holding {t} ({side}, {status_lbl}) in {oh.account_label}"
        if side == "LONG":
            held_long_ciks.setdefault(ws_id, reason)
        else:
            held_short_ciks.setdefault(ws_id, reason)
        if oh.acquired_date:
            try:
                acq_d = date.fromisoformat(str(oh.acquired_date)[:10])
                if 0 <= (as_of - acq_d).days <= 30:
                    oh_lid = f"OUTSIDE_{oh.account_label}_{t}_{oh_i}"
                    oh_time = parse_time_of_day(oh.acquired_time, column="acquired_time", row_ref=oh_lid)
                    _add_shared_replacement(
                        ReplacementLot(
                            lot_id=oh_lid,
                            ticker=t,
                            wash_sale_group_id=ws_id,
                            side=side,
                            acquired_date=acq_d,
                            shares=sh,
                            cost_basis=float(oh.cost_basis),
                            account_id=oh.account_label,
                            account_type=oh.account_type.value,
                            acquired_time=oh_time,
                        )
                    )
            except Exception:
                pass

    # Working copy of each account's tax_lots so cross-account §1091(d) basis adjustments apply before later accounts solve.
    # Non-DataFrame sources (CSV path / bytes / file-like) are materialized via _read_csv_flexible;
    # None and DataFrame behavior is unchanged.
    acc_lots_working: dict[str, Any] = {}
    for acc in ordered_accounts:
        if isinstance(acc.tax_lots, pd.DataFrame):
            acc_lots_working[acc.account_id] = acc.tax_lots.copy(deep=True)
        elif acc.tax_lots is not None:
            df, _ = _read_csv_flexible(acc.tax_lots)
            acc_lots_working[acc.account_id] = df
        else:
            acc_lots_working[acc.account_id] = None

    # Pre-scan every account's existing lots & initial weights so account #1 sees ALL held long/short CIKs
    # (gain, flat, or loss) & recent buys across accounts #2..N (including IRAs!)
    pre_books: dict[str, Any] = {}
    ledger_acq_keys: set[tuple[str, str]] = set()
    ledger_held_sigs: dict[tuple[str, str, str, str], str] = {}
    for acc in ordered_accounts:
        if acc.tax_lots is not None:
            book = prepare_tax_lot_book(
                acc_lots_working[acc.account_id],
                risk_data,
                acc.nav_usd,
                acc.config.tax,
                account_id=acc.account_id,
                account_type=acc.account_type.value,
            )
            pre_books[acc.account_id] = book
            if not book.lots_df.empty:
                for _, lot in book.lots_df.iterrows():
                    lid_s = str(lot["lot_id"]).strip()
                    if lid_s:
                        ledger_acq_keys.add((acc.account_id, base_acquisition_lot_id(lid_s)))
                    t_s = str(lot["ticker"]).strip().upper()
                    side_s = str(lot["side"]).strip().upper()
                    d_s = str(lot.get("acquired_date", "") or "").strip()[:10]
                    if t_s and d_s:
                        ledger_held_sigs.setdefault((acc.account_id, t_s, side_s, d_s), lid_s)
                    if float(lot.get("shares", 0.0)) <= 1e-9:
                        continue
                    ug = float(lot["unrealized_gain_usd"])
                    ws_id = str(lot["wash_sale_group_id"])
                    status_lbl = f"+${ug:,.0f} gain" if ug > 1e-6 else (f"-${abs(ug):,.0f} loss" if ug < -1e-6 else "$0 flat")
                    reason = f"Household {lot['side']} lot {lot['lot_id']} ({lot['ticker']}, {status_lbl}) in {acc.account_id}"
                    if str(lot["side"]) == "LONG":
                        held_long_ciks.setdefault(ws_id, reason)
                    else:
                        held_short_ciks.setdefault(ws_id, reason)
            for rep in book.prior_long_replacements:
                _add_shared_replacement(rep)
            for rep in book.prior_short_replacements:
                _add_shared_replacement(rep)
        elif acc.initial_weights is not None:
            if isinstance(acc.initial_weights, dict):
                w_init_s = pd.Series(acc.initial_weights, dtype=np.float64)
            elif isinstance(acc.initial_weights, pd.Series):
                w_init_s = acc.initial_weights
            else:
                w_init_s = pd.Series(np.asarray(acc.initial_weights, dtype=np.float64), index=risk_data.tickers)
            for t_raw, wv in w_init_s.items():
                tu = str(t_raw).strip().upper()
                if tu not in risk_data.ticker_to_idx:
                    continue
                wf = float(wv)
                if abs(wf) <= 1e-7:
                    continue
                ws_id = str(ws_arr[risk_data.ticker_to_idx[tu]])
                if wf > 1e-7:
                    held_long_ciks.setdefault(ws_id, f"Household LONG position ({tu}, {wf*100:.2f}%) in {acc.account_id}")
                else:
                    held_short_ciks.setdefault(ws_id, f"Household SHORT position ({tu}, {wf*100:.2f}%) in {acc.account_id}")

    # P1: reject id-less household recent_trades BUY/SHORT_OPEN matching a held tax lot
    if household.recent_trades is not None and not household.recent_trades.empty and ledger_held_sigs:
        rt_cols = list(household.recent_trades.columns)
        rt_acc_col = _find_col_exact(rt_cols, ("account_id", "account"))
        rt_lot_col = _find_col_exact(rt_cols, ("lot_id", "lot", "id"))
        for r_i, r_row in household.recent_trades.iterrows():
            side_raw = str(r_row.get("side", "")).strip().upper()
            if side_raw not in {"BUY", "LONG_BUY", "SHORT_OPEN", "SHORT"}:
                continue
            raw_lid_val = r_row[rt_lot_col] if rt_lot_col is not None else None
            raw_lid = "" if (raw_lid_val is None or pd.isna(raw_lid_val)) else str(raw_lid_val).strip()
            if raw_lid:
                continue
            acc_id = resolve_row_account_id(
                r_row,
                require_column=True,
                row_index=r_i,
                source_label="household.recent_trades",
                col_name=rt_acc_col,
            )
            t = str(r_row.get("ticker", "")).strip().upper()
            rep_side = "SHORT" if side_raw in {"SHORT_OPEN", "SHORT"} else "LONG"
            d_s = str(r_row.get("trade_date", "") or "").strip()[:10]
            sig = (acc_id, t, rep_side, d_s)
            if sig in ledger_held_sigs:
                raise ValueError(
                    f"Household recent_trades {side_raw} row without 'lot_id' matches held tax lot "
                    f"'{ledger_held_sigs[sig]}' (account_id={acc_id}, ticker={t}, side={rep_side}, date={d_s}); "
                    "the history row must carry the held lot's 'lot_id'."
                )

    # P2: One purchase, one row. Any household.recent_trades replacement record whose
    # (account_id, base_acquisition_lot_id(lot_id)) names a purchase present in that account's tax-lot ledger is
    # ignored; the ledger's own rows (seeded from pre_books above) stand for that purchase with the ledger's
    # lot_id, basis, acquired_date, flags, and acquired_time. LONG_SELL_1091E1 sale triggers and external/unlisted
    # replacements stay in shared_replacements.
    for rep in rt_candidate_reps:
        if (
            rep.trigger_type == "REPLACEMENT"
            and (rep.account_id, base_acquisition_lot_id(rep.lot_id)) in ledger_acq_keys
        ):
            continue
        _add_shared_replacement(rep)
    shared_replacements = [r for r in shared_replacements if float(r.shares) > 1e-6]

    # Loss benefit multiplier from household outside realized gains & carryforward (C6 transparent rule)
    hh_loss_mult = compute_loss_benefit_multiplier(
        household.outside_realized_st_gain_usd,
        household.outside_realized_lt_gain_usd,
        household.loss_carryforward_usd,
        carryforward_discount_rate=household.carryforward_discount_rate,
        carryforward_utilization_years=household.carryforward_utilization_years,
    )

    # 2. Solve accounts sequentially while updating shared household tax state
    account_results: dict[str, OptimizationResult] = {}
    summary_rows: list[dict[str, Any]] = []
    all_basis_adj: list[pd.DataFrame] = []
    all_lockouts: list[pd.DataFrame] = []
    all_exceptions: list[dict[str, Any]] = []
    all_passed = True

    for acc_idx, acc in enumerate(ordered_accounts):
        acc_cfg = copy.deepcopy(acc.config)
        acc_cfg.nav_usd = float(acc.nav_usd)

        if acc.account_type.is_tax_advantaged:
            # Tax-exempt / IRA: zero tax objective, but household wash-sale & constructive-sale guards STILL enforced!
            acc_cfg.tax.enabled = False
            acc_cfg.tax.st_tax_rate = 0.0
            acc_cfg.tax.lt_tax_rate = 0.0
            acc_cfg.tax.state_tax_rate = 0.0
            acc_cfg.tax.enforce_wash_sale_30d = True
            acc_cfg.tax.enforce_constructive_sale_1259 = True
        else:
            if household.auto_scale_loss_benefit:
                acc_cfg.tax.loss_benefit_multiplier = float(acc_cfg.tax.loss_benefit_multiplier) * hh_loss_mult

        res = run_optimization(
            risk_data,
            acc_cfg,
            initial_weights=acc.initial_weights,
            benchmark_weights=acc.benchmark_weights,
            custom_alpha=acc.custom_alpha,
            custom_scores=acc.custom_scores,
            tax_lots=acc_lots_working[acc.account_id],
            recent_loss_sales=household.recent_loss_sales,
            recent_trades=None,
            custom_tc=acc.custom_tc,
            custom_borrow=acc.custom_borrow,
            locate_caps=acc.locate_caps,
            recalled_tickers=acc.recalled_tickers,
            account_id=acc.account_id,
            account_type=acc.account_type.value,
            extra_replacements=[copy.copy(r) for r in shared_replacements if float(r.shares) > 1e-9],
            extra_long_loss_blocked_groups=dict(shared_long_loss_locks),
            extra_short_loss_blocked_groups=dict(shared_short_loss_locks),
            extra_appreciated_long_ciks=dict(held_long_ciks),
            extra_appreciated_short_ciks=dict(held_short_ciks),
        )
        account_results[acc.account_id] = res

        # Register post-trade held long & short CIKs so downstream household accounts cannot open opposite sides (§1233/§1259)
        for ti in np.where(res.w_opt > 1e-6)[0]:
            ws_id = str(ws_arr[int(ti)])
            held_long_ciks.setdefault(ws_id, f"Post-trade LONG ({risk_data.tickers[int(ti)]}) in {acc.account_id}")
        for ti in np.where(res.w_opt < -1e-6)[0]:
            ws_id = str(ws_arr[int(ti)])
            held_short_ciks.setdefault(ws_id, f"Post-trade SHORT ({risk_data.tickers[int(ti)]}) in {acc.account_id}")

        # Update shared household state from this account's realized trades
        ta = res.tax_audit
        if not ta.get("audit_passed", True):
            all_passed = False

        # F5 (TA-6): Consume matched replacement capacity from shared_replacements so a replacement lot
        # can never be matched twice across accounts, and propagate §1091(d) basis/date adjustments to
        # any subsequent account holding that replacement lot before it solves.
        ba_df = ta.get("wash_sale_basis_adjustments", pd.DataFrame())
        if isinstance(ba_df, pd.DataFrame) and not ba_df.empty:
            all_basis_adj.append(ba_df)
            for _, ba_row in ba_df.iterrows():
                rep_acc_id = str(ba_row.get("replacement_account_id", ""))
                rep_lid = str(ba_row["replacement_lot_id"])
                matched_sh = float(ba_row["matched_shares"])
                if matched_sh <= 1e-9:
                    continue
                # Deduct matched shares from shared replacement pool by (account_id, lot_id) key (L2 / TV-2)
                for rep in shared_replacements:
                    if rep.account_id == rep_acc_id and rep.lot_id == rep_lid:
                        rep.shares = max(0.0, float(rep.shares) - matched_sh)
                        break

                # Propagate basis and tacked acquired_date adjustment to the owning downstream account only (L2 / TV-2)
                # (G1: never propagate §1091(e)(1) sale triggers; G2: mark wash_sale_adjusted=True so non-positive short basis survives re-import)
                if (
                    not bool(ba_row.get("permanent_disallowance", False))
                    and str(ba_row.get("trigger_type", "")) != "LONG_SELL_1091E1"
                ):
                    adj_cb = float(ba_row["adjusted_cost_basis"])
                    adj_acq = str(ba_row["adjusted_acquired_date"])
                    for next_acc in ordered_accounts[acc_idx + 1:]:
                        if next_acc.account_id != rep_acc_id:
                            continue
                        next_df = acc_lots_working.get(next_acc.account_id)
                        if not isinstance(next_df, pd.DataFrame) or next_df.empty or "lot_id" not in next_df.columns:
                            continue
                        hit_mask = next_df["lot_id"].astype(str) == rep_lid
                        if not bool(hit_mask.any()):
                            continue
                        hit_idx = next_df.index[hit_mask][0]
                        if "wash_sale_adjusted" not in next_df.columns:
                            next_df["wash_sale_adjusted"] = False
                        if "consumed_as_replacement" not in next_df.columns:
                            next_df["consumed_as_replacement"] = False
                        orig_row = next_df.loc[hit_idx].copy()
                        orig_sh = float(orig_row["shares"]) if "shares" in orig_row and pd.notna(orig_row["shares"]) else 0.0
                        if orig_sh <= 1e-9:
                            continue
                        if matched_sh >= orig_sh - 1e-9:
                            next_df.at[hit_idx, "cost_basis"] = adj_cb
                            next_df.at[hit_idx, "wash_sale_adjusted"] = True
                            next_df.at[hit_idx, "consumed_as_replacement"] = True
                            if "acquired_date" in next_df.columns:
                                next_df.at[hit_idx, "acquired_date"] = adj_acq
                            if "term" in next_df.columns and str(orig_row.get("side", "LONG")).upper() != "SHORT":
                                next_df.at[hit_idx, "term"] = np.nan
                        else:
                            # Split into adjusted tranche and unadjusted remainder
                            next_df.at[hit_idx, "shares"] = orig_sh - matched_sh
                            adj_row = orig_row.copy()
                            adj_row["lot_id"] = f"{rep_lid}__WSADJ_{acc.account_id}"
                            adj_row["shares"] = matched_sh
                            adj_row["cost_basis"] = adj_cb
                            adj_row["wash_sale_adjusted"] = True
                            adj_row["consumed_as_replacement"] = True
                            if "acquired_date" in adj_row.index:
                                adj_row["acquired_date"] = adj_acq
                            if "term" in adj_row.index and str(orig_row.get("side", "LONG")).upper() != "SHORT":
                                adj_row["term"] = np.nan
                            acc_lots_working[next_acc.account_id] = pd.concat(
                                [next_df, pd.DataFrame([adj_row])], ignore_index=True
                            )

        # G1 / G4: Also deduct matched shares of §1091(e)(1) sale triggers from shared_replacements (never propagate as held lots)
        st_def_raw = ta.get("sale_trigger_deferred_losses", [])
        st_def_rows = (
            st_def_raw.to_dict("records")
            if isinstance(st_def_raw, pd.DataFrame)
            else (list(st_def_raw) if isinstance(st_def_raw, (list, tuple)) else [])
        )
        for st_row in st_def_rows:
            trig_acc_id = str(st_row.get("trigger_account_id", ""))
            trig_id = str(st_row["trigger_trade_id"])
            sh_m = float(st_row.get("shares_matched", 0.0))
            if sh_m <= 1e-9:
                continue
            for rep in shared_replacements:
                if rep.account_id == trig_acc_id and rep.lot_id == trig_id:
                    rep.shares = max(0.0, float(rep.shares) - sh_m)
                    break

        # Also deduct shares of any pre-seeded replacement lot that this account just sold/closed.
        # H1 (TS-1): aggregate by parent_lot_id when present (e.g., G3 split tranches <lot>__ADJ_1 / <lot>__UNADJ)
        # so a split disposition removes all sold shares from the parent lot in shared_replacements.
        # Track both unadjusted sold shares (not yet deducted via ba_df) and total parent sold shares.
        lot_tr_df = ta.get("tax_lots_trades", pd.DataFrame())
        if isinstance(lot_tr_df, pd.DataFrame) and not lot_tr_df.empty:
            unadj_sold_by_parent: dict[str, float] = {}
            total_sold_by_parent: dict[str, float] = {}
            for _, ltr in lot_tr_df.iterrows():
                raw_parent = ltr.get("parent_lot_id") if "parent_lot_id" in ltr.index else None
                if raw_parent is not None and pd.notna(raw_parent) and str(raw_parent).strip():
                    sold_lid = str(raw_parent).strip()
                else:
                    sold_lid = str(ltr["lot_id"])
                sold_sh = float(ltr.get("shares_sold", 0.0))
                if sold_sh <= 1e-9:
                    continue
                total_sold_by_parent[sold_lid] = total_sold_by_parent.get(sold_lid, 0.0) + sold_sh
                tr_type = str(ltr.get("tranche_type", "") or "").strip().upper() if "tranche_type" in ltr.index else ""
                if tr_type != "WASH_SALE_ADJUSTED":
                    unadj_sold_by_parent[sold_lid] = unadj_sold_by_parent.get(sold_lid, 0.0) + sold_sh

            for sold_lid, unadj_sh in unadj_sold_by_parent.items():
                for rep in shared_replacements:
                    if rep.account_id == acc.account_id and rep.lot_id == sold_lid:
                        rep.shares = max(0.0, float(rep.shares) - unadj_sh)
                        break

            # Safety floor: if a pre-seeded lot was sold without a matching ba_df deduction (e.g., non-split or prior-account adjustment),
            # ensure remaining replacement shares never exceed initial held shares minus total parent shares sold.
            if acc.account_id in pre_books and not pre_books[acc.account_id].lots_df.empty:
                acc_orig_sh = {
                    str(r["lot_id"]): float(r["shares"])
                    for _, r in pre_books[acc.account_id].lots_df.iterrows()
                }
                for sold_lid, tot_sold in total_sold_by_parent.items():
                    if sold_lid in acc_orig_sh:
                        max_rem = max(0.0, acc_orig_sh[sold_lid] - tot_sold)
                        for rep in shared_replacements:
                            if rep.account_id == acc.account_id and rep.lot_id == sold_lid:
                                rep.shares = min(float(rep.shares), max_rem)
                                break

        # J1 (TT-1): Zero out any held replacement lot belonging to this account whose post-trade position on that side
        # is fully closed; never erase LONG_SELL_1091E1 closed-sale triggers needed by later accounts.
        for rep in shared_replacements:
            if (
                rep.trigger_type == "REPLACEMENT"
                and rep.account_id == acc.account_id
                and rep.ticker in risk_data.ticker_to_idx
            ):
                ti_rep = risk_data.ticker_to_idx[rep.ticker]
                end_w = float(res.w_opt[ti_rep])
                if (rep.side == "LONG" and end_w <= 1e-9) or (rep.side == "SHORT" and end_w >= -1e-9):
                    rep.shares = 0.0

        shared_replacements = [r for r in shared_replacements if float(r.shares) > 1e-6]

        lo_df = ta.get("wash_sale_lockout_30d", pd.DataFrame())
        if isinstance(lo_df, pd.DataFrame) and not lo_df.empty:
            lo_copy = lo_df.copy()
            lo_copy["account_id"] = acc.account_id
            all_lockouts.append(lo_copy)
            for _, row in lo_df.iterrows():
                ws_id = str(row["wash_sale_group_id"])
                side = str(row.get("side", "LONG")).upper()
                peers = group_to_tickers.get(ws_id, [])
                info = {
                    "wash_sale_group_id": ws_id,
                    "trigger_ticker": str(row.get("trigger_ticker", "")),
                    "side": side,
                    "account_id": acc.account_id,
                    "sale_date": str(row.get("loss_sale_date", as_of.isoformat())),
                    "lockout_expires": str(row.get("lockout_expires", lockout_exp)),
                    "blocked_tickers": sorted(peers),
                    "source": f"Household ({acc.account_id})",
                }
                if side == "SHORT":
                    shared_short_loss_locks[ws_id] = info
                else:
                    shared_long_loss_locks[ws_id] = info

        # Newly purchased longs or newly opened shorts enter the household replacement pool for downstream accounts
        tdf = res.trades_df
        if not tdf.empty:
            for r_idx, row in tdf.iterrows():
                t = str(row["ticker"])
                side_tr = str(row["side"])
                sh_tr = abs(float(row["est_shares"]))
                if sh_tr <= 1e-6:
                    continue
                ws_id = str(row["wash_sale_group_id"])
                if side_tr == "BUY":
                    _add_shared_replacement(
                        ReplacementLot(
                            lot_id=f"REBAL_{acc.account_id}_{t}_{r_idx}",
                            ticker=t,
                            wash_sale_group_id=ws_id,
                            side="LONG",
                            acquired_date=as_of,
                            shares=sh_tr,
                            cost_basis=float(row["last_close"]),
                            account_id=acc.account_id,
                            account_type=acc.account_type.value,
                        )
                    )
                elif side_tr == "SHORT":
                    _add_shared_replacement(
                        ReplacementLot(
                            lot_id=f"REBAL_SH_{acc.account_id}_{t}_{r_idx}",
                            ticker=t,
                            wash_sale_group_id=ws_id,
                            side="SHORT",
                            acquired_date=as_of,
                            shares=sh_tr,
                            cost_basis=float(row["last_close"]),
                            account_id=acc.account_id,
                            account_type=acc.account_type.value,
                        )
                    )

        for exc in ta.get("review_desk_exceptions", []):
            exc_c = dict(exc)
            exc_c["account_id"] = acc.account_id
            all_exceptions.append(exc_c)

        k = res.kpis
        summary_rows.append(
            {
                "account_id": acc.account_id,
                "name": acc.name,
                "account_type": acc.account_type.value,
                "nav_usd": float(acc.nav_usd),
                "status": res.status,
                "solve_time_sec": res.solve_time_sec,
                "total_vol_pct": k["total_vol"] * 100.0,
                "active_te_pct": k["active_te"] * 100.0 if np.isfinite(k["active_te"]) else np.nan,
                "expected_alpha_pct": k["expected_alpha"] * 100.0,
                "financing_debit_bps": k["financing_debit_bps"],
                "financing_rebate_bps": k["financing_rebate_bps"],
                "borrow_cost_bps": k["borrow_cost_bps"],
                "short_dividend_bps": k["short_dividend_bps"],
                "rebalance_tax_value_usd": k["rebalance_tax_value_usd"],
                "rebalance_tax_value_bps": k["rebalance_tax_value_bps"],
                "net_tax_alpha_usd": k["net_tax_alpha_usd"],
                "net_tax_alpha_bps": k["net_tax_alpha_bps"],
                "net_realized_gain_usd": k["net_realized_gain_usd"],
                "disallowed_loss_usd": k["disallowed_loss_usd"],
                "turnover_pct": k["turnover_1way"] * 100.0,
                "n_long": k["n_long"],
                "n_short": k["n_short"],
                "audit_passed": k["wash_sale_audit_passed"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    total_nav = float(summary_df["nav_usd"].sum()) if not summary_df.empty else 0.0
    total_tax_alpha_usd = float(summary_df["rebalance_tax_value_usd"].sum()) if not summary_df.empty else 0.0
    total_disallowed_usd = float(summary_df["disallowed_loss_usd"].sum()) if not summary_df.empty else 0.0
    total_rebal_realized_usd = float(summary_df["net_realized_gain_usd"].sum()) if not summary_df.empty else 0.0

    # Explicit household carryforward tax ledger (C6)
    outside_gains_usd = float(household.outside_realized_st_gain_usd) + float(household.outside_realized_lt_gain_usd)
    start_cf_usd = max(0.0, float(household.loss_carryforward_usd))
    net_taxable_position_usd = outside_gains_usd + total_rebal_realized_usd - start_cf_usd
    ending_cf_usd = max(0.0, -net_taxable_position_usd)
    tax_ledger_df = pd.DataFrame(
        [
            {"Item": "Starting Loss Carryforward ($)", "Amount_USD": start_cf_usd},
            {"Item": "Outside Realized ST Gains ($)", "Amount_USD": float(household.outside_realized_st_gain_usd)},
            {"Item": "Outside Realized LT Gains ($)", "Amount_USD": float(household.outside_realized_lt_gain_usd)},
            {"Item": "This Rebalance Allowed Net Realized Gain/Loss ($)", "Amount_USD": total_rebal_realized_usd},
            {"Item": "This Rebalance Disallowed Wash-Sale Loss ($)", "Amount_USD": total_disallowed_usd},
            {"Item": "Ending Loss Carryforward ($)", "Amount_USD": ending_cf_usd},
            {"Item": "Loss-Benefit Multiplier Applied", "Amount_USD": hh_loss_mult},
        ]
    )

    hh_kpis = {
        "n_accounts": len(ordered_accounts),
        "total_nav_usd": total_nav,
        "loss_benefit_multiplier_applied": hh_loss_mult,
        "starting_loss_carryforward_usd": start_cf_usd,
        "outside_realized_gains_usd": outside_gains_usd,
        "rebalance_net_realized_gain_usd": total_rebal_realized_usd,
        "ending_loss_carryforward_usd": ending_cf_usd,
        "total_rebalance_tax_value_usd": total_tax_alpha_usd,
        "total_rebalance_tax_value_bps": 10_000.0 * total_tax_alpha_usd / max(total_nav, 1e-12),
        "total_net_tax_alpha_usd": total_tax_alpha_usd,
        "total_net_tax_alpha_bps": 10_000.0 * total_tax_alpha_usd / max(total_nav, 1e-12),
        "total_disallowed_loss_usd": total_disallowed_usd,
        "n_review_exceptions": len(all_exceptions),
        "total_solve_time_sec": float(summary_df["solve_time_sec"].sum()) if not summary_df.empty else 0.0,
        "audit_passed": all_passed,
    }

    basis_df = pd.concat(all_basis_adj, ignore_index=True) if all_basis_adj else pd.DataFrame()
    lockouts_df = pd.concat(all_lockouts, ignore_index=True) if all_lockouts else pd.DataFrame()

    return HouseholdResult(
        household_id=household.household_id,
        as_of_date=as_of.isoformat(),
        solve_order=[a.account_id for a in ordered_accounts],
        account_results=account_results,
        account_summary_df=summary_df,
        household_kpis=hh_kpis,
        basis_adjustments_df=basis_df,
        lockouts_30d_df=lockouts_df,
        review_desk_exceptions=all_exceptions,
        audit_passed=all_passed,
        tax_ledger_df=tax_ledger_df,
    )
