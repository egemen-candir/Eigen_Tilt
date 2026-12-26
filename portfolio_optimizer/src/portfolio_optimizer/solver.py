"""Core low-rank CVXPY conic optimization engine (CLARABEL + HiGHS) with two-sided tax lots, net financing, §1259, and §1091."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import (
    BookType,
    ConstraintPriority,
    CostConfig,
    ObjectiveMode,
    OptimizationConfig,
    WashSaleMode,
)
from .data_loader import RiskModelData, resolve_reference_rate
from .tax_engine import TaxLotBook, audit_tax_and_wash_sales, replacement_sort_key


@dataclass
class TrackedConstraint:
    name: str
    group: str
    priority: str
    bound_type: str
    limit: float
    cvx_constraint: Any
    realized_fn: Any
    slack_var: Any = None
    note: str = ""
    direction: str = ""


@dataclass
class RawSolveOutput:
    """Numerical output from the core conic/MIP solver before full analytics packaging."""

    status: str
    solver_used: str
    solve_time_sec: float
    objective_value: float
    w: np.ndarray
    w_pos: np.ndarray
    w_neg: np.ndarray
    u_pos: np.ndarray
    u_neg: np.ndarray
    b_ticker: np.ndarray
    sh_new_ticker: np.ndarray
    s_lot: np.ndarray | None
    c_lot: np.ndarray | None
    used_elastic_relaxation: bool
    wash_sale_passes: int
    constraints_report: pd.DataFrame
    tax_audit: dict[str, Any]
    linear_tc_vec: np.ndarray
    market_impact_coeff: np.ndarray
    borrow_rate_vec: np.ndarray
    short_div_vec: np.ndarray
    debit_rate: float
    rebate_rate: float
    borrow_model_label: str
    reference_rate_used: float = 0.0
    reference_rate_source: str = ""
    warnings: list[str] = field(default_factory=list)


def compute_cost_vectors(
    risk_data: RiskModelData,
    cost_cfg: CostConfig,
    nav_usd: float,
    custom_tc: np.ndarray | None = None,
    custom_borrow: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Compute linear TC, 3/2-power market impact coeff, annual borrow rate, annual short div yield, and borrow label."""
    n = risk_data.n_assets
    adv = np.maximum(risk_data.adv_usd_21d, float(cost_cfg.adv_floor_usd))

    # 1. Linear Transaction Cost (one-way decimal fraction per unit weight traded)
    if not cost_cfg.enable_linear_tc:
        tc_vec = np.zeros(n, dtype=np.float64)
    elif custom_tc is not None:
        base = np.full(n, float(cost_cfg.linear_tc_bps) / 10_000.0, dtype=np.float64)
        tc_vec = np.where(np.isfinite(custom_tc), np.maximum(custom_tc, 0.0), base)
    elif cost_cfg.use_liquidity_spread_model:
        bps = float(cost_cfg.spread_base_bps) + float(cost_cfg.spread_coeff_bps) / np.sqrt(adv)
        tc_vec = np.clip(bps, 0.0, 500.0) / 10_000.0
    else:
        tc_vec = np.full(n, max(float(cost_cfg.linear_tc_bps), 0.0) / 10_000.0, dtype=np.float64)

    # 2. Fractional 3/2-power impact coefficient; dollar impact scales with trade dollars and ADV.
    if cost_cfg.enable_market_impact and float(cost_cfg.market_impact_kappa) > 0:
        sigma_d = risk_data.total_vol_daily
        mi_coeff = float(cost_cfg.market_impact_kappa) * sigma_d * np.power(float(nav_usd) / adv, 0.5)
        mi_coeff = np.nan_to_num(mi_coeff, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        mi_coeff = np.zeros(n, dtype=np.float64)

    # 3. Short Borrow Fee (separate per-name charge; never double-netted inside short cash rebate)
    borrow_label = cost_cfg.borrow_model_label
    if not cost_cfg.enable_borrow_cost:
        borrow_vec = np.zeros(n, dtype=np.float64)
        borrow_label = "Disabled"
    else:
        tiers = risk_data.crowding_tier
        tier_map = {
            "Extreme Squeeze Risk": float(cost_cfg.borrow_rate_extreme_bps) / 10_000.0,
            "Crowded": float(cost_cfg.borrow_rate_crowded_bps) / 10_000.0,
            "Elevated": float(cost_cfg.borrow_rate_elevated_bps) / 10_000.0,
            "Low": float(cost_cfg.borrow_rate_low_bps) / 10_000.0,
            "No Data": float(cost_cfg.borrow_rate_low_bps) / 10_000.0,
        }
        borrow_vec = np.array([tier_map.get(str(t), tier_map["Low"]) for t in tiers], dtype=np.float64)
        if custom_borrow is not None:
            has_custom = np.isfinite(custom_borrow)
            if np.any(has_custom):
                borrow_vec = np.where(has_custom, np.maximum(custom_borrow, 0.0), borrow_vec)
                borrow_label = "Custom Locate/Borrow CSV + Crowding-Tier Fallback"

    # 4. Expected Dividends Owed on Shorts (annualized dividend yield)
    if cost_cfg.enable_short_dividend_cost:
        short_div_vec = risk_data.dividend_yield.copy()
    else:
        short_div_vec = np.zeros(n, dtype=np.float64)

    return tc_vec, mi_coeff, borrow_vec, short_div_vec, borrow_label


def _build_asset_bounds(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    w0: np.ndarray,
    w_b: np.ndarray,
    extra_do_not_buy: set[str] | None = None,
    extra_do_not_short: set[str] | None = None,
    extra_recalled: set[str] | None = None,
    extra_locate_caps: dict[str, float] | None = None,
    allowed_long_mask: np.ndarray | None = None,
    allowed_short_mask: np.ndarray | None = None,
    allowed_trade_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Resolve global, active, per-ticker, restriction, locate/recall, liquidity, and crowding asset bounds."""
    n = risk_data.n_assets
    c = cfg.constraints
    idx_map = risk_data.ticker_to_idx

    if c.book_type == BookType.LONG_ONLY:
        lb = np.full(n, max(0.0, float(c.min_weight)), dtype=np.float64)
        ub = np.full(n, max(0.0, float(c.max_weight)), dtype=np.float64)
    else:
        lb = np.full(n, -abs(float(c.max_short_weight)), dtype=np.float64)
        ub = np.full(n, abs(float(c.max_weight)), dtype=np.float64)

    if c.active_weight_min is not None:
        lb = np.maximum(lb, w_b + float(c.active_weight_min))
    if c.active_weight_max is not None:
        ub = np.minimum(ub, w_b + float(c.active_weight_max))

    for t, bounds in c.asset_bounds.items():
        tu = str(t).strip().upper()
        if tu in idx_map and len(bounds) == 2:
            i = idx_map[tu]
            if bounds[0] is not None:
                lb[i] = float(bounds[0])
            if bounds[1] is not None:
                ub[i] = float(bounds[1])

    # Universe eligibility screens (for new entries; existing holdings can unwind)
    if c.min_adv_usd is not None and float(c.min_adv_usd) > 0:
        bad_adv = risk_data.adv_usd_21d < float(c.min_adv_usd)
        ub = np.where(bad_adv, np.minimum(ub, np.maximum(w0, 0.0)), ub)
        lb = np.where(bad_adv, np.maximum(lb, np.minimum(w0, 0.0)), lb)

    if c.min_market_cap_usd is not None and float(c.min_market_cap_usd) > 0:
        bad_mc = risk_data.market_cap_usd < float(c.min_market_cap_usd)
        ub = np.where(bad_mc, np.minimum(ub, np.maximum(w0, 0.0)), ub)
        lb = np.where(bad_mc, np.maximum(lb, np.minimum(w0, 0.0)), lb)

    for t in c.excluded_tickers:
        tu = str(t).strip().upper()
        if tu in idx_map:
            i = idx_map[tu]
            lb[i] = 0.0
            ub[i] = 0.0

    no_buy_mask = np.zeros(n, dtype=bool)
    no_sell_mask = np.zeros(n, dtype=bool)
    no_short_mask = np.zeros(n, dtype=bool)
    no_new_short_mask = np.zeros(n, dtype=bool)
    recall_mask = np.zeros(n, dtype=bool)
    no_trade_mask = np.zeros(n, dtype=bool)

    for t in c.do_not_buy:
        tu = str(t).strip().upper()
        if tu in idx_map:
            no_buy_mask[idx_map[tu]] = True
    if extra_do_not_buy:
        for t in extra_do_not_buy:
            tu = str(t).strip().upper()
            if tu in idx_map:
                no_buy_mask[idx_map[tu]] = True

    for t in c.do_not_sell:
        tu = str(t).strip().upper()
        if tu in idx_map:
            no_sell_mask[idx_map[tu]] = True

    for t in c.do_not_short:
        tu = str(t).strip().upper()
        if tu in idx_map:
            no_short_mask[idx_map[tu]] = True
            no_new_short_mask[idx_map[tu]] = True

    if extra_do_not_short:
        for t in extra_do_not_short:
            tu = str(t).strip().upper()
            if tu in idx_map:
                no_new_short_mask[idx_map[tu]] = True

    for t in c.no_trade:
        tu = str(t).strip().upper()
        if tu in idx_map:
            no_trade_mask[idx_map[tu]] = True

    # Short crowding hard blocks + locate caps + forced recalls
    if c.book_type != BookType.LONG_ONLY:
        if c.block_extreme_squeeze_shorts:
            no_short_mask |= (risk_data.crowding_tier == "Extreme Squeeze Risk")
        if c.block_crowded_shorts:
            no_short_mask |= risk_data.is_crowded_short

        # Locate availability caps (merged config + external locate CSV)
        merged_locates = dict(c.short_locate_caps)
        if extra_locate_caps:
            merged_locates.update(extra_locate_caps)
        for t, cap_w in merged_locates.items():
            tu = str(t).strip().upper()
            if tu in idx_map:
                i = idx_map[tu]
                # Locate cap bounds total short magnitude (existing shorts above cap can unwind)
                lb[i] = max(lb[i], -max(0.0, float(cap_w)))

        # Forced short recalls: must cover 100% of short position on next run (w_neg == 0)
        recalled_all = set(str(t).strip().upper() for t in c.recalled_tickers)
        if extra_recalled:
            recalled_all.update(str(t).strip().upper() for t in extra_recalled)
        for t in recalled_all:
            if t in idx_map:
                i = idx_map[t]
                recall_mask[i] = True
                no_short_mask[i] = True
                no_new_short_mask[i] = True
    else:
        no_short_mask[:] = True
        no_new_short_mask[:] = True

    # Apply no_short_mask (hard-blocks any short position)
    lb = np.where(no_short_mask, np.maximum(lb, 0.0), lb)
    # Apply no_new_short_mask (prevents increasing short exposure beyond existing short w0_neg)
    w0_neg = np.maximum(-w0, 0.0)
    lb = np.where(no_new_short_mask & ~no_short_mask, np.maximum(lb, -w0_neg), lb)

    if allowed_long_mask is not None:
        ub = np.where(~allowed_long_mask, np.minimum(ub, 0.0), ub)
    if allowed_short_mask is not None:
        lb = np.where(~allowed_short_mask, np.maximum(lb, 0.0), lb)
    if allowed_trade_mask is not None:
        no_trade_mask |= ~allowed_trade_mask

    # Locked / manual weights override bounds (except recalls on short side)
    locked_mask = np.zeros(n, dtype=bool)
    for t, val in c.locked_weights.items():
        tu = str(t).strip().upper()
        if tu in idx_map:
            i = idx_map[tu]
            lb[i] = float(val)
            ub[i] = float(val)
            locked_mask[i] = True
            no_buy_mask[i] = False
            no_sell_mask[i] = False
            no_trade_mask[i] = False

    lb = np.where(no_trade_mask & ~locked_mask, w0, lb)
    ub = np.where(no_trade_mask & ~locked_mask, w0, ub)

    bad = lb > ub
    if np.any(bad):
        mid = 0.5 * (lb[bad] + ub[bad])
        lb[bad] = mid
        ub[bad] = mid

    return {
        "lb": lb,
        "ub": ub,
        "no_buy_mask": no_buy_mask,
        "no_sell_mask": no_sell_mask,
        "no_short_mask": no_short_mask,
        "no_new_short_mask": no_new_short_mask,
        "recall_mask": recall_mask,
        "no_trade_mask": no_trade_mask,
        "locked_mask": locked_mask,
    }


def _solve_cvxpy_problem(
    prob: cp.Problem,
    solver_preference: list[str],
    has_power_cone: bool = False,
    has_socp: bool = False,
    tol: float = 1e-8,
    warm_start: bool = False,
) -> tuple[str, str]:
    """Run CVXPY solve across preferred conic solvers cleanly."""
    installed = set(cp.installed_solvers())
    candidates: list[str] = []
    for s in solver_preference:
        su = s.upper()
        if su not in installed:
            continue
        if su == "OSQP" and (has_power_cone or has_socp):
            continue
        candidates.append(su)
    for fallback in ("CLARABEL", "SCS", "ECOS", "OSQP"):
        if fallback in installed and fallback not in candidates:
            if fallback == "OSQP" and (has_power_cone or has_socp):
                continue
            candidates.append(fallback)

    last_status = "solver_error"
    last_solver = candidates[0] if candidates else "NONE"

    for solver_name in candidates:
        last_solver = solver_name
        kwargs: dict[str, Any] = {}
        if solver_name == "CLARABEL":
            eff_tol = max(tol, 1e-6) if has_power_cone else tol
            kwargs = {
                "tol_gap_abs": eff_tol,
                "tol_gap_rel": eff_tol,
                "tol_feas": eff_tol,
                "max_iter": 250,
            }
        elif solver_name == "SCS":
            kwargs = {"eps": max(tol * 100.0, 1e-6), "max_iters": 5000}
        elif solver_name == "OSQP":
            kwargs = {"eps_abs": tol, "eps_rel": tol, "max_iter": 10000}

        try:
            prob.solve(solver=solver_name, warm_start=warm_start, **kwargs)
            last_status = str(prob.status)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return last_status, solver_name
        except Exception:
            last_status = "solver_error"
            continue

    return last_status, last_solver


def _build_constraints_report(
    tracked: list[TrackedConstraint],
    w_val: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for tc in tracked:
        try:
            realized = float(tc.realized_fn(w_val))
        except Exception:
            realized = np.nan

        try:
            dv = tc.cvx_constraint.dual_value if tc.cvx_constraint is not None else None
            if dv is None:
                dual_val = 0.0
            else:
                arr = np.asarray(dv, dtype=np.float64)
                dual_val = float(arr.item()) if arr.size == 1 else float(np.linalg.norm(arr))
        except Exception:
            dual_val = np.nan

        slack_val = 0.0
        if tc.slack_var is not None and tc.slack_var.value is not None:
            s_arr = np.asarray(tc.slack_var.value, dtype=np.float64)
            slack_val = float(np.max(np.maximum(s_arr, 0.0))) if s_arr.size > 1 else float(max(float(s_arr), 0.0))

        if np.isfinite(realized):
            if tc.bound_type == "<=":
                gap = tc.limit - realized
                viol = max(0.0, realized - tc.limit)
            elif tc.bound_type == ">=":
                gap = realized - tc.limit
                viol = max(0.0, tc.limit - realized)
            else:
                gap = -abs(realized - tc.limit)
                viol = abs(realized - tc.limit)
        else:
            gap = np.nan
            viol = np.nan

        is_binding = bool(
            (np.isfinite(gap) and abs(gap) <= 1e-4)
            or (np.isfinite(dual_val) and abs(dual_val) > 1e-6)
            or slack_val > 1e-6
            or tc.group in ("constructive_sale", "recall")
        )
        rows.append(
            {
                "constraint": tc.name,
                "group": tc.group,
                "direction": tc.direction,
                "priority": tc.priority,
                "bound_type": tc.bound_type,
                "limit": float(tc.limit),
                "realized": realized,
                "slack_used": slack_val,
                "violation": float(viol) if np.isfinite(viol) else 0.0,
                "binding": is_binding,
                "shadow_price": dual_val,
                "reason": tc.note,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "constraint", "group", "direction", "priority", "bound_type", "limit",
                "realized", "slack_used", "violation", "binding", "shadow_price", "reason",
            ]
        )
    df = pd.DataFrame(rows)
    return df.sort_values(["violation", "binding", "shadow_price"], ascending=[False, False, False]).reset_index(drop=True)


def _compute_partial_disallowance_lot_coeffs(
    lots_df: pd.DataFrame,
    prior_rep_weight_by_cik: dict[str, float],
    prior_reps: list[Any],
    risk_data: RiskModelData,
    nav_usd: float,
    hard_block: bool = False,
    sale_weights: np.ndarray | None = None,
    account_id: str = "DEFAULT",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute partial wash-sale objective coefficients and matched replacement weights.

    Ordering and replacement consumption:
      - Loss lots are processed in acquisition order `(acquired_date, lot_id)` (independent of input row order).
      - Replacement lots are sorted in acquisition order `(acquired_date, acquired_time, account_id, lot_id)`.
      - Remaining replacement capacity is keyed by `(account_id, lot_id)`; sold weight is subtracted only from
        replacements belonging to `account_id`, and self-exclusion skips only matching `(account_id, lot_id)`.
      - When `sale_weights` is provided (post-solve allocation pass), any replacement lot shares sold in
        `sale_weights` are deducted from replacement availability, and each loss lot only consumes replacement
        capacity up to its actual `sale_weights[i]` (while still recording the replacement weight it faces if
        it were to sell, preventing pass-to-pass oscillation on unsold lots).

    Returns (eff_tax_coeff, matched_rep_weight, hard_block_mask):
      - When `matched_w >= lot_w` (100% disallowed): `eff_tax_coeff[i] = 0.0` (zero immediate tax benefit).
      - When `0 < matched_w < lot_w` (partial disallowance): keeps statutory unit `eff_tax_coeff[i] < 0`
        and returns `matched_rep_weight[i] = matched_w` for the statutory exact per-lot binary MILP / fallback.
    """
    m = len(lots_df)
    eff = lots_df["effective_tax_cost_per_nav"].to_numpy(dtype=np.float64).copy()
    matched_rep = np.zeros(m, dtype=np.float64)
    hard_lock = np.zeros(m, dtype=bool)
    if m == 0 or (not prior_rep_weight_by_cik and not prior_reps):
        return eff, matched_rep, hard_lock

    px_arr = risk_data.last_close
    nav_safe = max(float(nav_usd), 1e-12)

    # Sort replacements by canonical P4 key and deduct own-account replacement lot shares sold in this trade (M2 / TW-2)
    sorted_reps = sorted(prior_reps, key=replacement_sort_key)
    sold_w_by_lot_id: dict[str, float] = {}
    if sale_weights is not None and len(sale_weights) == m:
        for i in range(m):
            lid_i = str(lots_df.iloc[i]["lot_id"])
            sold_w_by_lot_id[lid_i] = sold_w_by_lot_id.get(lid_i, 0.0) + max(0.0, float(sale_weights[i]))

    rem_rep_w: dict[tuple[str, str], float] = {}
    for rep in sorted_reps:
        if rep.ticker not in risk_data.ticker_to_idx:
            continue
        t_idx = risk_data.ticker_to_idx[rep.ticker]
        base_w = (float(rep.shares) * float(px_arr[t_idx])) / nav_safe
        own_sold = sold_w_by_lot_id.get(rep.lot_id, 0.0) if rep.account_id == account_id else 0.0
        rem_rep_w[(rep.account_id, rep.lot_id)] = max(0.0, base_w - own_sold)

    # Process source lots in statutory acquisition order: (acquired_date, lot_id)
    def _lot_acq_key(idx: int) -> tuple[str, str]:
        d_s = str(lots_df.iloc[idx].get("acquired_date", "") or "").strip()[:10]
        return (d_s if d_s else "9999-12-31", str(lots_df.iloc[idx]["lot_id"]))

    ordered_indices = sorted(range(m), key=_lot_acq_key)

    for i in ordered_indices:
        lot = lots_df.iloc[i]
        if not bool(lot["is_loss"]) or eff[i] >= -1e-12:
            continue
        ws_id = str(lot["wash_sale_group_id"])
        lot_id = str(lot["lot_id"])
        lot_w = float(lot["weight"])

        avail_w = 0.0
        for rep in sorted_reps:
            if rep.wash_sale_group_id != ws_id or (rep.account_id == account_id and rep.lot_id == lot_id):
                continue
            avail_w += rem_rep_w.get((rep.account_id, rep.lot_id), 0.0)

        if avail_w <= 1e-12:
            continue

        if hard_block:
            hard_lock[i] = True
            eff[i] = 0.0
            continue

        # Replacement weight this lot faces if sold
        faced_w = min(lot_w, avail_w)
        matched_rep[i] = faced_w
        if faced_w >= lot_w - 1e-12:
            # 100% of this loss lot is matched by prior replacement shares -> zero immediate tax value
            eff[i] = 0.0

        # Replacement capacity consumed from the shared pool passed to later-acquired lots:
        # - With `sale_weights`: consume only actual sold weight `sale_weights[i]` (unsold lots consume 0).
        # - On initial pre-solve pass (`sale_weights is None`): locked lots consume 0; unlocked lots consume up to `lot_w`.
        if sale_weights is not None and len(sale_weights) == m:
            consume_cap = max(0.0, float(sale_weights[i]))
        elif bool(lot.get("hard_locked_hold", False)):
            consume_cap = 0.0
        else:
            consume_cap = lot_w

        to_consume = min(consume_cap, avail_w)
        if to_consume > 1e-12:
            for rep in sorted_reps:
                if to_consume <= 1e-12:
                    break
                if rep.wash_sale_group_id != ws_id or (rep.account_id == account_id and rep.lot_id == lot_id):
                    continue
                rep_key = (rep.account_id, rep.lot_id)
                av = rem_rep_w.get(rep_key, 0.0)
                if av <= 1e-12:
                    continue
                take = min(to_consume, av)
                rem_rep_w[rep_key] = av - take
                to_consume -= take

    return eff, matched_rep, hard_lock


def _solve_convex_single_pass(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    alpha: np.ndarray,
    w0: np.ndarray,
    w_b: np.ndarray,
    tc_vec: np.ndarray,
    mi_coeff: np.ndarray,
    borrow_vec: np.ndarray,
    short_div_vec: np.ndarray,
    lot_book: TaxLotBook | None = None,
    extra_do_not_buy: set[str] | None = None,
    extra_do_not_short: set[str] | None = None,
    extra_recalled: set[str] | None = None,
    extra_locate_caps: dict[str, float] | None = None,
    locked_long_loss_lot_indices: set[int] | None = None,
    locked_short_loss_lot_indices: set[int] | None = None,
    mip_zero_benefit_long_lots: set[int] | None = None,
    mip_exact_min_long_lots: dict[int, float] | None = None,
    fallback_zero_benefit_long_lots: set[int] | None = None,
    mip_zero_benefit_short_lots: set[int] | None = None,
    mip_exact_min_short_lots: dict[int, float] | None = None,
    fallback_zero_benefit_short_lots: set[int] | None = None,
    allowed_long_mask: np.ndarray | None = None,
    allowed_short_mask: np.ndarray | None = None,
    allowed_trade_mask: np.ndarray | None = None,
    l1_sparsity_weights: np.ndarray | tuple[np.ndarray | None, np.ndarray | None] | None = None,
    force_all_soft: bool = False,
    override_max_te: float | None = None,
    override_risk_aversion_scale: float | None = None,
    debit_rate_override: float | None = None,
    rebate_rate_override: float | None = None,
    warm_start: bool = False,
    sale_weights_long: np.ndarray | None = None,
    sale_weights_short: np.ndarray | None = None,
) -> tuple[str, str, float, dict[str, Any]]:
    """Build and solve one low-rank CVXPY conic optimization problem."""
    n = risk_data.n_assets
    r = risk_data.L.shape[1]
    c = cfg.constraints
    o = cfg.objective
    cost_cfg = cfg.costs
    tax_cfg = cfg.tax
    nav = float(cfg.nav_usd)

    use_long_lots = bool(tax_cfg.enabled and lot_book is not None and lot_book.has_long_lots)
    is_long_only = c.book_type == BookType.LONG_ONLY
    use_short_lots = bool((not is_long_only) and tax_cfg.enabled and lot_book is not None and lot_book.has_short_lots)

    # Combine do-not-buy (user + 30d long loss lookback + §1259 constructive sale + same-rebalance conflict locks)
    dnb_all: set[str] = set(extra_do_not_buy or ())
    dns_all: set[str] = set(extra_do_not_short or ())

    if lot_book is not None:
        if tax_cfg.enforce_wash_sale_30d:
            dnb_all.update(lot_book.lookback_blocked_tickers)
            dns_all.update(lot_book.lookback_short_blocked_tickers)
        if tax_cfg.enforce_constructive_sale_1259:
            dnb_all.update(lot_book.cs_block_new_longs.keys())
            dns_all.update(lot_book.cs_block_new_shorts.keys())

    bounds = _build_asset_bounds(
        risk_data,
        cfg,
        w0,
        w_b,
        extra_do_not_buy=dnb_all,
        extra_do_not_short=dns_all,
        extra_recalled=extra_recalled,
        extra_locate_caps=extra_locate_caps,
        allowed_long_mask=allowed_long_mask,
        allowed_short_mask=allowed_short_mask,
        allowed_trade_mask=allowed_trade_mask,
    )
    lb = bounds["lb"]
    ub = bounds["ub"]
    no_buy_mask = bounds["no_buy_mask"]
    no_sell_mask = bounds["no_sell_mask"]
    no_new_short_mask = bounds["no_new_short_mask"]
    recall_mask = bounds["recall_mask"]
    no_trade_mask = bounds["no_trade_mask"]

    # Decision variables
    w_pos = cp.Variable(n, nonneg=True, name="w_pos")
    if is_long_only:
        w_neg_var = None
        w = w_pos
    else:
        w_neg_var = cp.Variable(n, nonneg=True, name="w_neg")
        w = w_pos - w_neg_var

    u_pos = cp.Variable(n, nonneg=True, name="u_pos")
    u_neg = cp.Variable(n, nonneg=True, name="u_neg")

    constraints: list[cp.Constraint] = [w - w0 == u_pos - u_neg]
    tracked: list[TrackedConstraint] = []
    soft_penalty_terms: list[cp.Expression] = []

    def _eff_priority(group: str) -> tuple[ConstraintPriority, float]:
        if force_all_soft:
            prio = c.get_priority(group)
            if prio == ConstraintPriority.HARD:
                return ConstraintPriority.SOFT_HIGH, 100.0
            return prio, c.get_soft_penalty(group)
        prio = c.get_priority(group)
        return prio, c.get_soft_penalty(group)

    # Box bounds on w_pos / w_neg (use exact equality == 0 on zero-width bounds to keep CLARABEL strictly interior)
    ub_pos = np.maximum(ub, 0.0)
    lb_pos = np.maximum(lb, 0.0)
    zero_pos = ub_pos <= 1e-12
    if np.any(zero_pos):
        constraints.append(w_pos[zero_pos] == 0.0)
    if np.any(~zero_pos):
        constraints.append(w_pos[~zero_pos] <= ub_pos[~zero_pos])
    if np.any(lb_pos > 1e-12):
        constraints.append(w_pos[lb_pos > 1e-12] >= lb_pos[lb_pos > 1e-12])

    if not is_long_only and w_neg_var is not None:
        ub_neg = np.maximum(-lb, 0.0)
        lb_neg = np.maximum(-ub, 0.0)
        zero_neg = ub_neg <= 1e-12
        if np.any(zero_neg):
            constraints.append(w_neg_var[zero_neg] == 0.0)
        if np.any(~zero_neg):
            constraints.append(w_neg_var[~zero_neg] <= ub_neg[~zero_neg])
        if np.any(lb_neg > 1e-12):
            constraints.append(w_neg_var[lb_neg > 1e-12] >= lb_neg[lb_neg > 1e-12])

    # Directional restriction locks
    # Note: for tickers with existing shorts, buying to cover (u_pos) is allowed even if no_buy_mask blocks NEW longs;
    # so no_buy_mask restricts w_pos <= w0_pos (and b_lot == 0 if long lot tracked)!
    w0_pos = np.maximum(w0, 0.0)
    w0_neg = np.maximum(-w0, 0.0)
    if np.any(no_buy_mask):
        constraints.append(w_pos[no_buy_mask] <= w0_pos[no_buy_mask])
        # When no short exists on that ticker, also enforce u_pos == 0
        no_buy_no_short = no_buy_mask & (w0_neg <= 1e-12)
        if np.any(no_buy_no_short):
            constraints.append(u_pos[no_buy_no_short] == 0.0)
    if np.any(no_sell_mask):
        constraints.append(u_neg[no_sell_mask] == 0.0)
    if not is_long_only and w_neg_var is not None and np.any(no_new_short_mask):
        constraints.append(w_neg_var[no_new_short_mask] <= w0_neg[no_new_short_mask])
    if np.any(no_trade_mask):
        constraints.append(u_pos[no_trade_mask] == 0.0)
        constraints.append(u_neg[no_trade_mask] == 0.0)

    # Record Symmetric IRC §1233/§1259 household long/short blocks and Forced Short Recalls in constraints_report
    if lot_book is not None and tax_cfg.enforce_constructive_sale_1259:
        for t, info in sorted(lot_book.cs_block_new_shorts.items()):
            if t in risk_data.ticker_to_idx:
                ti = risk_data.ticker_to_idx[t]
                tracked.append(
                    TrackedConstraint(
                        name=f"§1233/§1259 Block New Short: {t}",
                        group="constructive_sale",
                        priority=ConstraintPriority.HARD.value,
                        bound_type="<=",
                        limit=float(w0_neg[ti]),
                        cvx_constraint=None,
                        realized_fn=lambda wv, idx=ti: float(max(-wv[idx], 0.0)),
                        note=info["reason"],
                        direction=str(info.get("direction", "BLOCK_NEW_SHORT")),
                    )
                )
        for t, info in sorted(lot_book.cs_block_new_longs.items()):
            if t in risk_data.ticker_to_idx:
                ti = risk_data.ticker_to_idx[t]
                tracked.append(
                    TrackedConstraint(
                        name=f"§1233(b)/§1259 Block New Long: {t}",
                        group="constructive_sale",
                        priority=ConstraintPriority.HARD.value,
                        bound_type="<=",
                        limit=float(w0_pos[ti]),
                        cvx_constraint=None,
                        realized_fn=lambda wv, idx=ti: float(max(wv[idx], 0.0)),
                        note=info["reason"],
                        direction=str(info.get("direction", "BLOCK_NEW_LONG")),
                    )
                )

    if not is_long_only and np.any(recall_mask):
        for ti in np.where(recall_mask)[0]:
            t_name = risk_data.tickers[int(ti)]
            tracked.append(
                TrackedConstraint(
                    name=f"Short Recall Forced Cover: {t_name}",
                    group="recall",
                    priority=ConstraintPriority.HARD.value,
                    bound_type="==",
                    limit=0.0,
                    cvx_constraint=None,
                    realized_fn=lambda wv, idx=int(ti): float(max(-wv[idx], 0.0)),
                    note="Prime broker recall: full short cover required",
                )
            )

    # ------------------------------------------------------------------
    # Two-Sided Tax-Lot Decision Variables & Accounting (LONG + SHORT)
    # ------------------------------------------------------------------
    s_lot_var = None
    b_lot_var = None
    long_lot_ticker_indices: np.ndarray | None = None

    c_lot_var = None
    sh_new_lot_var = None
    short_lot_ticker_indices: np.ndarray | None = None

    realized_st_terms: list[cp.Expression] = []
    realized_lt_terms: list[cp.Expression] = []
    net_realized_terms: list[cp.Expression] = []
    tax_obj_terms: list[cp.Expression] = []

    # Track actually evaluated per-lot objective parameters for honest diagnostics (F2 / F3)
    used_eff_long: np.ndarray | None = None
    used_shift_long: np.ndarray | None = None
    used_matched_long: np.ndarray | None = None
    used_regime_long: list[str] = []
    used_eff_short: np.ndarray | None = None
    used_shift_short: np.ndarray | None = None
    used_matched_short: np.ndarray | None = None
    used_regime_short: list[str] = []

    if use_long_lots and lot_book is not None:
        lots = lot_book.long_lots_df
        m_lots = len(lots)
        lot_w = lots["weight"].to_numpy(dtype=np.float64)
        lot_t_idx = lots["ticker_idx"].to_numpy(dtype=int)
        s_lot_var = cp.Variable(m_lots, nonneg=True, name="s_lot")
        constraints.append(s_lot_var <= lot_w)

        eff_tax_coeff, matched_rep_long, prior_hard_lock = _compute_partial_disallowance_lot_coeffs(
            lots,
            lot_book.prior_long_replacement_weight_by_cik,
            lot_book.prior_long_replacements,
            risk_data,
            nav,
            hard_block=tax_cfg.hard_block_prior_30d_buys,
            sale_weights=sale_weights_long,
            account_id=lot_book.account_id,
        )

        lock_lot_mask = lots["hard_locked_hold"].to_numpy(dtype=bool).copy() | prior_hard_lock
        if locked_long_loss_lot_indices:
            for li in locked_long_loss_lot_indices:
                if 0 <= li < m_lots:
                    lock_lot_mask[li] = True
        lock_lot_mask |= no_sell_mask[lot_t_idx] | no_trade_mask[lot_t_idx]
        if np.any(lock_lot_mask):
            constraints.append(s_lot_var[lock_lot_mask] == 0.0)

        # Apply exact per-lot binary MILP regime (z_l == 1 -> s >= r, exact eff*(s-r); z_l == 0 -> s <= r, eff=0)
        # or zero-benefit fallback (eff=0, no upper cap). Never apply an unconstrained constant shift on s_lot.
        exact_min_l = mip_exact_min_long_lots or {}
        zero_mip_l = mip_zero_benefit_long_lots or set()
        zero_fb_l = fallback_zero_benefit_long_lots or set()
        long_rep_shift = np.zeros(m_lots, dtype=np.float64)
        used_regime_long = ["UNCONFLICTED"] * m_lots
        unit_g = lots["unit_gain_ratio"].to_numpy(dtype=np.float64)
        allowed_unit_g_l = unit_g.copy()
        allowed_shift_l = np.zeros(m_lots, dtype=np.float64)

        for li in range(m_lots):
            if unit_g[li] < -1e-12:
                if prior_hard_lock[li]:
                    used_regime_long[li] = "HARD_BLOCK"
                    allowed_unit_g_l[li] = 0.0
                    continue
                if matched_rep_long[li] >= lot_w[li] - 1e-12 and matched_rep_long[li] > 1e-12:
                    used_regime_long[li] = "FULL_DISALLOWANCE"
                    allowed_unit_g_l[li] = 0.0
                    continue
            is_partial_conflict = (eff_tax_coeff[li] < -1e-12) and (1e-12 < matched_rep_long[li] < lot_w[li] - 1e-12)
            if not is_partial_conflict:
                continue
            if lock_lot_mask[li]:
                eff_tax_coeff[li] = 0.0
                allowed_unit_g_l[li] = 0.0
                used_regime_long[li] = "LOCKED"
                continue
            if (li in exact_min_l) and (li not in zero_fb_l):
                r_floor = min(float(exact_min_l[li]), float(lot_w[li]))
                ti = int(lot_t_idx[li])
                buy_blocked_ti = bool(no_buy_mask[ti] or no_trade_mask[ti])
                max_net_sell = max(0.0, float(w0_pos[ti]) - max(float(lb[ti]), 0.0))
                if buy_blocked_ti and r_floor > max_net_sell + 1e-9:
                    # Pass-2 wash-sale buy block makes selling >= r_floor impossible under lb[ti]; demote cleanly to z=0
                    eff_tax_coeff[li] = 0.0
                    allowed_unit_g_l[li] = 0.0
                    used_regime_long[li] = "Z0_DEMOTED"
                    if r_floor > 1e-12:
                        constraints.append(s_lot_var[li] <= r_floor)
                elif r_floor > 1e-12:
                    constraints.append(s_lot_var[li] >= r_floor)
                    long_rep_shift[li] = r_floor
                    allowed_shift_l[li] = r_floor
                    used_regime_long[li] = "Z1_EXACT_MIN"
            elif (li in zero_mip_l) and (li not in zero_fb_l):
                # statutory exact binary z_l = 0 regime: enforce s_lot <= matched_rep_long[li] and zero immediate benefit
                eff_tax_coeff[li] = 0.0
                allowed_unit_g_l[li] = 0.0
                used_regime_long[li] = "Z0_ZERO_REGIME"
                r_cap = min(float(matched_rep_long[li]), float(lot_w[li]))
                if r_cap > 1e-12:
                    constraints.append(s_lot_var[li] <= r_cap)
            else:
                # Conservative zero-benefit fallback (count/time/solver fallback only: zero coeff, no upper cap)
                eff_tax_coeff[li] = 0.0
                allowed_unit_g_l[li] = 0.0
                used_regime_long[li] = "ZERO_BENEFIT_FALLBACK"

        used_eff_long = eff_tax_coeff.copy()
        used_shift_long = long_rep_shift.copy()
        used_matched_long = matched_rep_long.copy()

        unique_lot_t = np.unique(lot_t_idx)
        long_lot_ticker_indices = unique_lot_t
        local_pos = {int(t_i): k for k, t_i in enumerate(unique_lot_t)}
        rows_sp = [local_pos[int(t_i)] for t_i in lot_t_idx]
        A_lot_sub = sp.csc_matrix(
            (np.ones(m_lots, dtype=np.float64), (rows_sp, np.arange(m_lots))),
            shape=(len(unique_lot_t), m_lots),
        )
        b_lot_var = cp.Variable(len(unique_lot_t), nonneg=True, name="b_lot")

        sold_sub = A_lot_sub @ s_lot_var
        constraints.append(w_pos[unique_lot_t] == w0_pos[unique_lot_t] - sold_sub + b_lot_var)
        constraints.append(u_pos[unique_lot_t] >= b_lot_var)
        constraints.append(u_neg[unique_lot_t] >= sold_sub)

        b_block = no_buy_mask[unique_lot_t] | no_trade_mask[unique_lot_t]
        if np.any(b_block):
            constraints.append(b_lot_var[b_block] == 0.0)

        # Gain and tax budgets strictly use ALLOWED realized amounts (disallowed losses cannot offset taxable gains, F7)
        is_st = (lots["term"] == "ST").to_numpy(dtype=bool)
        realized_st_terms.append(np.where(is_st, allowed_unit_g_l, 0.0) @ (s_lot_var - allowed_shift_l))
        realized_lt_terms.append(np.where(~is_st, allowed_unit_g_l, 0.0) @ (s_lot_var - allowed_shift_l))
        net_realized_terms.append(allowed_unit_g_l @ (s_lot_var - allowed_shift_l))
        tax_obj_terms.append(float(tax_cfg.tax_aversion) * (eff_tax_coeff @ (s_lot_var - long_rep_shift)))

    if use_short_lots and lot_book is not None and w_neg_var is not None:
        slots = lot_book.short_lots_df
        m_slots = len(slots)
        slot_w = slots["weight"].to_numpy(dtype=np.float64)
        slot_t_idx = slots["ticker_idx"].to_numpy(dtype=int)
        c_lot_var = cp.Variable(m_slots, nonneg=True, name="c_lot")
        constraints.append(c_lot_var <= slot_w)

        s_eff_coeff, matched_rep_short, s_prior_hard_lock = _compute_partial_disallowance_lot_coeffs(
            slots,
            lot_book.prior_short_replacement_weight_by_cik,
            lot_book.prior_short_replacements,
            risk_data,
            nav,
            hard_block=tax_cfg.hard_block_prior_30d_buys,
            sale_weights=sale_weights_short,
            account_id=lot_book.account_id,
        )

        lock_slot_mask = slots["hard_locked_hold"].to_numpy(dtype=bool).copy() | s_prior_hard_lock
        if locked_short_loss_lot_indices:
            for li in locked_short_loss_lot_indices:
                if 0 <= li < m_slots:
                    lock_slot_mask[li] = True
        # Note: recalls override hard_locked_hold so a recalled short MUST cover!
        lock_slot_mask = lock_slot_mask & (~recall_mask[slot_t_idx])
        lock_slot_mask |= no_trade_mask[slot_t_idx]
        if np.any(lock_slot_mask):
            constraints.append(c_lot_var[lock_slot_mask] == 0.0)

        exact_min_s = mip_exact_min_short_lots or {}
        zero_mip_s = mip_zero_benefit_short_lots or set()
        zero_fb_s = fallback_zero_benefit_short_lots or set()
        short_rep_shift = np.zeros(m_slots, dtype=np.float64)
        used_regime_short = ["UNCONFLICTED"] * m_slots
        s_unit_g = slots["unit_gain_ratio"].to_numpy(dtype=np.float64)
        allowed_unit_g_s = s_unit_g.copy()
        allowed_shift_s = np.zeros(m_slots, dtype=np.float64)

        for li in range(m_slots):
            if s_unit_g[li] < -1e-12:
                if s_prior_hard_lock[li]:
                    used_regime_short[li] = "HARD_BLOCK"
                    allowed_unit_g_s[li] = 0.0
                    continue
                if matched_rep_short[li] >= slot_w[li] - 1e-12 and matched_rep_short[li] > 1e-12:
                    used_regime_short[li] = "FULL_DISALLOWANCE"
                    allowed_unit_g_s[li] = 0.0
                    continue
            is_partial_conflict = (s_eff_coeff[li] < -1e-12) and (1e-12 < matched_rep_short[li] < slot_w[li] - 1e-12)
            if not is_partial_conflict:
                continue
            if lock_slot_mask[li]:
                s_eff_coeff[li] = 0.0
                allowed_unit_g_s[li] = 0.0
                used_regime_short[li] = "LOCKED"
                continue
            if (li in exact_min_s) and (li not in zero_fb_s):
                r_floor = min(float(exact_min_s[li]), float(slot_w[li]))
                ti = int(slot_t_idx[li])
                sh_blocked_ti = bool(no_new_short_mask[ti] or no_trade_mask[ti])
                max_net_cov = max(0.0, float(w0_neg[ti]) - max(float(-ub[ti]), 0.0))
                if sh_blocked_ti and r_floor > max_net_cov + 1e-9:
                    s_eff_coeff[li] = 0.0
                    allowed_unit_g_s[li] = 0.0
                    used_regime_short[li] = "Z0_DEMOTED"
                    if r_floor > 1e-12:
                        constraints.append(c_lot_var[li] <= r_floor)
                elif r_floor > 1e-12:
                    constraints.append(c_lot_var[li] >= r_floor)
                    short_rep_shift[li] = r_floor
                    allowed_shift_s[li] = r_floor
                    used_regime_short[li] = "Z1_EXACT_MIN"
            elif (li in zero_mip_s) and (li not in zero_fb_s):
                # statutory exact binary z_s = 0 regime: enforce c_lot <= matched_rep_short[li] and zero immediate benefit
                s_eff_coeff[li] = 0.0
                allowed_unit_g_s[li] = 0.0
                used_regime_short[li] = "Z0_ZERO_REGIME"
                r_cap = min(float(matched_rep_short[li]), float(slot_w[li]))
                if r_cap > 1e-12:
                    constraints.append(c_lot_var[li] <= r_cap)
            else:
                s_eff_coeff[li] = 0.0
                allowed_unit_g_s[li] = 0.0
                used_regime_short[li] = "ZERO_BENEFIT_FALLBACK"

        used_eff_short = s_eff_coeff.copy()
        used_shift_short = short_rep_shift.copy()
        used_matched_short = matched_rep_short.copy()

        unique_slot_t = np.unique(slot_t_idx)
        short_lot_ticker_indices = unique_slot_t
        local_pos_s = {int(t_i): k for k, t_i in enumerate(unique_slot_t)}
        rows_sp_s = [local_pos_s[int(t_i)] for t_i in slot_t_idx]
        A_slot_sub = sp.csc_matrix(
            (np.ones(m_slots, dtype=np.float64), (rows_sp_s, np.arange(m_slots))),
            shape=(len(unique_slot_t), m_slots),
        )
        sh_new_lot_var = cp.Variable(len(unique_slot_t), nonneg=True, name="sh_new_lot")

        cov_sub = A_slot_sub @ c_lot_var
        constraints.append(w_neg_var[unique_slot_t] == w0_neg[unique_slot_t] - cov_sub + sh_new_lot_var)
        constraints.append(u_pos[unique_slot_t] >= cov_sub)
        constraints.append(u_neg[unique_slot_t] >= sh_new_lot_var)

        sh_block = no_new_short_mask[unique_slot_t] | no_trade_mask[unique_slot_t]
        if np.any(sh_block):
            constraints.append(sh_new_lot_var[sh_block] == 0.0)

        # Gain and tax budgets strictly use ALLOWED realized amounts (F7)
        s_is_st = (slots["term"] == "ST").to_numpy(dtype=bool)
        realized_st_terms.append(np.where(s_is_st, allowed_unit_g_s, 0.0) @ (c_lot_var - allowed_shift_s))
        realized_lt_terms.append(np.where(~s_is_st, allowed_unit_g_s, 0.0) @ (c_lot_var - allowed_shift_s))
        net_realized_terms.append(allowed_unit_g_s @ (c_lot_var - allowed_shift_s))
        tax_obj_terms.append(float(tax_cfg.tax_aversion) * (s_eff_coeff @ (c_lot_var - short_rep_shift)))

    use_any_lots = bool(use_long_lots or use_short_lots)
    tax_obj_expr: cp.Expression = cp.sum(tax_obj_terms) if tax_obj_terms else cp.Constant(0.0)

    if use_any_lots:
        realized_st_expr = cp.sum(realized_st_terms)
        realized_lt_expr = cp.sum(realized_lt_terms)
        net_realized_gain_expr = cp.sum(net_realized_terms)
        st_r = float(tax_cfg.effective_st_rate)
        lt_r = float(tax_cfg.effective_lt_rate)
        # statutory / G5 (TR-5): cap max(ST_rate * net_allowed, LT_rate * net_allowed) on allowed amounts.
        # This convex linear-epigraph bound is never below the statutory netted tax liability (conservative on LT net gain).
        tax_cap_bound_expr = cp.maximum(st_r * net_realized_gain_expr, lt_r * net_realized_gain_expr)

        tax_prio, tax_pen = _eff_priority("tax")
        gain_cap_pct: float | None = None
        if tax_cfg.max_net_realized_gain_pct is not None:
            gain_cap_pct = float(tax_cfg.max_net_realized_gain_pct)
        if tax_cfg.max_net_realized_gain_usd is not None:
            usd_pct = float(tax_cfg.max_net_realized_gain_usd) / max(nav, 1e-12)
            gain_cap_pct = usd_pct if gain_cap_pct is None else min(gain_cap_pct, usd_pct)

        if gain_cap_pct is not None:
            if tax_prio == ConstraintPriority.HARD:
                con = net_realized_gain_expr <= gain_cap_pct
                s_var = None
            else:
                s_var = cp.Variable(nonneg=True)
                con = net_realized_gain_expr <= gain_cap_pct + s_var
                soft_penalty_terms.append(tax_pen * s_var)
            constraints.append(con)
            tracked.append(
                TrackedConstraint(
                    name="Max Net Realized Capital Gain (% NAV)",
                    group="tax",
                    priority=tax_prio.value,
                    bound_type="<=",
                    limit=gain_cap_pct,
                    cvx_constraint=con,
                    realized_fn=lambda _w, expr=net_realized_gain_expr: float(expr.value) if expr.value is not None else 0.0,
                    slack_var=s_var,
                )
            )

        tax_cap_pct: float | None = None
        if tax_cfg.max_tax_liability_pct is not None:
            tax_cap_pct = float(tax_cfg.max_tax_liability_pct)
        if tax_cfg.max_tax_liability_usd is not None:
            t_usd_pct = float(tax_cfg.max_tax_liability_usd) / max(nav, 1e-12)
            tax_cap_pct = t_usd_pct if tax_cap_pct is None else min(tax_cap_pct, t_usd_pct)

        if tax_cap_pct is not None:
            if tax_prio == ConstraintPriority.HARD:
                con = tax_cap_bound_expr <= tax_cap_pct
                s_var = None
            else:
                s_var = cp.Variable(nonneg=True)
                con = tax_cap_bound_expr <= tax_cap_pct + s_var
                soft_penalty_terms.append(tax_pen * s_var)
            constraints.append(con)

            def _eval_netted_tax_pct(
                _w: np.ndarray,
                st_e=realized_st_expr,
                lt_e=realized_lt_expr,
                sr: float = st_r,
                lr: float = lt_r,
            ) -> float:
                nst = float(st_e.value) if st_e.value is not None else 0.0
                nlt = float(lt_e.value) if lt_e.value is not None else 0.0
                if (nst > 1e-12 and nlt < -1e-12) or (nst < -1e-12 and nlt > 1e-12):
                    comb = nst + nlt
                    if abs(comb) <= 1e-12:
                        return 0.0
                    if (comb > 0.0 and nst > 0.0) or (comb < 0.0 and nst < 0.0):
                        return sr * comb
                    return lr * comb
                return sr * nst + lr * nlt

            tracked.append(
                TrackedConstraint(
                    name="Max Tax Liability (% NAV)",
                    group="tax",
                    priority=tax_prio.value,
                    bound_type="<=",
                    limit=tax_cap_pct,
                    cvx_constraint=con,
                    realized_fn=lambda _w, expr=tax_cap_bound_expr: float(expr.value) if expr.value is not None else 0.0,
                    slack_var=s_var,
                    note="statutory bound: max(ST_rate * net_allowed, LT_rate * net_allowed)",
                )
            )
            tracked.append(
                TrackedConstraint(
                    name="Max Tax Liability — Netted (% NAV)",
                    group="tax",
                    priority=tax_prio.value,
                    bound_type="<=",
                    limit=tax_cap_pct,
                    cvx_constraint=None,
                    realized_fn=_eval_netted_tax_pct,
                    slack_var=None,
                    note="statutory ST/LT netted tax liability (guaranteed <= statutory bound)",
                )
            )

    # ------------------------------------------------------------------
    # Book Exposure Constraints (Long-Only, Active Extension, Long/Short)
    # ------------------------------------------------------------------
    if is_long_only:
        min_inv = 1.0 - float(c.max_cash)
        max_inv = 1.0 - float(c.min_cash)
        if abs(min_inv - max_inv) <= 1e-9:
            con_inv = cp.sum(w_pos) == max_inv
            constraints.append(con_inv)
            tracked.append(
                TrackedConstraint(
                    name="Long-Only Invested Weight",
                    group="book",
                    priority=ConstraintPriority.HARD.value,
                    bound_type="==",
                    limit=max_inv,
                    cvx_constraint=con_inv,
                    realized_fn=lambda wv: float(np.sum(wv)),
                )
            )
        else:
            con_lo = cp.sum(w_pos) >= min_inv
            con_hi = cp.sum(w_pos) <= max_inv
            constraints.extend([con_lo, con_hi])
            tracked.append(TrackedConstraint("Min Invested Weight", "book", "HARD", ">=", min_inv, con_lo, lambda wv: float(np.sum(wv))))
            tracked.append(TrackedConstraint("Max Invested Weight", "book", "HARD", "<=", max_inv, con_hi, lambda wv: float(np.sum(wv))))
    else:
        assert w_neg_var is not None
        net_lo = float(c.net_exposure_min)
        net_hi = float(c.net_exposure_max)
        if abs(net_lo - net_hi) <= 1e-9:
            con_net = cp.sum(w) == net_hi
            constraints.append(con_net)
            tracked.append(TrackedConstraint("Net Exposure", "book", "HARD", "==", net_hi, con_net, lambda wv: float(np.sum(wv))))
        else:
            con_nlo = cp.sum(w) >= net_lo
            con_nhi = cp.sum(w) <= net_hi
            constraints.extend([con_nlo, con_nhi])
            tracked.append(TrackedConstraint("Net Exposure Min", "book", "HARD", ">=", net_lo, con_nlo, lambda wv: float(np.sum(wv))))
            tracked.append(TrackedConstraint("Net Exposure Max", "book", "HARD", "<=", net_hi, con_nhi, lambda wv: float(np.sum(wv))))

        gross_expr = cp.sum(w_pos) + cp.sum(w_neg_var)
        if float(c.gross_exposure_max) > 0:
            con_ghi = gross_expr <= float(c.gross_exposure_max)
            constraints.append(con_ghi)
            tracked.append(
                TrackedConstraint(
                    "Gross Exposure Max", "book", "HARD", "<=", float(c.gross_exposure_max), con_ghi,
                    lambda wv: float(np.sum(np.abs(wv))),
                )
            )
        if c.max_long_exposure is not None and float(c.max_long_exposure) > 0:
            con_lhi = cp.sum(w_pos) <= float(c.max_long_exposure)
            constraints.append(con_lhi)
            tracked.append(
                TrackedConstraint(
                    "Max Long Exposure", "book", "HARD", "<=", float(c.max_long_exposure), con_lhi,
                    lambda wv: float(np.sum(np.maximum(wv, 0.0))),
                )
            )
        if float(c.max_short_exposure) >= 0:
            con_sh = cp.sum(w_neg_var) <= float(c.max_short_exposure)
            constraints.append(con_sh)
            tracked.append(
                TrackedConstraint(
                    "Max Short Exposure", "book", "HARD", "<=", float(c.max_short_exposure), con_sh,
                    lambda wv: float(np.sum(np.maximum(-wv, 0.0))),
                )
            )

        # Extension exposure floors (C1): only active when sign partition guarantees w_pos_i * w_neg_i == 0
        # so zero phantom leverage is mathematically possible; modeled as soft high-penalty by default
        # so the dual shadow price directly reports the annual marginal cost of holding the extension.
        signs_disjoint = bool(np.all((ub <= 1e-12) | (lb >= -1e-12)))
        fixed_net = abs(net_lo - net_hi) <= 1e-9
        eff_min_short = float(c.min_short_exposure)
        if fixed_net:
            if c.min_long_exposure is not None:
                eff_min_short = max(eff_min_short, float(c.min_long_exposure) - net_hi)
            if float(c.gross_exposure_min) > abs(net_hi) + 1e-6:
                eff_min_short = max(eff_min_short, 0.5 * (float(c.gross_exposure_min) - net_hi))

        if signs_disjoint and eff_min_short > 1e-6:
            ext_prio, ext_pen = _eff_priority("extension_floor")
            if ext_prio == ConstraintPriority.HARD:
                con_sh_min = cp.sum(w_neg_var) >= eff_min_short
                s_sh_min = None
            else:
                s_sh_min = cp.Variable(nonneg=True)
                con_sh_min = cp.sum(w_neg_var) + s_sh_min >= eff_min_short
                soft_penalty_terms.append(ext_pen * s_sh_min)
            constraints.append(con_sh_min)
            tracked.append(
                TrackedConstraint(
                    "Min Short Exposure (Extension Floor)",
                    "extension_floor",
                    ext_prio.value,
                    ">=",
                    eff_min_short,
                    con_sh_min,
                    lambda wv: float(np.sum(np.maximum(-wv, 0.0))),
                    s_sh_min,
                    note="Dual shadow price = marginal annual cost per 100% of extension floor",
                )
            )
        elif signs_disjoint and (not fixed_net):
            ext_prio, ext_pen = _eff_priority("extension_floor")
            if c.min_long_exposure is not None and float(c.min_long_exposure) > 1e-6:
                if ext_prio == ConstraintPriority.HARD:
                    con_lmin = cp.sum(w_pos) >= float(c.min_long_exposure)
                    s_lmin = None
                else:
                    s_lmin = cp.Variable(nonneg=True)
                    con_lmin = cp.sum(w_pos) + s_lmin >= float(c.min_long_exposure)
                    soft_penalty_terms.append(ext_pen * s_lmin)
                constraints.append(con_lmin)
                tracked.append(
                    TrackedConstraint(
                        "Min Long Exposure (Extension Floor)", "extension_floor", ext_prio.value, ">=",
                        float(c.min_long_exposure), con_lmin, lambda wv: float(np.sum(np.maximum(wv, 0.0))), s_lmin,
                    )
                )
            if float(c.gross_exposure_min) > 1e-6:
                if ext_prio == ConstraintPriority.HARD:
                    con_gmin = gross_expr >= float(c.gross_exposure_min)
                    s_gmin = None
                else:
                    s_gmin = cp.Variable(nonneg=True)
                    con_gmin = gross_expr + s_gmin >= float(c.gross_exposure_min)
                    soft_penalty_terms.append(ext_pen * s_gmin)
                constraints.append(con_gmin)
                tracked.append(
                    TrackedConstraint(
                        "Min Gross Exposure (Extension Floor)", "extension_floor", ext_prio.value, ">=",
                        float(c.gross_exposure_min), con_gmin, lambda wv: float(np.sum(np.abs(wv))), s_gmin,
                    )
                )

    # Dollar Beta Bounds
    raw_beta = risk_data.raw_beta
    beta_prio, beta_pen = _eff_priority("beta")
    if c.beta_min is not None:
        if beta_prio == ConstraintPriority.HARD:
            con = raw_beta @ w >= float(c.beta_min)
            s_v = None
        else:
            s_v = cp.Variable(nonneg=True)
            con = raw_beta @ w >= float(c.beta_min) - s_v
            soft_penalty_terms.append(beta_pen * s_v)
        constraints.append(con)
        tracked.append(TrackedConstraint("Portfolio Beta Min", "beta", beta_prio.value, ">=", float(c.beta_min), con, lambda wv: float(raw_beta @ wv), s_v))
    if c.beta_max is not None:
        if beta_prio == ConstraintPriority.HARD:
            con = raw_beta @ w <= float(c.beta_max)
            s_v = None
        else:
            s_v = cp.Variable(nonneg=True)
            con = raw_beta @ w <= float(c.beta_max) + s_v
            soft_penalty_terms.append(beta_pen * s_v)
        constraints.append(con)
        tracked.append(TrackedConstraint("Portfolio Beta Max", "beta", beta_prio.value, "<=", float(c.beta_max), con, lambda wv: float(raw_beta @ wv), s_v))

    # ------------------------------------------------------------------
    # Low-Rank Auxiliary Factor Variables & Exact SOCP Risk Caps
    # ------------------------------------------------------------------
    has_bm = bool(np.any(np.abs(w_b) > 1e-12))
    w_a = w - w_b if has_bm else w

    f_tot = cp.Variable(r, name="f_tot")
    constraints.append(f_tot == risk_data.G @ w)

    if has_bm:
        f_act = cp.Variable(r, name="f_act")
        constraints.append(f_act == risk_data.G @ w_a)
    else:
        f_act = f_tot

    has_socp = False
    eff_max_te = override_max_te if override_max_te is not None else c.max_tracking_error
    te_prio, te_pen = _eff_priority("tracking_error")
    if eff_max_te is not None and float(eff_max_te) > 0:
        has_socp = True
        norm_te = cp.norm2(cp.hstack([f_act, cp.multiply(risk_data.sqrt_D, w_a)]))
        if te_prio == ConstraintPriority.HARD:
            con = norm_te <= float(eff_max_te)
            s_v = None
        else:
            s_v = cp.Variable(nonneg=True)
            con = norm_te <= float(eff_max_te) + s_v
            soft_penalty_terms.append(te_pen * s_v)
        constraints.append(con)
        tracked.append(
            TrackedConstraint(
                "Tracking Error Cap (Ann)", "tracking_error", te_prio.value, "<=", float(eff_max_te), con,
                lambda wv: risk_data.portfolio_vol(wv - w_b), s_v,
            )
        )

    vol_prio, vol_pen = _eff_priority("total_vol")
    if c.max_total_vol is not None and float(c.max_total_vol) > 0:
        has_socp = True
        norm_v = cp.norm2(cp.hstack([f_tot, cp.multiply(risk_data.sqrt_D, w)]))
        if vol_prio == ConstraintPriority.HARD:
            con = norm_v <= float(c.max_total_vol)
            s_v = None
        else:
            s_v = cp.Variable(nonneg=True)
            con = norm_v <= float(c.max_total_vol) + s_v
            soft_penalty_terms.append(vol_pen * s_v)
        constraints.append(con)
        tracked.append(
            TrackedConstraint(
                "Total Volatility Cap (Ann)", "total_vol", vol_prio.value, "<=", float(c.max_total_vol), con,
                lambda wv: risk_data.portfolio_vol(wv), s_v,
            )
        )

    if c.max_factor_vol is not None and float(c.max_factor_vol) > 0:
        has_socp = True
        con = cp.norm2(f_tot) <= float(c.max_factor_vol)
        constraints.append(con)
        tracked.append(TrackedConstraint("Factor Volatility Cap", "total_vol", "HARD", "<=", float(c.max_factor_vol), con, lambda wv: float(np.sqrt(risk_data.portfolio_variance(wv)[1]))))

    if c.max_specific_vol is not None and float(c.max_specific_vol) > 0:
        has_socp = True
        con = cp.norm2(cp.multiply(risk_data.sqrt_D, w)) <= float(c.max_specific_vol)
        constraints.append(con)
        tracked.append(TrackedConstraint("Specific Volatility Cap", "total_vol", "HARD", "<=", float(c.max_specific_vol), con, lambda wv: float(np.sqrt(risk_data.portfolio_variance(wv)[2]))))

    if c.max_active_factor_vol is not None and float(c.max_active_factor_vol) > 0:
        has_socp = True
        con = cp.norm2(f_act) <= float(c.max_active_factor_vol)
        constraints.append(con)
        tracked.append(TrackedConstraint("Active Factor TE Cap", "tracking_error", "HARD", "<=", float(c.max_active_factor_vol), con, lambda wv: float(np.sqrt(risk_data.portfolio_variance(wv - w_b)[1]))))

    if c.max_active_specific_vol is not None and float(c.max_active_specific_vol) > 0:
        has_socp = True
        con = cp.norm2(cp.multiply(risk_data.sqrt_D, w_a)) <= float(c.max_active_specific_vol)
        constraints.append(con)
        tracked.append(TrackedConstraint("Active Specific TE Cap", "tracking_error", "HARD", "<=", float(c.max_active_specific_vol), con, lambda wv: float(np.sqrt(risk_data.portfolio_variance(wv - w_b)[2]))))

    # ------------------------------------------------------------------
    # Turnover Constraints
    # ------------------------------------------------------------------
    to_prio, to_pen = _eff_priority("turnover")
    if c.max_turnover is not None and float(c.max_turnover) >= 0:
        to_expr = 0.5 * (cp.sum(u_pos) + cp.sum(u_neg))
        if to_prio == ConstraintPriority.HARD:
            con = to_expr <= float(c.max_turnover)
            s_v = None
        else:
            s_v = cp.Variable(nonneg=True)
            con = to_expr <= float(c.max_turnover) + s_v
            soft_penalty_terms.append(to_pen * s_v)
        constraints.append(con)
        tracked.append(
            TrackedConstraint(
                "One-Way Turnover Cap", "turnover", to_prio.value, "<=", float(c.max_turnover), con,
                lambda wv: 0.5 * float(np.sum(np.abs(wv - w0))), s_v,
            )
        )

    if c.max_buy_turnover is not None and float(c.max_buy_turnover) >= 0:
        con = cp.sum(u_pos) <= float(c.max_buy_turnover)
        constraints.append(con)
        tracked.append(TrackedConstraint("Max Buy Turnover", "turnover", "HARD", "<=", float(c.max_buy_turnover), con, lambda wv: float(np.sum(np.maximum(wv - w0, 0.0)))))

    if c.max_sell_turnover is not None and float(c.max_sell_turnover) >= 0:
        con = cp.sum(u_neg) <= float(c.max_sell_turnover)
        constraints.append(con)
        tracked.append(TrackedConstraint("Max Sell Turnover", "turnover", "HARD", "<=", float(c.max_sell_turnover), con, lambda wv: float(np.sum(np.maximum(w0 - wv, 0.0)))))

    # ------------------------------------------------------------------
    # GICS-Like Sector Bounds (Absolute & Active)
    # ------------------------------------------------------------------
    sec_names, sec_mat = risk_data.sector_matrix()
    sec_prio, sec_pen = _eff_priority("sector")
    bm_sec = sec_mat @ w_b

    for s_i, s_name in enumerate(sec_names):
        row_vec = sec_mat[s_i]
        if s_name in c.sector_bounds and len(c.sector_bounds[s_name]) == 2:
            lo_s, hi_s = c.sector_bounds[s_name]
            if lo_s is not None:
                if sec_prio == ConstraintPriority.HARD:
                    con = row_vec @ w >= float(lo_s)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = row_vec @ w >= float(lo_s) - s_v
                    soft_penalty_terms.append(sec_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Sector Abs Min: {s_name}", "sector", sec_prio.value, ">=", float(lo_s), con, lambda wv, rv=row_vec: float(rv @ wv), s_v))
            if hi_s is not None:
                if sec_prio == ConstraintPriority.HARD:
                    con = row_vec @ w <= float(hi_s)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = row_vec @ w <= float(hi_s) + s_v
                    soft_penalty_terms.append(sec_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Sector Abs Max: {s_name}", "sector", sec_prio.value, "<=", float(hi_s), con, lambda wv, rv=row_vec: float(rv @ wv), s_v))

        act_b = c.sector_active_bounds.get(s_name)
        if act_b is None and c.default_sector_active_band is not None:
            band = abs(float(c.default_sector_active_band))
            act_b = [-band, band]
        if act_b is not None and len(act_b) == 2:
            lo_a, hi_a = act_b
            bm_val = float(bm_sec[s_i])
            if lo_a is not None:
                if sec_prio == ConstraintPriority.HARD:
                    con = row_vec @ w - bm_val >= float(lo_a)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = row_vec @ w - bm_val >= float(lo_a) - s_v
                    soft_penalty_terms.append(sec_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Sector Active Min: {s_name}", "sector", sec_prio.value, ">=", float(lo_a), con, lambda wv, rv=row_vec, bv=bm_val: float(rv @ wv - bv), s_v))
            if hi_a is not None:
                if sec_prio == ConstraintPriority.HARD:
                    con = row_vec @ w - bm_val <= float(hi_a)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = row_vec @ w - bm_val <= float(hi_a) + s_v
                    soft_penalty_terms.append(sec_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Sector Active Max: {s_name}", "sector", sec_prio.value, "<=", float(hi_a), con, lambda wv, rv=row_vec, bv=bm_val: float(rv @ wv - bv), s_v))

    # ------------------------------------------------------------------
    # Style Factor Bounds (Absolute & Active)
    # ------------------------------------------------------------------
    factor_idx = {f: i for i, f in enumerate(risk_data.factors)}
    sty_prio, sty_pen = _eff_priority("style")
    bm_factors = risk_data.B.T @ w_b

    for f_name in risk_data.style_factors:
        k = factor_idx[f_name]
        b_col = risk_data.B[:, k]

        if f_name in c.style_bounds and len(c.style_bounds[f_name]) == 2:
            lo_f, hi_f = c.style_bounds[f_name]
            if lo_f is not None:
                if sty_prio == ConstraintPriority.HARD:
                    con = b_col @ w >= float(lo_f)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = b_col @ w >= float(lo_f) - s_v
                    soft_penalty_terms.append(sty_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Style Abs Min: {f_name}", "style", sty_prio.value, ">=", float(lo_f), con, lambda wv, bc=b_col: float(bc @ wv), s_v))
            if hi_f is not None:
                if sty_prio == ConstraintPriority.HARD:
                    con = b_col @ w <= float(hi_f)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = b_col @ w <= float(hi_f) + s_v
                    soft_penalty_terms.append(sty_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Style Abs Max: {f_name}", "style", sty_prio.value, "<=", float(hi_f), con, lambda wv, bc=b_col: float(bc @ wv), s_v))

        act_f = c.style_active_bounds.get(f_name)
        if act_f is None and c.default_style_active_band is not None:
            band = abs(float(c.default_style_active_band))
            act_f = [-band, band]
        if act_f is not None and len(act_f) == 2:
            lo_af, hi_af = act_f
            bm_f = float(bm_factors[k])
            if lo_af is not None:
                if sty_prio == ConstraintPriority.HARD:
                    con = b_col @ w - bm_f >= float(lo_af)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = b_col @ w - bm_f >= float(lo_af) - s_v
                    soft_penalty_terms.append(sty_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Style Active Min: {f_name}", "style", sty_prio.value, ">=", float(lo_af), con, lambda wv, bc=b_col, bf=bm_f: float(bc @ wv - bf), s_v))
            if hi_af is not None:
                if sty_prio == ConstraintPriority.HARD:
                    con = b_col @ w - bm_f <= float(hi_af)
                    s_v = None
                else:
                    s_v = cp.Variable(nonneg=True)
                    con = b_col @ w - bm_f <= float(hi_af) + s_v
                    soft_penalty_terms.append(sty_pen * s_v)
                constraints.append(con)
                tracked.append(TrackedConstraint(f"Style Active Max: {f_name}", "style", sty_prio.value, "<=", float(hi_af), con, lambda wv, bc=b_col, bf=bm_f: float(bc @ wv - bf), s_v))

    # ------------------------------------------------------------------
    # Liquidity & Capacity Constraints
    # ------------------------------------------------------------------
    liq_prio, liq_pen = _eff_priority("liquidity")
    adv = risk_data.adv_usd_21d
    if c.max_days_to_liquidate is not None and float(c.max_days_to_liquidate) > 0:
        cap_w = (float(c.max_days_to_liquidate) * float(c.adv_participation) * adv) / max(nav, 1e-12)
        cap_w = np.where(adv > 0, cap_w, 0.0)
        abs_w_expr = w_pos if is_long_only else (w_pos + w_neg_var)
        if liq_prio == ConstraintPriority.HARD:
            con = abs_w_expr <= cap_w
            s_v = None
        else:
            s_v = cp.Variable(n, nonneg=True)
            con = abs_w_expr <= cap_w + s_v
            soft_penalty_terms.append(liq_pen * cp.sum(s_v))
        constraints.append(con)
        tracked.append(
            TrackedConstraint(
                "Max Days-to-Liquidate", "liquidity", liq_prio.value, "<=", float(c.max_days_to_liquidate), con,
                lambda wv: float(np.nanmax(np.where(adv > 0, np.abs(wv) * nav / (adv * max(float(c.adv_participation), 1e-9)), 0.0))),
                s_v,
            )
        )

    if c.max_trade_adv_pct is not None and float(c.max_trade_adv_pct) > 0:
        tr_cap = (float(c.max_trade_adv_pct) * adv) / max(nav, 1e-12)
        tr_cap = np.where(adv > 0, tr_cap, 0.0)
        if liq_prio == ConstraintPriority.HARD:
            con = u_pos + u_neg <= tr_cap
            s_v = None
        else:
            s_v = cp.Variable(n, nonneg=True)
            con = u_pos + u_neg <= tr_cap + s_v
            soft_penalty_terms.append(liq_pen * cp.sum(s_v))
        constraints.append(con)
        tracked.append(
            TrackedConstraint(
                "Max Trade % of 21d ADV", "liquidity", liq_prio.value, "<=", float(c.max_trade_adv_pct), con,
                lambda wv: float(np.nanmax(np.where(adv > 0, np.abs(wv - w0) * nav / adv, 0.0))),
                s_v,
            )
        )

    # ------------------------------------------------------------------
    # Short Crowding & Squeeze Protection (Short Book)
    # ------------------------------------------------------------------
    if not is_long_only and w_neg_var is not None:
        cr_prio, cr_pen = _eff_priority("crowding")
        if c.max_crowded_short_pct is not None and float(c.max_crowded_short_pct) >= 0:
            is_cr = risk_data.is_crowded_short.astype(np.float64)
            p_max = float(c.max_crowded_short_pct)
            lhs = is_cr @ w_neg_var - p_max * cp.sum(w_neg_var)
            if cr_prio == ConstraintPriority.HARD:
                con = lhs <= 0.0
                s_v = None
            else:
                s_v = cp.Variable(nonneg=True)
                con = lhs <= s_v
                soft_penalty_terms.append(cr_pen * s_v)
            constraints.append(con)

            def _realized_crowd_pct(wv: np.ndarray) -> float:
                sh = np.maximum(-wv, 0.0)
                s_tot = float(np.sum(sh))
                return float(np.dot(is_cr, sh) / s_tot) if s_tot > 1e-12 else 0.0

            tracked.append(TrackedConstraint("Max Crowded Short % of Short Book", "crowding", cr_prio.value, "<=", p_max, con, _realized_crowd_pct, s_v))

        if c.max_weighted_short_dtc is not None and float(c.max_weighted_short_dtc) > 0:
            dtc = risk_data.days_to_cover
            valid_dtc = np.isfinite(dtc)
            dtc_max = float(c.max_weighted_short_dtc)
            coeff = np.where(valid_dtc, dtc - dtc_max, 0.0)
            lhs = coeff @ w_neg_var
            if cr_prio == ConstraintPriority.HARD:
                con = lhs <= 0.0
                s_v = None
            else:
                s_v = cp.Variable(nonneg=True)
                con = lhs <= s_v
                soft_penalty_terms.append(cr_pen * s_v)
            constraints.append(con)

            def _realized_short_dtc(wv: np.ndarray) -> float:
                sh = np.maximum(-wv, 0.0)
                v_sh = sh[valid_dtc]
                s_tot = float(np.sum(v_sh))
                return float(np.dot(dtc[valid_dtc], v_sh) / s_tot) if s_tot > 1e-12 else 0.0

            tracked.append(TrackedConstraint("Max Weighted Short DTC", "crowding", cr_prio.value, "<=", dtc_max, con, _realized_short_dtc, s_v))

    # ------------------------------------------------------------------
    # Multi-Term Objective
    # ------------------------------------------------------------------
    ra_scale = float(override_risk_aversion_scale) if override_risk_aversion_scale is not None else 1.0
    mode = o.mode

    lam_tot_F = float(o.risk_aversion_total_factor) * ra_scale
    lam_tot_S = float(o.risk_aversion_total_specific) * ra_scale
    lam_act_F = float(o.risk_aversion_active_factor) * ra_scale
    lam_act_S = float(o.risk_aversion_active_specific) * ra_scale
    a_weight = float(o.alpha_weight)

    if mode == ObjectiveMode.MIN_TE:
        a_weight = 0.0
        lam_tot_F = 0.0
        lam_tot_S = 0.0
        lam_act_F = max(lam_act_F, 1.0)
        lam_act_S = max(lam_act_S, 1.0)
        alpha_eff = alpha
    elif mode == ObjectiveMode.MIN_VOL:
        a_weight = 0.0
        lam_act_F = 0.0
        lam_act_S = 0.0
        lam_tot_F = max(lam_tot_F, 1.0)
        lam_tot_S = max(lam_tot_S, 1.0)
        alpha_eff = alpha
    elif mode == ObjectiveMode.FACTOR_TILT:
        tilt_vec = np.zeros(n, dtype=np.float64)
        for fname, fw in o.factor_tilt_weights.items():
            if fname in factor_idx:
                tilt_vec += float(fw) * risk_data.B[:, factor_idx[fname]]
        alpha_eff = tilt_vec + a_weight * alpha
        a_weight = 1.0
    elif mode == ObjectiveMode.TAX_LOSS_HARVEST:
        lam_act_F = max(lam_act_F, 1.0)
        lam_act_S = max(lam_act_S, 1.0)
        alpha_eff = a_weight * alpha
        a_weight = 1.0
    else:
        alpha_eff = alpha

    obj_terms: list[cp.Expression] = []

    if a_weight != 0.0 and np.any(np.abs(alpha_eff) > 1e-15):
        obj_terms.append(a_weight * (alpha_eff @ w))

    if lam_tot_F > 0.0:
        obj_terms.append(-lam_tot_F * cp.sum_squares(f_tot))
    if lam_tot_S > 0.0:
        obj_terms.append(-lam_tot_S * cp.sum_squares(cp.multiply(risk_data.sqrt_D, w)))
    if lam_act_F > 0.0:
        obj_terms.append(-lam_act_F * cp.sum_squares(f_act))
    if lam_act_S > 0.0:
        obj_terms.append(-lam_act_S * cp.sum_squares(cp.multiply(risk_data.sqrt_D, w_a)))

    # Transaction costs
    c_av = float(cost_cfg.cost_aversion)
    if cost_cfg.enable_linear_tc and np.any(tc_vec > 0):
        obj_terms.append(-c_av * (tc_vec @ (u_pos + u_neg)))

    has_power_cone = False
    if cost_cfg.enable_market_impact and np.any(mi_coeff > 0):
        tradable_mi = (mi_coeff > 1e-6) & (~no_trade_mask) & ((ub - lb > 1e-12) | (np.abs(w0) > 1e-12))
        if np.any(tradable_mi):
            has_power_cone = True
            obj_terms.append(-c_av * (mi_coeff[tradable_mi] @ cp.power(u_pos[tradable_mi] + u_neg[tradable_mi], 1.5)))

    # Net financing on long extension (debit_rate * max(sum(w_pos) - 1, 0) - rebate_rate * sum(w_neg))
    # Strictly separate from per-name borrow fees (never double-netted!)
    if cost_cfg.enable_financing:
        debit_r = cost_cfg.debit_rate if debit_rate_override is None else float(debit_rate_override)
        rebate_r = cost_cfg.rebate_rate if rebate_rate_override is None else float(rebate_rate_override)
        if debit_r > 0:
            obj_terms.append(-debit_r * cp.pos(cp.sum(w_pos) - 1.0))
        if (not is_long_only) and (w_neg_var is not None) and rebate_r > 0:
            obj_terms.append(rebate_r * cp.sum(w_neg_var))

    # Separate per-name short borrow fee
    if not is_long_only and w_neg_var is not None and cost_cfg.enable_borrow_cost and np.any(borrow_vec > 0):
        obj_terms.append(-(borrow_vec @ w_neg_var))

    # Expected dividends owed on short positions
    if not is_long_only and w_neg_var is not None and cost_cfg.enable_short_dividend_cost and np.any(short_div_vec > 0):
        obj_terms.append(-(short_div_vec @ w_neg_var))

    # Two-sided tax objective (subtract tax cost -> adds tax alpha on allowed losses)
    if use_any_lots:
        obj_terms.append(-tax_obj_expr)

    # Optional iterative reweighted L1 sparsity penalty (supports per-book (l1_long, l1_short) tuple)
    if l1_sparsity_weights is not None:
        if isinstance(l1_sparsity_weights, tuple):
            l1_long, l1_short = l1_sparsity_weights
            if l1_long is not None and np.any(l1_long > 0):
                obj_terms.append(-(l1_long @ w_pos))
            if not is_long_only and w_neg_var is not None and l1_short is not None and np.any(l1_short > 0):
                obj_terms.append(-(l1_short @ w_neg_var))
        elif np.any(l1_sparsity_weights > 0):
            abs_w = w_pos if is_long_only else (w_pos + w_neg_var)
            obj_terms.append(-(l1_sparsity_weights @ abs_w))

    if soft_penalty_terms:
        obj_terms.append(-cp.sum(soft_penalty_terms))

    obj_expr = cp.sum(obj_terms) if obj_terms else cp.Constant(0.0)
    prob = cp.Problem(cp.Maximize(obj_expr), constraints)
    t0 = time.perf_counter()
    status, solver_used = _solve_cvxpy_problem(
        prob,
        cfg.solver_preference,
        has_power_cone=has_power_cone,
        has_socp=has_socp,
        tol=cfg.solver_tol,
        warm_start=warm_start,
    )
    elapsed = time.perf_counter() - t0

    if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w_pos.value is None:
        return status, solver_used, elapsed, {"tracked": tracked}

    w_pos_val = np.maximum(np.asarray(w_pos.value, dtype=np.float64), 0.0)
    w_neg_val = np.zeros(n, dtype=np.float64) if (is_long_only or w_neg_var is None) else np.maximum(np.asarray(w_neg_var.value, dtype=np.float64), 0.0)
    w_pos_val = np.where((w_pos_val < 1e-11) | (ub <= 1e-12), 0.0, w_pos_val)
    w_neg_val = np.where((w_neg_val < 1e-11) | (lb >= -1e-12), 0.0, w_neg_val)
    w_val = w_pos_val - w_neg_val

    u_pos_val = np.maximum(np.asarray(u_pos.value, dtype=np.float64), 0.0)
    u_neg_val = np.maximum(np.asarray(u_neg.value, dtype=np.float64), 0.0)
    u_pos_val = np.where(u_pos_val < 1e-11, 0.0, u_pos_val)
    u_neg_val = np.where(u_neg_val < 1e-11, 0.0, u_neg_val)

    # Extract per-ticker long buys (b_ticker) and new short openings (sh_new_ticker)
    b_ticker_val = np.maximum(w_pos_val - w0_pos, 0.0)
    sh_new_val = np.maximum(w_neg_val - w0_neg, 0.0)

    s_lot_val: np.ndarray | None = None
    if use_long_lots and s_lot_var is not None and b_lot_var is not None and long_lot_ticker_indices is not None:
        s_lot_val = np.maximum(np.asarray(s_lot_var.value, dtype=np.float64), 0.0)
        s_lot_val = np.where(s_lot_val < 1e-11, 0.0, s_lot_val)
        b_lot_v = np.maximum(np.asarray(b_lot_var.value, dtype=np.float64), 0.0)
        b_lot_v = np.where(b_lot_v < 1e-11, 0.0, b_lot_v)
        b_ticker_val[long_lot_ticker_indices] = b_lot_v

    c_lot_val: np.ndarray | None = None
    if use_short_lots and c_lot_var is not None and sh_new_lot_var is not None and short_lot_ticker_indices is not None:
        c_lot_val = np.maximum(np.asarray(c_lot_var.value, dtype=np.float64), 0.0)
        c_lot_val = np.where(c_lot_val < 1e-11, 0.0, c_lot_val)
        sh_lot_v = np.maximum(np.asarray(sh_new_lot_var.value, dtype=np.float64), 0.0)
        sh_lot_v = np.where(sh_lot_v < 1e-11, 0.0, sh_lot_v)
        sh_new_val[short_lot_ticker_indices] = sh_lot_v

    evaluated_lot_obj_usd: dict[str, float] = {}
    evaluated_lot_regime: dict[str, str] = {}
    evaluated_matched_rep_shares: dict[str, float] = {}

    if (
        use_long_lots
        and lot_book is not None
        and s_lot_val is not None
        and used_eff_long is not None
        and used_shift_long is not None
        and used_matched_long is not None
    ):
        lots_df = lot_book.long_lots_df
        for li in range(len(lots_df)):
            lid = str(lots_df.iloc[li]["lot_id"])
            px_l = max(float(lots_df.iloc[li]["last_close"]), 1e-12)
            # Exact dollar tax value term evaluated in the CVXPY objective (at unit tax_aversion)
            evaluated_lot_obj_usd[lid] = float(-used_eff_long[li] * (s_lot_val[li] - used_shift_long[li]) * nav)
            evaluated_lot_regime[lid] = used_regime_long[li]
            evaluated_matched_rep_shares[lid] = float(used_matched_long[li] * nav / px_l)

    if (
        use_short_lots
        and lot_book is not None
        and c_lot_val is not None
        and used_eff_short is not None
        and used_shift_short is not None
        and used_matched_short is not None
    ):
        slots_df = lot_book.short_lots_df
        for si in range(len(slots_df)):
            lid = str(slots_df.iloc[si]["lot_id"])
            px_s = max(float(slots_df.iloc[si]["last_close"]), 1e-12)
            evaluated_lot_obj_usd[lid] = float(-used_eff_short[si] * (c_lot_val[si] - used_shift_short[si]) * nav)
            evaluated_lot_regime[lid] = used_regime_short[si]
            evaluated_matched_rep_shares[lid] = float(used_matched_short[si] * nav / px_s)

    return status, solver_used, elapsed, {
        "objective_value": float(prob.value) if prob.value is not None else np.nan,
        "w": w_val,
        "w_pos": w_pos_val,
        "w_neg": w_neg_val,
        "u_pos": u_pos_val,
        "u_neg": u_neg_val,
        "b_ticker": b_ticker_val,
        "sh_new_ticker": sh_new_val,
        "s_lot": s_lot_val,
        "c_lot": c_lot_val,
        "used_matched_long": used_matched_long,
        "used_matched_short": used_matched_short,
        "evaluated_lot_obj_usd": evaluated_lot_obj_usd,
        "evaluated_lot_regime": evaluated_lot_regime,
        "evaluated_matched_rep_shares": evaluated_matched_rep_shares,
        "tracked": tracked,
        "constraints_report": _build_constraints_report(tracked, w_val),
    }


def _solve_charnes_cooper_max_ratio(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    alpha: np.ndarray,
    w0: np.ndarray,
    w_b: np.ndarray,
    tc_vec: np.ndarray,
    mi_coeff: np.ndarray,
    borrow_vec: np.ndarray,
    short_div_vec: np.ndarray,
    lot_book: TaxLotBook | None = None,
    allowed_long_mask: np.ndarray | None = None,
    allowed_short_mask: np.ndarray | None = None,
    allowed_trade_mask: np.ndarray | None = None,
    extra_recalled: set[str] | None = None,
    extra_locate_caps: dict[str, float] | None = None,
) -> tuple[str, str, float, dict[str, Any]] | None:
    """Exact convex Charnes-Cooper SOCP for MAX_IR / MAX_SHARPE when constraints are homogeneous."""
    c = cfg.constraints
    o = cfg.objective
    cost_cfg = cfg.costs
    is_ir = o.mode == ObjectiveMode.MAX_IR
    is_long_only = c.book_type == BookType.LONG_ONLY

    if (
        cfg.tax.enabled
        or (
            lot_book is not None
            and (
                (
                    cfg.tax.enforce_wash_sale_30d
                    and (
                        len(lot_book.lookback_blocked_tickers) > 0
                        or len(lot_book.lookback_short_blocked_tickers) > 0
                    )
                )
                or (
                    cfg.tax.enforce_constructive_sale_1259
                    and (
                        len(lot_book.cs_block_new_shorts) > 0
                        or len(lot_book.cs_block_new_longs) > 0
                    )
                )
            )
        )
        or cost_cfg.enable_market_impact
        or cost_cfg.enable_financing
        or (cost_cfg.enable_linear_tc and np.any(tc_vec > 0))
        or bool(extra_recalled)
        or bool(extra_locate_caps)
        # Exposure/vol caps not enforced by the Charnes-Cooper formulation.
        # For LONG_ONLY, gross/min-long/max-long are covered by the cash-implied sum(y_pos)
        # bounds, so bail only when they fall outside those bounds; other book types bail
        # on any active such cap.
        or (not is_long_only and float(c.gross_exposure_min) > 0)
        or (not is_long_only and c.min_long_exposure is not None and float(c.min_long_exposure) > 0)
        or (not is_long_only and c.max_long_exposure is not None)
        or float(c.min_short_exposure) > 0
        or (is_long_only and float(c.gross_exposure_min) > 1.0 - float(c.max_cash))
        or (is_long_only and c.min_long_exposure is not None and float(c.min_long_exposure) > 1.0 - float(c.max_cash))
        or (is_long_only and c.max_long_exposure is not None and float(c.max_long_exposure) < 1.0 - float(c.min_cash))
        or (is_ir and c.max_total_vol is not None)
        or ((not is_ir) and c.max_tracking_error is not None)
        or c.max_turnover is not None
        or c.max_buy_turnover is not None
        or c.max_sell_turnover is not None
        or c.max_trade_adv_pct is not None
        or len(c.locked_weights) > 0
        or len(c.no_trade) > 0
        or len(c.do_not_buy) > 0
        or len(c.do_not_sell) > 0
        or len(c.recalled_tickers) > 0
        or any(c.get_priority(g) != ConstraintPriority.HARD for g in ("tracking_error", "total_vol", "sector", "style", "liquidity", "crowding", "beta"))
    ):
        return None

    n = risk_data.n_assets
    r = risk_data.L.shape[1]
    has_bm = is_ir and bool(np.any(np.abs(w_b) > 1e-12))

    bounds = _build_asset_bounds(
        risk_data, cfg, w0, w_b,
        allowed_long_mask=allowed_long_mask,
        allowed_short_mask=allowed_short_mask,
        allowed_trade_mask=allowed_trade_mask,
    )
    lb = bounds["lb"]
    ub = bounds["ub"]

    kappa = cp.Variable(nonneg=True, name="kappa")
    y_pos = cp.Variable(n, nonneg=True, name="y_pos")
    if is_long_only:
        y_neg = None
        y = y_pos
    else:
        y_neg = cp.Variable(n, nonneg=True, name="y_neg")
        y = y_pos - y_neg

    y_ref = (y - kappa * w_b) if has_bm else y
    f_ref = cp.Variable(r, name="f_ref")

    constraints: list[cp.Constraint] = [
        kappa >= 1e-6,
        f_ref == risk_data.G @ y_ref,
        cp.norm2(cp.hstack([f_ref, cp.multiply(risk_data.sqrt_D, y_ref)])) <= 1.0,
        y_pos <= cp.multiply(np.maximum(ub, 0.0), kappa),
    ]
    if np.any(lb > 0.0):
        constraints.append(y_pos >= cp.multiply(np.maximum(lb, 0.0), kappa))
    if not is_long_only and y_neg is not None:
        constraints.append(y_neg <= cp.multiply(np.maximum(-lb, 0.0), kappa))
        if np.any(ub < 0.0):
            constraints.append(y_neg >= cp.multiply(np.maximum(-ub, 0.0), kappa))

    if is_ir and c.max_tracking_error is not None and float(c.max_tracking_error) > 0:
        constraints.append(kappa >= 1.0 / float(c.max_tracking_error))
    if (not is_ir) and c.max_total_vol is not None and float(c.max_total_vol) > 0:
        constraints.append(kappa >= 1.0 / float(c.max_total_vol))

    if is_long_only:
        min_inv = 1.0 - float(c.max_cash)
        max_inv = 1.0 - float(c.min_cash)
        if abs(min_inv - max_inv) <= 1e-9:
            constraints.append(cp.sum(y_pos) == max_inv * kappa)
        else:
            constraints.append(cp.sum(y_pos) >= min_inv * kappa)
            constraints.append(cp.sum(y_pos) <= max_inv * kappa)
    else:
        assert y_neg is not None
        if abs(float(c.net_exposure_min) - float(c.net_exposure_max)) <= 1e-9:
            constraints.append(cp.sum(y) == float(c.net_exposure_max) * kappa)
        else:
            constraints.append(cp.sum(y) >= float(c.net_exposure_min) * kappa)
            constraints.append(cp.sum(y) <= float(c.net_exposure_max) * kappa)
        if float(c.gross_exposure_max) > 0:
            constraints.append(cp.sum(y_pos) + cp.sum(y_neg) <= float(c.gross_exposure_max) * kappa)
        if float(c.max_short_exposure) >= 0:
            constraints.append(cp.sum(y_neg) <= float(c.max_short_exposure) * kappa)
        if c.max_crowded_short_pct is not None:
            is_cr = risk_data.is_crowded_short.astype(np.float64)
            constraints.append(is_cr @ y_neg <= float(c.max_crowded_short_pct) * cp.sum(y_neg))
        if c.max_weighted_short_dtc is not None:
            dtc = risk_data.days_to_cover
            valid_dtc = np.isfinite(dtc)
            constraints.append(np.where(valid_dtc, dtc - float(c.max_weighted_short_dtc), 0.0) @ y_neg <= 0.0)

    if c.beta_min is not None:
        constraints.append(risk_data.raw_beta @ y >= float(c.beta_min) * kappa)
    if c.beta_max is not None:
        constraints.append(risk_data.raw_beta @ y <= float(c.beta_max) * kappa)

    sec_names, sec_mat = risk_data.sector_matrix()
    bm_sec = sec_mat @ w_b
    for s_i, s_name in enumerate(sec_names):
        rv = sec_mat[s_i]
        if s_name in c.sector_bounds and len(c.sector_bounds[s_name]) == 2:
            lo_s, hi_s = c.sector_bounds[s_name]
            if lo_s is not None:
                constraints.append(rv @ y >= float(lo_s) * kappa)
            if hi_s is not None:
                constraints.append(rv @ y <= float(hi_s) * kappa)
        act_b = c.sector_active_bounds.get(s_name)
        if act_b is None and c.default_sector_active_band is not None:
            b = abs(float(c.default_sector_active_band))
            act_b = [-b, b]
        if act_b is not None and len(act_b) == 2:
            lo_a, hi_a = act_b
            bv = float(bm_sec[s_i])
            if lo_a is not None:
                constraints.append(rv @ y - bv * kappa >= float(lo_a) * kappa)
            if hi_a is not None:
                constraints.append(rv @ y - bv * kappa <= float(hi_a) * kappa)

    factor_idx = {f: i for i, f in enumerate(risk_data.factors)}
    bm_f = risk_data.B.T @ w_b
    for f_name in risk_data.style_factors:
        k = factor_idx[f_name]
        bc = risk_data.B[:, k]
        if f_name in c.style_bounds and len(c.style_bounds[f_name]) == 2:
            lo_f, hi_f = c.style_bounds[f_name]
            if lo_f is not None:
                constraints.append(bc @ y >= float(lo_f) * kappa)
            if hi_f is not None:
                constraints.append(bc @ y <= float(hi_f) * kappa)
        act_f = c.style_active_bounds.get(f_name)
        if act_f is None and c.default_style_active_band is not None:
            b = abs(float(c.default_style_active_band))
            act_f = [-b, b]
        if act_f is not None and len(act_f) == 2:
            lo_af, hi_af = act_f
            bf = float(bm_f[k])
            if lo_af is not None:
                constraints.append(bc @ y - bf * kappa >= float(lo_af) * kappa)
            if hi_af is not None:
                constraints.append(bc @ y - bf * kappa <= float(hi_af) * kappa)

    if c.max_days_to_liquidate is not None and float(c.max_days_to_liquidate) > 0:
        adv = risk_data.adv_usd_21d
        cap_w = np.where(adv > 0, (float(c.max_days_to_liquidate) * float(c.adv_participation) * adv) / max(float(cfg.nav_usd), 1e-12), 0.0)
        abs_y = y_pos if is_long_only else (y_pos + y_neg)
        constraints.append(abs_y <= cp.multiply(cap_w, kappa))

    obj = alpha @ y_ref
    if (not is_ir) and float(o.risk_free_rate) != 0.0:
        obj = obj - float(o.risk_free_rate) * kappa
    if not is_long_only and y_neg is not None and cost_cfg.enable_borrow_cost and np.any(borrow_vec > 0):
        obj = obj - borrow_vec @ y_neg
    if not is_long_only and y_neg is not None and cost_cfg.enable_short_dividend_cost and np.any(short_div_vec > 0):
        obj = obj - short_div_vec @ y_neg

    prob = cp.Problem(cp.Maximize(obj), constraints)
    t0 = time.perf_counter()
    status, solver_used = _solve_cvxpy_problem(prob, cfg.solver_preference, has_power_cone=False, has_socp=True, tol=cfg.solver_tol)
    elapsed = time.perf_counter() - t0

    if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or kappa.value is None or float(kappa.value) <= 1e-9:
        return None

    k_val = float(kappa.value)
    w_pos_val = np.maximum(np.asarray(y_pos.value, dtype=np.float64) / k_val, 0.0)
    w_neg_val = np.zeros(n, dtype=np.float64) if (is_long_only or y_neg is None) else np.maximum(np.asarray(y_neg.value, dtype=np.float64) / k_val, 0.0)
    w_pos_val = np.where(w_pos_val < 1e-11, 0.0, w_pos_val)
    w_neg_val = np.where(w_neg_val < 1e-11, 0.0, w_neg_val)
    w_val = w_pos_val - w_neg_val
    dw = w_val - w0
    u_pos_val = np.maximum(dw, 0.0)
    u_neg_val = np.maximum(-dw, 0.0)
    w0_pos = np.maximum(w0, 0.0)
    w0_neg = np.maximum(-w0, 0.0)

    return status, f"{solver_used} (Charnes-Cooper)", elapsed, {
        "objective_value": float(prob.value) if prob.value is not None else np.nan,
        "w": w_val,
        "w_pos": w_pos_val,
        "w_neg": w_neg_val,
        "u_pos": u_pos_val,
        "u_neg": u_neg_val,
        "b_ticker": np.maximum(w_pos_val - w0_pos, 0.0),
        "sh_new_ticker": np.maximum(w_neg_val - w0_neg, 0.0),
        "s_lot": None,
        "c_lot": None,
        "tracked": [],
        "constraints_report": pd.DataFrame(
            columns=["constraint", "group", "direction", "priority", "bound_type", "limit", "realized", "slack_used", "violation", "binding", "shadow_price", "reason"]
        ),
    }


def _solve_exact_wash_sale_mip_switches(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    alpha: np.ndarray,
    w0: np.ndarray,
    w_b: np.ndarray,
    tc_vec: np.ndarray,
    borrow_vec: np.ndarray,
    lot_book: TaxLotBook,
    include_same_rebalance_y: bool = False,
    extra_locate_caps: dict[str, float] | None = None,
    extra_recalled: set[str] | None = None,
    allowed_long_mask: np.ndarray | None = None,
    allowed_short_mask: np.ndarray | None = None,
    allowed_trade_mask: np.ndarray | None = None,
    sale_weights_long: np.ndarray | None = None,
    sale_weights_short: np.ndarray | None = None,
) -> dict[str, Any]:
    """Use a small linear HiGHS MILP (never conic) to pick:
      1) Exact per-lot binary regimes z_l in {0,1} for conflicted partial-disallowance loss lots
         (long & short) in BOTH TWO_PASS_CONVEX and EXACT_MIP modes, subject to
         `partial_disallowance_max_mip_lots` (default 25) and `partial_disallowance_mip_time_limit_sec` (default 5s).
      2) Same-rebalance wash-sale CIK switches y_g in {0,1} when `include_same_rebalance_y=True` (EXACT_MIP).

    If conflicted_lot_count exceeds the cap, or the MILP exceeds the time budget / fails / is unavailable,
    falls back cleanly to zero immediate tax benefit on all conflicted partial lots and logs the fallback.
    """
    t_mip0 = time.perf_counter()
    tax_cfg = cfg.tax
    c = cfg.constraints
    is_long_only = c.book_type == BookType.LONG_ONLY
    nav = float(cfg.nav_usd)

    use_long = bool(lot_book.has_long_lots)
    use_short = bool((not is_long_only) and lot_book.has_short_lots)
    lots = lot_book.long_lots_df
    slots = lot_book.short_lots_df
    m_lots = len(lots) if use_long else 0
    m_slots = len(slots) if use_short else 0

    dnb_init = set(lot_book.lookback_blocked_tickers) if tax_cfg.enforce_wash_sale_30d else set()
    dns_init = set(lot_book.lookback_short_blocked_tickers) if tax_cfg.enforce_wash_sale_30d else set()
    if tax_cfg.enforce_constructive_sale_1259:
        dnb_init.update(lot_book.cs_block_new_longs.keys())
        dns_init.update(lot_book.cs_block_new_shorts.keys())

    bounds = _build_asset_bounds(
        risk_data,
        cfg,
        w0,
        w_b,
        extra_do_not_buy=dnb_init,
        extra_do_not_short=dns_init,
        extra_locate_caps=extra_locate_caps,
        extra_recalled=extra_recalled,
        allowed_long_mask=allowed_long_mask,
        allowed_short_mask=allowed_short_mask,
        allowed_trade_mask=allowed_trade_mask,
    )

    eff_l = np.zeros(m_lots, dtype=np.float64)
    matched_l = np.zeros(m_lots, dtype=np.float64)
    hard_l = np.zeros(m_lots, dtype=bool)
    lot_w = lots["weight"].to_numpy(dtype=np.float64) if use_long else np.zeros(0, dtype=np.float64)
    lot_t_idx = lots["ticker_idx"].to_numpy(dtype=int) if use_long else np.zeros(0, dtype=int)
    lock_l_mask = np.zeros(m_lots, dtype=bool)
    if use_long:
        eff_l, matched_l, hard_l = _compute_partial_disallowance_lot_coeffs(
            lots,
            lot_book.prior_long_replacement_weight_by_cik,
            lot_book.prior_long_replacements,
            risk_data,
            nav,
            hard_block=tax_cfg.hard_block_prior_30d_buys,
            sale_weights=sale_weights_long,
            account_id=lot_book.account_id,
        )
        lock_l_mask = (
            lots["hard_locked_hold"].to_numpy(dtype=bool).copy()
            | hard_l
            | bounds["no_sell_mask"][lot_t_idx]
            | bounds["no_trade_mask"][lot_t_idx]
        )

    eff_s = np.zeros(m_slots, dtype=np.float64)
    matched_s = np.zeros(m_slots, dtype=np.float64)
    hard_s = np.zeros(m_slots, dtype=bool)
    slot_w = slots["weight"].to_numpy(dtype=np.float64) if use_short else np.zeros(0, dtype=np.float64)
    slot_t_idx = slots["ticker_idx"].to_numpy(dtype=int) if use_short else np.zeros(0, dtype=int)
    lock_s_mask = np.zeros(m_slots, dtype=bool)
    if use_short:
        eff_s, matched_s, hard_s = _compute_partial_disallowance_lot_coeffs(
            slots,
            lot_book.prior_short_replacement_weight_by_cik,
            lot_book.prior_short_replacements,
            risk_data,
            nav,
            hard_block=tax_cfg.hard_block_prior_30d_buys,
            sale_weights=sale_weights_short,
            account_id=lot_book.account_id,
        )
        lock_s_mask = (
            (slots["hard_locked_hold"].to_numpy(dtype=bool).copy() | hard_s)
            & (~bounds["recall_mask"][slot_t_idx])
        ) | bounds["no_trade_mask"][slot_t_idx]

    partial_long_idx = [
        li for li in range(m_lots)
        if (eff_l[li] < -1e-12) and (1e-12 < matched_l[li] < lot_w[li] - 1e-12) and (not lock_l_mask[li])
    ]
    partial_short_idx = [
        si for si in range(m_slots)
        if (eff_s[si] < -1e-12) and (1e-12 < matched_s[si] < slot_w[si] - 1e-12) and (not lock_s_mask[si])
    ]
    conflicted_lot_count = len(partial_long_idx) + len(partial_short_idx)
    conflicted_lot_ids: set[str] = set()
    for li in partial_long_idx:
        conflicted_lot_ids.add(str(lots.iloc[li]["lot_id"]))
    for si in partial_short_idx:
        conflicted_lot_ids.add(str(slots.iloc[si]["lot_id"]))

    loss_groups = lot_book.loss_cik_groups() if (include_same_rebalance_y and use_long) else {}

    def _empty_result(
        mode: str = "NONE",
        fallback_triggered: bool = False,
        fallback_reason: str | None = None,
        fb_long: set[int] | None = None,
        fb_short: set[int] | None = None,
    ) -> dict[str, Any]:
        return {
            "dnb_tickers": set(),
            "lock_lots": set(),
            "zero_benefit_long_lots": set(),
            "exact_min_long_lots": {},
            "fallback_zero_long_lots": set(fb_long or ()),
            "zero_benefit_short_lots": set(),
            "exact_min_short_lots": {},
            "fallback_zero_short_lots": set(fb_short or ()),
            "meta": {
                "conflicted_lot_count": int(conflicted_lot_count),
                "mode": mode,
                "fallback_triggered": bool(fallback_triggered),
                "fallback_reason": fallback_reason,
                "mip_time_sec": float(time.perf_counter() - t_mip0),
                "fallback_zero_lot_ids": sorted(conflicted_lot_ids) if fallback_triggered else [],
            },
        }

    # Fast exit: no conflicted partial lots and no EXACT_MIP same-rebalance binaries needed -> 0 ms overhead
    if conflicted_lot_count == 0 and not loss_groups:
        if tax_cfg.hard_block_prior_30d_buys and (bool(np.any(hard_l)) or bool(np.any(hard_s))):
            return _empty_result(mode="HARD_BLOCK")
        return _empty_result(mode="NONE")

    max_mip_lots = max(0, int(tax_cfg.partial_disallowance_max_mip_lots))
    time_limit = float(tax_cfg.partial_disallowance_mip_time_limit_sec)

    # Cap / time-budget check before building the MILP
    partial_fallback = False
    partial_fallback_reason: str | None = None
    if conflicted_lot_count > max_mip_lots:
        partial_fallback = True
        partial_fallback_reason = f"EXCEEDED_MAX_CONFLICTED_LOTS ({conflicted_lot_count} > {max_mip_lots})"
    elif conflicted_lot_count > 0 and time_limit <= 0.0:
        partial_fallback = True
        partial_fallback_reason = f"TIME_LIMIT_EXCEEDED (limit={time_limit:.3f}s)"

    if partial_fallback and not loss_groups:
        return _empty_result(
            mode="ZERO_BENEFIT_FALLBACK",
            fallback_triggered=True,
            fallback_reason=partial_fallback_reason,
            fb_long=set(partial_long_idx),
            fb_short=set(partial_short_idx),
        )

    solver = "HIGHS" if "HIGHS" in cp.installed_solvers() else ("SCIPY" if "SCIPY" in cp.installed_solvers() else None)
    if solver is None:
        if conflicted_lot_count > 0:
            return _empty_result(
                mode="ZERO_BENEFIT_FALLBACK",
                fallback_triggered=True,
                fallback_reason="MILP_SOLVER_UNAVAILABLE",
                fb_long=set(partial_long_idx),
                fb_short=set(partial_short_idx),
            )
        return _empty_result(mode="NONE")

    # Build small linear candidate MILP (HiGHS handles linear integer programs, not cone constraints)
    ws_arr = risk_data.wash_sale_group_id
    group_to_tickers: dict[str, list[int]] = {}
    for i, ws in enumerate(ws_arr):
        group_to_tickers.setdefault(str(ws), []).append(i)

    g_list = sorted(loss_groups.keys())
    n_g = len(g_list)

    cand_set: set[int] = set()
    if use_long:
        cand_set.update(lot_t_idx.tolist())
    if use_short:
        cand_set.update(slot_t_idx.tolist())
    for g in g_list:
        cand_set.update(group_to_tickers.get(g, []))
    cand_set.update(np.where(np.abs(w0) > 1e-9)[0].tolist())
    cand_set.update(np.argsort(-w_b)[:150].tolist())
    cand_set.update(np.argsort(-np.abs(alpha))[:100].tolist())
    cand_idx = np.array(sorted(cand_set), dtype=int)
    n_c = len(cand_idx)
    c_pos = {int(i): k for k, i in enumerate(cand_idx)}

    lb_c = bounds["lb"][cand_idx]
    ub_c = bounds["ub"][cand_idx]
    w0_pos_c = np.maximum(w0[cand_idx], 0.0)
    w0_neg_c = np.maximum(-w0[cand_idx], 0.0)
    wb_c = w_b[cand_idx]
    al_c = alpha[cand_idx]
    tc_c = tc_vec[cand_idx]
    br_c = borrow_vec[cand_idx]

    w_pos_c = cp.Variable(n_c, nonneg=True)
    b_c = cp.Variable(n_c, nonneg=True)
    s_nonlot_c = cp.Variable(n_c, nonneg=True)
    cons: list[cp.Constraint] = [
        w_pos_c <= np.maximum(ub_c, 0.0),
    ]
    if np.any(lb_c > 0.0):
        cons.append(w_pos_c >= np.maximum(lb_c, 0.0))

    if is_long_only:
        w_neg_c = None
        sh_new_c = None
        cov_nonlot_c = None
        w_c = w_pos_c
        min_inv = 1.0 - float(c.max_cash)
        max_inv = 1.0 - float(c.min_cash)
        if abs(min_inv - max_inv) <= 1e-9:
            cons.append(cp.sum(w_pos_c) == max_inv)
        else:
            cons.append(cp.sum(w_pos_c) >= min_inv)
            cons.append(cp.sum(w_pos_c) <= max_inv)
    else:
        w_neg_c = cp.Variable(n_c, nonneg=True)
        sh_new_c = cp.Variable(n_c, nonneg=True)
        cov_nonlot_c = cp.Variable(n_c, nonneg=True)
        w_c = w_pos_c - w_neg_c
        cons.append(w_neg_c <= np.maximum(-lb_c, 0.0))
        if np.any(ub_c < 0.0):
            cons.append(w_neg_c >= np.maximum(-ub_c, 0.0))
        net_lo = float(c.net_exposure_min)
        net_hi = float(c.net_exposure_max)
        if abs(net_lo - net_hi) <= 1e-9:
            cons.append(cp.sum(w_c) == net_hi)
        else:
            cons.append(cp.sum(w_c) >= net_lo)
            cons.append(cp.sum(w_c) <= net_hi)
        if float(c.gross_exposure_max) > 0:
            cons.append(cp.sum(w_pos_c) + cp.sum(w_neg_c) <= float(c.gross_exposure_max))
        if float(c.max_short_exposure) >= 0:
            cons.append(cp.sum(w_neg_c) <= float(c.max_short_exposure))

    if np.any(bounds["no_buy_mask"][cand_idx] | bounds["no_trade_mask"][cand_idx]):
        cons.append(b_c[bounds["no_buy_mask"][cand_idx] | bounds["no_trade_mask"][cand_idx]] == 0.0)
    if (not is_long_only) and sh_new_c is not None and np.any(bounds["no_new_short_mask"][cand_idx] | bounds["no_trade_mask"][cand_idx]):
        cons.append(sh_new_c[bounds["no_new_short_mask"][cand_idx] | bounds["no_trade_mask"][cand_idx]] == 0.0)

    tax_cost_terms: list[cp.Expression] = []
    trade_terms: list[cp.Expression] = [b_c, s_nonlot_c]

    s_lot = None
    z_part_l = None
    if use_long:
        s_lot = cp.Variable(m_lots, nonneg=True)
        rows_sp = [c_pos[int(ti)] for ti in lot_t_idx]
        A_lot = sp.csc_matrix((np.ones(m_lots), (rows_sp, np.arange(m_lots))), shape=(n_c, m_lots))
        cons.append(s_lot <= lot_w)
        if np.any(lock_l_mask):
            cons.append(s_lot[lock_l_mask] == 0.0)
        cons.append(w_pos_c == w0_pos_c - (A_lot @ s_lot) - s_nonlot_c + b_c)
        cons.append(s_nonlot_c <= np.maximum(w0_pos_c - np.asarray(A_lot @ lot_w).ravel(), 0.0) + 1e-9)
        trade_terms.append(A_lot @ s_lot)

        if partial_long_idx and not partial_fallback:
            n_pl = len(partial_long_idx)
            z_part_l = cp.Variable(n_pl, boolean=True, name="z_part_long")
            s_all_l = cp.Variable(n_pl, nonneg=True, name="s_all_long")
            for k_p, li in enumerate(partial_long_idx):
                r_l = float(matched_l[li])
                w_l = float(lot_w[li])
                # Exact statutory regime partition: z=0 => s_lot <= r_l; z=1 => s_lot >= r_l
                cons.append(s_lot[li] <= r_l + (w_l - r_l) * z_part_l[k_p])
                cons.append(s_lot[li] >= r_l * z_part_l[k_p])
                cons.append(s_all_l[k_p] <= (w_l - r_l) * z_part_l[k_p])
                cons.append(s_all_l[k_p] <= s_lot[li] - r_l * z_part_l[k_p])
                # Prevent same-ticker wash-sale churn when activating z_part_l = 1
                ti_c = c_pos[int(lot_t_idx[li])]
                M_b = float(max(ub_c[ti_c], 0.0)) + 1e-6
                cons.append(b_c[ti_c] <= M_b * (1.0 - z_part_l[k_p]))
                tax_cost_terms.append(float(eff_l[li]) * s_all_l[k_p])
            non_pl_mask = np.ones(m_lots, dtype=bool)
            non_pl_mask[partial_long_idx] = False
            if np.any(non_pl_mask):
                tax_cost_terms.append(eff_l[non_pl_mask] @ s_lot[non_pl_mask])
        else:
            eff_l_use = eff_l.copy()
            if partial_fallback and partial_long_idx:
                eff_l_use[partial_long_idx] = 0.0
            tax_cost_terms.append(eff_l_use @ s_lot)
    else:
        cons.append(w_pos_c == w0_pos_c - s_nonlot_c + b_c)
        cons.append(s_nonlot_c <= w0_pos_c + 1e-9)

    c_lot = None
    z_part_s = None
    if use_short and w_neg_c is not None and sh_new_c is not None and cov_nonlot_c is not None:
        c_lot = cp.Variable(m_slots, nonneg=True)
        rows_sp_s = [c_pos[int(ti)] for ti in slot_t_idx]
        A_slot = sp.csc_matrix((np.ones(m_slots), (rows_sp_s, np.arange(m_slots))), shape=(n_c, m_slots))
        cons.append(c_lot <= slot_w)
        if np.any(lock_s_mask):
            cons.append(c_lot[lock_s_mask] == 0.0)
        cons.append(w_neg_c == w0_neg_c - (A_slot @ c_lot) - cov_nonlot_c + sh_new_c)
        cons.append(cov_nonlot_c <= np.maximum(w0_neg_c - np.asarray(A_slot @ slot_w).ravel(), 0.0) + 1e-9)
        trade_terms.extend([sh_new_c, cov_nonlot_c, A_slot @ c_lot])

        if partial_short_idx and not partial_fallback:
            n_ps = len(partial_short_idx)
            z_part_s = cp.Variable(n_ps, boolean=True, name="z_part_short")
            c_all_s = cp.Variable(n_ps, nonneg=True, name="c_all_short")
            for k_p, si in enumerate(partial_short_idx):
                r_s = float(matched_s[si])
                w_s = float(slot_w[si])
                # Exact statutory regime partition: z=0 => c_lot <= r_s; z=1 => c_lot >= r_s
                cons.append(c_lot[si] <= r_s + (w_s - r_s) * z_part_s[k_p])
                cons.append(c_lot[si] >= r_s * z_part_s[k_p])
                cons.append(c_all_s[k_p] <= (w_s - r_s) * z_part_s[k_p])
                cons.append(c_all_s[k_p] <= c_lot[si] - r_s * z_part_s[k_p])
                # Prevent same-ticker short churn when activating z_part_s = 1
                tis_c = c_pos[int(slot_t_idx[si])]
                M_sh = float(max(-lb_c[tis_c], 0.0)) + 1e-6
                cons.append(sh_new_c[tis_c] <= M_sh * (1.0 - z_part_s[k_p]))
                tax_cost_terms.append(float(eff_s[si]) * c_all_s[k_p])
            non_ps_mask = np.ones(m_slots, dtype=bool)
            non_ps_mask[partial_short_idx] = False
            if np.any(non_ps_mask):
                tax_cost_terms.append(eff_s[non_ps_mask] @ c_lot[non_ps_mask])
        else:
            eff_s_use = eff_s.copy()
            if partial_fallback and partial_short_idx:
                eff_s_use[partial_short_idx] = 0.0
            tax_cost_terms.append(eff_s_use @ c_lot)
    elif (not is_long_only) and w_neg_c is not None and sh_new_c is not None and cov_nonlot_c is not None:
        cons.append(w_neg_c == w0_neg_c - cov_nonlot_c + sh_new_c)
        cons.append(cov_nonlot_c <= w0_neg_c + 1e-9)
        trade_terms.extend([sh_new_c, cov_nonlot_c])

    y_g = None
    if n_g > 0 and s_lot is not None:
        y_g = cp.Variable(n_g, boolean=True, name="y_ws_group")
        for gi, g in enumerate(g_list):
            l_idx = loss_groups[g]
            t_indices = [c_pos[ti] for ti in group_to_tickers.get(g, []) if ti in c_pos]
            M_sell = float(np.sum(lot_w[l_idx])) + 1e-6
            M_buy = float(np.sum(np.maximum(ub_c[t_indices], 0.0))) + 1e-6 if t_indices else 1.0
            cons.append(cp.sum(s_lot[l_idx]) <= M_sell * y_g[gi])
            if t_indices:
                cons.append(cp.sum(b_c[t_indices]) <= M_buy * (1.0 - y_g[gi]))

    B_c = risk_data.B[cand_idx]
    f_dev = cp.Variable(risk_data.n_factors, nonneg=True)
    wa_abs = cp.Variable(n_c, nonneg=True)
    cons.extend([
        B_c.T @ (w_c - wb_c) <= f_dev,
        -(B_c.T @ (w_c - wb_c)) <= f_dev,
        w_c - wb_c <= wa_abs,
        -(w_c - wb_c) <= wa_abs,
    ])
    f_vols = np.sqrt(np.maximum(np.diag(risk_data.F), 0.0))
    lam_f = max(float(cfg.objective.risk_aversion_active_factor), float(cfg.objective.risk_aversion_total_factor), 1.0)
    lam_s = max(float(cfg.objective.risk_aversion_active_specific), float(cfg.objective.risk_aversion_total_specific), 1.0)
    risk_scale_f = min(0.35, 0.05 * lam_f)
    risk_scale_s = min(0.25, 0.03 * lam_s)

    obj = (
        al_c @ w_c
        - float(tax_cfg.tax_aversion) * (cp.sum(tax_cost_terms) if tax_cost_terms else 0.0)
        - float(cfg.costs.cost_aversion) * (tc_c @ cp.sum(trade_terms))
        - risk_scale_f * (f_vols @ f_dev)
        - risk_scale_s * (risk_data.sqrt_D[cand_idx] @ wa_abs)
    )
    if (not is_long_only) and w_neg_c is not None and cfg.costs.enable_borrow_cost and np.any(br_c > 0):
        obj = obj - br_c @ w_neg_c

    prob = cp.Problem(cp.Maximize(obj), cons)
    solve_kwargs: dict[str, Any] = {"solver": solver}
    if solver == "HIGHS":
        solve_kwargs["time_limit"] = max(time_limit, 1e-4)
    elif solver == "SCIPY":
        solve_kwargs["scipy_options"] = {"time_limit": max(time_limit, 1e-4)}

    try:
        prob.solve(**solve_kwargs)
    except Exception as exc:
        if conflicted_lot_count > 0:
            return _empty_result(
                mode="ZERO_BENEFIT_FALLBACK",
                fallback_triggered=True,
                fallback_reason=f"MILP_SOLVER_ERROR: {type(exc).__name__}",
                fb_long=set(partial_long_idx),
                fb_short=set(partial_short_idx),
            )
        return _empty_result(mode="NONE")

    elapsed = time.perf_counter() - t_mip0
    hit_time_limit = (elapsed > time_limit) or (prob.status == cp.USER_LIMIT)
    if hit_time_limit or prob.status != cp.OPTIMAL:
        if conflicted_lot_count > 0:
            reason = (
                f"TIME_LIMIT_EXCEEDED ({elapsed:.3f}s > {time_limit:.3f}s)"
                if hit_time_limit
                else f"MILP_NON_OPTIMAL ({prob.status})"
            )
            return _empty_result(
                mode="ZERO_BENEFIT_FALLBACK",
                fallback_triggered=True,
                fallback_reason=reason,
                fb_long=set(partial_long_idx),
                fb_short=set(partial_short_idx),
            )
        return _empty_result(mode="NONE")

    dnb_tickers: set[str] = set()
    lock_lots: set[int] = set()
    zero_benefit_long: set[int] = set()
    exact_min_long: dict[int, float] = {}
    zero_benefit_short: set[int] = set()
    exact_min_short: dict[int, float] = {}
    fb_long: set[int] = set(partial_long_idx) if partial_fallback else set()
    fb_short: set[int] = set(partial_short_idx) if partial_fallback else set()

    if y_g is not None and y_g.value is not None:
        y_vals = np.asarray(y_g.value, dtype=np.float64)
        for gi, g in enumerate(g_list):
            if y_vals[gi] >= 0.5:
                for ti in group_to_tickers.get(g, []):
                    dnb_tickers.add(risk_data.tickers[ti])
            else:
                lock_lots.update(loss_groups[g])

    if z_part_l is not None and z_part_l.value is not None and not partial_fallback:
        zp_vals = np.asarray(z_part_l.value, dtype=np.float64)
        for k_p, li in enumerate(partial_long_idx):
            if li in lock_lots:
                continue
            if zp_vals[k_p] >= 0.5:
                exact_min_long[li] = float(matched_l[li])
            else:
                zero_benefit_long.add(li)

    if z_part_s is not None and z_part_s.value is not None and not partial_fallback:
        zps_vals = np.asarray(z_part_s.value, dtype=np.float64)
        for k_p, si in enumerate(partial_short_idx):
            if zps_vals[k_p] >= 0.5:
                exact_min_short[si] = float(matched_s[si])
            else:
                zero_benefit_short.add(si)

    mode = "ZERO_BENEFIT_FALLBACK" if partial_fallback else ("EXACT_BINARY_MILP" if conflicted_lot_count > 0 else "NONE")
    return {
        "dnb_tickers": dnb_tickers,
        "lock_lots": lock_lots,
        "zero_benefit_long_lots": zero_benefit_long,
        "exact_min_long_lots": exact_min_long,
        "fallback_zero_long_lots": fb_long,
        "zero_benefit_short_lots": zero_benefit_short,
        "exact_min_short_lots": exact_min_short,
        "fallback_zero_short_lots": fb_short,
        "meta": {
            "conflicted_lot_count": int(conflicted_lot_count),
            "mode": mode,
            "fallback_triggered": bool(partial_fallback),
            "fallback_reason": partial_fallback_reason,
            "mip_time_sec": float(elapsed),
            "fallback_zero_lot_ids": sorted(conflicted_lot_ids) if partial_fallback else [],
        },
    }


def solve_core_optimization(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    alpha: np.ndarray,
    w0: np.ndarray,
    w_b: np.ndarray,
    lot_book: TaxLotBook | None = None,
    custom_tc: np.ndarray | None = None,
    custom_borrow: np.ndarray | None = None,
    extra_locate_caps: dict[str, float] | None = None,
    extra_recalled: set[str] | None = None,
    allowed_long_mask: np.ndarray | None = None,
    allowed_short_mask: np.ndarray | None = None,
    allowed_trade_mask: np.ndarray | None = None,
    l1_sparsity_weights: np.ndarray | tuple[np.ndarray | None, np.ndarray | None] | None = None,
    warm_start: bool = False,
) -> RawSolveOutput:
    """Solve optimization with two-sided tax lots, §1259 constructive-sale guard, §1091 wash-sale guards, net financing, and elastic fallback."""
    t_start = time.perf_counter()
    warnings_list: list[str] = []
    tc_vec, mi_coeff, borrow_vec, short_div_vec, borrow_label = compute_cost_vectors(
        risk_data, cfg.costs, cfg.nav_usd, custom_tc, custom_borrow
    )
    ref_rate_used, ref_rate_source = resolve_reference_rate(risk_data, cfg.costs)
    debit_rate = cfg.costs.effective_debit_rate(ref_rate_used) if cfg.costs.enable_financing else 0.0
    rebate_rate = cfg.costs.effective_rebate_rate(ref_rate_used) if cfg.costs.enable_financing else 0.0

    # Zero-phantom disjoint sign partition (C1): if an extension floor is requested without caller-supplied
    # disjoint (allowed_long_mask, allowed_short_mask), partition the universe deterministically so
    # w_pos_i * w_neg_i == 0 is guaranteed identically (no phantom box-splitting leverage).
    eff_allowed_long = allowed_long_mask
    eff_allowed_short = allowed_short_mask
    c = cfg.constraints
    has_ext_floor = (c.book_type != BookType.LONG_ONLY) and (
        float(c.min_short_exposure) > 1e-6
        or (c.min_long_exposure is not None and float(c.min_long_exposure) > float(c.net_exposure_max) + 1e-6)
        or (c.book_type == BookType.ACTIVE_EXTENSION and float(c.gross_exposure_min) > abs(float(c.net_exposure_max)) + 1e-6)
    )
    already_disjoint = (
        eff_allowed_long is not None
        and eff_allowed_short is not None
        and (not bool(np.any(eff_allowed_long & eff_allowed_short)))
    )
    if has_ext_floor and not already_disjoint:
        n_assets = risk_data.n_assets
        idx_map = risk_data.ticker_to_idx
        b_check = _build_asset_bounds(
            risk_data, cfg, w0, w_b,
            extra_locate_caps=extra_locate_caps,
            extra_recalled=extra_recalled,
            extra_do_not_short=(
                (set(lot_book.lookback_short_blocked_tickers) if (cfg.tax.enabled and cfg.tax.enforce_wash_sale_30d and lot_book is not None) else set())
                | (set(lot_book.cs_block_new_shorts.keys()) if (cfg.tax.enabled and cfg.tax.enforce_constructive_sale_1259 and lot_book is not None) else set())
            ),
        )
        can_short = (b_check["lb"] < -1e-6) & (~b_check["no_trade_mask"])
        # Never force current long holdings, locked longs, or heavy mega-cap benchmark names (>0.8% wt) into short-only
        must_long = (w0 > 1e-7) | (w_b > 0.008)
        for t, lw in c.locked_weights.items():
            tu = str(t).strip().upper()
            if tu in idx_map and float(lw) >= 0:
                must_long[idx_map[tu]] = True
        # Always keep existing short positions in short-only
        held_short = (w0 < -1e-7) & can_short
        short_score = -alpha - borrow_vec - short_div_vec
        group_ids = risk_data.wash_sale_group_id
        groups: dict[str, list[int]] = {}
        for i, tk in enumerate(risk_data.tickers):
            group_id = str(group_ids[i]).strip()
            if not group_id:
                group_id = str(tk)
            groups.setdefault(group_id, []).append(i)

        target_pool = min(max(250, 3 * int(cfg.cardinality.max_short_names or 100)), max(1, int(0.45 * n_assets)))
        chosen_short: set[int] = set()
        candidate_groups: list[tuple[float, int, list[int]]] = []
        for members in groups.values():
            if np.any(must_long[members]):
                continue
            if np.any(held_short[members]):
                chosen_short.update(members)
                continue
            eligible_members = [i for i in members if can_short[i]]
            if eligible_members:
                candidate_groups.append((max(float(short_score[i]) for i in eligible_members), min(members), members))
        candidate_groups.sort(key=lambda item: (-item[0], item[1]))
        for _, _, members in candidate_groups:
            if len(chosen_short) >= target_pool:
                break
            chosen_short.update(members)
        eff_allowed_short = np.zeros(n_assets, dtype=bool)
        if chosen_short:
            eff_allowed_short[list(chosen_short)] = True
        eff_allowed_long = ~eff_allowed_short
        if allowed_long_mask is not None:
            eff_allowed_long = eff_allowed_long & allowed_long_mask
        if allowed_short_mask is not None:
            eff_allowed_short = eff_allowed_short & allowed_short_mask

    use_lots = bool(cfg.tax.enabled and lot_book is not None and lot_book.has_lots)
    extra_dnb: set[str] = set()
    extra_dns: set[str] = set()
    locked_long_loss_lots: set[int] = set()
    locked_short_loss_lots: set[int] = set()
    wash_sale_passes = 1
    used_elastic = False

    # Special case: MAX_IR / MAX_SHARPE
    if cfg.objective.mode in (ObjectiveMode.MAX_IR, ObjectiveMode.MAX_SHARPE) and l1_sparsity_weights is None:
        cc_res = _solve_charnes_cooper_max_ratio(
            risk_data, cfg, alpha, w0, w_b, tc_vec, mi_coeff, borrow_vec, short_div_vec,
            lot_book=lot_book,
            allowed_long_mask=allowed_long_mask,
            allowed_short_mask=allowed_short_mask,
            allowed_trade_mask=allowed_trade_mask,
            extra_recalled=extra_recalled,
            extra_locate_caps=extra_locate_caps,
        )
        if cc_res is not None:
            status, solver_used, _, payload = cc_res
            tax_audit = audit_tax_and_wash_sales(
                lot_book, payload["s_lot"], payload["b_ticker"], risk_data, cfg.nav_usd, cfg.tax,
                c_lot=payload["c_lot"], sh_new_ticker=payload["sh_new_ticker"],
            )
            return RawSolveOutput(
                status=status,
                solver_used=solver_used,
                solve_time_sec=time.perf_counter() - t_start,
                objective_value=payload["objective_value"],
                w=payload["w"],
                w_pos=payload["w_pos"],
                w_neg=payload["w_neg"],
                u_pos=payload["u_pos"],
                u_neg=payload["u_neg"],
                b_ticker=payload["b_ticker"],
                sh_new_ticker=payload["sh_new_ticker"],
                s_lot=payload["s_lot"],
                c_lot=payload["c_lot"],
                used_elastic_relaxation=False,
                wash_sale_passes=1,
                constraints_report=payload["constraints_report"],
                tax_audit=tax_audit,
                linear_tc_vec=tc_vec,
                market_impact_coeff=mi_coeff,
                borrow_rate_vec=borrow_vec,
                short_div_vec=short_div_vec,
                debit_rate=debit_rate,
                rebate_rate=rebate_rate,
                borrow_model_label=borrow_label,
                reference_rate_used=ref_rate_used,
                reference_rate_source=ref_rate_source,
                warnings=warnings_list,
            )
        else:
            is_ir = cfg.objective.mode == ObjectiveMode.MAX_IR
            best_ratio = -1e18
            best_out: RawSolveOutput | None = None
            tmp_cfg = OptimizationConfig.from_dict(cfg.to_dict())
            tmp_cfg.objective.mode = ObjectiveMode.ALPHA_MAX
            if is_ir:
                tmp_cfg.objective.risk_aversion_active_factor = 1.0
                tmp_cfg.objective.risk_aversion_active_specific = 1.0
                tmp_cfg.objective.risk_aversion_total_factor = 0.0
                tmp_cfg.objective.risk_aversion_total_specific = 0.0
            else:
                tmp_cfg.objective.risk_aversion_active_factor = 0.0
                tmp_cfg.objective.risk_aversion_active_specific = 0.0
                tmp_cfg.objective.risk_aversion_total_factor = 1.0
                tmp_cfg.objective.risk_aversion_total_specific = 1.0

            for lam in (0.25, 0.75, 2.0, 5.0, 12.0, 30.0, 80.0):
                if use_lots:
                    # F12: Tax-lot MAX_SHARPE / MAX_IR candidates run through the full ordinary solve path
                    #.
                    lam_cfg = OptimizationConfig.from_dict(tmp_cfg.to_dict())
                    if is_ir:
                        lam_cfg.objective.risk_aversion_active_factor = float(lam)
                        lam_cfg.objective.risk_aversion_active_specific = float(lam)
                    else:
                        lam_cfg.objective.risk_aversion_total_factor = float(lam)
                        lam_cfg.objective.risk_aversion_total_specific = float(lam)
                    try:
                        cand_out = solve_core_optimization(
                            risk_data,
                            lam_cfg,
                            alpha,
                            w0,
                            w_b,
                            lot_book=lot_book,
                            custom_tc=custom_tc,
                            custom_borrow=custom_borrow,
                            extra_locate_caps=extra_locate_caps,
                            extra_recalled=extra_recalled,
                            allowed_long_mask=eff_allowed_long,
                            allowed_short_mask=eff_allowed_short,
                            allowed_trade_mask=allowed_trade_mask,
                            l1_sparsity_weights=l1_sparsity_weights,
                            warm_start=warm_start,
                        )
                    except RuntimeError:
                        continue
                    if cand_out.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                        continue
                    wv = cand_out.w
                    risk_v = risk_data.portfolio_vol(wv - w_b) if is_ir else risk_data.portfolio_vol(wv)
                    if risk_v < 1e-8:
                        continue
                    net_ret = float(alpha @ (wv - w_b)) if is_ir else float(alpha @ wv - cfg.objective.risk_free_rate)
                    net_ret -= float(cfg.costs.cost_aversion * (tc_vec @ (cand_out.u_pos + cand_out.u_neg)))
                    if np.any(mi_coeff > 0):
                        net_ret -= float(cfg.costs.cost_aversion * (mi_coeff @ np.power(cand_out.u_pos + cand_out.u_neg, 1.5)))
                    if np.any(borrow_vec > 0):
                        net_ret -= float(borrow_vec @ cand_out.w_neg)
                    if np.any(short_div_vec > 0):
                        net_ret -= float(short_div_vec @ cand_out.w_neg)
                    if cfg.costs.enable_financing:
                        net_ret -= debit_rate * max(float(np.sum(cand_out.w_pos)) - 1.0, 0.0)
                        net_ret += rebate_rate * float(np.sum(cand_out.w_neg))
                    ratio = net_ret / risk_v
                    if ratio > best_ratio:
                        best_ratio = ratio
                        cand_out.solver_used = f"{cand_out.solver_used} (Ratio-Search λ={lam:.2f})"
                        cand_out.objective_value = ratio
                        best_out = cand_out
                    continue

                st, su, _, pl = _solve_convex_single_pass(
                    risk_data, tmp_cfg, alpha, w0, w_b, tc_vec, mi_coeff, borrow_vec, short_div_vec,
                    lot_book=lot_book,
                    extra_locate_caps=extra_locate_caps,
                    extra_recalled=extra_recalled,
                    allowed_long_mask=eff_allowed_long,
                    allowed_short_mask=eff_allowed_short,
                    allowed_trade_mask=allowed_trade_mask,
                    override_risk_aversion_scale=lam,
                    debit_rate_override=debit_rate,
                    rebate_rate_override=rebate_rate,
                )
                if st not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or "w" not in pl:
                    continue
                wv = pl["w"]
                risk_v = risk_data.portfolio_vol(wv - w_b) if is_ir else risk_data.portfolio_vol(wv)
                if risk_v < 1e-8:
                    continue
                net_ret = float(alpha @ (wv - w_b)) if is_ir else float(alpha @ wv - cfg.objective.risk_free_rate)
                net_ret -= float(cfg.costs.cost_aversion * (tc_vec @ (pl["u_pos"] + pl["u_neg"])))
                if np.any(mi_coeff > 0):
                    net_ret -= float(cfg.costs.cost_aversion * (mi_coeff @ np.power(pl["u_pos"] + pl["u_neg"], 1.5)))
                if np.any(borrow_vec > 0):
                    net_ret -= float(borrow_vec @ pl["w_neg"])
                if np.any(short_div_vec > 0):
                    net_ret -= float(short_div_vec @ pl["w_neg"])
                if cfg.costs.enable_financing:
                    net_ret -= debit_rate * max(float(np.sum(pl["w_pos"])) - 1.0, 0.0)
                    net_ret += rebate_rate * float(np.sum(pl["w_neg"]))
                ratio = net_ret / risk_v
                if ratio > best_ratio:
                    best_ratio = ratio
                    rs_meta = {
                        "evaluated_lot_obj_usd": pl.get("evaluated_lot_obj_usd", {}),
                        "evaluated_lot_regime": pl.get("evaluated_lot_regime", {}),
                        "evaluated_matched_rep_shares": pl.get("evaluated_matched_rep_shares", {}),
                    }
                    tax_audit = audit_tax_and_wash_sales(
                        lot_book, pl["s_lot"], pl["b_ticker"], risk_data, cfg.nav_usd, cfg.tax,
                        c_lot=pl["c_lot"], sh_new_ticker=pl["sh_new_ticker"],
                        partial_disallowance_meta=rs_meta,
                    )
                    best_out = RawSolveOutput(
                        status=st,
                        solver_used=f"{su} (Ratio-Search λ={lam:.2f})",
                        solve_time_sec=time.perf_counter() - t_start,
                        objective_value=ratio,
                        w=pl["w"],
                        w_pos=pl["w_pos"],
                        w_neg=pl["w_neg"],
                        u_pos=pl["u_pos"],
                        u_neg=pl["u_neg"],
                        b_ticker=pl["b_ticker"],
                        sh_new_ticker=pl["sh_new_ticker"],
                        s_lot=pl["s_lot"],
                        c_lot=pl["c_lot"],
                        used_elastic_relaxation=False,
                        wash_sale_passes=1,
                        constraints_report=pl["constraints_report"],
                        tax_audit=tax_audit,
                        linear_tc_vec=tc_vec,
                        market_impact_coeff=mi_coeff,
                        borrow_rate_vec=borrow_vec,
                        short_div_vec=short_div_vec,
                        debit_rate=debit_rate,
                        rebate_rate=rebate_rate,
                        borrow_model_label=borrow_label,
                        reference_rate_used=ref_rate_used,
                        reference_rate_source=ref_rate_source,
                        warnings=warnings_list,
                    )
            if best_out is not None:
                best_out.solve_time_sec = time.perf_counter() - t_start
                return best_out

    mip_zero_benefit_long_lots: set[int] = set()
    mip_exact_min_long_lots: dict[int, float] = {}
    fallback_zero_benefit_long_lots: set[int] = set()
    mip_zero_benefit_short_lots: set[int] = set()
    mip_exact_min_short_lots: dict[int, float] = {}
    fallback_zero_benefit_short_lots: set[int] = set()
    partial_disallowance_meta: dict[str, Any] | None = None

    max_ws_iters = 5 if (use_lots and cfg.tax.enforce_wash_sale_30d) else 1
    ws_arr = risk_data.wash_sale_group_id
    group_to_tickers: dict[str, list[str]] = {}
    for t, ws in zip(risk_data.tickers, ws_arr):
        group_to_tickers.setdefault(str(ws), []).append(t)

    has_prior_reps = bool(
        use_lots
        and lot_book is not None
        and cfg.tax.enforce_wash_sale_30d
        and (lot_book.prior_long_replacements or lot_book.prior_short_replacements)
    )
    max_alloc_passes = 4 if has_prior_reps else 1  # Pass 0 + up to 3 extra passes (F3 / TA-3)
    alloc_sale_l: np.ndarray | None = None
    alloc_sale_s: np.ndarray | None = None
    allocation_refinement_passes = 0

    status = "solver_error"
    solver_used = "CLARABEL"
    payload: dict[str, Any] = {}
    total_passes = 0

    for alloc_pass in range(max_alloc_passes):
        allocation_refinement_passes = alloc_pass
        extra_dnb = set()
        extra_dns = set()
        locked_long_loss_lots = set()
        locked_short_loss_lots = set()
        mip_zero_benefit_long_lots = set()
        mip_exact_min_long_lots = {}
        fallback_zero_benefit_long_lots = set()
        mip_zero_benefit_short_lots = set()
        mip_exact_min_short_lots = {}
        fallback_zero_benefit_short_lots = set()
        partial_disallowance_meta = None

        if use_lots and lot_book is not None and cfg.tax.enforce_wash_sale_30d:
            mip_out = _solve_exact_wash_sale_mip_switches(
                risk_data,
                cfg,
                alpha,
                w0,
                w_b,
                tc_vec,
                borrow_vec,
                lot_book,
                include_same_rebalance_y=(cfg.tax.wash_sale_mode == WashSaleMode.EXACT_MIP),
                extra_locate_caps=extra_locate_caps,
                extra_recalled=extra_recalled,
                allowed_long_mask=eff_allowed_long,
                allowed_short_mask=eff_allowed_short,
                allowed_trade_mask=allowed_trade_mask,
                sale_weights_long=alloc_sale_l,
                sale_weights_short=alloc_sale_s,
            )
            extra_dnb.update(mip_out["dnb_tickers"])
            locked_long_loss_lots.update(mip_out["lock_lots"])
            mip_zero_benefit_long_lots = mip_out["zero_benefit_long_lots"]
            mip_exact_min_long_lots = mip_out["exact_min_long_lots"]
            fallback_zero_benefit_long_lots = mip_out["fallback_zero_long_lots"]
            mip_zero_benefit_short_lots = mip_out["zero_benefit_short_lots"]
            mip_exact_min_short_lots = mip_out["exact_min_short_lots"]
            fallback_zero_benefit_short_lots = mip_out["fallback_zero_short_lots"]
            partial_disallowance_meta = mip_out["meta"]
            if partial_disallowance_meta.get("fallback_triggered"):
                fb_msg = (
                    f"Partial-disallowance binary MILP fell back to conservative zero benefit for "
                    f"{partial_disallowance_meta['conflicted_lot_count']} conflicted lot(s): "
                    f"{partial_disallowance_meta.get('fallback_reason')}."
                )
                if fb_msg not in warnings_list:
                    warnings_list.append(fb_msg)

        for ws_iter in range(max_ws_iters):
            total_passes += 1
            wash_sale_passes = total_passes
            status, solver_used, _, payload = _solve_convex_single_pass(
                risk_data,
                cfg,
                alpha,
                w0,
                w_b,
                tc_vec,
                mi_coeff,
                borrow_vec,
                short_div_vec,
                lot_book=lot_book,
                extra_do_not_buy=extra_dnb,
                extra_do_not_short=extra_dns,
                extra_recalled=extra_recalled,
                extra_locate_caps=extra_locate_caps,
                locked_long_loss_lot_indices=locked_long_loss_lots,
                locked_short_loss_lot_indices=locked_short_loss_lots,
                mip_zero_benefit_long_lots=mip_zero_benefit_long_lots,
                mip_exact_min_long_lots=mip_exact_min_long_lots,
                fallback_zero_benefit_long_lots=fallback_zero_benefit_long_lots,
                mip_zero_benefit_short_lots=mip_zero_benefit_short_lots,
                mip_exact_min_short_lots=mip_exact_min_short_lots,
                fallback_zero_benefit_short_lots=fallback_zero_benefit_short_lots,
                allowed_long_mask=eff_allowed_long,
                allowed_short_mask=eff_allowed_short,
                allowed_trade_mask=allowed_trade_mask,
                l1_sparsity_weights=l1_sparsity_weights,
                force_all_soft=used_elastic,
                debit_rate_override=debit_rate,
                rebate_rate_override=rebate_rate,
                warm_start=warm_start,
                sale_weights_long=alloc_sale_l,
                sale_weights_short=alloc_sale_s,
            )

            if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or "w" not in payload:
                if cfg.constraints.auto_relax_on_infeasible and not used_elastic:
                    used_elastic = True
                    warnings_list.append(
                        f"Hard constraint formulation returned '{status}'. Automatically activated Elastic Relaxation to find the closest feasible portfolio."
                    )
                    status, solver_used, _, payload = _solve_convex_single_pass(
                        risk_data,
                        cfg,
                        alpha,
                        w0,
                        w_b,
                        tc_vec,
                        mi_coeff,
                        borrow_vec,
                        short_div_vec,
                        lot_book=lot_book,
                        extra_do_not_buy=extra_dnb,
                        extra_do_not_short=extra_dns,
                        extra_recalled=extra_recalled,
                        extra_locate_caps=extra_locate_caps,
                        locked_long_loss_lot_indices=locked_long_loss_lots,
                        locked_short_loss_lot_indices=locked_short_loss_lots,
                        mip_zero_benefit_long_lots=mip_zero_benefit_long_lots,
                        mip_exact_min_long_lots=mip_exact_min_long_lots,
                        fallback_zero_benefit_long_lots=fallback_zero_benefit_long_lots,
                        mip_zero_benefit_short_lots=mip_zero_benefit_short_lots,
                        mip_exact_min_short_lots=mip_exact_min_short_lots,
                        fallback_zero_benefit_short_lots=fallback_zero_benefit_short_lots,
                        allowed_long_mask=eff_allowed_long,
                        allowed_short_mask=eff_allowed_short,
                        allowed_trade_mask=allowed_trade_mask,
                        l1_sparsity_weights=l1_sparsity_weights,
                        force_all_soft=True,
                        debit_rate_override=debit_rate,
                        rebate_rate_override=rebate_rate,
                        warm_start=warm_start,
                        sale_weights_long=alloc_sale_l,
                        sale_weights_short=alloc_sale_s,
                    )
                if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or "w" not in payload:
                    raise RuntimeError(f"Optimization failed with solver '{solver_used}' status '{status}'. Check conflicting book/box bounds.")

            if not (use_lots and lot_book is not None and cfg.tax.enforce_wash_sale_30d):
                break

            iter_pd_meta = dict(partial_disallowance_meta or {})
            iter_pd_meta["evaluated_lot_obj_usd"] = payload.get("evaluated_lot_obj_usd", {})
            iter_pd_meta["evaluated_lot_regime"] = payload.get("evaluated_lot_regime", {})
            iter_pd_meta["evaluated_matched_rep_shares"] = payload.get("evaluated_matched_rep_shares", {})

            tax_audit = audit_tax_and_wash_sales(
                lot_book, payload["s_lot"], payload["b_ticker"], risk_data, cfg.nav_usd, cfg.tax,
                c_lot=payload["c_lot"], sh_new_ticker=payload["sh_new_ticker"],
                partial_disallowance_meta=iter_pd_meta,
            )
            long_viols = [v for v in tax_audit["violations"] if v["type"] == "SAME_REBALANCE_CIK_WASH_SALE"]
            short_viols = [v for v in tax_audit["violations"] if v["type"] == "SAME_REBALANCE_SHORT_CIK_WASH_SALE"]
            if not long_viols and not short_viols:
                break

            # Resolve LONG same-rebalance cross-CIK conflicts
            if long_viols and lot_book.has_long_lots:
                loss_groups = lot_book.loss_cik_groups()
                lots = lot_book.long_lots_df
                s_lot_v = payload["s_lot"]
                b_tick_v = payload["b_ticker"]
                eff_tax_coeff = lots["effective_tax_cost_per_nav"].to_numpy(dtype=np.float64)
                for ws_id in sorted({v["wash_sale_group_id"] for v in long_viols}):
                    l_indices = loss_groups.get(ws_id, [])
                    peers = group_to_tickers.get(ws_id, [])
                    peer_idx = [risk_data.ticker_to_idx[t] for t in peers if t in risk_data.ticker_to_idx]
                    harvest_val = float(cfg.tax.tax_aversion * np.sum(-eff_tax_coeff[l_indices] * s_lot_v[l_indices])) if (s_lot_v is not None and l_indices) else 0.0
                    sold_w = float(np.sum(s_lot_v[l_indices])) if (s_lot_v is not None and l_indices) else 0.0
                    bought_w = float(np.sum(b_tick_v[peer_idx])) if peer_idx else 0.0
                    buy_val = float(np.sum((alpha[peer_idx] - tc_vec[peer_idx]) * b_tick_v[peer_idx])) if peer_idx else 0.0
                    if (bought_w - sold_w <= 1e-4) or (cfg.objective.mode == ObjectiveMode.TAX_LOSS_HARVEST) or (harvest_val >= max(buy_val, 0.0)):
                        extra_dnb.update(peers)
                    else:
                        locked_long_loss_lots.update(l_indices)

            # Resolve SHORT same-rebalance cross-CIK conflicts (covering short loss + re-shorting same CIK)
            if short_viols and lot_book.has_short_lots:
                s_loss_groups = lot_book.short_loss_cik_groups()
                slots = lot_book.short_lots_df
                c_lot_v = payload["c_lot"]
                sh_tick_v = payload["sh_new_ticker"]
                s_eff_coeff = slots["effective_tax_cost_per_nav"].to_numpy(dtype=np.float64)
                for ws_id in sorted({v["wash_sale_group_id"] for v in short_viols}):
                    l_indices = s_loss_groups.get(ws_id, [])
                    peers = group_to_tickers.get(ws_id, [])
                    peer_idx = [risk_data.ticker_to_idx[t] for t in peers if t in risk_data.ticker_to_idx]
                    harvest_val = float(cfg.tax.tax_aversion * np.sum(-s_eff_coeff[l_indices] * c_lot_v[l_indices])) if (c_lot_v is not None and l_indices) else 0.0
                    cov_w = float(np.sum(c_lot_v[l_indices])) if (c_lot_v is not None and l_indices) else 0.0
                    new_sh_w = float(np.sum(sh_tick_v[peer_idx])) if peer_idx else 0.0
                    sh_val = float(np.sum((-alpha[peer_idx] - tc_vec[peer_idx] - borrow_vec[peer_idx]) * sh_tick_v[peer_idx])) if peer_idx else 0.0
                    if (new_sh_w - cov_w <= 1e-4) or (cfg.objective.mode == ObjectiveMode.TAX_LOSS_HARVEST) or (harvest_val >= max(sh_val, 0.0)):
                        extra_dns.update(peers)
                    else:
                        locked_short_loss_lots.update(l_indices)

        # F3 (TA-3) post-solve allocation check: recompute replacement allocation from final sale vector;
        # if changed beyond numerical tolerance, re-solve Pass 2 (up to 3 extra passes) until unchanged.
        if not has_prior_reps or alloc_pass >= max_alloc_passes - 1 or lot_book is None:
            break

        alloc_changed = False
        s_lot_final = payload.get("s_lot")
        c_lot_final = payload.get("c_lot")
        used_m_l = payload.get("used_matched_long")
        used_m_s = payload.get("used_matched_short")

        if lot_book.has_long_lots and s_lot_final is not None and used_m_l is not None and lot_book.prior_long_replacements:
            _, new_m_l, _ = _compute_partial_disallowance_lot_coeffs(
                lot_book.long_lots_df,
                lot_book.prior_long_replacement_weight_by_cik,
                lot_book.prior_long_replacements,
                risk_data,
                float(cfg.nav_usd),
                hard_block=cfg.tax.hard_block_prior_30d_buys,
                sale_weights=s_lot_final,
                account_id=lot_book.account_id,
            )
            if len(new_m_l) == len(used_m_l) and float(np.max(np.abs(new_m_l - used_m_l))) > 1e-7:
                alloc_changed = True

        if lot_book.has_short_lots and c_lot_final is not None and used_m_s is not None and lot_book.prior_short_replacements:
            _, new_m_s, _ = _compute_partial_disallowance_lot_coeffs(
                lot_book.short_lots_df,
                lot_book.prior_short_replacement_weight_by_cik,
                lot_book.prior_short_replacements,
                risk_data,
                float(cfg.nav_usd),
                hard_block=cfg.tax.hard_block_prior_30d_buys,
                sale_weights=c_lot_final,
                account_id=lot_book.account_id,
            )
            if len(new_m_s) == len(used_m_s) and float(np.max(np.abs(new_m_s - used_m_s))) > 1e-7:
                alloc_changed = True

        if not alloc_changed:
            break
        alloc_sale_l = s_lot_final.copy() if s_lot_final is not None else None
        alloc_sale_s = c_lot_final.copy() if c_lot_final is not None else None

    final_pd_meta = dict(partial_disallowance_meta or {})
    final_pd_meta["evaluated_lot_obj_usd"] = payload.get("evaluated_lot_obj_usd", {})
    final_pd_meta["evaluated_lot_regime"] = payload.get("evaluated_lot_regime", {})
    final_pd_meta["evaluated_matched_rep_shares"] = payload.get("evaluated_matched_rep_shares", {})
    final_pd_meta["allocation_refinement_passes"] = int(allocation_refinement_passes)

    tax_audit = audit_tax_and_wash_sales(
        lot_book, payload["s_lot"], payload["b_ticker"], risk_data, cfg.nav_usd, cfg.tax,
        c_lot=payload["c_lot"], sh_new_ticker=payload["sh_new_ticker"],
        partial_disallowance_meta=final_pd_meta,
    )
    # H2 (TS-2): synchronize the "Max Tax Liability — Netted (% NAV)" constraints_report row with the final
    # post-tranche statutory ledger (`tax_audit["net_tax_liability_usd"] / NAV`) so character changes from G3
    # are reflected accurately rather than input-lot character.
    cr_final = payload.get("constraints_report")
    if isinstance(cr_final, pd.DataFrame) and not cr_final.empty and "constraint" in cr_final.columns:
        net_mask = cr_final["constraint"] == "Max Tax Liability — Netted (% NAV)"
        if bool(net_mask.any()):
            ledger_net_pct = float(tax_audit["net_tax_liability_usd"]) / max(float(cfg.nav_usd), 1e-12)
            cr_final = cr_final.copy()
            for ridx in cr_final.index[net_mask]:
                lim_v = float(cr_final.at[ridx, "limit"])
                viol_v = max(0.0, ledger_net_pct - lim_v)
                cr_final.at[ridx, "realized"] = ledger_net_pct
                cr_final.at[ridx, "violation"] = viol_v
                cr_final.at[ridx, "binding"] = bool(abs(lim_v - ledger_net_pct) <= 1e-4 or viol_v > 1e-6)
            payload["constraints_report"] = cr_final

    if cfg.tax.enabled and cfg.tax.enforce_wash_sale_30d and not tax_audit["audit_passed"]:
        warnings_list.append(f"IRS §1091/§1259 audit flagged {len(tax_audit['violations'])} residual violation(s).")

    # Post-solve zero-phantom invariant check (ensures w_pos and w_neg never overlap)
    phantom_overlap = float(np.max(np.minimum(payload["w_pos"], payload["w_neg"]))) if len(payload["w_pos"]) else 0.0
    if phantom_overlap > 1e-7:
        warnings_list.append(f"Detected non-zero w_pos/w_neg overlap ({phantom_overlap:.2e}); projected to net weights.")
        payload["w_pos"] = np.maximum(payload["w"], 0.0)
        payload["w_neg"] = np.maximum(-payload["w"], 0.0)

    return RawSolveOutput(
        status=status,
        solver_used=solver_used,
        solve_time_sec=time.perf_counter() - t_start,
        objective_value=payload["objective_value"],
        w=payload["w"],
        w_pos=payload["w_pos"],
        w_neg=payload["w_neg"],
        u_pos=payload["u_pos"],
        u_neg=payload["u_neg"],
        b_ticker=payload["b_ticker"],
        sh_new_ticker=payload["sh_new_ticker"],
        s_lot=payload["s_lot"],
        c_lot=payload["c_lot"],
        used_elastic_relaxation=used_elastic,
        wash_sale_passes=wash_sale_passes,
        constraints_report=payload["constraints_report"],
        tax_audit=tax_audit,
        linear_tc_vec=tc_vec,
        market_impact_coeff=mi_coeff,
        borrow_rate_vec=borrow_vec,
        short_div_vec=short_div_vec,
        debit_rate=debit_rate,
        rebate_rate=rebate_rate,
        borrow_model_label=borrow_label,
        reference_rate_used=ref_rate_used,
        reference_rate_source=ref_rate_source,
        warnings=warnings_list,
    )
