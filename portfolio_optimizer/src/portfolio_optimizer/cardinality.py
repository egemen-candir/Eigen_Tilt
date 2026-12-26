"""Cardinality, minimum-holding, and minimum-trade enforcement (Two-Stage Convex Polish + Exact MIP Pool)."""

from __future__ import annotations

import copy
from typing import Any

import cvxpy as cp
import numpy as np

from .config import BookType, CardinalityMode, OptimizationConfig
from .data_loader import RiskModelData
from .solver import RawSolveOutput, _build_asset_bounds, compute_cost_vectors, solve_core_optimization
from .tax_engine import TaxLotBook


def _needs_cardinality_enforcement(cfg: OptimizationConfig) -> bool:
    card = cfg.cardinality
    if card.mode == CardinalityMode.NONE:
        return False
    return bool(
        card.max_names is not None
        or card.max_long_names is not None
        or card.max_short_names is not None
        or float(card.min_holding_weight) > 1e-9
        or float(card.min_trade_weight) > 1e-9
    )


def _select_candidate_pool(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    alpha: np.ndarray,
    w0: np.ndarray,
    w_b: np.ndarray,
    lot_book: TaxLotBook | None,
) -> np.ndarray:
    """Pre-screen full universe to a high-signal candidate pool for exact MIP cardinality optimization."""
    pool_size = max(50, int(cfg.cardinality.mip_candidate_pool))
    n = risk_data.n_assets
    if n <= pool_size:
        return np.arange(n, dtype=int)

    selected: set[int] = set()
    idx_map = risk_data.ticker_to_idx

    # Always include locked, initial holdings, and lot tickers
    for t in cfg.constraints.locked_weights:
        tu = str(t).strip().upper()
        if tu in idx_map:
            selected.add(idx_map[tu])
    selected.update(np.where(np.abs(w0) > 1e-8)[0].tolist())
    if lot_book is not None and lot_book.has_lots:
        selected.update(lot_book.lots_df["ticker_idx"].astype(int).tolist())

    # Top benchmark names
    bm_quota = max(30, pool_size // 2)
    for i in np.argsort(-w_b)[:bm_quota]:
        if w_b[int(i)] > 1e-9:
            selected.add(int(i))

    # Top positive & negative alpha names
    if np.any(np.abs(alpha) > 1e-12):
        al_quota = max(30, pool_size // 3)
        for i in np.argsort(-alpha)[:al_quota]:
            selected.add(int(i))
        if cfg.constraints.book_type != BookType.LONG_ONLY:
            for i in np.argsort(alpha)[:al_quota]:
                selected.add(int(i))

    # Fill remainder with largest market cap liquid names
    if len(selected) < pool_size:
        mcap_order = np.argsort(-risk_data.market_cap_usd)
        for i in mcap_order:
            selected.add(int(i))
            if len(selected) >= pool_size:
                break

    # Cap at pool_size while preserving mandatory locked/initial holdings
    if len(selected) > pool_size:
        mandatory = set(np.where(np.abs(w0) > 1e-8)[0].tolist())
        for t in cfg.constraints.locked_weights:
            tu = str(t).strip().upper()
            if tu in idx_map:
                mandatory.add(idx_map[tu])
        extras = [i for i in selected if i not in mandatory]
        # Rank extras by benchmark weight + |alpha| + mcap rank
        score = w_b[extras] * 10.0 + np.abs(alpha[extras]) * 5.0
        keep_extra = [extras[k] for k in np.argsort(-score)[: max(0, pool_size - len(mandatory))]]
        selected = mandatory.union(keep_extra)

    return np.array(sorted(selected), dtype=int)


def _solve_mip_support(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    alpha: np.ndarray,
    w0: np.ndarray,
    w_b: np.ndarray,
    lot_book: TaxLotBook | None,
    custom_tc: np.ndarray | None,
    custom_borrow: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Solve candidate-pool MIP via SCIP (if installed) or HiGHS MILP to obtain exact binary support (z+, z-, y)."""
    n = risk_data.n_assets
    cand_idx = _select_candidate_pool(risk_data, cfg, alpha, w0, w_b, lot_book)
    n_c = len(cand_idx)
    c = cfg.constraints
    card = cfg.cardinality
    is_lo = c.book_type == BookType.LONG_ONLY

    tc_vec, _, borrow_vec, short_div_vec, _ = compute_cost_vectors(risk_data, cfg.costs, cfg.nav_usd, custom_tc, custom_borrow)
    dnb = lot_book.lookback_blocked_tickers if (cfg.tax.enabled and cfg.tax.enforce_wash_sale_30d and lot_book is not None) else None
    bounds = _build_asset_bounds(risk_data, cfg, w0, w_b, extra_do_not_buy=dnb)

    lb_c = bounds["lb"][cand_idx]
    ub_c = bounds["ub"][cand_idx]
    w0_c = w0[cand_idx]
    wb_c = w_b[cand_idx]
    al_c = alpha[cand_idx]
    tc_c = tc_vec[cand_idx]
    br_c = borrow_vec[cand_idx]

    w_pos = cp.Variable(n_c, nonneg=True)
    z_pos = cp.Variable(n_c, boolean=True)
    if is_lo:
        w_neg = None
        z_neg = None
        w = w_pos
    else:
        w_neg = cp.Variable(n_c, nonneg=True)
        z_neg = cp.Variable(n_c, boolean=True)
        w = w_pos - w_neg

    u_pos = cp.Variable(n_c, nonneg=True)
    u_neg = cp.Variable(n_c, nonneg=True)

    min_hold = float(card.min_holding_weight)
    min_trade = float(card.min_trade_weight)

    ub_pos = np.maximum(ub_c, 0.0)
    ub_neg = np.maximum(-lb_c, 0.0)

    cons: list[cp.Constraint] = [
        w - w0_c == u_pos - u_neg,
        w_pos <= cp.multiply(ub_pos, z_pos),
    ]
    if min_hold > 1e-9:
        cons.append(w_pos >= min_hold * z_pos)
    if np.any(lb_c > 0.0):
        cons.append(w_pos >= np.maximum(lb_c, 0.0))

    if not is_lo and w_neg is not None and z_neg is not None:
        cons.append(w_neg <= cp.multiply(ub_neg, z_neg))
        cons.append(z_pos + z_neg <= 1)
        if min_hold > 1e-9:
            cons.append(w_neg >= min_hold * z_neg)
        if np.any(ub_c < 0.0):
            cons.append(w_neg >= np.maximum(-ub_c, 0.0))

    # Cardinality caps
    if card.max_long_names is not None:
        cons.append(cp.sum(z_pos) <= int(card.max_long_names))
    if not is_lo and z_neg is not None and card.max_short_names is not None:
        cons.append(cp.sum(z_neg) <= int(card.max_short_names))
    if card.max_names is not None:
        if is_lo or z_neg is None:
            cons.append(cp.sum(z_pos) <= int(card.max_names))
        else:
            cons.append(cp.sum(z_pos) + cp.sum(z_neg) <= int(card.max_names))

    # Min trade threshold via binary traded indicator y_tr
    y_tr = None
    if min_trade > 1e-9:
        y_tr = cp.Variable(n_c, boolean=True)
        m_tr = np.maximum(ub_pos + ub_neg + np.abs(w0_c), min_trade)
        cons.append(u_pos + u_neg <= cp.multiply(m_tr, y_tr))
        cons.append(u_pos + u_neg >= min_trade * y_tr)

    # Restrictions
    if np.any(bounds["no_buy_mask"][cand_idx]):
        cons.append(u_pos[bounds["no_buy_mask"][cand_idx]] == 0.0)
    if np.any(bounds["no_sell_mask"][cand_idx]):
        cons.append(u_neg[bounds["no_sell_mask"][cand_idx]] == 0.0)
    if np.any(bounds["no_trade_mask"][cand_idx]):
        cons.append(u_pos[bounds["no_trade_mask"][cand_idx]] == 0.0)
        cons.append(u_neg[bounds["no_trade_mask"][cand_idx]] == 0.0)

    # Book constraints
    if is_lo:
        cons.append(cp.sum(w_pos) >= 1.0 - float(c.max_cash))
        cons.append(cp.sum(w_pos) <= 1.0 - float(c.min_cash))
    else:
        assert w_neg is not None
        cons.append(cp.sum(w) >= float(c.net_exposure_min))
        cons.append(cp.sum(w) <= float(c.net_exposure_max))
        if float(c.gross_exposure_max) > 0:
            cons.append(cp.sum(w_pos) + cp.sum(w_neg) <= float(c.gross_exposure_max))
        if float(c.max_short_exposure) >= 0:
            cons.append(cp.sum(w_neg) <= float(c.max_short_exposure))

    if c.max_turnover is not None:
        cons.append(0.5 * (cp.sum(u_pos) + cp.sum(u_neg)) <= float(c.max_turnover))

    # Beta bounds
    if c.beta_min is not None:
        cons.append(risk_data.raw_beta[cand_idx] @ w >= float(c.beta_min))
    if c.beta_max is not None:
        cons.append(risk_data.raw_beta[cand_idx] @ w <= float(c.beta_max))

    # Sector active/abs bounds (soft-safe slack if needed)
    sec_names, sec_mat = risk_data.sector_matrix()
    bm_sec = sec_mat @ w_b
    for s_i, s_name in enumerate(sec_names):
        rv = sec_mat[s_i, cand_idx]
        if s_name in c.sector_bounds and len(c.sector_bounds[s_name]) == 2:
            lo_s, hi_s = c.sector_bounds[s_name]
            if lo_s is not None:
                cons.append(rv @ w >= float(lo_s))
            if hi_s is not None:
                cons.append(rv @ w <= float(hi_s))
        act_b = c.sector_active_bounds.get(s_name)
        if act_b is None and c.default_sector_active_band is not None:
            b = abs(float(c.default_sector_active_band))
            act_b = [-b, b]
        if act_b is not None and len(act_b) == 2:
            lo_a, hi_a = act_b
            bv = float(bm_sec[s_i])
            if lo_a is not None:
                cons.append(rv @ w - bv >= float(lo_a))
            if hi_a is not None:
                cons.append(rv @ w - bv <= float(hi_a))

    # Objective: exact MIQP if SCIP is installed, else linearized L1 factor/specific risk MILP in HiGHS
    installed = set(cp.installed_solvers())
    use_scip = "SCIP" in installed
    B_c = risk_data.B[cand_idx]

    if use_scip:
        G_c = risk_data.G[:, cand_idx]
        f_act = cp.Variable(risk_data.L.shape[1])
        cons.append(f_act == G_c @ (w - wb_c))
        risk_pen = (
            max(float(cfg.objective.risk_aversion_active_factor), 0.5) * cp.sum_squares(f_act)
            + max(float(cfg.objective.risk_aversion_active_specific), 0.5) * cp.sum_squares(cp.multiply(risk_data.sqrt_D[cand_idx], w - wb_c))
        )
        mip_solver = "SCIP"
    else:
        f_dev = cp.Variable(risk_data.n_factors, nonneg=True)
        wa_abs = cp.Variable(n_c, nonneg=True)
        cons.extend([
            B_c.T @ (w - wb_c) <= f_dev,
            -(B_c.T @ (w - wb_c)) <= f_dev,
            w - wb_c <= wa_abs,
            -(w - wb_c) <= wa_abs,
        ])
        f_vols = np.sqrt(np.maximum(np.diag(risk_data.F), 0.0))
        lam_f = max(float(cfg.objective.risk_aversion_active_factor) + float(cfg.objective.risk_aversion_total_factor), 1.0)
        lam_s = max(float(cfg.objective.risk_aversion_active_specific) + float(cfg.objective.risk_aversion_total_specific), 1.0)
        risk_pen = 0.08 * lam_f * (f_vols @ f_dev) + 0.05 * lam_s * (risk_data.sqrt_D[cand_idx] @ wa_abs)
        mip_solver = "HIGHS" if "HIGHS" in installed else "SCIPY"

    obj = al_c @ w - risk_pen - float(cfg.costs.cost_aversion) * (tc_c @ (u_pos + u_neg))
    if not is_lo and w_neg is not None and cfg.costs.enable_borrow_cost:
        obj = obj - br_c @ w_neg

    prob = cp.Problem(cp.Maximize(obj), cons)
    solver_kwargs: dict[str, Any] = {}
    if mip_solver == "HIGHS":
        solver_kwargs = {"time_limit": 8.0, "mip_rel_gap": 0.01}
    prob.solve(solver=mip_solver, **solver_kwargs)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or z_pos.value is None:
        raise RuntimeError(f"MIP candidate-pool solve ({mip_solver}) returned status '{prob.status}'.")

    allowed_long = np.zeros(n, dtype=bool)
    allowed_short = np.zeros(n, dtype=bool)
    allowed_trade = np.ones(n, dtype=bool)

    zp = np.asarray(z_pos.value, dtype=np.float64) >= 0.5
    allowed_long[cand_idx[zp]] = True
    if not is_lo and z_neg is not None and z_neg.value is not None:
        zn = np.asarray(z_neg.value, dtype=np.float64) >= 0.5
        allowed_short[cand_idx[zn]] = True
    if y_tr is not None and y_tr.value is not None:
        yt = np.asarray(y_tr.value, dtype=np.float64) >= 0.5
        # Freeze untraded pool candidates
        allowed_trade[cand_idx[~yt]] = False
        # Non-pool assets remain untraded
        non_pool = np.ones(n, dtype=bool)
        non_pool[cand_idx] = False
        allowed_trade[non_pool] = False

    return allowed_long, allowed_short, allowed_trade, mip_solver


def solve_with_cardinality(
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
    warm_start: bool = False,
) -> RawSolveOutput:
    """Top-level solver dispatcher supporting Continuous, Two-Stage Convex Polish, and MIP Candidate-Pool modes."""
    if not _needs_cardinality_enforcement(cfg):
        return solve_core_optimization(
            risk_data, cfg, alpha, w0, w_b,
            lot_book=lot_book, custom_tc=custom_tc, custom_borrow=custom_borrow,
            extra_locate_caps=extra_locate_caps, extra_recalled=extra_recalled, warm_start=warm_start,
        )

    card = cfg.cardinality
    n = risk_data.n_assets
    is_lo = cfg.constraints.book_type == BookType.LONG_ONLY
    idx_map = risk_data.ticker_to_idx

    # Mode B: Exact MIP Candidate-Pool -> CLARABEL Continuous Polish
    if card.mode == CardinalityMode.MIP_CANDIDATE_POOL:
        try:
            al_long, al_short, al_trade, mip_solver = _solve_mip_support(
                risk_data, cfg, alpha, w0, w_b, lot_book, custom_tc, custom_borrow
            )
            polish_cfg = copy.deepcopy(cfg)
            min_h = float(card.min_holding_weight)
            if min_h > 1e-9:
                for i in np.where(al_long)[0]:
                    t = risk_data.tickers[int(i)]
                    if t not in polish_cfg.constraints.locked_weights:
                        cur = polish_cfg.constraints.asset_bounds.get(t, [0.0, polish_cfg.constraints.max_weight])
                        polish_cfg.constraints.asset_bounds[t] = [max(float(cur[0]), min_h), float(cur[1])]
                if not is_lo:
                    for i in np.where(al_short)[0]:
                        t = risk_data.tickers[int(i)]
                        if t not in polish_cfg.constraints.locked_weights:
                            cur = polish_cfg.constraints.asset_bounds.get(t, [-polish_cfg.constraints.max_short_weight, 0.0])
                            polish_cfg.constraints.asset_bounds[t] = [float(cur[0]), min(float(cur[1]), -min_h)]

            res = solve_core_optimization(
                risk_data, polish_cfg, alpha, w0, w_b,
                lot_book=lot_book, custom_tc=custom_tc, custom_borrow=custom_borrow,
                extra_locate_caps=extra_locate_caps, extra_recalled=extra_recalled,
                allowed_long_mask=al_long,
                allowed_short_mask=al_short if not is_lo else None,
                allowed_trade_mask=al_trade,
                warm_start=warm_start,
            )
            res.solver_used = f"{mip_solver} MIP + {res.solver_used} Polish"
            return res
        except Exception as exc:
            fallback_msg = f"MIP Candidate-Pool failed ({exc}); fell back to Two-Stage Convex Polish."
    else:
        fallback_msg = None

    # Mode A: Two-Stage Convex + Reweighted-L1 Sparsity + Per-Book Support Polish
    stage1 = solve_core_optimization(
        risk_data, cfg, alpha, w0, w_b,
        lot_book=lot_book, custom_tc=custom_tc, custom_borrow=custom_borrow,
        extra_locate_caps=extra_locate_caps, extra_recalled=extra_recalled, warm_start=warm_start,
    )
    w_curr = stage1.w.copy()

    # Optional iterative reweighted-L1 sparsity applied strictly to the side(s) exceeding their cap.
    # Crucially, never penalize the short book when short count <= max_short_names (otherwise an L1
    # penalty on unconstrained w_neg can collapse legitimate short extensions to zero).
    long_excess = card.max_long_names is not None and int(np.sum(w_curr > 1e-6)) > int(card.max_long_names)
    short_excess = (not is_lo) and card.max_short_names is not None and int(np.sum(w_curr < -1e-6)) > int(card.max_short_names)
    total_excess = card.max_names is not None and int(np.sum(np.abs(w_curr) > 1e-6)) > int(card.max_names)
    if long_excess or short_excess or total_excess:
        n_iters = max(0, min(int(card.reweighted_l1_iters), 2))
        eps = max(float(card.min_holding_weight), 0.002)
        base_scale = 2e-5
        for _ in range(n_iters):
            l1_long = None
            l1_short = None
            if long_excess or total_excess:
                l1_long = base_scale / (np.maximum(w_curr, 0.0) + eps)
                if card.max_long_names is not None and int(card.max_long_names) > 0:
                    pos_idx = np.where(w_curr > 1e-7)[0]
                    if len(pos_idx) > int(card.max_long_names):
                        top_l = pos_idx[np.argsort(-w_curr[pos_idx])[: int(card.max_long_names)]]
                        l1_long[top_l] = 0.0
            if (not is_lo) and (short_excess or total_excess):
                l1_short = base_scale / (np.maximum(-w_curr, 0.0) + eps)
                if card.max_short_names is not None and int(card.max_short_names) > 0:
                    neg_idx = np.where(w_curr < -1e-7)[0]
                    if len(neg_idx) > int(card.max_short_names):
                        top_s = neg_idx[np.argsort(w_curr[neg_idx])[: int(card.max_short_names)]]
                        l1_short[top_s] = 0.0
            stage_rw = solve_core_optimization(
                risk_data, cfg, alpha, w0, w_b,
                lot_book=lot_book, custom_tc=custom_tc, custom_borrow=custom_borrow,
                extra_locate_caps=extra_locate_caps, extra_recalled=extra_recalled,
                l1_sparsity_weights=(l1_long, l1_short), warm_start=warm_start,
            )
            w_curr = stage_rw.w.copy()

    locked_idx = {idx_map[str(t).strip().upper()] for t in cfg.constraints.locked_weights if str(t).strip().upper() in idx_map}
    no_trade_idx = {idx_map[str(t).strip().upper()] for t in cfg.constraints.no_trade if str(t).strip().upper() in idx_map}
    mandatory_long = {i for i in locked_idx if cfg.constraints.locked_weights.get(risk_data.tickers[i], 0.0) > 1e-9} | {i for i in no_trade_idx if w0[i] > 1e-9}
    mandatory_short = {i for i in locked_idx if cfg.constraints.locked_weights.get(risk_data.tickers[i], 0.0) < -1e-9} | {i for i in no_trade_idx if w0[i] < -1e-9}

    min_hold = float(card.min_holding_weight)
    min_trade = float(card.min_trade_weight)

    long_candidates = np.where(w_curr > 1e-7)[0]
    short_candidates = np.where(w_curr < -1e-7)[0] if not is_lo else np.array([], dtype=int)

    max_w_single = max(float(cfg.constraints.max_weight), 1e-4)
    min_needed_long = int(np.ceil((1.0 - float(cfg.constraints.max_cash)) / max_w_single)) if is_lo else 1

    long_order = sorted(
        long_candidates.tolist(),
        key=lambda i: (i in mandatory_long, w_curr[i], alpha[i], w_b[i]),
        reverse=True,
    )
    short_order = sorted(
        short_candidates.tolist(),
        key=lambda i: (i in mandatory_short, -w_curr[i], -alpha[i]),
        reverse=True,
    )

    if min_hold > 1e-9:
        kept_long = [i for i in long_order if (i in mandatory_long) or (w_curr[i] >= 0.5 * min_hold)]
        if len(kept_long) < min_needed_long:
            kept_long = long_order[: max(min_needed_long, len(kept_long))]
        kept_short = [i for i in short_order if (i in mandatory_short) or (-w_curr[i] >= 0.5 * min_hold)]
        # If an extension floor is active, ensure Stage 2 retains enough top short candidates to meet min_short_exposure
        eff_min_sh = float(cfg.constraints.min_short_exposure)
        max_sw = max(float(cfg.constraints.max_short_weight), 1e-4)
        min_needed_short = int(np.ceil(eff_min_sh / max_sw)) + 5 if (not is_lo and eff_min_sh > 1e-6) else 0
        if min_needed_short > 0 and len(kept_short) < min_needed_short:
            kept_short = short_order[: max(min_needed_short, len(kept_short))]
    else:
        kept_long = long_order
        kept_short = short_order

    if card.max_long_names is not None:
        kept_long = kept_long[: max(int(card.max_long_names), len(mandatory_long))]
    if card.max_short_names is not None:
        if int(card.max_short_names) <= 0:
            kept_short = list(mandatory_short)
        else:
            kept_short = kept_short[: max(int(card.max_short_names), len(mandatory_short))]
    if card.max_names is not None:
        cap_total = int(card.max_names)
        if is_lo:
            kept_long = kept_long[: max(cap_total, len(mandatory_long))]
        else:
            combined = [("L", i, abs(w_curr[i])) for i in kept_long] + [("S", i, abs(w_curr[i])) for i in kept_short]
            combined.sort(key=lambda x: ((x[1] in mandatory_long or x[1] in mandatory_short), x[2]), reverse=True)
            chosen = combined[: max(cap_total, len(mandatory_long) + len(mandatory_short))]
            kept_long = [x[1] for x in chosen if x[0] == "L"]
            kept_short = [x[1] for x in chosen if x[0] == "S"]

    allowed_long = np.zeros(n, dtype=bool)
    allowed_short = np.zeros(n, dtype=bool)
    allowed_long[kept_long] = True
    if not is_lo and kept_short:
        allowed_short[kept_short] = True

    allowed_trade = np.ones(n, dtype=bool)
    if min_trade > 1e-9:
        dw = np.abs(w_curr - w0)
        tiny_trade = (dw > 1e-9) & (dw < min_trade)
        pruned = ((w0 > 1e-9) & ~allowed_long) | ((w0 < -1e-9) & ~allowed_short)
        freeze = tiny_trade & ~pruned
        allowed_trade[freeze] = False
        allowed_long[freeze & (w0 > 1e-9)] = True
        if not is_lo:
            allowed_short[freeze & (w0 < -1e-9)] = True

    polish_cfg = copy.deepcopy(cfg)
    if min_hold > 1e-9:
        if len(kept_long) * min_hold <= (1.0 - float(cfg.constraints.min_cash) if is_lo else float(cfg.constraints.gross_exposure_max)) - 1e-6:
            for i in kept_long:
                t = risk_data.tickers[int(i)]
                if t not in polish_cfg.constraints.locked_weights and allowed_trade[int(i)]:
                    cur = polish_cfg.constraints.asset_bounds.get(t, [0.0, polish_cfg.constraints.max_weight])
                    polish_cfg.constraints.asset_bounds[t] = [max(float(cur[0]), min_hold), float(cur[1])]
        if not is_lo and kept_short and len(kept_short) * min_hold <= float(cfg.constraints.max_short_exposure) - 1e-6:
            for i in kept_short:
                t = risk_data.tickers[int(i)]
                if t not in polish_cfg.constraints.locked_weights and allowed_trade[int(i)]:
                    cur = polish_cfg.constraints.asset_bounds.get(t, [-polish_cfg.constraints.max_short_weight, 0.0])
                    polish_cfg.constraints.asset_bounds[t] = [float(cur[0]), min(float(cur[1]), -min_hold)]

    stage2 = solve_core_optimization(
        risk_data, polish_cfg, alpha, w0, w_b,
        lot_book=lot_book, custom_tc=custom_tc, custom_borrow=custom_borrow,
        extra_locate_caps=extra_locate_caps, extra_recalled=extra_recalled,
        allowed_long_mask=allowed_long,
        allowed_short_mask=allowed_short if not is_lo else None,
        allowed_trade_mask=allowed_trade,
        warm_start=warm_start,
    )
    stage2.solver_used = f"{stage2.solver_used} (2-Stage Polish)"
    if fallback_msg:
        stage2.warnings.append(fallback_msg)
    return stage2
