"""Post-trade analytics, native Euler risk attribution, Transfer Coefficient, Implied Alpha, and orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .alpha_engine import build_alpha_vector
from .cardinality import solve_with_cardinality
from .config import BenchmarkType, BookType, OptimizationConfig
from .data_loader import (
    RiskModelData,
    build_proxy_benchmark,
)
from .risk_attribution import decompose_risk_data
from .solver import RawSolveOutput
from .tax_engine import TaxLotBook, prepare_tax_lot_book


@dataclass
class OptimizationResult:
    """Complete institutional optimization result, verified against us_risk_model."""

    run_id: str
    timestamp_utc: str
    config: OptimizationConfig
    risk_model_run_id: str
    as_of_date: str
    status: str
    solver_used: str
    solve_time_sec: float
    used_elastic_relaxation: bool
    wash_sale_passes: int
    warnings: list[str]
    summary_table: pd.DataFrame
    kpis: dict[str, Any]
    reconciliation: dict[str, float]
    weights_df: pd.DataFrame
    trades_df: pd.DataFrame
    factor_attribution_total: pd.DataFrame
    factor_attribution_active: pd.DataFrame
    group_attribution_total: pd.DataFrame
    group_attribution_active: pd.DataFrame
    sector_exposures: pd.DataFrame
    style_exposures: pd.DataFrame
    constraints_report: pd.DataFrame
    tax_audit: dict[str, Any]
    diagnostics: dict[str, Any]
    w_opt: np.ndarray = field(repr=False)
    w_init: np.ndarray = field(repr=False)
    w_bm: np.ndarray = field(repr=False)
    alpha: np.ndarray = field(repr=False)


def compute_transfer_coefficient(
    risk_data: RiskModelData,
    alpha: np.ndarray,
    w_ref: np.ndarray,
    budget_neutral: bool = True,
) -> float:
    """Compute exact Grinold-Kahn / Clarke-de Silva-Thorley Transfer Coefficient without forming dense Sigma.

    TC = (alpha_eff^T w_ref) / (sqrt(alpha_eff^T Sigma^{-1} alpha_eff) * sqrt(w_ref^T Sigma w_ref))
    """
    if not np.any(np.abs(alpha) > 1e-12) or not np.any(np.abs(w_ref) > 1e-12):
        return float("nan")

    sig_inv_a = risk_data.sigma_inv_times(alpha)
    if budget_neutral:
        ones = np.ones(risk_data.n_assets, dtype=np.float64)
        sig_inv_1 = risk_data.sigma_inv_times(ones)
        denom_1 = float(ones @ sig_inv_1)
        mu = float(ones @ sig_inv_a) / denom_1 if denom_1 > 1e-12 else 0.0
        a_eff = alpha - mu * ones
        sig_inv_aeff = sig_inv_a - mu * sig_inv_1
    else:
        a_eff = alpha
        sig_inv_aeff = sig_inv_a

    a_norm_sq = float(a_eff @ sig_inv_aeff)
    w_var, _, _ = risk_data.portfolio_variance(w_ref)
    if a_norm_sq <= 1e-15 or w_var <= 1e-15:
        return float("nan")

    tc = float(a_eff @ w_ref) / (np.sqrt(a_norm_sq) * np.sqrt(w_var))
    return float(np.clip(tc, -1.0, 1.0))


def compute_implied_alpha(
    risk_data: RiskModelData,
    w_ref: np.ndarray,
    input_alpha: np.ndarray,
) -> np.ndarray:
    """Compute implied alpha proportional to Sigma @ w_ref, scaled to match annualized return magnitude."""
    raw_grad = risk_data.sigma_times(w_ref)
    w_var = float(w_ref @ raw_grad)
    if w_var <= 1e-15:
        return np.zeros_like(raw_grad)
    if np.any(np.abs(input_alpha) > 1e-12):
        port_alpha = float(input_alpha @ w_ref)
        if abs(port_alpha) > 1e-12:
            return (port_alpha / w_var) * raw_grad
    # Fallback: scale as MCTR * 0.5 (assuming IR=0.5)
    return 0.5 * raw_grad / np.sqrt(w_var)


def _active_share(w: np.ndarray, w_b: np.ndarray) -> float:
    if not np.any(np.abs(w_b) > 1e-12):
        return float("nan")
    return 0.5 * float(np.sum(np.abs(w - w_b)))


def _safe_decompose(
    risk_data: RiskModelData,
    w: np.ndarray,
    w_b: np.ndarray | None,
    nav_usd: float,
    adv_participation: float,
) -> dict[str, Any] | None:
    _ = (nav_usd, adv_participation)
    return decompose_risk_data(risk_data=risk_data, w=w, w_b=w_b)


def _portfolio_stats(
    risk_data: RiskModelData,
    w: np.ndarray,
    w_b: np.ndarray,
    alpha: np.ndarray,
    borrow_vec: np.ndarray,
    short_div_vec: np.ndarray,
    debit_rate: float,
    rebate_rate: float,
    nav_usd: float,
    adv_participation: float,
    rf: float = 0.0,
) -> dict[str, float]:
    has_bm = bool(np.any(np.abs(w_b) > 1e-12))
    tot_var, f_var, s_var = risk_data.portfolio_variance(w)
    tot_vol = float(np.sqrt(max(tot_var, 0.0)))
    f_pct = 100.0 * f_var / tot_var if tot_var > 1e-15 else 0.0
    s_pct = 100.0 * s_var / tot_var if tot_var > 1e-15 else 0.0

    if has_bm:
        wa = w - w_b
        act_var, af_var, as_var = risk_data.portfolio_variance(wa)
        act_te = float(np.sqrt(max(act_var, 0.0)))
        act_f_pct = 100.0 * af_var / act_var if act_var > 1e-15 else 0.0
        act_s_pct = 100.0 * as_var / act_var if act_var > 1e-15 else 0.0
        exp_active_alpha = float(alpha @ wa)
    else:
        act_te = float("nan")
        act_f_pct = float("nan")
        act_s_pct = float("nan")
        exp_active_alpha = float("nan")

    exp_alpha = float(alpha @ w)
    w_pos = np.maximum(w, 0.0)
    w_neg = np.maximum(-w, 0.0)
    long_exp = float(np.sum(w_pos))
    short_exp = float(np.sum(w_neg))
    gross_exp = long_exp + short_exp
    net_exp = long_exp - short_exp
    beta_net = float(risk_data.raw_beta @ w)

    # Financing (Debit Paid vs Rebate Earned), separate Borrow Paid, and Short Dividends Owed
    financing_debit = float(debit_rate * max(long_exp - 1.0, 0.0))
    financing_rebate = float(rebate_rate * short_exp)
    borrow_cost = float(borrow_vec @ w_neg)
    short_div_cost = float(short_div_vec @ w_neg)
    net_financing_cost = financing_debit - financing_rebate + borrow_cost + short_div_cost

    # Liquidity & crowding
    adv = risk_data.adv_usd_21d
    held = np.abs(w) > 1e-7
    dtl = np.where(held & (adv > 0), np.abs(w) * nav_usd / (adv * max(adv_participation, 1e-9)), 0.0)
    max_dtl = float(np.max(dtl)) if np.any(held) else 0.0

    short_mask = w_neg > 1e-7
    if short_exp > 1e-9 and np.any(short_mask):
        is_cr = risk_data.is_crowded_short
        crowded_short_pct = float(100.0 * np.sum(w_neg[short_mask & is_cr]) / short_exp)
        dtc = risk_data.days_to_cover
        valid_dtc = short_mask & np.isfinite(dtc)
        w_short_dtc = float(np.dot(w_neg[valid_dtc], dtc[valid_dtc]) / np.sum(w_neg[valid_dtc])) if np.any(valid_dtc) else float("nan")
    else:
        crowded_short_pct = 0.0
        w_short_dtc = float("nan")

    ex_ante_ir = exp_active_alpha / act_te if (has_bm and np.isfinite(act_te) and act_te > 1e-9) else float("nan")
    ex_ante_sharpe = (exp_alpha - rf - net_financing_cost) / tot_vol if tot_vol > 1e-9 else float("nan")

    return {
        "total_vol": tot_vol,
        "active_te": act_te,
        "factor_risk_pct": f_pct,
        "specific_risk_pct": s_pct,
        "active_factor_risk_pct": act_f_pct,
        "active_specific_risk_pct": act_s_pct,
        "expected_alpha": exp_alpha,
        "expected_active_alpha": exp_active_alpha,
        "financing_debit": financing_debit,
        "financing_rebate": financing_rebate,
        "borrow_cost": borrow_cost,
        "short_div_cost": short_div_cost,
        "net_financing_cost": net_financing_cost,
        "ex_ante_ir": ex_ante_ir,
        "ex_ante_sharpe": ex_ante_sharpe,
        "active_share": _active_share(w, w_b),
        "long_exposure": long_exp,
        "short_exposure": -short_exp,
        "gross_exposure": gross_exp,
        "net_exposure": net_exp,
        "beta_adjusted_net": beta_net,
        "n_long": float(np.sum(w_pos > 1e-6)),
        "n_short": float(np.sum(w_neg > 1e-6)),
        "n_positions": float(np.sum(np.abs(w) > 1e-6)),
        "max_days_to_liquidate": max_dtl,
        "crowded_short_pct": crowded_short_pct,
        "weighted_short_dtc": w_short_dtc,
    }


def _classify_trade_side(w_init: float, w_opt: float, tol: float = 1e-8) -> str:
    dw = w_opt - w_init
    if abs(dw) <= tol:
        return "HOLD"
    if dw > 0:
        return "COVER" if w_init < -tol and w_opt <= tol else "BUY"
    return "SHORT" if w_opt < -tol and w_init >= -tol else "SELL"


def build_optimization_result(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    raw: RawSolveOutput,
    alpha: np.ndarray,
    alpha_info: dict[str, Any],
    w0: np.ndarray,
    w_b: np.ndarray,
    input_sha256: dict[str, str],
    is_synthetic_lots: bool = False,
) -> OptimizationResult:
    """Package raw solver outputs into institutional analytics, blotter, attribution, and verification checks."""
    now = datetime.now(timezone.utc)
    run_id = f"opt_{cfg.name}_{now.strftime('%Y-%m-%d_%H%M%S')}".replace(" ", "_").lower()
    nav = float(cfg.nav_usd)
    adv_p = float(cfg.constraints.adv_participation)
    has_bm = bool(np.any(np.abs(w_b) > 1e-12))

    w_opt = raw.w
    st_init = _portfolio_stats(
        risk_data, w0, w_b, alpha, raw.borrow_rate_vec, raw.short_div_vec, raw.debit_rate, raw.rebate_rate,
        nav, adv_p, cfg.objective.risk_free_rate,
    )
    st_opt = _portfolio_stats(
        risk_data, w_opt, w_b, alpha, raw.borrow_rate_vec, raw.short_div_vec, raw.debit_rate, raw.rebate_rate,
        nav, adv_p, cfg.objective.risk_free_rate,
    )
    st_bm = (
        _portfolio_stats(
            risk_data, w_b, w_b, alpha, raw.borrow_rate_vec, raw.short_div_vec, raw.debit_rate, raw.rebate_rate,
            nav, adv_p, cfg.objective.risk_free_rate,
        )
        if has_bm
        else None
    )

    # Trade costs, separate financing lines, short dividends, and one-time rebalance tax value (C2)
    trade_abs = raw.u_pos + raw.u_neg
    turnover_1way = 0.5 * float(np.sum(trade_abs))
    lin_tc_frac = float(raw.linear_tc_vec @ trade_abs)
    mi_frac = float(raw.market_impact_coeff @ np.power(trade_abs, 1.5)) if np.any(raw.market_impact_coeff > 0) else 0.0
    fin_debit_frac = st_opt["financing_debit"]
    fin_rebate_frac = st_opt["financing_rebate"]
    borrow_frac = st_opt["borrow_cost"]
    short_div_frac = st_opt["short_div_cost"]
    net_fin_frac = st_opt["net_financing_cost"]
    tax_rebal_frac = float(raw.tax_audit.get("net_tax_alpha_usd", 0.0)) / max(nav, 1e-12)
    # C2: Net Expected Return is strictly annual pre-tax alpha minus costs (never adds one-time rebalance tax value)
    net_exp_return = st_opt["expected_alpha"] - lin_tc_frac - mi_frac - net_fin_frac

    # Exact Euler risk attribution & reconciliation via us_risk_model
    decomp_opt = _safe_decompose(risk_data, w_opt, w_b if has_bm else None, nav, adv_p)
    decomp_init = _safe_decompose(risk_data, w0, w_b if has_bm else None, nav, adv_p)

    recon: dict[str, float] = {
        "total_vol_solver": st_opt["total_vol"],
        "total_vol_risk_model": float(decomp_opt["total"]["total_vol"]) if decomp_opt else st_opt["total_vol"],
        "total_vol_abs_diff": abs(st_opt["total_vol"] - float(decomp_opt["total"]["total_vol"])) if decomp_opt else 0.0,
    }
    if has_bm and decomp_opt and decomp_opt["active"] is not None:
        rm_te = float(decomp_opt["active"]["total_vol"])
        recon["active_te_solver"] = st_opt["active_te"]
        recon["active_te_risk_model"] = rm_te
        recon["active_te_abs_diff"] = abs(st_opt["active_te"] - rm_te)
    else:
        recon["active_te_solver"] = float("nan")
        recon["active_te_risk_model"] = float("nan")
        recon["active_te_abs_diff"] = 0.0

    # Group & Factor Attribution Tables (Initial vs Optimal)
    def _merge_group_attr(key: str) -> pd.DataFrame:
        comps = ["Market", "Industry", "Style", "Specific"]
        opt_g = decomp_opt[key]["group_attribution"] if (decomp_opt and decomp_opt.get(key)) else None
        ini_g = decomp_init[key]["group_attribution"] if (decomp_init and decomp_init.get(key)) else None
        rows = []
        for comp in comps:
            iv = float(ini_g.loc[ini_g["component"] == comp, "vol_contrib"].iloc[0]) if ini_g is not None else 0.0
            ip = float(ini_g.loc[ini_g["component"] == comp, "pct_of_total_risk"].iloc[0]) if ini_g is not None else 0.0
            ov = float(opt_g.loc[opt_g["component"] == comp, "vol_contrib"].iloc[0]) if opt_g is not None else 0.0
            op = float(opt_g.loc[opt_g["component"] == comp, "pct_of_total_risk"].iloc[0]) if opt_g is not None else 0.0
            rows.append(
                {
                    "component": comp,
                    "initial_vol_contrib": iv,
                    "initial_pct": ip,
                    "optimal_vol_contrib": ov,
                    "optimal_pct": op,
                    "delta_pct": op - ip,
                }
            )
        return pd.DataFrame(rows)

    def _merge_factor_attr(key: str) -> pd.DataFrame:
        opt_f = decomp_opt[key]["factor_attribution"] if (decomp_opt and decomp_opt.get(key)) else None
        ini_f = decomp_init[key]["factor_attribution"] if (decomp_init and decomp_init.get(key)) else None
        if opt_f is None:
            return pd.DataFrame(columns=["factor", "group", "initial_exposure", "optimal_exposure", "initial_risk_pct", "optimal_risk_pct"])
        out = opt_f[["factor", "group", "exposure", "long_exposure", "short_exposure", "risk_contrib_vol", "risk_contrib_pct"]].rename(
            columns={
                "exposure": "optimal_exposure",
                "risk_contrib_vol": "optimal_risk_vol",
                "risk_contrib_pct": "optimal_risk_pct",
            }
        )
        if ini_f is not None:
            ini_sub = ini_f[["factor", "exposure", "risk_contrib_vol", "risk_contrib_pct"]].rename(
                columns={
                    "exposure": "initial_exposure",
                    "risk_contrib_vol": "initial_risk_vol",
                    "risk_contrib_pct": "initial_risk_pct",
                }
            )
            out = out.merge(ini_sub, on="factor", how="left")
        else:
            out["initial_exposure"] = 0.0
            out["initial_risk_vol"] = 0.0
            out["initial_risk_pct"] = 0.0
        return out

    grp_tot = _merge_group_attr("total")
    grp_act = _merge_group_attr("active") if has_bm else pd.DataFrame()
    fac_tot = _merge_factor_attr("total")
    fac_act = _merge_factor_attr("active") if has_bm else pd.DataFrame()

    # Sector & Style Exposure Comparison Tables
    sec_names, sec_mat = risk_data.sector_matrix()
    sec_init = sec_mat @ w0
    sec_opt = sec_mat @ w_opt
    sec_bm = sec_mat @ w_b
    sector_df = pd.DataFrame(
        {
            "sector": sec_names,
            "initial": sec_init,
            "optimal": sec_opt,
            "benchmark": sec_bm,
            "active_initial": sec_init - sec_bm,
            "active_optimal": sec_opt - sec_bm,
        }
    )

    f_idx = {f: i for i, f in enumerate(risk_data.factors)}
    sty_rows = []
    x_init = risk_data.B.T @ w0
    x_opt = risk_data.B.T @ w_opt
    x_bm = risk_data.B.T @ w_b
    for sf in risk_data.style_factors:
        k = f_idx[sf]
        sty_rows.append(
            {
                "factor": sf,
                "initial": float(x_init[k]),
                "optimal": float(x_opt[k]),
                "benchmark": float(x_bm[k]),
                "active_initial": float(x_init[k] - x_bm[k]),
                "active_optimal": float(x_opt[k] - x_bm[k]),
            }
        )
    style_df = pd.DataFrame(sty_rows)

    # Transfer Coefficient & Implied Alpha
    w_ref = (w_opt - w_b) if has_bm else w_opt
    budget_neutral = has_bm or (cfg.constraints.book_type == BookType.LONG_ONLY)
    tc_val = compute_transfer_coefficient(risk_data, alpha, w_ref, budget_neutral=budget_neutral)
    impl_alpha = compute_implied_alpha(risk_data, w_ref, alpha)
    held_or_active = (np.abs(w_opt) > 1e-6) | (np.abs(w_ref) > 1e-6)
    if np.sum(held_or_active) >= 3 and np.std(alpha[held_or_active]) > 1e-12 and np.std(impl_alpha[held_or_active]) > 1e-12:
        alpha_impl_corr = float(np.corrcoef(alpha[held_or_active], impl_alpha[held_or_active])[0, 1])
    else:
        alpha_impl_corr = float("nan")

    # Per-Asset MCTR / CTR
    tot_vol = st_opt["total_vol"]
    mctr_tot = risk_data.sigma_times(w_opt) / tot_vol if tot_vol > 1e-12 else np.zeros(risk_data.n_assets)
    ctr_tot = w_opt * mctr_tot
    pct_tot = np.where(tot_vol > 1e-12, 100.0 * ctr_tot / tot_vol, 0.0)

    if has_bm and np.isfinite(st_opt["active_te"]) and st_opt["active_te"] > 1e-12:
        wa = w_opt - w_b
        mctr_act = risk_data.sigma_times(wa) / st_opt["active_te"]
        ctr_act = wa * mctr_act
    else:
        mctr_act = np.zeros(risk_data.n_assets)
        ctr_act = np.zeros(risk_data.n_assets)

    # Holdings Table (include any ticker held initially, optimally, or in benchmark)
    adv = risk_data.adv_usd_21d
    px = risk_data.last_close
    names = risk_data.metadata["name"].fillna("").astype(str).to_numpy() if "name" in risk_data.metadata.columns else np.array(risk_data.tickers)
    mask_keep = (np.abs(w_opt) > 1e-7) | (np.abs(w0) > 1e-7) | (np.abs(w_b) > 1e-7)
    keep_i = np.where(mask_keep)[0]

    weights_df = pd.DataFrame(
        {
            "ticker": [risk_data.tickers[i] for i in keep_i],
            "name": names[keep_i],
            "gics_sector": risk_data.gics_sector[keep_i],
            "initial_weight": w0[keep_i],
            "optimal_weight": w_opt[keep_i],
            "benchmark_weight": w_b[keep_i],
            "active_weight": w_opt[keep_i] - w_b[keep_i],
            "trade_weight": w_opt[keep_i] - w0[keep_i],
            "notional_usd": w_opt[keep_i] * nav,
            "last_close": px[keep_i],
            "alpha": alpha[keep_i],
            "implied_alpha": impl_alpha[keep_i],
            "mctr_total": mctr_tot[keep_i],
            "ctr_total": ctr_tot[keep_i],
            "pct_total_risk": pct_tot[keep_i],
            "mctr_active": mctr_act[keep_i],
            "ctr_active": ctr_act[keep_i],
            "adv_usd_21d": adv[keep_i],
            "days_to_liquidate": np.where(adv[keep_i] > 0, np.abs(w_opt[keep_i]) * nav / (adv[keep_i] * max(adv_p, 1e-9)), np.nan),
            "days_to_cover": risk_data.days_to_cover[keep_i],
            "crowding_tier": risk_data.crowding_tier[keep_i],
            "wash_sale_group_id": risk_data.wash_sale_group_id[keep_i],
        }
    ).sort_values("optimal_weight", ascending=False).reset_index(drop=True)

    # Realized gain/loss per ticker from tax lots (if any)
    realized_by_ticker: dict[str, float] = {}
    lot_trades_df = raw.tax_audit.get("tax_lots_trades", pd.DataFrame())
    if isinstance(lot_trades_df, pd.DataFrame) and not lot_trades_df.empty:
        realized_by_ticker = lot_trades_df.groupby("ticker")["realized_gain_usd"].sum().to_dict()

    # Execution-Ready Trade Blotter
    traded_i = np.where(np.abs(w_opt - w0) > 1e-7)[0]
    trade_rows: list[dict[str, Any]] = []
    for i in traded_i:
        t = risk_data.tickers[int(i)]
        dw = float(w_opt[i] - w0[i])
        abs_dw = abs(dw)
        notional = dw * nav
        price = float(px[i])
        shares = notional / max(price, 1e-9)
        adv_i = float(adv[i])
        pct_adv = 100.0 * abs(notional) / adv_i if adv_i > 0 else np.nan
        ltc_frac = float(raw.linear_tc_vec[i]) * abs_dw
        mi_i_frac = float(raw.market_impact_coeff[i]) * (abs_dw ** 1.5) if raw.market_impact_coeff[i] > 0 else 0.0
        ltc_bps = 10_000.0 * ltc_frac / abs_dw if abs_dw > 1e-12 else 0.0
        mi_bps = 10_000.0 * mi_i_frac / abs_dw if abs_dw > 1e-12 else 0.0
        trade_rows.append(
            {
                "ticker": t,
                "name": str(names[i]),
                "gics_sector": str(risk_data.gics_sector[i]),
                "side": _classify_trade_side(float(w0[i]), float(w_opt[i])),
                "initial_weight": float(w0[i]),
                "optimal_weight": float(w_opt[i]),
                "weight_delta": dw,
                "notional_usd": notional,
                "last_close": price,
                "est_shares": shares,
                "adv_usd_21d": adv_i,
                "pct_adv_21d": pct_adv,
                "linear_tc_bps": ltc_bps,
                "linear_tc_usd": ltc_frac * nav,
                "market_impact_bps": mi_bps,
                "market_impact_usd": mi_i_frac * nav,
                "total_cost_bps": ltc_bps + mi_bps,
                "total_cost_usd": (ltc_frac + mi_i_frac) * nav,
                "realized_gain_usd": float(realized_by_ticker.get(t, 0.0)),
                "crowding_tier": str(risk_data.crowding_tier[i]),
                "wash_sale_group_id": str(risk_data.wash_sale_group_id[i]),
            }
        )
    trades_df = pd.DataFrame(trade_rows)
    if not trades_df.empty:
        trades_df = trades_df.reindex(trades_df["notional_usd"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    # Before / After / Benchmark Summary Table
    def _bm(key: str) -> float:
        return st_bm[key] if st_bm is not None and key in st_bm else float("nan")

    tax_row_label = (
        "Tax Value of This Rebalance (One-Time, bps of NAV) [SYNTHETIC DEMO LOTS]"
        if is_synthetic_lots
        else "Tax Value of This Rebalance (One-Time, bps of NAV)"
    )
    summary_rows = [
        ("Total Volatility (Ann %)", st_init["total_vol"] * 100, st_opt["total_vol"] * 100, _bm("total_vol") * 100),
        ("Active Tracking Error (Ann %)", st_init["active_te"] * 100, st_opt["active_te"] * 100, 0.0 if has_bm else np.nan),
        ("Factor Risk Share (%)", st_init["factor_risk_pct"], st_opt["factor_risk_pct"], _bm("factor_risk_pct")),
        ("Specific Risk Share (%)", st_init["specific_risk_pct"], st_opt["specific_risk_pct"], _bm("specific_risk_pct")),
        ("Expected Alpha (Ann %)", st_init["expected_alpha"] * 100, st_opt["expected_alpha"] * 100, _bm("expected_alpha") * 100),
        ("Expected Active Alpha (Ann %)", st_init["expected_active_alpha"] * 100, st_opt["expected_active_alpha"] * 100, 0.0 if has_bm else np.nan),
        ("Linear TC (bps)", 0.0, lin_tc_frac * 10_000, np.nan),
        ("Market Impact 3/2-Power (bps)", 0.0, mi_frac * 10_000, np.nan),
        ("Financing Debit Paid (Ann bps)", st_init["financing_debit"] * 10_000, fin_debit_frac * 10_000, 0.0),
        ("Short Cash Rebate Earned (Ann bps)", st_init["financing_rebate"] * 10_000, fin_rebate_frac * 10_000, 0.0),
        ("Short Borrow Paid (Ann bps)", st_init["borrow_cost"] * 10_000, borrow_frac * 10_000, 0.0),
        ("Short Dividends Owed (Ann bps)", st_init["short_div_cost"] * 10_000, short_div_frac * 10_000, 0.0),
        ("Net Financing + Borrow + Div (Ann bps)", st_init["net_financing_cost"] * 10_000, net_fin_frac * 10_000, 0.0),
        ("Net Expected Return (Pre-Tax, Ann %)", (st_init["expected_alpha"] - st_init["net_financing_cost"]) * 100, net_exp_return * 100, _bm("expected_alpha") * 100),
        (tax_row_label, 0.0, tax_rebal_frac * 10_000, np.nan),
        ("Ex-Ante Information Ratio", st_init["ex_ante_ir"], st_opt["ex_ante_ir"], np.nan),
        ("Ex-Ante Sharpe Ratio", st_init["ex_ante_sharpe"], st_opt["ex_ante_sharpe"], _bm("ex_ante_sharpe")),
        ("Transfer Coefficient (TC)", np.nan, tc_val, np.nan),
        ("Active Share (%)", st_init["active_share"] * 100, st_opt["active_share"] * 100, 0.0 if has_bm else np.nan),
        ("One-Way Turnover (%)", 0.0, turnover_1way * 100, np.nan),
        ("Long Exposure (%)", st_init["long_exposure"] * 100, st_opt["long_exposure"] * 100, _bm("long_exposure") * 100),
        ("Short Exposure (%)", st_init["short_exposure"] * 100, st_opt["short_exposure"] * 100, 0.0),
        ("Gross Exposure (%)", st_init["gross_exposure"] * 100, st_opt["gross_exposure"] * 100, _bm("gross_exposure") * 100),
        ("Net Exposure (%)", st_init["net_exposure"] * 100, st_opt["net_exposure"] * 100, _bm("net_exposure") * 100),
        ("Beta-Adjusted Net Exposure (%)", st_init["beta_adjusted_net"] * 100, st_opt["beta_adjusted_net"] * 100, _bm("beta_adjusted_net") * 100),
        ("Held Long Names", st_init["n_long"], st_opt["n_long"], _bm("n_long")),
        ("Held Short Names", st_init["n_short"], st_opt["n_short"], 0.0),
        ("Max Days-to-Liquidate", st_init["max_days_to_liquidate"], st_opt["max_days_to_liquidate"], _bm("max_days_to_liquidate")),
        ("Crowded Short Book (%)", st_init["crowded_short_pct"], st_opt["crowded_short_pct"], 0.0),
        ("Weighted Short DTC (Days)", st_init["weighted_short_dtc"], st_opt["weighted_short_dtc"], np.nan),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=["Metric", "Initial", "Optimal", "Benchmark"])
    summary_df["Delta (Opt - Init)"] = summary_df["Optimal"] - summary_df["Initial"]

    kpis = {
        "total_vol": st_opt["total_vol"],
        "initial_total_vol": st_init["total_vol"],
        "active_te": st_opt["active_te"],
        "initial_active_te": st_init["active_te"],
        "factor_risk_pct": st_opt["factor_risk_pct"],
        "specific_risk_pct": st_opt["specific_risk_pct"],
        "expected_alpha": st_opt["expected_alpha"],
        "expected_active_alpha": st_opt["expected_active_alpha"],
        "linear_tc_bps": lin_tc_frac * 10_000.0,
        "market_impact_bps": mi_frac * 10_000.0,
        "financing_debit_bps": fin_debit_frac * 10_000.0,
        "financing_rebate_bps": fin_rebate_frac * 10_000.0,
        "borrow_cost_bps": borrow_frac * 10_000.0,
        "short_dividend_bps": short_div_frac * 10_000.0,
        "net_financing_and_borrow_bps": net_fin_frac * 10_000.0,
        "borrow_model_label": raw.borrow_model_label,
        "reference_rate_pct": raw.reference_rate_used * 100.0,
        "reference_rate_source": raw.reference_rate_source,
        "rebate_spread_bps_assumption": float(cfg.costs.rebate_spread_bps),
        "rebalance_tax_value_bps": tax_rebal_frac * 10_000.0,
        "rebalance_tax_value_usd": float(raw.tax_audit.get("net_tax_alpha_usd", 0.0)),
        "is_synthetic_lots": bool(is_synthetic_lots),
        "net_tax_alpha_bps": tax_rebal_frac * 10_000.0,
        "net_tax_alpha_usd": float(raw.tax_audit.get("net_tax_alpha_usd", 0.0)),
        "net_realized_gain_usd": float(raw.tax_audit.get("net_realized_gain_usd", 0.0)),
        "disallowed_loss_usd": float(raw.tax_audit.get("disallowed_loss_usd", 0.0)),
        "conflicted_lot_count": int(raw.tax_audit.get("conflicted_lot_count", 0)),
        "partial_disallowance_mode": str(raw.tax_audit.get("partial_disallowance_mode", "NONE")),
        "partial_disallowance_fallback_triggered": bool(raw.tax_audit.get("partial_disallowance_fallback_triggered", False)),
        "partial_disallowance_fallback_reason": raw.tax_audit.get("partial_disallowance_fallback_reason"),
        "objective_vs_exact_tax_gap_usd": float(raw.tax_audit.get("objective_vs_exact_gap_usd", 0.0)),
        "objective_vs_exact_tax_gap_bps": float(raw.tax_audit.get("objective_vs_exact_gap_bps", 0.0)),
        "n_review_exceptions": int(len(raw.tax_audit.get("review_desk_exceptions", []))),
        "net_expected_return": net_exp_return,
        "ex_ante_ir": st_opt["ex_ante_ir"],
        "ex_ante_sharpe": st_opt["ex_ante_sharpe"],
        "transfer_coefficient": tc_val,
        "active_share": st_opt["active_share"],
        "turnover_1way": turnover_1way,
        "long_exposure": st_opt["long_exposure"],
        "short_exposure": st_opt["short_exposure"],
        "gross_exposure": st_opt["gross_exposure"],
        "net_exposure": st_opt["net_exposure"],
        "beta_adjusted_net": st_opt["beta_adjusted_net"],
        "n_long": int(st_opt["n_long"]),
        "n_short": int(st_opt["n_short"]),
        "n_positions": int(st_opt["n_positions"]),
        "n_trades": int(len(trades_df)),
        "max_days_to_liquidate": st_opt["max_days_to_liquidate"],
        "crowded_short_pct": st_opt["crowded_short_pct"],
        "weighted_short_dtc": st_opt["weighted_short_dtc"],
        "wash_sale_audit_passed": bool(raw.tax_audit.get("audit_passed", True)),
        "n_binding_constraints": int(raw.constraints_report["binding"].sum()) if not raw.constraints_report.empty else 0,
        "max_constraint_violation": float(raw.constraints_report["violation"].max()) if not raw.constraints_report.empty else 0.0,
    }

    diagnostics = {
        "transfer_coefficient": tc_val,
        "alpha_implied_corr": alpha_impl_corr,
        "active_share_initial": st_init["active_share"],
        "active_share_optimal": st_opt["active_share"],
        "factor_cov_min_eig": risk_data.factor_cov_min_eig,
        "factor_cov_rank": risk_data.factor_cov_rank,
        "alpha_info": alpha_info,
        "input_sha256": {**risk_data.source_sha256, **input_sha256},
    }

    return OptimizationResult(
        run_id=run_id,
        timestamp_utc=now.isoformat(),
        config=cfg,
        risk_model_run_id=risk_data.run_id,
        as_of_date=risk_data.as_of_date,
        status=raw.status,
        solver_used=raw.solver_used,
        solve_time_sec=raw.solve_time_sec,
        used_elastic_relaxation=raw.used_elastic_relaxation,
        wash_sale_passes=raw.wash_sale_passes,
        warnings=raw.warnings,
        summary_table=summary_df,
        kpis=kpis,
        reconciliation=recon,
        weights_df=weights_df,
        trades_df=trades_df,
        factor_attribution_total=fac_tot,
        factor_attribution_active=fac_act,
        group_attribution_total=grp_tot,
        group_attribution_active=grp_act,
        sector_exposures=sector_df,
        style_exposures=style_df,
        constraints_report=raw.constraints_report,
        tax_audit=raw.tax_audit,
        diagnostics=diagnostics,
        w_opt=w_opt,
        w_init=w0,
        w_bm=w_b,
        alpha=alpha,
    )


def run_optimization(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    initial_weights: pd.Series | np.ndarray | dict[str, float] | None = None,
    benchmark_weights: pd.Series | np.ndarray | dict[str, float] | None = None,
    custom_alpha: pd.Series | np.ndarray | None = None,
    custom_scores: pd.Series | np.ndarray | None = None,
    tax_lots: Any = None,
    recent_loss_sales: pd.DataFrame | None = None,
    recent_trades: pd.DataFrame | None = None,
    custom_tc: pd.Series | np.ndarray | None = None,
    custom_borrow: pd.Series | np.ndarray | None = None,
    locate_caps: dict[str, float] | None = None,
    recalled_tickers: list[str] | set[str] | None = None,
    account_id: str = "DEFAULT",
    account_type: str = "TAXABLE",
    extra_replacements: list[Any] | None = None,
    extra_long_loss_blocked_groups: dict[str, dict[str, Any]] | None = None,
    extra_short_loss_blocked_groups: dict[str, dict[str, Any]] | None = None,
    extra_appreciated_long_ciks: dict[str, str] | None = None,
    extra_appreciated_short_ciks: dict[str, str] | None = None,
    warm_start: bool = False,
    input_sha256: dict[str, str] | None = None,
) -> OptimizationResult:
    """High-level end-to-end portfolio optimization entry point."""
    n = risk_data.n_assets
    hashes = dict(input_sha256 or {})

    # 1. Benchmark vector
    if benchmark_weights is not None:
        if isinstance(benchmark_weights, dict):
            w_b = pd.Series(benchmark_weights, dtype=np.float64).reindex(risk_data.tickers).fillna(0.0).to_numpy(dtype=np.float64)
        elif isinstance(benchmark_weights, pd.Series):
            w_b = benchmark_weights.reindex(risk_data.tickers).fillna(0.0).to_numpy(dtype=np.float64)
        else:
            w_b = np.asarray(benchmark_weights, dtype=np.float64)
    else:
        w_b = build_proxy_benchmark(
            risk_data,
            cfg.benchmark_type,
            deduplicate_cik=cfg.deduplicate_benchmark_cik,
        ).to_numpy(dtype=np.float64)

    # 2. Two-sided tax-lot ledger, §1259 constructive-sale blocks, & 61-day §1091 wash-sale state
    lot_book: TaxLotBook | None = None
    has_tax_context = bool(
        cfg.tax.enabled
        or tax_lots is not None
        or recent_loss_sales is not None
        or recent_trades is not None
        or extra_replacements
        or extra_long_loss_blocked_groups
        or extra_short_loss_blocked_groups
        or extra_appreciated_long_ciks
        or extra_appreciated_short_ciks
    )
    if has_tax_context:
        if isinstance(tax_lots, TaxLotBook):
            lot_book = tax_lots
        else:
            lot_book = prepare_tax_lot_book(
                tax_lots,
                risk_data,
                cfg.nav_usd,
                cfg.tax,
                recent_loss_sales=recent_loss_sales,
                recent_trades=recent_trades,
                account_id=account_id,
                account_type=account_type,
                extra_replacements=extra_replacements,
                extra_long_loss_blocked_groups=extra_long_loss_blocked_groups,
                extra_short_loss_blocked_groups=extra_short_loss_blocked_groups,
                extra_appreciated_long_ciks=extra_appreciated_long_ciks,
                extra_appreciated_short_ciks=extra_appreciated_short_ciks,
            )
        if lot_book.sha256:
            hashes["tax_lots"] = lot_book.sha256
        if lot_book.recent_sales_sha256:
            hashes["recent_loss_sales"] = lot_book.recent_sales_sha256

    # 3. Initial portfolio weights (lot book overrides tracked long/short tickers cleanly)
    if initial_weights is not None:
        if isinstance(initial_weights, dict):
            w0 = pd.Series(initial_weights, dtype=np.float64).reindex(risk_data.tickers).fillna(0.0).to_numpy(dtype=np.float64)
        elif isinstance(initial_weights, pd.Series):
            w0 = initial_weights.reindex(risk_data.tickers).fillna(0.0).to_numpy(dtype=np.float64)
        else:
            w0 = np.asarray(initial_weights, dtype=np.float64).copy()
        if lot_book is not None and lot_book.has_lots:
            lot_mask = (lot_book.initial_long_weights > 1e-12) | (lot_book.initial_short_weights > 1e-12)
            w0 = np.where(lot_mask, lot_book.initial_weights, w0)
    elif lot_book is not None and lot_book.has_lots:
        w0 = lot_book.initial_weights.copy()
    else:
        w0 = np.zeros(n, dtype=np.float64)

    # 4. Alpha vector
    alpha, alpha_info = build_alpha_vector(risk_data, cfg.alpha, custom_alpha=custom_alpha, custom_scores=custom_scores)

    # 5. Optional custom TC / borrow vectors
    tc_arr = custom_tc.reindex(risk_data.tickers).to_numpy(dtype=np.float64) if isinstance(custom_tc, pd.Series) else custom_tc
    br_arr = custom_borrow.reindex(risk_data.tickers).to_numpy(dtype=np.float64) if isinstance(custom_borrow, pd.Series) else custom_borrow

    # 6. Solve (continuous conic / two-stage polish / MIP pool)
    raw = solve_with_cardinality(
        risk_data,
        cfg,
        alpha,
        w0,
        w_b,
        lot_book=lot_book,
        custom_tc=tc_arr,
        custom_borrow=br_arr,
        extra_locate_caps=locate_caps,
        extra_recalled=set(recalled_tickers) if recalled_tickers else None,
        warm_start=warm_start,
    )

    # 7. Package full analytics & risk-model reconciliation
    is_synth = bool(lot_book.is_synthetic_lots) if lot_book is not None else False
    return build_optimization_result(risk_data, cfg, raw, alpha, alpha_info, w0, w_b, hashes, is_synthetic_lots=is_synth)
