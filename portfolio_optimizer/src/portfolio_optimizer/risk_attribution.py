"""Standalone native Euler risk attribution, IRS §1091 CIK substitute search, and synthetic demo snapshot generator.

Operates strictly on `RiskModelData` / `(B, F, D, metadata)` arrays in memory so
`portfolio-optimizer` runs 100% independently in its own runtime without importing
`us_risk_model` or requiring an external risk-model installation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, DEFAULT_SAMPLE_RISK_DIR, GICS_SECTORS
from .data_loader import RiskModelData


def _decompose_weight_vector(
    w: np.ndarray,
    tickers: list[str],
    B: np.ndarray,
    F: np.ndarray,
    D: np.ndarray,
    factor_names: list[str],
    industry_set: set[str],
) -> dict[str, Any]:
    """Exact Euler volatility attribution for portfolio or active weight vector `w`."""
    x = B.T @ w
    Fx = F @ x
    factor_var = float(max(np.dot(x, Fx), 0.0))
    spec_var = float(max(np.dot(w * w, D), 0.0))
    total_var = factor_var + spec_var
    total_vol = float(np.sqrt(max(total_var, 0.0)))
    factor_vol = float(np.sqrt(factor_var))
    spec_vol = float(np.sqrt(spec_var))

    if total_vol > 1e-12:
        factor_rc = (x * Fx) / total_vol
        spec_rc_total = spec_var / total_vol
        asset_factor_mctr = (B @ Fx) / total_vol
        asset_spec_mctr = (D * w) / total_vol
        asset_mctr = asset_factor_mctr + asset_spec_mctr
        asset_ctr = w * asset_mctr
    else:
        factor_rc = np.zeros(len(factor_names), dtype=np.float64)
        spec_rc_total = 0.0
        asset_factor_mctr = np.zeros(len(tickers), dtype=np.float64)
        asset_spec_mctr = np.zeros(len(tickers), dtype=np.float64)
        asset_mctr = np.zeros(len(tickers), dtype=np.float64)
        asset_ctr = np.zeros(len(tickers), dtype=np.float64)

    w_long = np.maximum(w, 0.0)
    w_short = np.minimum(w, 0.0)
    x_long = B.T @ w_long
    x_short = B.T @ w_short

    factor_groups = [
        "Market" if f == "Market" else ("Industry" if f in industry_set else "Style")
        for f in factor_names
    ]

    factor_df = pd.DataFrame(
        {
            "factor": factor_names,
            "group": factor_groups,
            "exposure": x,
            "long_exposure": x_long,
            "short_exposure": x_short,
            "risk_contrib_vol": factor_rc,
            "risk_contrib_pct": np.where(total_vol > 1e-12, 100.0 * factor_rc / total_vol, 0.0),
        }
    )

    grp_summary = factor_df.groupby("group", as_index=False)["risk_contrib_vol"].sum()
    grp_rows = {row["group"]: float(row["risk_contrib_vol"]) for _, row in grp_summary.iterrows()}
    grouped = pd.DataFrame(
        [
            {"component": "Market", "vol_contrib": grp_rows.get("Market", 0.0)},
            {"component": "Industry", "vol_contrib": grp_rows.get("Industry", 0.0)},
            {"component": "Style", "vol_contrib": grp_rows.get("Style", 0.0)},
            {"component": "Specific", "vol_contrib": spec_rc_total},
        ]
    )
    grouped["pct_of_total_risk"] = np.where(total_vol > 1e-12, 100.0 * grouped["vol_contrib"] / total_vol, 0.0)

    asset_df = pd.DataFrame(
        {
            "ticker": tickers,
            "weight": w,
            "factor_mctr": asset_factor_mctr,
            "specific_mctr": asset_spec_mctr,
            "total_mctr": asset_mctr,
            "component_risk": asset_ctr,
            "pct_of_total_risk": np.where(total_vol > 1e-12, 100.0 * asset_ctr / total_vol, 0.0),
        }
    )

    return {
        "total_vol": total_vol,
        "factor_vol": factor_vol,
        "specific_vol": spec_vol,
        "total_var": total_var,
        "factor_var_pct": 100.0 * factor_var / total_var if total_var > 1e-12 else 0.0,
        "specific_var_pct": 100.0 * spec_var / total_var if total_var > 1e-12 else 0.0,
        "factor_attribution": factor_df,
        "group_attribution": grouped,
        "asset_attribution": asset_df,
    }


def decompose_risk_data(
    risk_data: RiskModelData,
    w: np.ndarray,
    w_b: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Decompose total and active portfolio risk directly from `RiskModelData` `(B, F, D)`."""
    has_w = bool(np.any(np.abs(w) > 1e-11))
    has_b = w_b is not None and bool(np.any(np.abs(w_b) > 1e-11))
    if not has_w and not has_b:
        return None

    mask = np.abs(w) > 1e-12
    if has_b and w_b is not None:
        mask = mask | (np.abs(w_b) > 1e-12)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None

    sub_tickers = [risk_data.tickers[int(i)] for i in idx]
    B_sub = risk_data.B[idx, :]
    F_mat = risk_data.F
    D_sub = risk_data.D[idx]
    w_sub = w[idx]
    industry_set = set(risk_data.industry_factors)

    with np.errstate(divide="ignore", invalid="ignore"):
        total_decomp = _decompose_weight_vector(
            w_sub, sub_tickers, B_sub, F_mat, D_sub, risk_data.factors, industry_set
        )
        active_decomp = None
        if has_b and w_b is not None:
            a_sub = w_sub - w_b[idx]
            active_decomp = _decompose_weight_vector(
                a_sub, sub_tickers, B_sub, F_mat, D_sub, risk_data.factors, industry_set
            )

    return {
        "total": total_decomp,
        "active": active_decomp,
    }


def find_tax_loss_substitutes_from_risk_data(
    risk_data: RiskModelData,
    target_ticker: str,
    top_n: int = 10,
    same_sector_only: bool = False,
    min_adv_usd: float = 500_000.0,
    min_mcap_usd: float = 100_000_000.0,
    include_two_stock_baskets: bool = True,
) -> dict[str, Any]:
    """Standalone IRS §1091 CIK-safe single-stock and optimal 2-stock substitute search."""
    t = target_ticker.strip().upper()
    if t not in risk_data.ticker_to_idx:
        raise KeyError(f"Ticker '{t}' not found in risk model universe.")

    i_tgt = risk_data.ticker_to_idx[t]
    ws_arr = risk_data.wash_sale_group_id
    sec_arr = risk_data.gics_sector
    adv_arr = risk_data.adv_usd_21d
    mcap_arr = risk_data.market_cap_usd
    meta = risk_data.metadata

    target_ws = str(ws_arr[i_tgt])
    target_sec = str(sec_arr[i_tgt])

    ws_excluded_mask = ws_arr == target_ws
    eligible = ~ws_excluded_mask
    if same_sector_only and target_sec != "Unknown":
        eligible = eligible & (sec_arr == target_sec)
    if min_adv_usd > 0 and np.any(adv_arr > 0):
        eligible = eligible & (adv_arr >= min_adv_usd)
    if min_mcap_usd > 0 and np.any(mcap_arr > 0):
        eligible = eligible & (mcap_arr >= min_mcap_usd)

    cand_pos = np.where(eligible)[0]
    excluded_tickers = [risk_data.tickers[int(k)] for k in np.where(ws_excluded_mask)[0]]
    if len(cand_pos) == 0:
        return {
            "target_ticker": t,
            "wash_sale_group_id": target_ws,
            "excluded_wash_sale_tickers": excluded_tickers,
            "single_substitutes": pd.DataFrame(),
            "basket_substitutes": pd.DataFrame(),
        }

    F = risk_data.F
    b_i = risk_data.B[i_tgt]
    d_i = float(risk_data.D[i_tgt])
    var_i = float(b_i @ F @ b_i + d_i)
    vol_i = float(np.sqrt(max(var_i, 1e-12)))

    B_c = risk_data.B[cand_pos]
    D_c = risk_data.D[cand_pos]
    diff = B_c - b_i[None, :]
    diff_F = diff @ F
    factor_te_var = np.maximum(np.sum(diff_F * diff, axis=1), 0.0)
    total_te_var = factor_te_var + d_i + D_c
    total_te = np.sqrt(np.maximum(total_te_var, 0.0))
    factor_te = np.sqrt(factor_te_var)

    cov_ij = B_c @ (F @ b_i)
    var_j = np.maximum(np.sum((B_c @ F) * B_c, axis=1) + D_c, 1e-12)
    corr_ij = np.clip(cov_ij / (vol_i * np.sqrt(var_j)), -1.0, 1.0)

    s_idx = [risk_data.factors.index(c) for c in risk_data.style_factors if c in risk_data.factors]
    style_dist = np.linalg.norm(diff[:, s_idx], axis=1) if s_idx else np.zeros(len(cand_pos))

    cand_tickers = np.array([risk_data.tickers[int(k)] for k in cand_pos], dtype=object)
    c_names = meta.iloc[cand_pos]["name"].to_numpy() if "name" in meta.columns else cand_tickers
    singles = pd.DataFrame(
        {
            "ticker": cand_tickers,
            "name": c_names,
            "gics_sector": sec_arr[cand_pos],
            "wash_sale_group_id": ws_arr[cand_pos],
            "tracking_error_ann": total_te,
            "factor_te_ann": factor_te,
            "correlation": corr_ij,
            "style_distance": style_dist,
            "specific_vol_ann": np.sqrt(np.maximum(D_c, 0.0)),
            "market_cap_usd": mcap_arr[cand_pos],
            "adv_usd_21d": adv_arr[cand_pos],
        }
    )
    singles = singles.sort_values("tracking_error_ann", ascending=True).head(top_n).reset_index(drop=True)

    baskets_df = pd.DataFrame()
    if include_two_stock_baskets and len(cand_pos) >= 2:
        pool_k = min(15, len(cand_pos))
        top_local = np.argsort(total_te)[:pool_k]
        basket_rows: list[dict[str, Any]] = []
        for a_i in range(pool_k):
            idx1 = int(top_local[a_i])
            t1 = str(cand_tickers[idx1])
            ws1 = str(ws_arr[cand_pos[idx1]])
            delta1 = diff[idx1]
            a11 = float(delta1 @ F @ delta1 + D_c[idx1])
            for b_j in range(a_i + 1, pool_k):
                idx2 = int(top_local[b_j])
                t2 = str(cand_tickers[idx2])
                ws2 = str(ws_arr[cand_pos[idx2]])
                if ws1 == ws2:
                    continue
                delta2 = diff[idx2]
                a22 = float(delta2 @ F @ delta2 + D_c[idx2])
                a12 = float(delta1 @ F @ delta2)
                denom = a11 + a22 - 2.0 * a12
                w1 = float(np.clip((a22 - a12) / denom, 0.15, 0.85)) if denom > 1e-12 else 0.5
                w2 = 1.0 - w1
                te2_var = (w1 * w1) * a11 + (w2 * w2) * a22 + 2.0 * w1 * w2 * a12 + d_i
                b_delta = w1 * delta1 + w2 * delta2
                fte_var = float(max(b_delta @ F @ b_delta, 0.0))
                te_ann = float(np.sqrt(max(te2_var, 0.0)))
                b_bask = w1 * B_c[idx1] + w2 * B_c[idx2]
                var_bask = float(b_bask @ F @ b_bask + (w1 * w1) * D_c[idx1] + (w2 * w2) * D_c[idx2])
                corr_b = float(np.clip((b_bask @ F @ b_i) / (vol_i * np.sqrt(max(var_bask, 1e-12))), -1.0, 1.0))
                basket_rows.append(
                    {
                        "stock_1": t1,
                        "weight_1": w1,
                        "stock_2": t2,
                        "weight_2": w2,
                        "tracking_error_ann": te_ann,
                        "factor_te_ann": float(np.sqrt(fte_var)),
                        "correlation": corr_b,
                        "te_reduction_vs_best_single": float(min(total_te[idx1], total_te[idx2]) - te_ann),
                    }
                )
        if basket_rows:
            baskets_df = (
                pd.DataFrame(basket_rows)
                .sort_values("tracking_error_ann", ascending=True)
                .head(min(top_n, 10))
                .reset_index(drop=True)
            )

    return {
        "target_ticker": t,
        "target_vol_ann": vol_i,
        "wash_sale_group_id": target_ws,
        "excluded_wash_sale_tickers": excluded_tickers,
        "single_substitutes": singles,
        "basket_substitutes": baskets_df,
    }


def build_demo_risk_snapshot(
    output_dir: str | Path | None = None,
    run_id: str = "demo_risk_300",
    n_stocks: int = 300,
    as_of_date: str = "2026-06-30",
    seed: int = 2026,
    write_csv: bool = True,
) -> Path:
    """Create a self-contained synthetic `(B, F, D, metadata)` risk snapshot on disk.

    Enables `portfolio-optimizer` to run `solve`, `frontier`, `transition-sweep`,
    and the 7-tab Streamlit UI completely standalone with zero external risk-model
    package or proprietary market data.
    """
    n = max(int(n_stocks), 30)
    rng = np.random.default_rng(seed)
    target_dir = Path(output_dir) if output_dir is not None else (DEFAULT_SAMPLE_RISK_DIR / run_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    sectors = list(GICS_SECTORS)
    styles = [
        "Size",
        "Beta",
        "Momentum",
        "Residual Volatility",
        "Value",
        "Profitability",
        "Leverage",
        "Liquidity",
        "Short Interest",
        "Dividend Yield",
    ]
    factors = ["Market"] + sectors + styles
    k = len(factors)

    tickers = [f"STK{i:03d}" for i in range(n)]
    named = ["GOOGL", "GOOG", "BRK.A", "BRK.B", "MSFT", "AAPL", "NVDA", "JPM", "UNH", "XOM", "AMZN", "META"]
    for idx_n, sym in enumerate(named[: min(len(named), n)]):
        tickers[idx_n] = sym

    sec_assign = [sectors[i % len(sectors)] for i in range(n)]
    sec_assign[0] = sec_assign[1] = "Communication Services"
    sec_assign[2] = sec_assign[3] = "Financials"

    B = np.zeros((n, k), dtype=np.float64)
    B[:, 0] = 1.0
    for i, s in enumerate(sec_assign):
        B[i, 1 + sectors.index(s)] = 1.0
    for j in range(len(styles)):
        z = rng.normal(0.0, 1.0, size=n)
        z = (z - z.mean()) / max(z.std(), 1e-8)
        B[:, 1 + len(sectors) + j] = np.clip(z, -3.0, 3.0)
    B[1, :] = B[0, :]
    B[3, :] = B[2, :]

    # Exact cap-weighted industry identification null mode: sum_j W_j f_j = 0
    mcap = np.exp(rng.uniform(np.log(3e8), np.log(4e11), size=n))
    mcap[0] = mcap[1] = 1.9e12
    mcap[2] = mcap[3] = 9.0e11
    W_ind = np.array([float(mcap[np.array(sec_assign) == s].sum()) for s in sectors], dtype=np.float64)
    W_ind = W_ind / max(float(W_ind.sum()), 1e-12)
    null_vec = np.zeros(k, dtype=np.float64)
    null_vec[1 : 1 + len(sectors)] = W_ind
    null_vec = null_vec / np.linalg.norm(null_vec)
    P_orth = np.eye(k) - np.outer(null_vec, null_vec)

    A = rng.normal(0.0, 0.035, size=(k, k))
    F_base = A @ A.T + np.diag([0.028] + [0.009] * len(sectors) + [0.0045] * len(styles))
    F = 0.5 * (P_orth @ F_base @ P_orth + (P_orth @ F_base @ P_orth).T)

    D_var = rng.uniform(0.025, 0.16, size=n)
    D_var[0] = D_var[1] = 0.038
    D_var[2] = D_var[3] = 0.028

    prices = rng.uniform(22.0, 420.0, size=n)
    prices[0], prices[1] = 182.0, 181.0
    prices[2], prices[3] = 615.0, 410.0
    adv = np.maximum(mcap * rng.uniform(0.003, 0.016, size=n), 6e6)

    ws_ids = [f"CIK:{100000 + i:010d}" for i in range(n)]
    ws_ids[0] = ws_ids[1] = "CIK:0001652044"
    ws_ids[2] = ws_ids[3] = "CIK:0001067983"
    ws_sizes = [2 if i in (0, 1, 2, 3) else 1 for i in range(n)]

    tiers = []
    dtc = np.zeros(n, dtype=np.float64)
    is_cr = np.zeros(n, dtype=bool)
    for i in range(n):
        if i % 29 == 17:
            tiers.append("Extreme Squeeze Risk")
            dtc[i] = 15.5
            is_cr[i] = True
        elif i % 13 == 7:
            tiers.append("Crowded")
            dtc[i] = 9.2
            is_cr[i] = True
        elif i % 7 == 3:
            tiers.append("Elevated")
            dtc[i] = 5.4
        else:
            tiers.append("Low")
            dtc[i] = 1.8 + (i % 4) * 0.5

    raw_beta = np.clip(1.0 + 0.35 * B[:, factors.index("Beta")], 0.4, 2.2)
    div_yield = np.clip(0.012 + 0.008 * B[:, factors.index("Dividend Yield")], 0.0, 0.08)
    f_var_asset = np.sum((B @ F) * B, axis=1)
    tot_vol_asset = np.sqrt(np.maximum(f_var_asset + D_var, 1e-8))

    B_df = pd.DataFrame(B, index=tickers, columns=factors)
    B_df.index.name = "ticker"
    F_df = pd.DataFrame(F, index=factors, columns=factors)
    spec_df = pd.DataFrame(
        {
            "specific_var_annual": D_var,
            "specific_vol_annual": np.sqrt(D_var),
            "specific_var_daily": D_var / float(ANNUALIZATION),
            "specific_vol_daily": np.sqrt(D_var / float(ANNUALIZATION)),
        },
        index=tickers,
    )
    spec_df.index.name = "ticker"
    meta_df = pd.DataFrame(
        {
            "name": [f"Synthetic Corp {t}" for t in tickers],
            "gics_sector": sec_assign,
            "wash_sale_group_id": ws_ids,
            "wash_sale_group_size": ws_sizes,
            "last_close": prices,
            "market_cap_usd": mcap,
            "adv_usd_21d": adv,
            "raw_beta": raw_beta,
            "dividend_yield": div_yield,
            "days_to_cover": dtc,
            "short_interest_pct_shares": np.where(is_cr, 0.16, 0.025),
            "crowding_score": np.where(is_cr, 86.0, 28.0),
            "is_crowded_short": is_cr,
            "crowding_tier": tiers,
            "total_vol_annual": tot_vol_asset,
            "factor_vol_annual": np.sqrt(np.maximum(f_var_asset, 0.0)),
            "specific_vol_annual": np.sqrt(D_var),
            "in_estimation_universe": True,
        },
        index=tickers,
    )
    meta_df.index.name = "ticker"

    B_df.to_parquet(target_dir / "exposures_B.parquet")
    F_df.to_parquet(target_dir / "factor_covariance_F.parquet")
    spec_df.to_parquet(target_dir / "specific_risk_D.parquet")
    meta_df.to_parquet(target_dir / "asset_metadata.parquet")

    if write_csv:
        B_df.to_csv(target_dir / "exposures_B.csv")
        F_df.to_csv(target_dir / "factor_covariance_F.csv")
        spec_df.to_csv(target_dir / "specific_risk_D.csv")
        meta_df.to_csv(target_dir / "asset_metadata.csv")

    np.savez_compressed(
        target_dir / "risk_model_bundle.npz",
        tickers=np.asarray(tickers, dtype=str),
        factors=np.asarray(factors, dtype=str),
        B=B,
        F_annual=F,
        F_daily=F / float(ANNUALIZATION),
        D_annual=D_var,
        D_daily=D_var / float(ANNUALIZATION),
    )

    summary = {
        "run_id": run_id,
        "as_of_date": as_of_date,
        "n_assets": n,
        "n_factors": k,
        "factor_names": factors,
        "is_synthetic_demo": True,
    }
    (target_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return target_dir
