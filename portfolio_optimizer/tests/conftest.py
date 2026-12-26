"""Shared synthetic risk-model fixtures (with exact zero-eigenvalue industry null mode) for fast unit tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.config import DEFAULT_RISK_MODEL_RESULTS_DIR, GICS_SECTORS
from portfolio_optimizer.data_loader import RiskModelData, build_risk_model_data_from_snapshot, discover_risk_model_runs


def resolve_latest_live_run(preferred: str = "us_risk_medium_latest") -> Path | None:
    """Resolve the rebuilt live risk model snapshot (never falling back to the deprecated 201747 run)."""
    pref_path = DEFAULT_RISK_MODEL_RESULTS_DIR / preferred
    if (pref_path / "run_summary.json").exists():
        return pref_path
    runs = [r for r in discover_risk_model_runs(DEFAULT_RISK_MODEL_RESULTS_DIR) if r.get("run_id") != "us_risk_2026-11-20_201747"]
    return Path(runs[0]["path"]) if runs else None


LIVE_RISK_RUN_DIR = resolve_latest_live_run("us_risk_medium_latest")


@pytest.fixture(scope="session")
def synthetic_risk_data() -> RiskModelData:
    """60-stock synthetic cross-sectional risk model with exact industry zero eigenvalue, CIK groups, and crowding tiers."""
    rng = np.random.default_rng(12345)
    n = 60
    sectors = list(GICS_SECTORS[:6])  # 6 GICS sectors for compact tests
    styles = ["Size", "Beta", "Momentum", "Residual Volatility", "Value", "Profitability"]
    factors = ["Market"] + sectors + styles
    k = len(factors)

    tickers = [f"STK{i:02d}" for i in range(n)]
    # Inject realistic dual-share-class CIK pairs
    tickers[0] = "GOOGL"
    tickers[1] = "GOOG"
    tickers[2] = "BRK.A"
    tickers[3] = "BRK.B"

    sec_assign = [sectors[i % len(sectors)] for i in range(n)]
    sec_assign[0] = sec_assign[1] = sectors[0]
    sec_assign[2] = sec_assign[3] = sectors[1]

    B = np.zeros((n, k), dtype=np.float64)
    B[:, 0] = 1.0  # Market
    for i, s in enumerate(sec_assign):
        B[i, 1 + sectors.index(s)] = 1.0
    for j in range(len(styles)):
        z = rng.normal(0.0, 1.0, size=n)
        z = (z - z.mean()) / z.std()
        B[:, 1 + len(sectors) + j] = np.clip(z, -3.0, 3.0)
    # Dual share classes have identical exposures
    B[1, :] = B[0, :]
    B[3, :] = B[2, :]

    # Construct F with EXACT zero eigenvalue from cross-sectional cap-weighted industry identification sum_j W_j f_j = 0
    W_ind = np.ones(len(sectors), dtype=np.float64) / len(sectors)
    # Build orthonormal basis orthogonal to [0, W_ind, 0...0]
    null_vec = np.zeros(k, dtype=np.float64)
    null_vec[1 : 1 + len(sectors)] = W_ind
    null_vec = null_vec / np.linalg.norm(null_vec)
    P_orth = np.eye(k) - np.outer(null_vec, null_vec)

    A = rng.normal(0.0, 0.04, size=(k, k))
    F_base = A @ A.T + np.diag([0.025] + [0.008] * len(sectors) + [0.005] * len(styles))
    F = P_orth @ F_base @ P_orth
    F = 0.5 * (F + F.T)

    # Confirm exact zero eigenvalue!
    assert abs(float(np.linalg.eigvalsh(F).min())) < 1e-14

    D_var = rng.uniform(0.02, 0.14, size=n)
    D_var[1] = D_var[0] = 0.04
    D_var[3] = D_var[2] = 0.03

    prices = rng.uniform(25.0, 450.0, size=n)
    prices[0] = 265.0
    prices[1] = 264.0
    prices[2] = 600.0
    prices[3] = 400.0

    mcap = np.exp(rng.uniform(np.log(5e8), np.log(5e11), size=n))
    mcap[0] = mcap[1] = 2e12
    mcap[2] = mcap[3] = 9e11
    adv = np.maximum(mcap * rng.uniform(0.002, 0.015, size=n), 2e6)

    ws_ids = [f"CIK:{100000 + i:010d}" for i in range(n)]
    ws_ids[0] = ws_ids[1] = "CIK:0001652044"
    ws_ids[2] = ws_ids[3] = "CIK:0001067983"
    ws_sizes = [2 if i in (0, 1, 2, 3) else 1 for i in range(n)]

    # Realistic crowding tiers & DTC
    tiers = []
    dtc = np.zeros(n, dtype=np.float64)
    is_cr = np.zeros(n, dtype=bool)
    for i in range(n):
        if i in range(45, 50):
            tiers.append("Extreme Squeeze Risk")
            dtc[i] = 16.0
            is_cr[i] = True
        elif i in range(50, 56):
            tiers.append("Crowded")
            dtc[i] = 9.5
            is_cr[i] = True
        elif i in range(40, 45):
            tiers.append("Elevated")
            dtc[i] = 5.5
        else:
            tiers.append("Low")
            dtc[i] = 2.0 + (i % 4) * 0.6

    raw_beta = np.clip(1.0 + 0.35 * B[:, factors.index("Beta")], 0.4, 2.2)
    f_var_asset = np.sum((B @ F) * B, axis=1)
    tot_vol_asset = np.sqrt(f_var_asset + D_var)

    B_df = pd.DataFrame(B, index=tickers, columns=factors)
    F_df = pd.DataFrame(F, index=factors, columns=factors)
    spec_df = pd.DataFrame(
        {
            "specific_var_annual": D_var,
            "specific_vol_annual": np.sqrt(D_var),
            "specific_var_daily": D_var / 252.0,
            "specific_vol_daily": np.sqrt(D_var / 252.0),
        },
        index=tickers,
    )
    meta_df = pd.DataFrame(
        {
            "name": [f"Company {t}" for t in tickers],
            "gics_sector": sec_assign,
            "wash_sale_group_id": ws_ids,
            "wash_sale_group_size": ws_sizes,
            "last_close": prices,
            "market_cap_usd": mcap,
            "adv_usd_21d": adv,
            "raw_beta": raw_beta,
            "days_to_cover": dtc,
            "short_interest_pct_shares": np.where(is_cr, 0.18, 0.03),
            "crowding_score": np.where(is_cr, 88.0, 30.0),
            "is_crowded_short": is_cr,
            "crowding_tier": tiers,
            "total_vol_annual": tot_vol_asset,
            "factor_vol_annual": np.sqrt(f_var_asset),
            "specific_vol_annual": np.sqrt(D_var),
            "in_estimation_universe": True,
        },
        index=tickers,
    )

    # Build a standalone RiskModelSnapshot-compatible namespace (zero external package dependency)
    snap = SimpleNamespace(
        run_id="synthetic_test_run",
        as_of_date="2026-11-20",
        exposures_B=B_df,
        F_annual=F_df,
        specific_df=spec_df,
        metadata=meta_df,
        factor_names=factors,
    )
    return build_risk_model_data_from_snapshot(snap)
