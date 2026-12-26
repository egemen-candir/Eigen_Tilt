"""Tests for constrained WLS/Huber regression, dual-HL EWMA + NW, ERA, and structural specific risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

from us_risk_model.config import EstimationConfig
from us_risk_model.covariance import (
    apply_eigenfactor_risk_adjustment,
    estimate_factor_covariance,
)
from us_risk_model.regression import solve_constrained_wls_day
from us_risk_model.specific_risk import estimate_specific_risk


def test_constrained_wls_exact_industry_constraint_and_recovery():
    rng = np.random.default_rng(42)
    N = 400
    n_ind = 5
    n_sty = 3
    K = 1 + n_ind + n_sty

    sectors = rng.integers(0, n_ind, size=N)
    mcap = np.exp(rng.normal(21.0, 1.5, size=N))

    B = np.zeros((N, K), dtype=np.float64)
    B[:, 0] = 1.0
    for i, s in enumerate(sectors):
        B[i, 1 + s] = 1.0
    B[:, 1 + n_ind :] = rng.standard_normal((N, n_sty))

    # True factor returns obeying sum_k W_k f_ind_k = 0
    sec_w = np.array([mcap[sectors == k].sum() for k in range(n_ind)])
    sec_w /= sec_w.sum()
    f_ind_raw = np.array([0.008, -0.005, 0.004, -0.003, 0.002])
    f_ind_true = f_ind_raw - np.dot(sec_w, f_ind_raw)
    f_true = np.concatenate([[0.012], f_ind_true, [0.004, -0.003, 0.005]])

    noise = rng.normal(0.0, 0.002, size=N)
    r = B @ f_true + noise

    f_hat, t_stats, r2_wls, r2_ew = solve_constrained_wls_day(
        B=B,
        r=r,
        mcap=mcap,
        industry_col_slice=slice(1, 1 + n_ind),
        use_huber=True,
        return_winsor_sigma=5.0,
    )

    # Exact cap-weighted sum of industry factor returns == 0
    assert abs(float(np.dot(sec_w, f_hat[1 : 1 + n_ind]))) < 1e-11
    # Accurate factor recovery
    assert np.allclose(f_hat, f_true, atol=0.0015)
    assert r2_wls > 0.90
    assert abs(t_stats[0]) > 10.0


def test_huber_irls_resists_single_stock_outlier():
    rng = np.random.default_rng(7)
    N = 300
    B = np.column_stack([np.ones(N), rng.standard_normal((N, 2))])
    mcap = np.full(N, 1e9)
    f_true = np.array([0.005, 0.003, -0.002])
    r = B @ f_true + rng.normal(0.0, 0.005, size=N)

    # Inject severe outlier (+250%) on one stock
    r_corrupt = r.copy()
    r_corrupt[0] = 2.50

    f_huber, _, _, _ = solve_constrained_wls_day(
        B=B, r=r_corrupt, mcap=mcap, industry_col_slice=None, use_huber=True, return_winsor_sigma=0.0
    )
    f_ols, _, _, _ = solve_constrained_wls_day(
        B=B, r=r_corrupt, mcap=mcap, industry_col_slice=None, use_huber=False, return_winsor_sigma=0.0
    )

    err_huber = float(np.linalg.norm(f_huber - f_true))
    err_ols = float(np.linalg.norm(f_ols - f_true))
    assert err_huber < err_ols * 0.25


def test_era_preserves_psd_and_uplifts_small_eigenfactors():
    rng = np.random.default_rng(123)
    K = 12
    # Construct PSD covariance with wide spectrum + 1 exact zero null mode (like industry constraint)
    Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
    eigs = np.array([0.04, 0.015, 0.010, 0.007, 0.005, 0.004, 0.003, 0.002, 0.0015, 0.001, 0.0005, 0.0]) / 252.0
    cov_raw = (Q * eigs[None, :]) @ Q.T

    cov_era, diag = apply_eigenfactor_risk_adjustment(
        cov_raw, T_obs=250, corr_half_life=126, n_simulations=200, alpha=1.2, seed=99
    )

    # Symmetry & PSD
    assert np.allclose(cov_era, cov_era.T, atol=1e-12)
    ev_era = np.linalg.eigvalsh(cov_era)
    assert np.min(ev_era) >= -1e-12
    # Null mode remains 0
    assert diag.iloc[-1]["eig_era_ann"] < 1e-12
    # Smallest active eigenfactor gets uplifted (> 1.0)
    assert diag.iloc[K - 2]["scale_gamma"] > 1.02


def test_factor_covariance_and_structural_specific_risk():
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-01-02", periods=200)
    factors = ["Market", "Information Technology", "Financials", "Size", "Beta"]
    F_ret = pd.DataFrame(rng.normal(0.0, 0.008, size=(200, len(factors))), index=dates, columns=factors)
    cfg = EstimationConfig(
        style_factors=["Size", "Beta"],
        era_simulations=100,
        use_era=True,
        use_vra=True,
    )
    cov_res = estimate_factor_covariance(F_ret, cfg)
    assert cov_res.F_annual.shape == (5, 5)
    assert np.min(np.linalg.eigvalsh(cov_res.F_annual.to_numpy())) >= -1e-12
    assert 0.70 <= cov_res.vra_scale <= 1.60

    # Specific risk: 50 stocks, 45 with full history and 5 IPO stocks with 0 observations
    tickers = [f"STK{i:03d}" for i in range(50)]
    B_latest = pd.DataFrame(
        {
            "Market": 1.0,
            "Information Technology": [1.0 if i < 25 else 0.0 for i in range(50)],
            "Financials": [0.0 if i < 25 else 1.0 for i in range(50)],
            "Size": rng.standard_normal(50),
            "Beta": rng.standard_normal(50),
        },
        index=tickers,
    )
    # True specific vol strongly depends on Size (smaller stocks -> higher vol)
    true_vol = 0.015 * np.exp(-0.35 * B_latest["Size"].to_numpy())
    U = rng.normal(0.0, 1.0, size=(200, 50)) * true_vol[None, :]
    U[:, -5:] = np.nan  # 5 brand-new IPOs with 0 residual history
    u_df = pd.DataFrame(U, index=dates, columns=tickers)

    spec_res = estimate_specific_risk(u_df, B_latest, cfg)
    assert spec_res.structural_r2 > 0.50
    # IPO stocks receive finite structural specific vol (not NaN) with shrinkage_weight == 0
    ipo_rows = spec_res.specific_df.iloc[-5:]
    assert ipo_rows["specific_vol_annual"].notna().all()
    assert (ipo_rows["shrinkage_weight"] == 0.0).all()
    assert (ipo_rows["specific_vol_annual"] > 0.05).all()
