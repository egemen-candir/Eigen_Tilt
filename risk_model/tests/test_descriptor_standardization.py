"""Synthetic tests for statutory descriptor standardization methods."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us_risk_model.config import EstimationConfig
from us_risk_model.descriptors import _cross_sectional_standardize


def test_robust_clip_once_moments():
    """robust_clip_once gives cap-weighted mean ~0, equal-weighted std ~1, and preserves >3.0 tails."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-01-02", periods=3)
    N = 100
    cols = [f"T{i:03d}" for i in range(N)]
    # Skewed log-mcap-like panel with mega-caps on the right and small caps on the left
    raw_vals = np.tile(np.linspace(18.0, 22.0, N), (3, 1))
    raw_vals[:, -2:] = 29.0  # Mega-caps pulling cap-weighted mean far right
    raw_vals[:, :2] = 17.5
    raw = pd.DataFrame(raw_vals, index=idx, columns=cols)
    est = pd.DataFrame(True, index=idx, columns=cols)
    est.iloc[:, :10] = False  # 90 estimation, 10 coverage-only
    mcap = pd.DataFrame(np.exp(raw_vals), index=idx, columns=cols)
    sec = pd.Series(["Information Technology"] * 50 + ["Financials"] * 50, index=cols)

    out = _cross_sectional_standardize(
        raw, est, mcap, sec, winsor_sigma=3.0, method="robust_clip_once"
    )
    arr = out.to_numpy(dtype=np.float64)
    est_np = est.to_numpy(dtype=bool)
    mc_np = mcap.to_numpy(dtype=np.float64)

    for t in range(3):
        e = est_np[t]
        z_e = arr[t, e]
        w_e = mc_np[t, e]
        cw_mean = float(np.dot(w_e, z_e) / np.sum(w_e))
        ew_std = float(np.std(z_e, ddof=0))
        assert abs(cw_mean) < 1e-5
        assert abs(ew_std - 1.0) < 1e-5

    # No final clip: at least one value sits outside +/- 3.0 on this skewed panel
    assert np.any(np.abs(arr) > 3.0)

    # Unknown method raises ValueError in both EstimationConfig and _cross_sectional_standardize
    with pytest.raises(ValueError):
        EstimationConfig(descriptor_standardization="bogus_method")
    with pytest.raises(ValueError):
        _cross_sectional_standardize(raw, est, mcap, sec, method="bogus_method")


def test_two_pass_reproduces_current():
    """two_pass reproduces literal outputs recorded from the base-commit code before statutory."""
    idx = pd.bdate_range("2020-01-02", periods=2)
    cols = [f"S{i}" for i in range(10)]
    raw = pd.DataFrame(
        [
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 22.0, np.nan, 40.0],
            [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 50.0],
        ],
        index=idx,
        columns=cols,
    )
    est = pd.DataFrame(
        [
            [True, True, True, True, True, True, True, True, False, False],
            [True, True, True, True, True, True, True, True, False, False],
        ],
        index=idx,
        columns=cols,
    )
    mcap = pd.DataFrame(
        [
            [1e8, 2e8, 3e8, 5e8, 1e9, 2e9, 5e9, 1e11, 2e8, 5e7],
            [1e8, 2e8, 3e8, 5e8, 1e9, 2e9, 5e9, 1e11, 2e8, 5e7],
        ],
        index=idx,
        columns=cols,
    )
    sec = pd.Series(["Information Technology"] * 5 + ["Financials"] * 5, index=cols)

    expected = np.array(
        [
            [
                -3.0002222061157227,
                -3.0002222061157227,
                -2.7745449542999268,
                -2.4801642894744873,
                -2.185783624649048,
                -1.8914028406143188,
                -1.5970220565795898,
                0.1692621260881424,
                -0.7138800024986267,
                3.4997777938842773,
            ],
            [
                -2.9854447841644287,
                -2.549009084701538,
                -2.1125731468200684,
                -1.6761374473571777,
                -1.2397016286849976,
                -0.8032658696174622,
                -0.36683008074760437,
                0.06960570812225342,
                0.5060414671897888,
                3.5,
            ],
        ],
        dtype=np.float32,
    )

    out_default = _cross_sectional_standardize(raw, est, mcap, sec, winsor_sigma=3.0)
    out_explicit = _cross_sectional_standardize(raw, est, mcap, sec, winsor_sigma=3.0, method="two_pass")
    assert np.array_equal(out_default.to_numpy(), expected)
    assert np.array_equal(out_explicit.to_numpy(), expected)


def test_single_pass_no_second_division():
    """single_pass equals first-pass clipped z minus the cap-weighted mean shift, with no sd2 division."""
    idx = pd.bdate_range("2020-01-02", periods=1)
    cols = [f"S{i}" for i in range(10)]
    raw_row = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 22.0, 15.0, 40.0], dtype=np.float64)
    est_row = np.array([True, True, True, True, True, True, True, True, False, False], dtype=bool)
    mc_row = np.array([1e8, 2e8, 3e8, 5e8, 1e9, 2e9, 5e9, 1e11, 2e8, 5e7], dtype=np.float64)

    raw = pd.DataFrame([raw_row], index=idx, columns=cols)
    est = pd.DataFrame([est_row], index=idx, columns=cols)
    mcap = pd.DataFrame([mc_row], index=idx, columns=cols)
    sec = pd.Series(["Information Technology"] * 5 + ["Financials"] * 5, index=cols)

    # Hand-compute Pass 1 + additive cap-weighted mean shift
    x_est = raw_row[est_row]
    w_est = mc_row[est_row]
    mu = float(np.dot(w_est, x_est) / np.sum(w_est))
    med = float(np.median(x_est))
    mad = float(np.median(np.abs(x_est - med)))
    rob_sigma = 1.4826 * mad
    sd = float(np.std(np.clip(x_est, med - 5.0 * rob_sigma, med + 5.0 * rob_sigma), ddof=0))
    z = (raw_row - mu) / sd
    z_wins = np.where(est_row, np.clip(z, -3.0, 3.0), np.clip(z, -3.5, 3.5))
    mu_shift = float(np.dot(w_est, z_wins[est_row]) / np.sum(w_est))
    expected = (z_wins - mu_shift).astype(np.float32)

    out_s1 = _cross_sectional_standardize(raw, est, mcap, sec, winsor_sigma=3.0, method="single_pass")
    out_s2 = _cross_sectional_standardize(raw, est, mcap, sec, winsor_sigma=3.0, method="two_pass")
    assert np.allclose(out_s1.to_numpy()[0], expected, atol=1e-6)
    # Confirm single_pass differs from two_pass (which divides by post-clip sd2)
    assert not np.allclose(out_s1.to_numpy()[0], out_s2.to_numpy()[0], atol=1e-3)
