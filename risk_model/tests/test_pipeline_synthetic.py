"""End-to-end synthetic US equity market integration test for the full risk model pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from us_risk_model.config import (
    DEFAULT_STYLE_FACTORS,
    GICS_SECTORS,
    EstimationConfig,
    RiskModelConfig,
    UniverseConfig,
)
from us_risk_model.pipeline import RawDataBundle, build_risk_model
from us_risk_model.portfolio_tools import RiskModelSnapshot, decompose_portfolio_risk, find_tax_loss_substitutes


def _generate_synthetic_market(n_stocks: int = 120, n_days: int = 260) -> RawDataBundle:
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    tickers = [f"EQ{i:03d}" for i in range(n_stocks)]
    sectors = [GICS_SECTORS[i % len(GICS_SECTORS)] for i in range(n_stocks)]

    # Make EQ000 and EQ001 a dual-share-class CIK wash-sale pair
    ciks = [f"{100000 + i:010d}" for i in range(n_stocks)]
    ciks[1] = ciks[0]
    sectors[1] = sectors[0]

    # Simulate true factor DGP: Market + 11 sectors + 2 latent style drives
    f_mkt = rng.normal(0.0004, 0.010, size=n_days)
    f_sec = rng.normal(0.0, 0.007, size=(n_days, len(GICS_SECTORS)))
    f_size = rng.normal(0.0, 0.004, size=n_days)
    f_val = rng.normal(0.0, 0.004, size=n_days)

    true_log_mcap = rng.normal(22.5, 1.4, size=n_stocks)
    true_size_z = (true_log_mcap - true_log_mcap.mean()) / true_log_mcap.std()
    true_val_z = rng.standard_normal(n_stocks)
    true_beta = np.clip(1.0 + 0.35 * rng.standard_normal(n_stocks), 0.4, 2.0)

    # Stock-specific daily vol scales inversely with size
    spec_vol = np.clip(0.014 * np.exp(-0.20 * true_size_z), 0.006, 0.045)

    sec_idx = np.array([GICS_SECTORS.index(s) for s in sectors])
    rets = np.zeros((n_days, n_stocks), dtype=np.float64)
    for t in range(n_days):
        rets[t] = (
            true_beta * f_mkt[t]
            + f_sec[t, sec_idx]
            + true_size_z * f_size[t]
            + true_val_z * f_val[t]
            + rng.normal(0.0, spec_vol)
        )

    # Generate price levels
    init_px = rng.uniform(15.0, 250.0, size=n_stocks)
    close_mat = init_px[None, :] * np.cumprod(1.0 + rets, axis=0)
    shares_vec = np.exp(true_log_mcap) / init_px
    vol_mat = (rng.uniform(0.004, 0.025, size=(n_days, n_stocks)) * shares_vec[None, :])

    # Build long prices DataFrame
    price_rows = []
    for t_i, dt in enumerate(dates):
        c = close_mat[t_i]
        v = vol_mat[t_i]
        price_rows.append(
            pd.DataFrame(
                {
                    "date": dt,
                    "ticker": tickers,
                    "open": c * 0.998,
                    "high": c * 1.012,
                    "low": c * 0.988,
                    "close": c,
                    "volume": v,
                    "vwap": c,
                    "transactions": 1000.0,
                }
            )
        )
    prices_df = pd.concat(price_rows, ignore_index=True)

    tickers_df = pd.DataFrame(
        {
            "ticker": tickers,
            "name": [f"Company {t}" for t in tickers],
            "primary_exchange": "XNYS",
            "type": "CS",
            "active": True,
            "currency_name": "usd",
            "cik": ciks,
            "sic_code": "3571",
            "gics_sector": sectors,
            "weighted_shares_outstanding": shares_vec,
        }
    )

    # Quarterly PIT balance sheets & income statements (including comparative rows)
    bs_rows = []
    is_rows = []
    for i, t in enumerate(tickers):
        m0 = np.exp(true_log_mcap[i])
        be = max(m0 * np.exp(0.5 * true_val_z[i]) * 0.4, 1e7)
        ta = be * 2.2
        debt = ta * rng.uniform(0.15, 0.55)
        ni_q = be * rng.uniform(0.02, 0.06)
        rev_q = ta * 0.25
        for q_i, (pe, fd) in enumerate(
            [
                ("2024-03-31", "2024-05-01"),
                ("2024-06-30", "2024-08-01"),
                ("2024-09-30", "2024-11-01"),
                ("2024-12-31", "2025-02-15"),
                ("2025-03-31", "2025-05-01"),
                ("2025-06-30", "2025-08-01"),
            ]
        ):
            bs_rows.append(
                {
                    "ticker": t,
                    "cik": ciks[i],
                    "period_end": pe,
                    "filing_date": fd,
                    "timeframe": "quarterly",
                    "total_equity_attributable_to_parent": be * (1.0 + 0.02 * q_i),
                    "total_assets": ta * (1.0 + 0.02 * q_i),
                    "debt_current": debt * 0.2,
                    "long_term_debt_and_capital_lease_obligations": debt * 0.8,
                    "total_liabilities": ta - be,
                    "cash_and_equivalents": ta * 0.12,
                }
            )
            is_rows.append(
                {
                    "ticker": t,
                    "cik": ciks[i],
                    "period_end": pe,
                    "filing_date": fd,
                    "timeframe": "quarterly",
                    "revenue": rev_q,
                    "gross_profit": rev_q * 0.45,
                    "operating_income": rev_q * 0.18,
                    "net_income_loss_attributable_common_shareholders": ni_q,
                    "ebitda": rev_q * 0.22,
                    "diluted_shares_outstanding": shares_vec[i],
                }
            )

    # Bi-monthly short interest
    si_rows = []
    for sd in dates[::15]:
        for i, t in enumerate(tickers):
            dtc = float(rng.lognormal(0.8, 0.7))
            si_sh = float(shares_vec[i] * rng.uniform(0.005, 0.18))
            si_rows.append(
                {
                    "ticker": t,
                    "settlement_date": sd,
                    "short_interest": si_sh,
                    "avg_daily_volume": float(vol_mat[-1, i]),
                    "days_to_cover": dtc,
                }
            )

    divs_df = pd.DataFrame(
        [
            {"ticker": tickers[i], "ex_dividend_date": dates[60], "cash_amount": float(close_mat[60, i] * 0.005), "currency": "USD"}
            for i in range(0, n_stocks, 2)
        ]
    )
    splits_df = pd.DataFrame(
        [{"ticker": tickers[0], "execution_date": dates[120], "split_from": 1, "split_to": 2}]
    )
    tsy_df = pd.DataFrame({"date": dates, "yield_3_month": 4.25})
    ratios_df = pd.DataFrame(
        {
            "ticker": tickers,
            "price": close_mat[-1],
            "market_cap": close_mat[-1] * shares_vec,
            "dividend_yield": 0.015,
        }
    )

    return RawDataBundle(
        tickers=tickers_df,
        prices=prices_df,
        dividends=divs_df,
        splits=splits_df,
        ratios=ratios_df,
        balance_sheets=pd.DataFrame(bs_rows),
        income_statements=pd.DataFrame(is_rows),
        short_interest=pd.DataFrame(si_rows),
        treasury_yields=tsy_df,
    )


def test_end_to_end_synthetic_pipeline_and_analytics(tmp_path):
    raw = _generate_synthetic_market(n_stocks=120, n_days=240)
    cfg = RiskModelConfig(
        results_dir=tmp_path,
        universe=UniverseConfig(
            est_min_market_cap_usd=10_000_000.0,
            est_min_adv_usd=10_000.0,
            est_min_price_usd=1.0,
            cov_min_market_cap_usd=10_000_000.0,
            cov_min_adv_usd=10_000.0,
            cov_min_price_usd=1.0,
            min_history_days=30,
        ),
        estimation=EstimationConfig(
            start_date=raw.prices["date"].min().date() + pd.Timedelta(days=60),
            end_date=raw.prices["date"].max().date(),
            style_factors=list(DEFAULT_STYLE_FACTORS),
            era_simulations=150,
            run_validation=True,
            oos_backtest_days=60,
        ),
    )

    snap = build_risk_model(cfg, raw_data=raw, run_id="synth_test", save=True)

    # Core structural invariants
    assert len(snap.exposures_B) >= 100
    assert snap.exposures_B.isna().sum().sum() == 0
    assert snap.F_annual.isna().sum().sum() == 0
    assert snap.specific_df["specific_vol_annual"].isna().sum() == 0
    assert np.min(np.linalg.eigvalsh(snap.F_annual.to_numpy())) >= -1e-10

    # Cross-sectional R^2 should cleanly capture our synthetic factor DGP
    assert snap.validation_summary["mean_r2_wls"] > 0.30

    # OOS Bias-statistic validation ran and is reasonably calibrated around 1.0
    assert not snap.validation_table.empty
    mkt_bs = float(snap.validation_table.loc[snap.validation_table["portfolio"] == "Cap-Weighted Market", "bias_stat"].iloc[0])
    assert 0.55 <= mkt_bs <= 1.55

    # Tax substitute for EQ000 must strictly exclude EQ001 (same CIK)
    sub = find_tax_loss_substitutes(snap, "EQ000", top_n=5, min_adv_usd=0.0, min_mcap_usd=0.0)
    assert "EQ001" in sub["excluded_wash_sale_tickers"]
    assert "EQ001" not in set(sub["single_substitutes"]["ticker"])

    # Long/Short decomposition works end-to-end
    ls_w = {f"EQ{i:03d}": 0.10 for i in range(10)}
    ls_w.update({f"EQ{i:03d}": -0.05 for i in range(10, 20)})
    decomp = decompose_portfolio_risk(snap, ls_w)
    assert np.isclose(decomp["total"]["group_attribution"]["pct_of_total_risk"].sum(), 100.0, atol=1e-6)

    # Save/Load round-trip
    loaded = RiskModelSnapshot.load(tmp_path / "synth_test")
    assert loaded.run_id == "synth_test"
    assert loaded.exposures_B.shape == snap.exposures_B.shape


def test_cli_build_demo_and_export_standalone(tmp_path):
    from us_risk_model.cli import main as risk_cli_main

    res_dir = tmp_path / "results"
    exp_dir = tmp_path / "exported"
    w_csv = tmp_path / "sample_portfolio.csv"
    pd.DataFrame(
        [
            {"ticker": "GOOGL", "weight": 0.40},
            {"ticker": "MSFT", "weight": 0.40},
            {"ticker": "NVDA", "weight": 0.50},
            {"ticker": "XOM", "weight": -0.30},
        ]
    ).to_csv(w_csv, index=False)

    rc_demo = risk_cli_main(
        [
            "build-demo",
            "--results-dir",
            str(res_dir),
            "--run-id",
            "demo_cli",
            "--n-stocks",
            "60",
            "--n-days",
            "160",
        ]
    )
    assert rc_demo == 0
    assert (res_dir / "demo_cli" / "exposures_B.parquet").exists()

    rc_exp = risk_cli_main(
        [
            "export",
            "--run-dir",
            str(res_dir / "demo_cli"),
            "--output",
            str(exp_dir),
            "--format",
            "all",
            "--weights",
            str(w_csv),
        ]
    )
    assert rc_exp == 0
    for expected in (
        "exposures_B.csv",
        "factor_covariance_F.csv",
        "specific_risk_D.csv",
        "asset_metadata.csv",
        "risk_model_bundle.npz",
        "portfolio_group_attribution.csv",
        "portfolio_factor_attribution.csv",
        "portfolio_risk_summary.json",
    ):
        assert (exp_dir / expected).exists(), f"Missing exported file {expected}"
