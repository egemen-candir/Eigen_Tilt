"""Synthetic demo market generator and flat CSV/Parquet/NPZ snapshot exporter.

Allows `us-risk-model` to be built, evaluated, and exported completely standalone
without an external market-data API key or network connection.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_RESULTS_DIR,
    DEFAULT_STYLE_FACTORS,
    GICS_SECTORS,
    EstimationConfig,
    RiskModelConfig,
    UniverseConfig,
)
from .pipeline import RawDataBundle, build_risk_model
from .portfolio_tools import RiskModelSnapshot, decompose_portfolio_risk


def generate_synthetic_market(
    n_stocks: int = 160,
    n_days: int = 280,
    seed: int = 2026,
) -> RawDataBundle:
    """Generate a deterministic multi-sector synthetic US equity panel with CIK pairs and fundamentals."""
    n_stocks = max(int(n_stocks), 20)
    n_days = max(int(n_days), 120)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)

    tickers = [f"EQ{i:03d}" for i in range(n_stocks)]
    tickers[0] = "GOOGL"
    tickers[1] = "GOOG"
    tickers[2] = "BRK.A"
    tickers[3] = "BRK.B"
    if n_stocks >= 10:
        tickers[4] = "MSFT"
        tickers[5] = "AAPL"
        tickers[6] = "NVDA"
        tickers[7] = "JPM"
        tickers[8] = "UNH"
        tickers[9] = "XOM"

    sectors = [GICS_SECTORS[i % len(GICS_SECTORS)] for i in range(n_stocks)]
    ciks = [f"{100000 + i:010d}" for i in range(n_stocks)]
    # Inject realistic dual-share-class CIK wash-sale groups
    ciks[0] = ciks[1] = "0001652044"
    sectors[0] = sectors[1] = "Communication Services"
    ciks[2] = ciks[3] = "0001067983"
    sectors[2] = sectors[3] = "Financials"

    f_mkt = rng.normal(0.0004, 0.010, size=n_days)
    f_sec = rng.normal(0.0, 0.007, size=(n_days, len(GICS_SECTORS)))
    f_size = rng.normal(0.0, 0.004, size=n_days)
    f_val = rng.normal(0.0, 0.004, size=n_days)

    true_log_mcap = rng.normal(22.6, 1.35, size=n_stocks)
    true_log_mcap[0] = true_log_mcap[1] = np.log(1.9e12)
    true_log_mcap[2] = true_log_mcap[3] = np.log(9.0e11)
    true_size_z = (true_log_mcap - true_log_mcap.mean()) / max(true_log_mcap.std(), 1e-8)
    true_val_z = rng.standard_normal(n_stocks)
    true_val_z[1] = true_val_z[0]
    true_val_z[3] = true_val_z[2]
    true_beta = np.clip(1.0 + 0.35 * rng.standard_normal(n_stocks), 0.4, 2.0)
    true_beta[1] = true_beta[0]
    true_beta[3] = true_beta[2]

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

    init_px = rng.uniform(20.0, 320.0, size=n_stocks)
    init_px[0], init_px[1] = 175.0, 174.0
    init_px[2], init_px[3] = 620.0, 415.0
    close_mat = init_px[None, :] * np.cumprod(1.0 + rets, axis=0)
    shares_vec = np.exp(true_log_mcap) / init_px
    vol_mat = rng.uniform(0.004, 0.025, size=(n_days, n_stocks)) * shares_vec[None, :]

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
            "name": [f"Synthetic Corp {t}" for t in tickers],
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

    bs_rows = []
    is_rows = []
    quarters = [
        ("2024-03-31", "2024-05-01"),
        ("2024-06-30", "2024-08-01"),
        ("2024-09-30", "2024-11-01"),
        ("2024-12-31", "2025-02-15"),
        ("2025-03-31", "2025-05-01"),
        ("2025-06-30", "2025-08-01"),
        ("2025-09-30", "2025-11-01"),
    ]
    for i, t in enumerate(tickers):
        m0 = np.exp(true_log_mcap[i])
        be = max(m0 * np.exp(0.5 * true_val_z[i]) * 0.4, 1e7)
        ta = be * 2.2
        debt = ta * rng.uniform(0.15, 0.55)
        ni_q = be * rng.uniform(0.02, 0.06)
        rev_q = ta * 0.25
        for q_i, (pe, fd) in enumerate(quarters):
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
            {
                "ticker": tickers[i],
                "ex_dividend_date": dates[60],
                "cash_amount": float(close_mat[60, i] * 0.005),
                "currency": "USD",
            }
            for i in range(0, n_stocks, 2)
        ]
    )
    splits_df = pd.DataFrame(
        [{"ticker": tickers[4 % n_stocks], "execution_date": dates[90], "split_from": 1, "split_to": 2}]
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


def build_demo_risk_model(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    run_id: str = "synthetic_demo_run",
    n_stocks: int = 160,
    n_days: int = 280,
    preset: str = "medium",
    seed: int = 2026,
    progress_cb: Any = None,
) -> RiskModelSnapshot:
    """Build and persist an offline synthetic `(B, F, D)` risk model snapshot."""
    raw = generate_synthetic_market(n_stocks=n_stocks, n_days=n_days, seed=seed)
    est_cfg = EstimationConfig.from_preset(preset) if preset else EstimationConfig()
    est_cfg.era_simulations = min(est_cfg.era_simulations, 200)
    est_cfg.oos_backtest_days = min(est_cfg.oos_backtest_days, max(40, n_days // 3))
    est_cfg.oos_windows = (est_cfg.oos_backtest_days,)
    cfg = RiskModelConfig(
        results_dir=Path(results_dir),
        universe=UniverseConfig(
            est_min_market_cap_usd=10_000_000.0,
            est_min_adv_usd=10_000.0,
            est_min_price_usd=1.0,
            cov_min_market_cap_usd=10_000_000.0,
            cov_min_adv_usd=10_000.0,
            cov_min_price_usd=1.0,
            min_history_days=30,
        ),
        estimation=est_cfg,
    )
    return build_risk_model(cfg, raw_data=raw, run_id=run_id, save=True, progress_cb=progress_cb)


def export_snapshot_artifacts(
    run_dir: str | Path,
    output_dir: str | Path,
    fmt: str = "csv",
    portfolio_weights_csv: str | Path | None = None,
    nav_usd: float = 10_000_000.0,
) -> dict[str, Any]:
    """Export a persisted RiskModelSnapshot into flat CSV, Parquet, and/or NPZ files.

    Optionally evaluates and exports a portfolio's exact Euler risk decomposition
    when `portfolio_weights_csv` (`ticker,weight`) is supplied.
    """
    src_dir = Path(run_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = RiskModelSnapshot.load(src_dir)

    fmt_norm = fmt.strip().lower()
    if fmt_norm not in {"csv", "parquet", "npz", "all"}:
        raise ValueError(f"Unsupported export format '{fmt}'. Expected csv, parquet, npz, or all.")

    written: list[str] = []

    def _record(p: Path) -> None:
        written.append(str(p))

    # Always include run_summary.json
    summary_src = src_dir / "run_summary.json"
    summary_dst = out_dir / "run_summary.json"
    if summary_src.exists() and summary_src.resolve() != summary_dst.resolve():
        shutil.copy2(summary_src, summary_dst)
        _record(summary_dst)

    if fmt_norm in {"csv", "all"}:
        snap.exposures_B.to_csv(out_dir / "exposures_B.csv")
        _record(out_dir / "exposures_B.csv")
        snap.F_annual.to_csv(out_dir / "factor_covariance_F.csv")
        _record(out_dir / "factor_covariance_F.csv")
        snap.specific_df.to_csv(out_dir / "specific_risk_D.csv")
        _record(out_dir / "specific_risk_D.csv")
        snap.metadata.to_csv(out_dir / "asset_metadata.csv")
        _record(out_dir / "asset_metadata.csv")
        if not snap.factor_returns.empty:
            snap.factor_returns.to_csv(out_dir / "factor_returns.csv")
            _record(out_dir / "factor_returns.csv")
        if not snap.factor_quality.empty:
            snap.factor_quality.to_csv(out_dir / "factor_quality.csv", index=False)
            _record(out_dir / "factor_quality.csv")
        if not snap.validation_table.empty:
            snap.validation_table.to_csv(out_dir / "validation_table.csv", index=False)
            _record(out_dir / "validation_table.csv")

    if fmt_norm in {"parquet", "all"}:
        snap.exposures_B.to_parquet(out_dir / "exposures_B.parquet")
        _record(out_dir / "exposures_B.parquet")
        snap.F_annual.to_parquet(out_dir / "factor_covariance_F.parquet")
        _record(out_dir / "factor_covariance_F.parquet")
        snap.specific_df.to_parquet(out_dir / "specific_risk_D.parquet")
        _record(out_dir / "specific_risk_D.parquet")
        snap.metadata.to_parquet(out_dir / "asset_metadata.parquet")
        _record(out_dir / "asset_metadata.parquet")

    if fmt_norm in {"npz", "all"}:
        npz_src = src_dir / "risk_model_bundle.npz"
        npz_dst = out_dir / "risk_model_bundle.npz"
        if npz_src.exists() and npz_src.resolve() != npz_dst.resolve():
            shutil.copy2(npz_src, npz_dst)
        else:
            np.savez_compressed(
                npz_dst,
                tickers=snap.exposures_B.index.to_numpy(dtype=str),
                factors=snap.F_annual.columns.to_numpy(dtype=str),
                B=snap.exposures_B.reindex(columns=snap.F_annual.columns).to_numpy(dtype=np.float64),
                F_annual=snap.F_annual.to_numpy(dtype=np.float64),
                F_daily=snap.F_annual.to_numpy(dtype=np.float64) / 252.0,
                D_annual=snap.specific_df.reindex(snap.exposures_B.index)["specific_var_annual"].to_numpy(dtype=np.float64),
                D_daily=snap.specific_df.reindex(snap.exposures_B.index)["specific_var_annual"].to_numpy(dtype=np.float64) / 252.0,
            )
        _record(npz_dst)

    portfolio_summary: dict[str, Any] | None = None
    if portfolio_weights_csv is not None:
        w_df = pd.read_csv(Path(portfolio_weights_csv))
        cols_lower = {c.strip().lower(): c for c in w_df.columns}
        t_col = cols_lower.get("ticker") or cols_lower.get("symbol") or w_df.columns[0]
        w_col = cols_lower.get("weight") or w_df.columns[1]
        weights = pd.Series(
            pd.to_numeric(w_df[w_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
            index=w_df[t_col].astype(str).str.strip().str.upper(),
        )
        decomp = decompose_portfolio_risk(snap, weights=weights, portfolio_nav_usd=float(nav_usd))
        decomp["total"]["group_attribution"].to_csv(out_dir / "portfolio_group_attribution.csv", index=False)
        _record(out_dir / "portfolio_group_attribution.csv")
        decomp["total"]["factor_attribution"].to_csv(out_dir / "portfolio_factor_attribution.csv", index=False)
        _record(out_dir / "portfolio_factor_attribution.csv")
        decomp["total"]["asset_attribution"].to_csv(out_dir / "portfolio_asset_attribution.csv", index=False)
        _record(out_dir / "portfolio_asset_attribution.csv")
        portfolio_summary = {
            "total_vol_annual": float(decomp["total"]["total_vol"]),
            "factor_vol_annual": float(decomp["total"]["factor_vol"]),
            "specific_vol_annual": float(decomp["total"]["specific_vol"]),
            "book": decomp["book"],
        }
        (out_dir / "portfolio_risk_summary.json").write_text(
            json.dumps(portfolio_summary, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        _record(out_dir / "portfolio_risk_summary.json")

    return {
        "run_id": snap.run_id,
        "as_of_date": snap.as_of_date,
        "n_assets": int(len(snap.exposures_B)),
        "n_factors": int(len(snap.factor_names)),
        "output_dir": str(out_dir),
        "files_written": written,
        "portfolio_summary": portfolio_summary,
    }
