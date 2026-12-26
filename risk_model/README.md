# US Equity Cross-Sectional Fundamental Risk Model (`us-risk-model`)

A standalone Python engine for estimating daily cross-sectional fundamental equity factor risk models ($\Sigma = B F B^\top + D$), decomposing long/short portfolio risk, running historical/hypothetical factor stress shocks, finding IRS §1091 CIK-safe tax-loss substitutes, and exporting `(B, F, D)` artifacts in **CSV, Parquet, JSON, and NumPy `.npz`** formats.

Part of [**EigenTilt**](../README.md) — runs in its own isolated virtual environment (`risk_model/.venv`) with **zero dependency on `portfolio_optimizer`**.

> **Analytical & Regulatory Notice:** This software is an analytical and quantitative research tool. It does **not** constitute tax, legal, accounting, or investment advice, and makes no alpha or performance claims.

---

## Core Capabilities

- **22–23 Factor Cross-Sectional Architecture:** 1 **Market** factor, 11 **GICS-like sectors** (deterministically mapped from 4-digit SEC SIC codes), and 10 default **Style** factors (`Size`, `Beta`, `Momentum`, `Residual Volatility`, `Value`, `Profitability`, `Leverage`, `Liquidity`, `Short Interest`, `Dividend Yield`), plus an optional 11th style (`Short-Term Reversal`) for short-horizon desk monitoring.
- **Strict Point-in-Time (PIT) Corporate Actions & Descriptors:** Forward split-adjustment of cash dividends, unadjusted historical price reconstruction (`raw_close`) for universe price floors, chronological SEC quarterly/annual filing assembly with comparative-row overwrite guards, +12 calendar-day FINRA short-interest publication lag, and single-pass robust MAD-clipped standardization (`robust_clip_once`).
- **Constrained Huber-IRLS Cross-Sectional Regression:** Solves daily lag-1 factor returns under the exact cap-weighted industry identification constraint ($\sum_k W_k f_k^{\text{ind}} = 0$) with capped $\sqrt{\text{MCap}}$ WLS weights, Huber IRLS outlier down-weighting, and heteroskedasticity-consistent sandwich $t$-statistics.
- **Factor Covariance (`F`) & Specific Risk (`D`):**
  - **`F`:** Dual-half-life EWMA (`42d` vol / `126d` corr for `medium`; `21d` / `63d` for `short`), optional Bartlett Newey-West lags (`0` default for 1-day risk), **Eigenfactor Risk Adjustment (ERA; Menchero, Orr & Wang 2011)**, and **Factor Volatility Regime Adjustment (Factor VRA)**.
  - **`D`:** Per-stock EWMA + lag-1 Bartlett floor shrunk via **Bayesian empirical-Bayes blending** toward a cross-sectional ridge log-linear structural specific-risk model (giving newly listed stocks grounded risk estimates).
- **Vectorized Live Book Engine & Stress Shocks:** `LiveRiskEngine` evaluates Long, Short, and Total book exposures, beta, ex-ante volatility, tracking error, and top risk contributors across dozens of accounts in milliseconds, paired with `check_regime_alerts()`, opt-in short-tail limit-check multipliers (`DeskShortTailAddon`), and standalone or correlation-propagated factor shocks (`stress.py`).
- **Standalone Retrieve & Export (Offline Synthetic or Live Market Data):** Run end-to-end offline via `us-risk-model build-demo` (no API key required) or ingest live US equity data via `MASSIVE_API_KEY`, then export flat CSVs, Parquet tables, `.npz` matrices, and portfolio Euler risk attribution reports via `us-risk-model export` or the 8-tab Streamlit workbench.

---

## Standalone Quick Start (Isolated Runtime)

```bash
cd risk_model
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Build an offline synthetic 160-stock (B, F, D) risk model snapshot (no API key needed)
us-risk-model build-demo --run-id demo_medium --n-stocks 160 --n-days 280 --preset medium

# 2. Retrieve & export flat CSV, Parquet, and NPZ artifacts to ./exported_risk
us-risk-model export --run-dir results/demo_medium --output results/exported_risk --format all

# 3. Inspect a ticker's exposures, specific risk, and IRS §1091 CIK-safe substitutes
us-risk-model inspect --run-dir results/demo_medium --ticker GOOGL --substitutes

# 4. Launch the 8-tab interactive Streamlit workbench on http://localhost:8501
./run_dashboard.sh

# 5. Run the standalone synthetic test suite
pytest tests -v
```

### Optional: Live US Equity Data Ingest

If you hold a Massive market-data API subscription, export `MASSIVE_API_KEY` (never commit keys to source control) to ingest and build on live US equity data:

```bash
export MASSIVE_API_KEY="your_api_key_here"
us-risk-model ingest --lookback-years 3 --workers 16
us-risk-model build --run-id us_risk_medium_latest --preset medium --oos-days 252
us-risk-model export --run-dir results/us_risk_medium_latest --output results/latest_csv --format csv
```

---

## Exported Artifacts Schema

Running `us-risk-model build` / `build-demo` or `us-risk-model export --format all` produces:

| Artifact | Format | Contents |
| :--- | :--- | :--- |
| `exposures_B.{parquet,csv}` | $N \times K$ | Ticker-indexed exposures to `Market`, 11 GICS-like sectors, and 10–11 style factors. |
| `factor_covariance_F.{parquet,csv}` | $K \times K$ | Annualized PSD factor covariance matrix (post Dual-HL EWMA + ERA + Factor VRA). |
| `specific_risk_D.{parquet,csv}` | $N \times 8$ | Daily/annual specific vol & variance, empirical vol, structural prior vol, and Bayesian shrinkage weight. |
| `asset_metadata.{parquet,csv}` | $N \times 28$ | Sector, SEC `cik`, `wash_sale_group_id`, `last_close`, `market_cap_usd`, `adv_usd_21d`, `raw_beta`, `dividend_yield`, short-crowding metrics, and total/factor vol. |
| `risk_model_bundle.npz` | Compressed NumPy | Instant-load arrays: `tickers`, `factors`, `B`, `F_annual`, `F_daily`, `D_annual`, `D_daily`. |
| `run_summary.json` | JSON | Run metadata, factor list, OOS bias-statistic summary, and serialized model configuration. |
| `portfolio_*_attribution.csv` | CSV *(when `--weights` passed)* | Exact Euler group, factor, and per-asset risk contributions + `portfolio_risk_summary.json`. |

---

## Documentation

- **Module Architecture & Mathematical Walkthrough:** [`../docs/RISK_MODEL_GUIDE.md`](../docs/RISK_MODEL_GUIDE.md)
- **Full User Manual & Technical Reference:** [`docs/MANUAL_AND_TECHNICAL_SPEC.md`](docs/MANUAL_AND_TECHNICAL_SPEC.md)
- **License:** Apache License 2.0 ([`../LICENSE`](../LICENSE))
