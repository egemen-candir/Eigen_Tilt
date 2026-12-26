# US Equity Fundamental Risk Model — User Manual & Technical Documentation

**Package:** `us-risk-model` (`risk_model/`)  
**Model Class:** Daily Cross-Sectional Fundamental Factor Risk Model  
**Data Support:** Built-in offline synthetic market generator (`build-demo`) + optional live US equity market/fundamental API ingestion (raw data and generated snapshots are excluded from version control)  
**Target Workflows:** Standalone Long/Short Portfolio Risk Decomposition, Intraday Book Monitoring, Factor Stress Shocks, IRS §1091 CIK Wash-Sale Substitute Search, and `(B, F, D)` CSV/Parquet/NPZ Export

> **Disclaimer:** Analytical and quantitative research software only — does **not** constitute tax, legal, accounting, or investment advice, and makes no alpha claims.

---

## Table of Contents

### Part I — Instruction Manual (How-To Guide)
1. [What This System Does](#1-what-this-system-does)
2. [Prerequisites & Setup](#2-prerequisites--setup)
3. [Quick Start (One-Command Run)](#3-quick-start-one-command-run)
4. [CLI Operations Guide](#4-cli-operations-guide)
5. [Streamlit Dashboard Walkthrough](#5-streamlit-dashboard-walkthrough)
6. [Python & Portfolio Optimizer Recipes](#6-python--portfolio-optimizer-recipes)
7. [Troubleshooting & Operational FAQ](#7-troubleshooting--operational-faq)

### Part II — Technical Specifications & Quantitative Methodology
8. [System Architecture & Module Map](#8-system-architecture--module-map)
9. [Massive API Ingestion & Data Lake Schema](#9-massive-api-ingestion--data-lake-schema)
10. [Corporate Actions & Strict Point-in-Time (PIT) Accounting](#10-corporate-actions--strict-point-in-time-pit-accounting)
11. [Universe Construction, Multi-Share-Class & GICS Mapping](#11-universe-construction-multi-share-class--gics-mapping)
12. [Factor Definitions & Cross-Sectional Standardization](#12-factor-definitions--cross-sectional-standardization)
13. [Constrained Cross-Sectional Regression Engine](#13-constrained-cross-sectional-regression-engine)
14. [Factor Covariance Matrix (F) Estimation](#14-factor-covariance-matrix-f-estimation)
15. [Specific Risk Matrix (D) Estimation](#15-specific-risk-matrix-d-estimation)
16. [Long/Short Attribution, Tax Substitutes & Short Crowding Math](#16-longshort-attribution-tax-substitutes--short-crowding-math)
17. [Out-of-Sample Calibration & Bias-Statistic Validation](#17-out-of-sample-calibration--bias-statistic-validation)
18. [Output Artifacts, Data Dictionary & Configuration Reference](#18-output-artifacts-data-dictionary--configuration-reference)

---

# PART I — INSTRUCTION MANUAL (HOW-TO GUIDE)

## 1. What This System Does

This system estimates a **full-market US equity cross-sectional fundamental risk model** covering ~4,000 US common stocks and ADRs. Instead of estimating a noisy $4{,}000 \times 4{,}000$ sample covariance matrix (which requires tens of thousands of days of history and breaks down in portfolio optimization), it decomposes every stock's return risk into:

$$\Sigma = B F B^\top + D$$

- **$B$ (`exposures_B`, $N \times K$):** Each stock's standardized exposures to **22 common risk factors** — 1 **Market** factor, **11 GICS-like sectors (mapped from SEC SIC codes)**, and **10 Style** factors (`Size`, `Beta`, `Momentum`, `Residual Volatility`, `Value`, `Profitability`, `Leverage`, `Liquidity`, `Short Interest`, `Dividend Yield`, plus optional `Short-Term Reversal`).
- **$F$ (`factor_covariance_F`, $K \times K$):** The covariance matrix of daily pure factor returns, calibrated with dual-half-life exponential weighting, Newey-West autocorrelation correction, **Eigenfactor Risk Adjustment (ERA)**, and **Volatility Regime Adjustment (VRA)**.
- **$D$ (`specific_risk_D`, diagonal $N \times N$):** Each stock's idiosyncratic (company-specific) variance, stabilized using Bayesian shrinkage toward a structural specific-risk model so newly listed stocks receive grounded risk forecasts.

### Practical Problems It Solves Out of the Box

| Workflow | What You Can Do |
| :--- | :--- |
| **Long/Short Portfolio Risk** | Decompose total and active volatility into exact Euler contributions (Market / Industry / Style / Specific), compare Long-leg vs Short-leg factor tilts, inspect per-stock MCTR/CTR, and measure Days-to-Liquidate. |
| **Intraday Multi-Account Review (`live_engine.py`)** | Evaluate Long, Short, and Total books across 50 accounts × 4,081 US stocks in **23.6 ms** with fixed intraday `B`, `F`, `D`. |
| **Dated Snapshot Series (`snapshot_store.py`)** | Query `snapshot_as_of(date)` strictly causally (`as_of_date < date`) across year-partitioned Parquet tables with monthly full `F` + structural rebuilds and daily `B`/`D`/VRA updates. |
| **Historical Stress Replays & Factor Shocks (`stress.py`)** | Replay 2009, 2020, 2022, and 2025 sharp drop/rebound episodes or run standalone / correlation-propagated $z$-sigma factor shocks separately for Long, Short, and Total books. |
| **Tax-Aware / Tax-Loss Harvesting** | Automatically group multi-share-class issuers by SEC CIK (IRS §1091 wash-sale groups like `GOOG`/`GOOGL` or `BRK.A`/`BRK.B`) and find the lowest tracking-error single-stock or 2-stock substitute baskets strictly outside the wash-sale group. |
| **Short Squeeze & Crowding Control** | Monitor FINRA bi-monthly Days-to-Cover (DTC), Short Interest % of shares, SI buildup, and idiosyncratic volatility across ~4,000 US stocks; flag crowded shorts inside portfolios. |
| **Portfolio Optimization Export** | Export `B`, `F`, `D`, and asset metadata in Parquet, CSV, JSON, and compressed NumPy (`.npz`) formats ready for `cvxpy`, `scipy.optimize`, or external optimizers. |
| **Out-of-Sample Validation** | Audit daily cross-sectional $R^2$, factor $|t|$-statistics, VIF multicollinearity, ERA eigenvalue uplift, and causal OOS Bias Statistics across 11 Market, Long-Only, Short-Book, and Optimizer 130/30 portfolios. |

---

## 2. Prerequisites & Setup

### 2.1 Isolated Python Environment
Create and activate a standalone virtual environment inside `risk_model/`:

```bash
cd risk_model
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2.2 Offline Synthetic Mode vs. Optional API Key Authentication
- **Offline Synthetic Mode (Zero API Keys):** Run `us-risk-model build-demo` or click **Build Synthetic Demo Model (Offline)** in the Streamlit sidebar to generate and explore a complete `(B, F, D)` risk snapshot offline.
- **Live Market Data Ingest (Optional):** When running `us-risk-model ingest`, the client resolves your API key in priority order:
  1. **Environment variable** `MASSIVE_API_KEY` (recommended across Linux, macOS, and Windows).
  2. **System Keyring** via `secret-tool lookup application eigentilt credential massive-api-key`.

No API key is ever written to disk, logs, or Parquet files.

---

## 3. Quick Start

### Option A — Instant Offline Demo + Export (No API Key Needed)
```bash
cd risk_model
.venv/bin/us-risk-model build-demo --run-id demo_medium --n-stocks 160 --n-days 280
.venv/bin/us-risk-model export --run-dir results/demo_medium --output results/exported_csv --format all
./run_dashboard.sh
```

### Option B — Full Live Ingest + Build + Dashboard
```bash
./risk_model/run_all.sh
```

Then open **http://localhost:8501** in your browser.

### What `run_all.sh` Does
1. **Incremental Ingest:** Fetches only trading days, filings, dividends, splits, and short-interest windows not already cached in `risk_model/data/`.
   - *First run (3-year lookback + 400-day warm-up):* ~3–4 minutes.
   - *Daily incremental refresh:* ~10–25 seconds.
2. **Risk Model Build:** Computes split-adjusted total returns, PIT fundamentals, style exposures, daily constrained WLS regressions, `F`, `D`, short crowding scores, and 126-day OOS validation (~45–75 seconds for 4,000+ stocks). Saves a timestamped bundle under `risk_model/results/<run_id>/`.
3. **Dashboard Launch:** Starts Streamlit bound to port `8501` and automatically loads the newest saved run.

---

## 4. CLI Operations Guide

Invoke the CLI via `risk_model/.venv/bin/python -m us_risk_model.cli <subcommand>` (or `us-risk-model <subcommand>` when `.venv` is activated).

### 4.1 `ingest` — Fetch / Update Massive Data Lake

```bash
# Standard 3-year incremental refresh
risk_model/.venv/bin/python -m us_risk_model.cli ingest --lookback-years 3 --workers 24

# Common options
risk_model/.venv/bin/python -m us_risk_model.cli ingest \
  --lookback-years 3 \
  --end-date 2026-11-20 \
  --detail-cap 4500 \
  --workers 24
```

Key flags:
- `--lookback-years N` (default `3`): Years of estimation history (an extra 400 calendar days are automatically added prior to `start_date` for 252-day momentum/beta warm-up).
- `--end-date YYYY-MM-DD`: Explicit cutoff date (defaults to today).
- `--no-adrs`: Exclude `ADRC` tickers and ingest US common stocks (`CS`) only.
- `--include-inactive`: Also ingest delisted/inactive tickers (reduces survivorship bias; increases runtime).
- `--detail-cap N` (default `4500`): Top-ranked tickers (by market cap + recent dollar volume) to enrich with `/v3/reference/tickers/{ticker}` SIC codes.
- `--force`: Ignore existing Parquet cache and re-download all history from scratch.

### 4.2 `build` — Estimate Risk Model (`B`, `F`, `D`) & Validate

```bash
# Default medium-horizon build (2-year estimation window, 10 styles + 11 GICS-like sectors + Market)
risk_model/.venv/bin/python -m us_risk_model.cli build

# Custom long/short fast-horizon model (adds Short-Term Reversal, faster 21d vol half-life)
risk_model/.venv/bin/python -m us_risk_model.cli build \
  --run-id ls_fast_horizon \
  --styles "Size,Beta,Momentum,Residual Volatility,Value,Profitability,Leverage,Liquidity,Short Interest,Dividend Yield,Short-Term Reversal" \
  --vol-hl 21 \
  --corr-hl 84 \
  --oos-days 126
```

Key flags:
- `--start-date` / `--end-date`: Override estimation window (default: trailing 2 years ending at latest price date).
- `--styles "A,B,..."`: Choose any subset of the 11 supported style factors.
- `--no-industries`: Drop the 11 GICS sector factors (Market + Styles only).
- `--total-returns`: Model raw total returns instead of excess returns over 3M Treasury.
- `--no-huber`: Disable Huber IRLS outlier down-weighting (pure WLS).
- `--vol-hl` / `--corr-hl` / `--nw-lags`: Factor covariance EWMA half-lives (defaults: `42`, `126`, `2`).
- `--no-era` / `--era-sims N`: Toggle or adjust Eigenfactor Risk Adjustment simulations (default `600`).
- `--no-structural` / `--no-vra`: Toggle Bayesian structural specific-risk shrinkage or Volatility Regime Adjustment.
- `--est-min-mcap` / `--est-min-adv` / `--est-max-stocks`: Estimation universe filters (defaults: \$250M, \$1M, 2,500).
- `--cov-min-mcap` / `--cov-min-adv` / `--cov-max-stocks`: Coverage universe filters (defaults: \$50M, \$100k, 4,000).
- `--no-validation` / `--oos-days N`: Toggle or resize OOS bias-statistic backtest (default `126` days).

### 4.3 `inspect` — Quick Terminal Diagnostics

```bash
# Check local Parquet cache freshness and sizes
risk_model/.venv/bin/python -m us_risk_model.cli inspect --status

# Inspect a stock's risk profile, factor exposures, CIK wash-sale group, and tax substitutes
risk_model/.venv/bin/python -m us_risk_model.cli inspect --ticker GOOGL --substitutes
```

### 4.4 `dashboard` — Launch Web UI

```bash
risk_model/.venv/bin/python -m us_risk_model.cli dashboard --port 8501
```

---

## 5. Streamlit Dashboard Walkthrough

Launch the UI with `risk_model/.venv/bin/python -m streamlit run risk_model/app.py`.

### Sidebar Controls
- **Massive Data Lake Status:** Displays cache readiness, total tickers, trading days, and statement counts. Click **Refresh Massive Data (Incremental)** to pull new market days directly from the UI with a live progress bar.
- **Active Model Run:** Switch instantly between any saved model runs in `risk_model/results/`.
- **Configure & Build New Model:** Adjust estimation window, style factor checkboxes, GICS sectors, Huber IRLS delta, dual half-lives, ERA alpha, structural prior strength, VRA half-life, and universe market-cap floors, then click **Build Risk Model** to train and persist a new run right from the browser.

### Tab-by-Tab Guide

1. **Overview & B/F/D Export**
   - Top KPI bar: Coverage count, Mean WLS $R^2$, Factor VRA, Specific VRA, Structural Specific $R^2$, and Mean OOS Bias Statistic.
   - **Cross-Sectional $R^2$ Chart:** Daily and 21-day rolling weighted & equal-weighted explanatory power.
   - **Coverage by GICS Sector:** Stock counts colored by aggregate sector market cap.
   - **VRA Timeline:** Tracks how the regime multiplier expands during volatility spikes (`> 1.0x`) and contracts in calm markets (`< 1.0x`).
   - **Download Buttons:** One-click export of `exposures_B.csv`, `factor_cov_F.csv`, `specific_risk_D.csv`, `asset_metadata.csv`, and `risk_model_bundle.npz`.

2. **Factor Risk & ERA (`F`)**
   - Toggle between **Style Factors**, **GICS Sector Factors**, and **Market + All Factors** to inspect cumulative pure factor returns (the daily return of a unit-exposure, zero-other-factor-exposure portfolio).
   - **Factor Correlation Matrix:** Dual-half-life + ERA correlation heatmap.
   - **ERA Eigenfactor Uplift Chart:** Compares simulated eigenportfolio bias $v_k$ and applied ERA scaling $\gamma_k$ across eigenfactor ranks — notice how low-variance eigenfactors (rank 15–21) receive upward risk scaling to prevent optimizer risk underestimation.
   - **Factor Summary Table:** Annualized pure return, sample vs model volatility, Sharpe ratio, Mean $|t|$-stat, `% Days |t|>2`, and Style VIF.

3. **Stock Explorer (`B`, `D`)**
   - Pick any covered US ticker to see Total, Factor, and Specific annualized volatility, Market Cap, 21d ADV, and Short Crowding tier.
   - Horizontal bar chart of standardized style exposures (z-scores).
   - Breakdown of **Empirical Specific Vol** vs **Structural Prior Specific Vol** and the exact Bayesian shrinkage weight (`obs_count / (obs_count + 60)`).
   - Displays a prominent warning banner whenever the stock belongs to a multi-share-class CIK wash-sale group.

4. **Portfolio & L/S Attribution**
   - Start from one of 4 live presets (*Quality Long vs Crowded Shorts 130/30*, *Dollar-Neutral Momentum L/S*, *Large-Cap Tech L/S*, *Top-20 Cap-Weighted Long-Only*), edit weights interactively in the table, or upload a CSV with columns `ticker,weight` (use **negative weights** for short positions; weights need not sum to 1).
   - Select an optional Benchmark (*Cap-Weighted Market* or *Equal-Weighted Market*) to compute **Active Tracking Error**, and set Portfolio NAV (\$M) and ADV Participation % for liquidity sizing.
   - **Exact Euler Attribution:** Shows Market / Industry / Style / Specific % of total volatility (sums to `100.0%` by Euler's theorem).
   - **Long vs Short Style Tilts:** Separates Long-leg exposure, Short-leg exposure, and Net exposure across every style factor.
   - **Position Table:** MCTR, Component Risk, % of Risk, Days-to-Liquidate, DTC, SI %, and Crowding Tier, plus automatic same-CIK wash-sale alerts if your portfolio holds dual share classes of the same issuer.

5. **Tax-Loss & Wash-Sale Engine**
   - Select the stock you plan to sell at a loss, choose whether to restrict substitutes to the same GICS sector, and set minimum ADV and Market Cap liquidity floors.
   - The **IRS §1091 Exclusion Banner** shows the target's `wash_sale_group_id` and every ticker blocked from recommendations (e.g., selling `GOOGL` strictly blocks `GOOG`).
   - **Single-Stock Substitutes:** Ranked by lowest ex-ante annualized Total Tracking Error, with Factor TE, Ex-Ante Correlation, and a side-by-side style exposure match chart.
   - **Optimal 2-Stock Convex Baskets:** Automatically solves the exact weight split `(w1, w2)` between pairs of IRS-safe substitutes to cut idiosyncratic tracking error even further.

6. **Short Crowding & Squeeze Monitor**
   - Filter the entire ~4,000-stock universe by GICS Sector, Crowding Tier (*Extreme Squeeze Risk*, *Crowded*, *Elevated*, *Low*), Min DTC, and Min Market Cap.
   - **Squeeze Risk Map:** Scatter of Days-to-Cover vs Specific Volatility sized by SI % of shares.
   - **Sector Crowding Bar Chart** and sortable top-150 Watchlist table.

7. **Validation & Calibration**
   - **OOS Bias-Statistic Bar Chart:** Displays realized-to-forecast volatility ratios across all **11** Market, Long-Only, Long/Short, Short-Book, and Woodbury Optimizer 130/30 portfolios against the shaded 95% confidence band ($1 \pm 1.96 / \sqrt{2T}$), with a selector across `trailing_126d`, `trailing_252d`, `trailing_504d`, and covered stress windows.
   - **Forecast vs Realized 21d Vol Overlay:** Visualizes how ex-ante daily risk forecasts track realized volatility through market regime shifts.

8. **Stress & Factor Shocks**
   - **Historical Episode Replay:** Replays 2009 Junk Rally, 2020 COVID Crash & Rebound, 2022 Rate/Growth Selloff, and the Feb–Jun 2025 drawdown/rebound separately for Long, Short, and Total books.
   - **Named Factor Shocks:** Runs standalone or conditional correlation-propagated ($E[\Delta f_U \mid \Delta f_S]$) $z$-sigma factor shocks across all portfolio legs.

---

## 6. Python & Portfolio Optimizer Recipes

### Recipe A: Low-Rank Portfolio Optimization (`scipy.optimize` / `cvxpy`)

Never form the dense $N \times N$ covariance matrix $B F B^\top + D$ in memory — use the exact $O(N K + K^2)$ factor form:

```python
import numpy as np

bundle = np.load("risk_model/results/<run_id>/risk_model_bundle.npz", allow_pickle=False)
tickers = bundle["tickers"]       # (N,)
factors = bundle["factors"]       # (K,)
B = bundle["B"]                   # (N, K)
F = bundle["F_annual"]            # (K, K) annualized factor covariance
D = bundle["D_annual"]            # (N,)   annualized specific variance vector

def portfolio_variance(w: np.ndarray) -> float:
    x = B.T @ w                   # (K,) portfolio factor exposures
    return float(x @ F @ x + np.dot(w * w, D))

def portfolio_vol_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
    x = B.T @ w
    Fx = F @ x
    var = float(x @ Fx + np.dot(w * w, D))
    vol = np.sqrt(max(var, 1e-16))
    mctr = (B @ Fx + D * w) / vol  # Marginal Contribution to Risk (exact gradient of vol)
    return vol, mctr
```

For `cvxpy`, form the Cholesky/eigendecomposition factor $L$ of $F = L L^\top$ (`eigvals, eigvecs = np.linalg.eigh(F); L = eigvecs * np.sqrt(np.maximum(eigvals, 0))`) and pass `cp.sum_squares(L.T @ B.T @ w) + cp.sum(cp.multiply(D, cp.square(w)))` — convex, exact, and solves across 4,000 US stocks in under a second.

### Recipe B: Programmatic Long/Short Risk Attribution

```python
from pathlib import Path
from us_risk_model import RiskModelSnapshot, decompose_portfolio_risk

snap = RiskModelSnapshot.load(Path("risk_model/results/<run_id>"))
weights = {"MSFT": 0.35, "AAPL": 0.30, "JPM": 0.35, "UNH": 0.30, "GME": -0.15, "AMC": -0.15}

report = decompose_portfolio_risk(
    snap,
    weights=weights,
    portfolio_nav_usd=25_000_000.0,
    adv_participation=0.10,
)
print(f"Annualized Vol: {report['total']['total_vol']*100:.2f}%")
print(report["total"]["group_attribution"])
print(report["book"])
```

### Recipe C: Batch Tax-Loss Harvesting Substitute Lookup

```python
from pathlib import Path
from us_risk_model import RiskModelSnapshot, find_tax_loss_substitutes

snap = RiskModelSnapshot.load(Path("risk_model/results/<run_id>"))
res = find_tax_loss_substitutes(
    snap,
    target_ticker="GOOGL",
    top_n=5,
    same_sector_only=True,
    min_adv_usd=5_000_000.0,
    include_two_stock_baskets=True,
)
print("Blocked wash-sale tickers:", res["excluded_wash_sale_tickers"])
print(res["single_substitutes"][["ticker", "tracking_error_ann", "correlation"]])
print(res["basket_substitutes"][["stock_1", "weight_1", "stock_2", "weight_2", "tracking_error_ann"]])
```

### Recipe D: Custom Model Build in Python

```python
from datetime import date
from us_risk_model import RiskModelConfig, UniverseConfig, EstimationConfig, build_risk_model

cfg = RiskModelConfig(
    universe=UniverseConfig(est_min_market_cap_usd=500e6, cov_max_stocks=3500),
    estimation=EstimationConfig(
        start_date=date(2024, 11, 20),
        end_date=date(2026, 11, 20),
        factor_vol_half_life=30,
        use_era=True,
        use_vra=True,
    ),
)
snap = build_risk_model(cfg, run_id="custom_midcap_plus", save=True)
```

---

## 7. Troubleshooting & Operational FAQ

- **`secret-tool: Cannot autolaunch D-Bus`**  
  Running in a headless SSH or sandboxed session without a GNOME Keyring D-Bus session. Either run from your desktop terminal (where Seahorse is unlocked) or export `MASSIVE_API_KEY` in the shell before invoking the CLI.
- **Why does `Estimation Universe` (~2,500) differ from `Coverage Universe` (~4,087)?**  
  Small/illiquid stocks and duplicate share classes (`GOOG` & `GOOGL`) add noise and double-counting if placed directly into daily factor-return regressions. Keeping the estimation universe clean (≥\$250M MCap, ≥\$1M ADV, ≥\$3 price, single most-liquid class per CIK) yields cleaner factor returns, while the coverage universe still scores every eligible stock (≥\$50M MCap, ≥\$100k ADV, ≥\$1 price, all share classes) for exposures `B` and specific risk `D`.
- **Why does a recently IPO'd stock have `shrinkage_weight < 1.0`?**  
  Bayesian specific-risk shrinkage blends empirical residual volatility with the cross-sectional structural prior using weight $N_{\text{obs}} / (N_{\text{obs}} + 60)$. A stock with 30 days of history uses 33% empirical vol and 67% structural prior, preventing noisy short-sample variance estimates.
- **Why did a ticker from my CSV show up under "Excluded uncovered tickers"?**  
  The ticker either is not a US common stock/ADR (e.g., an ETF, warrant, preferred, or OTC pink-sheet symbol) or fell below coverage liquidity/market-cap thresholds. Lower `cov_min_market_cap_usd` / `cov_min_adv_usd` or pass `custom_tickers` in `UniverseConfig` if needed.
- **How do I run the automated test suite?**  
  ```bash
  cd risk_model
  .venv/bin/pytest tests -v
  ```

---
---

# PART II — TECHNICAL SPECIFICATIONS & QUANTITATIVE METHODOLOGY

## 8. System Architecture & Module Map

```mermaid
flowchart TD
    MAPI["Massive REST API<br/>(Prices, Tickers, SIC, Divs, Splits,<br/>Ratios, BS, IS, Short Interest, Treasury)"]
    LAKE["Local Parquet Data Lake<br/>risk_model/data/*.parquet"]
    CA["corporate_actions.py<br/>Forward Split-Adj Divs, Total/Excess Ret,<br/>PIT BS & TTM IS (Comparative Guard), PIT MCap"]
    UNIV["universe.py<br/>Lag-1 Estimation & Coverage Masks,<br/>Multi-Class Dedup, CIK Wash-Sale Groups"]
    DESC["descriptors.py<br/>10-11 Standardized PIT Style Factors<br/>+ 11 GICS Sectors + Short Diagnostics"]
    REG["regression.py<br/>Daily Lag-1 Constrained WLS + Huber IRLS<br/>Factor Returns f, t-stats, R2, Residuals u"]
    COV["covariance.py<br/>Dual-HL EWMA + Newey-West<br/>+ ERA (Menchero-Orr-Wang) + Factor VRA -> F"]
    SPEC["specific_risk.py<br/>EWMA + NW + Bayesian Structural Shrinkage<br/>+ Specific VRA -> D"]
    VAL["validation.py<br/>Causal Rolling OOS Bias-Stat Backtest<br/>(11 Market, L/S, Short & 130/30 Portfolios) + VIF"]
    PORT["portfolio_tools.py / live_engine.py / stress.py<br/>RiskModelSnapshot, LiveRiskEngine, Stress Replays,<br/>Euler Attribution, TLH Substitutes, Crowding"]
    STORE["snapshot_store.py<br/>Year-Partitioned Dated Series (snapshot_as_of)"]
    UI["app.py & cli.py<br/>8-Tab Streamlit Workbench & CLI"]

    MAPI --> LAKE --> CA --> UNIV --> DESC --> REG
    REG --> COV --> PORT
    REG --> SPEC --> PORT
    REG --> VAL --> PORT
    PORT --> UI
```

### Module Inventory (`risk_model/src/us_risk_model/`)

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Immutable constants (`GICS_SECTORS`, `DEFAULT_STYLE_FACTORS`, `ALL_STYLE_FACTORS`, `ANNUALIZATION = 252`) and dataclasses (`IngestConfig`, `UniverseConfig`, `EstimationConfig`, `RiskModelConfig`). |
| `massive_client.py` | Thread-local pooled `requests.Session`, Seahorse auth, retry/backoff on HTTP 429/5xx, cursor pagination with repeated-URL loop guard. |
| `sic_to_gics.py` | Deterministic 4-digit SEC SIC to 11 GICS Sector mapping (ticker overrides → exact 4-digit overrides → SIC band ranges → regex keyword fallback → `"Industrials"` default). |
| `ingest.py` | Incremental Parquet data lake builder with 12-way parallel date chunking for dividends, splits, balance sheets, income statements, and short interest. |
| `corporate_actions.py` | Forward split-adjustment of dividends, daily total & excess return matrices, PIT balance sheet & 4Q TTM income statement event builders, PIT shares & market cap. |
| `universe.py` | Daily lag-1 estimation/coverage universe eligibility, multi-share-class estimation deduplication, and IRS §1091 CIK wash-sale grouping. |
| `descriptors.py` | Vectorized PIT descriptor construction, cross-sectional cap-weighted standardization, MAD-assisted winsorization, GICS sector-median imputation. |
| `regression.py` | Single-day exact constrained WLS / Huber-IRLS solver (restriction matrix $R$), White sandwich covariance $t$-stats, daily estimation loop. |
| `covariance.py` | Dual-half-life EWMA + Bartlett Newey-West covariance, Menchero-Orr-Wang (2011) ERA Monte Carlo solver, and Factor VRA. |
| `specific_risk.py` | Per-stock EWMA + Newey-West residual variance, cross-sectional ridge log-linear structural model, Bayesian shrinkage, and Specific VRA. |
| `validation.py` | Strictly causal rolling OOS bias-statistic evaluation across 11 Market, Long-Only, L/S, Short-Book, and Woodbury Optimizer 130/30 portfolios across trailing (`126d`, `252d`, `504d`) and historical stress windows, plus factor significance & VIF table. |
| `portfolio_tools.py` | `RiskModelSnapshot` persistence (Parquet/JSON/NPZ), exact Euler attribution, short crowding scorer, wash-sale lookup, single-stock & optimal 2-stock TLH substitute finder. |
| `snapshot_store.py` | Year-partitioned dated snapshot series (`DatedSnapshotStore`, `build_dated_snapshot_series`) with monthly/weekly full `F` + structural rebuilds, daily `B`/`D`/VRA refreshes, and strict causal `snapshot_as_of(dt)` (`as_of_date < dt`). |
| `live_engine.py` | BLAS-vectorized multi-account Long/Short/Total risk evaluator (`LiveRiskEngine`) with fixed intraday `B`/`F`/`D` and opt-in `DeskSpecificRiskAddon` for short-tail limit checks. |
| `stress.py` | Historical episode replays (2009, 2020, 2022, 2025) and standalone/correlated named factor shocks reported separately for Long, Short, and Total books. |
| `pipeline.py` | Top-level `RawDataBundle` loader and `build_risk_model()` orchestrator. |
| `cli.py` | `argparse` CLI (`ingest`, `build`, `build-series`, `inspect`, `dashboard`). |

---

## 9. Massive API Ingestion & Data Lake Schema

### Verified Endpoints & Parallelization Strategy

| Dataset | Massive Endpoint | Filter / Chunk Strategy | On-Disk Parquet |
| :--- | :--- | :--- | :--- |
| Daily OHLCV | `/v2/aggs/grouped/locale/us/market/stocks/{date}?adjusted=true&include_otc=false` | Concurrent per missing weekday (`max_workers`), empty holidays persisted to manifest | `prices_daily.parquet` |
| Ticker Directory | `/v3/reference/tickers?market=stocks&locale=us&active=true&type={CS,ADRC}` | Cursor-paginated (`limit=1000`) | `tickers.parquet` |
| SIC & Shares Detail | `/v3/reference/tickers/{ticker}` | Incremental for top `detail_cap` tickers ranked by `market_cap + 50 * recent_adv_usd` | `ticker_details.parquet` |
| Ratios Snapshot | `/stocks/financials/v1/ratios?limit=1000` | Cursor-paginated full snapshot | `ratios.parquet` |
| Dividends | `/v3/reference/dividends` (`ex_dividend_date.gte/.lte`) | 12-way parallel **45-day** chunks, incremental (`max_date - 30d`), bounded `<= end_date` | `dividends.parquet` |
| Splits | `/v3/reference/splits` (`execution_date.gte/.lte`) | Parallel **180-day** chunks, incremental, bounded `<= end_date` | `splits.parquet` |
| Balance Sheets | `/stocks/financials/v1/balance-sheets` (`filing_date.gte/.lte`) | 12-way parallel **60-day** chunks, `tickers` array exploded to per-ticker rows | `balance_sheets.parquet` |
| Income Statements | `/stocks/financials/v1/income-statements` (`filing_date.gte/.lte`) | 12-way parallel **60-day** chunks, `tickers` array exploded to per-ticker rows | `income_statements.parquet` |
| Short Interest | `/stocks/v1/short-interest` (`settlement_date.gte/.lte`) | 12-way parallel **45-day** chunks, incremental (`max_date - 30d`) | `short_interest.parquet` |
| Treasury Yields | `/fed/v1/treasury-yields` (`date.gte/.lte`) | Cursor-paginated daily curve | `treasury_yields.parquet` |

**Important Data Safeguards Caught During Schema Verification:**
1. `/v3/reference/dividends` and `/v3/reference/splits` can return far-future announced ex-dates/execution-dates (e.g., 2027–2030); all queries and DataFrames enforce strict `<= end_date` filtering.
2. Financial statement endpoints return `tickers` as a JSON list (e.g., `["GOOG", "GOOGL"]` for multi-class CIKs); `_explode_financial_rows` expands every row cleanly to all listed tickers while retaining `cik`.
3. `_paginate` tracks `seen_urls` and enforces `max_pages = 2000` per chunk to prevent infinite cursor loops.

---

## 10. Corporate Actions & Strict Point-in-Time (PIT) Accounting

### 10.1 Forward Split-Adjustment of Unadjusted Dividends
Massive's `/v2/aggs/grouped/...?adjusted=true` prices are **split-adjusted only** (normalized forward to today's share basis, *not* dividend-adjusted), whereas `/v3/reference/dividends` returns **unadjusted** `cash_amount` in dollars as of `ex_dividend_date`.

For each USD dividend of ticker $i$ on `ex_dividend_date` $t_{\text{ex}}$, let $\mathcal{S}_i$ be all splits of ticker $i$ with `execution_date` $t_s > t_{\text{ex}}$. The forward split factor and split-adjusted cash dividend are:

$$F^{\text{split}}_{i, t_{\text{ex}}} = \prod_{s \in \mathcal{S}_i:\, t_s > t_{\text{ex}}} \frac{\text{split\_to}_s}{\text{split\_from}_s}, \qquad D^{\text{adj}}_{i, t_{\text{ex}}} = \frac{D^{\text{raw}}_{i, t_{\text{ex}}}}{F^{\text{split}}_{i, t_{\text{ex}}}}$$

Multiple cash distributions on the same `(ticker, ex_dividend_date)` (e.g., regular + special dividend) are summed. Ex-dates falling on non-trading days are mapped to the next trading day within 4 calendar days.

### 10.2 Daily Total Returns & Excess Returns
Given split-adjusted close $P_{i,t}$ and aligned split-adjusted dividend $D^{\text{adj}}_{i,t}$:

$$r^{\text{tot}}_{i,t} = \frac{P_{i,t} + D^{\text{adj}}_{i,t}}{P_{i,t-1}} - 1$$

Non-positive closes and impossible corrupted prints ($r \le -99.5\%$ or $r \ge +1000\%$) are masked to `NaN`. Daily risk-free return $r_{f,t}$ is derived from the forward-filled 3-month US Treasury yield $y_{3\text{M}, t}$ (fallback: 1M → 1Y → 2Y):

$$r_{f,t} = \left(1 + \frac{y_{3\text{M}, t}}{100}\right)^{1/252} - 1, \qquad r^{\text{ex}}_{i,t} = r^{\text{tot}}_{i,t} - r_{f,t}$$

### 10.3 Strict PIT Fundamentals & SEC Comparative-Row Guard
SEC 10-Q/10-K filings report both the **current period** and **comparative prior-year periods** under the exact same `filing_date`. Naively sorting by `filing_date` allows a comparative prior-year row (e.g., `period_end = 2024-06-30`, `filing_date = 2026-11-02`) to overwrite the newer quarter.

To guarantee **zero look-ahead bias** and **zero comparative overwrite**:
1. Rows with `filing_date < period_end` are discarded.
2. For each ticker, rows are walked in strictly ascending chronological order of `filing_date`.
3. **Balance Sheets (`build_pit_balance_sheet_events`):** A dictionary `state_by_period[period_end]` is updated with every row filed on `filing_date`. After processing all rows for that `filing_date`, the state emitted is strictly `state_by_period[max(period_end)]`. Thus restatements update their own historical period without ever clobbering the latest `period_end`.
4. **Income Statements (`build_pit_income_statement_events`):** Separate dictionaries `q_by_pe` (`quarterly`), `a_by_pe` (`annual`), and `ttm_by_pe` (`ttm`) are maintained per ticker as filings arrive:
   - Primary TTM: sum of the **4 most recent distinct quarterly `period_end`s** within 460 calendar days of `max(q_by_pe)`.
   - Fallback 1: explicit `ttm` row if newer than annual.
   - Fallback 2: latest `annual` row.
   - Fallback 3: annualized sum (`4 / n`) if 2 or 3 recent quarterly rows exist.
5. Event tables are pivoted by `filing_date` onto the daily trading grid and forward-filled (`ffill`).

### 10.4 PIT Market Cap, Unadjusted Historical Price & ADR Share Scaling
1. **Unadjusted Historical Price (`raw_close`):** For reverse-split and forward-split accuracy, `compute_forward_split_factors` computes $P^{\text{raw}}_{i,t} = P^{\text{adj}}_{i,t} \cdot \prod_{s:\, t_s > t} (\text{split\_to}_s / \text{split\_from}_s)$. Universe minimum-price floors (`est_min_price_usd`, `cov_min_price_usd`) are evaluated strictly on `raw_close` so reverse-split penny stocks cannot bypass historical price filters.
2. **Causal PIT Share Waterfall:** Per stock-day source order resolves optional point-in-time `edgar` share tables (non-ADR, causal multi-class `dei` filter and class matching from filings `<= date`, expiring after `edgar_max_age_days = 540` days from `as_of_date`, ordinary-split adjusted at `as_of_date` and spin-off adjusted by day $t$) $\to$ `filed` (income-statement `diluted_shares_outstanding` / `basic_shares_outstanding` with `filing_date >= period_end`, spin-off adjusted by day $t$, with causal `1e3`/`1e6` unit-scale glitch filtering and same-company CIK-change checks) $\to$ `share_class` (dated share-class count split-adjusted on `queried_date`, with 100x outlier filtering vs. weighted from `2022-01-01`) $\to$ `weighted` (`queried_date >= 2022-01-01`) $\to$ `proxy` (coverage-only). When optional `edgar` and `filed` series both exist, a causal rolling-8-pair event cross-check within a 45-day window keeps `edgar` primary unless the paired `filed` count passes both cap bounds and agrees within $[0.67, 1.5]$ with an independent reference.
3. **Domestic Unit Rescaling & ADR Anchor Normalization:** Domestic series are rescaled only on exact $1{,}000\times$ or $1{,}000{,}000\times$ unit-reporting shifts against a fresh ($\le 180$-day) bound-passing dated reference. ADRs (`type` starting with `"ADR"`, ratio thresholds `> 1.35` or `< 0.72`) normalize ordinary-share filings against ADS share anchors.
4. **Per-Day Cap & Sanity Guards:** Share sources giving $\text{close} \cdot \text{shares} > 5{,}000 \cdot \text{ADV}_{63d,\text{mean}}$ or $\text{close} \cdot \text{shares} < k \cdot \min(\text{ADV}_{63d,\text{mean}}, \text{ADV}_{63d,\text{median}})$ (`lower_bound_k = 0.25`; `min_periods = 15`; never applied to `proxy`) fall through to the next source. Sub-\$1 raw-price entries with implied MCap > \$5B and caps $\ge \$20\text{T}$ are masked. Daily PIT market cap is $\text{MCap}_{i,t} = P^{\text{adj}}_{i,t} \cdot \text{Shares}_{i,t}$.
5. **Shareless Historical/Delisted ADV-to-MCap Fallback (Coverage-Only):** For historical delisted tickers that have daily OHLCV bars but zero share counts across all tables, `compute_pit_market_cap_and_shares` estimates a strictly causal proxy market cap $\widehat{\text{MCap}}_{i,t} = \text{ADV}_{63d, i, t} \cdot \text{median}_{j \in \text{known}}(\text{MCap}_{j,t} / \text{ADV}_{63d, j, t})$ (multiplier clipped to $[40, 400]$, cap $[\$1\text{M}, \$500\text{B}]$, forward-filled only with `140.0` fallback before first valid median), leaving `pit_shares` as `NaN` so turnover/SI% are never fabricated. Proxied names are **strictly excluded from `estimation_mask`** (kept in coverage only) and flagged via `metadata["mcap_is_proxied"]`.

### 10.5 FINRA Short Interest Publication Lag
FINRA publishes bi-monthly short interest roughly 7–8 business days (9–12 calendar days including weekends and holidays) after `settlement_date`. To eliminate look-ahead bias, all short interest and days-to-cover series are shifted forward by **`+12` calendar days** (`short_interest_lag_days = 12`) before alignment to the daily grid.

---

## 11. Universe Construction, Multi-Share-Class & GICS Mapping

### 11.1 Lag-1 Dual Universe Eligibility
Membership on day $t$ depends strictly on data through $t-1$ (lag-1 price, lag-1 PIT market cap, lag-1 21-day ADV, and prior observation count):

| Criterion | Estimation Universe ($\mathcal{E}_t$) | Coverage Universe ($\mathcal{C}_t$) |
| :--- | :--- | :--- |
| Exchanges | `XNYS`, `XNAS`, `XASE`, `ARCX`, `BATS` | Same |
| Security Types | `CS` (+ `ADRC` if `include_adrs=True`) | Same |
| Min Lag-1 Market Cap | \$250,000,000 | \$50,000,000 |
| Min Lag-1 21d ADV | \$1,000,000 | \$100,000 |
| Min Lag-1 Close Price | \$3.00 | \$1.00 |
| Min History | 60 trading days | `max(10, min(20, min_history_days))` |
| Max Stocks (by MCap) | 2,500 | 4,000 |
| Multi-Class Issuers | **Deduplicated** (highest-ADV share class only) | **All share classes retained** |

### 11.2 IRS §1091 CIK Wash-Sale Groups
Every ticker receives a deterministic `wash_sale_group_id`:
1. If numeric SEC `cik > 0`: `CIK:<zero-padded 10-digit CIK>` (e.g., `GOOG` and `GOOGL` both map to `CIK:0001652044`).
2. Else if multiple tickers share `ticker_root`: `ROOT:<ticker_root>`.
3. Else: `TICKER:<ticker>`.

### 11.3 SIC to 11 GICS Sectors
Mapped via deterministic 4-stage resolution in `sic_to_gics.py`:
1. Flagship mega-cap overrides where legacy SEC SIC disagrees with modern GICS (e.g., `GOOGL`/`META`/`NFLX` → Communication Services, `V`/`MA`/`BRK.B` → Financials, `AMZN`/`TSLA` → Consumer Discretionary, `AMT`/`PLD` → Real Estate).
2. Exact 4-digit SIC overrides (e.g., `6798` REITs → Real Estate, `7375` Internet Platforms → Communication Services, `3674` Semiconductors → Information Technology, `2834`/`2836` Pharma/Biotech → Health Care).
3. Ordered 4-digit SIC band ranges (`0100`–`9999`).
4. Case-insensitive regex keyword fallback on `sic_description + name`, defaulting to `"Industrials"`.

---

## 12. Factor Definitions & Cross-Sectional Standardization

### 12.1 Style Factor Construction

All 10 default style factors (plus optional `Short-Term Reversal`) are constructed end-of-day $t$ from strictly PIT inputs:

| Style Factor | Sub-Descriptors & Weights | Formula / Notes |
| :--- | :--- | :--- |
| **Size** | `LNCAP` (100%) | $\ln(\text{MCap}_{i,t})$ |
| **Beta** | `BETA` (100%) | 63d-HL EWMA beta vs cap-weighted estimation-universe market return, Vasicek-shrunk: $0.70\hat{\beta} + 0.30 \cdot 1.0$, clipped to $[-1.5, 4.5]$ |
| **Momentum** | `RSTR` (100%) | 12-1 month log total return $\sum_{\tau=t-252}^{t-22} \ln(1 + r^{\text{tot}}_{i,\tau})$ (6-1m fallback if 80–120d history) |
| **Residual Volatility** | `HSIGMA` (50%), `DASTD` (30%), `CMRA` (20%) | `HSIGMA`: 63d-HL EWMA std of market-model residuals $r_{i,t} - \beta_{i,t-1} r_{M,t}$; `DASTD`: 42d-HL EWMA std of $r_{i,t}$; `CMRA`: $\ln(\max_{63d} H / \min_{63d} L)$ |
| **Value** | `BTP` (40%), `ETP` (35%), `STP` (25%) | PIT Book Equity / MCap, PIT TTM Net Income / MCap, PIT TTM Revenue / MCap (static `ratios` inverse fallback for ADRs lacking SEC filings) |
| **Profitability** | `ROE` (30%), `ROA` (30%), `GPA` (25%), `OPM` (15%) | PIT TTM NI / Book Equity, TTM NI / Total Assets, Novy-Marx TTM Gross Profit / Total Assets, TTM Operating Income / Revenue |
| **Leverage** | `MLEV` (40%), `BLEV` (35%), `DTOA/DTE` (25%) | Total Debt (`debt_current + long_term_debt`, fallback `total_liabilities`) divided by MCap, Total Assets, and Book Equity |
| **Liquidity** | `STOM` (35%), `STOQ` (25%), `STOA` (20%), `-Amihud` (20%) | $\ln(\text{21d/63d/252d share turnover})$ and $-\ln(\text{63d mean } |r|/\text{dollar volume})$ |
| **Short Interest** | `ln(1+DTC)` (50%), `ln(1+SI%)` (50%) | PIT lagged (+10d) FINRA Days-to-Cover and Short Interest as % of Shares Outstanding |
| **Dividend Yield** | `DTOP` (100%) | Trailing 252-day sum of split-adjusted cash dividends divided by split-adjusted close (fallback `ratios.dividend_yield`), clipped $[0, 0.25]$ |
| **Short-Term Reversal** *(optional)* | `STREV` (100%) | Negative 10d-HL EWMA of recent daily total returns (higher = oversold) |

### 12.2 Cross-Sectional Standardization Pipeline
Style standardization is controlled by `EstimationConfig.descriptor_standardization` (CLI `--descriptor-standardization`):
- **`robust_clip_once` (default):** For every descriptor and day $t$: (1) compute robust centre $\text{med}_t$ and scale $s_t = 1.4826 \cdot \text{MAD}_t$ over $\mathcal{E}_t$ (falling back to equal-weighted standard deviation when $\text{MAD}_t \le 10^{-12}$); (2) clip raw values at $\text{med}_t \pm 3.0 s_t$ for estimation stocks and $\pm 3.5 s_t$ for coverage stocks; (3) impute missing values with the GICS-like sector median of clipped values (fallback: global clipped median); (4) apply a single affine step to cap-weighted mean $0$ and equal-weighted standard deviation $1$ over $\mathcal{E}_t$ with no final clip. Composite factors standardize each sub-descriptor with `robust_clip_once` (without imputation), blend available weights, and standardize the composite once with `robust_clip_once` and imputation.
- **`single_pass` (S1):** Compute cap-weighted mean $\mu_t$ and MAD-protected equal-weighted $\sigma_t$ over $\mathcal{E}_t$, clip $(x_{i,t} - \mu_t)/\sigma_t$ at $\pm 3.0$ (estimation) / $\pm 3.5$ (coverage), impute missing values by sector median, and apply only an additive cap-weighted zero-mean shift (no second division or second clip).
- **`two_pass` (legacy, kept for comparison):** Adds a second standardization by post-clip $\sigma_2$, second clip at $\pm 3.0$ / $\pm 3.5$, and final cap-weighted zero-mean polish. Direct callers of `_cross_sectional_standardize()` without `method=` retain `two_pass` as the function default.

---

## 13. Constrained Cross-Sectional Regression Engine

### 13.1 Model Specification
On each trading day $t$ in the estimation window, lag-1 exposures $B_{t-1}$ predict day-$t$ excess returns $r_t$:

$$r_{i,t} = f_{M,t} + \sum_{k=1}^{11} B^{\text{ind}}_{i,k,t-1} f^{\text{ind}}_{k,t} + \sum_{s=1}^{K_{\text{sty}}} B^{\text{sty}}_{i,s,t-1} f^{\text{sty}}_{s,t} + u_{i,t}$$

Because $\sum_{k=1}^{11} B^{\text{ind}}_{i,k} = 1$ equals the Market intercept, exact collinearity is resolved via the **cap-weighted industry identification constraint**:

$$\sum_{k=1}^{11} W_{k,t-1} f^{\text{ind}}_{k,t} = 0, \qquad W_{k,t-1} = \frac{\sum_{i \in \mathcal{E}_t \cap k} \text{MCap}_{i,t-1}}{\sum_{i \in \mathcal{E}_t} \text{MCap}_{i,t-1}}$$

### 13.2 Exact Restriction Matrix & Huber IRLS Solver
Let $k^*$ be the largest-cap active industry on day $t$. Eliminating $f^{\text{ind}}_{k^*} = -\sum_{k \ne k^*} (W_k / W_{k^*}) f^{\text{ind}}_k$ defines a full-column-rank restriction matrix $R \in \mathbb{R}^{K \times (K-1)}$ such that $f = R\theta$ and $\tilde{B} = B R$.

1. **Base WLS Weights:** $w^{\text{base}}_i \propto \min\left(\sqrt{\text{MCap}_{i,t-1}},\, q_{0.95}\right)$, normalized to $\sum w^{\text{base}}_i = 1$ (prevents mega-caps from dominating while suppressing small-cap noise).
2. **Return Winsorization (Fit Only):** Estimation returns are winsorized cross-sectionally at $\text{median}(r_t) \pm 5.0 \cdot 1.4826 \cdot \text{MAD}(r_t)$.
3. **Huber IRLS (up to 6 iterations):** On iteration $m$, residuals $e_i = r_i - (\tilde{B}\hat{\theta})_i$ give robust scale $s = 1.4826 \cdot \text{MAD}(e)$. Effective weights are updated via:
   $$\psi(e_i) = \min\!\left(1,\, \frac{\delta s}{|e_i|}\right), \quad w_i \propto w^{\text{base}}_i \cdot \psi(e_i), \quad \delta = 3.0$$
4. **Recovery & Sandwich $t$-Statistics:** $\hat{f}_t = R\hat{\theta}$, with heteroskedasticity-consistent sandwich covariance:
   $$\widehat{\text{Cov}}(\hat{f}_t) = \frac{N}{N - P}\, R\, (\tilde{B}^\top W \tilde{B})^{-1} \left(\tilde{B}^\top \text{diag}(w_i^2 e_i^2) \tilde{B}\right) (\tilde{B}^\top W \tilde{B})^{-1} R^\top$$
5. **Coverage Specific Residuals:** Computed for **all coverage stocks** using **unwinsorized** realized returns so specific risk captures genuine idiosyncratic jump risk:
   $$u_{i,t} = r_{i,t} - B_{i,t-1}^\top \hat{f}_t, \quad \forall i \in \mathcal{C}_t$$

---

## 14. Factor Covariance Matrix (`F`) Estimation

Estimated from daily factor returns $f_1, \dots, f_T \in \mathbb{R}^K$ in four stages (`covariance.py`):

### Stage 1: EWMA + Optional Bartlett Newey-West Autocovariance
For half-life $h$, exponential weights are $w_t \propto 2^{-(T-1-t)/h}$ ($\sum w_t = 1$). With demeaned returns $\tilde{f}_t = f_t - \bar{f}$ and lags $L$ (default **`L = 0`** for 1-day risk forecasts; configurable via `--nw-lags` for multi-day horizon scaling):

$$\Sigma_{\text{NW}}(h, L) = \Gamma_0(h) + \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L+1}\right) \left(\Gamma_\ell(h) + \Gamma_\ell(h)^\top\right)$$

Because daily equity market and style factor returns frequently exhibit slight negative lag-1 autocorrelation, setting `newey_west_lags = 0` avoids downward Bartlett volatility shrinkage on 1-day risk forecasts; multi-day horizon callers can configure `--nw-lags` explicitly. The result is symmetrized and projected onto the PSD cone (clipping any negative eigenvalues to `0`).

### Stage 2: Dual-Half-Life Recombination
Volatilities respond quickly while correlations remain stable:
- Fast vols $\sigma_k = \sqrt{\text{diag}(\Sigma_{\text{NW}}(h_{\text{vol}}=42, L))}$.
- Slow PSD correlation matrix $C$ extracted from $\Sigma_{\text{NW}}(h_{\text{corr}}=126, L)$.
- Recombined base covariance: $\Sigma_0 = \text{diag}(\sigma)\, C\, \text{diag}(\sigma)$.

### Stage 3: Eigenfactor Risk Adjustment (ERA; Menchero, Orr & Wang 2011)
Sample/EWMA covariance systematically underestimates the variance of low-variance eigenportfolios (causing long/short optimizers to take excessive hidden bets).

1. Eigendecompose $\Sigma_0 = U_0 \Lambda_0 U_0^\top$ (descending). Identify active non-null modes $\lambda_k > 10^{-9}\lambda_{\max}$ (leaving exact industry-constraint null modes strictly at `0`).
2. Run $M = 600$ seeded Monte Carlo trials drawing synthetic EWMA-weighted factor return histories of length $T_{\text{sim}}$ from $\Lambda_{\text{active}}^{1/2} Z$, re-estimating $\tilde{\Sigma}^{(m)} = \tilde{U}^{(m)} \tilde{\Lambda}^{(m)} \tilde{U}^{(m)\top}$.
3. Compute simulated volatility bias and Menchero-Orr-Wang uplift multiplier ($\alpha = 1.2$):
   $$v_k = \sqrt{\frac{1}{M} \sum_{m=1}^{M} \frac{(\tilde{u}_k^{(m)})^\top \Lambda_{\text{active}} \tilde{u}_k^{(m)}}{\tilde{\lambda}_k^{(m)}}}, \qquad \gamma_k = \text{clip}\!\left(\alpha (v_k - 1) + 1,\; 0.85,\; 2.50\right)$$
4. Reconstruct $\Sigma_{\text{ERA}} = U_0\, \text{diag}(\gamma_k^2 \lambda_{0,k})\, U_0^\top$.

### Stage 4: Volatility Regime Adjustment (VRA)
Using lagged factor volatility forecasts $\hat{\sigma}_{k,t-1}$, compute daily cross-sectional standardized squared factor surprise:

$$B_t^2 = \frac{1}{K_{\text{valid}}} \sum_k \min\!\left(\left(\frac{f_{k,t}}{\hat{\sigma}_{k,t-1}}\right)^2, 25.0\right)$$

Smooth $B_t^2$ with a 21-day EWMA (`14`-day for `short` preset) to obtain $\lambda_{\text{VRA}, t} = \text{clip}(\sqrt{\text{EWMA}(B_t^2)},\, 0.70,\, 1.60)$, and set:

$$F_{\text{daily}} = \lambda_{\text{VRA}, T}^2\, \Sigma_{\text{ERA}}, \qquad F_{\text{annual}} = 252 \cdot F_{\text{daily}}$$

---

## 15. Specific Risk Matrix (`D`) Estimation

Estimated per coverage ticker from daily specific residuals $u_{i,t}$ (`specific_risk.py`):

1. **Empirical EWMA + Newey-West Variance:** For each stock $i$ with $N_{\text{obs}, i} \ge 5$ finite residuals, winsorize single-day extreme jumps at $\text{median} \pm \max(6 \cdot 1.4826 \cdot \text{MAD}, 0.15)$, compute 42d-HL EWMA variance $v_{0,i}$ (`21`-day for `short`), and apply lag-1 Bartlett Newey-West adjustment floored at $\ge 0.5 v_{0,i}$ (prevents negative small-cap bid-ask bounce from collapsing variance).
2. **Bayesian Structural Specific-Risk Prior:** On stocks with $N_{\text{obs}, i} \ge 40$, fit a cross-sectional ridge log-linear model against the latest exposures $B_T$:
   $$\ln(\hat{\sigma}_{u, i}) = \beta_0 + \beta^\top B_{i,T} + \varepsilon_i$$
   Predict $\sigma_{\text{struct}, i} = \exp(\hat{\beta}_0 + \hat{\beta}^\top B_{i,T} + 0.25 \hat{\sigma}_\varepsilon^2)$ for every stock in the coverage universe (including brand-new IPOs with 0 observations).
3. **Bayesian Shrinkage Blending ($\kappa = 60$):**
   $$w_i = \frac{N_{\text{obs}, i}}{N_{\text{obs}, i} + \kappa}, \qquad \sigma_{\text{shrunk}, i} = w_i \hat{\sigma}_{u, i} + (1 - w_i) \sigma_{\text{struct}, i}$$
4. **Specific VRA (Opt-In; Default `use_specific_vra = False`):** Single-stock EWMA specific volatility is kept unclipped by default (`use_specific_vra = False`, $\lambda_{\text{VRA}}^{\text{spec}} = 1.0$) so fat-tailed idiosyncratic jumps are not truncated downward; when enabled, `specific_vra_z2_clip = 25.0` and `specific_vra_min_scale = 0.95` guard against downward tail-clipping bias:
   $$\sigma_{\text{final}, i} = \text{clip}\!\left(\lambda_{\text{VRA}}^{\text{spec}}\, \sigma_{\text{shrunk}, i},\; 10^{-4},\; 0.25\right), \qquad D_{\text{annual}, i} = 252 \cdot \sigma_{\text{final}, i}^2$$

---

## 16. Long/Short Attribution, Tax Substitutes & Short Crowding Math

### 16.1 Exact Euler Volatility Attribution
For any portfolio weight vector $w \in \mathbb{R}^N$ (Long-Only, 130/30, Dollar-Neutral, or Active vector $w - w_b$), let $x = B^\top w$ and $\sigma_p = \sqrt{x^\top F x + w^\top D w}$:

- **Per-Factor Volatility Contribution:** $\text{RC}_k = \dfrac{x_k (F x)_k}{\sigma_p}$
- **Specific Volatility Contribution:** $\text{RC}_{\text{spec}} = \dfrac{w^\top D w}{\sigma_p}$
- **Exact Identity:** $\sum_{k=1}^K \text{RC}_k + \text{RC}_{\text{spec}} = \sigma_p$ (100.0% of total volatility).
- **Per-Asset Marginal & Component Risk:**
  $$\text{MCTR}_i = \underbrace{\frac{(B F x)_i}{\sigma_p}}_{\text{Factor MCTR}} + \underbrace{\frac{D_i w_i}{\sigma_p}}_{\text{Specific MCTR}}, \qquad \text{CTR}_i = w_i \cdot \text{MCTR}_i, \qquad \sum_{i=1}^N \text{CTR}_i = \sigma_p$$

### 16.2 Tax-Loss Harvesting Substitutes (Single & Optimal 2-Stock Basket)
Given target stock $i$ with wash-sale group $g(i)$, every candidate $j$ with $g(j) = g(i)$ is **strictly excluded**.

- **Single-Stock Ex-Ante Tracking Error & Correlation:**
  $$\text{TE}(i, j) = \sqrt{(b_i - b_j)^\top F_{\text{ann}} (b_i - b_j) + D_{\text{ann}, i} + D_{\text{ann}, j}}, \qquad \rho_{i,j} = \frac{b_i^\top F_{\text{ann}} b_j}{\sigma_i \sigma_j}$$
- **Closed-Form Optimal 2-Stock Convex Basket:** Across the top 15 single-stock candidates (skipping pairs sharing a CIK), let $\Delta_1 = b_{j_1} - b_i$, $\Delta_2 = b_{j_2} - b_i$, $a_{11} = \Delta_1^\top F \Delta_1 + D_{j_1}$, $a_{22} = \Delta_2^\top F \Delta_2 + D_{j_2}$, and $a_{12} = \Delta_1^\top F \Delta_2$. The exact TE-minimizing weight $w_1 \in [0.15, 0.85]$ ($w_2 = 1 - w_1$) is:
  $$w_1^* = \text{clip}\!\left(\frac{a_{22} - a_{12}}{a_{11} + a_{22} - 2 a_{12}},\; 0.15,\; 0.85\right)$$

### 16.3 Short Crowding & Squeeze Risk Score
For every stock with FINRA short-interest coverage, cross-sectional percentile ranks $p(\cdot) \in [0, 1]$ are combined into a 0–100 score:

$$\text{CrowdingScore} = 100 \cdot \left(0.40\, p(\text{DTC}) + 0.40\, p(\text{SI\%}) + 0.10\, p(\Delta\text{SI}) + 0.10\, p(\sigma_{\text{spec}})\right)$$

- **Crowded Flag (`is_crowded_short`):** `DTC >= 8.0` **or** `SI% >= 10.0%` (configurable via `high_crowding_dtc`, `high_crowding_si_pct`).
- **Tiers:** `Extreme Squeeze Risk` (`DTC >= 12` or `SI% >= 18%` or `Score >= 92`), `Crowded` (`DTC >= 8` or `SI% >= 10%` or `Score >= 80`), `Elevated` (`Score >= 60`), `Low`.

---

## 17. Out-of-Sample Calibration & Bias-Statistic Validation

Over the trailing `oos_backtest_days` (default `252` trading days; multi-window `oos_windows = (126, 252, 504)` plus covered historical stress windows), `validation.py` evaluates **strictly causal** 1-day-ahead risk forecasts:
- Every day $t$, portfolio weights $w_{p, t-1}$, exposures $B_{t-1}$, specific variances $D_{t-1}$, and VRA scales $\lambda_{t-1}$ use strictly information $\le t-1$ (dual-HL + ERA covariance refreshes causally every 10 trading days on $f_{1:t-1}$).
- Standardized returns $z_{p,t} = r_{p,t} / \hat{\sigma}_{p,t-1}$ yield the **Bias Statistic**:
  $$\text{BiasStat}_p = \text{std}\!\left(z_{p,1}, \dots, z_{p,T_{\text{oos}}}\right)$$
- Under a calibrated risk model, $\mathbb{E}[\text{BiasStat}_p] = 1.0$, with 95% confidence band:
  $$\left[1 - \frac{1.96}{\sqrt{2 T_{\text{oos}}}},\; 1 + \frac{1.96}{\sqrt{2 T_{\text{oos}}}}\right] \approx [0.913,\; 1.087] \text{ for } T_{\text{oos}} = 252,\quad [0.938,\; 1.062] \text{ for } T_{\text{oos}} = 504$$
- Evaluated across **11 diverse portfolios:** Cap-Weighted Market, Equal-Weighted Market, L/S Momentum (Q5−Q1), L/S Value (Q5−Q1), L/S Size (Small−Big), L/S Low vs High Short Interest, Random Beta-Neutral L/S (200 names), Random Long-Only (100 names), Crowded Short Basket (top-decile Short Interest), Low-Prof High-Beta Short (top-decile `Beta - Profitability`), and causal Woodbury MVO Optimizer 130/30 Book (~200 longs + 75 shorts, 21-day rebalance, `±2.5%` single-name cap).
- **Calibrated Desk Short-Tail Total-Risk Add-On (`DeskShortTailAddon`):** `LiveRiskEngine.evaluate_books(..., desk_addon=DeskShortTailAddon.recommended())` scales **total risk (factor + specific)** by `1.09x` (PSD-preserving `diag(m)(B F B^T + D)diag(m)`) on flagged top-decile `Beta - Profitability` short positions for desk limit checks only (reporting `base_total_vol_ann` and `addon_vol_uplift_ann` transparently) while leaving exported `B`, `F`, `D`, and official tracking error strictly untouched.
- **Intraday Regime Alert (`check_regime_alerts`):** Compares `short` vs `medium` `LiveRiskEngine` instances and raises `RegimeAlert` flags whenever `short_vol / medium_vol >= vol_ratio_threshold` (default `1.15x`).

---

## 18. Output Artifacts, Data Dictionary & Configuration Reference

### 18.1 Saved Run Directory Layout (`risk_model/results/<run_id>/`)

| File | Contents & Key Columns |
| :--- | :--- |
| `exposures_B.parquet` | Index: `ticker` ($N$). Columns: `Market`, 11 GICS Sectors, selected Style Factors ($K$). End-of-day $T$ forward-looking exposures. |
| `factor_covariance_F.parquet` | $K \times K$ annualized factor covariance matrix (after Dual-HL NW + ERA + VRA). |
| `factor_covariance_F_pre_era.parquet` | $K \times K$ annualized pre-ERA factor covariance (for ERA impact auditing). |
| `specific_risk_D.parquet` | Index: `ticker`. Columns: `specific_vol_daily`, `specific_vol_annual`, `specific_var_daily`, `specific_var_annual`, `empirical_vol_annual`, `structural_vol_annual`, `shrinkage_weight`, `obs_count`. |
| `asset_metadata.parquet` | Index: `ticker`. Columns: `name`, `cik`, `wash_sale_group_id`, `wash_sale_group_size`, `gics_sector`, `sic_code`, `primary_exchange`, `type`, `last_close`, `market_cap_usd`, `adv_usd_21d`, `raw_beta`, `dividend_yield`, `book_to_price`, `earnings_to_price`, `roe`, `short_interest_shares`, `short_interest_pct_shares`, `days_to_cover`, `short_interest_change_pct`, `crowding_score`, `is_crowded_short`, `crowding_tier`, `in_estimation_universe`, `total_vol_annual`, `factor_vol_annual`, `factor_var_share_pct`, `specific_var_share_pct`. |
| `factor_returns.parquet` | Daily pure factor returns ($T \times K$). |
| `factor_tstats.parquet` | Daily heteroskedasticity-robust sandwich $t$-statistics ($T \times K$). |
| `daily_diagnostics.parquet` | Daily `r2_wls`, `r2_ew`, `n_est`, `n_cov`, `cs_return_dispersion`, `factor_vra_scale`, `specific_vra_scale`. |
| `era_diagnostics.parquet` | `rank`, `eig_raw_ann`, `eig_era_ann`, `vol_bias_v`, `scale_gamma`. |
| `validation_table.parquet` | Per-portfolio OOS Bias Statistics, 95% CI bounds, realized vs forecast annualized vol. |
| `validation_series.parquet` | Daily OOS forecast vol vs 21d realized vol for Market, L/S Momentum, and Beta-Neutral L/S. |
| `factor_quality.parquet` | Per-factor Mean $|t|$, `% Days |t|>2`, annualized return/vol/Sharpe, and Style VIF. |
| `run_summary.json` | Machine-readable run metadata, validation summary, and full serialized configuration. |
| `risk_model_bundle.npz` | Compressed NumPy archive: `tickers`, `factors`, `B`, `F_annual`, `F_daily`, `D_annual`, `D_daily`. |

### 18.2 Complete Configuration Reference (`config.py`)

| Dataclass | Field | Default | Tuning Guidance |
| :--- | :--- | :--- | :--- |
| `IngestConfig` | `lookback_years` | `3` | Increase to `5` for longer backtests (auto-adds +400d warm-up). |
| | `include_adrs` | `True` | Set `False` for strictly US-domiciled common stocks (`CS` only). |
| | `detail_cap` | `4500` | Number of top stocks enriched with SEC SIC details. |
| | `max_workers` | `16` | CLI uses `24` in `run_all.sh`; chunked endpoints cap at 12 workers. |
| `UniverseConfig` | `est_min_market_cap_usd` | `250e6` | Raise (e.g. `1e9`) for large/mid-cap-only factor estimation. |
| | `est_min_adv_usd` | `1e6` | Liquidity floor for estimation regressions. |
| | `est_max_stocks` | `2500` | Cap on daily estimation universe size. |
| | `cov_min_market_cap_usd` | `50e6` | Lower to include micro-caps in coverage exposures `B`/`D`. |
| | `cov_min_adv_usd` | `100e3` | Liquidity floor for coverage universe. |
| | `cov_max_stocks` | `4000` | Maximum covered stocks receiving `B` and `D`. |
| `EstimationConfig` | `style_factors` | 10 default styles | Add `"Short-Term Reversal"` for fast-horizon L/S books. |
| | `use_huber_wls` / `huber_delta` | `True` / `3.0` | Lower delta (e.g. `2.0`) for stricter outlier suppression. |
| | `weight_cap_quantile` | `0.95` | Caps mega-cap WLS weight influence. |
| | `factor_vol_half_life` | `42` | Shorter (`21`) = faster trading horizon; longer (`63`) = slow horizon. |
| | `factor_corr_half_life` | `126` | Keep ≥ 2× `factor_vol_half_life` for stable correlations. |
| | `newey_west_lags` | `0` | `0` for 1-day risk forecasts (avoids negative lag-1 autocorr vol shrinkage); increase only for multi-day horizon scaling. |
| | `use_era` / `era_shrinkage_alpha` | `True` / `1.2` | Critical for Long/Short optimizers; keep `True` (alpha `1.0`–`1.4`). |
| | `specific_vol_half_life` | `42` | Matches factor vol horizon (`21` for `short` preset). |
| | `specific_prior_strength` | `60.0` | Higher value shrinks noisy/young stocks more toward structural prior. |
| | `use_vra` / `use_specific_vra` | `True` / `False` | Factor VRA (`vra_half_life=21`, `factor_vra_z2_clip=25.0`) adapts to regime shifts; Specific VRA off by default to avoid tail-clip deflation. |
| | `high_crowding_dtc` / `high_crowding_si_pct` | `8.0` / `0.10` | Thresholds for `is_crowded_short` warning flags. |
