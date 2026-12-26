# Module 1 Deep Dive: How `risk_model` (`us-risk-model`) Works

This document explains the internal pipeline, quantitative methodology, and standalone input/output workflows of **`risk_model/`** (`us-risk-model`).

> **Notice:** Analytical and quantitative research software only — not tax, legal, or investment advice.

---

## 1. Why a Cross-Sectional Fundamental Factor Model?

Directly estimating a sample covariance matrix across $N \approx 4{,}000$ equities requires $\frac{1}{2} N(N+1) \approx 8 \times 10^6$ pairwise parameters. Whenever $T < N$ (e.g., 250–500 trading days), the sample covariance matrix is singular or severely ill-conditioned, causing portfolio optimizers to concentrate positions into spurious low-eigenvalue noise directions ("error maximization").

`us-risk-model` decomposes the $N \times N$ return covariance matrix $\Sigma$ into a low-dimensional common-factor structure plus diagonal idiosyncratic variance:

$$\Sigma = B F B^\top + D$$

- **$B \in \mathbb{R}^{N \times K}$ (`exposures_B`):** Observed point-in-time stock characteristics standardized cross-sectionally at the end of day $t$ ($1$ Market intercept + $11$ GICS-like sector indicators + $10$ or $11$ continuous style z-scores).
- **$F \in \mathbb{R}^{K \times K}$ (`factor_covariance_F`):** Symmetric positive semi-definite annualized covariance matrix of the $K$ common factor returns.
- **$D = \text{diag}(d_1, \dots, d_N)$ (`specific_risk_D`):** Annualized stock-specific (idiosyncratic) residual variances.

---

## 2. End-to-End 6-Stage Estimation Pipeline

### Stage 1 — Corporate Actions & Point-in-Time (PIT) Accounting (`corporate_actions.py`)

1. **Forward Split-Adjustment of Cash Dividends:** Split-adjusted price feeds normalize historical prices to today's share basis, while raw dividend tables report cash per share on the historical ex-dividend date. Every USD dividend on ex-date $t_{\text{ex}}$ is divided by the cumulative forward split factor $\prod_{s:\, t_s > t_{\text{ex}}} (\text{split\_to}_s / \text{split\_from}_s)$ before computing daily total and excess returns over the 3-month US Treasury rate.
2. **Unadjusted Historical Close (`raw_close`):** Cumulative split factors reconstruct actual historical trading prices so minimum price filters (`$3.00` estimation / `$1.00` coverage) evaluate true trading prices rather than reverse-split-inflated series.
3. **Chronological SEC Filing Assembly (Zero Comparative Overwrite):** SEC 10-Q/10-K payloads frequently bundle prior-year comparative quarters under the current `filing_date`. `build_pit_balance_sheet_events()` and `build_pit_income_statement_events()` maintain per-period state keyed by `period_end` as filings arrive chronologically (`filing_date >= period_end`), computing trailing-twelve-month (TTM) flows from the 4 most recent distinct quarters without ever allowing a comparative row to overwrite current fundamentals.
4. **Causal PIT Market Capitalization Waterfall:** Resolves historical share counts strictly causally per stock-day across available point-in-time filing/reference sources with unit-scale glitch guards, upper/lower ADV sanity bounds, and a coverage-only causal ADV-to-MCap fallback for shareless delisted histories.

### Stage 2 — Dual Universe & SEC CIK Wash-Sale Grouping (`universe.py`, `sic_to_gics.py`)

On every trading day $t$, universe membership uses strictly lag-1 (`t-1`) market cap, price, and 21-day average daily dollar volume (ADV):

- **Estimation Universe ($\mathcal{E}_t$, up to 2,500 stocks):** Higher liquidity/size floors (`>= $250M` MCap, `>= $1M` ADV, `>= $3` raw price) and **deduplicated to one primary share class per SEC CIK** so dual-listed issuers (`GOOGL`/`GOOG`, `BRK.A`/`BRK.B`) are never double-counted in factor regressions.
- **Coverage Universe ($\mathcal{C}_t$, up to 4,000+ stocks):** Broader eligibility (`>= $50M` MCap, `>= $100k` ADV, `>= $1` raw price) retaining **all** share classes, with each security tagged with its deterministic `wash_sale_group_id` (`CIK:<10-digit CIK>`) and mapped from 4-digit SEC SIC codes into **11 GICS-like sectors**.

### Stage 3 — Style Factor Descriptors & Single-Pass Robust Standardization (`descriptors.py`)

Ten default style descriptors (plus optional `Short-Term Reversal` for the `short` preset) are computed causally at day $t$:

| Style Factor | Economic Signal | Construction Summary |
| :--- | :--- | :--- |
| `Size` | Market capitalization | $\ln(\text{MCap}_{i,t})$ |
| `Beta` | Market sensitivity | 63d-HL EWMA beta vs. cap-weighted estimation market return, Vasicek-shrunk ($0.70\hat{\beta} + 0.30$) |
| `Momentum` | Medium-term trend | 12–1 month cumulative log total return (skipping most recent 21 trading days) |
| `Residual Volatility` | Idiosyncratic / tail vol | Blend of 63d-HL market-model residual vol (`50%`), 42d-HL return vol (`30%`), and 63d high/low range (`20%`) |
| `Value` | Fundamental valuation | Composite of PIT Book-to-Price (`40%`), TTM Earnings-to-Price (`35%`), and TTM Sales-to-Price (`25%`) |
| `Profitability` | Operating quality | Composite of PIT ROE (`30%`), ROA (`30%`), Gross Profit / Assets (`25%`), and Operating Margin (`15%`) |
| `Leverage` | Balance-sheet debt | Total debt scaled by Market Cap (`40%`), Total Assets (`35%`), and Book Equity (`25%`) |
| `Liquidity` | Share turnover & illiquidity | 21d/63d/252d log share turnover (`80%`) and negative Amihud illiquidity (`20%`) |
| `Short Interest` | Short crowding | Lagged (`+12` calendar days) FINRA $\ln(1 + \text{DTC})$ (`50%`) and $\ln(1 + \text{SI\%})$ (`50%`) |
| `Dividend Yield` | Cash payout yield | Trailing 252-day split-adjusted cash dividends divided by close price |
| `Short-Term Reversal` | 2-week mean reversion | Negative 10d-HL EWMA of daily total returns *(enabled in `short` preset)* |

**Cross-sectional standardization (`robust_clip_once` default):** Raw descriptor values on day $t$ are clipped around the estimation-universe median at $\pm 3.0 \times 1.4826\,\text{MAD}_t$ ($\pm 3.5$ for coverage-only names), imputed by GICS-like sector median where missing, and affine-standardized once so the **estimation universe has cap-weighted mean $0.0$ and equal-weighted standard deviation $1.0$**. Style factors whose raw pre-imputation coverage falls below `min_factor_coverage = 0.40` on a historical date are dynamically deactivated for that date.

### Stage 4 — Constrained Huber-IRLS Cross-Sectional Regression (`regression.py`)

Because the 11 sector dummy columns sum identically to the Market intercept ($\sum_{k=1}^{11} B^{\text{ind}}_{i,k} = 1$), the daily cross-sectional regression enforces the exact **cap-weighted industry identification constraint**:

$$\sum_{k=1}^{11} W_{k, t-1} f^{\text{ind}}_{k, t} = 0$$

- Solved via an exact full-rank restriction matrix $R \in \mathbb{R}^{K \times (K-1)}$ ($f_t = R \theta_t$) so the linear constraint holds to machine precision without penalty approximations.
- Base WLS weights $w_i \propto \min(\sqrt{\text{MCap}_{i,t-1}}, q_{0.95})$ prevent mega-caps from dominating while controlling micro-cap heteroskedasticity.
- Up to 6 **Huber IRLS** iterations ($\delta = 3.0 \times 1.4826\,\text{MAD}$) down-weight extreme single-stock earnings jumps during factor estimation, while stock-specific residuals $u_{i,t} = r_{i,t} - B_{i,t-1}^\top \hat{f}_t$ are computed on **unwinsorized** returns across all coverage stocks so specific risk captures true jump risk.

### Stage 5 — Factor Covariance Matrix `F` (`covariance.py`)

1. **Dual-Half-Life EWMA:** Combines fast EWMA factor volatilities (`42d` half-life in `medium`, `21d` in `short`) with a slower, stable EWMA factor correlation matrix (`126d` in `medium`, `63d` in `short`), with optional Bartlett Newey-West lag correction (`newey_west_lags = 0` default for 1-day risk forecasts).
2. **Eigenfactor Risk Adjustment (ERA; Menchero, Orr & Wang 2011):** Runs seeded Monte Carlo simulations ($M = 600$) on the non-null eigenspectrum of $\Sigma_0$ to measure and correct the finite-sample downward variance bias of low-volatility eigenportfolios while preserving the exact zero eigenvalue of the industry identification null mode.
3. **Factor Volatility Regime Adjustment (Factor VRA):** Scales $F$ by the EWMA cross-sectional factor surprise multiplier $\lambda_{\text{VRA}, T} \in [0.70, 1.60]$ (`z2_clip = 25.0`), annualized by `252`.

### Stage 6 — Bayesian Structural Specific Risk `D` (`specific_risk.py`)

1. **Empirical EWMA Specific Variance:** Per-stock EWMA variance of daily residuals $u_{i,t}$ (`42d` / `21d` half-life) with lag-1 Bartlett bid-ask bounce floor ($\ge 0.5 v_{0,i}$).
2. **Cross-Sectional Structural Prior & Shrinkage:** Fits a ridge log-linear model $\ln \hat{\sigma}_{u,i} = \beta_0 + \beta^\top B_{i,T} + \varepsilon_i$ across seasoned stocks and shrinks every stock's empirical specific volatility toward its structural prior with weight $w_i = N_{\text{obs},i} / (N_{\text{obs},i} + 60)$, giving recent IPOs and short-history names immediate, well-behaved idiosyncratic risk estimates.

---

## 3. Portfolio Analytics, Live Engine, and Standalone Export

### Live Multi-Account Book Evaluator (`live_engine.py`)
`LiveRiskEngine` pre-caches `(B, F, D)` in contiguous BLAS matrices to evaluate Long, Short, and Total books simultaneously across dozens of accounts in milliseconds — returning total vol, tracking error, ex-ante beta, factor exposures, top component-risk positions, `check_regime_alerts()` (`short_vol / medium_vol >= 1.15`), and opt-in `DeskShortTailAddon` limit checks.

### Retrieving & Exporting Results Standalone

1. **Command Line (`us-risk-model`):**
   ```bash
   # Build offline demo snapshot -> results/demo_run/
   us-risk-model build-demo --run-id demo_run --n-stocks 160 --n-days 280

   # Export CSVs, Parquets, NPZ, and a portfolio risk decomposition in one call
   us-risk-model export \
     --run-dir results/demo_run \
     --output results/demo_export \
     --format all \
     --weights my_portfolio.csv
   ```
2. **Python API (`us_risk_model`):**
   ```python
   from us_risk_model import build_demo_risk_model, decompose_portfolio_risk, export_snapshot_artifacts

   snap = build_demo_risk_model(run_id="api_demo", n_stocks=120, n_days=240)
   report = decompose_portfolio_risk(snap, weights={"GOOGL": 0.5, "MSFT": 0.5, "XOM": -0.3})
   manifest = export_snapshot_artifacts("results/api_demo", "results/api_csv", fmt="csv")
   ```
3. **Interactive Streamlit Workbench (`port 8501`):**
   Launch `./run_dashboard.sh`, click **Build Synthetic Demo Model (Offline)** in the sidebar (or ingest live data), and use **Tab 1** to download `exposures_B.csv`, `factor_covariance_F.csv`, `specific_risk_D.csv`, `asset_metadata.csv`, and `risk_model_bundle.npz`.
