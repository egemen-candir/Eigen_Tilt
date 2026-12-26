# US Equity Portfolio Optimizer — User Manual & Technical Documentation

**Package:** `portfolio-optimizer` (`portfolio_optimizer/`)  
**Engine:** Standalone Conic Factor-Model Portfolio Optimizer (`CVXPY` + `CLARABEL` + `HiGHS`)  
**Risk Model Input Contract:** Consumes any `(B, F, D, metadata)` snapshot in CSV or Parquet format (including built-in `build-demo-risk` or [`us-risk-model`](../../risk_model/docs/MANUAL_AND_TECHNICAL_SPEC.md) snapshots)  
**Target Workflows:** Tax-Aware 130/30 & 140/40 SMAs, Multi-Account Households (Taxable / Joint / IRA), Direct Indexing & Tax-Loss Harvesting, Appreciated-Stock Transitions, Enhanced Indexing, Dollar/Beta-Neutral Long/Short, and Intraday Exception Re-Solves

> **Disclaimer:** This software is an analytical and research tool. It does **not** constitute tax, legal, or investment advice. Consult qualified tax and legal counsel regarding any specific tax situation.

---

## Table of Contents

### Part I — Instruction Manual (How-To Guide)
1. [What This System Does (Plain-English Overview)](#1-what-this-system-does-plain-english-overview)
2. [Prerequisites & Environment Setup](#2-prerequisites--environment-setup)
3. [Quick Start (Run Your First Optimization in 60 Seconds)](#3-quick-start-run-your-first-optimization-in-60-seconds)
4. [Preparing Input Files (CSV Schemas & Templates)](#4-preparing-input-files-csv-schemas--templates)
5. [Step-by-Step Workflow Playbooks](#5-step-by-step-workflow-playbooks)
6. [Web Workbench Walkthrough (Sidebar & All 7 Tabs)](#6-web-workbench-walkthrough-sidebar--all-7-tabs)
7. [CLI Operations Guide](#7-cli-operations-guide)
8. [Python API Recipes (Single Account, Households, Intraday)](#8-python-api-recipes-single-account-households-intraday)
9. [Troubleshooting & Operational FAQ](#9-troubleshooting--operational-faq)

### Part II — Technical Specifications & Quantitative Methodology
10. [System Architecture & Module Map](#10-system-architecture--module-map)
11. [Risk Model Integration Contract & Null-Mode Low-Rank Math](#11-risk-model-integration-contract--null-mode-low-rank-math)
12. [Multi-Term Objective & Strategy Modes](#12-multi-term-objective--strategy-modes)
13. [Two-Sided Tax Lots, §1222 Holding Periods, §1259 Constructive Sales & §1091 Partial Wash Sales](#13-two-sided-tax-lots-1222-holding-periods-1259-constructive-sales--1091-partial-wash-sales)
14. [Transaction Costs, 3/2-Power Market Impact, Net Financing, Borrow & Short Dividends](#14-transaction-costs-32-power-market-impact-net-financing-borrow--short-dividends)
15. [Mandate Constraints, Locates/Recalls, Short Crowding & Elastic Soft Hierarchy](#15-mandate-constraints-locatesrecalls-short-crowding--elastic-soft-hierarchy)
16. [Per-Book Cardinality & Fast Intraday Re-Solve Engine](#16-per-book-cardinality--fast-intraday-re-solve-engine)
17. [Post-Trade Analytics, Woodbury Transfer Coefficient & Implied Alpha](#17-post-trade-analytics-woodbury-transfer-coefficient--implied-alpha)
18. [Output Audit Bundle Data Dictionary & Complete Configuration Reference](#18-output-audit-bundle-data-dictionary--complete-configuration-reference)

---

# PART I — INSTRUCTION MANUAL (HOW-TO GUIDE)

## 1. What This System Does (Plain-English Overview)

The **US Equity Portfolio Optimizer** takes a persisted factor risk model (`risk_model/`) together with your return views, tax lots (both long and short), household account structure, prime-broker locates, and mandate constraints, and computes an execution-ready target portfolio and trade list across the ~4,113-stock US equity coverage universe.

The two sibling packages in this repository split responsibilities cleanly:

1. **`risk_model/` (Port `8501`)** estimates and stores the factor risk model (`B` factor exposures, `F` factor covariance, `D` idiosyncratic variance), groups multi-share-class issuers by SEC CIK (`GOOGL`/`GOOG`, `BRK.A`/`BRK.B`), and computes FINRA short-interest crowding metrics.
2. **`portfolio_optimizer/` (Port `8502`)** consumes those risk snapshots directly (without refitting risk parameters) and solves for target weights, lot-by-lot sales/covers, and household-compliant trades that balance:
   - **Expected return / alpha** (custom CSV, score-to-alpha scaling, or style-factor composite),
   - **Ex-ante risk** (total volatility and active tracking error, split into factor vs. specific risk),
   - **Trading & carrying costs** (linear spreads, 3/2-power market impact, long-extension margin debit, configurable short cash rebate, separate per-name borrow fees, and expected dividends owed on shorts),
   - **Taxes & compliance rules** (long and short tax lots, 40.8% ST / 23.8% LT federal + NIIT defaults, calendar-anniversary holding periods, IRC §1259 constructive-sale blocks across accounts & outside holdings, and 61-day IRS §1091 partial wash-sale disallowance with replacement basis adjustments and IRA-trap alerts), and
   - **Account-sized mandate limits** (per-book long/short name counts, minimum holding weight, GICS-like sector bands, style bounds, liquidity/DTL limits, locate caps, and forced short recalls).

### Built-In Presets (`presets/`)

| Preset | Book Type | Per-Book Limits (Long / Short / Min Wt) | Intended Use |
| :--- | :--- | :--- | :--- |
| `sma_tax_130_30` | `ACTIVE_EXTENSION` | `200L / 75S / 0.15%` | Tax-aware 130/30 SMA with 40.8%/23.8% NIIT rates, net financing (60 bps debit spread), separate borrow fees, short dividends, and §1091/§1259 guards. |
| `sma_tax_140_40` | `ACTIVE_EXTENSION` | `200L / 100S / 0.15%` | Tax-aware 140/40 SMA (`180%` gross, `40%` short cap) with financing, borrow, and crowding controls. |
| `sma_transition` | `LONG_ONLY` | `200L / 0S / 0.15%` | Year-one funding transition from appreciated legacy stock under a `2.0%` realized capital gain budget. |
| `sma_hypothetical_review` | `ACTIVE_EXTENSION` | `200L / 75S / 0.15%` | Prospective client evaluation comparing realized tax cost against tracking error. |
| `sp500_enhanced_index` | `LONG_ONLY` | Uncapped | Top-500 cap proxy, `1.5%` TE cap, `±1.5%` GICS-like sector bands, 3/2-power market impact. |
| `direct_indexing_tlh` | `LONG_ONLY` | Uncapped | Long-only direct indexing & tax-loss harvesting (`1.2%` TE cap, 40.8%/23.8% NIIT rates). |
| `active_extension_130_30` | `ACTIVE_EXTENSION` | Uncapped | Fund-scale 130/30 template (`3.5%` TE cap, 3/2-power market impact). |
| `beta_neutral_ls` | `LONG_SHORT` | Uncapped | Dollar- & beta-neutral L/S (`Net ∈ [-2%, +2%]`, `Beta ∈ [-0.05, +0.05]`, `8%` vol cap). |
| `quality_value_tilt` | `LONG_ONLY` | `100L / 0S / 0.25%` | Concentrated smart-beta factor tilt maximizing Profitability & Value under a `2.5%` TE cap. |

---

## 2. Prerequisites & Isolated Environment Setup

1. **Isolated Python Environment (`portfolio_optimizer/.venv`):**
   ```bash
   cd portfolio_optimizer
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```
   `portfolio-optimizer` runs completely standalone in its own virtual environment (`cvxpy`, `clarabel`, `highspy`, `numpy`, `pandas`, `scipy`, `pyarrow`, `streamlit`, `plotly`, `pyyaml`, `pytest`) with **zero** Python import dependency on `risk_model`.
2. **Risk Model Snapshot Input (3 Options):**
   - **Built-in Offline Synthetic Snapshot:** `portfolio-optimizer build-demo-risk --run-id demo_risk_300 --n-stocks 300` (or click **Generate & Load Synthetic Demo Snapshot (Offline)** in the Streamlit sidebar).
   - **Custom CSV or Parquet Risk Model:** Point `--risk-run <folder>` to any directory containing `exposures_B.{csv,parquet}`, `factor_covariance_F.{csv,parquet}`, `specific_risk_D.{csv,parquet}`, and `asset_metadata.{csv,parquet}`.
   - **Sibling `us-risk-model` Snapshot:** Automatically discovers snapshots saved under `../risk_model/results/` if present.
3. **Interactive Workbenches:**
   - Portfolio Optimizer Workbench: `http://localhost:8502` (`./portfolio_optimizer/run_dashboard.sh`)
   - Optional Sibling Risk Model Workbench: `http://localhost:8501` (`./risk_model/run_dashboard.sh`)

---

## 3. Quick Start (Run Your First Optimization in 60 Seconds)

### Option A — Interactive Web Workbench
1. Start the server:
   ```bash
   cd portfolio_optimizer
   ./run_dashboard.sh
   ```
2. Open **http://localhost:8502** (if no risk snapshot exists yet, click **Generate & Load Synthetic Demo Snapshot (Offline)** in the sidebar).
3. In the left sidebar, pick a **Strategy Preset Recipe** (for example, `sma_tax_130_30 (ACTIVE_EXTENSION)`), click **Load Preset**, adjust **Portfolio NAV ($M)** if desired, and click **Run Optimization**.
4. Review **Tab 2** (risk, return, Euler attribution, and the separate Financing Debit / Short Cash Rebate / Borrow / Short Dividend breakdown) and **Tab 3** (filterable holdings, execution trade blotter, and atomic audit bundle save).

### Option B — Command-Line Solve
```bash
cd portfolio_optimizer
.venv/bin/portfolio-optimizer build-demo-risk --run-id demo_risk_300 --n-stocks 300

# Run tax-aware 130/30 SMA preset (Max 200L / 75S, 0.15% min holding) and export 13-file bundle
.venv/bin/portfolio-optimizer solve \
  --risk-run sample_risk_runs/demo_risk_300 \
  --preset sma_tax_130_30 \
  --init-from-benchmark \
  --nav 5000000 \
  --output results/demo_sma_130_30
```

---

## 4. Preparing Input Files (CSV Schemas & Templates)

All CSV parsers match column aliases case-insensitively, strip `$`, `%`, and commas, report any uncovered tickers, and record SHA-256 input fingerprints in `summary.json`.

### 4.1 Initial Portfolio Holdings CSV
Accepts `weight` (decimal or `%`), `shares`, or `market_value`. Negative values denote short positions.
```csv
ticker,weight
AAPL,0.065
MSFT,0.060
NVDA,0.055
GME,-0.015
```

### 4.2 Custom Benchmark or ETF Holdings CSV
Auto-detects standard ETF downloads (`Symbol`, `Weight (%)`) and normalizes covered names to `1.0`.
```csv
Symbol,Weight (%)
AAPL,7.12%
MSFT,6.48%
NVDA,6.15%
```

### 4.3 Two-Sided Tax Lots CSV (Long & Short Lots)
Include a non-blank `lot_id` on every row (required), `ticker`, `side` (`LONG` or `SHORT`; negative `shares` also auto-detects `SHORT`), `shares` or `weight`, `cost_basis` (or `open_price` for shorts), and `acquired_date` (or `open_date`). Optional columns: `acquired_time` (time of day, `HH:MM` or `HH:MM:SS`, used to order same-day replacements), `account_id`, `wash_sale_adjusted`, and `consumed_as_replacement`.
```csv
lot_id,ticker,side,shares,cost_basis,acquired_date,acquired_time
L_GOOGL_1,GOOGL,LONG,1200,315.50,2026-08-15,09:35:00
L_GOOGL_2,GOOGL,LONG,1500,142.00,2023-04-10,14:10:00
S_TSLA_1,TSLA,SHORT,300,210.00,2026-07-01,10:00:00
S_NVDA_1,NVDA,SHORT,600,140.00,2026-06-15,15:45:00
```
- **`account_id` rules:** If an `account_id` column is present, every row must have a non-blank value (NaN, `None`, or empty/whitespace raises `ValueError`). When omitted in a single-account run, all rows belong to the run's `account_id`.
- **Pre-split rule for partly used purchases:** `wash_sale_adjusted` and `consumed_as_replacement` mark an entire row as already used as a wash-sale replacement. A partly used purchase must be supplied as two rows: the used portion flagged (`TRUE` / `1`) and the unused portion unflagged (`FALSE` / `0` / blank).
- **Same-day timestamps:** Replacements are ordered by `(acquired_date, acquired_time, account_id, lot_id)`. When a loss's matched shares end partway through two or more replacements with the same `acquired_date` and any of them lacks a time, the run raises `ValueError` (if the loss consumes all of them fully, no error is raised).
- **Unified Boolean values:** All flag columns (`wash_sale_adjusted`, `consumed_as_replacement`, `is_synthetic_demo`, `still_held`, `recall`) accept Booleans, numeric `1`/`1.0` (true) and `0`/`0.0` (false), and case/space-insensitive strings `true`/`t`/`yes`/`y`/`1`/`1.0` (true) and `false`/`f`/`no`/`n`/`0`/`0.0` (false); `recall` also accepts `recall`/`recalled`. Blank/missing values take the column default (`false`, except `still_held` below). Any other value (such as `2` or `-1`) raises `ValueError`.

### 4.4 Recent 30-Day Household Trades CSV (Complete 61-Day §1091 Matching)
Used for both 30-day **before** partial wash-sale share matching (including IRA trap detection) and 30-day **after** lockouts across long and short positions.
```csv
ticker,trade_date,trade_time,side,shares,price,account_id,account_type,lot_id,still_held
GOOG,2026-11-10,09:40:00,BUY,100,260.00,JOINT_01,JOINT,GOOG_REP_1,TRUE
BRK.A,2026-11-12,11:15:00,SELL_LOSS,5,850000.00,TAX_01,TAXABLE,BRK_L1,FALSE
MSFT,2026-11-08,13:20:00,BUY,50,480.00,IRA_01,IRA,IRA_MSFT_1,TRUE
AMD,2026-11-06,15:05:00,SHORT_COVER_LOSS,400,155.00,TAX_01,TAXABLE,AMD_S1,FALSE
```
Supported `side` values: `BUY`, `SELL` (ordinary long sale §1091(e)(1) trigger), `SELL_LOSS`, `SHORT_OPEN`, `SHORT_COVER_LOSS`. Optional columns: `trade_time` (`HH:MM` or `HH:MM:SS`), `wash_sale_adjusted`, `consumed_as_replacement`. (Simple `ticker,sale_date` files remain supported via `--recent-loss-sales` in single-account runs.)
- **`account_id` rules:** Household-level `recent_trades` and `recent_loss_sales` must include an `account_id` column with a non-blank value on every row (checked before any account is solved; external account IDs are allowed). In single-account runs, omitting the `account_id` column assigns rows to the run's account, while a present column with any blank/NaN value raises `ValueError`.
- **`lot_id` and ledger precedence:** A `BUY` or `SHORT_OPEN` row may omit `lot_id` only for a purchase not present in the tax-lot file; if an id-less row matches a held lot on `(account_id, ticker, side, date)`, the run raises `ValueError`. When a history row's `(account_id, base_acquisition_lot_id(lot_id))` (including `<lot_id>__WSADJ_<account>` rows) names a purchase already in that account's tax-lot ledger, the ledger's own rows stand for that purchase (using the ledger's `lot_id`, basis, acquired date, flags, and time).
- **Pre-split & Boolean rules:** `wash_sale_adjusted` and `consumed_as_replacement` mark an entire row as already used (pre-split partly used purchases into two rows). Flag columns follow the unified Boolean rules above; for `still_held`, an absent column defaults to `true`, while a blank cell in a present column reads `false`.

### 4.5 Short Locates & Recalls CSV
Sets per-name maximum short availability, forces full cover on recalled names (`recall=TRUE`), and optionally overrides the crowding-tier borrow fee model per ticker.
```csv
ticker,max_short_usd,recall,borrow_bps
GME,50000,FALSE,950
AMC,0,TRUE,1200
AAPL,500000,FALSE,25
```
*(You may supply `max_short_shares` or `max_short_weight` instead of `max_short_usd`.)*

### 4.6 Alpha, Score, Restrictions & Custom TC CSVs
- **Alpha:** `ticker,alpha` (annual decimal) or `ticker,alpha_bps`.
- **Score:** `ticker,score` (scaled via $\alpha_i = \text{IC}\cdot\sigma_i\cdot z_i$).
- **Restrictions:** `ticker,restriction,min_weight,max_weight,locked_weight` where `restriction` is `excluded`, `do_not_buy`, `do_not_sell`, `do_not_short`, or `no_trade`.
- **Custom Linear TC:** `ticker,tc_bps`.

---

## 5. Step-by-Step Workflow Playbooks

### Playbook A — Running a Tax-Aware 130/30 or 140/40 SMA Rebalance
1. Load **`sma_tax_130_30`** (`200L / 75S / 0.15%`) or **`sma_tax_140_40`** (`200L / 100S / 0.15%`).
2. Upload your two-sided **Tax Lots CSV** (both `LONG` and `SHORT` lots), **Recent 30d Household Trades CSV**, and **Short Locates & Recalls CSV**.
3. In **Tab 1**, check **Net Financing** (`Reference Rate`, `Debit Spread` at `60` or `152` bps, `Rebate Spread` or `No Short Rebate`), confirm `Short Borrow Fee (Separate)` and `Short Dividends Owed` are enabled, and verify `40.8% ST / 23.8% LT` rates and `§1259 Constructive-Sale Guard`.
4. Click **Run Optimization**.
5. In **Tab 2**, inspect the separate **Financing Debit Paid**, **Short Cash Rebate Earned**, **Short Borrow Paid**, and **Short Dividends Owed** cards alongside Risk and Tax Alpha.
6. In **Tab 4**, confirm zero §1091/§1259 violations, check any **Wash-Sale Partial Disallowance & Replacement Basis Adjustments**, review any **IRA Permanent Disallowance Exceptions**, and download `tax_lots_trades.csv`, `wash_sale_lockout_30d.csv`, and `wash_sale_basis_adjustments.csv`.

### Playbook B — Funding Transition from Appreciated Stock (`sma_transition`)
1. Load **`sma_transition`** (year-one Long-Only: `200L / 0S / 0.15%`, `2.0%` realized capital gain budget).
2. Upload the client's legacy appreciated **Tax Lots CSV** and click **Run Optimization**.
3. Open **Tab 6 (`Efficient Frontier & Trade-Off Explorer`)**, choose **Sweep Parameter = `Max Realized Gain (% NAV)`** from `0.00` to `0.05`, and run a sweep to show the client the exact curve of **Realized Tax Cost vs. Active Tracking Error** (or load `sma_hypothetical_review` for a 130/30 prospective review).

### Playbook C — Multi-Account Household Solve (Taxable + Joint + IRA)
Use `solve_household()` in Python (see Section 8, Recipe B). The engine automatically orders accounts **Taxable → Joint → IRA**, passes every appreciated long/short holding (including fixed outside holdings) into the §1259 constructive-sale guard, passes every taxable loss harvest into the IRA's 30-day no-buy list (preventing IRA wash-sale traps), scales `loss_benefit_multiplier` from household outside realized gains vs. loss carryforward, and aggregates the household tax audit and basis-adjustment ledger.

### Playbook D — Fast Intraday Exception Re-Solve
Use `IntradaySessionManager` (see Section 8, Recipe C) when a live exception fires (e.g., short recall, gross-exposure breach, or short squeeze). It keeps the daily risk model fixed, slices to a reduced universe (`current holdings + affected/recalled tickers + top candidate pool`), solves in `< 0.5s`, enforces per-account rate limiting (`min_interval_seconds`), and returns an `IntradayProposal` detailing each proposed trade's tax cost, trading cost, marginal risk change, and post-trade binding constraints.

---

## 6. Web Workbench Walkthrough (Sidebar & All 7 Tabs)

- **Sidebar:** Risk model selector, preset loader/JSON uploader, Book Type / Objective Mode / NAV / Benchmark selectors, CSV uploaders (Benchmark, Initial Holdings, Tax Lots + Demo Multi-Lot generator, Recent 30d Loss Sales, Recent 30d Household Trades, Locates & Recalls, Alpha, Scores, Restrictions, TC, Borrow), and **Run Optimization**.
- **Tab 1 (`Strategy & Constraints Setup`):** Objective risk aversions, style-factor composite alpha builder, TC/MI/Borrow/Short Dividends, Net Financing controls (reference rate, 60/152 bps debit spread, rebate spread / no-rebate), book & risk caps, 11 GICS-like sector & style factor tables, liquidity & crowding caps, tax/§1233/§1259/§1091 toggles, per-book cardinality (`Max Long Names`, `Max Short Names`, `Min Holding Wt`), and Hard/Soft constraint priorities.
- **Tab 2 (`Portfolio Summary & Risk Attribution`):** Top KPI cards, dedicated Financing & Carrying Cost breakdown row (`Debit Paid`, `Rebate Earned`, `Borrow Paid`, `Short Dividends`, `Net Financing + Borrow`), `us_risk_model` reconciliation check (`< 1e-6`), Euler risk bar chart, Implied vs. Input Alpha scatter, Active Style & GICS-like Sector charts, and Before/After/Benchmark summary table.
- **Tab 3 (`Holdings & Trade Blotter`):** CSV/JSON downloads, **Save Full Audit Bundle**, filterable Trade Blotter + Top-25 Trade Notional/% ADV chart, and filterable Holdings table.
- **Tab 4 (`Tax-Lot & IRS §1091 Wash-Sale Center`):** Embedded ST/LT gain/loss histogram, IRS §1091/§1259 compliance banner, Review Desk Exceptions table (IRA traps), realized ST/LT/Disallowed/Tax Alpha KPIs, downloadable Lot-by-Lot Schedule, Partial-Disallowance Basis Adjustment Ledger, Active 30-Day Lockouts, and live IRS-safe substitute finder (`us_risk_model.find_tax_loss_substitutes`).
- **Tab 5 (`Constraints, Shadow Prices & Diagnostics`):** Transfer Coefficient gauge, solver/audit fingerprints, filterable Constraint & Dual Shadow Price report (including §1259 constructive-sale blocks and forced recalls with exact reasons), and DTL vs. FINRA DTC crowding stress scatter.
- **Tab 6 (`Efficient Frontier & Trade-Off Explorer`):** Interactive curve sweeper across 7 parameters with selectable frontier point inspector and CSV export.
- **Tab 7 (`Presets & Saved Runs Compare`):** Built-in preset table (showing per-book long/short limits) and side-by-side comparison of any two saved bundles in `results/`.

---

## 7. CLI Operations Guide

```bash
cd portfolio_optimizer
OPT_BIN=.venv/bin/portfolio-optimizer

$OPT_BIN build-demo-risk --run-id demo_risk_300 --n-stocks 300
$OPT_BIN inspect-presets
$OPT_BIN solve --risk-run sample_risk_runs/demo_risk_300 --preset sma_tax_130_30 --nav 5000000 --lots lots.csv --recent-trades trades_30d.csv --locates locates.csv
$OPT_BIN frontier --risk-run sample_risk_runs/demo_risk_300 --preset sma_transition --sweep tax_gain_budget --min 0.0 --max 0.05 --points 8 --output results/transition_frontier.csv
$OPT_BIN dashboard --port 8502
```

---

## 8. Python API Recipes (Single Account, Households, Intraday)

### Recipe A — Single-Account Tax-Aware 130/30 SMA with Locates & Net Financing
```python
from pathlib import Path
from portfolio_optimizer import (
    DEFAULT_PRESETS_DIR, OptimizationConfig, load_risk_model,
    parse_locate_csv, parse_recent_trades_csv, run_optimization, save_optimization_bundle,
)

rd = load_risk_model(Path("risk_model/results/us_risk_medium_latest"))
cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
cfg.costs.debit_spread_bps = 152.0   # Retail/SMA debit spread scenario
cfg.costs.no_short_rebate = True     # No-rebate scenario

loc = parse_locate_csv(Path("locates.csv"), rd, cfg.nav_usd)
recent_tr, _ = parse_recent_trades_csv(Path("recent_trades.csv"))

res = run_optimization(
    rd, cfg,
    tax_lots=Path("tax_lots.csv"),
    recent_trades=recent_tr,
    custom_borrow=loc["borrow_rates"],
    locate_caps=loc["locate_caps"],
    recalled_tickers=loc["recalled_tickers"],
)
print(f"Financing Debit: {res.kpis['financing_debit_bps']:.1f} bps | Rebate: +{res.kpis['financing_rebate_bps']:.1f} bps | Borrow: {res.kpis['borrow_cost_bps']:.1f} bps | Div: {res.kpis['short_dividend_bps']:.1f} bps")
save_optimization_bundle(res)
```

### Recipe B — Multi-Account Household (Taxable + Joint + IRA + Outside Holding)
```python
from portfolio_optimizer import (
    AccountSpec, AccountType, DEFAULT_PRESETS_DIR, HouseholdSpec,
    OptimizationConfig, OutsideHolding, load_risk_model, solve_household,
)

rd = load_risk_model("risk_model/results/us_risk_medium_latest")
cfg_sma = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
cfg_ira = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sp500_enhanced_index.json")

hh = HouseholdSpec(
    household_id="HH_SMITH",
    accounts=[
        AccountSpec("TAX_01", "Individual 130/30", AccountType.TAXABLE, 5_000_000.0, cfg_sma, tax_lots="tax_lots.csv"),
        AccountSpec("IRA_01", "Traditional IRA", AccountType.IRA, 1_200_000.0, cfg_ira),
    ],
    outside_holdings=[
        OutsideHolding(ticker="GOOGL", shares=500, cost_basis=120.0, side="LONG", account_label="COMPANY_PLAN"),
    ],
    outside_realized_st_gain_usd=180_000.0,
    loss_carryforward_usd=0.0,
)
hh_res = solve_household(rd, hh)
print("Solve order:", hh_res.solve_order, "| Audit passed:", hh_res.audit_passed)
print(hh_res.account_summary_df)
```

### Recipe C — Intraday Exception Re-Solve (Short Recall + Rate Limit)
```python
from portfolio_optimizer import (
    DEFAULT_PRESETS_DIR, IntradaySessionManager, IntradayTrigger,
    OptimizationConfig, load_risk_model,
)

rd = load_risk_model("risk_model/results/us_risk_medium_latest")
cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_tax_130_30.json")
mgr = IntradaySessionManager(rd)

proposal = mgr.propose(
    account_id="TAX_01",
    cfg=cfg,
    trigger=IntradayTrigger("RECALL", "Prime broker recall on NVDA short", affected_tickers=["NVDA"]),
    initial_weights=current_weights,
    recalled_tickers=["NVDA"],
)
print(f"Solved in {proposal.solve_time_sec:.3f}s on {proposal.reduced_universe_size} stocks")
print(proposal.trades_proposal_df.head())
```

---

## 9. Troubleshooting & Operational FAQ

- **How does partial wash-sale disallowance work when a replacement purchase occurred in the prior 30 days?**  
  By default (`hard_block_prior_30d_buys=False`), selling a loss lot of $Q$ shares when the household holds $R$ replacement shares bought in the prior 30 days disallows only $\min(Q, R)$ shares (earliest replacement lots matched first). The optimizer credits tax alpha only on the allowed excess $\max(Q - R, 0)$, never zeroing an entire lot unnecessarily, and records the disallowed loss as a basis step-up and tacked holding period on the replacement lot in `wash_sale_basis_adjustments.csv`. If the replacement lot sits inside an IRA, immediate tax benefit is zero and a high-severity Review Desk Exception is raised (*loss permanently disallowed* under Rev. Rul. 2008-5).
- **Why are Financing Debit, Short Cash Rebate, and Borrow Fees shown separately?**  
  Margin debit (`ref_rate + debit_spread`), short cash rebate (`max(0, ref_rate - rebate_spread)` or `0` in no-rebate SMAs), and per-name stock borrow fees (general collateral vs. specials) are distinct economic lines. Charging borrow separately from the cash rebate avoids double-netting and makes the true client carrying cost transparent.
- **Why did a short get blocked even though it wasn't on my exclusion list?**  
  Check `constraints_report.csv` (Tab 5) for `group == "constructive_sale"` (an appreciated long lot in the same SEC CIK exists in another account or outside holding under IRC §1259), `group == "recall"` (forced cover), or `block_extreme_squeeze_shorts`.
- **How do I run all automated tests?**  
  ```bash
  cd portfolio_optimizer
  .venv/bin/pytest tests -v
  ```

---
---

# PART II — TECHNICAL SPECIFICATIONS & QUANTITATIVE METHODOLOGY

## 10. System Architecture & Module Map

```mermaid
flowchart TD
    RM["us_risk_model Snapshot<br/>(B, F, D, Metadata, SEC CIK Groups, FINRA Crowding)"]
    DL["data_loader.py<br/>PSD Root L, Subset Slicer, Proxy Benchmarks,<br/>CSV Parsers (Lots, Locates, Recent Trades, ETF)"]
    AE["alpha_engine.py<br/>Custom Alpha, Score-to-Alpha,<br/>Factor Composite & OLS Neutralization"]
    TE["tax_engine.py<br/>Two-Sided Lots, §1222 Anniversary, §1259 Guard,<br/>61d §1091 Partial Disallowance & Basis Ledger"]
    HH["household.py<br/>Sequential Household Orchestrator<br/>(Taxable -> Joint -> IRA, Shared Tax State)"]
    SOL["solver.py & cardinality.py<br/>Low-Rank CVXPY/CLARABEL Conic Engine,<br/>Net Financing, Per-Book Polish & HiGHS MIP"]
    ID["intraday.py<br/>Reduced-Universe Fast Re-Solve,<br/>IntradayProposal & Per-Account Rate Limit"]
    ANA["analytics.py, frontier.py & export.py<br/>Euler Attribution, Woodbury TC, Shadow Prices,<br/>Trade Blotter, Frontiers & Atomic Bundles"]
    UI["app.py & cli.py<br/>7-Tab Streamlit Workbench (Port 8502) & CLI"]

    RM --> DL
    DL --> AE --> SOL
    DL --> TE --> SOL
    HH --> SOL
    ID --> SOL
    SOL --> ANA --> UI
```

---

## 11. Risk Model Integration Contract & Null-Mode Low-Rank Math

Because cross-sectional factor regressions enforce the cap-weighted industry identification constraint $\sum_{k=1}^{11} W_k f_k^{\text{ind}} = 0$, $F$ is PSD and may contain an exact zero eigenvalue. `factor_psd_root(F)` uses symmetric eigendecomposition (never direct Cholesky):

$$F_{\text{sym}} = \frac{1}{2}(F + F^\top) = Q \Lambda Q^\top, \qquad \mathcal{K}_+ = \{k : \lambda_k > 10^{-12} \max(\lambda_{\max}, 10^{-12})\}$$

$$L = Q_{:, \mathcal{K}_+} \Lambda_{\mathcal{K}_+}^{1/2} \in \mathbb{R}^{K \times r}, \qquad G = L^\top B^\top \in \mathbb{R}^{r \times N}$$

Auxiliary variables $f_{\text{tot}} = G w \in \mathbb{R}^r$ and $f_{\text{act}} = G(w - w_b) \in \mathbb{R}^r$ produce a strictly diagonal quadratic Hessian ($r + N$ nonzeros) and sparse SOCP risk cones:

$$\left\|\begin{bmatrix} f_{\text{act}} \\ \sqrt{D}\odot(w - w_b) \end{bmatrix}\right\|_2 \le \text{TE}_{\max}, \qquad \left\|\begin{bmatrix} f_{\text{tot}} \\ \sqrt{D}\odot w \end{bmatrix}\right\|_2 \le \sigma_{\max}$$

Zero-width box bounds ($u_i = 0$) are emitted as exact linear equalities ($w_i^+ = 0$) rather than degenerate $0 \le w_i^+ \le 0$ inequalities to preserve interior-point convergence in `CLARABEL`.

---

## 12. Multi-Term Objective & Strategy Modes

With $w = w^+ - w^-$ ($w^+, w^- \ge 0$) and $\Delta w = w - w_0 = u^+ - u^-$ ($u^+, u^- \ge 0$):

$$\max \; \alpha_{\text{eff}}^\top w - \lambda_{\text{tot},F}\|f_{\text{tot}}\|_2^2 - \lambda_{\text{tot},S}\|\sqrt{D}\odot w\|_2^2 - \lambda_{\text{act},F}\|f_{\text{act}}\|_2^2 - \lambda_{\text{act},S}\|\sqrt{D}\odot w_a\|_2^2 - c_{\text{av}}(\text{TC} + \text{MI}) - \text{NetFin} - r_{\text{borrow}}^\top w^- - d_{\text{div}}^\top w^- - \gamma_{\text{tax}}\,\text{TaxCost} - \sum_j \rho_j \xi_j$$

Supported `ObjectiveMode` values: `ALPHA_MAX`, `MIN_TE`, `MIN_VOL`, `MAX_IR` / `MAX_SHARPE` (exact Charnes-Cooper fractional SOCP when homogeneous, 1D ratio search when non-homogeneous), `FACTOR_TILT`, and `TAX_LOSS_HARVEST`.

---

## 13. Two-Sided Tax Lots, §1222 Holding Periods, §1259 Constructive Sales & §1091 Partial Wash Sales

### 13.1 Exact IRC §1222 / Rev. Rul. 66-7 Holding Period
Long-term status requires holding strictly past the 1-year calendar anniversary date (counted from the day after acquisition):
- Standard: `anniversary(y, m, d) = date(y + 1, m, d)`; Long-Term iff `sale_date > anniversary_date`.
- Month-end rule (Rev. Rul. 66-7; *Caspe v. United States*, 694 F.2d 1116): a lot acquired on the last day of a month reaches its 1-year anniversary on the last day of that same month one year later — both `2024-02-29 → 2025-02-28` and `2023-02-28 → 2024-02-29` remain Short-Term through the February month-end anniversary and become Long-Term on `Mar 1` (`T-13e`–`T-13g`).
- Default federal + 3.8% NIIT rates: `st_tax_rate = 0.408` (`37% + 3.8%`), `lt_tax_rate = 0.238` (`20% + 3.8%`), plus optional `state_tax_rate`.

### 13.2 Two-Sided Long & Short Tax Lots (IRC §1233)
- **Long lots:** $s_\ell \in [0, w_{0,\ell}^+]$, $g_\ell^{\text{long}} = (P_i - c_\ell)/P_i$, balance $w_i^+ = w_{0,i}^+ - (A_{\text{long}} s)_i + b_i$.
- **Short lots:** $c_\ell \in [0, w_{0,\ell}^-]$, $g_\ell^{\text{short}} = (P_{0,\ell} - P_i)/P_i$ (stock rally $P_i > P_{0,\ell} \implies g_\ell^{\text{short}} < 0$, harvestable short loss), balance $w_i^- = w_{0,i}^- - (A_{\text{short}} c)_i + \text{sh}^{\text{new}}_i$ with $u_i^+ \ge (A_{\text{short}} c)_i$ and $u_i^- \ge \text{sh}^{\text{new}}_i$.
- Short-sale covers are modeled as Short-Term (`ST`) under Treas. Reg. §1.1233-1(a)(3)–(4) assuming newly purchased cover shares are delivered and no historic IRC §1233(d) overlap existed when the short was opened (the earlier `short_gain_always_st=False` path was removed under `statutory` once simultaneous long/short CIK overlaps were blocked symmetrically across the household).

### 13.3 Symmetric Household IRC §1233 / §1259 Long/Short CIK Guard (`statutory`)
Any held lot (`shares > 0`, whether at a gain, flat, or loss) in CIK group $g$ across any household account or outside holding enforces a symmetric hard lock:
- Any held long in CIK $g$ $\implies \text{sh}^{\text{new}}_j = 0$ for all $j \in g$ across the household (prevents §1259 constructive sales and §1233(b)/(d) overlaps).
- Any held short in CIK $g$ $\implies b_j = 0$ for all $j \in g$ across the household (while still permitting the short-holding account to cover its short).
Every blocked ticker and its triggering lot/account is recorded under `group="constructive_sale"` in `constraints_report.csv`.

### 13.4 Complete 61-Day IRS §1091 Partial Disallowance & IRA Trap (`statutory`)
1. **30-Day After Lookback & Same-Rebalance Guard:** Prior 30-day long loss sales block buys (`b_j = 0`) across the entire CIK group; prior 30-day short loss covers block new shorts (`sh_new_j = 0`) across the entire CIK group; same-rebalance conflicts resolve monotonically (`TWO_PASS_CONVEX` or `EXACT_MIP`).
2. **30-Day Before Partial Disallowance (`hard_block_prior_30d_buys=False` default):** For each loss lot sold of $Q$ shares against earliest-acquired still-held replacement lots totaling $R$ shares in `[t-30, t]` across the household:
   - Disallowed shares: $Q_{\text{dis}} = \min(Q, R)$ (receives zero immediate tax benefit).
   - Allowed shares: $Q_{\text{all}} = \max(0, Q - R)$ (receives full statutory tax benefit).
   - **Exact Per-Lot Binary MILP + Conic Polish (both `TWO_PASS_CONVEX` and `EXACT_MIP`):** Because `HiGHS` solves linear MILPs (not cone constraints), conflicted partial loss lots are resolved in a small linear `HiGHS` MILP with one binary $z_\ell \in \{0, 1\}$ per lot modeling exact $\text{rate} \times \max(0, s_\ell - r_\ell)$, then fixed to their active piece ($z_\ell = 1 \Rightarrow s_\ell \ge r_\ell$ with exact $\tau|\ell|(s_\ell - r_\ell)$; $z_\ell = 0 \Rightarrow s_\ell \le r_\ell$ with zero benefit) and polished in `CLARABEL`. If `conflicted_lot_count > partial_disallowance_max_mip_lots` (default `25`) or the MILP exceeds `partial_disallowance_mip_time_limit_sec` (default `5.0s`), the optimizer falls back to conservative zero immediate tax benefit on those lots and logs the fallback + non-re-solving objective-vs-exact gap diagnostic in `tax_audit`, `kpis`/`summary.json`, and `warnings`.
   - Taxable replacement lot adjustment: `adjusted_cost_basis = original_cost_basis + loss_per_share` (long) or `original_cost_basis - loss_per_share` (short, unclipped to conserve deferred loss; non-positive adjusted open prices are preserved on re-import when `wash_sale_adjusted=True`), with holding period tacked by `source_holding_days` in `wash_sale_basis_adjustments.csv`.
   - IRA / tax-exempt replacement lot (Rev. Rul. 2008-5): `permanent_disallowance = True`, zero basis step-up, and high-severity `IRA_WASH_SALE_PERMANENT_DISALLOWANCE` exception in `review_desk_exceptions.csv`.

### 13.5 Limits and assumptions
All tax tables, objective values, and audit reports produced by this engine are **analytical estimates only and do not constitute tax or legal advice**. Specifically: (1) short-sale covers are classified as Short-Term assuming newly purchased cover delivery and no historic IRC §1233(d) overlap when the short was originally opened; (2) SEC `CIK` (`wash_sale_group_id`) is a conservative issuer-group policy proxy rather than the legal facts-and-circumstances test for substantially identical securities in IRS Publication 550, unmapped outside holdings are skipped, and beneficial-owner allocation across joint/outside accounts is not modeled; (3) Rev. Rul. 2008-5 permanent-disallowance handling is extended uniformly across `IRA`, `ROTH_IRA`, and `TAX_EXEMPT` account types as a conservative model assumption; (4) explicit `term` values supplied in input CSVs are honored as trusted overrides (e.g., for IRC §1223 tacked or inherited holding periods) without independent legal validation; and (5) single-rebalance lockouts do not prove future 30-day compliance across external accounts, and while reported tax liability (`net_tax_liability_usd`) applies IRC §1222 ST/LT character netting alongside the labelled marginal-rate objective convention (`modeled_marginal_tax_value_usd`), IRC §1211 capital-loss limits, income/NIIT thresholds, and IRC §1212 carryover character are not modeled.

---

## 14. Transaction Costs, 3/2-Power Market Impact, Net Financing, Borrow & Short Dividends

- **Linear TC:** Flat bps, custom CSV, or liquidity spread proxy $\text{base} + \text{coeff}/\sqrt{\max(\text{ADV}_i, \text{ADV}_{\text{floor}})}$.
- **3/2-Power Market Impact:** Fractional NAV impact is $\kappa \sigma_{\text{daily}, i}\sqrt{\text{NAV}/\max(\text{ADV}_i, \text{ADV}_{\text{floor}})}\,(u_i^+ + u_i^-)^{3/2}$ via native `CLARABEL` 3D power cones on tradable names (`mi_coeff > 1e-6`). For dollar trade $q_i$, this equals dollar impact $\kappa \sigma_{\text{daily}, i}q_i\sqrt{q_i/\max(\text{ADV}_i,\text{ADV}_{\text{floor}})}$ divided by NAV.
- **Net Financing (Convex & Non-Double-Counted):**
  - Debit rate: $r_{\text{debit}} = r_{\text{ref}} + \text{debit\_spread}$ (scenarios: `60 bps`, `152 bps`).
  - Short cash rebate rate: $r_{\text{rebate}} = 0$ if `no_short_rebate=True`, else $\max(0,\; r_{\text{ref}} - \text{rebate\_spread})$.
  - Net financing cost in objective:
    $$\text{NetFin}(w^+, w^-) = \underbrace{r_{\text{debit}} \max\!\left(\sum_i w_i^+ - 1,\, 0\right)}_{\text{Debit Paid (full debit rate on net leverage > 100\%)}} - \underbrace{r_{\text{rebate}} \sum_i w_i^-}_{\text{Short Cash Rebate Earned}}$$
- **Separate Borrow Fee & Short Dividends:**
  - Borrow Paid: $\sum_i r_i^{\text{borrow}} w_i^-$ (crowding-tier model or locate/borrow CSV override; never netted inside `rebate_rate`).
  - Short Dividends Owed: $\sum_i y_i^{\text{div}} w_i^-$ from `asset_metadata["dividend_yield"]`.

---

## 15. Mandate Constraints, Locates/Recalls, Short Crowding & Elastic Soft Hierarchy

- **Locate Availability & Forced Recalls:** Per-ticker locate cap bounds $w_i^- \le \text{locate\_cap}_i$; recalled tickers enforce $w_i^- = 0$ (overriding hold locks on short tax lots) and log `"Short Recall Forced Cover: <ticker>"` in `constraints_report.csv`.
- **Linear Short Crowding:** Hard block on `Extreme Squeeze Risk`, linear crowded short cap $\sum_{i \in C} w_i^- \le p_{\max}\sum_j w_j^-$, and linear weighted DTC cap $\sum_{i \in \text{valid}}(\text{DTC}_i - \text{DTC}_{\max}) w_i^- \le 0$.
- **Hard vs. Soft Priority Hierarchy:** Every constraint group (`tracking_error`, `total_vol`, `turnover`, `sector`, `style`, `liquidity`, `crowding`, `tax`, `beta`) supports `HARD`, `SOFT_HIGH` ($\rho=50$), `SOFT_MEDIUM` ($\rho=10$), `SOFT_LOW` ($\rho=2$), plus automatic elastic fallback on infeasible hard solves with dual shadow-price extraction.

---

## 16. Per-Book Cardinality & Fast Intraday Re-Solve Engine

- **Per-Book Cardinality (`cardinality.py`):** Independently caps `max_long_names` (e.g., `200`) and `max_short_names` (e.g., `75`, `100`, or `0`) alongside `min_holding_weight` (e.g., `0.0015`) and `min_trade_weight`, in both `CONVEX_POLISH` (reweighted-L1 + active-support `CLARABEL` polish) and `MIP_CANDIDATE_POOL` (`HiGHS` MILP / `SCIP` MIQP + `CLARABEL` polish).
- **Intraday Engine (`intraday.py`):** Caches the fixed daily `RiskModelData`, enforces per-account `min_interval_seconds` cooldowns, slices to a compact universe (`current holdings + affected/recalled names + top benchmark/alpha/liquid substitutes`, default `250` names), solves via `CLARABEL` (`< 0.5s`), and outputs an `IntradayProposal` containing trigger metadata, per-trade tax/trading cost & midpoint-Euler risk deltas, and post-trade binding constraints. Each proposal `summary` also reports six attribution-gap keys (`attrib_vol_sum_bps`, `exact_vol_change_bps`, `attrib_vol_gap_bps`, `attrib_te_sum_bps`, `exact_te_change_bps`, and `attrib_te_gap_bps`, with `NaN` for the three TE keys when there is no benchmark) computed on the same reduced-universe `risk_data_sub`. Each gap equals the sum of per-trade midpoint-gradient deltas minus the exact portfolio volatility or tracking-error change (capturing the finite-step curvature difference between the midpoint linearization $(s_1^2 - s_0^2)/(2 s_{\text{mid}})$ and exact $s_1 - s_0$, plus any sub-`1e-7` trade-table filtering).

---

## 17. Post-Trade Analytics, Woodbury Transfer Coefficient & Implied Alpha

- **Euler Reconciliation:** Delegates to `us_risk_model.decompose_portfolio_risk` and verifies `total_vol_abs_diff < 1e-6` and `active_te_abs_diff < 1e-6`.
- **Woodbury Transfer Coefficient ($O(Nr + r^3)$, zero dense $\Sigma$):**
  $$\Sigma^{-1} v = D^{-1} v - D^{-1} (BL)\big(I_r + (BL)^\top D^{-1}(BL)\big)^{-1}(BL)^\top D^{-1} v, \qquad \text{TC} = \frac{\alpha_{\text{eff}}^\top w_a^*}{\sqrt{\alpha_{\text{eff}}^\top \Sigma^{-1}\alpha_{\text{eff}}}\sqrt{(w_a^*)^\top \Sigma w_a^*}}$$

---

## 18. Output Audit Bundle Data Dictionary & Complete Configuration Reference

### 18.1 Saved Audit Bundle Files (`portfolio_optimizer/results/<run_id>/`)

| File | Contents |
| :--- | :--- |
| `weights.csv` | Initial, optimal, benchmark, active weights, notional, alpha, implied alpha, MCTR/CTR, DTL, DTC, crowding tier, CIK group. |
| `trades.csv` | Execution blotter (`BUY`/`SELL`/`SHORT`/`COVER`), notional, shares, `% 21d ADV`, linear TC, market impact, realized gain. |
| `tax_lots_trades.csv` | Two-sided (`SELL_LONG` & `COVER_SHORT`) lot schedule with `term`, `shares_sold`, `disallowed_shares`, `allowed_shares`, `disallowed_loss_usd`, `allowed_realized_gain_usd`, `tax_impact_usd`, `tax_alpha_usd`. |
| `wash_sale_lockout_30d.csv` | Active 30-day long and short CIK lockouts expiring `as_of_date + 30 days`. |
| `wash_sale_basis_adjustments.csv` | Replacement lot basis step-ups, tacked holding days, and IRA `permanent_disallowance` flags. |
| `review_desk_exceptions.csv` | High-severity review desk exceptions (e.g., `IRA_WASH_SALE_PERMANENT_DISALLOWANCE`). |
| `attribution_factors.csv` & `attribution_groups.csv` | Exact Euler factor and group attribution (`Market`, `Industry`, `Style`, `Specific`, summing to `100.0%`). |
| `sector_exposures.csv` & `style_exposures.csv` | Initial, optimal, benchmark, and active exposures across 11 GICS-like sectors and style factors. |
| `constraints_report.csv` | All tracked constraints (including §1259 constructive-sale blocks with `direction` & recalls), limits, realized values, slacks, violations, dual shadow prices, and reasons. |
| `summary_table.csv` & `summary.json` | Complete KPI table (including separate Debit Paid, Rebate Earned, Borrow Paid, Short Dividends) and RFC-8259 JSON with SHA-256 input hashes and serialized config. |

### 18.2 Key Configuration Defaults (`config.py`)

| Dataclass | Key Fields | Default | Notes |
| :--- | :--- | :--- | :--- |
| `TaxConfig` | `st_tax_rate` / `lt_tax_rate` | `0.408` / `0.238` | Federal top marginal + 3.8% NIIT; add `state_tax_rate` if applicable. Short covers are `ST` assuming newly purchased cover delivery and no historic §1233(d) overlap (§13.5). |
| | `enforce_constructive_sale_1259` | `True` | Symmetric household §1233/§1259 guard: any held long or short lot (gain or loss) blocks opposite-side entry in same CIK across household. |
| | `hard_block_prior_30d_buys` | `False` | `False` = exact partial disallowance via per-lot `HiGHS` MILP binaries + `CLARABEL` polish; `True` = hard block. |
| | `partial_disallowance_max_mip_lots` / `partial_disallowance_mip_time_limit_sec` | `25` / `5.0` | Exceeding either cap falls back to conservative zero immediate tax benefit on conflicted lots and logs the fallback + gap diagnostic. |
| `CostConfig` | `enable_financing` / `reference_rate` | `False` / `0.045` | Enabled on SMA presets; `debit_spread_bps` (`60.0` or `152.0`), `rebate_spread_bps` (`50.0`), `no_short_rebate` (`False`). |
| | `enable_borrow_cost` / `enable_short_dividend_cost` | `True` / `False` | Separate per-name borrow (never double-netted with rebate) + short dividends from `dividend_yield`. |
| `CardinalityConfig` | `max_long_names` / `max_short_names` / `min_holding_weight` | `None` / `None` / `0.0` | SMA presets: `200L/75S/0.15%` (130/30), `200L/100S/0.15%` (140/40), `200L/0S/0.15%` (Transition). |
| `IntradayConfig` | `candidate_pool_size` / `min_interval_seconds` | `250` / `300` | Reduced-universe pool size and per-account rate-limit cooldown. |
