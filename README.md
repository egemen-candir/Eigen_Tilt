# EigenTilt

**Two Standalone Quantitative Equity Engines — Cross-Sectional Fundamental Factor Risk (`B, F, D`) & Conic Two-Sided Tax-Lot Portfolio Optimization — in One Open-Source Monorepo.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Solvers: CLARABEL + HiGHS](https://img.shields.io/badge/Solvers-CLARABEL_%2B_HiGHS-00A67E.svg)](portfolio_optimizer/README.md)

![EigenTilt Dual-Engine Architecture](docs/infographics/01_eigentilt_dual_engine_overview.png)

> **Analytical & Regulatory Notice:** EigenTilt is an open-source analytical and quantitative research software suite. Nothing in this repository constitutes tax, legal, accounting, or investment advice, nor does it make any alpha or investment performance claims.

---

## Why EigenTilt?

Open-source equity portfolio libraries typically force an uncomfortable trade-off:
- **Sample-covariance optimizers** break down above a few dozen tickers, rely on commercial solver licenses, or ignore real-world execution mechanics (margin debit vs. short cash rebate, separate stock borrow fees, prime-broker locates/recalls, two-sided long & short tax lots, 61-day IRS §1091 partial wash sales, cross-account IRA traps, and IRC §1233/§1259 dual-share-class blocks).
- **Monolithic platforms** entangle risk estimation with portfolio construction, preventing you from running the risk model alone or feeding your own external `(B, F, D)` factor matrices into the optimizer.

**EigenTilt** solves both problems by providing **two completely independent Python packages and isolated runtimes** that can each be installed, run, tested, and exported **completely on their own**, or chained together via an open on-disk **CSV / Parquet** snapshot contract:

| Module | Package & Isolated Runtime | What It Does Standalone | Standalone Exports |
| :--- | :--- | :--- | :--- |
| **[`risk_model/`](risk_model/README.md)** | `us-risk-model`<br/>(`risk_model/.venv`) | Estimates daily cross-sectional fundamental equity risk models ($\Sigma = B F B^\top + D$: Market + 11 GICS-like sectors + 10–11 styles) via constrained Huber-IRLS WLS, Dual-HL EWMA + Eigenfactor Risk Adjustment (ERA) + Factor VRA, and Bayesian structural specific-risk shrinkage; evaluates multi-account long/short books & factor stress shocks. | `exposures_B.{csv,parquet}`<br/>`factor_covariance_F.{csv,parquet}`<br/>`specific_risk_D.{csv,parquet}`<br/>`asset_metadata.{csv,parquet}`<br/>`risk_model_bundle.npz`<br/>`run_summary.json`<br/>Portfolio Euler attribution CSVs |
| **[`portfolio_optimizer/`](portfolio_optimizer/README.md)** | `portfolio-optimizer`<br/>(`portfolio_optimizer/.venv`) | Consumes **any** `(B, F, D, metadata)` snapshot (CSV, Parquet, or built-in synthetic generator) and solves Long-Only, 130/30 & 140/40 Active Extension, Beta-Neutral L/S, Direct-Indexing TLH, Transition, and Sequential Multi-Account Household rebalances via `CLARABEL` SOCP/Power Cones + `HiGHS` MILP. | **13-file CSV + RFC-8259 JSON Audit Bundle:** `weights.csv`, `trades.csv`, `tax_lots_trades.csv`, `wash_sale_basis_adjustments.csv`, `wash_sale_lockout_30d.csv`, `attribution_*.csv`, `constraints_report.csv`, `summary.json`, Frontier & Transition CSVs |

---

## Run Either Module Completely Alone (Zero Cross-Dependencies)

### Option A — Run Only Module 1 (`risk_model`)

```bash
cd risk_model
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Build an offline 160-stock synthetic (B, F, D) snapshot (zero API keys needed)
us-risk-model build-demo --run-id demo_medium --n-stocks 160 --n-days 280

# Retrieve & export flat CSV, Parquet, and NumPy (.npz) matrices
us-risk-model export --run-dir results/demo_medium --output results/exported_risk --format all

# Launch the 8-tab interactive Streamlit Risk Workbench (http://localhost:8501)
./run_dashboard.sh
```

### Option B — Run Only Module 2 (`portfolio_optimizer`)

```bash
cd portfolio_optimizer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Generate a standalone 300-stock synthetic (B, F, D, metadata) risk snapshot (CSV + Parquet)
portfolio-optimizer build-demo-risk --run-id demo_risk_300 --n-stocks 300

# Solve a tax-aware 130/30 SMA preset and retrieve the 13-file CSV + JSON audit bundle
portfolio-optimizer solve \
  --risk-run sample_risk_runs/demo_risk_300 \
  --preset sma_tax_130_30 \
  --init-from-benchmark \
  --nav 5000000 \
  --output results/demo_130_30_bundle

# Launch the 7-tab interactive Streamlit Optimizer Workbench (http://localhost:8502)
./run_dashboard.sh
```

*(You can also pass `--risk-run /path/to/your_csv_folder` containing `exposures_B.csv`, `factor_covariance_F.csv`, `specific_risk_D.csv`, and `asset_metadata.csv` from any custom or third-party risk model.)*

---

## Visual Architecture & Module Infographics

| Module 1: Cross-Sectional Factor Risk Pipeline | Module 2: Conic Long/Short & Tax-Lot Optimizer |
| :---: | :---: |
| ![Risk Model Pipeline](docs/infographics/02_risk_model_pipeline.png) | ![Conic Optimizer Architecture](docs/infographics/03_conic_tax_optimizer_architecture.png) |

| Two-Sided Tax Lots, 61-Day IRS §1091 Partial Wash Sales & Multi-Account Household Guards |
| :---: |
| ![Tax and Household Mechanics](docs/infographics/04_tax_and_household_mechanics.png) |

---

## Documentation Map

- **System Architecture & Standalone/Bridged Workflows:** [`docs/ARCHITECTURE_AND_WORKFLOWS.md`](docs/ARCHITECTURE_AND_WORKFLOWS.md)
- **Module 1 Deep Dive — How `risk_model` Works:** [`docs/RISK_MODEL_GUIDE.md`](docs/RISK_MODEL_GUIDE.md)
- **Module 2 Deep Dive — How `portfolio_optimizer` Works:** [`docs/PORTFOLIO_OPTIMIZER_GUIDE.md`](docs/PORTFOLIO_OPTIMIZER_GUIDE.md)
- **Module 1 User Manual & Technical Reference:** [`risk_model/docs/MANUAL_AND_TECHNICAL_SPEC.md`](risk_model/docs/MANUAL_AND_TECHNICAL_SPEC.md)
- **Module 2 User Manual & Technical Reference:** [`portfolio_optimizer/docs/MANUAL_AND_TECHNICAL_SPEC.md`](portfolio_optimizer/docs/MANUAL_AND_TECHNICAL_SPEC.md)
- **Hand-Worked Tax Rule Case Table (`T-01`..`T-14`):** [`portfolio_optimizer/docs/TAX_RULE_CASE_TABLE.md`](portfolio_optimizer/docs/TAX_RULE_CASE_TABLE.md)

---

## License

Copyright 2026 [Egemen Candir](https://github.com/egemen-candir).  
Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for details.
