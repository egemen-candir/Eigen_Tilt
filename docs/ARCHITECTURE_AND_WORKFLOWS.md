# EigenTilt Architecture & Standalone Runtime Workflows

**EigenTilt** packages two self-contained quantitative equity engines inside a single open-source repository while preserving **strict directory, virtual-environment, and import isolation** between them:

1. **Module 1 — [`risk_model/`](../risk_model/README.md) (`us-risk-model`):** Cross-sectional fundamental equity factor risk model ($\Sigma = B F B^\top + D$), live book-level risk engine, stress & factor-shock simulator, IRS §1091 CIK wash-sale substitute finder, and multi-format `(B, F, D)` exporter.
2. **Module 2 — [`portfolio_optimizer/`](../portfolio_optimizer/README.md) (`portfolio-optimizer`):** Low-rank conic portfolio construction and two-sided tax-lot optimizer (`CVXPY` + `CLARABEL` + `HiGHS`) supporting Long-Only, 130/30 & 140/40 Active Extensions, Dollar/Beta-Neutral Long/Short, Direct-Indexing Tax-Loss Harvesting, Multi-Account Households, and Fast Intraday Exception Re-Solves.

> **Analytical & Regulatory Notice:** This software is an analytical and quantitative research tool. Nothing in this repository constitutes tax, legal, accounting, or investment advice, nor does it make any alpha or performance claims.

---

## 1. Strict Two-Runtime Design Principle

Most quantitative monorepos couple their risk model and optimizer through shared internal Python imports, forcing users who only want the optimizer (or only want the risk model) to install and configure the entire stack.

**EigenTilt enforces a zero-import boundary between the two modules:**

- `risk_model/` has its own `pyproject.toml`, `requirements.txt`, `.venv`, CLI (`us-risk-model`), Streamlit workbench (`port 8501`), and test suite. It **never imports `portfolio_optimizer`**.
- `portfolio_optimizer/` has its own `pyproject.toml`, `requirements.txt`, `.venv`, CLI (`portfolio-optimizer`), Streamlit workbench (`port 8502`), native Euler risk decomposition, native CIK substitute search, and test suite. It **never imports `us_risk_model`**.
- When used together, the two engines communicate **exclusively through an open, flat on-disk `(B, F, D, metadata)` snapshot directory contract** in either **Parquet** or **CSV** format.

```mermaid
flowchart LR
    subgraph RM["Runtime 1: risk_model/.venv (us-risk-model)"]
        R_IN["Market / Fundamental Data<br/>or Synthetic DGP (build-demo)"] --> R_ENG["Cross-Sectional Factor Engine<br/>(WLS + Huber IRLS, ERA, VRA, Bayesian D)"]
        R_ENG --> R_OUT["Exported Risk Snapshot<br/>CSV / Parquet / JSON / NPZ<br/>+ Portfolio Attribution Reports"]
    end

    subgraph CONTRACT["Open On-Disk Snapshot Contract (CSV or Parquet)"]
        C_FILES["exposures_B.{parquet,csv}<br/>factor_covariance_F.{parquet,csv}<br/>specific_risk_D.{parquet,csv}<br/>asset_metadata.{parquet,csv}<br/>run_summary.json"]
    end

    subgraph PO["Runtime 2: portfolio_optimizer/.venv (portfolio-optimizer)"]
        P_IN["Any (B, F, D) Snapshot<br/>(Built-in Demo, Custom CSV, or Module 1)"] --> P_ENG["Conic & MILP Solver<br/>(CLARABEL SOCP/Power Cones + HiGHS)"]
        P_LOTS["Mandate Preset + Tax Lots<br/>+ 30d Trades + Locates"] --> P_ENG
        P_ENG --> P_OUT["13-File Optimization & Tax Audit Bundle<br/>(CSV + RFC-8259 JSON + SHA-256 Hashes)"]
    end

    R_OUT -. "Optional File Handoff" .-> CONTRACT
    CONTRACT --> P_IN
```

---

## 2. Three Ways to Run EigenTilt

### Workflow A — Run `risk_model` Alone (No Optimizer Installed)

Use this workflow when you want to estimate a cross-sectional equity factor risk model, decompose an existing long/short book's volatility, test factor shocks, or export `(B, F, D)` matrices for your own research pipeline.

```bash
cd risk_model
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Option 1: Offline synthetic demo build (zero API keys)
us-risk-model build-demo --run-id demo_medium --n-stocks 160 --n-days 280

# Export flat CSVs, Parquets, and compressed NumPy (.npz) matrices
us-risk-model export --run-dir results/demo_medium --output results/exported_csv --format all

# Decompose a custom long/short portfolio CSV (ticker,weight) and export risk attribution tables
us-risk-model export \
  --run-dir results/demo_medium \
  --output results/my_portfolio_risk \
  --format csv \
  --weights path/to/my_weights.csv \
  --nav 25000000

# Launch the 8-tab Risk Model Streamlit Workbench (http://localhost:8501)
./run_dashboard.sh
```

### Workflow B — Run `portfolio_optimizer` Alone (No Risk Model Installed)

Use this workflow when you already have your own factor risk model (in CSV or Parquet) — or want to explore conic long/short & tax-lot portfolio construction immediately using `portfolio-optimizer`'s built-in synthetic risk snapshot generator.

```bash
cd portfolio_optimizer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Generate a standalone 300-stock synthetic (B, F, D, metadata) snapshot (Parquet + CSV + NPZ)
portfolio-optimizer build-demo-risk --run-id demo_risk_300 --n-stocks 300

# Run a tax-aware 130/30 SMA optimization and retrieve the 13-file CSV/JSON audit bundle
portfolio-optimizer solve \
  --risk-run sample_risk_runs/demo_risk_300 \
  --preset sma_tax_130_30 \
  --init-from-benchmark \
  --nav 5000000 \
  --output results/run_130_30

# Or point --risk-run at ANY folder containing your own CSVs:
#   exposures_B.csv, factor_covariance_F.csv, specific_risk_D.csv, asset_metadata.csv
portfolio-optimizer solve --risk-run /path/to/your_custom_csv_risk_model --preset beta_neutral_ls --output results/custom_ls

# Launch the 7-tab Optimizer Streamlit Workbench (http://localhost:8502)
./run_dashboard.sh
```

### Workflow C — Run Both Modules Together via On-Disk Snapshot Handoff

When both isolated environments are set up in the monorepo, `portfolio-optimizer` automatically discovers snapshots saved under `../risk_model/results/` (as well as `portfolio_optimizer/sample_risk_runs/`), or you can pass `--risk-run ../risk_model/results/<run_id>` explicitly:

```bash
# Step 1 (in risk_model/.venv): build or export a risk snapshot
risk_model/.venv/bin/us-risk-model build-demo --run-id shared_demo_250 --n-stocks 250 --n-days 280

# Step 2 (in portfolio_optimizer/.venv): optimize against that snapshot and export trades & tax audit
portfolio_optimizer/.venv/bin/portfolio-optimizer solve \
  --risk-run risk_model/results/shared_demo_250 \
  --preset sma_tax_130_30 \
  --init-from-benchmark \
  --nav 10000000 \
  --output portfolio_optimizer/results/bridged_130_30
```

---

## 3. Open Risk-Snapshot Directory Contract (`CSV` or `Parquet`)

To feed **any** external factor risk model into `portfolio_optimizer` standalone, place four tables (either `.parquet` or `.csv`, with `ticker` as the first/index column on asset tables and `factor` as row/column labels on `F`) in a folder:

| File (`.parquet` or `.csv`) | Shape | Required Columns | Optional Enrichments Used by Optimizer |
| :--- | :--- | :--- | :--- |
| `exposures_B` | $N \times K$ | Index: `ticker`; Columns: factor names (`Market`, sectors, styles) | — |
| `factor_covariance_F` | $K \times K$ | Index & Columns: matching $K$ factor names (annualized variance/covariance) | — |
| `specific_risk_D` | $N \times \ge 1$ | Index: `ticker`; `specific_var_annual` (or `specific_vol_annual`) | `specific_vol_daily` |
| `asset_metadata` | $N \times M$ | Index: `ticker`; `last_close`, `market_cap_usd`, `adv_usd_21d` | `gics_sector`, `wash_sale_group_id`, `raw_beta`, `dividend_yield`, `days_to_cover`, `is_crowded_short`, `crowding_tier` |
| `run_summary.json` *(optional)* | JSON | Auto-inferred from table headers when omitted | `run_id`, `as_of_date`, `factor_names` |
