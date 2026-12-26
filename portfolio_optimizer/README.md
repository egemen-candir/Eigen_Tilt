# US Equity Conic Portfolio Optimizer (`portfolio-optimizer`)

A standalone Python conic portfolio construction and tax-lot optimization engine powered by **`CVXPY` + `CLARABEL` (Second-Order & Power Cones) + `HiGHS` (MILP)**. Solves Long-Only, 130/30 & 140/40 Active Extension, Dollar/Beta-Neutral Long/Short, Factor-Tilt, Direct-Indexing Tax-Loss Harvesting, Appreciated-Stock Transition, and Sequential Multi-Account Household rebalances across thousands of equities in seconds — with **zero commercial solver licenses**.

Part of [**EigenTilt**](../README.md) — runs in its own isolated virtual environment (`portfolio_optimizer/.venv`) with **zero runtime import dependency on `risk_model`**. Accepts any `(B, F, D, metadata)` factor risk snapshot in **CSV or Parquet** format (including an instant built-in synthetic demo snapshot generator).

> **Analytical & Regulatory Notice:** This software is an analytical and quantitative research tool and does **not** constitute tax, legal, accounting, or investment advice. It makes no alpha claims; one-time rebalance tax figures are reported separately from annual pre-tax expected return metrics.

---

## Core Capabilities

- **Null-Mode-Safe Low-Rank Conic Formulation:** Factors any PSD factor covariance matrix $F = L L^\top$ via symmetric eigendecomposition (immune to the exact zero eigenvalue introduced by cap-weighted industry identification constraints) and forms sparse SOCP/power-cone problems without ever allocating dense $N \times N$ covariance matrices.
- **Two-Sided Tax-Lot Optimization (Long & Short Lots):**
  - Lot-level sell and short-cover decision variables with configurable Short-Term (`40.8%` federal + NIIT default) and Long-Term (`23.8%` default) marginal rates, realized capital-gain / tax-liability caps, and ST-to-LT cliff deferral.
  - Exact calendar-anniversary holding periods under IRC §1222 & Rev. Rul. 66-7 (including leap-year Feb 28 / Feb 29 month-end rules) and unconditional Short-Term character on newly purchased short covers under IRC §1233.
- **Complete 61-Day IRS §1091 Partial Wash-Sale & IRC §1233 / §1259 Household Guards:**
  - **Exact Partial Disallowance (`HiGHS` MILP + `CLARABEL` Conic Polish):** Models $\text{rate} \times \max(0, \text{shares sold} - \text{replacement shares})$ via exact per-lot binary switches (`N = 25` lot cap / `5.0s` conservative fallback), matching prior 30-day acquisitions in statutory acquisition order and recording replacement basis step-ups and tacked holding periods in `wash_sale_basis_adjustments.csv`.
  - **Cross-Account IRA Trap Guard (Rev. Rul. 2008-5):** Prevents IRAs from buying securities harvested at a loss in taxable accounts during sequential household solves and flags prior IRA replacement matches as high-severity permanent-disallowance exceptions.
  - **Symmetric Household CIK Block (IRC §1233 / §1259):** Any held long or short position across household accounts or declared outside holdings blocks opposite-side entry across all share classes sharing the same SEC CIK (`GOOGL`/`GOOG`, `BRK.A`/`BRK.B`).
- **Transparent Long/Short Financing, Borrow, Locates & Short Dividends:** Models long-extension margin debit (`reference_rate + debit_spread`), configurable short cash rebate (`max(0, reference_rate - rebate_spread)` or `0%` no-rebate), **separate** per-name stock borrow fees (never double-netted inside rebate), prime-broker locate caps, forced short recalls, and expected short dividend drag.
- **Per-Book Cardinality & Fast Intraday Re-Solve:** Enforces independent `max_long_names` / `max_short_names` (e.g., `200L / 75S` or `200L / 100S`) and `min_holding_weight` (`0.15%`), plus sub-second reduced-universe intraday exception proposals (`intraday.py`).
- **Complete Standalone Retrieve & Export:** Every solve atomically writes a **13-file CSV + RFC-8259 JSON audit bundle** (`weights.csv`, `trades.csv`, `tax_lots_trades.csv`, `wash_sale_basis_adjustments.csv`, `wash_sale_lockout_30d.csv`, `attribution_factors.csv`, `attribution_groups.csv`, `constraints_report.csv`, `summary.json`, etc.) with SHA-256 input fingerprints.

---

## Standalone Quick Start (Isolated Runtime)

```bash
cd portfolio_optimizer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Generate a standalone 300-stock synthetic (B, F, D, metadata) risk snapshot (Parquet + CSV + NPZ)
portfolio-optimizer build-demo-risk --run-id demo_risk_300 --n-stocks 300

# 2. List all 9 built-in strategy & SMA presets
portfolio-optimizer inspect-presets

# 3. Solve a tax-aware 130/30 SMA rebalance and export a 13-file CSV + JSON audit bundle
portfolio-optimizer solve \
  --risk-run sample_risk_runs/demo_risk_300 \
  --preset sma_tax_130_30 \
  --init-from-benchmark \
  --nav 5000000 \
  --output results/demo_sma_130_30

# 4. Sweep an active-risk vs. expected-return / tax-cost efficient frontier to CSV
portfolio-optimizer frontier \
  --risk-run sample_risk_runs/demo_risk_300 \
  --preset sma_hypothetical_review \
  --sweep te_cap --min 0.008 --max 0.035 --points 6 \
  --output results/demo_frontier.csv

# 5. Launch the 7-tab interactive Streamlit workbench on http://localhost:8502
./run_dashboard.sh

# 6. Run the standalone test suite (zero us-risk-model dependency required)
pytest tests -v
```

---

## Built-In Strategy Presets (`presets/`)

| Preset | Book Type | Per-Book Limits | Purpose |
| :--- | :--- | :--- | :--- |
| `sma_tax_130_30.json` | `ACTIVE_EXTENSION` | `200L / 75S / 0.15%` | Tax-aware 130/30 SMA (`125–130% L / 25–30% S`) with NIIT rates, net financing, borrow, and §1091/§1259 guards. |
| `sma_tax_140_40.json` | `ACTIVE_EXTENSION` | `200L / 100S / 0.15%` | Tax-aware 140/40 SMA (`135–140% L / 35–40% S`) with financing, borrow, and crowding controls. |
| `sma_transition.json` | `LONG_ONLY` | `200L / 0S / 0.15%` | Appreciated-stock transition under a `2.0%` realized capital-gain budget. |
| `sma_hypothetical_review.json` | `ACTIVE_EXTENSION` | `200L / 75S / 0.15%` | Prospective account trade-off evaluation comparing realized tax cost vs. tracking error. |
| `sp500_enhanced_index.json` | `LONG_ONLY` | Uncapped | Top-500 cap proxy enhanced index (`1.5%` TE cap, `±1.5%` GICS-like sector bands, 3/2-power market impact). |
| `direct_indexing_tlh.json` | `LONG_ONLY` | Uncapped | Direct indexing & tax-loss harvesting (`1.2%` TE cap, 40.8%/23.8% NIIT rates). |
| `active_extension_130_30.json` | `ACTIVE_EXTENSION` | Uncapped | Institutional 130/30 fund-scale template (`3.5%` TE cap, 3/2-power market impact). |
| `beta_neutral_ls.json` | `LONG_SHORT` | Uncapped | Dollar- & beta-neutral L/S (`Net ∈ [-2%, +2%]`, `Beta ∈ [-0.05, +0.05]`, `8%` vol cap). |
| `quality_value_tilt.json` | `LONG_ONLY` | `100L / 0S / 0.25%` | Concentrated factor tilt maximizing Profitability & Value under a `2.5%` TE cap. |

---

## Documentation

- **Module Architecture & Mathematical Walkthrough:** [`../docs/PORTFOLIO_OPTIMIZER_GUIDE.md`](../docs/PORTFOLIO_OPTIMIZER_GUIDE.md)
- **Full User Manual & Technical Reference:** [`docs/MANUAL_AND_TECHNICAL_SPEC.md`](docs/MANUAL_AND_TECHNICAL_SPEC.md)
- **Hand-Worked Tax Rule Case Table (Cases `T-01`..`T-14`):** [`docs/TAX_RULE_CASE_TABLE.md`](docs/TAX_RULE_CASE_TABLE.md)
- **License:** Apache License 2.0 ([`../LICENSE`](../LICENSE))
