# Module 2 Deep Dive: How `portfolio_optimizer` (`portfolio-optimizer`) Works

This document explains the mathematical formulation, tax-lot and household compliance architecture, cost/financing mechanics, and standalone input/output workflows of **`portfolio_optimizer/`** (`portfolio-optimizer`).

> **Notice:** Analytical and quantitative research software only — not tax, legal, accounting, or investment advice. No alpha claims; one-time rebalance tax impacts are never combined into annual expected return figures.

---

## 1. Standalone Conic Architecture (Zero Commercial Solvers)

`portfolio-optimizer` solves institutional US equity rebalances across $N \approx 4{,}000+$ securities and hundreds of tax lots in seconds using two permissive open-source solvers:
- **`CLARABEL` (Apache-2.0):** Interior-point solver for quadratic objectives, Second-Order Cone Programming (SOCP) tracking-error/volatility caps, and 3D power cones ($|u_i|^{3/2}$ market impact).
- **`HiGHS` (MIT):** Mixed-Integer Linear Programming (MILP) solver for exact per-lot IRS §1091 partial wash-sale binary switches and candidate-pool cardinality selection.

It has **zero runtime import dependency on `risk_model`**: it loads any `(B, F, D, metadata)` snapshot directory in **Parquet or CSV** format (or builds an offline synthetic risk snapshot via `portfolio-optimizer build-demo-risk`) and computes its own native Euler risk attribution and IRS §1091 CIK substitute tables.

---

## 2. Null-Mode-Safe Low-Rank Factor Risk Formulation (`data_loader.py`, `solver.py`)

Cross-sectional equity factor models that impose a cap-weighted industry identification constraint ($\sum_k W_k f_k^{\text{ind}} = 0$) produce a positive semi-definite factor covariance matrix $F \in \mathbb{R}^{K \times K}$ with an **exact zero eigenvalue**, causing naive `cholesky(F)` calls to fail.

`factor_psd_root(F)` instead performs a symmetric eigendecomposition:

$$F_{\text{sym}} = \frac{1}{2}(F + F^\top) = Q \Lambda Q^\top, \qquad \mathcal{K}_+ = \{k : \lambda_k > 10^{-12}\max(\lambda_{\max}, 10^{-12})\}$$

$$L = Q_{:, \mathcal{K}_+} \Lambda_{\mathcal{K}_+}^{1/2} \in \mathbb{R}^{K \times r}, \qquad G = L^\top B^\top \in \mathbb{R}^{r \times N}$$

Introducing auxiliary factor-exposure variables $f_{\text{tot}} = G w \in \mathbb{R}^r$ and $f_{\text{act}} = G(w - w_b) \in \mathbb{R}^r$ avoids ever forming a dense $N \times N$ covariance matrix ($O(N r)$ nonzeros instead of $O(N^2)$) and represents active tracking error and total volatility caps as exact sparse second-order cones:

$$\left\|\begin{bmatrix} f_{\text{act}} \\ \sqrt{D}\odot(w - w_b) \end{bmatrix}\right\|_2 \le \text{TE}_{\max}, \qquad \left\|\begin{bmatrix} f_{\text{tot}} \\ \sqrt{D}\odot w \end{bmatrix}\right\|_2 \le \sigma_{\max}$$

---

## 3. Multi-Term Objective & Long/Short Carrying Costs (`solver.py`)

Portfolio weights are split into disjoint non-negative long and short legs $w = w^+ - w^-$ ($w^+, w^- \ge 0$) and trade legs $\Delta w = w - w_0 = u^+ - u^-$ ($u^+, u^- \ge 0$):

$$\max \; \alpha_{\text{eff}}^\top w - \lambda_{\text{tot},F}\|f_{\text{tot}}\|_2^2 - \lambda_{\text{tot},S}\|\sqrt{D}\odot w\|_2^2 - \lambda_{\text{act},F}\|f_{\text{act}}\|_2^2 - \lambda_{\text{act},S}\|\sqrt{D}\odot w_a\|_2^2 - c_{\text{av}}(\text{TC} + \text{MI}) - \text{NetFin} - r_{\text{borrow}}^\top w^- - d_{\text{div}}^\top w^- - \gamma_{\text{tax}}\,\text{TaxCost} - \sum_j \rho_j \xi_j$$

### Exact Economic Separation of Trading, Financing, and Short Costs
1. **Linear Spread / Transaction Cost (`TC`):** Flat bps, custom per-ticker CSV, or liquidity-scaled spread $\text{base} + \text{coeff}/\sqrt{\max(\text{ADV}_i, \text{ADV}_{\text{floor}})}$.
2. **Almgren-Chriss 3/2-Power Market Impact (`MI`):** Fractional NAV impact $\kappa \sigma_{\text{daily}, i} \sqrt{\text{NAV} / \text{ADV}_i}\,(u_i^+ + u_i^-)^{3/2}$, represented via `CLARABEL` 3D power cones (exact dollar impact $\kappa \sigma_{\text{daily}, i} q_i \sqrt{q_i / \text{ADV}_i}$ divided by NAV).
3. **Long Margin Debit vs. Short Cash Rebate (`NetFin`):**
   $$\text{NetFin}(w^+, w^-) = r_{\text{debit}} \max\!\left(\sum_i w_i^+ - 1,\, 0\right) - r_{\text{rebate}} \sum_i w_i^-$$
   where $r_{\text{debit}} = r_{\text{ref}} + \text{debit\_spread}$ and $r_{\text{rebate}} = \max(0, r_{\text{ref}} - \text{rebate\_spread})$ (or $0$ when `no_short_rebate = True`).
4. **Separate Stock Borrow & Short Dividend Drag:** Per-name borrow fees $r_{\text{borrow}}^\top w^-$ (from crowding tiers or prime-broker locate CSV overrides) and expected dividends owed on shorts $d_{\text{div}}^\top w^-$ are charged on their own lines — **never double-netted inside the short cash rebate**.
5. **Active-Extension Band Floors (`130/30` & `140/40`):** Soft high-priority extension floors (`extension_floor: SOFT_HIGH`) paired with a CIK-grouped disjoint sign partition keep `130/30` accounts inside `125–130% Long / 25–30% Short` (and `140/40` inside `135–140% Long / 35–40% Short`) without simultaneous long/short phantom leverage in the same company.

---

## 4. Two-Sided Tax Lots, Statutory Wash Sales & Multi-Account Households (`tax_engine.py`, `household.py`)

### 4.1 Long & Short Tax-Lot Accounting (`IRC §1222` & `IRC §1233`)
- **Long lots:** Per-lot sale variable $s_\ell \in [0, w_{0,\ell}^+]$; holding period follows the exact calendar-anniversary and month-end rule of **IRC §1222 / Rev. Rul. 66-7** (holding begins the day after acquisition and turns Long-Term strictly *after* the 1-year anniversary, handling both `Feb 29 → Feb 28` and `Feb 28 → Feb 29` leap-year boundaries).
- **Short lots:** Per-lot cover variable $c_\ell \in [0, w_{0,\ell}^-]$; short covers closed with newly purchased shares are unconditionally classified as Short-Term (`ST`) under **IRC §1233 / Treas. Reg. §1.1233-1(a)(3)–(4)**.

### 4.2 Complete 61-Day IRS §1091 Partial Disallowance (`HiGHS` MILP + `CLARABEL` Polish)
When a loss lot of $Q$ shares is sold and the household holds $R$ unconsumed replacement shares acquired within `[t - 30d, t]` in the same `wash_sale_group_id` (SEC CIK):
- **Statutory Ordering (Treas. Reg. §1.1091-1):** Dispositions and eligible replacements are matched in deterministic acquisition order `(acquired_date, acquired_time, account_id, lot_id)` — completely independent of CSV row order.
- **Exact Piecewise Objective via Per-Lot Binaries:** Disallowed shares are $\min(Q, R)$ (zero immediate tax benefit) and allowed shares are $\max(0, Q - R)$. For conflicted partial loss lots ($0 < R < W_\ell$), `HiGHS` selects exact per-lot binary regimes $z_\ell \in \{0, 1\}$ ($z_\ell = 1 \Rightarrow s_\ell \ge r_\ell$ earning $\tau_\ell |\ell_\ell|(s_\ell - r_\ell)$; $z_\ell = 0 \Rightarrow s_\ell \le r_\ell$ earning $0$), followed by a full conic `CLARABEL` polish (falling back safely to conservative zero immediate tax benefit if conflicted lots exceed `25` or `5.0s`).
- **Basis Step-Up & Holding-Period Tacking (`IRC §1091(d)` & `§1223(3)`):** Taxable replacement lots receive exact per-share basis adjustments and tacked holding days in `wash_sale_basis_adjustments.csv`.
- **Cross-Account IRA Permanent Disallowance (`Rev. Rul. 2008-5`):** Prior replacement purchases inside `IRA` / `ROTH_IRA` accounts receive zero basis step-up and emit a `HIGH`-severity `IRA_WASH_SALE_PERMANENT_DISALLOWANCE` exception; during sequential household solves (`TAXABLE → JOINT → IRA → ROTH_IRA → TAX_EXEMPT`), taxable loss harvests automatically block subsequent IRA purchases in the same CIK group.

### 4.3 Symmetric Household Long/Short CIK Guard (`IRC §1233` & `§1259`)
Holding **any** long lot (gain, flat, or loss) in CIK group $g$ across any household account or declared `OutsideHolding` blocks opening new shorts in any share class of CIK $g$; symmetrically, holding any short lot in CIK $g$ blocks opening new longs across the household while allowing the short-holding account to cover its own short. Every block is logged with its exact trigger in `constraints_report.csv`.

---

## 5. Cardinality, Transitions, Frontiers & Intraday Re-Solves

- **Per-Book Cardinality (`cardinality.py`):** Enforces independent `max_long_names` (e.g., `200`) and `max_short_names` (e.g., `75` or `100`) plus `min_holding_weight` (`0.15%`) via either Two-Stage Reweighted-L1 Convex Polish (`CONVEX_POLISH`) or Candidate-Pool `HiGHS` MIP + `CLARABEL` Polish (`MIP_CANDIDATE_POOL`).
- **Multi-Year Appreciated-Stock Transitions (`transition.py`):** Simulates multi-year staged transitions across `0%`, `2%`, `5%`, and `No-Limit` annual realized capital-gain budgets (`portfolio-optimizer transition-sweep`).
- **Fast Intraday Exception Proposals (`intraday.py`):** `IntradaySessionManager` slices the fixed daily risk model to a compact active candidate pool (`~250` names: held positions + recalled/triggered tickers + top liquid/alpha substitutes), enforces per-account rate-limit cooldowns, solves in `< 0.5s`, and reports per-trade midpoint-Euler volatility/TE attribution alongside the exact nonlinear finite-step curvature gap.

---

## 6. Retrieving & Exporting Results Standalone

Every CLI or Python run can export a complete, self-auditing **13-file CSV + RFC-8259 JSON bundle**:

```bash
# 1. Build a standalone 300-stock synthetic risk snapshot (CSV + Parquet + NPZ)
portfolio-optimizer build-demo-risk --run-id demo_risk_300 --n-stocks 300

# 2. Solve and export a complete 13-file optimization & tax-audit bundle
portfolio-optimizer solve \
  --risk-run sample_risk_runs/demo_risk_300 \
  --preset sma_tax_130_30 \
  --init-from-benchmark \
  --nav 5000000 \
  --output results/my_130_30_bundle
```

### Exported 13-File Audit Bundle (`results/<run_id>/`)
1. `summary.json` — Solver status, runtime, KPIs, Euler reconciliation diffs (`< 1e-6`), tax-audit totals, SHA-256 input hashes, and full config.
2. `summary_table.csv` — Initial vs. Optimal vs. Benchmark KPI comparison (including separate Debit, Rebate, Borrow, and Short Dividend rows).
3. `weights.csv` — Full position table with weights, notionals, alphas, implied alphas, MCTR/CTR, DTL, DTC, crowding tier, and CIK group.
4. `trades.csv` — Execution trade blotter (`BUY` / `SELL` / `SHORT` / `COVER`), shares, notional, `% 21d ADV`, linear TC, and market impact.
5. `tax_lots_trades.csv` — Lot-by-lot sales and short covers with `ST`/`LT` character, allowed vs. disallowed shares/losses, and tax impact.
6. `wash_sale_basis_adjustments.csv` — Replacement-lot basis step-ups, tacked holding periods, and IRA permanent-disallowance flags.
7. `wash_sale_lockout_30d.csv` — Forward 30-day CIK wash-sale lockout schedule.
8. `review_desk_exceptions.csv` — High-severity compliance/tax exceptions (e.g., `IRA_WASH_SALE_PERMANENT_DISALLOWANCE`).
9. `attribution_groups.csv` — Exact Euler risk decomposition (`Market`, `Industry`, `Style`, `Specific`, summing to `100.0%`).
10. `attribution_factors.csv` (& `attribution_factors_active.csv`) — Per-factor exposures (long, short, net) and volatility contributions.
11. `sector_exposures.csv` — Initial, optimal, benchmark, and active GICS-like sector weights.
12. `style_exposures.csv` — Initial, optimal, benchmark, and active style factor z-scores.
13. `constraints_report.csv` — Realized values, limits, slacks, violations, dual shadow prices, and constructive-sale / recall reasons.
