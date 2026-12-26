"""Conic Factor-Model US Equity Portfolio Optimizer Workbench.

7-Tab Streamlit + Plotly workbench natively integrated with `us_risk_model` (B, F, D),
supporting Long-Only, 130/30 & 140/40 Active Extension, Long/Short, Two-Sided Tax-Lot
Optimization, IRC §1091 Partial Wash-Sale Disallowance & §1259 Constructive-Sale Guards,
Net Financing, Short Locates/Recalls, Elastic Soft Constraints, Per-Book Cardinality,
Efficient Frontiers, and Run-to-Run Comparison.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
_SRC_DIR = _APP_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from portfolio_optimizer import (
    BenchmarkType,
    BookType,
    CardinalityMode,
    ConstraintPriority,
    DEFAULT_PRESETS_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLE_RISK_DIR,
    ObjectiveMode,
    OptimizationConfig,
    OptimizationResult,
    SWEEP_PARAM_LABELS,
    WashSaleMode,
    build_demo_risk_snapshot,
    build_proxy_benchmark,
    build_synthetic_tax_lots_demo,
    discover_risk_model_runs,
    find_tax_loss_substitutes_from_risk_data,
    generate_sweep_grid,
    list_presets,
    list_saved_opt_runs,
    load_risk_model,
    load_saved_opt_run,
    parse_alpha_csv,
    parse_benchmark_csv,
    parse_locate_csv,
    parse_per_ticker_bps_csv,
    parse_recent_loss_sales_csv,
    parse_recent_trades_csv,
    parse_restrictions_csv,
    parse_score_csv,
    parse_weights_csv,
    prepare_tax_lot_book,
    run_hypothetical_review_sweep,
    run_optimization,
    save_optimization_bundle,
    sweep_frontier,
)
from portfolio_optimizer.data_loader import RiskModelData


# ------------------------------------------------------------------
# Page Configuration & Styling (Matches risk_model/app.py)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="US Equity Portfolio Optimizer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_TEMPLATE = "plotly_dark"
PALETTE = [
    "#38BDF8", "#818CF8", "#34D399", "#FBBF24", "#F472B6",
    "#A78BFA", "#FB7185", "#2DD4BF", "#FB923C", "#60A5FA",
    "#A3E635", "#E879F9",
]

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; padding-bottom: 2.5rem; max-width: 1560px; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(17,24,39,0.92), rgba(30,41,59,0.65));
        border: 1px solid rgba(56,189,248,0.18);
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.22);
    }
    div[data-testid="stMetricLabel"] { font-size: 0.76rem; color: #94A3B8; letter-spacing: 0.03em; text-transform: uppercase; }
    div[data-testid="stMetricValue"] { font-size: 1.40rem; font-weight: 700; color: #F8FAFC; }
    .hero-banner {
        background: linear-gradient(110deg, #0F172A 0%, #1E293B 55%, #0C4A6E 100%);
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 16px;
    }
    .hero-title { font-size: 1.52rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { font-size: 0.87rem; color: #94A3B8; margin-top: 5px; }
    .pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.73rem; font-weight: 600; margin-right: 6px;
        background: rgba(56,189,248,0.14); color: #38BDF8; border: 1px solid rgba(56,189,248,0.3);
    }
    .pill-warn {
        background: rgba(244,63,94,0.14); color: #FB7185; border: 1px solid rgba(244,63,94,0.35);
    }
    .pill-ok {
        background: rgba(16,185,129,0.14); color: #34D399; border: 1px solid rgba(16,185,129,0.35);
    }
    .pill-amber {
        background: rgba(251,191,36,0.14); color: #FBBF24; border: 1px solid rgba(251,191,36,0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_fig(fig: go.Figure, height: int = 390, margin_t: int = 44) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        height=height,
        margin=dict(l=42, r=24, t=margin_t, b=38),
        font=dict(family="Inter, sans-serif", size=12, color="#CBD5E1"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _fmt_usd(val: float) -> str:
    if not np.isfinite(val):
        return "N/A"
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e9:
        return f"{sign}${av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:.2f}M"
    if av >= 1e3:
        return f"{sign}${av / 1e3:.1f}k"
    return f"{sign}${av:,.0f}"


@st.cache_resource(show_spinner=False)
def _load_risk_data_cached(run_path: str) -> RiskModelData:
    return load_risk_model(run_path)


def _init_session_state() -> None:
    if "active_cfg" not in st.session_state:
        presets = list_presets(DEFAULT_PRESETS_DIR)
        default_p = next((p for p in presets if p["id"] == "sp500_enhanced_index"), presets[0] if presets else None)
        st.session_state["active_cfg"] = (
            OptimizationConfig.load(Path(default_p["path"])) if default_p else OptimizationConfig()
        )
        st.session_state["loaded_preset_id"] = default_p["id"] if default_p else "custom"
    if "opt_result" not in st.session_state:
        st.session_state["opt_result"] = None
    if "demo_tax_lots_df" not in st.session_state:
        st.session_state["demo_tax_lots_df"] = None
    if "frontier_df" not in st.session_state:
        st.session_state["frontier_df"] = None
    if "frontier_results" not in st.session_state:
        st.session_state["frontier_results"] = []


_init_session_state()


# ------------------------------------------------------------------
# Sidebar: Risk Run, Strategy Presets, Mandate, Inputs & Solve
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### US Equity Portfolio Optimizer")
    st.caption("Conic Factor-Model Optimizer (CLARABEL + HiGHS)")

    risk_runs = discover_risk_model_runs()
    if not risk_runs:
        st.info(
            "No saved risk snapshot found yet. Generate an offline 300-stock synthetic `(B, F, D)` "
            "demo snapshot below (or run `portfolio-optimizer build-demo-risk` via CLI)."
        )
        if st.button("Generate & Load Synthetic Demo Snapshot (Offline)", use_container_width=True):
            build_demo_risk_snapshot(DEFAULT_SAMPLE_RISK_DIR / "demo_risk_300", run_id="demo_risk_300", n_stocks=300)
            st.cache_resource.clear()
            st.rerun()
        st.stop()

    run_labels = {
        f"{r['run_id']} ({r.get('n_assets', '?'):,} stocks | {r.get('as_of_date', '')})": r["path"]
        for r in risk_runs
    }
    chosen_rm_label = st.selectbox("Risk Model Snapshot (B, F, D)", list(run_labels.keys()))
    risk_run_path = run_labels[chosen_rm_label]
    risk_data = _load_risk_data_cached(risk_run_path)

    st.divider()

    # Strategy Preset Loader
    presets = list_presets(DEFAULT_PRESETS_DIR)
    preset_map = {f"{p['id']} ({p['book_type']})": p["path"] for p in presets}
    if preset_map:
        sel_preset_lbl = st.selectbox("Strategy Preset Recipe", list(preset_map.keys()))
        c_p1, c_p2 = st.columns(2)
        if c_p1.button("Load Preset", use_container_width=True):
            st.session_state["active_cfg"] = OptimizationConfig.load(Path(preset_map[sel_preset_lbl]))
            st.session_state["loaded_preset_id"] = Path(preset_map[sel_preset_lbl]).stem
            st.session_state["opt_result"] = None
            st.rerun()
        cfg_up = c_p2.file_uploader("JSON", type=["json", "yaml", "yml"], label_visibility="collapsed")
        if cfg_up is not None:
            raw_txt = cfg_up.read().decode("utf-8")
            try:
                loaded_d = json.loads(raw_txt)
            except Exception:
                import yaml
                loaded_d = yaml.safe_load(raw_txt)
            st.session_state["active_cfg"] = OptimizationConfig.from_dict(loaded_d)
            st.success("Loaded uploaded config!")

    cfg: OptimizationConfig = st.session_state["active_cfg"]

    st.divider()
    st.markdown("#### Mandate & Core Settings")

    book_opts = [b.value for b in BookType]
    sel_book = st.selectbox("Book Type", book_opts, index=book_opts.index(cfg.constraints.book_type.value))
    if sel_book != cfg.constraints.book_type.value:
        cfg.constraints.book_type = BookType(sel_book)
        if cfg.constraints.book_type == BookType.LONG_ONLY:
            cfg.constraints.net_exposure_min = cfg.constraints.net_exposure_max = 1.0
            cfg.constraints.gross_exposure_max = 1.0
            cfg.constraints.max_short_exposure = 0.0
        elif cfg.constraints.book_type == BookType.ACTIVE_EXTENSION:
            cfg.constraints.net_exposure_min = cfg.constraints.net_exposure_max = 1.0
            cfg.constraints.gross_exposure_max = 1.60
            cfg.constraints.max_short_exposure = 0.30
        else:
            cfg.constraints.net_exposure_min = -0.02
            cfg.constraints.net_exposure_max = 0.02
            cfg.constraints.gross_exposure_max = 2.00
            cfg.constraints.max_short_exposure = 1.02

    obj_opts = [m.value for m in ObjectiveMode]
    sel_obj = st.selectbox("Objective Mode", obj_opts, index=obj_opts.index(cfg.objective.mode.value))
    cfg.objective.mode = ObjectiveMode(sel_obj)

    nav_m = st.number_input("Portfolio NAV ($M)", min_value=0.1, max_value=50000.0, value=float(cfg.nav_usd) / 1e6, step=5.0)
    cfg.nav_usd = float(nav_m) * 1e6

    bm_opts = [b.value for b in BenchmarkType]
    sel_bm = st.selectbox("Benchmark", bm_opts, index=bm_opts.index(cfg.benchmark_type.value))
    cfg.benchmark_type = BenchmarkType(sel_bm)
    if cfg.benchmark_type in (BenchmarkType.TOP_500_CAP, BenchmarkType.TOP_1000_CAP, BenchmarkType.FULL_CAP):
        cfg.deduplicate_benchmark_cik = st.checkbox(
            "Deduplicate Multi-Class CIKs in Benchmark",
            value=bool(cfg.deduplicate_benchmark_cik),
        )

    # File Uploaders
    with st.expander("Portfolio, Tax Lots & Signal Uploads", expanded=False):
        up_bm = st.file_uploader("Custom Benchmark / ETF Holdings CSV", type=["csv"], key="up_bm")
        up_init = st.file_uploader("Initial Portfolio Holdings CSV (ticker,weight)", type=["csv"], key="up_init")
        use_bm_as_init = st.checkbox(
            "Initialize from Benchmark (if no Holdings/Lots uploaded)",
            value=(cfg.constraints.book_type == BookType.LONG_ONLY),
        )
        up_lots = st.file_uploader("Tax Lots CSV (lot_id,ticker,shares,cost_basis,acquired_date)", type=["csv"], key="up_lots")
        if st.button("Generate Demo Multi-Lot Portfolio (Top 80)", use_container_width=True):
            bm_tmp = build_proxy_benchmark(risk_data, BenchmarkType.TOP_500_CAP)
            top80 = bm_tmp.sort_values(ascending=False).head(80)
            top80 = top80 / top80.sum()
            st.session_state["demo_tax_lots_df"] = build_synthetic_tax_lots_demo(risk_data, top80, cfg.nav_usd)
            cfg.tax.enabled = True
            st.success("Generated 160 realistic ST/LT demo lots (80 names)!")
        if st.session_state["demo_tax_lots_df"] is not None:
            if st.button("Clear Demo Tax Lots", use_container_width=True):
                st.session_state["demo_tax_lots_df"] = None
                st.rerun()

        up_recent_sales = st.file_uploader("Recent 30d Loss Sales CSV (ticker,sale_date)", type=["csv"], key="up_sales")
        up_recent_trades = st.file_uploader("Recent 30d Household Trades CSV (ticker,trade_date,side,shares,account_type)", type=["csv"], key="up_rtrades")
        up_locates = st.file_uploader("Short Locates & Recalls CSV (ticker,max_short_usd,recall,borrow_bps)", type=["csv"], key="up_locates")
        up_alpha = st.file_uploader("Custom Alpha CSV (ticker,alpha or alpha_bps)", type=["csv"], key="up_alpha")
        up_scores = st.file_uploader("Custom Score CSV (ticker,score -> score-to-alpha)", type=["csv"], key="up_scores")
        up_restr = st.file_uploader("Restrictions CSV (ticker,restriction,...)", type=["csv"], key="up_restr")
        up_tc = st.file_uploader("Custom Linear TC CSV (ticker,tc_bps)", type=["csv"], key="up_tc")
        up_borrow = st.file_uploader("Custom Short Borrow CSV (ticker,borrow_bps)", type=["csv"], key="up_borrow")

    st.divider()
    run_btn = st.button("Run Optimization", type="primary", use_container_width=True)
    st.caption("Analytical research tool only — not tax, legal, or investment advice.")


# ------------------------------------------------------------------
# Parse Uploaded Inputs
# ------------------------------------------------------------------
input_hashes: dict[str, str] = {}
bm_weights_override = None
init_weights_override = None
custom_alpha_override = None
custom_scores_override = None
tax_lots_source = None
recent_loss_sales_df = None
recent_trades_df = None
locate_caps_override = None
recalled_tickers_override = None
custom_tc_override = None
custom_borrow_override = None
upload_warnings: list[str] = []

if up_bm is not None:
    parsed = parse_benchmark_csv(up_bm.getvalue(), risk_data)
    bm_weights_override = parsed["weights"]
    if parsed["sha256"]:
        input_hashes["benchmark_csv"] = parsed["sha256"]
    if parsed["unmapped"]:
        upload_warnings.append(f"Benchmark CSV unmapped tickers ({len(parsed['unmapped'])}): {', '.join(parsed['unmapped'][:10])}")

if up_init is not None:
    parsed = parse_weights_csv(up_init.getvalue(), risk_data, normalize=False, nav_usd=cfg.nav_usd)
    init_weights_override = parsed["weights"]
    if parsed["sha256"]:
        input_hashes["initial_holdings_csv"] = parsed["sha256"]
    if parsed["unmapped"]:
        upload_warnings.append(f"Initial Holdings CSV unmapped tickers ({len(parsed['unmapped'])}): {', '.join(parsed['unmapped'][:10])}")

if up_lots is not None:
    tax_lots_source = up_lots.getvalue()
    cfg.tax.enabled = True
elif st.session_state["demo_tax_lots_df"] is not None:
    tax_lots_source = st.session_state["demo_tax_lots_df"]

if up_recent_sales is not None:
    recent_loss_sales_df, d_rs = parse_recent_loss_sales_csv(up_recent_sales.getvalue())
    if d_rs:
        input_hashes["recent_loss_sales_csv"] = d_rs

if up_recent_trades is not None:
    recent_trades_df, d_rt = parse_recent_trades_csv(up_recent_trades.getvalue())
    if d_rt:
        input_hashes["recent_trades_csv"] = d_rt

if up_locates is not None:
    lres = parse_locate_csv(up_locates.getvalue(), risk_data, cfg.nav_usd)
    locate_caps_override = lres["locate_caps"]
    recalled_tickers_override = lres["recalled_tickers"]
    if lres["borrow_rates"] is not None:
        custom_borrow_override = lres["borrow_rates"]
    if lres["sha256"]:
        input_hashes["locates_csv"] = lres["sha256"]
    if lres["unmapped"]:
        upload_warnings.append(f"Locates CSV unmapped tickers ({len(lres['unmapped'])}): {', '.join(lres['unmapped'][:10])}")

if up_alpha is not None:
    parsed = parse_alpha_csv(up_alpha.getvalue(), risk_data)
    custom_alpha_override = parsed["alpha"]
    if parsed["sha256"]:
        input_hashes["alpha_csv"] = parsed["sha256"]

if up_scores is not None:
    parsed = parse_score_csv(up_scores.getvalue(), risk_data)
    custom_scores_override = parsed["scores"]
    if parsed["sha256"]:
        input_hashes["scores_csv"] = parsed["sha256"]

if up_restr is not None:
    rdict = parse_restrictions_csv(up_restr.getvalue())
    cfg.constraints.excluded_tickers = sorted(set(cfg.constraints.excluded_tickers + rdict["excluded_tickers"]))
    cfg.constraints.do_not_buy = sorted(set(cfg.constraints.do_not_buy + rdict["do_not_buy"]))
    cfg.constraints.do_not_sell = sorted(set(cfg.constraints.do_not_sell + rdict["do_not_sell"]))
    cfg.constraints.do_not_short = sorted(set(cfg.constraints.do_not_short + rdict["do_not_short"]))
    cfg.constraints.no_trade = sorted(set(cfg.constraints.no_trade + rdict["no_trade"]))
    cfg.constraints.asset_bounds.update(rdict["asset_bounds"])
    cfg.constraints.locked_weights.update(rdict["locked_weights"])
    if rdict["sha256"]:
        input_hashes["restrictions_csv"] = rdict["sha256"]

if up_tc is not None:
    parsed = parse_per_ticker_bps_csv(up_tc.getvalue(), risk_data, ("tc_bps", "spread_bps", "tc", "cost_bps"))
    custom_tc_override = parsed["values"]

if up_borrow is not None:
    parsed = parse_per_ticker_bps_csv(up_borrow.getvalue(), risk_data, ("borrow_bps", "borrow_rate", "fee_bps"))
    custom_borrow_override = parsed["values"]


def _resolve_initial_weights() -> pd.Series | None:
    if init_weights_override is not None:
        return init_weights_override
    if tax_lots_source is not None:
        return None  # derived directly from tax lots
    if use_bm_as_init and cfg.benchmark_type != BenchmarkType.NONE:
        return bm_weights_override if bm_weights_override is not None else build_proxy_benchmark(
            risk_data, cfg.benchmark_type, cfg.deduplicate_benchmark_cik
        )
    return None


# Execute solve when button pressed
if run_btn:
    with st.spinner("Solving low-rank conic optimization on full US equity universe..."):
        try:
            res_obj = run_optimization(
                risk_data,
                cfg,
                initial_weights=_resolve_initial_weights(),
                benchmark_weights=bm_weights_override,
                custom_alpha=custom_alpha_override,
                custom_scores=custom_scores_override,
                tax_lots=tax_lots_source,
                recent_loss_sales=recent_loss_sales_df,
                recent_trades=recent_trades_df,
                custom_tc=custom_tc_override,
                custom_borrow=custom_borrow_override,
                locate_caps=locate_caps_override,
                recalled_tickers=recalled_tickers_override,
                input_sha256=input_hashes,
            )
            st.session_state["opt_result"] = res_obj
        except Exception as exc:
            st.error(f"Optimization failed: {exc}")

opt_res: OptimizationResult | None = st.session_state.get("opt_result")

# ------------------------------------------------------------------
# Header Hero Banner
# ------------------------------------------------------------------
status_pills = (
    f"<span class='pill'>Risk Model: {risk_data.run_id} ({risk_data.n_assets:,} stocks)</span>"
    f"<span class='pill'>Book: {cfg.constraints.book_type.value}</span>"
    f"<span class='pill'>Mode: {cfg.objective.mode.value}</span>"
    f"<span class='pill'>NAV: {_fmt_usd(cfg.nav_usd)}</span>"
)
if opt_res is not None:
    ws_pill = (
        "<span class='pill pill-ok'>IRS §1091 Audit: PASSED</span>"
        if opt_res.kpis["wash_sale_audit_passed"]
        else "<span class='pill pill-warn'>IRS §1091 Audit: VIOLATION</span>"
    )
    el_pill = "<span class='pill pill-amber'>Elastic Relaxed</span>" if opt_res.used_elastic_relaxation else ""
    status_pills += (
        f"<span class='pill pill-ok'>{opt_res.solver_used} ({opt_res.solve_time_sec:.2f}s)</span>"
        f"{ws_pill}{el_pill}"
    )

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">US Equity Portfolio Optimizer <span style="font-weight:400;color:#38BDF8;">| {cfg.name}</span></div>
        <div class="hero-sub">{status_pills}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

for uw in upload_warnings:
    st.warning(uw)
if opt_res is not None:
    for w_msg in opt_res.warnings:
        st.warning(w_msg)


# ------------------------------------------------------------------
# Seven Interactive Tabs
# ------------------------------------------------------------------
(
    tab_setup,
    tab_summary,
    tab_blotter,
    tab_tax,
    tab_diag,
    tab_frontier,
    tab_compare,
) = st.tabs(
    [
        "1. Strategy & Constraints Setup",
        "2. Portfolio Summary & Risk Attribution",
        "3. Holdings & Trade Blotter",
        "4. Tax-Lot & IRS §1091 Wash-Sale Center",
        "5. Constraints, Shadow Prices & Diagnostics",
        "6. Efficient Frontier & Trade-Off Explorer",
        "7. Presets & Saved Runs Compare",
    ]
)


# ==================================================================
# TAB 1: STRATEGY & CONSTRAINTS SETUP
# ==================================================================
with tab_setup:
    c_top1, c_top2 = st.columns([2.2, 1.0])
    cfg.name = c_top1.text_input("Strategy Name", value=cfg.name)
    cfg.description = c_top2.text_input("Notes / Description", value=cfg.description)

    with st.expander("Objective Weights, Alpha Engine & Costs", expanded=True):
        o1, o2, o3, o4 = st.columns(4)
        cfg.objective.risk_aversion_active_factor = o1.number_input("Active Factor λ_F", 0.0, 200.0, float(cfg.objective.risk_aversion_active_factor), 0.5)
        cfg.objective.risk_aversion_active_specific = o2.number_input("Active Specific λ_S", 0.0, 200.0, float(cfg.objective.risk_aversion_active_specific), 0.5)
        cfg.objective.risk_aversion_total_factor = o3.number_input("Total Factor λ_tot,F", 0.0, 200.0, float(cfg.objective.risk_aversion_total_factor), 0.5)
        cfg.objective.risk_aversion_total_specific = o4.number_input("Total Specific λ_tot,S", 0.0, 200.0, float(cfg.objective.risk_aversion_total_specific), 0.5)

        st.markdown("**Style-Factor Composite Alpha / Factor Tilt Builder**")
        ac1, ac2, ac3, ac4 = st.columns([1.2, 1.0, 1.0, 1.0])
        cfg.alpha.alpha_scale = ac1.number_input("Composite Alpha Ann Std", 0.0, 0.25, float(cfg.alpha.alpha_scale), 0.005, format="%.4f")
        cfg.alpha.ic = ac2.number_input("Score-to-Alpha IC", 0.0, 0.50, float(cfg.alpha.ic), 0.01)
        cfg.alpha.neutralize_market = ac3.checkbox("Neutralize Alpha to Market", value=bool(cfg.alpha.neutralize_market))
        cfg.alpha.neutralize_sectors = ac4.checkbox("Neutralize Alpha to Sectors", value=bool(cfg.alpha.neutralize_sectors))

        target_dict = cfg.objective.factor_tilt_weights if cfg.objective.mode == ObjectiveMode.FACTOR_TILT else cfg.alpha.factor_weights
        fw_df = pd.DataFrame(
            [{"Style Factor": sf, "Weight": float(target_dict.get(sf, 0.0))} for sf in risk_data.style_factors]
        )
        edited_fw = st.data_editor(fw_df, hide_index=True, use_container_width=True, key="style_alpha_editor")
        new_fw = {r["Style Factor"]: float(r["Weight"]) for _, r in edited_fw.iterrows() if abs(float(r["Weight"])) > 1e-9}
        if cfg.objective.mode == ObjectiveMode.FACTOR_TILT:
            cfg.objective.factor_tilt_weights = new_fw
        else:
            cfg.alpha.factor_weights = new_fw
            cfg.alpha.source = "factor_composite" if new_fw else "none"

        st.markdown("**Transaction Costs, 3/2-Power Market Impact & Short Borrow**")
        tc1, tc2, tc3, tc4, tc5 = st.columns(5)
        cfg.costs.enable_linear_tc = tc1.checkbox("Linear TC", value=bool(cfg.costs.enable_linear_tc))
        cfg.costs.linear_tc_bps = tc2.number_input("Flat TC (bps)", 0.0, 100.0, float(cfg.costs.linear_tc_bps), 1.0)
        cfg.costs.use_liquidity_spread_model = tc3.checkbox("Liquidity Spread Proxy", value=bool(cfg.costs.use_liquidity_spread_model))
        cfg.costs.enable_market_impact = tc4.checkbox("3/2-Power Market Impact", value=bool(cfg.costs.enable_market_impact))
        cfg.costs.market_impact_kappa = tc5.number_input("Impact κ", 0.0, 2.0, float(cfg.costs.market_impact_kappa), 0.05)

        bc1, bc2, bc3, bc4, bc5 = st.columns(5)
        cfg.costs.cost_aversion = bc1.number_input("Cost Aversion Multiplier", 0.0, 10.0, float(cfg.costs.cost_aversion), 0.25)
        cfg.costs.enable_borrow_cost = bc2.checkbox("Short Borrow Fee (Separate)", value=bool(cfg.costs.enable_borrow_cost))
        cfg.costs.borrow_rate_crowded_bps = bc3.number_input("Crowded Borrow Model (bps)", 0.0, 3000.0, float(cfg.costs.borrow_rate_crowded_bps), 50.0)
        cfg.costs.borrow_rate_extreme_bps = bc4.number_input("Extreme Borrow Model (bps)", 0.0, 5000.0, float(cfg.costs.borrow_rate_extreme_bps), 100.0)
        cfg.costs.enable_short_dividend_cost = bc5.checkbox("Short Dividends Owed", value=bool(cfg.costs.enable_short_dividend_cost))

        st.markdown("**Net Financing on Long Extension (Debit Paid vs. Short Cash Rebate Earned)**")
        fn0, fn1, fn2, fn3, fn4, fn5 = st.columns(6)
        cfg.costs.enable_financing = fn0.checkbox("Enable Net Financing", value=bool(cfg.costs.enable_financing))
        cfg.costs.use_risk_model_reference_rate = fn1.checkbox("Use 3M Treasury (As-Of)", value=bool(cfg.costs.use_risk_model_reference_rate))
        cfg.costs.reference_rate = fn2.number_input("Fallback Ref Rate (%)", 0.0, 20.0, float(cfg.costs.reference_rate) * 100.0, 0.25) / 100.0
        cfg.costs.debit_spread_bps = fn3.number_input("Debit Spread (bps: 60 / 152)", 0.0, 500.0, float(cfg.costs.debit_spread_bps), 10.0)
        cfg.costs.rebate_spread_bps = fn4.number_input("Rebate Spread Assump. (bps)", 0.0, 500.0, float(cfg.costs.rebate_spread_bps), 10.0)
        cfg.costs.no_short_rebate = fn5.checkbox("No Short Rebate (0%)", value=bool(cfg.costs.no_short_rebate))

    with st.expander("Book Exposures, Risk Caps, Turnover & Asset Bounds", expanded=True):
        b1, b2, b3, b4, b5 = st.columns(5)
        cfg.constraints.max_weight = b1.number_input("Max Long Weight", 0.005, 1.0, float(cfg.constraints.max_weight), 0.005, format="%.3f")
        cfg.constraints.max_short_weight = b2.number_input("Max Short Mag", 0.0, 1.0, float(cfg.constraints.max_short_weight), 0.005, format="%.3f")
        te_in = b3.number_input("Max Active TE (0=off)", 0.0, 0.50, float(cfg.constraints.max_tracking_error or 0.0), 0.0025, format="%.4f")
        cfg.constraints.max_tracking_error = te_in if te_in > 0 else None
        vol_in = b4.number_input("Max Total Vol (0=off)", 0.0, 1.0, float(cfg.constraints.max_total_vol or 0.0), 0.005, format="%.4f")
        cfg.constraints.max_total_vol = vol_in if vol_in > 0 else None
        to_in = b5.number_input("Max 1-Way Turnover (0=off)", 0.0, 5.0, float(cfg.constraints.max_turnover or 0.0), 0.05, format="%.2f")
        cfg.constraints.max_turnover = to_in if to_in > 0 else None

        if cfg.constraints.book_type != BookType.LONG_ONLY:
            ls1, ls2, ls3, ls4, ls5 = st.columns(5)
            cfg.constraints.net_exposure_min = ls1.number_input("Net Exp Min", -2.0, 2.0, float(cfg.constraints.net_exposure_min), 0.05)
            cfg.constraints.net_exposure_max = ls2.number_input("Net Exp Max", -2.0, 2.0, float(cfg.constraints.net_exposure_max), 0.05)
            cfg.constraints.gross_exposure_max = ls3.number_input("Gross Exp Max", 0.2, 5.0, float(cfg.constraints.gross_exposure_max), 0.10)
            cfg.constraints.max_short_exposure = ls4.number_input("Max Short Book", 0.0, 3.0, float(cfg.constraints.max_short_exposure), 0.05)
            b_lo = ls5.number_input("Dollar Beta Min (-9=off)", -9.0, 3.0, float(cfg.constraints.beta_min if cfg.constraints.beta_min is not None else -9.0), 0.05)
            cfg.constraints.beta_min = b_lo if b_lo > -8.9 else None
            b_hi = st.number_input("Dollar Beta Max (9=off)", -3.0, 9.0, float(cfg.constraints.beta_max if cfg.constraints.beta_max is not None else 9.0), 0.05)
            cfg.constraints.beta_max = b_hi if b_hi < 8.9 else None

        ab1, ab2, ab3 = st.columns(3)
        act_b = ab1.number_input("Active Weight ±Band (0=off)", 0.0, 0.25, float(abs(cfg.constraints.active_weight_max) if cfg.constraints.active_weight_max else 0.0), 0.005, format="%.3f")
        cfg.constraints.active_weight_min = -act_b if act_b > 0 else None
        cfg.constraints.active_weight_max = act_b if act_b > 0 else None
        excl_str = ab2.text_input("Excluded Tickers (comma-sep)", value=", ".join(cfg.constraints.excluded_tickers))
        cfg.constraints.excluded_tickers = [t.strip().upper() for t in excl_str.split(",") if t.strip()]
        dnb_str = ab3.text_input("Do-Not-Buy Tickers (comma-sep)", value=", ".join(cfg.constraints.do_not_buy))
        cfg.constraints.do_not_buy = [t.strip().upper() for t in dnb_str.split(",") if t.strip()]

    with st.expander("11 GICS-Like Sector & Style Factor Bounds", expanded=False):
        sec_col, sty_col = st.columns(2)
        with sec_col:
            sec_band = st.number_input(
                "Default Sector Active ±Band (0=off)", 0.0, 0.50,
                float(cfg.constraints.default_sector_active_band or 0.0), 0.005, format="%.3f",
            )
            cfg.constraints.default_sector_active_band = sec_band if sec_band > 0 else None
            sec_names, _ = risk_data.sector_matrix()
            sec_rows = []
            for sn in sec_names:
                ab = cfg.constraints.sector_active_bounds.get(sn, [None, None])
                sec_rows.append({"Sector": sn, "Active Min": ab[0], "Active Max": ab[1]})
            ed_sec = st.data_editor(pd.DataFrame(sec_rows), hide_index=True, use_container_width=True, key="sec_bounds_ed")
            cfg.constraints.sector_active_bounds = {
                r["Sector"]: [
                    None if pd.isna(r["Active Min"]) else float(r["Active Min"]),
                    None if pd.isna(r["Active Max"]) else float(r["Active Max"]),
                ]
                for _, r in ed_sec.iterrows()
                if not (pd.isna(r["Active Min"]) and pd.isna(r["Active Max"]))
            }
        with sty_col:
            sty_band = st.number_input(
                "Default Style Active ±Band (σ, 0=off)", 0.0, 3.0,
                float(cfg.constraints.default_style_active_band or 0.0), 0.05, format="%.2f",
            )
            cfg.constraints.default_style_active_band = sty_band if sty_band > 0 else None
            sty_rows = []
            for sf in risk_data.style_factors:
                ab = cfg.constraints.style_active_bounds.get(sf, [None, None])
                sty_rows.append({"Style": sf, "Active Min (σ)": ab[0], "Active Max (σ)": ab[1]})
            ed_sty = st.data_editor(pd.DataFrame(sty_rows), hide_index=True, use_container_width=True, key="sty_bounds_ed")
            cfg.constraints.style_active_bounds = {
                r["Style"]: [
                    None if pd.isna(r["Active Min (σ)"]) else float(r["Active Min (σ)"]),
                    None if pd.isna(r["Active Max (σ)"]) else float(r["Active Max (σ)"]),
                ]
                for _, r in ed_sty.iterrows()
                if not (pd.isna(r["Active Min (σ)"]) and pd.isna(r["Active Max (σ)"]))
            }

    with st.expander("Liquidity, Short Crowding, Tax & Cardinality Controls", expanded=False):
        lq1, lq2, lq3, lq4 = st.columns(4)
        dtl_v = lq1.number_input("Max Days-to-Liquidate (0=off)", 0.0, 30.0, float(cfg.constraints.max_days_to_liquidate or 0.0), 0.5)
        cfg.constraints.max_days_to_liquidate = dtl_v if dtl_v > 0 else None
        cfg.constraints.adv_participation = lq2.slider("ADV Participation %", 1, 30, int(round(cfg.constraints.adv_participation * 100))) / 100.0
        tr_adv = lq3.number_input("Max Trade % of ADV (0=off)", 0.0, 1.0, float(cfg.constraints.max_trade_adv_pct or 0.0), 0.05)
        cfg.constraints.max_trade_adv_pct = tr_adv if tr_adv > 0 else None
        min_adv_m = lq4.number_input("Min 21d ADV ($M, 0=off)", 0.0, 100.0, float((cfg.constraints.min_adv_usd or 0.0) / 1e6), 1.0)
        cfg.constraints.min_adv_usd = min_adv_m * 1e6 if min_adv_m > 0 else None

        cr1, cr2, cr3, cr4 = st.columns(4)
        cfg.constraints.block_extreme_squeeze_shorts = cr1.checkbox("Block Extreme Squeeze Shorts", value=bool(cfg.constraints.block_extreme_squeeze_shorts))
        cfg.constraints.block_crowded_shorts = cr2.checkbox("Block All Crowded Shorts", value=bool(cfg.constraints.block_crowded_shorts))
        cr_pct = cr3.number_input("Max Crowded Short % (0=off)", 0.0, 1.0, float(cfg.constraints.max_crowded_short_pct or 0.0), 0.05)
        cfg.constraints.max_crowded_short_pct = cr_pct if cr_pct > 0 else None
        dtc_cap = cr4.number_input("Max Weighted Short DTC (0=off)", 0.0, 25.0, float(cfg.constraints.max_weighted_short_dtc or 0.0), 0.5)
        cfg.constraints.max_weighted_short_dtc = dtc_cap if dtc_cap > 0 else None

        st.markdown("**Two-Sided Tax-Lot, §1259 Constructive-Sale & §1091 Wash-Sale Settings**")
        tx1, tx2, tx3, tx4, tx5 = st.columns(5)
        cfg.tax.enabled = tx1.checkbox("Enable Tax Optimization", value=bool(cfg.tax.enabled))
        cfg.tax.st_tax_rate = tx2.number_input("ST Rate (40.8% incl. NIIT)", 0.0, 0.65, float(cfg.tax.st_tax_rate), 0.01, format="%.3f")
        cfg.tax.lt_tax_rate = tx3.number_input("LT Rate (23.8% incl. NIIT)", 0.0, 0.50, float(cfg.tax.lt_tax_rate), 0.01, format="%.3f")
        cfg.tax.tax_aversion = tx4.number_input("Tax Aversion γ_tax", 0.0, 10.0, float(cfg.tax.tax_aversion), 0.25)
        ws_modes = [m.value for m in WashSaleMode]
        cfg.tax.wash_sale_mode = WashSaleMode(tx5.selectbox("Wash-Sale Guard", ws_modes, index=ws_modes.index(cfg.tax.wash_sale_mode.value)))

        txb1, txb2 = st.columns(2)
        cfg.tax.enforce_constructive_sale_1259 = txb1.checkbox("Symmetric Household Long/Short CIK Guard (§1233/§1259, gain or loss)", value=bool(cfg.tax.enforce_constructive_sale_1259))
        cfg.tax.hard_block_prior_30d_buys = txb2.checkbox("Hard-Block Prior 30d Buys (off = partial disallowance)", value=bool(cfg.tax.hard_block_prior_30d_buys))

        st.markdown("**Per-Book Cardinality, Min-Holding & Hard/Soft Hierarchy**")
        cd1, cd2, cd3, cd4, cd5, cd6 = st.columns(6)
        cm_opts = [m.value for m in CardinalityMode]
        cfg.cardinality.mode = CardinalityMode(cd1.selectbox("Cardinality Mode", cm_opts, index=cm_opts.index(cfg.cardinality.mode.value)))
        ml_v = cd2.number_input("Max Long Names (0=off)", 0, 4000, int(cfg.cardinality.max_long_names or 0), 10)
        cfg.cardinality.max_long_names = int(ml_v) if ml_v > 0 else None
        ms_v = cd3.number_input("Max Short Names (-1=off)", -1, 4000, int(cfg.cardinality.max_short_names if cfg.cardinality.max_short_names is not None else -1), 5)
        cfg.cardinality.max_short_names = int(ms_v) if ms_v >= 0 else None
        cfg.cardinality.min_holding_weight = cd4.number_input("Min Holding Wt", 0.0, 0.10, float(cfg.cardinality.min_holding_weight), 0.0005, format="%.4f")
        cfg.cardinality.min_trade_weight = cd5.number_input("Min Trade Wt", 0.0, 0.10, float(cfg.cardinality.min_trade_weight), 0.001, format="%.4f")
        cfg.constraints.auto_relax_on_infeasible = cd6.checkbox("Auto-Relax on Infeasible", value=bool(cfg.constraints.auto_relax_on_infeasible))

        prio_opts = [p.value for p in ConstraintPriority]
        prio_cols = st.columns(5)
        for idx_g, grp_name in enumerate(("tracking_error", "turnover", "sector", "style", "tax")):
            cur_p = cfg.constraints.get_priority(grp_name).value
            cfg.constraints.priorities[grp_name] = prio_cols[idx_g].selectbox(
                f"{grp_name.replace('_', ' ').title()} Priority",
                prio_opts,
                index=prio_opts.index(cur_p),
                key=f"prio_{grp_name}",
            )


# ==================================================================
# TAB 2: PORTFOLIO SUMMARY & RISK ATTRIBUTION
# ==================================================================
with tab_summary:
    if opt_res is None:
        st.info("Configure your strategy in Tab 1 (or select a preset in the sidebar) and click **Run Optimization**.")
    else:
        k = opt_res.kpis
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Ann Vol", f"{k['total_vol']*100:.2f}%", f"{(k['total_vol'] - k['initial_total_vol'])*100:+.2f}%")
        te_str = f"{k['active_te']*100:.2f}%" if np.isfinite(k["active_te"]) else "N/A"
        te_delta = f"{(k['active_te'] - k['initial_active_te'])*100:+.2f}%" if (np.isfinite(k["active_te"]) and np.isfinite(k["initial_active_te"])) else None
        m2.metric("Active Tracking Error", te_str, te_delta)
        m3.metric("Net Expected Return (Pre-Tax)", f"{k['net_expected_return']*100:+.2f}%", f"Alpha {k['expected_alpha']*100:+.2f}%")
        ir_val = k["ex_ante_ir"] if np.isfinite(k["ex_ante_ir"]) else k["ex_ante_sharpe"]
        ir_lbl = "Ex-Ante IR" if np.isfinite(k["ex_ante_ir"]) else "Ex-Ante Sharpe"
        m4.metric(ir_lbl, f"{ir_val:.2f}" if np.isfinite(ir_val) else "N/A", f"TC {k['transfer_coefficient']:.2f}" if np.isfinite(k["transfer_coefficient"]) else None)
        m5.metric("1-Way Turnover", f"{k['turnover_1way']*100:.1f}%", f"{k['n_trades']} trades")
        tax_lbl = "Tax Value (One-Time, Synth)" if k.get("is_synthetic_lots") else "Tax Value (One-Time)"
        m6.metric(tax_lbl, f"{k['rebalance_tax_value_bps']:+.1f} bps", _fmt_usd(k["rebalance_tax_value_usd"]))

        if k.get("is_synthetic_lots"):
            st.warning("Synthetic demo tax lots are loaded. One-time rebalance tax value is illustrative only and must not be cited as an annual strategy return.")

        # Dedicated Financing & Short Carrying Cost Breakdown Bar (O5, O6, C3)
        f_k1, f_k2, f_k3, f_k4, f_k5 = st.columns(5)
        f_k1.metric("Financing Debit Paid", f"{k['financing_debit_bps']:.1f} bps", f"Ref {k.get('reference_rate_pct', 0.0):.2f}%")
        f_k2.metric("Short Cash Rebate Earned", f"+{k['financing_rebate_bps']:.1f} bps", f"Spread {k.get('rebate_spread_bps_assumption', 50.0):.0f}bp assump.")
        f_k3.metric("Short Borrow Paid", f"{k['borrow_cost_bps']:.1f} bps", k.get("borrow_model_label", ""))
        f_k4.metric("Short Dividends Owed", f"{k['short_dividend_bps']:.1f} bps")
        f_k5.metric("Net Financing + Borrow + Div", f"{k['net_financing_and_borrow_bps']:+.1f} bps", k.get("reference_rate_source", ""))

        st.caption(
            f"Euler Risk Reconciliation: "
            f"Total Vol diff = `{opt_res.reconciliation['total_vol_abs_diff']:.2e}` | "
            f"Active TE diff = `{opt_res.reconciliation['active_te_abs_diff']:.2e}`"
        )

        # Euler Attribution + Implied Alpha vs Input Alpha
        c_eul, c_imp = st.columns([1.05, 1.0])
        with c_eul:
            use_act_attr = (not opt_res.group_attribution_active.empty) and st.checkbox("Show Active TE Euler Attribution", value=False)
            g_df = opt_res.group_attribution_active if use_act_attr else opt_res.group_attribution_total
            fig_eul = go.Figure()
            fig_eul.add_trace(go.Bar(name="Initial %", x=g_df["component"], y=g_df["initial_pct"], marker_color="#64748B"))
            fig_eul.add_trace(
                go.Bar(
                    name="Optimal %", x=g_df["component"], y=g_df["optimal_pct"],
                    marker_color=["#38BDF8", "#818CF8", "#34D399", "#FBBF24"],
                    text=[f"{v:.1f}%" for v in g_df["optimal_pct"]],
                    textposition="outside",
                )
            )
            fig_eul.update_layout(
                barmode="group",
                title="Exact Euler Volatility Attribution (Sums to 100%)",
                yaxis_title="% of Volatility",
            )
            st.plotly_chart(_style_fig(fig_eul, height=370), use_container_width=True)

        with c_imp:
            wdf = opt_res.weights_df
            sc_df = wdf[(wdf["optimal_weight"].abs() > 1e-5) | (wdf["active_weight"].abs() > 1e-5)].head(400)
            fig_imp = px.scatter(
                sc_df,
                x=sc_df["alpha"] * 100.0,
                y=sc_df["implied_alpha"] * 100.0,
                color="gics_sector",
                size=sc_df["optimal_weight"].abs().clip(lower=0.001),
                hover_name="ticker",
                title="Implied Alpha vs. Input Alpha (Top Active/Held Positions)",
                labels={"x": "Input Alpha (Ann %)", "y": "Implied Alpha (Ann %)", "gics_sector": "Sector"},
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(_style_fig(fig_imp, height=370), use_container_width=True)

        # Active Style & Sector Exposure Comparisons
        c_sty, c_sec = st.columns(2)
        with c_sty:
            sdf = opt_res.style_exposures
            fig_sty = go.Figure()
            fig_sty.add_trace(go.Bar(name="Initial Active", y=sdf["factor"], x=sdf["active_initial"], orientation="h", marker_color="rgba(148,163,184,0.55)"))
            fig_sty.add_trace(go.Bar(name="Optimal Active", y=sdf["factor"], x=sdf["active_optimal"], orientation="h", marker_color="#38BDF8"))
            fig_sty.add_vline(x=0.0, line_color="#64748B")
            fig_sty.update_layout(barmode="group", title="Active Style Factor Exposures (σ)", xaxis_title="Active Exposure (z-score)")
            st.plotly_chart(_style_fig(fig_sty, height=400), use_container_width=True)

        with c_sec:
            sec_df = opt_res.sector_exposures
            fig_sec = go.Figure()
            fig_sec.add_trace(go.Bar(name="Initial Active (%)", y=sec_df["sector"], x=sec_df["active_initial"] * 100.0, orientation="h", marker_color="rgba(148,163,184,0.55)"))
            fig_sec.add_trace(go.Bar(name="Optimal Active (%)", y=sec_df["sector"], x=sec_df["active_optimal"] * 100.0, orientation="h", marker_color="#34D399"))
            fig_sec.add_vline(x=0.0, line_color="#64748B")
            fig_sec.update_layout(barmode="group", title="Active GICS-Like Sector Weights (%)", xaxis_title="Active Weight (%)")
            st.plotly_chart(_style_fig(fig_sec, height=400), use_container_width=True)

        st.markdown("#### Before vs. After vs. Benchmark Summary")
        st.dataframe(
            opt_res.summary_table.style.format(
                {"Initial": "{:.2f}", "Optimal": "{:.2f}", "Benchmark": "{:.2f}", "Delta (Opt - Init)": "{:+.2f}"},
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )


# ==================================================================
# TAB 3: HOLDINGS & TRADE BLOTTER
# ==================================================================
with tab_blotter:
    if opt_res is None:
        st.info("Run an optimization to inspect holdings, trades, and export audit bundles.")
    else:
        ex1, ex2, ex3, ex4 = st.columns(4)
        ex1.download_button(
            "Download Holdings (weights.csv)",
            data=opt_res.weights_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{opt_res.run_id}_weights.csv",
            mime="text/csv",
            use_container_width=True,
        )
        ex2.download_button(
            "Download Trade Blotter (trades.csv)",
            data=opt_res.trades_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{opt_res.run_id}_trades.csv",
            mime="text/csv",
            use_container_width=True,
        )
        ex3.download_button(
            "Download Config (.json)",
            data=opt_res.config.to_json().encode("utf-8"),
            file_name=f"{opt_res.config.name}_config.json",
            mime="application/json",
            use_container_width=True,
        )
        if ex4.button("Save Full Audit Bundle to results/", type="primary", use_container_width=True):
            saved_path = save_optimization_bundle(opt_res, results_root=DEFAULT_RESULTS_DIR)
            st.success(f"Saved atomic audit bundle to `{saved_path}`")

        st.markdown("#### Execution-Ready Trade Blotter")
        tdf = opt_res.trades_df
        if tdf.empty:
            st.info("No trades generated (optimal weights match initial weights).")
        else:
            tf1, tf2, tf3 = st.columns([1.0, 1.0, 1.5])
            side_filter = tf1.multiselect("Trade Side", ["BUY", "SELL", "SHORT", "COVER"], default=["BUY", "SELL", "SHORT", "COVER"])
            sec_opts = sorted(tdf["gics_sector"].dropna().unique().tolist())
            t_sec_filter = tf2.multiselect("GICS-Like Sector", sec_opts, default=[])
            t_search = tf3.text_input("Search Ticker / Name", value="", key="trade_search")

            t_view = tdf[tdf["side"].isin(side_filter)]
            if t_sec_filter:
                t_view = t_view[t_view["gics_sector"].isin(t_sec_filter)]
            if t_search.strip():
                q = t_search.strip().upper()
                t_view = t_view[t_view["ticker"].str.contains(q, na=False) | t_view["name"].str.upper().str.contains(q, na=False)]

            top25 = t_view.head(25).iloc[::-1]
            if not top25.empty:
                fig_tr = px.bar(
                    top25,
                    x="notional_usd",
                    y="ticker",
                    orientation="h",
                    color="pct_adv_21d",
                    color_continuous_scale="Plasma",
                    hover_data=["side", "weight_delta", "est_shares", "total_cost_bps", "crowding_tier"],
                    title="Top 25 Trades by USD Notional (Colored by % of 21d ADV)",
                    labels={"notional_usd": "Trade Notional ($)", "ticker": "", "pct_adv_21d": "% 21d ADV"},
                )
                st.plotly_chart(_style_fig(fig_tr, height=380), use_container_width=True)

            st.dataframe(t_view, use_container_width=True, hide_index=True, height=340)

        st.markdown("#### Optimal Portfolio Holdings")
        hf1, hf2, hf3 = st.columns([1.0, 1.0, 1.5])
        h_side = hf1.selectbox("Position Filter", ["All Held", "Long Only", "Short Only", "All Active / Benchmark"])
        w_view = opt_res.weights_df.copy()
        if h_side == "All Held":
            w_view = w_view[w_view["optimal_weight"].abs() > 1e-6]
        elif h_side == "Long Only":
            w_view = w_view[w_view["optimal_weight"] > 1e-6]
        elif h_side == "Short Only":
            w_view = w_view[w_view["optimal_weight"] < -1e-6]

        h_secs = sorted(w_view["gics_sector"].dropna().unique().tolist())
        h_sec_sel = hf2.multiselect("Filter Holdings Sector", h_secs, default=[])
        h_search = hf3.text_input("Search Holdings Ticker", value="", key="hold_search")
        if h_sec_sel:
            w_view = w_view[w_view["gics_sector"].isin(h_sec_sel)]
        if h_search.strip():
            q = h_search.strip().upper()
            w_view = w_view[w_view["ticker"].str.contains(q, na=False) | w_view["name"].str.upper().str.contains(q, na=False)]

        st.caption(f"Showing {len(w_view):,} positions (paginated/scrollable view).")
        st.dataframe(w_view, use_container_width=True, hide_index=True, height=380)


# ==================================================================
# TAB 4: TAX-LOT & IRS §1091 WASH-SALE CENTER
# ==================================================================
with tab_tax:
    if tax_lots_source is not None:
        preview_book = prepare_tax_lot_book(tax_lots_source, risk_data, cfg.nav_usd, cfg.tax, recent_loss_sales_df)
        emb = preview_book.embedded_summary()
        st.markdown("#### Pre-Trade Embedded Tax-Lot Ledger")
        tk1, tk2, tk3, tk4, tk5 = st.columns(5)
        tk1.metric("Total Lots / Loss Lots", f"{emb['n_lots']} / {emb['n_loss_lots']}")
        tk2.metric("ST Unrealized Loss", _fmt_usd(emb["st_unrealized_loss_usd"]))
        tk3.metric("LT Unrealized Loss", _fmt_usd(emb["lt_unrealized_loss_usd"]))
        tk4.metric("Harvestable Loss Pool", _fmt_usd(emb["harvestable_loss_usd"]))
        tk5.metric("30d Lookback Blocked Tickers", f"{len(preview_book.lookback_blocked_tickers)}")

        if not preview_book.lots_df.empty:
            fig_emb = px.histogram(
                preview_book.lots_df,
                x="unrealized_gain_usd",
                color="term",
                nbins=35,
                barmode="overlay",
                title="Embedded Unrealized Gain / Loss Distribution by Tax Term (ST vs LT)",
                labels={"unrealized_gain_usd": "Unrealized Gain / Loss ($)", "term": "Term"},
                color_discrete_map={"ST": "#FB7185", "LT": "#38BDF8"},
            )
            fig_emb.add_vline(x=0.0, line_dash="dash", line_color="#F8FAFC")
            st.plotly_chart(_style_fig(fig_emb, height=310), use_container_width=True)
    else:
        st.info("Upload a Tax Lots CSV or click **Generate Demo Multi-Lot Portfolio (Top 80)** in the sidebar to activate Tax-Loss Harvesting.")

    if opt_res is not None:
        ta = opt_res.tax_audit
        if ta["audit_passed"]:
            st.success(f"IRS §1091 Wash-Sale Audit PASSED — Zero 30-day lookback or same-rebalance cross-CIK violations (Passes: {opt_res.wash_sale_passes}).")
        else:
            st.error(f"IRS §1091 Wash-Sale Audit Flagged {len(ta['violations'])} Violation(s)!")
            st.dataframe(pd.DataFrame(ta["violations"]), use_container_width=True, hide_index=True)

        if ta["review_desk_exceptions"]:
            st.error(f"Review Desk Exceptions ({len(ta['review_desk_exceptions'])}): IRA / Permanent Disallowance Alert")
            st.dataframe(ta["review_desk_exceptions_df"], use_container_width=True, hide_index=True)

        rk1, rk2, rk3, rk4, rk5, rk6 = st.columns(6)
        rk1.metric("Lots Traded", f"{ta['n_lots_sold']}")
        rk2.metric("Net ST Realized", _fmt_usd(ta["net_st_gain_usd"]))
        rk3.metric("Net LT Realized", _fmt_usd(ta["net_lt_gain_usd"]))
        rk4.metric("Disallowed Wash Loss", _fmt_usd(ta.get("disallowed_loss_usd", 0.0)))
        rk5.metric("Net Tax Liability", _fmt_usd(ta["net_tax_liability_usd"]))
        rk6.metric("Tax Value (One-Time)", f"{ta['net_tax_alpha_bps']:+.1f} bps", _fmt_usd(ta["net_tax_alpha_usd"]))

        n_conf = int(ta.get("conflicted_lot_count", 0))
        pd_mode = str(ta.get("partial_disallowance_mode", "NONE"))
        fb_flag = bool(ta.get("partial_disallowance_fallback_triggered", False))
        gap_usd = float(ta.get("objective_vs_exact_gap_usd", 0.0))
        if fb_flag:
            st.warning(
                f"Partial-Disallowance Binary MILP Fallback Triggered ({n_conf} conflicted lot(s), "
                f"reason: {ta.get('partial_disallowance_fallback_reason')}) — fell back to conservative zero benefit; "
                f"Objective vs. Exact Tax Gap: {_fmt_usd(gap_usd)}."
            )
        elif n_conf > 0:
            st.caption(
                f"Partial-Disallowance Telemetry: `{n_conf}` conflicted lot(s) | Mode: `{pd_mode}` | "
                f"Fallback: `False` | Objective vs. Exact Tax Gap: `{_fmt_usd(gap_usd)}`."
            )

        ba_df = ta.get("wash_sale_basis_adjustments", pd.DataFrame())
        if isinstance(ba_df, pd.DataFrame) and not ba_df.empty:
            st.markdown("#### Wash-Sale Partial Disallowance & Replacement Basis Adjustment Ledger")
            st.download_button(
                "Download wash_sale_basis_adjustments.csv",
                data=ba_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{opt_res.run_id}_wash_sale_basis_adjustments.csv",
                mime="text/csv",
            )
            st.dataframe(ba_df, use_container_width=True, hide_index=True)

        lt_df = ta["tax_lots_trades"]
        lo_df = ta["wash_sale_lockout_30d"]
        tc_l, tc_r = st.columns([1.3, 1.0])
        with tc_l:
            st.markdown("#### Lot-by-Lot Harvest & Sell Schedule")
            if not lt_df.empty:
                st.download_button(
                    "Download tax_lots_trades.csv",
                    data=lt_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{opt_res.run_id}_tax_lots_trades.csv",
                    mime="text/csv",
                )
                st.dataframe(lt_df, use_container_width=True, hide_index=True, height=320)
            else:
                st.caption("No tax lots sold in this rebalance.")

        with tc_r:
            st.markdown("#### Active 30-Day Wash-Sale Lockouts (CIK Groups)")
            if not lo_df.empty:
                st.download_button(
                    "Download wash_sale_lockout_30d.csv",
                    data=lo_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{opt_res.run_id}_wash_sale_lockout_30d.csv",
                    mime="text/csv",
                )
                st.dataframe(lo_df, use_container_width=True, hide_index=True, height=320)
            else:
                st.caption("No active 30-day wash-sale lockouts.")

    # Standalone IRS §1091 Safe Tax-Loss Substitute Finder
    if risk_data.n_assets >= 2:
        st.divider()
        st.markdown("#### IRS §1091 Safe Tax-Loss Substitute Finder")
        harvested_tickers = []
        if opt_res is not None and not opt_res.tax_audit["tax_lots_trades"].empty:
            lt_loss = opt_res.tax_audit["tax_lots_trades"]
            harvested_tickers = sorted(lt_loss[lt_loss["realized_gain_usd"] < 0]["ticker"].unique().tolist())

        sub_choices = harvested_tickers + [t for t in sorted(risk_data.tickers) if t not in set(harvested_tickers)]
        default_sub = harvested_tickers[0] if harvested_tickers else ("GOOGL" if "GOOGL" in sub_choices else sub_choices[0])
        sc1, sc2, sc3 = st.columns([1.2, 0.9, 0.9])
        sub_ticker = sc1.selectbox("Target Harvested Ticker", sub_choices, index=sub_choices.index(default_sub))
        same_sec = sc2.checkbox("Same GICS-Like Sector Only", value=True)
        min_sub_adv = sc3.number_input("Min Substitute ADV ($M)", 0.5, 500.0, 5.0, 2.5) * 1e6

        sub_res = find_tax_loss_substitutes_from_risk_data(
            risk_data,
            target_ticker=sub_ticker,
            top_n=8,
            same_sector_only=same_sec,
            min_adv_usd=min_sub_adv,
            include_two_stock_baskets=True,
        )
        st.warning(
            f"IRS §1091 Blocked CIK Group `{sub_res['wash_sale_group_id']}`: "
            f"**{', '.join(sub_res['excluded_wash_sale_tickers'])}**"
        )
        sb1, sb2 = st.columns([1.25, 1.0])
        sb1.markdown("**Single-Stock Substitutes (Lowest Ex-Ante TE)**")
        sb1.dataframe(sub_res["single_substitutes"], use_container_width=True, hide_index=True)
        sb2.markdown("**Optimal 2-Stock Convex Substitute Baskets**")
        sb2.dataframe(sub_res["basket_substitutes"], use_container_width=True, hide_index=True)


# ==================================================================
# TAB 5: CONSTRAINTS, SHADOW PRICES & DIAGNOSTICS
# ==================================================================
with tab_diag:
    if opt_res is None:
        st.info("Run an optimization to inspect Transfer Coefficient, dual shadow prices, and crowding stress.")
    else:
        d_left, d_right = st.columns([0.9, 1.4])
        with d_left:
            tc_val = opt_res.diagnostics["transfer_coefficient"]
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=float(tc_val) if np.isfinite(tc_val) else 0.0,
                    number={"valueformat": ".3f"},
                    title={"text": "Transfer Coefficient (TC)"},
                    gauge={
                        "axis": {"range": [-1, 1]},
                        "bar": {"color": "#38BDF8"},
                        "steps": [
                            {"range": [-1, 0], "color": "rgba(244,63,94,0.22)"},
                            {"range": [0, 0.5], "color": "rgba(251,191,36,0.22)"},
                            {"range": [0.5, 1.0], "color": "rgba(16,185,129,0.25)"},
                        ],
                    },
                )
            )
            st.plotly_chart(_style_fig(fig_gauge, height=290, margin_t=50), use_container_width=True)

            st.markdown("#### Solver & Audit Fingerprints")
            diag_tbl = pd.DataFrame(
                [
                    ("Status", opt_res.status),
                    ("Solver Engine", opt_res.solver_used),
                    ("Solve Runtime", f"{opt_res.solve_time_sec:.3f} s"),
                    ("Elastic Relaxation Used", str(opt_res.used_elastic_relaxation)),
                    ("Factor Cov Rank / Min Eig", f"{opt_res.diagnostics['factor_cov_rank']} / {opt_res.diagnostics['factor_cov_min_eig']:.3e}"),
                    ("Alpha vs Implied Corr", f"{opt_res.diagnostics['alpha_implied_corr']:.3f}" if np.isfinite(opt_res.diagnostics["alpha_implied_corr"]) else "N/A"),
                    ("Binding Constraints", f"{opt_res.kpis['n_binding_constraints']}"),
                    ("Max Constraint Violation", f"{opt_res.kpis['max_constraint_violation']:.2e}"),
                ],
                columns=["Diagnostic", "Value"],
            )
            st.dataframe(diag_tbl, use_container_width=True, hide_index=True)

        with d_right:
            st.markdown("#### Constraint & Dual Shadow Price Report")
            cdf = opt_res.constraints_report
            if cdf.empty:
                st.caption("No tracked scalar constraints in this solve mode.")
            else:
                cf1, cf2 = st.columns(2)
                only_bind = cf1.checkbox("Show Binding / Violated Only", value=False)
                grp_opts = sorted(cdf["group"].unique().tolist())
                sel_grps = cf2.multiselect("Filter Group", grp_opts, default=grp_opts)
                c_view = cdf[cdf["group"].isin(sel_grps)]
                if only_bind:
                    c_view = c_view[c_view["binding"] | (c_view["violation"] > 1e-6) | (c_view["slack_used"] > 1e-6)]
                st.dataframe(c_view, use_container_width=True, hide_index=True, height=340)

                top_sp = c_view[c_view["shadow_price"].abs() > 1e-7].head(12)
                if not top_sp.empty:
                    fig_sp = px.bar(
                        top_sp.iloc[::-1],
                        x="shadow_price",
                        y="constraint",
                        orientation="h",
                        color="group",
                        title="Top Active Dual Shadow Prices (Marginal Utility per Unit Relaxation)",
                        color_discrete_sequence=PALETTE,
                    )
                    st.plotly_chart(_style_fig(fig_sp, height=300), use_container_width=True)

        st.markdown("#### Liquidity & Short-Crowding Stress Map")
        held_df = opt_res.weights_df[opt_res.weights_df["optimal_weight"].abs() > 1e-6].copy()
        if not held_df.empty:
            held_df["abs_weight_pct"] = held_df["optimal_weight"].abs() * 100.0
            held_df["book_side"] = np.where(held_df["optimal_weight"] >= 0, "Long", "Short")
            fig_liq = px.scatter(
                held_df,
                x="days_to_liquidate",
                y="days_to_cover",
                size="abs_weight_pct",
                color="crowding_tier",
                symbol="book_side",
                hover_name="ticker",
                hover_data=["optimal_weight", "adv_usd_21d", "gics_sector"],
                title="Held Positions: Days-to-Liquidate vs. FINRA Days-to-Cover (Sized by |Weight|)",
                labels={"days_to_liquidate": "Days to Liquidate", "days_to_cover": "Short Days-to-Cover (DTC)"},
                color_discrete_map={
                    "Extreme Squeeze Risk": "#F43F5E",
                    "Crowded": "#FB923C",
                    "Elevated": "#FBBF24",
                    "Low": "#34D399",
                    "No Data": "#94A3B8",
                },
            )
            st.plotly_chart(_style_fig(fig_liq, height=380), use_container_width=True)


# ==================================================================
# TAB 6: EFFICIENT FRONTIER & TRADE-OFF EXPLORER
# ==================================================================
with tab_frontier:
    st.markdown("#### Interactive Efficient Frontier & Constraint Trade-Off Sweeper")
    f1, f2, f3, f4, f5 = st.columns([1.4, 0.8, 0.8, 0.7, 1.0])
    sw_keys = list(SWEEP_PARAM_LABELS.keys())
    sw_param = f1.selectbox("Sweep Parameter", sw_keys, format_func=lambda x: SWEEP_PARAM_LABELS[x])

    default_ranges = {
        "risk_aversion": (0.5, 25.0),
        "te_cap": (0.005, 0.040),
        "vol_cap": (0.06, 0.22),
        "turnover_cap": (0.05, 0.60),
        "tax_aversion": (0.0, 3.0),
        "tax_gain_budget": (-0.01, 0.03),
        "gross_cap": (1.0, 2.0),
    }
    d_min, d_max = default_ranges[sw_param]
    sw_min = f2.number_input("Min Value", value=float(d_min), format="%.4f")
    sw_max = f3.number_input("Max Value", value=float(d_max), format="%.4f")
    sw_pts = f4.slider("Grid Points", 5, 15, 8)
    run_fr_btn = f5.button("Run Frontier Sweep", type="primary", use_container_width=True)

    if run_fr_btn:
        prog = st.progress(0.0, text="Running frontier sweep...")
        grid = generate_sweep_grid(sw_param, sw_min, sw_max, sw_pts)
        f_df, f_res = sweep_frontier(
            risk_data,
            cfg,
            sweep_param=sw_param,
            values=grid,
            initial_weights=_resolve_initial_weights(),
            benchmark_weights=bm_weights_override,
            custom_alpha=custom_alpha_override,
            custom_scores=custom_scores_override,
            tax_lots=tax_lots_source,
            recent_loss_sales=recent_loss_sales_df,
            custom_tc=custom_tc_override,
            custom_borrow=custom_borrow_override,
            progress_cb=lambda msg, frac: prog.progress(min(max(frac, 0.0), 1.0), text=msg),
        )
        prog.empty()
        st.session_state["frontier_df"] = f_df
        st.session_state["frontier_results"] = f_res

    f_df = st.session_state.get("frontier_df")
    f_res_list: list[OptimizationResult] = st.session_state.get("frontier_results", [])
    if f_df is not None and not f_df.empty:
        axis_cols = [
            "active_te_pct", "total_vol_pct", "turnover_pct", "expected_alpha_pct",
            "net_expected_return_pct", "net_tax_alpha_bps", "ex_ante_ir", "transfer_coefficient", "param_value",
        ]
        default_x = "turnover_pct" if sw_param == "turnover_cap" else ("active_te_pct" if f_df["active_te_pct"].notna().any() else "total_vol_pct")
        default_y = "net_tax_alpha_bps" if sw_param in ("tax_aversion", "tax_gain_budget") else "net_expected_return_pct"

        ax1, ax2 = st.columns(2)
        x_col = ax1.selectbox("X-Axis", axis_cols, index=axis_cols.index(default_x))
        y_col = ax2.selectbox("Y-Axis", axis_cols, index=axis_cols.index(default_y))

        fig_fr = px.line(
            f_df.dropna(subset=[x_col, y_col]),
            x=x_col,
            y=y_col,
            markers=True,
            hover_data=["param_value", "turnover_pct", "ex_ante_ir", "net_tax_alpha_bps", "n_positions"],
            title=f"Efficient Frontier — {SWEEP_PARAM_LABELS.get(f_df['sweep_param'].iloc[0], '')}",
        )
        fig_fr.update_traces(line=dict(color="#38BDF8", width=2.6), marker=dict(size=9, color="#34D399"))
        st.plotly_chart(_style_fig(fig_fr, height=400), use_container_width=True)

        st.dataframe(f_df, use_container_width=True, hide_index=True)
        fc1, fc2 = st.columns([1.2, 1.0])
        fc1.download_button(
            "Download Frontier CSV",
            data=f_df.to_csv(index=False).encode("utf-8"),
            file_name=f"frontier_{cfg.name}_{sw_param}.csv",
            mime="text/csv",
        )
        if f_res_list:
            pt_idx = fc2.selectbox(
                "Load Frontier Point into Active Tabs",
                list(range(len(f_res_list))),
                format_func=lambda i: f"Point #{i} ({f_df.iloc[i]['param_value']:.4g})",
            )
            if fc2.button("Inspect Selected Frontier Point"):
                st.session_state["opt_result"] = f_res_list[pt_idx]
                st.success(f"Loaded Frontier Point #{pt_idx} into all tabs!")
                st.rerun()

    st.divider()
    st.markdown("#### Multi-Year Tax Transition & Hypothetical Review Sweep (0% / 2% / 5% / No Limit)")
    st.caption(
        "Simulates consecutive annual rebalances from appreciated legacy lots across realized capital-gain budgets "
        "to compare Active Tracking Error convergence, name count, and cumulative tax paid."
    )
    tc1, tc2 = st.columns([1.0, 1.0])
    tr_years = tc1.slider("Transition Horizon (Years)", 2, 7, 5, key="tr_years")
    run_tr_btn = tc2.button("Run Multi-Year Transition Sweep", use_container_width=True)
    if run_tr_btn:
        if isinstance(tax_lots_source, pd.DataFrame) and not tax_lots_source.empty:
            leg_df = tax_lots_source.copy()
        else:
            bm_tr = build_proxy_benchmark(risk_data, cfg.benchmark_type)
            top30 = bm_tr.sort_values(ascending=False).head(30)
            top30 = top30 / top30.sum()
            leg_df = pd.DataFrame([
                {
                    "lot_id": f"LEG_{t}",
                    "ticker": t,
                    "side": "LONG",
                    "weight": float(w),
                    "cost_basis": float(risk_data.last_close[risk_data.ticker_to_idx[t]]) * 0.50,
                    "acquired_date": "2022-01-10",
                    "is_synthetic_demo": True,
                }
                for t, w in top30.items()
            ])
            leg_df.attrs["is_synthetic_demo_lots"] = True
        tr_cfg = OptimizationConfig.load(DEFAULT_PRESETS_DIR / "sma_transition.json")
        tr_cfg.nav_usd = float(cfg.nav_usd)
        with st.spinner(f"Running {tr_years}-year transition sweep across 4 gain budgets..."):
            st.session_state["transition_sweep"] = run_hypothetical_review_sweep(
                risk_data, tr_cfg, leg_df, budgets=(0.0, 0.02, 0.05, None), years=int(tr_years)
            )
    tr_sw = st.session_state.get("transition_sweep")
    if tr_sw is not None and not tr_sw.paths_df.empty:
        fig_tr = px.line(
            tr_sw.paths_df,
            x="year",
            y="active_te_pct",
            color="budget_label",
            markers=True,
            hover_data=["n_long", "cumulative_realized_gain_pct", "cumulative_tax_paid_bps"],
            title=f"Active TE Transition Trajectory ({risk_data.run_id})",
        )
        fig_tr.update_layout(xaxis_title="Transition Year", yaxis_title="Active Tracking Error (%)")
        st.plotly_chart(_style_fig(fig_tr, height=360), use_container_width=True)
        st.dataframe(tr_sw.summary_df, use_container_width=True, hide_index=True)


# ==================================================================
# TAB 7: PRESETS & SAVED RUNS COMPARE
# ==================================================================
with tab_compare:
    st.markdown("#### Built-In Strategy & SMA Presets")
    p_list = list_presets(DEFAULT_PRESETS_DIR)
    if p_list:
        st.dataframe(pd.DataFrame(p_list)[["id", "book_type", "objective_mode", "tax_enabled", "max_long_names", "max_short_names", "description"]], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Side-by-Side Saved Run Comparison")
    saved_opt = list_saved_opt_runs(DEFAULT_RESULTS_DIR)
    if len(saved_opt) < 2:
        st.info(
            f"Found {len(saved_opt)} saved optimization bundle(s) in `{DEFAULT_RESULTS_DIR}`. "
            "Save at least two runs from Tab 3 (or via CLI `portfolio-optimizer solve`) to compare them side-by-side."
        )
    else:
        run_opts = {f"{r['run_id']} ({r.get('as_of_date', '')})": r["path"] for r in saved_opt}
        labels = list(run_opts.keys())
        cm1, cm2 = st.columns(2)
        lbl_a = cm1.selectbox("Run A (Baseline)", labels, index=0)
        lbl_b = cm2.selectbox("Run B (Challenger)", labels, index=min(1, len(labels) - 1))

        run_a = load_saved_opt_run(run_opts[lbl_a])
        run_b = load_saved_opt_run(run_opts[lbl_b])

        ka = run_a["summary"]["kpis"]
        kb = run_b["summary"]["kpis"]
        comp_metrics = [
            ("Total Vol (Ann %)", "total_vol", 100.0),
            ("Active TE (Ann %)", "active_te", 100.0),
            ("Expected Alpha (Ann %)", "expected_alpha", 100.0),
            ("Net Expected Return (Pre-Tax, Ann %)", "net_expected_return", 100.0),
            ("Linear TC (bps)", "linear_tc_bps", 1.0),
            ("Market Impact (bps)", "market_impact_bps", 1.0),
            ("Borrow Cost (bps)", "borrow_cost_bps", 1.0),
            ("Tax Value of Rebalance (One-Time, bps)", "net_tax_alpha_bps", 1.0),
            ("Ex-Ante IR", "ex_ante_ir", 1.0),
            ("Transfer Coefficient", "transfer_coefficient", 1.0),
            ("1-Way Turnover (%)", "turnover_1way", 100.0),
            ("Gross Exposure (%)", "gross_exposure", 100.0),
            ("Net Exposure (%)", "net_exposure", 100.0),
            ("Held Positions", "n_positions", 1.0),
        ]
        comp_rows = []
        for label_m, key_m, mult in comp_metrics:
            va = ka.get(key_m)
            vb = kb.get(key_m)
            fa = float(va) * mult if va is not None else np.nan
            fb = float(vb) * mult if vb is not None else np.nan
            comp_rows.append({"Metric": label_m, "Run A": fa, "Run B": fb, "Delta (B - A)": fb - fa})
        st.dataframe(
            pd.DataFrame(comp_rows).style.format({"Run A": "{:.2f}", "Run B": "{:.2f}", "Delta (B - A)": "{:+.2f}"}, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )

        # Style exposure overlay between Run A and Run B
        sa_df = run_a["style_exposures"]
        sb_df = run_b["style_exposures"]
        if not sa_df.empty and not sb_df.empty:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(name=f"Run A ({run_a['summary']['run_id']})", y=sa_df["factor"], x=sa_df["active_optimal"], orientation="h", marker_color="#38BDF8"))
            fig_cmp.add_trace(go.Bar(name=f"Run B ({run_b['summary']['run_id']})", y=sb_df["factor"], x=sb_df["active_optimal"], orientation="h", marker_color="#F472B6"))
            fig_cmp.add_vline(x=0.0, line_color="#64748B")
            fig_cmp.update_layout(barmode="group", title="Active Style Exposure Comparison: Run A vs. Run B", xaxis_title="Active Exposure (σ)")
            st.plotly_chart(_style_fig(fig_cmp, height=400), use_container_width=True)
