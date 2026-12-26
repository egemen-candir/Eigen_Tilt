"""US Equity Cross-Sectional Fundamental Risk Model Dashboard.

Interactive workbench for Factor Risk (B/F/D), Long/Short Attribution, Tax-Loss
Harvesting & CIK Wash-Sale Groups, Short Crowding, Stress Replays, and OOS Calibration.
"""

from __future__ import annotations

import io
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable even if package is not editable-installed
_APP_DIR = Path(__file__).resolve().parent
_SRC_DIR = _APP_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from us_risk_model.config import (
    ALL_STYLE_FACTORS,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STYLE_FACTORS,
    GICS_SECTORS,
    EstimationConfig,
    IngestConfig,
    RiskModelConfig,
    UniverseConfig,
)
from us_risk_model.demo import build_demo_risk_model
from us_risk_model.ingest import get_cache_status, ingest_all
from us_risk_model.pipeline import build_risk_model
from us_risk_model.portfolio_tools import (
    RiskModelSnapshot,
    decompose_portfolio_risk,
    find_tax_loss_substitutes,
    get_wash_sale_group_members,
    list_saved_runs,
)
from us_risk_model.stress import (
    DEFAULT_STRESS_EPISODES,
    replay_historical_episode,
    run_factor_shocks,
)

# ------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------
st.set_page_config(
    page_title="US Equity Fundamental Risk Model",
    page_icon="📊",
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
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1500px; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(17,24,39,0.92), rgba(30,41,59,0.65));
        border: 1px solid rgba(56,189,248,0.18);
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.22);
    }
    div[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #94A3B8; letter-spacing: 0.03em; text-transform: uppercase; }
    div[data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 700; color: #F8FAFC; }
    .hero-banner {
        background: linear-gradient(110deg, #0F172A 0%, #1E293B 55%, #0C4A6E 100%);
        border: 1px solid rgba(56,189,248,0.25);
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 18px;
    }
    .hero-title { font-size: 1.55rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { font-size: 0.88rem; color: #94A3B8; margin-top: 4px; }
    .pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.74rem; font-weight: 600; margin-right: 6px;
        background: rgba(56,189,248,0.14); color: #38BDF8; border: 1px solid rgba(56,189,248,0.3);
    }
    .pill-warn {
        background: rgba(244,63,94,0.14); color: #FB7185; border: 1px solid rgba(244,63,94,0.35);
    }
    .pill-ok {
        background: rgba(16,185,129,0.14); color: #34D399; border: 1px solid rgba(16,185,129,0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_fig(fig: go.Figure, height: int = 400, margin_t: int = 42) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        height=height,
        margin=dict(l=40, r=24, t=margin_t, b=36),
        font=dict(family="Inter, sans-serif", size=12, color="#CBD5E1"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


@st.cache_resource(show_spinner=False)
def _load_snapshot_cached(run_path: str) -> RiskModelSnapshot:
    return RiskModelSnapshot.load(Path(run_path))


def _format_usd(val: float) -> str:
    if not np.isfinite(val):
        return "N/A"
    if abs(val) >= 1e12:
        return f"${val / 1e12:.2f}T"
    if abs(val) >= 1e9:
        return f"${val / 1e9:.2f}B"
    if abs(val) >= 1e6:
        return f"${val / 1e6:.1f}M"
    return f"${val:,.0f}"


def _build_preset_portfolio(snap: RiskModelSnapshot, preset: str) -> pd.DataFrame:
    meta = snap.metadata.copy()
    B = snap.exposures_B
    mcap = pd.to_numeric(meta.get("market_cap_usd"), errors="coerce").fillna(0.0)

    if preset == "Large-Cap Tech L/S":
        tech = meta[meta["gics_sector"] == "Information Technology"].copy()
        tech["_mc"] = mcap.reindex(tech.index)
        top_t = tech.sort_values("_mc", ascending=False).head(10).index.tolist()
        # Short 10 high-crowding or high-leverage names across universe
        crowd = pd.to_numeric(meta.get("crowding_score"), errors="coerce").fillna(0.0)
        shorts = crowd.drop(index=top_t, errors="ignore").sort_values(ascending=False).head(10).index.tolist()
        rows = [{"ticker": t, "weight": round(1.0 / max(len(top_t), 1), 4)} for t in top_t]
        rows += [{"ticker": t, "weight": round(-0.7 / max(len(shorts), 1), 4)} for t in shorts]
        return pd.DataFrame(rows)

    if preset == "Quality Long vs Crowded Shorts (130/30)":
        prof = B["Profitability"] if "Profitability" in B.columns else pd.Series(0.0, index=B.index)
        si = B["Short Interest"] if "Short Interest" in B.columns else pd.Series(0.0, index=B.index)
        liq_ok = pd.to_numeric(meta.get("adv_usd_21d"), errors="coerce").fillna(0.0) >= 5_000_000.0
        pool = B.index[liq_ok] if liq_ok.sum() >= 30 else B.index
        longs = prof.reindex(pool).sort_values(ascending=False).head(15).index.tolist()
        shorts = si.reindex(pool).drop(index=longs, errors="ignore").sort_values(ascending=False).head(10).index.tolist()
        rows = [{"ticker": t, "weight": round(1.30 / len(longs), 4)} for t in longs]
        rows += [{"ticker": t, "weight": round(-0.30 / len(shorts), 4)} for t in shorts]
        return pd.DataFrame(rows)

    if preset == "Dollar-Neutral Momentum L/S":
        mom = B["Momentum"] if "Momentum" in B.columns else pd.Series(0.0, index=B.index)
        liq_ok = pd.to_numeric(meta.get("adv_usd_21d"), errors="coerce").fillna(0.0) >= 5_000_000.0
        pool = B.index[liq_ok] if liq_ok.sum() >= 30 else B.index
        longs = mom.reindex(pool).sort_values(ascending=False).head(15).index.tolist()
        shorts = mom.reindex(pool).sort_values(ascending=True).head(15).index.tolist()
        rows = [{"ticker": t, "weight": round(1.0 / len(longs), 4)} for t in longs]
        rows += [{"ticker": t, "weight": round(-1.0 / len(shorts), 4)} for t in shorts]
        return pd.DataFrame(rows)

    # Default: Top-20 Cap-Weighted Long-Only
    top20 = mcap.sort_values(ascending=False).head(20)
    w = top20 / top20.sum()
    return pd.DataFrame({"ticker": w.index, "weight": np.round(w.to_numpy(), 4)})


# ------------------------------------------------------------------
# Sidebar: Data Lake, Run Selection & Model Configurator
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### US Equity Risk Model")
    st.caption("Cross-Sectional Fundamental Risk Workbench")

    data_dir = Path(DEFAULT_DATA_DIR)
    results_dir = Path(DEFAULT_RESULTS_DIR)

    cache_info = get_cache_status(data_dir)
    manifest = cache_info.get("manifest", {})
    counts = manifest.get("counts", {})

    with st.expander("Massive Data Lake Status", expanded=not cache_info["ready"]):
        if cache_info["ready"]:
            st.success(f"Cache Ready ({manifest.get('end_date', 'N/A')})")
            c1, c2 = st.columns(2)
            c1.metric("Tickers", f"{counts.get('tickers', 0):,}")
            c2.metric("Trading Days", f"{counts.get('trading_days', 0):,}")
            st.caption(
                f"BS: {counts.get('balance_sheets', 0):,} | "
                f"IS: {counts.get('income_statements', 0):,} | "
                f"SI: {counts.get('short_interest', 0):,}"
            )
        else:
            st.warning("Local Massive cache is incomplete. Run incremental ingest below or via CLI.")

        ing_years = st.slider("Ingest Lookback (Years)", 1, 5, 3, key="ing_years")
        ing_adrs = st.checkbox("Include ADRs (ADRC)", value=True, key="ing_adrs")
        ing_detail_cap = st.number_input("SIC Detail Cap", min_value=500, max_value=10000, value=4500, step=500)
        if st.button("Refresh Massive Data (Incremental)", use_container_width=True):
            prog = st.progress(0.0, text="Connecting to Massive API...")
            try:
                cfg_ing = IngestConfig(
                    data_dir=data_dir,
                    lookback_years=int(ing_years),
                    include_adrs=bool(ing_adrs),
                    detail_cap=int(ing_detail_cap),
                )
                ingest_all(cfg_ing, progress_cb=lambda m, f: prog.progress(min(max(f, 0.0), 1.0), text=m))
                prog.empty()
                st.success("Massive data cache refreshed!")
                st.rerun()
            except Exception as exc:
                prog.empty()
                st.error(f"Ingest failed: {exc}")

    st.divider()

    saved_runs = list_saved_runs(results_dir)
    selected_run_path: str | None = None
    if saved_runs:
        run_labels = {
            f"{r['run_id']}  ({r.get('n_assets', '?')} stocks | {r.get('as_of_date', '')})": r["path"]
            for r in saved_runs
        }
        chosen_label = st.selectbox("Active Model Run", list(run_labels.keys()))
        selected_run_path = run_labels[chosen_label]
    else:
        st.info("No saved model runs yet. Configure & build one below.")

    with st.expander("Configure & Build New Model", expanded=not bool(saved_runs)):
        est_months = st.slider("Estimation Window (Months)", 6, 36, 24, step=3)
        sel_styles = st.multiselect(
            "Style Factors",
            options=list(ALL_STYLE_FACTORS),
            default=list(DEFAULT_STYLE_FACTORS),
        )
        inc_ind = st.checkbox("Include 11 GICS-like Sector Factors (mapped from SIC)", value=True)
        use_excess = st.checkbox("Use Excess Returns (vs 3M Treasury)", value=True)

        st.markdown("**Regression & Covariance**")
        use_huber = st.checkbox("Huber IRLS Robust WLS", value=True)
        huber_delta = st.slider("Huber Delta (MAD units)", 1.5, 5.0, 3.0, 0.25, disabled=not use_huber)
        vol_hl = st.slider("Factor Vol Half-Life (Days)", 15, 126, 42, 3)
        corr_hl = st.slider("Factor Corr Half-Life (Days)", 42, 252, 126, 7)
        nw_lags = st.slider("Newey-West Lags", 0, 5, 0)

        st.markdown("**Calibration (ERA / Specific / VRA)**")
        use_era = st.checkbox("Eigenfactor Risk Adjustment (ERA)", value=True)
        era_alpha = st.slider("ERA Alpha", 0.5, 2.0, 1.2, 0.1, disabled=not use_era)
        use_struct = st.checkbox("Structural Specific-Risk Shrinkage", value=True)
        prior_str = st.slider("Bayesian Prior Strength (obs)", 10, 150, 60, 10, disabled=not use_struct)
        use_vra = st.checkbox("Volatility Regime Adjustment (VRA)", value=True)
        vra_hl = st.slider("VRA Half-Life (Days)", 10, 63, 21, 1, disabled=not use_vra)

        st.markdown("**Universe Eligibility**")
        est_mcap_m = st.number_input("Estimation Min MCap ($M)", 50.0, 5000.0, 250.0, 50.0)
        cov_mcap_m = st.number_input("Coverage Min MCap ($M)", 10.0, 1000.0, 50.0, 10.0)
        cov_max = st.number_input("Max Coverage Stocks", 200, 6000, 4000, 250)
        run_val = st.checkbox("Run OOS Bias-Stat Backtest", value=True)
        oos_days = st.slider("OOS Backtest Days", 42, 252, 126, 21, disabled=not run_val)

        build_disabled = not cache_info["ready"]
        if st.button("Build Risk Model", type="primary", use_container_width=True, disabled=build_disabled):
            prog = st.progress(0.0, text="Initializing build...")
            try:
                end_d = date.fromisoformat(manifest["end_date"]) if manifest.get("end_date") else date.today()
                start_d = end_d - timedelta(days=int(est_months * 30.44))
                cfg = RiskModelConfig(
                    data_dir=data_dir,
                    results_dir=results_dir,
                    universe=UniverseConfig(
                        est_min_market_cap_usd=float(est_mcap_m) * 1e6,
                        cov_min_market_cap_usd=float(cov_mcap_m) * 1e6,
                        cov_max_stocks=int(cov_max),
                    ),
                    estimation=EstimationConfig(
                        start_date=start_d,
                        end_date=end_d,
                        style_factors=sel_styles or list(DEFAULT_STYLE_FACTORS),
                        include_industries=inc_ind,
                        use_excess_returns=use_excess,
                        use_huber_wls=use_huber,
                        huber_delta=float(huber_delta),
                        factor_vol_half_life=int(vol_hl),
                        factor_corr_half_life=int(corr_hl),
                        newey_west_lags=int(nw_lags),
                        use_era=use_era,
                        era_shrinkage_alpha=float(era_alpha),
                        use_structural_specific_shrinkage=use_struct,
                        specific_prior_strength=float(prior_str),
                        use_vra=use_vra,
                        vra_half_life=int(vra_hl),
                        run_validation=run_val,
                        oos_backtest_days=int(oos_days),
                    ),
                )
                build_risk_model(cfg, save=True, progress_cb=lambda m, f: prog.progress(min(max(f, 0.0), 1.0), text=m))
                prog.empty()
                st.cache_resource.clear()
                st.success("Risk model built and saved!")
                st.rerun()
            except Exception as exc:
                prog.empty()
                st.error(f"Build failed: {exc}")

    if st.sidebar.button("Build Synthetic Demo Model (Offline)", use_container_width=True):
        with st.sidebar:
            prog_demo = st.progress(0.1, text="Building synthetic 160-stock (B, F, D) model...")
            try:
                build_demo_risk_model(
                    results_dir=results_dir,
                    run_id="synthetic_demo_run",
                    progress_cb=lambda m, f: prog_demo.progress(min(max(f, 0.0), 1.0), text=m),
                )
                prog_demo.empty()
                st.cache_resource.clear()
                st.rerun()
            except Exception as exc:
                prog_demo.empty()
                st.error(f"Demo build failed: {exc}")

    st.sidebar.caption("Analytical research tool only — not tax, legal, or investment advice.")


# ------------------------------------------------------------------
# Main View Guard
# ------------------------------------------------------------------
if selected_run_path is None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">US Equity Cross-Sectional Fundamental Risk Model</div>
            <div class="hero-sub">Daily cross-sectional factor risk model (B, F, D) for Long/Short &amp; Tax-Aware Portfolio Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "No trained risk model run found yet. Click **Build Synthetic Demo Model (Offline)** in the sidebar "
        "to generate an instant offline demo snapshot with zero API keys, or run via CLI:\n\n"
        "```bash\n"
        "us-risk-model build-demo\n"
        "# Or with a Massive API key:\n"
        "us-risk-model ingest --lookback-years 3\n"
        "us-risk-model build\n"
        "```"
    )
    st.stop()

snap = _load_snapshot_cached(selected_run_path)
val_sum = snap.validation_summary or {}

# Header Banner
n_cov = len(snap.exposures_B)
n_est_latest = int(snap.metadata["in_estimation_universe"].sum()) if "in_estimation_universe" in snap.metadata.columns else 0
n_multi_cik = int((snap.metadata["wash_sale_group_size"] > 1).sum()) if "wash_sale_group_size" in snap.metadata.columns else 0
n_crowded = int(snap.metadata["is_crowded_short"].sum()) if "is_crowded_short" in snap.metadata.columns else 0

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">US Equity Fundamental Risk Model <span style="font-weight:400;color:#38BDF8;">| {snap.as_of_date}</span></div>
        <div class="hero-sub">
            Run <code>{snap.run_id}</code> &nbsp;&bull;&nbsp;
            <span class="pill">Coverage: {n_cov:,} US Stocks</span>
            <span class="pill">Estimation: {n_est_latest:,}</span>
            <span class="pill">Factors: {len(snap.factor_names)}</span>
            <span class="pill pill-ok">Multi-Class CIK Tickers: {n_multi_cik:,}</span>
            <span class="pill pill-warn">Crowded Shorts: {n_crowded:,}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Eight Interactive Tabs
# ------------------------------------------------------------------
tab_overview, tab_factors, tab_stock, tab_port, tab_stress, tab_tax, tab_short, tab_val = st.tabs(
    [
        "Overview & B/F/D Export",
        "Factor Risk & ERA (F)",
        "Stock Explorer (B, D)",
        "Portfolio & L/S Attribution",
        "Stress & Factor Shocks",
        "Tax-Loss & Wash-Sale Engine",
        "Short Crowding & Squeeze",
        "Validation & Calibration",
    ]
)

# ==================================================================
# TAB 1: OVERVIEW & B/F/D EXPORT
# ==================================================================
with tab_overview:
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Coverage Universe", f"{n_cov:,}")
    k2.metric("Mean WLS R²", f"{val_sum.get('mean_r2_wls', np.nan) * 100:.1f}%" if np.isfinite(val_sum.get("mean_r2_wls", np.nan)) else "N/A")
    k3.metric("Factor VRA Scale", f"{val_sum.get('factor_vra_scale', 1.0):.2f}x")
    k4.metric("Specific VRA Scale", f"{val_sum.get('specific_vra_scale', 1.0):.2f}x")
    k5.metric("Structural Spec R²", f"{val_sum.get('structural_specific_r2', 0.0) * 100:.1f}%")
    mean_bs = val_sum.get("mean_bias_stat", np.nan)
    k6.metric("Mean OOS Bias Stat", f"{mean_bs:.2f}" if np.isfinite(mean_bs) else "N/A")

    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        diag = snap.daily_diagnostics.copy()
        if not diag.empty:
            fig_r2 = go.Figure()
            fig_r2.add_trace(
                go.Scatter(
                    x=diag.index,
                    y=diag["r2_wls"] * 100.0,
                    mode="lines",
                    name="Daily WLS R² (%)",
                    line=dict(color="rgba(56,189,248,0.35)", width=1),
                )
            )
            fig_r2.add_trace(
                go.Scatter(
                    x=diag.index,
                    y=diag["r2_wls"].rolling(21, min_periods=5).mean() * 100.0,
                    mode="lines",
                    name="21d Rolling WLS R² (%)",
                    line=dict(color="#38BDF8", width=2.4),
                )
            )
            fig_r2.add_trace(
                go.Scatter(
                    x=diag.index,
                    y=diag["r2_ew"].rolling(21, min_periods=5).mean() * 100.0,
                    mode="lines",
                    name="21d Rolling EW R² (%)",
                    line=dict(color="#A78BFA", width=2.0, dash="dot"),
                )
            )
            fig_r2.update_layout(title="Cross-Sectional Explanatory Power (R²)", yaxis_title="R² (%)")
            st.plotly_chart(_style_fig(fig_r2, height=370), use_container_width=True)

    with col_r:
        if "gics_sector" in snap.metadata.columns:
            sec_cnt = (
                snap.metadata.groupby("gics_sector")
                .agg(
                    stocks=("gics_sector", "count"),
                    total_mcap=("market_cap_usd", "sum"),
                )
                .reset_index()
                .sort_values("stocks", ascending=True)
            )
            fig_sec = px.bar(
                sec_cnt,
                x="stocks",
                y="gics_sector",
                orientation="h",
                color="total_mcap",
                color_continuous_scale="Tealgrn",
                title="Coverage Universe by GICS-like Sector (mapped from SEC SIC)",
                labels={"stocks": "Covered Stocks", "gics_sector": "", "total_mcap": "Total MCap ($)"},
            )
            fig_sec.update_coloraxes(showscale=False)
            st.plotly_chart(_style_fig(fig_sec, height=370), use_container_width=True)

    # VRA timeline & Export section
    col_vra, col_exp = st.columns([1.35, 1.0])
    with col_vra:
        if not snap.daily_diagnostics.empty and "factor_vra_scale" in snap.daily_diagnostics.columns:
            fig_vra = go.Figure()
            fig_vra.add_trace(
                go.Scatter(
                    x=snap.daily_diagnostics.index,
                    y=snap.daily_diagnostics["factor_vra_scale"],
                    name="Factor VRA Multiplier",
                    line=dict(color="#34D399", width=2.2),
                )
            )
            if "specific_vra_scale" in snap.daily_diagnostics.columns:
                fig_vra.add_trace(
                    go.Scatter(
                        x=snap.daily_diagnostics.index,
                        y=snap.daily_diagnostics["specific_vra_scale"],
                        name="Specific VRA Multiplier",
                        line=dict(color="#FBBF24", width=2.0),
                    )
                )
            fig_vra.add_hline(y=1.0, line_dash="dash", line_color="#64748B")
            fig_vra.update_layout(title="Volatility Regime Adjustment (VRA) Multipliers", yaxis_title="Scale Factor")
            st.plotly_chart(_style_fig(fig_vra, height=330), use_container_width=True)

    with col_exp:
        st.markdown("#### Optimizer-Ready B / F / D Exports")
        st.caption(f"Persisted in `{selected_run_path}` as Parquet, JSON, and compressed NumPy `.npz`.")
        npz_path = Path(selected_run_path) / "risk_model_bundle.npz"
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Exposures B (.csv)",
            data=snap.exposures_B.to_csv().encode("utf-8"),
            file_name=f"{snap.run_id}_exposures_B.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d2.download_button(
            "Download Factor Cov F (.csv)",
            data=snap.F_annual.to_csv().encode("utf-8"),
            file_name=f"{snap.run_id}_factor_cov_F.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d3, d4 = st.columns(2)
        d3.download_button(
            "Download Specific Risk D (.csv)",
            data=snap.specific_df.to_csv().encode("utf-8"),
            file_name=f"{snap.run_id}_specific_risk_D.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d4.download_button(
            "Download Metadata + CIK/SI (.csv)",
            data=snap.metadata.to_csv().encode("utf-8"),
            file_name=f"{snap.run_id}_asset_metadata.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if npz_path.exists():
            st.download_button(
                "Download Full B/F/D NumPy Bundle (.npz)",
                data=npz_path.read_bytes(),
                file_name=f"{snap.run_id}_risk_model_bundle.npz",
                mime="application/octet-stream",
                use_container_width=True,
                type="primary",
            )

# ==================================================================
# TAB 2: FACTOR RISK & ERA (F)
# ==================================================================
with tab_factors:
    f_group = st.radio(
        "Factor Group",
        ["Style Factors", "GICS-like Sector Factors (SIC)", "Market + All Factors"],
        horizontal=True,
    )
    if f_group == "Style Factors":
        plot_cols = snap.style_factors
    elif f_group == "GICS-like Sector Factors (SIC)":
        plot_cols = snap.industry_factors
    else:
        plot_cols = snap.factor_names

    cum_ret = (1.0 + snap.factor_returns[plot_cols].fillna(0.0)).cumprod() - 1.0
    fig_cum = go.Figure()
    for i, col in enumerate(plot_cols):
        fig_cum.add_trace(
            go.Scatter(
                x=cum_ret.index,
                y=cum_ret[col] * 100.0,
                name=col,
                mode="lines",
                line=dict(width=2.0, color=PALETTE[i % len(PALETTE)]),
            )
        )
    fig_cum.add_hline(y=0.0, line_dash="dot", line_color="#475569")
    fig_cum.update_layout(title=f"Cumulative Pure Factor Returns — {f_group}", yaxis_title="Cumulative Return (%)")
    st.plotly_chart(_style_fig(fig_cum, height=420), use_container_width=True)

    c_corr, c_era = st.columns([1.15, 1.0])
    with c_corr:
        F_sub = snap.F_annual.loc[plot_cols, plot_cols]
        vols = np.sqrt(np.maximum(np.diag(F_sub.to_numpy()), 0.0))
        inv_v = np.where(vols > 1e-12, 1.0 / vols, 0.0)
        corr_mat = np.clip(F_sub.to_numpy() * np.outer(inv_v, inv_v), -1.0, 1.0)
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=corr_mat,
                x=plot_cols,
                y=plot_cols,
                zmin=-1.0,
                zmax=1.0,
                colorscale="RdBu",
                text=np.round(corr_mat, 2),
                texttemplate="%{text}",
                textfont=dict(size=9),
            )
        )
        fig_hm.update_layout(title="Estimated Factor Correlation Matrix (Dual-HL + ERA)")
        st.plotly_chart(_style_fig(fig_hm, height=450), use_container_width=True)

    with c_era:
        era = snap.era_diagnostics.copy()
        if not era.empty:
            fig_era = go.Figure()
            fig_era.add_trace(
                go.Scatter(
                    x=era["rank"],
                    y=era["scale_gamma"],
                    name="ERA Volatility Multiplier (γ)",
                    mode="lines+markers",
                    line=dict(color="#38BDF8", width=2.4),
                )
            )
            fig_era.add_trace(
                go.Scatter(
                    x=era["rank"],
                    y=era["vol_bias_v"],
                    name="Simulated Vol Bias (v)",
                    mode="lines+markers",
                    line=dict(color="#FBBF24", width=1.8, dash="dot"),
                )
            )
            fig_era.add_hline(y=1.0, line_dash="dash", line_color="#64748B")
            fig_era.update_layout(
                title="Eigenfactor Risk Adjustment (Menchero-Orr-Wang 2011)",
                xaxis_title="Eigenfactor Rank (1 = Largest Variance Mode)",
                yaxis_title="Volatility Uplift Multiplier",
            )
            st.plotly_chart(_style_fig(fig_era, height=450), use_container_width=True)

    st.markdown("#### Factor Summary Statistics")
    if not snap.factor_quality.empty:
        fq = snap.factor_quality.copy()
        fq["model_vol_ann"] = np.sqrt(np.maximum(np.diag(snap.F_annual.reindex(index=fq["factor"], columns=fq["factor"]).to_numpy()), 0.0))
        fq_disp = fq.copy()
        fq_disp["ann_return"] = fq_disp["ann_return"] * 100.0
        fq_disp["ann_vol"] = fq_disp["ann_vol"] * 100.0
        fq_disp["model_vol_ann"] = fq_disp["model_vol_ann"] * 100.0
        st.dataframe(
            fq_disp.rename(
                columns={
                    "factor": "Factor",
                    "ann_return": "Ann Return (%)",
                    "ann_vol": "Sample Vol (%)",
                    "model_vol_ann": "Model F Vol (%)",
                    "sharpe": "Sharpe",
                    "mean_abs_t": "Mean |t|",
                    "pct_sig_t2": "% Days |t|>2",
                    "vif": "Style VIF",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ==================================================================
# TAB 3: STOCK EXPLORER (B, D)
# ==================================================================
with tab_stock:
    all_tickers = sorted(snap.exposures_B.index.tolist())
    default_t = "AAPL" if "AAPL" in all_tickers else all_tickers[0]
    chosen_t = st.selectbox("Select Covered US Equity", all_tickers, index=all_tickers.index(default_t))

    m_row = snap.metadata.loc[chosen_t]
    s_row = snap.specific_df.loc[chosen_t]
    b_row = snap.exposures_B.loc[chosen_t]

    st.markdown(
        f"### {chosen_t} — {m_row.get('name', chosen_t)}  "
        f"<span class='pill'>{m_row.get('gics_sector', 'N/A')}</span>"
        f"<span class='pill'>{m_row.get('primary_exchange', '')} / {m_row.get('type', 'CS')}</span>"
        f"<span class='pill'>{m_row.get('wash_sale_group_id', '')}</span>",
        unsafe_allow_html=True,
    )

    sk1, sk2, sk3, sk4, sk5, sk6 = st.columns(6)
    sk1.metric("Total Ann Vol", f"{m_row.get('total_vol_annual', np.nan) * 100:.1f}%")
    sk2.metric("Factor Ann Vol", f"{m_row.get('factor_vol_annual', np.nan) * 100:.1f}%")
    sk3.metric("Specific Ann Vol", f"{s_row.get('specific_vol_annual', np.nan) * 100:.1f}%")
    sk4.metric("Market Cap", _format_usd(float(m_row.get("market_cap_usd", np.nan))))
    sk5.metric("21d ADV", _format_usd(float(m_row.get("adv_usd_21d", np.nan))))
    sk6.metric("Crowding Tier", str(m_row.get("crowding_tier", "No Data")))

    sc_left, sc_right = st.columns([1.25, 1.0])
    with sc_left:
        style_vals = b_row.reindex(snap.style_factors)
        colors = ["#34D399" if v >= 0 else "#FB7185" for v in style_vals.to_numpy()]
        fig_exp = go.Figure(
            go.Bar(
                x=style_vals.to_numpy(),
                y=style_vals.index,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f}σ" for v in style_vals.to_numpy()],
                textposition="outside",
            )
        )
        fig_exp.add_vline(x=0.0, line_color="#64748B")
        fig_exp.update_layout(
            title=f"{chosen_t} Standardized Style Factor Exposures (z-score)",
            xaxis_title="Exposure (Standard Deviations)",
            xaxis=dict(range=[-3.8, 3.8]),
        )
        st.plotly_chart(_style_fig(fig_exp, height=400), use_container_width=True)

    with sc_right:
        st.markdown("#### Specific Risk Shrinkage & PIT Fundamentals")
        info_table = pd.DataFrame(
            [
                ("Last Close", f"${m_row.get('last_close', np.nan):.2f}" if np.isfinite(m_row.get("last_close", np.nan)) else "N/A"),
                ("Raw Vasicek Beta", f"{m_row.get('raw_beta', np.nan):.2f}"),
                ("Empirical Specific Vol", f"{s_row.get('empirical_vol_annual', np.nan) * 100:.1f}%"),
                ("Structural Prior Specific Vol", f"{s_row.get('structural_vol_annual', np.nan) * 100:.1f}%"),
                ("Bayesian Shrinkage Weight", f"{s_row.get('shrinkage_weight', np.nan) * 100:.0f}% ({int(s_row.get('obs_count', 0))} obs)"),
                ("Factor / Specific Variance Share", f"{m_row.get('factor_var_share_pct', 0.0):.0f}% / {m_row.get('specific_var_share_pct', 0.0):.0f}%"),
                ("Dividend Yield (TTM Split-Adj)", f"{m_row.get('dividend_yield', 0.0) * 100:.2f}%"),
                ("Short Interest (% Shares)", f"{m_row.get('short_interest_pct_shares', np.nan) * 100:.2f}%" if np.isfinite(m_row.get("short_interest_pct_shares", np.nan)) else "N/A"),
                ("Days to Cover (DTC)", f"{m_row.get('days_to_cover', np.nan):.2f}" if np.isfinite(m_row.get("days_to_cover", np.nan)) else "N/A"),
                ("Short Crowding Score", f"{m_row.get('crowding_score', np.nan):.1f} / 100" if np.isfinite(m_row.get("crowding_score", np.nan)) else "N/A"),
            ],
            columns=["Metric", "Value"],
        )
        st.dataframe(info_table, use_container_width=True, hide_index=True)

        ws_df = get_wash_sale_group_members(snap, chosen_t)
        if len(ws_df) > 1:
            st.warning(f"IRS §1091 Multi-Share-Class Wash-Sale Group ({len(ws_df)} tickers sharing same CIK):")
            st.dataframe(ws_df, use_container_width=True)

# ==================================================================
# TAB 4: PORTFOLIO RISK & L/S ATTRIBUTION
# ==================================================================
with tab_port:
    p_top1, p_top2, p_top3, p_top4 = st.columns([1.3, 1.0, 0.9, 0.9])
    preset = p_top1.selectbox(
        "Portfolio Preset",
        [
            "Quality Long vs Crowded Shorts (130/30)",
            "Dollar-Neutral Momentum L/S",
            "Large-Cap Tech L/S",
            "Top-20 Cap-Weighted Long-Only",
        ],
    )
    bm_choice = p_top2.selectbox("Benchmark (Active Risk)", ["None", "Cap-Weighted Market", "Equal-Weighted Market"])
    nav_m = p_top3.number_input("Portfolio NAV ($M)", 1.0, 10000.0, 25.0, 5.0)
    adv_part = p_top4.slider("ADV Participation %", 1, 30, 10) / 100.0

    up_file = st.file_uploader("Or upload CSV (`ticker,weight` — negative weights for shorts)", type=["csv"])
    if up_file is not None:
        port_input_df = pd.read_csv(up_file)
        port_input_df.columns = [c.strip().lower() for c in port_input_df.columns]
        if "ticker" not in port_input_df.columns or "weight" not in port_input_df.columns:
            st.error("CSV must contain columns `ticker` and `weight`.")
            port_input_df = _build_preset_portfolio(snap, preset)
    else:
        port_input_df = _build_preset_portfolio(snap, preset)

    with st.expander("Edit Portfolio Weights (Supports Long/Short)", expanded=False):
        edited_df = st.data_editor(
            port_input_df[["ticker", "weight"]],
            num_rows="dynamic",
            use_container_width=True,
            key=f"port_editor_{preset}",
        )
    weights_dict = {
        str(r["ticker"]).strip().upper(): float(r["weight"])
        for _, r in edited_df.dropna(subset=["ticker", "weight"]).iterrows()
        if abs(float(r["weight"])) > 1e-9
    }

    bm_dict = None
    if bm_choice == "Cap-Weighted Market":
        mc = pd.to_numeric(snap.metadata.get("market_cap_usd"), errors="coerce").fillna(0.0)
        bm_s = mc / mc.sum()
        bm_dict = bm_s.to_dict()
    elif bm_choice == "Equal-Weighted Market":
        n_b = len(snap.exposures_B)
        bm_dict = {t: 1.0 / n_b for t in snap.exposures_B.index}

    if weights_dict:
        try:
            decomp = decompose_portfolio_risk(
                snap,
                weights=weights_dict,
                benchmark_weights=bm_dict,
                portfolio_nav_usd=float(nav_m) * 1e6,
                adv_participation=float(adv_part),
            )
            tot = decomp["total"]
            book = decomp["book"]
            act = decomp["active"]

            if book["missing_tickers"]:
                st.warning(f"Excluded uncovered tickers: {', '.join(book['missing_tickers'])}")
            if book["same_cik_groups_in_book"]:
                st.warning(f"Wash-sale notice: portfolio holds multiple tickers in same CIK group(s): {', '.join(book['same_cik_groups_in_book'])}")

            pk1, pk2, pk3, pk4, pk5, pk6 = st.columns(6)
            pk1.metric("Total Ann Vol", f"{tot['total_vol'] * 100:.2f}%")
            pk2.metric("Factor / Specific", f"{tot['factor_var_pct']:.0f}% / {tot['specific_var_pct']:.0f}%")
            pk3.metric("Gross / Net", f"{book['gross_exposure']*100:.0f}% / {book['net_exposure']*100:+.0f}%")
            pk4.metric("Beta-Adj Net", f"{book['beta_adjusted_net']*100:+.1f}%")
            pk5.metric("Crowded Short Book", f"{book['crowded_short_pct']:.1f}%")
            if act is not None:
                pk6.metric("Active TE (Ann)", f"{act['total_vol'] * 100:.2f}%")
            else:
                dtl_val = book["max_days_to_liquidate"]
                pk6.metric("Max Days to Liquidate", f"{dtl_val:.2f}d" if np.isfinite(dtl_val) else "N/A")

            pc1, pc2 = st.columns([1.0, 1.35])
            with pc1:
                grp_df = tot["group_attribution"]
                fig_grp = px.bar(
                    grp_df,
                    x="component",
                    y="pct_of_total_risk",
                    color="component",
                    text=[f"{v:.1f}%" for v in grp_df["pct_of_total_risk"]],
                    color_discrete_sequence=["#38BDF8", "#818CF8", "#34D399", "#FBBF24"],
                    title="Exact Euler Volatility Attribution (Sums to 100%)",
                    labels={"component": "", "pct_of_total_risk": "% of Total Volatility"},
                )
                fig_grp.update_traces(textposition="outside")
                fig_grp.update_layout(showlegend=False)
                st.plotly_chart(_style_fig(fig_grp, height=370), use_container_width=True)

            with pc2:
                fa = tot["factor_attribution"]
                fa_sty = fa[fa["group"] == "Style"].sort_values("exposure")
                fig_ls = go.Figure()
                fig_ls.add_trace(go.Bar(y=fa_sty["factor"], x=fa_sty["long_exposure"], name="Long Leg", orientation="h", marker_color="#34D399"))
                fig_ls.add_trace(go.Bar(y=fa_sty["factor"], x=fa_sty["short_exposure"], name="Short Leg", orientation="h", marker_color="#FB7185"))
                fig_ls.add_trace(
                    go.Scatter(
                        y=fa_sty["factor"],
                        x=fa_sty["exposure"],
                        name="Net Exposure",
                        mode="markers",
                        marker=dict(color="#F8FAFC", size=9, symbol="diamond"),
                    )
                )
                fig_ls.update_layout(barmode="relative", title="Long vs Short Style Factor Tilts", xaxis_title="Portfolio Exposure (z-score)")
                st.plotly_chart(_style_fig(fig_ls, height=370), use_container_width=True)

            st.markdown("#### Position-Level Risk Attribution (MCTR / CTR), Crowding & Liquidity")
            a_disp = tot["asset_attribution"].copy()
            a_disp["weight"] = a_disp["weight"] * 100.0
            a_disp["total_mctr"] = a_disp["total_mctr"] * 100.0
            a_disp["component_risk"] = a_disp["component_risk"] * 100.0
            a_disp["short_interest_pct"] = a_disp["short_interest_pct"] * 100.0
            st.dataframe(
                a_disp[
                    [
                        "ticker",
                        "gics_sector",
                        "weight",
                        "total_mctr",
                        "component_risk",
                        "pct_of_total_risk",
                        "days_to_liquidate",
                        "days_to_cover",
                        "short_interest_pct",
                        "crowding_tier",
                    ]
                ].rename(
                    columns={
                        "ticker": "Ticker",
                        "gics_sector": "Sector",
                        "weight": "Weight (%)",
                        "total_mctr": "MCTR (%)",
                        "component_risk": "Risk Contrib (%)",
                        "pct_of_total_risk": "% of Risk",
                        "days_to_liquidate": "Days to Liq",
                        "days_to_cover": "DTC",
                        "short_interest_pct": "SI (% Sh)",
                        "crowding_tier": "Crowding",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(f"Portfolio decomposition error: {exc}")

# ==================================================================
# TAB 5: STRESS & FACTOR SHOCKS (R5)
# ==================================================================
with tab_stress:
    st.markdown("#### Historical Episode Replay & Named Factor Shocks (Long / Short / Total Book)")
    st_preset = st.selectbox(
        "Portfolio to Stress-Test",
        [
            "Quality Long vs Crowded Shorts (130/30)",
            "Dollar-Neutral Momentum L/S",
            "Large-Cap Tech L/S",
            "Top-20 Cap-Weighted Long-Only",
        ],
        key="stress_preset",
    )
    st_port_df = _build_preset_portfolio(snap, st_preset)
    st_weights = {str(r["ticker"]): float(r["weight"]) for _, r in st_port_df.iterrows()}

    st_col_l, st_col_r = st.columns([1.1, 1.0])
    with st_col_l:
        st.markdown("##### 1. Named Factor Shock Scenario")
        sc1, sc2, sc3 = st.columns(3)
        shock_f1 = sc1.selectbox("Factor 1", snap.factor_names, index=snap.factor_names.index("Profitability") if "Profitability" in snap.factor_names else 0)
        shock_z1 = sc1.slider("Factor 1 Shock (σ)", -5.0, 5.0, -3.0, 0.5)
        shock_f2 = sc2.selectbox("Factor 2", ["None"] + snap.factor_names, index=(snap.factor_names.index("Beta") + 1) if "Beta" in snap.factor_names else 0)
        shock_z2 = sc2.slider("Factor 2 Shock (σ)", -5.0, 5.0, 3.0, 0.5, disabled=(shock_f2 == "None"))
        shock_h = sc3.selectbox("Horizon (Trading Days)", [1, 5, 21, 63], index=1)
        prop_corr = sc3.checkbox("Propagate Correlations (Conditional E[Δf])", value=False)

        shocks_map = {shock_f1: float(shock_z1)}
        if shock_f2 != "None" and shock_f2 != shock_f1:
            shocks_map[shock_f2] = float(shock_z2)

        sh_res = run_factor_shocks(
            snap,
            weights=st_weights,
            shocks_sigma=shocks_map,
            horizon_days=int(shock_h),
            propagate_correlations=bool(prop_corr),
        )
        sk_1, sk_2, sk_3 = st.columns(3)
        sk_1.metric("Long Book P&L", f"{sh_res['long_pnl']*100:+.2f}%")
        sk_2.metric("Short Book P&L", f"{sh_res['short_pnl']*100:+.2f}%")
        sk_3.metric("Total Book P&L", f"{sh_res['total_pnl']*100:+.2f}%")

        fb = sh_res["factor_breakdown"]
        fb_nz = fb[fb["total_pnl"].abs() > 1e-6].sort_values("total_pnl")
        if not fb_nz.empty:
            fig_sh = go.Figure()
            fig_sh.add_trace(go.Bar(y=fb_nz["factor"], x=fb_nz["long_pnl"] * 100.0, name="Long P&L (%)", orientation="h", marker_color="#34D399"))
            fig_sh.add_trace(go.Bar(y=fb_nz["factor"], x=fb_nz["short_pnl"] * 100.0, name="Short P&L (%)", orientation="h", marker_color="#FB7185"))
            fig_sh.update_layout(barmode="relative", title="Factor Shock P&L Attribution (%)", xaxis_title="P&L (%)")
            st.plotly_chart(_style_fig(fig_sh, height=340), use_container_width=True)

    with st_col_r:
        st.markdown("##### 2. Historical Stress Episode Replay")
        f_min = snap.factor_returns.index.min()
        f_max = snap.factor_returns.index.max()
        avail_eps = {
            ep_id: ep
            for ep_id, ep in DEFAULT_STRESS_EPISODES.items()
            if pd.Timestamp(ep.end_date) >= f_min and pd.Timestamp(ep.start_date) <= f_max
        }
        if not avail_eps:
            st.info(
                f"Factor return history in this run spans {f_min.strftime('%Y-%m-%d')} to {f_max.strftime('%Y-%m-%d')}. "
                "Ingest history from 2007-01-01 to unlock 2009, 2020, and 2022 episodes."
            )
        else:
            ep_choice = st.selectbox("Stored Episode", list(avail_eps.keys()), format_func=lambda k: avail_eps[k].name)
            spec_mode = st.selectbox(
                "Specific-Return Scenario",
                ["none", "crowded_short_squeeze"],
                format_func=lambda x: "Pure Factor Replay (Specific = 0)" if x == "none" else "Factor + Crowded Short Squeeze (+2σ Specific)",
            )
            ep_obj = avail_eps[ep_choice]
            st.caption(f"{ep_obj.start_date} to {ep_obj.end_date} — {ep_obj.description}")
            rep = replay_historical_episode(
                snap,
                weights=st_weights,
                episode_factor_returns=snap.factor_returns,
                episode=ep_obj,
                specific_scenario=spec_mode,
            )
            rk1, rk2, rk3 = st.columns(3)
            rk1.metric("Long Cum / Max DD", f"{rep['summary']['long']['cumulative_return']*100:+.1f}%", f"DD {rep['summary']['long']['max_drawdown']*100:.1f}%")
            rk2.metric("Short Cum / Max DD", f"{rep['summary']['short']['cumulative_return']*100:+.1f}%", f"DD {rep['summary']['short']['max_drawdown']*100:.1f}%")
            rk3.metric("Total Cum / Max DD", f"{rep['summary']['total']['cumulative_return']*100:+.1f}%", f"DD {rep['summary']['total']['max_drawdown']*100:.1f}%")

            paths = rep["paths"]
            fig_ep = go.Figure()
            fig_ep.add_trace(go.Scatter(x=paths.index, y=paths["long_cum_ret"] * 100.0, name="Long Book (%)", line=dict(color="#34D399", width=2.0)))
            fig_ep.add_trace(go.Scatter(x=paths.index, y=paths["short_cum_ret"] * 100.0, name="Short Book (%)", line=dict(color="#FB7185", width=2.0)))
            fig_ep.add_trace(go.Scatter(x=paths.index, y=paths["total_cum_ret"] * 100.0, name="Total Book (%)", line=dict(color="#38BDF8", width=2.6)))
            fig_ep.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
            fig_ep.update_layout(title=f"Replay Path: {ep_obj.name}", yaxis_title="Cumulative Return (%)")
            st.plotly_chart(_style_fig(fig_ep, height=340), use_container_width=True)

# ==================================================================
# TAB 6: TAX-LOSS & WASH-SALE ENGINE
# ==================================================================
with tab_tax:
    tx1, tx2, tx3, tx4, tx5 = st.columns([1.2, 0.8, 0.9, 0.9, 0.8])
    default_tax_t = "GOOGL" if "GOOGL" in all_tickers else ("AAPL" if "AAPL" in all_tickers else all_tickers[0])
    tax_target = tx1.selectbox("Stock to Harvest Tax Loss", all_tickers, index=all_tickers.index(default_tax_t), key="tax_t")
    same_sec = tx2.checkbox("Same Sector Only", value=True)
    min_adv_m = tx3.number_input("Min 21d ADV ($M)", 0.0, 500.0, 2.0, 1.0)
    min_mc_m = tx4.number_input("Min Market Cap ($M)", 0.0, 50000.0, 500.0, 100.0)
    top_k = tx5.slider("Top Substitutes", 5, 25, 10)

    tax_res = find_tax_loss_substitutes(
        snap,
        target_ticker=tax_target,
        top_n=int(top_k),
        same_sector_only=bool(same_sec),
        min_adv_usd=float(min_adv_m) * 1e6,
        min_mcap_usd=float(min_mc_m) * 1e6,
        include_two_stock_baskets=True,
    )

    excl_list = tax_res["excluded_wash_sale_tickers"]
    st.warning(
        f"**IRS §1091 Wash-Sale Exclusion Group (`{tax_res['wash_sale_group_id']}`):** "
        f"Blocked from substitute recommendations: **{', '.join(excl_list)}**"
    )

    singles = tax_res["single_substitutes"]
    baskets = tax_res["basket_substitutes"]

    if singles.empty:
        st.info("No eligible substitutes match the current liquidity/sector filters. Try relaxing Min ADV or Same Sector Only.")
    else:
        tc1, tc2 = st.columns([1.3, 1.0])
        with tc1:
            st.markdown("#### Best Single-Stock IRS-Safe Tax Substitutes (Lowest Ex-Ante Tracking Error)")
            s_disp = singles.copy()
            s_disp["tracking_error_ann"] = s_disp["tracking_error_ann"] * 100.0
            s_disp["factor_te_ann"] = s_disp["factor_te_ann"] * 100.0
            s_disp["specific_vol_ann"] = s_disp["specific_vol_ann"] * 100.0
            s_disp["market_cap_usd"] = s_disp["market_cap_usd"] / 1e9
            st.dataframe(
                s_disp[
                    ["ticker", "name", "gics_sector", "tracking_error_ann", "factor_te_ann", "correlation", "market_cap_usd"]
                ].rename(
                    columns={
                        "ticker": "Substitute",
                        "name": "Company",
                        "gics_sector": "Sector",
                        "tracking_error_ann": "Total TE (%)",
                        "factor_te_ann": "Factor TE (%)",
                        "correlation": "Ex-Ante Corr",
                        "market_cap_usd": "MCap ($B)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        with tc2:
            # Side-by-side style exposure comparison between target and #1 substitute
            compare_sub = st.selectbox("Compare Factor Profile Against", singles["ticker"].tolist())
            b_t = snap.exposures_B.loc[tax_target, snap.style_factors]
            b_s = snap.exposures_B.loc[compare_sub, snap.style_factors]
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(name=f"{tax_target} (Sell)", x=snap.style_factors, y=b_t.to_numpy(), marker_color="#FB7185"))
            fig_cmp.add_trace(go.Bar(name=f"{compare_sub} (Buy Substitute)", x=snap.style_factors, y=b_s.to_numpy(), marker_color="#34D399"))
            fig_cmp.update_layout(barmode="group", title=f"Style Exposure Match: {tax_target} vs {compare_sub}", yaxis_title="z-score")
            st.plotly_chart(_style_fig(fig_cmp, height=360), use_container_width=True)

        if not baskets.empty:
            st.markdown("#### Optimal 2-Stock Convex Tax-Substitute Baskets (Lower Idiosyncratic Tracking Error)")
            b_disp = baskets.copy()
            b_disp["weight_1"] = b_disp["weight_1"] * 100.0
            b_disp["weight_2"] = b_disp["weight_2"] * 100.0
            b_disp["tracking_error_ann"] = b_disp["tracking_error_ann"] * 100.0
            b_disp["factor_te_ann"] = b_disp["factor_te_ann"] * 100.0
            b_disp["te_reduction_vs_best_single"] = b_disp["te_reduction_vs_best_single"] * 100.0
            st.dataframe(
                b_disp.rename(
                    columns={
                        "stock_1": "Stock 1",
                        "weight_1": "W1 (%)",
                        "stock_2": "Stock 2",
                        "weight_2": "W2 (%)",
                        "tracking_error_ann": "Basket TE (%)",
                        "factor_te_ann": "Factor TE (%)",
                        "correlation": "Corr",
                        "te_reduction_vs_best_single": "TE Reduction (%)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

# ==================================================================
# TAB 6: SHORT CROWDING & SQUEEZE MONITOR
# ==================================================================
with tab_short:
    sc_meta = snap.metadata.copy()
    sc_meta["ticker"] = sc_meta.index
    sc_valid = sc_meta[sc_meta["crowding_score"].notna()].copy()

    if sc_valid.empty:
        st.info("No FINRA short-interest data available in this run.")
    else:
        sf1, sf2, sf3, sf4 = st.columns(4)
        sel_sec_si = sf1.multiselect("GICS-like Sector (SIC)", sorted(sc_valid["gics_sector"].dropna().unique().tolist()))
        sel_tier = sf2.multiselect(
            "Crowding Tier",
            ["Extreme Squeeze Risk", "Crowded", "Elevated", "Low"],
            default=["Extreme Squeeze Risk", "Crowded"],
        )
        min_dtc = sf3.number_input("Min Days to Cover", 0.0, 50.0, 4.0, 1.0)
        min_si_mc = sf4.number_input("Min MCap ($M)", 0.0, 50000.0, 250.0, 100.0, key="si_mc")

        filt = sc_valid.copy()
        if sel_sec_si:
            filt = filt[filt["gics_sector"].isin(sel_sec_si)]
        if sel_tier:
            filt = filt[filt["crowding_tier"].isin(sel_tier)]
        filt = filt[
            (pd.to_numeric(filt["days_to_cover"], errors="coerce").fillna(0.0) >= min_dtc)
            & (pd.to_numeric(filt["market_cap_usd"], errors="coerce").fillna(0.0) >= min_si_mc * 1e6)
        ].sort_values("crowding_score", ascending=False)

        sh_l, sh_r = st.columns([1.3, 1.0])
        with sh_l:
            plot_si = filt.head(250).copy()
            if not plot_si.empty:
                plot_si["si_pct_100"] = pd.to_numeric(plot_si["short_interest_pct_shares"], errors="coerce").fillna(0.0) * 100.0
                plot_si["spec_vol_100"] = pd.to_numeric(plot_si["specific_vol_annual"], errors="coerce").fillna(0.0) * 100.0
                fig_sq = px.scatter(
                    plot_si,
                    x="days_to_cover",
                    y="spec_vol_100",
                    size=np.clip(plot_si["si_pct_100"], 1.0, 40.0),
                    color="gics_sector",
                    hover_name="ticker",
                    hover_data={"name": True, "si_pct_100": ":.2f", "crowding_score": ":.1f"},
                    title="Short Squeeze Risk Map: Days-to-Cover vs Specific Volatility",
                    labels={"days_to_cover": "Days to Cover (DTC)", "spec_vol_100": "Specific Ann Vol (%)"},
                )
                st.plotly_chart(_style_fig(fig_sq, height=400), use_container_width=True)
            else:
                st.info("No stocks match the selected crowding filter.")

        with sh_r:
            sec_crowd = (
                sc_valid.groupby("gics_sector", as_index=False)
                .agg(
                    crowded_pct=("is_crowded_short", lambda s: float(s.mean() * 100.0)),
                    median_dtc=("days_to_cover", "median"),
                )
                .sort_values("crowded_pct", ascending=True)
            )
            fig_sc = px.bar(
                sec_crowd,
                x="crowded_pct",
                y="gics_sector",
                orientation="h",
                color="median_dtc",
                color_continuous_scale="Reds",
                title="% of Sector Flagged as Crowded Shorts",
                labels={"crowded_pct": "% Crowded", "gics_sector": "", "median_dtc": "Median DTC"},
            )
            st.plotly_chart(_style_fig(fig_sc, height=400), use_container_width=True)

        st.markdown(f"#### Short Crowding Watchlist ({len(filt):,} stocks)")
        if not filt.empty:
            w_disp = filt.head(150).copy()
            w_disp["short_interest_pct_shares"] = w_disp["short_interest_pct_shares"] * 100.0
            w_disp["short_interest_change_pct"] = w_disp["short_interest_change_pct"] * 100.0
            w_disp["specific_vol_annual"] = w_disp["specific_vol_annual"] * 100.0
            w_disp["market_cap_b"] = w_disp["market_cap_usd"] / 1e9
            st.dataframe(
                w_disp[
                    [
                        "ticker",
                        "name",
                        "gics_sector",
                        "crowding_score",
                        "crowding_tier",
                        "days_to_cover",
                        "short_interest_pct_shares",
                        "short_interest_change_pct",
                        "specific_vol_annual",
                        "market_cap_b",
                    ]
                ].rename(
                    columns={
                        "ticker": "Ticker",
                        "name": "Name",
                        "gics_sector": "Sector",
                        "crowding_score": "Score",
                        "crowding_tier": "Tier",
                        "days_to_cover": "DTC",
                        "short_interest_pct_shares": "SI (% Sh)",
                        "short_interest_change_pct": "SI Chg (%)",
                        "specific_vol_annual": "Spec Vol (%)",
                        "market_cap_b": "MCap ($B)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

# ==================================================================
# TAB 8: VALIDATION & CALIBRATION
# ==================================================================
with tab_val:
    vt = snap.validation_table
    vs = snap.validation_series
    vw = getattr(snap, "validation_windows", {}) or {}

    if vw:
        win_keys = list(vw.keys())
        sel_win = st.selectbox("Validation Window", win_keys, index=win_keys.index("trailing_252d") if "trailing_252d" in win_keys else 0)
        vt = vw[sel_win]

    if vt.empty:
        st.info("Out-of-sample validation backtest was disabled or estimation window was too short.")
    else:
        n_ok = int(vt["in_band"].sum())
        n_tot = int(len(vt))
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Window Days", f"{int(vt['n_days'].max())}")
        v2.metric("Mean Bias Statistic", f"{float(vt['bias_stat'].mean()):.3f}")
        v3.metric("Portfolios in 95% Band", f"{n_ok} / {n_tot} ({100.0 * n_ok / max(n_tot, 1):.0f}%)")
        v4.metric("Target", "1.00")

        vc_l, vc_r = st.columns([1.15, 1.0])
        with vc_l:
            ci_lo = float(vt["lower_ci"].iloc[0])
            ci_hi = float(vt["upper_ci"].iloc[0])
            bar_colors = ["#34D399" if ok else "#FB7185" for ok in vt["in_band"]]
            fig_bs = go.Figure()
            fig_bs.add_hrect(
                y0=ci_lo,
                y1=ci_hi,
                fillcolor="rgba(52,211,153,0.12)",
                line_width=0,
                annotation_text=f"95% Band [{ci_lo:.2f}, {ci_hi:.2f}]",
                annotation_position="top right",
            )
            fig_bs.add_hline(y=1.0, line_dash="dash", line_color="#38BDF8")
            fig_bs.add_trace(
                go.Bar(
                    x=vt["portfolio"],
                    y=vt["bias_stat"],
                    marker_color=bar_colors,
                    text=[f"{v:.2f}" for v in vt["bias_stat"]],
                    textposition="outside",
                )
            )
            fig_bs.update_layout(
                title="Out-of-Sample Bias Statistics Across Market & Long/Short Portfolios",
                yaxis_title="Bias Statistic (Realized / Forecast Std)",
                yaxis=dict(range=[0.0, max(1.6, float(vt["bias_stat"].max()) + 0.2)]),
            )
            st.plotly_chart(_style_fig(fig_bs, height=400), use_container_width=True)

        with vc_r:
            vt_disp = vt.copy()
            vt_disp["realized_vol_ann"] = vt_disp["realized_vol_ann"] * 100.0
            vt_disp["forecast_vol_ann"] = vt_disp["forecast_vol_ann"] * 100.0
            st.markdown("#### OOS Forecast vs Realized Volatility")
            st.dataframe(
                vt_disp[
                    ["portfolio", "bias_stat", "in_band", "forecast_vol_ann", "realized_vol_ann", "n_days"]
                ].rename(
                    columns={
                        "portfolio": "Test Portfolio",
                        "bias_stat": "Bias Stat",
                        "in_band": "In 95% CI",
                        "forecast_vol_ann": "Forecast Vol (%)",
                        "realized_vol_ann": "Realized Vol (%)",
                        "n_days": "Days",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        if not vs.empty and "mkt_forecast_vol_ann" in vs.columns:
            p_sel = st.radio(
                "Overlay Forecast vs Realized 21d Volatility",
                [("Cap-Weighted Market", "mkt"), ("L/S Momentum (Q5-Q1)", "ls_mom"), ("Random Beta-Neutral L/S", "ls_bn")],
                format_func=lambda x: x[0],
                horizontal=True,
            )
            slug = p_sel[1]
            if f"{slug}_forecast_vol_ann" in vs.columns:
                fig_vol = go.Figure()
                fig_vol.add_trace(
                    go.Scatter(
                        x=vs.index,
                        y=vs[f"{slug}_forecast_vol_ann"] * 100.0,
                        name="Ex-Ante Forecast Vol (%)",
                        line=dict(color="#38BDF8", width=2.4),
                    )
                )
                fig_vol.add_trace(
                    go.Scatter(
                        x=vs.index,
                        y=vs[f"{slug}_realized_vol_21d_ann"] * 100.0,
                        name="Realized 21d Rolling Vol (%)",
                        line=dict(color="#FBBF24", width=2.0),
                    )
                )
                fig_vol.update_layout(title=f"OOS Forecast vs Realized Volatility — {p_sel[0]}", yaxis_title="Annualized Vol (%)")
                st.plotly_chart(_style_fig(fig_vol, height=340), use_container_width=True)
