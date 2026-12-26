"""Long/short & tax-aware portfolio analytics, wash-sale engine, short crowding, and B/F/D export."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, GICS_SECTORS


@dataclass
class RiskModelSnapshot:
    """Self-contained trained risk model snapshot ready for optimizers and the dashboard."""

    run_id: str
    as_of_date: str
    exposures_B: pd.DataFrame           # (N x K) coverage exposures
    F_annual: pd.DataFrame              # (K x K) annualized factor covariance
    specific_df: pd.DataFrame           # (N x cols) specific risk table
    metadata: pd.DataFrame              # (N x cols) ticker metadata, CIK wash-sale groups, crowding
    factor_returns: pd.DataFrame        # (T x K) daily factor returns
    factor_tstats: pd.DataFrame         # (T x K) daily factor t-stats
    daily_diagnostics: pd.DataFrame     # (T x cols) daily R^2, N_est, N_cov, VRA scales
    era_diagnostics: pd.DataFrame       # eigenfactor uplift table
    F_pre_era_annual: pd.DataFrame      # (K x K) pre-ERA annualized factor covariance
    validation_summary: dict[str, Any] = field(default_factory=dict)
    validation_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    validation_series: pd.DataFrame = field(default_factory=pd.DataFrame)
    validation_windows: dict[str, pd.DataFrame] = field(default_factory=dict)
    yearly_coverage_report: pd.DataFrame = field(default_factory=pd.DataFrame)
    factor_quality: pd.DataFrame = field(default_factory=pd.DataFrame)
    config_dict: dict[str, Any] = field(default_factory=dict)

    @property
    def factor_names(self) -> list[str]:
        return list(self.F_annual.columns)

    @property
    def industry_factors(self) -> list[str]:
        gics_set = set(GICS_SECTORS)
        return [f for f in self.factor_names if f in gics_set]

    @property
    def style_factors(self) -> list[str]:
        gics_set = set(GICS_SECTORS)
        return [f for f in self.factor_names if f != "Market" and f not in gics_set]

    def save(self, run_dir: Path) -> Path:
        """Persist complete B/F/D risk model bundle (Parquet, JSON, and NumPy NPZ)."""
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        self.exposures_B.to_parquet(run_dir / "exposures_B.parquet")
        self.F_annual.to_parquet(run_dir / "factor_covariance_F.parquet")
        self.F_pre_era_annual.to_parquet(run_dir / "factor_covariance_F_pre_era.parquet")
        self.specific_df.to_parquet(run_dir / "specific_risk_D.parquet")
        self.metadata.to_parquet(run_dir / "asset_metadata.parquet")
        self.factor_returns.to_parquet(run_dir / "factor_returns.parquet")
        self.factor_tstats.to_parquet(run_dir / "factor_tstats.parquet")
        self.daily_diagnostics.to_parquet(run_dir / "daily_diagnostics.parquet")
        self.era_diagnostics.to_parquet(run_dir / "era_diagnostics.parquet")

        if not self.validation_table.empty:
            self.validation_table.to_parquet(run_dir / "validation_table.parquet", index=False)
        if not self.validation_series.empty:
            self.validation_series.to_parquet(run_dir / "validation_series.parquet")
        if self.validation_windows:
            vw_dir = run_dir / "validation_windows"
            vw_dir.mkdir(exist_ok=True)
            for w_name, w_df in self.validation_windows.items():
                if not w_df.empty:
                    w_df.to_parquet(vw_dir / f"{w_name}.parquet", index=False)
        if not self.yearly_coverage_report.empty:
            self.yearly_coverage_report.to_parquet(run_dir / "yearly_coverage_report.parquet", index=False)
            self.yearly_coverage_report.to_csv(run_dir / "yearly_coverage_report.csv", index=False)
        if not self.factor_quality.empty:
            self.factor_quality.to_parquet(run_dir / "factor_quality.parquet", index=False)

        meta_json = {
            "run_id": self.run_id,
            "as_of_date": self.as_of_date,
            "n_assets": int(len(self.exposures_B)),
            "n_factors": int(len(self.factor_names)),
            "factor_names": self.factor_names,
            "validation_summary": self.validation_summary,
            "config": self.config_dict,
        }
        (run_dir / "run_summary.json").write_text(json.dumps(meta_json, indent=2, default=str), encoding="utf-8")

        # Optimizer-ready NumPy archive (instant load for cvxpy / scipy.optimize)
        tickers = self.exposures_B.index.to_numpy(dtype=str)
        factors = self.F_annual.columns.to_numpy(dtype=str)
        B_arr = self.exposures_B.reindex(columns=self.F_annual.columns).to_numpy(dtype=np.float64)
        F_ann_arr = self.F_annual.to_numpy(dtype=np.float64)
        D_ann_arr = self.specific_df.reindex(self.exposures_B.index)["specific_var_annual"].to_numpy(dtype=np.float64)
        np.savez_compressed(
            run_dir / "risk_model_bundle.npz",
            tickers=tickers,
            factors=factors,
            B=B_arr,
            F_annual=F_ann_arr,
            F_daily=F_ann_arr / ANNUALIZATION,
            D_annual=D_ann_arr,
            D_daily=D_ann_arr / ANNUALIZATION,
        )
        return run_dir

    @classmethod
    def load(cls, run_dir: Path) -> "RiskModelSnapshot":
        """Reload a persisted risk model snapshot from disk."""
        run_dir = Path(run_dir)
        summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))

        val_table_path = run_dir / "validation_table.parquet"
        val_series_path = run_dir / "validation_series.parquet"
        fq_path = run_dir / "factor_quality.parquet"
        f_pre_path = run_dir / "factor_covariance_F_pre_era.parquet"
        cov_rep_path = run_dir / "yearly_coverage_report.parquet"

        vw_dict: dict[str, pd.DataFrame] = {}
        vw_dir = run_dir / "validation_windows"
        if vw_dir.exists() and vw_dir.is_dir():
            for fp in sorted(vw_dir.glob("*.parquet")):
                vw_dict[fp.stem] = pd.read_parquet(fp)

        F_annual = pd.read_parquet(run_dir / "factor_covariance_F.parquet")
        F_pre_era = pd.read_parquet(f_pre_path) if f_pre_path.exists() else F_annual.copy()

        return cls(
            run_id=summary["run_id"],
            as_of_date=summary["as_of_date"],
            exposures_B=pd.read_parquet(run_dir / "exposures_B.parquet"),
            F_annual=F_annual,
            F_pre_era_annual=F_pre_era,
            specific_df=pd.read_parquet(run_dir / "specific_risk_D.parquet"),
            metadata=pd.read_parquet(run_dir / "asset_metadata.parquet"),
            factor_returns=pd.read_parquet(run_dir / "factor_returns.parquet"),
            factor_tstats=pd.read_parquet(run_dir / "factor_tstats.parquet"),
            daily_diagnostics=pd.read_parquet(run_dir / "daily_diagnostics.parquet"),
            era_diagnostics=pd.read_parquet(run_dir / "era_diagnostics.parquet"),
            validation_summary=summary.get("validation_summary", {}),
            validation_table=pd.read_parquet(val_table_path) if val_table_path.exists() else pd.DataFrame(),
            validation_series=pd.read_parquet(val_series_path) if val_series_path.exists() else pd.DataFrame(),
            validation_windows=vw_dict,
            yearly_coverage_report=pd.read_parquet(cov_rep_path) if cov_rep_path.exists() else pd.DataFrame(),
            factor_quality=pd.read_parquet(fq_path) if fq_path.exists() else pd.DataFrame(),
            config_dict=summary.get("config", {}),
        )


def list_saved_runs(results_dir: Path) -> list[dict[str, Any]]:
    """List saved risk model runs ordered newest-first."""
    results_dir = Path(results_dir)
    if not results_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for p in sorted(results_dir.iterdir(), reverse=True):
        summary_file = p / "run_summary.json"
        if p.is_dir() and summary_file.exists():
            try:
                info = json.loads(summary_file.read_text(encoding="utf-8"))
                info["path"] = str(p)
                runs.append(info)
            except Exception:
                continue
    return runs


def compute_short_crowding_scores(
    metadata_df: pd.DataFrame,
    specific_df: pd.DataFrame,
    high_crowding_dtc: float = 8.0,
    high_crowding_si_pct: float = 0.10,
) -> pd.DataFrame:
    """Compute composite 0-100 short crowding & squeeze risk score and risk tiers."""
    df = metadata_df.copy()
    dtc = pd.to_numeric(df.get("days_to_cover"), errors="coerce")
    si_pct = pd.to_numeric(df.get("short_interest_pct_shares"), errors="coerce")
    si_chg = pd.to_numeric(df.get("short_interest_change_pct"), errors="coerce")
    spec_vol = specific_df.reindex(df.index)["specific_vol_annual"]

    p_dtc = dtc.rank(pct=True).fillna(0.0)
    p_si = si_pct.rank(pct=True).fillna(0.0)
    p_chg = si_chg.clip(-0.5, 2.0).rank(pct=True).fillna(0.5)
    p_vol = spec_vol.rank(pct=True).fillna(0.5)

    has_si_data = dtc.notna() | si_pct.notna()
    raw_score = 100.0 * (0.40 * p_dtc + 0.40 * p_si + 0.10 * p_chg + 0.10 * p_vol)
    score = np.where(has_si_data, raw_score, np.nan)

    is_crowded = (dtc.fillna(0.0) >= high_crowding_dtc) | (si_pct.fillna(0.0) >= high_crowding_si_pct)

    tiers: list[str] = []
    for s, d_val, si_val, has_d in zip(score, dtc.fillna(0.0), si_pct.fillna(0.0), has_si_data):
        if not has_d:
            tiers.append("No Data")
        elif d_val >= 1.5 * high_crowding_dtc or si_val >= 1.8 * high_crowding_si_pct or s >= 92.0:
            tiers.append("Extreme Squeeze Risk")
        elif d_val >= high_crowding_dtc or si_val >= high_crowding_si_pct or s >= 80.0:
            tiers.append("Crowded")
        elif s >= 60.0:
            tiers.append("Elevated")
        else:
            tiers.append("Low")

    df["crowding_score"] = score
    df["is_crowded_short"] = is_crowded.astype(bool)
    df["crowding_tier"] = tiers
    return df


def estimate_borrow_tiers_with_fallback(
    metadata_df: pd.DataFrame,
    specific_df: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Estimate indicative short borrow tier and fee (bps/yr) with labeled pre-2018 fallback.

    - Post-2018 (when FINRA short interest is populated across >=10% of tickers): maps FINRA
      crowding tiers to indicative borrow fees (`borrow_source = "finra_si"`).
    - Pre-2018 (or whenever FINRA SI is absent, e.g. 2009 replay): uses an explicitly labeled
      price-and-volatility fallback (`borrow_source = "price_vol_fallback (pre-2018 SI unavailable)"`)
      based on price (`last_close`), annualized specific volatility, and 21d ADV.
    """
    idx = specific_df.index if metadata_df is None or metadata_df.empty else metadata_df.index
    df = metadata_df.reindex(idx).copy() if metadata_df is not None else pd.DataFrame(index=idx)

    spec_vol = pd.to_numeric(
        specific_df.reindex(idx)["specific_vol_annual"] if "specific_vol_annual" in specific_df.columns else np.nan,
        errors="coerce",
    ).fillna(0.35)
    dtc = pd.to_numeric(df.get("days_to_cover"), errors="coerce") if "days_to_cover" in df.columns else pd.Series(np.nan, index=idx)
    si_pct = pd.to_numeric(df.get("short_interest_pct_shares"), errors="coerce") if "short_interest_pct_shares" in df.columns else pd.Series(np.nan, index=idx)
    last_close = pd.to_numeric(df.get("last_close"), errors="coerce") if "last_close" in df.columns else pd.Series(np.nan, index=idx)
    adv = pd.to_numeric(df.get("adv_usd_21d"), errors="coerce") if "adv_usd_21d" in df.columns else pd.Series(np.nan, index=idx)
    # Unadjusted price, when supplied, is the only input allowed to drive raw dollar price floors.
    # `last_close` stays strictly split-adjusted; without `raw_close`, price floors
    # must not be applied to it, or pre-2018 future splitters are misclassified.
    raw_close = pd.to_numeric(df.get("raw_close"), errors="coerce") if "raw_close" in df.columns else None
    market_cap = pd.to_numeric(df.get("market_cap_usd"), errors="coerce") if "market_cap_usd" in df.columns else pd.Series(np.nan, index=idx)

    is_pre_2018 = False
    if as_of_date is not None:
        try:
            is_pre_2018 = pd.Timestamp(as_of_date) < pd.Timestamp("2018-01-09")
        except Exception:
            is_pre_2018 = False

    has_si = dtc.notna() | si_pct.notna()
    use_fallback = is_pre_2018 or (float(has_si.mean()) < 0.10 if len(idx) > 0 else True)

    tiers: list[str] = []
    fees_bps: list[float] = []
    if not use_fallback:
        source_lbl = "finra_si"
        crowd_tiers = df["crowding_tier"].tolist() if "crowding_tier" in df.columns else ["Low"] * len(idx)
        for ct in crowd_tiers:
            if ct == "Extreme Squeeze Risk":
                tiers.append("Special")
                fees_bps.append(1200.0)
            elif ct == "Crowded":
                tiers.append("Hard-to-Borrow")
                fees_bps.append(450.0)
            elif ct == "Elevated":
                tiers.append("Warm")
                fees_bps.append(125.0)
            else:
                tiers.append("General Collateral")
                fees_bps.append(35.0)
    else:
        source_lbl = "price_vol_fallback (pre-2018 SI unavailable)"
        # Raw dollar price floors apply only to an explicit unadjusted `raw_close`.
        # When it is absent, classify on split-invariant inputs only (specific vol, ADV, market cap).
        for i, (px, sv, dv, mc) in enumerate(zip(last_close, spec_vol, adv, market_cap)):
            eff_px = float(raw_close.iloc[i]) if raw_close is not None else np.nan
            px_low2 = np.isfinite(eff_px) and eff_px < 2.0
            px_low5 = np.isfinite(eff_px) and eff_px < 5.0
            px_low10 = np.isfinite(eff_px) and eff_px < 10.0
            dv_thin = np.isfinite(dv) and dv > 0.0 and dv < 1_000_000.0
            tiny_cap = np.isfinite(mc) and mc > 0.0 and mc < 50_000_000.0
            if px_low2 or sv >= 1.00:
                tiers.append("Special (Price/Vol Fallback)")
                fees_bps.append(1500.0)
            elif px_low5 or sv >= 0.65 or dv_thin or tiny_cap:
                tiers.append("Hard-to-Borrow (Price/Vol Fallback)")
                fees_bps.append(500.0)
            elif px_low10 or sv >= 0.45:
                tiers.append("Warm (Price/Vol Fallback)")
                fees_bps.append(150.0)
            else:
                tiers.append("General Collateral (Price/Vol Fallback)")
                fees_bps.append(35.0)

    return pd.DataFrame(
        {
            "borrow_tier": tiers,
            "estimated_borrow_fee_bps": fees_bps,
            "borrow_source": source_lbl,
        },
        index=idx,
    )


def compute_asset_risk_summary(snapshot: RiskModelSnapshot) -> pd.DataFrame:
    """Compute per-stock total, factor, and specific annualized volatility across the coverage universe."""
    B = snapshot.exposures_B.reindex(columns=snapshot.F_annual.columns).to_numpy(dtype=np.float64)
    F = snapshot.F_annual.to_numpy(dtype=np.float64)
    D = snapshot.specific_df.reindex(snapshot.exposures_B.index)["specific_var_annual"].to_numpy(dtype=np.float64)

    BF = B @ F
    factor_var = np.maximum(np.sum(BF * B, axis=1), 0.0)
    spec_var = np.maximum(D, 0.0)
    total_var = factor_var + spec_var

    out = pd.DataFrame(
        {
            "total_vol_annual": np.sqrt(total_var),
            "factor_vol_annual": np.sqrt(factor_var),
            "specific_vol_annual": np.sqrt(spec_var),
            "factor_var_share_pct": np.where(total_var > 1e-12, 100.0 * factor_var / total_var, 0.0),
            "specific_var_share_pct": np.where(total_var > 1e-12, 100.0 * spec_var / total_var, 0.0),
        },
        index=snapshot.exposures_B.index,
    )
    return out


def _decompose_vector(
    w: np.ndarray,
    tickers: list[str],
    B: np.ndarray,
    F: np.ndarray,
    D: np.ndarray,
    factor_names: list[str],
    industry_set: set[str],
) -> dict[str, Any]:
    """Core exact Euler volatility attribution for weight vector w."""
    x = B.T @ w                      # (K,) portfolio factor exposures
    Fx = F @ x                       # (K,)
    factor_var = float(max(np.dot(x, Fx), 0.0))
    spec_var = float(max(np.dot(w * w, D), 0.0))
    total_var = factor_var + spec_var
    total_vol = float(np.sqrt(max(total_var, 0.0)))
    factor_vol = float(np.sqrt(factor_var))
    spec_vol = float(np.sqrt(spec_var))

    if total_vol > 1e-12:
        factor_rc = (x * Fx) / total_vol
        spec_rc_total = spec_var / total_vol
        asset_factor_mctr = (B @ Fx) / total_vol
        asset_spec_mctr = (D * w) / total_vol
        asset_mctr = asset_factor_mctr + asset_spec_mctr
        asset_ctr = w * asset_mctr
    else:
        factor_rc = np.zeros(len(factor_names), dtype=np.float64)
        spec_rc_total = 0.0
        asset_factor_mctr = np.zeros(len(tickers), dtype=np.float64)
        asset_spec_mctr = np.zeros(len(tickers), dtype=np.float64)
        asset_mctr = np.zeros(len(tickers), dtype=np.float64)
        asset_ctr = np.zeros(len(tickers), dtype=np.float64)

    # Long-leg vs Short-leg exposures
    w_long = np.maximum(w, 0.0)
    w_short = np.minimum(w, 0.0)
    x_long = B.T @ w_long
    x_short = B.T @ w_short

    factor_groups = [
        "Market" if f == "Market" else ("Industry" if f in industry_set else "Style")
        for f in factor_names
    ]

    factor_df = pd.DataFrame(
        {
            "factor": factor_names,
            "group": factor_groups,
            "exposure": x,
            "long_exposure": x_long,
            "short_exposure": x_short,
            "risk_contrib_vol": factor_rc,
            "risk_contrib_pct": np.where(total_vol > 1e-12, 100.0 * factor_rc / total_vol, 0.0),
        }
    )

    grp_summary = factor_df.groupby("group", as_index=False)["risk_contrib_vol"].sum()
    grp_rows = {row["group"]: float(row["risk_contrib_vol"]) for _, row in grp_summary.iterrows()}
    grouped = pd.DataFrame(
        [
            {"component": "Market", "vol_contrib": grp_rows.get("Market", 0.0)},
            {"component": "Industry", "vol_contrib": grp_rows.get("Industry", 0.0)},
            {"component": "Style", "vol_contrib": grp_rows.get("Style", 0.0)},
            {"component": "Specific", "vol_contrib": spec_rc_total},
        ]
    )
    grouped["pct_of_total_risk"] = np.where(total_vol > 1e-12, 100.0 * grouped["vol_contrib"] / total_vol, 0.0)

    asset_df = pd.DataFrame(
        {
            "ticker": tickers,
            "weight": w,
            "factor_mctr": asset_factor_mctr,
            "specific_mctr": asset_spec_mctr,
            "total_mctr": asset_mctr,
            "component_risk": asset_ctr,
            "pct_of_total_risk": np.where(total_vol > 1e-12, 100.0 * asset_ctr / total_vol, 0.0),
        }
    )

    return {
        "total_vol": total_vol,
        "factor_vol": factor_vol,
        "specific_vol": spec_vol,
        "total_var": total_var,
        "factor_var_pct": 100.0 * factor_var / total_var if total_var > 1e-12 else 0.0,
        "specific_var_pct": 100.0 * spec_var / total_var if total_var > 1e-12 else 0.0,
        "factor_attribution": factor_df,
        "group_attribution": grouped,
        "asset_attribution": asset_df,
    }


def decompose_portfolio_risk(
    snapshot: RiskModelSnapshot,
    weights: dict[str, float] | pd.Series,
    benchmark_weights: dict[str, float] | pd.Series | None = None,
    portfolio_nav_usd: float = 10_000_000.0,
    adv_participation: float = 0.10,
) -> dict[str, Any]:
    """Full Long/Short portfolio total & active risk decomposition, crowding, and liquidity analytics."""
    w_s = pd.Series(weights, dtype=np.float64)
    w_s.index = w_s.index.astype(str).str.strip().str.upper()
    w_s = w_s.groupby(level=0).sum()

    covered = snapshot.exposures_B.index
    missing_tickers = [t for t in w_s.index if t not in covered]
    w_cov = w_s.reindex(covered).fillna(0.0)

    if benchmark_weights is not None:
        b_s = pd.Series(benchmark_weights, dtype=np.float64)
        b_s.index = b_s.index.astype(str).str.strip().str.upper()
        b_s = b_s.groupby(level=0).sum()
        b_cov = b_s.reindex(covered).fillna(0.0)
        active_tickers = w_cov.index[(w_cov.abs() > 1e-12) | (b_cov.abs() > 1e-12)].tolist()
    else:
        b_cov = None
        active_tickers = w_cov.index[w_cov.abs() > 1e-12].tolist()

    if not active_tickers:
        raise ValueError("No covered tickers with non-zero weights found in portfolio.")

    factors = snapshot.factor_names
    B_sub = snapshot.exposures_B.loc[active_tickers, factors].to_numpy(dtype=np.float64)
    F_sub = snapshot.F_annual.loc[factors, factors].to_numpy(dtype=np.float64)
    D_sub = snapshot.specific_df.loc[active_tickers, "specific_var_annual"].to_numpy(dtype=np.float64)

    w_vec = w_cov.loc[active_tickers].to_numpy(dtype=np.float64)
    industry_set = set(snapshot.industry_factors)

    total_decomp = _decompose_vector(w_vec, active_tickers, B_sub, F_sub, D_sub, factors, industry_set)

    # Enrich asset attribution with metadata, crowding, and days-to-liquidate
    meta_sub = snapshot.metadata.reindex(active_tickers)
    asset_df = total_decomp["asset_attribution"].copy()
    asset_df["gics_sector"] = meta_sub["gics_sector"].to_numpy() if "gics_sector" in meta_sub.columns else "Unknown"
    asset_df["wash_sale_group_id"] = (
        meta_sub["wash_sale_group_id"].to_numpy() if "wash_sale_group_id" in meta_sub.columns else ""
    )
    adv_vals = pd.to_numeric(meta_sub.get("adv_usd_21d"), errors="coerce").to_numpy(dtype=np.float64)
    dtc_vals = pd.to_numeric(meta_sub.get("days_to_cover"), errors="coerce").to_numpy(dtype=np.float64)
    si_pct_vals = pd.to_numeric(meta_sub.get("short_interest_pct_shares"), errors="coerce").to_numpy(dtype=np.float64)
    crowd_tier = meta_sub["crowding_tier"].to_numpy() if "crowding_tier" in meta_sub.columns else ["No Data"] * len(active_tickers)
    is_crowd = meta_sub["is_crowded_short"].fillna(False).to_numpy(dtype=bool) if "is_crowded_short" in meta_sub.columns else np.zeros(len(active_tickers), dtype=bool)
    raw_beta = pd.to_numeric(meta_sub.get("raw_beta"), errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)

    notional = np.abs(w_vec) * float(portfolio_nav_usd)
    dtl = np.where((adv_vals > 0) & (adv_participation > 0), notional / (adv_vals * adv_participation), np.nan)

    asset_df["adv_usd_21d"] = adv_vals
    asset_df["days_to_liquidate"] = dtl
    asset_df["days_to_cover"] = dtc_vals
    asset_df["short_interest_pct"] = si_pct_vals
    asset_df["crowding_tier"] = crowd_tier
    asset_df["is_crowded_short"] = is_crowd
    asset_df = asset_df.sort_values("component_risk", ascending=False).reset_index(drop=True)
    total_decomp["asset_attribution"] = asset_df

    # Long/Short book summary metrics
    long_exp = float(np.sum(np.maximum(w_vec, 0.0)))
    short_exp = float(np.sum(np.minimum(w_vec, 0.0)))
    gross_exp = long_exp + abs(short_exp)
    net_exp = long_exp + short_exp
    beta_adj_net = float(np.dot(w_vec, raw_beta))

    short_mask = w_vec < -1e-12
    short_abs_sum = float(np.sum(np.abs(w_vec[short_mask]))) if np.any(short_mask) else 0.0
    if short_abs_sum > 1e-12:
        short_w_norm = np.abs(w_vec[short_mask]) / short_abs_sum
        crowded_short_pct = float(100.0 * np.sum(short_w_norm[is_crowd[short_mask]]))
        valid_dtc = np.isfinite(dtc_vals[short_mask])
        w_short_dtc = (
            float(np.dot(short_w_norm[valid_dtc], dtc_vals[short_mask][valid_dtc]) / np.sum(short_w_norm[valid_dtc]))
            if np.any(valid_dtc)
            else np.nan
        )
    else:
        crowded_short_pct = 0.0
        w_short_dtc = np.nan

    # Detect potential wash-sale overlap inside the portfolio (multiple tickers sharing same CIK)
    ws_counts = asset_df["wash_sale_group_id"].value_counts()
    overlapping_groups = ws_counts[ws_counts > 1].index.tolist()

    book_stats = {
        "n_positions": int(np.sum(np.abs(w_vec) > 1e-12)),
        "n_long": int(np.sum(w_vec > 1e-12)),
        "n_short": int(np.sum(w_vec < -1e-12)),
        "long_exposure": long_exp,
        "short_exposure": short_exp,
        "gross_exposure": gross_exp,
        "net_exposure": net_exp,
        "beta_adjusted_net": beta_adj_net,
        "crowded_short_pct": crowded_short_pct,
        "weighted_short_dtc": w_short_dtc,
        "max_days_to_liquidate": float(np.nanmax(dtl)) if np.any(np.isfinite(dtl)) else np.nan,
        "same_cik_groups_in_book": overlapping_groups,
        "missing_tickers": missing_tickers,
    }

    result: dict[str, Any] = {
        "total": total_decomp,
        "book": book_stats,
        "active": None,
    }

    if b_cov is not None:
        b_vec = b_cov.loc[active_tickers].to_numpy(dtype=np.float64)
        a_vec = w_vec - b_vec
        result["active"] = _decompose_vector(a_vec, active_tickers, B_sub, F_sub, D_sub, factors, industry_set)

    return result


def get_wash_sale_group_members(snapshot: RiskModelSnapshot, ticker: str) -> pd.DataFrame:
    """Return all covered securities sharing the same IRS §1091 CIK wash-sale group as `ticker`."""
    t = ticker.strip().upper()
    if t not in snapshot.metadata.index:
        raise KeyError(f"Ticker '{t}' not found in risk model coverage universe.")

    ws_id = snapshot.metadata.loc[t, "wash_sale_group_id"]
    members = snapshot.metadata[snapshot.metadata["wash_sale_group_id"] == ws_id].copy()
    cols = [
        c
        for c in ("name", "cik", "wash_sale_group_id", "gics_sector", "primary_exchange", "type", "market_cap_usd", "adv_usd_21d")
        if c in members.columns
    ]
    return members[cols]


def find_tax_loss_substitutes(
    snapshot: RiskModelSnapshot,
    target_ticker: str,
    top_n: int = 10,
    same_sector_only: bool = False,
    min_adv_usd: float = 500_000.0,
    min_mcap_usd: float = 100_000_000.0,
    include_two_stock_baskets: bool = True,
) -> dict[str, Any]:
    """Find lowest-tracking-error tax-loss harvesting substitutes strictly excluding CIK wash-sale group.

    Computes exact ex-ante annualized tracking error:
        TE(i, j) = sqrt((b_i - b_j)^T F (b_i - b_j) + d_i + d_j)
    and optionally solves exact optimal 2-stock convex substitute baskets to cut idiosyncratic TE.
    """
    t = target_ticker.strip().upper()
    if t not in snapshot.exposures_B.index:
        raise KeyError(f"Ticker '{t}' not found in risk model coverage universe.")

    factors = snapshot.factor_names
    B_df = snapshot.exposures_B[factors]
    F = snapshot.F_annual.loc[factors, factors].to_numpy(dtype=np.float64)
    D_s = snapshot.specific_df.reindex(B_df.index)["specific_var_annual"].to_numpy(dtype=np.float64)
    meta = snapshot.metadata.reindex(B_df.index)

    target_ws = meta.loc[t, "wash_sale_group_id"]
    target_sector = meta.loc[t, "gics_sector"] if "gics_sector" in meta.columns else None

    # Strictly exclude target AND all same-CIK wash-sale peers
    ws_excluded_mask = meta["wash_sale_group_id"] == target_ws
    eligible = ~ws_excluded_mask

    if same_sector_only and target_sector is not None and "gics_sector" in meta.columns:
        eligible = eligible & (meta["gics_sector"] == target_sector)
    if "adv_usd_21d" in meta.columns and min_adv_usd > 0:
        eligible = eligible & (pd.to_numeric(meta["adv_usd_21d"], errors="coerce").fillna(0.0) >= min_adv_usd)
    if "market_cap_usd" in meta.columns and min_mcap_usd > 0:
        eligible = eligible & (pd.to_numeric(meta["market_cap_usd"], errors="coerce").fillna(0.0) >= min_mcap_usd)

    cand_tickers = B_df.index[eligible]
    if len(cand_tickers) == 0:
        return {
            "target_ticker": t,
            "wash_sale_group_id": target_ws,
            "excluded_wash_sale_tickers": B_df.index[ws_excluded_mask].tolist(),
            "single_substitutes": pd.DataFrame(),
            "basket_substitutes": pd.DataFrame(),
        }

    b_i = B_df.loc[t].to_numpy(dtype=np.float64)
    d_i = float(snapshot.specific_df.loc[t, "specific_var_annual"])
    var_i = float(b_i @ F @ b_i + d_i)
    vol_i = float(np.sqrt(max(var_i, 1e-12)))

    cand_pos = B_df.index.get_indexer(cand_tickers)
    B_c = B_df.to_numpy(dtype=np.float64)[cand_pos]
    D_c = D_s[cand_pos]

    diff = B_c - b_i[None, :]                 # (M x K)
    diff_F = diff @ F                         # (M x K)
    factor_te_var = np.maximum(np.sum(diff_F * diff, axis=1), 0.0)
    total_te_var = factor_te_var + d_i + D_c
    total_te = np.sqrt(np.maximum(total_te_var, 0.0))
    factor_te = np.sqrt(factor_te_var)

    # Exact ex-ante correlation rho(i, j) = (b_i^T F b_j) / (sigma_i * sigma_j)
    cov_ij = B_c @ (F @ b_i)
    var_j = np.maximum(np.sum((B_c @ F) * B_c, axis=1) + D_c, 1e-12)
    corr_ij = np.clip(cov_ij / (vol_i * np.sqrt(var_j)), -1.0, 1.0)

    # Style-only Euclidean distance
    style_cols = [c for c in snapshot.style_factors if c in B_df.columns]
    if style_cols:
        s_idx = [factors.index(c) for c in style_cols]
        style_dist = np.linalg.norm(diff[:, s_idx], axis=1)
    else:
        style_dist = np.zeros(len(cand_tickers))

    c_meta = meta.loc[cand_tickers]
    singles = pd.DataFrame(
        {
            "ticker": cand_tickers.to_numpy(),
            "name": c_meta["name"].to_numpy() if "name" in c_meta.columns else cand_tickers.to_numpy(),
            "gics_sector": c_meta["gics_sector"].to_numpy() if "gics_sector" in c_meta.columns else "",
            "wash_sale_group_id": c_meta["wash_sale_group_id"].to_numpy(),
            "tracking_error_ann": total_te,
            "factor_te_ann": factor_te,
            "correlation": corr_ij,
            "style_distance": style_dist,
            "specific_vol_ann": np.sqrt(np.maximum(D_c, 0.0)),
            "market_cap_usd": pd.to_numeric(c_meta.get("market_cap_usd"), errors="coerce").to_numpy(),
            "adv_usd_21d": pd.to_numeric(c_meta.get("adv_usd_21d"), errors="coerce").to_numpy(),
        }
    )
    singles = singles.sort_values("tracking_error_ann", ascending=True).head(top_n).reset_index(drop=True)

    # Optional optimal 2-stock tax substitute baskets (minimizing exact TE)
    baskets_df = pd.DataFrame()
    if include_two_stock_baskets and len(cand_tickers) >= 2:
        pool_k = min(15, len(cand_tickers))
        top_local = np.argsort(total_te)[:pool_k]
        basket_rows: list[dict[str, Any]] = []
        for a_i in range(pool_k):
            idx1 = int(top_local[a_i])
            t1 = str(cand_tickers[idx1])
            ws1 = str(meta.loc[t1, "wash_sale_group_id"])
            delta1 = diff[idx1]
            a11 = float(delta1 @ F @ delta1 + D_c[idx1])
            for b_j in range(a_i + 1, pool_k):
                idx2 = int(top_local[b_j])
                t2 = str(cand_tickers[idx2])
                ws2 = str(meta.loc[t2, "wash_sale_group_id"])
                # Avoid pairing two share classes of the same substitute issuer
                if ws1 == ws2:
                    continue
                delta2 = diff[idx2]
                a22 = float(delta2 @ F @ delta2 + D_c[idx2])
                a12 = float(delta1 @ F @ delta2)
                denom = a11 + a22 - 2.0 * a12
                w1 = float(np.clip((a22 - a12) / denom, 0.15, 0.85)) if denom > 1e-12 else 0.5
                w2 = 1.0 - w1
                te2_var = (w1 * w1) * a11 + (w2 * w2) * a22 + 2.0 * w1 * w2 * a12 + d_i
                b_delta = w1 * delta1 + w2 * delta2
                fte_var = float(max(b_delta @ F @ b_delta, 0.0))
                te_ann = float(np.sqrt(max(te2_var, 0.0)))
                # Correlation of basket with target
                b_bask = w1 * B_c[idx1] + w2 * B_c[idx2]
                var_bask = float(b_bask @ F @ b_bask + (w1 * w1) * D_c[idx1] + (w2 * w2) * D_c[idx2])
                corr_b = float(np.clip((b_bask @ F @ b_i) / (vol_i * np.sqrt(max(var_bask, 1e-12))), -1.0, 1.0))
                basket_rows.append(
                    {
                        "stock_1": t1,
                        "weight_1": w1,
                        "stock_2": t2,
                        "weight_2": w2,
                        "tracking_error_ann": te_ann,
                        "factor_te_ann": float(np.sqrt(fte_var)),
                        "correlation": corr_b,
                        "te_reduction_vs_best_single": float(min(total_te[idx1], total_te[idx2]) - te_ann),
                    }
                )
        if basket_rows:
            baskets_df = (
                pd.DataFrame(basket_rows)
                .sort_values("tracking_error_ann", ascending=True)
                .head(min(top_n, 10))
                .reset_index(drop=True)
            )

    return {
        "target_ticker": t,
        "target_vol_ann": vol_i,
        "wash_sale_group_id": target_ws,
        "excluded_wash_sale_tickers": B_df.index[ws_excluded_mask].tolist(),
        "single_substitutes": singles,
        "basket_substitutes": baskets_df,
    }
