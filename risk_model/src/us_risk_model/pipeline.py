"""End-to-end US equity fundamental risk model build orchestrator."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from .config import RiskModelConfig
from .corporate_actions import (
    build_pit_balance_sheet_events,
    build_pit_income_statement_events,
    build_return_panels,
    compute_pit_market_cap_and_shares,
)
from .covariance import estimate_factor_covariance
from .descriptors import build_style_exposures, build_yearly_coverage_report
from .portfolio_tools import (
    RiskModelSnapshot,
    compute_asset_risk_summary,
    compute_short_crowding_scores,
)
from .regression import run_cross_sectional_regressions
from .specific_risk import estimate_specific_risk
from .universe import build_universe
from .validation import run_oos_validation

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]


@dataclass
class RawDataBundle:
    """In-memory raw Parquet datasets loaded from the local Massive data lake."""

    tickers: pd.DataFrame
    prices: pd.DataFrame
    dividends: pd.DataFrame
    splits: pd.DataFrame
    ratios: pd.DataFrame
    balance_sheets: pd.DataFrame
    income_statements: pd.DataFrame
    short_interest: pd.DataFrame
    treasury_yields: pd.DataFrame
    share_class_history: pd.DataFrame = field(default_factory=pd.DataFrame)
    edgar_pit_shares: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_raw_data(data_dir: Path) -> RawDataBundle:
    """Load all Massive Parquet tables from `data_dir`."""
    data_dir = Path(data_dir)

    def _read_optional(name: str) -> pd.DataFrame:
        p = data_dir / name
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    required = ("tickers.parquet", "prices_daily.parquet")
    for req in required:
        if not (data_dir / req).exists():
            raise FileNotFoundError(
                f"Required dataset '{req}' missing in {data_dir}. Run data ingestion first."
            )

    return RawDataBundle(
        tickers=pd.read_parquet(data_dir / "tickers.parquet"),
        prices=pd.read_parquet(data_dir / "prices_daily.parquet"),
        dividends=_read_optional("dividends.parquet"),
        splits=_read_optional("splits.parquet"),
        ratios=_read_optional("ratios.parquet"),
        balance_sheets=_read_optional("balance_sheets.parquet"),
        income_statements=_read_optional("income_statements.parquet"),
        short_interest=_read_optional("short_interest.parquet"),
        treasury_yields=_read_optional("treasury_yields.parquet"),
        share_class_history=_read_optional("share_class_history.parquet"),
        edgar_pit_shares=_read_optional("edgar_pit_shares.parquet"),
    )


def build_risk_model(
    config: RiskModelConfig,
    raw_data: RawDataBundle | None = None,
    run_id: str | None = None,
    save: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> RiskModelSnapshot:
    """Execute the full cross-sectional fundamental risk model pipeline."""

    def _report(msg: str, frac: float) -> None:
        logger.info("[%.0f%%] %s", frac * 100.0, msg)
        if progress_cb is not None:
            progress_cb(msg, frac)

    _report("Loading market, fundamental, and corporate-action data...", 0.05)
    data = raw_data if raw_data is not None else load_raw_data(config.data_dir)

    # 1. Corporate actions & total/excess return matrices (slice prices to est window + 420d warm-up)
    _report("Forward-adjusting dividends for splits & computing daily total/excess returns...", 0.14)
    px_df = data.prices
    if not px_df.empty:
        px_dates = pd.to_datetime(px_df["date"])
        max_px_dt = px_dates.max()
        eff_end = pd.Timestamp(config.estimation.end_date) if config.estimation.end_date is not None else max_px_dt
        eff_start = (
            pd.Timestamp(config.estimation.start_date)
            if config.estimation.start_date is not None
            else eff_end - pd.Timedelta(days=int(2.5 * 365.25))
        )
        warmup_start = eff_start - pd.Timedelta(days=420)
        if px_dates.min() < warmup_start - pd.Timedelta(days=30) or max_px_dt > eff_end:
            px_df = px_df[(px_dates >= warmup_start) & (px_dates <= eff_end)].copy()

    panels = build_return_panels(
        prices_df=px_df,
        dividends_df=data.dividends,
        splits_df=data.splits,
        treasury_df=data.treasury_yields,
    )
    del px_df

    # 2. Strict PIT fundamentals (filing_date + comparative-row guard) & PIT market cap
    _report("Constructing strict Point-in-Time (PIT) balance sheet & TTM income panels...", 0.24)
    pit_bs = build_pit_balance_sheet_events(data.balance_sheets)
    pit_is = build_pit_income_statement_events(data.income_statements)
    pit_mcap, pit_shares = compute_pit_market_cap_and_shares(
        close=panels.close,
        pit_is_events=pit_is,
        ratios_df=data.ratios,
        tickers_df=data.tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
        share_class_history=data.share_class_history,
        edgar_pit_shares=data.edgar_pit_shares,
        splits_df=data.splits,
    )
    mcap_sanity_counts = dict(pit_mcap.attrs.get("mcap_sanity_counts", {}))
    mcap_is_proxied = pit_mcap.attrs.get("mcap_is_proxied")
    if mcap_sanity_counts:
        logger.info("PIT MCap sanity & proxy counts: %s", mcap_sanity_counts)

    # 3. Estimation & Coverage Universes + CIK wash-sale groups
    _report("Building estimation & coverage universes and CIK wash-sale groups...", 0.34)
    ret_for_model = panels.excess_returns if config.estimation.use_excess_returns else panels.total_returns
    univ = build_universe(
        tickers_df=data.tickers,
        close=panels.close,
        dollar_volume=panels.dollar_volume,
        pit_mcap=pit_mcap,
        returns=ret_for_model,
        config=config.universe,
        raw_close=panels.raw_close,
        mcap_is_proxied=mcap_is_proxied,
    )

    # Prune tickers that never enter coverage on any day in the window
    ever_cov = univ.coverage_mask.any(axis=0)
    if ever_cov.any() and not ever_cov.all():
        keep_cols = univ.coverage_mask.columns[ever_cov]
        univ.estimation_mask = univ.estimation_mask[keep_cols]
        univ.coverage_mask = univ.coverage_mask[keep_cols]
        univ.adv_usd_21d = univ.adv_usd_21d[keep_cols]
        univ.metadata = univ.metadata.reindex(keep_cols)
        pit_mcap = pit_mcap.reindex(columns=keep_cols)
        pit_shares = pit_shares.reindex(columns=keep_cols)
        ret_for_model = ret_for_model.reindex(columns=keep_cols)
        if mcap_is_proxied is not None:
            mcap_is_proxied = mcap_is_proxied.reindex(columns=keep_cols).fillna(False)
    gc.collect()

    # 4. Standardized Style Factor Exposures (PIT)
    _report("Computing standardized PIT style factor exposures...", 0.48)
    sector_map = univ.metadata["gics_sector"] if "gics_sector" in univ.metadata.columns else pd.Series("Industrials", index=univ.metadata.index)
    exp_bundle = build_style_exposures(
        panels=panels,
        pit_mcap=pit_mcap,
        pit_shares=pit_shares,
        est_mask=univ.estimation_mask,
        sector_map=sector_map,
        pit_bs_events=pit_bs,
        pit_is_events=pit_is,
        short_interest_df=data.short_interest,
        ratios_df=data.ratios,
        style_factors=config.estimation.style_factors,
        winsor_sigma=config.estimation.descriptor_winsor_sigma,
        splits_df=data.splits,
        use_excess_returns=config.estimation.use_excess_returns,
        short_interest_lag_days=config.estimation.short_interest_lag_days,
        descriptor_standardization=config.estimation.descriptor_standardization,
    )

    # 5. Daily Constrained WLS / Huber-IRLS Cross-Sectional Regressions
    _report("Running daily constrained WLS/Huber-IRLS cross-sectional regressions...", 0.64)
    reg_res = run_cross_sectional_regressions(
        returns=ret_for_model,
        pit_mcap=pit_mcap,
        est_mask=univ.estimation_mask,
        cov_mask=univ.coverage_mask,
        exposure_bundle=exp_bundle,
        config=config.estimation,
    )

    # 6. Factor Covariance Matrix F (Dual-HL EWMA + Newey-West + ERA + VRA)
    _report("Estimating factor covariance matrix F (Dual-HL EWMA + NW + ERA + VRA)...", 0.76)
    cov_res = estimate_factor_covariance(reg_res.factor_returns, config.estimation)

    # 7. Specific Risk Vector D (EWMA + NW + Bayesian Structural Shrinkage + Specific VRA)
    _report("Estimating specific risk D (EWMA + NW + Bayesian structural shrinkage + VRA)...", 0.84)
    spec_res = estimate_specific_risk(
        specific_returns=reg_res.specific_returns,
        latest_exposures_B=reg_res.latest_exposures_B,
        config=config.estimation,
    )

    # Combine daily diagnostics with VRA curves
    daily_diag = reg_res.daily_diagnostics.copy()
    daily_diag["factor_vra_scale"] = cov_res.vra_series.reindex(daily_diag.index)
    daily_diag["specific_vra_scale"] = spec_res.specific_vra_series.reindex(daily_diag.index)

    # Assemble enriched asset metadata for coverage universe
    cov_tickers = reg_res.latest_exposures_B.index
    meta = univ.metadata.reindex(cov_tickers).copy()
    latest_diag = exp_bundle.latest_diagnostics.reindex(cov_tickers)
    for col in latest_diag.columns:
        meta[col] = latest_diag[col]

    # Mark estimation-universe status as of latest day
    last_est_date = reg_res.factor_returns.index[-1]
    if last_est_date in univ.estimation_mask.index:
        meta["in_estimation_universe"] = univ.estimation_mask.loc[last_est_date].reindex(cov_tickers).fillna(False).astype(bool)
    else:
        meta["in_estimation_universe"] = False

    meta = compute_short_crowding_scores(
        metadata_df=meta,
        specific_df=spec_res.specific_df,
        high_crowding_dtc=config.estimation.high_crowding_dtc,
        high_crowding_si_pct=config.estimation.high_crowding_si_pct,
    )

    # 8. Out-of-Sample Rolling Bias-Statistic Validation
    _report("Running out-of-sample rolling bias-statistic validation backtest...", 0.92)
    val_res = run_oos_validation(
        returns=ret_for_model,
        pit_mcap=pit_mcap,
        est_mask=univ.estimation_mask,
        exposure_bundle=exp_bundle,
        reg_result=reg_res,
        config=config.estimation,
    )
    val_summary = dict(val_res.summary)
    val_summary["factor_vra_scale"] = cov_res.vra_scale
    val_summary["specific_vra_scale"] = spec_res.specific_vra_scale
    val_summary["structural_specific_r2"] = spec_res.structural_r2
    val_summary["mcap_sanity_counts"] = mcap_sanity_counts

    yearly_cov_report = build_yearly_coverage_report(
        prices_df=data.prices,
        tickers_df=data.tickers,
        balance_sheets_df=data.balance_sheets,
        income_statements_df=data.income_statements,
        short_interest_df=data.short_interest,
        raw_coverage=exp_bundle.raw_coverage,
        mcap_is_proxied=mcap_is_proxied,
        coverage_mask=univ.coverage_mask,
    )

    as_of_str = pd.Timestamp(last_est_date).strftime("%Y-%m-%d")
    resolved_run_id = run_id or f"us_risk_{as_of_str}_{datetime.now().strftime('%H%M%S')}"

    snapshot = RiskModelSnapshot(
        run_id=resolved_run_id,
        as_of_date=as_of_str,
        exposures_B=reg_res.latest_exposures_B,
        F_annual=cov_res.F_annual,
        F_pre_era_annual=cov_res.F_pre_era_annual,
        specific_df=spec_res.specific_df,
        metadata=meta,
        factor_returns=reg_res.factor_returns,
        factor_tstats=reg_res.factor_tstats,
        daily_diagnostics=daily_diag,
        era_diagnostics=cov_res.era_diagnostics,
        validation_summary=val_summary,
        validation_table=val_res.portfolio_table,
        validation_series=val_res.daily_series,
        validation_windows=val_res.window_tables,
        yearly_coverage_report=yearly_cov_report,
        factor_quality=val_res.factor_quality,
        config_dict=config.to_dict(),
    )

    # Append per-asset total/factor/specific vol onto metadata for instant lookup
    risk_cols = compute_asset_risk_summary(snapshot)
    for col in risk_cols.columns:
        snapshot.metadata[col] = risk_cols[col]

    if save:
        _report(f"Saving B/F/D risk model bundle to {config.results_dir / resolved_run_id}...", 0.97)
        snapshot.save(Path(config.results_dir) / resolved_run_id)

    _report("Risk model build complete.", 1.0)
    return snapshot
