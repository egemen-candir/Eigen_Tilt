"""Command-line interface for the US Equity Cross-Sectional Fundamental Risk Model."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import date
from pathlib import Path

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    DESCRIPTOR_STANDARDIZATION_METHODS,
    ROOT_DIR,
    EstimationConfig,
    IngestConfig,
    RiskModelConfig,
    UniverseConfig,
)
from .demo import build_demo_risk_model, export_snapshot_artifacts
from .ingest import get_cache_status, ingest_all
from .pipeline import build_risk_model
from .portfolio_tools import RiskModelSnapshot, find_tax_loss_substitutes, list_saved_runs
from .snapshot_store import build_dated_snapshot_series


def _parse_date(val: str | None) -> date | None:
    if not val:
        return None
    return date.fromisoformat(val)


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = IngestConfig(
        data_dir=Path(args.data_dir),
        lookback_years=args.lookback_years,
        start_date=_parse_date(args.start_date),
        end_date=_parse_date(args.end_date),
        include_adrs=not args.no_adrs,
        include_inactive=args.include_inactive,
        max_workers=args.workers,
        detail_cap=args.detail_cap,
    )
    manifest = ingest_all(cfg, force_refresh=args.force)
    print(json.dumps(manifest, indent=2))
    return 0


def _build_estimation_cfg(args: argparse.Namespace) -> EstimationConfig:
    if args.preset:
        est_cfg = EstimationConfig.from_preset(args.preset)
    else:
        est_cfg = EstimationConfig()

    if args.start_date:
        est_cfg.start_date = _parse_date(args.start_date)
    if args.end_date:
        est_cfg.end_date = _parse_date(args.end_date)
    if args.styles:
        est_cfg.style_factors = [s.strip() for s in args.styles.split(",") if s.strip()]
    if args.no_industries:
        est_cfg.include_industries = False
    if args.total_returns:
        est_cfg.use_excess_returns = False
    if args.no_huber:
        est_cfg.use_huber_wls = False
    if args.vol_hl is not None:
        est_cfg.factor_vol_half_life = args.vol_hl
    if args.corr_hl is not None:
        est_cfg.factor_corr_half_life = args.corr_hl
    if args.nw_lags is not None:
        est_cfg.newey_west_lags = args.nw_lags
    if args.no_era:
        est_cfg.use_era = False
    if args.era_sims is not None:
        est_cfg.era_simulations = args.era_sims
    if args.no_structural:
        est_cfg.use_structural_specific_shrinkage = False
    if args.no_vra:
        est_cfg.use_vra = False
    if getattr(args, "no_validation", False):
        est_cfg.run_validation = False
    if getattr(args, "oos_days", None) is not None:
        est_cfg.oos_backtest_days = args.oos_days
    if getattr(args, "min_factor_coverage", None) is not None:
        est_cfg.min_factor_coverage = args.min_factor_coverage
    if getattr(args, "rebuild_freq", None) is not None:
        est_cfg.rebuild_freq = args.rebuild_freq
    if getattr(args, "descriptor_standardization", None) is not None:
        est_cfg.descriptor_standardization = args.descriptor_standardization
    est_cfg.__post_init__()
    return est_cfg


def cmd_build(args: argparse.Namespace) -> int:
    univ_cfg = UniverseConfig(
        est_min_market_cap_usd=args.est_min_mcap,
        est_min_adv_usd=args.est_min_adv,
        est_max_stocks=args.est_max_stocks,
        cov_min_market_cap_usd=args.cov_min_mcap,
        cov_min_adv_usd=args.cov_min_adv,
        cov_max_stocks=args.cov_max_stocks,
        include_adrs=not args.no_adrs,
    )
    est_cfg = _build_estimation_cfg(args)
    cfg = RiskModelConfig(
        data_dir=Path(args.data_dir),
        results_dir=Path(args.results_dir),
        universe=univ_cfg,
        estimation=est_cfg,
    )
    snap = build_risk_model(cfg, run_id=args.run_id, save=True)
    summary = {
        "run_id": snap.run_id,
        "as_of_date": snap.as_of_date,
        "n_coverage_assets": len(snap.exposures_B),
        "n_factors": len(snap.factor_names),
        "validation_summary": snap.validation_summary,
        "saved_to": str(Path(args.results_dir) / snap.run_id),
    }
    print(json.dumps(summary, indent=2, default=str))
    if not snap.validation_table.empty:
        print("\n=== Full OOS Calibration Table ===")
        print(snap.validation_table.to_string(index=False))
    return 0


def cmd_build_demo(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    snap = build_demo_risk_model(
        results_dir=results_dir,
        run_id=args.run_id,
        n_stocks=args.n_stocks,
        n_days=args.n_days,
        preset=args.preset,
        seed=args.seed,
    )
    out_info = {
        "run_id": snap.run_id,
        "as_of_date": snap.as_of_date,
        "n_coverage_assets": len(snap.exposures_B),
        "n_factors": len(snap.factor_names),
        "saved_to": str(results_dir / snap.run_id),
        "is_synthetic_demo": True,
    }
    print(json.dumps(out_info, indent=2, default=str))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    if args.run_dir:
        target_dir = Path(args.run_dir)
    else:
        runs = list_saved_runs(results_dir)
        if not runs:
            print(f"No saved runs found in {results_dir}. Run `us-risk-model build-demo` or pass --run-dir.")
            return 1
        target_dir = Path(runs[0]["path"])

    manifest = export_snapshot_artifacts(
        run_dir=target_dir,
        output_dir=Path(args.output),
        fmt=args.format,
        portfolio_weights_csv=Path(args.weights) if args.weights else None,
        nav_usd=float(args.nav),
    )
    print(json.dumps(manifest, indent=2, default=str))
    return 0


def cmd_build_series(args: argparse.Namespace) -> int:
    univ_cfg = UniverseConfig(
        est_min_market_cap_usd=args.est_min_mcap,
        est_min_adv_usd=args.est_min_adv,
        est_max_stocks=args.est_max_stocks,
        cov_min_market_cap_usd=args.cov_min_mcap,
        cov_min_adv_usd=args.cov_min_adv,
        cov_max_stocks=args.cov_max_stocks,
        include_adrs=not args.no_adrs,
    )
    est_cfg = _build_estimation_cfg(args)
    cfg = RiskModelConfig(
        data_dir=Path(args.data_dir),
        results_dir=Path(args.results_dir),
        universe=univ_cfg,
        estimation=est_cfg,
    )
    store = build_dated_snapshot_series(
        cfg,
        series_id=args.series_id,
        min_warmup_days=args.warmup_days,
    )
    print(json.dumps(store.manifest, indent=2, default=str))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    if args.status:
        print(json.dumps(get_cache_status(Path(args.data_dir)), indent=2))
        return 0

    runs = list_saved_runs(results_dir)
    if not runs and not args.run_dir:
        print(f"No saved runs found in {results_dir}")
        return 1

    target_dir = Path(args.run_dir) if args.run_dir else Path(runs[0]["path"])
    snap = RiskModelSnapshot.load(target_dir)
    print(f"Run: {snap.run_id} | As-of: {snap.as_of_date} | Assets: {len(snap.exposures_B)} | Factors: {len(snap.factor_names)}")
    print("Validation Summary:", json.dumps(snap.validation_summary, indent=2, default=str))
    if not snap.validation_table.empty:
        print("\n=== OOS Calibration Table ===")
        print(snap.validation_table.to_string(index=False))

    if args.ticker:
        t = args.ticker.upper()
        if t in snap.metadata.index:
            print(f"\n--- {t} Risk & Exposure Profile ---")
            print(snap.metadata.loc[t].dropna().to_string())
            print("\nExposures:")
            print(snap.exposures_B.loc[t].to_string())
            if args.substitutes:
                sub = find_tax_loss_substitutes(snap, t, top_n=8)
                print(f"\nWash-sale group ({sub['wash_sale_group_id']}): {sub['excluded_wash_sale_tickers']}")
                print("\nTop Tax-Loss Substitutes:")
                print(sub["single_substitutes"][["ticker", "gics_sector", "tracking_error_ann", "correlation"]].to_string(index=False))
        else:
            print(f"Ticker {t} not in coverage universe.")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    app_path = ROOT_DIR / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
    ]
    return subprocess.call(cmd)


def _add_common_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--preset", choices=["medium", "short"], default=None, help="Named horizon preset ('medium' or 'short')")
    p.add_argument("--start-date", default=None)
    p.add_argument("--end-date", default=None)
    p.add_argument("--styles", default=None, help="Comma-separated list of style factors")
    p.add_argument("--no-industries", action="store_true")
    p.add_argument("--total-returns", action="store_true", help="Use total instead of excess returns")
    p.add_argument("--no-huber", action="store_true")
    p.add_argument("--vol-hl", type=int, default=None)
    p.add_argument("--corr-hl", type=int, default=None)
    p.add_argument("--nw-lags", type=int, default=None)
    p.add_argument("--no-era", action="store_true")
    p.add_argument("--era-sims", type=int, default=None)
    p.add_argument("--no-structural", action="store_true")
    p.add_argument("--no-vra", action="store_true")
    p.add_argument("--min-factor-coverage", type=float, default=None)
    p.add_argument(
        "--descriptor-standardization",
        choices=list(DESCRIPTOR_STANDARDIZATION_METHODS),
        default=None,
        help="Cross-sectional style descriptor standardization method",
    )
    p.add_argument("--est-min-mcap", type=float, default=250_000_000.0)
    p.add_argument("--est-min-adv", type=float, default=1_000_000.0)
    p.add_argument("--est-max-stocks", type=int, default=2500)
    p.add_argument("--cov-min-mcap", type=float, default=50_000_000.0)
    p.add_argument("--cov-min-adv", type=float, default=100_000.0)
    p.add_argument("--cov-max-stocks", type=int, default=4000)
    p.add_argument("--no-adrs", action="store_true")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        prog="us-risk-model",
        description="US Equity Cross-Sectional Fundamental Risk Model CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # build-demo (offline synthetic snapshot)
    p_demo = sub.add_parser("build-demo", help="Build an offline synthetic (B, F, D) demo snapshot (no API key needed)")
    p_demo.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_demo.add_argument("--run-id", default="synthetic_demo_run")
    p_demo.add_argument("--n-stocks", type=int, default=160)
    p_demo.add_argument("--n-days", type=int, default=280)
    p_demo.add_argument("--preset", choices=["medium", "short"], default="medium")
    p_demo.add_argument("--seed", type=int, default=2026)
    p_demo.set_defaults(func=cmd_build_demo)

    # export (flat CSV / Parquet / NPZ + optional portfolio risk report)
    p_exp = sub.add_parser("export", help="Export a saved risk model snapshot and optional portfolio risk attribution")
    p_exp.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_exp.add_argument("--run-dir", default=None, help="Explicit run directory (defaults to newest saved run)")
    p_exp.add_argument("--output", required=True, help="Output folder for exported artifacts")
    p_exp.add_argument("--format", choices=["csv", "parquet", "npz", "all"], default="csv")
    p_exp.add_argument("--weights", default=None, help="Optional portfolio CSV (ticker,weight) to decompose and export")
    p_exp.add_argument("--nav", type=float, default=10_000_000.0, help="Portfolio NAV in USD when --weights is supplied")
    p_exp.set_defaults(func=cmd_export)

    # ingest
    p_ing = sub.add_parser("ingest", help="Incrementally ingest US equity data from Massive API")
    p_ing.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_ing.add_argument("--lookback-years", type=int, default=3)
    p_ing.add_argument("--start-date", default=None, help="Explicit YYYY-MM-DD start date")
    p_ing.add_argument("--end-date", default=None, help="YYYY-MM-DD (default: today)")
    p_ing.add_argument("--no-adrs", action="store_true")
    p_ing.add_argument("--include-inactive", action="store_true", help="Include delisted/inactive tickers")
    p_ing.add_argument("--workers", type=int, default=16)
    p_ing.add_argument("--detail-cap", type=int, default=4500)
    p_ing.add_argument("--force", action="store_true", help="Re-fetch full history")
    p_ing.set_defaults(func=cmd_ingest)

    # build
    p_bld = sub.add_parser("build", help="Estimate risk model snapshot (B, F, D) and run OOS validation")
    _add_common_model_args(p_bld)
    p_bld.add_argument("--run-id", default=None)
    p_bld.add_argument("--no-validation", action="store_true")
    p_bld.add_argument("--oos-days", type=int, default=None)
    p_bld.set_defaults(func=cmd_build)

    # build-series
    p_ser = sub.add_parser("build-series", help="Build date-partitioned snapshot series (monthly/weekly F, daily B/D/VRA)")
    _add_common_model_args(p_ser)
    p_ser.add_argument("--series-id", default=None)
    p_ser.add_argument("--rebuild-freq", choices=["monthly", "weekly"], default="monthly")
    p_ser.add_argument("--warmup-days", type=int, default=60)
    p_ser.set_defaults(func=cmd_build_series)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect cached data or a trained model run")
    p_ins.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_ins.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_ins.add_argument("--run-dir", default=None)
    p_ins.add_argument("--status", action="store_true", help="Show local Parquet cache status")
    p_ins.add_argument("--ticker", default=None, help="Inspect specific stock exposures & risk")
    p_ins.add_argument("--substitutes", action="store_true", help="Also show IRS-safe tax substitutes")
    p_ins.set_defaults(func=cmd_inspect)

    # dashboard
    p_dash = sub.add_parser("dashboard", help="Launch the interactive Streamlit risk dashboard")
    p_dash.add_argument("--port", type=int, default=8501)
    p_dash.set_defaults(func=cmd_dashboard)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
