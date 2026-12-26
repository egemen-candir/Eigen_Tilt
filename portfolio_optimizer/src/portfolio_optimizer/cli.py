"""Command-line interface for the US Equity Portfolio Optimizer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .analytics import run_optimization
from .config import (
    DEFAULT_PRESETS_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_RISK_MODEL_RESULTS_DIR,
    DEFAULT_SAMPLE_RISK_DIR,
    OptimizationConfig,
    ROOT_DIR,
    list_presets,
)
from .data_loader import (
    discover_risk_model_runs,
    load_risk_model,
    parse_alpha_csv,
    parse_benchmark_csv,
    parse_locate_csv,
    parse_per_ticker_bps_csv,
    parse_recent_loss_sales_csv,
    parse_recent_trades_csv,
    parse_restrictions_csv,
    parse_score_csv,
    parse_weights_csv,
)
from .export import save_optimization_bundle
from .frontier import SWEEP_PARAM_LABELS, generate_sweep_grid, sweep_frontier
from .risk_attribution import build_demo_risk_snapshot
from .transition import run_hypothetical_review_sweep


def _resolve_risk_run(arg_path: str | None) -> Path:
    if arg_path:
        p = Path(arg_path)
        if not p.exists():
            raise FileNotFoundError(f"Risk model run directory not found: {p}")
        return p
    runs = discover_risk_model_runs()
    if not runs:
        raise FileNotFoundError(
            f"No saved risk snapshots found in {DEFAULT_SAMPLE_RISK_DIR} or {DEFAULT_RISK_MODEL_RESULTS_DIR}. "
            "Run `portfolio-optimizer build-demo-risk` or pass `--risk-run <dir>`."
        )
    return Path(runs[0]["path"])


def _cmd_build_demo_risk(args: argparse.Namespace) -> int:
    out_dir = Path(args.output) if args.output else (DEFAULT_SAMPLE_RISK_DIR / args.run_id)
    saved = build_demo_risk_snapshot(
        output_dir=out_dir,
        run_id=args.run_id,
        n_stocks=int(args.n_stocks),
        as_of_date=str(args.as_of_date),
        seed=int(args.seed),
        write_csv=not bool(args.parquet_only),
    )
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "as_of_date": args.as_of_date,
                "n_stocks": int(args.n_stocks),
                "saved_to": str(saved),
                "is_synthetic_demo": True,
            },
            indent=2,
        )
    )
    return 0


def _load_preset_or_default(preset_arg: str | None) -> OptimizationConfig:
    if not preset_arg:
        return OptimizationConfig()
    p = Path(preset_arg)
    if p.exists():
        return OptimizationConfig.load(p)
    # Check inside built-in presets dir
    for ext in ("", ".json", ".yaml", ".yml"):
        cand = DEFAULT_PRESETS_DIR / f"{preset_arg}{ext}"
        if cand.exists():
            return OptimizationConfig.load(cand)
    raise FileNotFoundError(f"Preset not found: {preset_arg}")


def _cmd_solve(args: argparse.Namespace) -> int:
    run_dir = _resolve_risk_run(args.risk_run)
    risk_data = load_risk_model(run_dir)
    cfg = _load_preset_or_default(args.preset)

    if args.nav is not None:
        cfg.nav_usd = float(args.nav)

    hashes: dict[str, str] = {}
    init_w = None
    bm_w = None
    custom_alpha = None
    custom_scores = None
    recent_sales = None
    recent_trades = None
    custom_tc = None
    custom_borrow = None
    locate_caps = None
    recalled_tickers = None

    if args.holdings:
        res = parse_weights_csv(Path(args.holdings), risk_data, normalize=False, nav_usd=cfg.nav_usd)
        init_w = res["weights"]
        if res["sha256"]:
            hashes["initial_holdings"] = res["sha256"]

    if args.benchmark:
        res = parse_benchmark_csv(Path(args.benchmark), risk_data)
        bm_w = res["weights"]
        if res["sha256"]:
            hashes["benchmark"] = res["sha256"]

    if args.alpha:
        res = parse_alpha_csv(Path(args.alpha), risk_data)
        custom_alpha = res["alpha"]
        if res["sha256"]:
            hashes["alpha"] = res["sha256"]

    if args.scores:
        res = parse_score_csv(Path(args.scores), risk_data)
        custom_scores = res["scores"]
        if res["sha256"]:
            hashes["scores"] = res["sha256"]

    if args.restrictions:
        rdict = parse_restrictions_csv(Path(args.restrictions))
        cfg.constraints.excluded_tickers.extend(rdict["excluded_tickers"])
        cfg.constraints.do_not_buy.extend(rdict["do_not_buy"])
        cfg.constraints.do_not_sell.extend(rdict["do_not_sell"])
        cfg.constraints.do_not_short.extend(rdict["do_not_short"])
        cfg.constraints.no_trade.extend(rdict["no_trade"])
        cfg.constraints.asset_bounds.update(rdict["asset_bounds"])
        cfg.constraints.locked_weights.update(rdict["locked_weights"])
        if rdict["sha256"]:
            hashes["restrictions"] = rdict["sha256"]

    if args.recent_loss_sales:
        recent_sales, d = parse_recent_loss_sales_csv(Path(args.recent_loss_sales))
        if d:
            hashes["recent_loss_sales"] = d

    if args.recent_trades:
        recent_trades, d = parse_recent_trades_csv(Path(args.recent_trades))
        if d:
            hashes["recent_trades"] = d

    if args.locates:
        lres = parse_locate_csv(Path(args.locates), risk_data, cfg.nav_usd)
        locate_caps = lres["locate_caps"]
        recalled_tickers = lres["recalled_tickers"]
        if lres["borrow_rates"] is not None:
            custom_borrow = lres["borrow_rates"]
        if lres["sha256"]:
            hashes["locates"] = lres["sha256"]

    if args.tc_csv:
        res = parse_per_ticker_bps_csv(Path(args.tc_csv), risk_data, ("tc_bps", "spread_bps", "tc", "cost_bps"))
        custom_tc = res["values"]
        if res["sha256"]:
            hashes["tc_csv"] = res["sha256"]

    if args.borrow_csv:
        res = parse_per_ticker_bps_csv(Path(args.borrow_csv), risk_data, ("borrow_bps", "borrow_rate", "fee_bps"))
        custom_borrow = res["values"]
        if res["sha256"]:
            hashes["borrow_csv"] = res["sha256"]

    if args.lots:
        cfg.tax.enabled = True

    if init_w is None and not args.lots and args.init_from_benchmark:
        from .data_loader import build_proxy_benchmark

        init_w = bm_w if bm_w is not None else build_proxy_benchmark(risk_data, cfg.benchmark_type, cfg.deduplicate_benchmark_cik)

    result = run_optimization(
        risk_data,
        cfg,
        initial_weights=init_w,
        benchmark_weights=bm_w,
        custom_alpha=custom_alpha,
        custom_scores=custom_scores,
        tax_lots=Path(args.lots) if args.lots else None,
        recent_loss_sales=recent_sales,
        recent_trades=recent_trades,
        custom_tc=custom_tc,
        custom_borrow=custom_borrow,
        locate_caps=locate_caps,
        recalled_tickers=recalled_tickers,
        input_sha256=hashes,
    )

    out_dir = Path(args.output) if args.output else (DEFAULT_RESULTS_DIR / result.run_id)
    saved = save_optimization_bundle(result, output_dir=out_dir)

    k = result.kpis
    print(f"Optimization Complete [{result.status}] | Solver: {result.solver_used} | Runtime: {result.solve_time_sec:.2f}s")
    print(f"Risk Model Run : {result.risk_model_run_id} (as of {result.as_of_date}, {risk_data.n_assets:,} stocks)")
    print(f"Total Vol (Ann): {k['total_vol']*100:.2f}% | Active TE: {k['active_te']*100:.2f}%" if k["active_te"] == k["active_te"] else f"Total Vol (Ann): {k['total_vol']*100:.2f}%")
    synth_tag = " [SYNTHETIC DEMO LOTS]" if k.get("is_synthetic_lots") else ""
    print(
        f"Exp Alpha (Ann): {k['expected_alpha']*100:.2f}% | Pre-Tax Net Exp Ret: {k['net_expected_return']*100:.2f}% "
        f"| One-Time Rebalance Tax Value: {k['rebalance_tax_value_bps']:+.1f} bps{synth_tag}"
    )
    print(f"1-Way Turnover : {k['turnover_1way']*100:.2f}% | Positions: {k['n_long']}L / {k['n_short']}S | Trades: {k['n_trades']}")
    print(f"IRS §1091 Audit: {'PASSED' if k['wash_sale_audit_passed'] else 'VIOLATION'} | Vol Reconcile Diff: {result.reconciliation['total_vol_abs_diff']:.2e}")
    print(f"Audit Bundle   : {saved}")
    return 0


def _cmd_frontier(args: argparse.Namespace) -> int:
    run_dir = _resolve_risk_run(args.risk_run)
    risk_data = load_risk_model(run_dir)
    cfg = _load_preset_or_default(args.preset)
    if args.nav is not None:
        cfg.nav_usd = float(args.nav)
    if args.lots:
        cfg.tax.enabled = True

    grid = generate_sweep_grid(args.sweep, args.min, args.max, args.points)
    df, _ = sweep_frontier(
        risk_data,
        cfg,
        sweep_param=args.sweep,
        values=grid,
        tax_lots=Path(args.lots) if args.lots else None,
        progress_cb=lambda m, _f: print(f"  {m}"),
    )
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
        print(f"Saved frontier CSV to {out_p}")
    else:
        print(df[["param_value", "total_vol_pct", "active_te_pct", "expected_alpha_pct", "net_tax_alpha_bps", "turnover_pct", "ex_ante_ir"]].to_string(index=False))
    return 0


def _cmd_inspect_presets(args: argparse.Namespace) -> int:
    presets = list_presets(Path(args.presets_dir) if args.presets_dir else DEFAULT_PRESETS_DIR)
    if args.json:
        print(json.dumps(presets, indent=2))
        return 0
    if not presets:
        print("No presets found.")
        return 0
    for p in presets:
        print(f"- {p['id']:26s} | {p['book_type']:16s} | {p['objective_mode']:16s} | tax={str(p['tax_enabled']):5s} | {p['description']}")
    return 0


def _cmd_transition_sweep(args: argparse.Namespace) -> int:
    import pandas as pd
    from .data_loader import build_proxy_benchmark

    run_dir = _resolve_risk_run(args.risk_run)
    risk_data = load_risk_model(run_dir)
    cfg = _load_preset_or_default(args.preset or "sma_transition")
    if args.nav is not None:
        cfg.nav_usd = float(args.nav)

    if args.lots:
        legacy_lots = pd.read_csv(Path(args.lots))
    else:
        bm = build_proxy_benchmark(risk_data, cfg.benchmark_type)
        top30 = bm.sort_values(ascending=False).head(30)
        top30 = top30 / top30.sum()
        legacy_lots = pd.DataFrame([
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
        legacy_lots.attrs["is_synthetic_demo_lots"] = True

    sweep = run_hypothetical_review_sweep(
        risk_data, cfg, legacy_lots, budgets=(0.0, 0.02, 0.05, None), years=int(args.years)
    )
    print(f"Risk Model: {risk_data.run_id} ({risk_data.as_of_date}) | Transition Sweep ({args.years} Years)")
    print(sweep.summary_df.to_string(index=False))
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sweep.paths_df.to_csv(out_p, index=False)
        print(f"Saved multi-year transition path CSV to {out_p}")
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    app_path = ROOT_DIR / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)]
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="portfolio-optimizer", description="Conic Factor-Model US Equity Portfolio Optimizer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("build-demo-risk", help="Generate a standalone synthetic (B, F, D, metadata) risk snapshot (Parquet + CSV + NPZ)")
    p_demo.add_argument("--output", help="Optional target directory (defaults to sample_risk_runs/<run_id>)")
    p_demo.add_argument("--run-id", default="demo_risk_300", help="Synthetic snapshot run ID (default: demo_risk_300)")
    p_demo.add_argument("--n-stocks", type=int, default=300, help="Number of synthetic equities (default: 300)")
    p_demo.add_argument("--as-of-date", default="2026-06-30", help="Snapshot as-of date YYYY-MM-DD")
    p_demo.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    p_demo.add_argument("--parquet-only", action="store_true", help="Skip writing CSV copies alongside Parquet")
    p_demo.set_defaults(func=_cmd_build_demo_risk)

    p_solve = sub.add_parser("solve", help="Run a portfolio optimization and write a timestamped audit bundle")
    p_solve.add_argument("--risk-run", help="Path to saved us_risk_model run directory (defaults to newest)")
    p_solve.add_argument("--preset", help="Preset name or path to JSON/YAML OptimizationConfig")
    p_solve.add_argument("--nav", type=float, help="Portfolio NAV in USD")
    p_solve.add_argument("--holdings", help="Initial holdings CSV (ticker,weight or shares)")
    p_solve.add_argument("--init-from-benchmark", action="store_true", help="Initialize portfolio weights from benchmark when no holdings/lots CSV is supplied")
    p_solve.add_argument("--benchmark", help="Custom benchmark / ETF holdings CSV")
    p_solve.add_argument("--alpha", help="Expected return alpha CSV (ticker,alpha or alpha_bps)")
    p_solve.add_argument("--scores", help="Cross-sectional score CSV for score-to-alpha scaling")
    p_solve.add_argument("--lots", help="Two-sided tax lots CSV (lot_id,ticker,side,shares,cost_basis,acquired_date)")
    p_solve.add_argument("--recent-loss-sales", help="Recent 30d loss sales CSV (ticker,sale_date)")
    p_solve.add_argument("--recent-trades", help="Recent 30d household trades CSV (ticker,trade_date,side,shares,account_type)")
    p_solve.add_argument("--locates", help="Short locate availability & recall CSV (ticker,max_short_usd/shares,recall,borrow_bps)")
    p_solve.add_argument("--restrictions", help="Restrictions CSV (ticker,restriction,...)")
    p_solve.add_argument("--tc-csv", help="Custom per-ticker linear TC CSV")
    p_solve.add_argument("--borrow-csv", help="Custom per-ticker short borrow rate CSV")
    p_solve.add_argument("--output", help="Output directory for audit bundle")
    p_solve.set_defaults(func=_cmd_solve)

    p_fr = sub.add_parser("frontier", help="Sweep efficient frontier / trade-off curve")
    p_fr.add_argument("--risk-run", help="Path to saved us_risk_model run directory (defaults to newest)")
    p_fr.add_argument("--preset", help="Preset name or path to JSON/YAML OptimizationConfig")
    p_fr.add_argument("--nav", type=float, help="Portfolio NAV in USD")
    p_fr.add_argument("--lots", help="Optional tax lots CSV")
    p_fr.add_argument("--sweep", required=True, choices=list(SWEEP_PARAM_LABELS.keys()), help="Parameter to sweep")
    p_fr.add_argument("--min", type=float, required=True, help="Minimum sweep value")
    p_fr.add_argument("--max", type=float, required=True, help="Maximum sweep value")
    p_fr.add_argument("--points", type=int, default=8, help="Number of frontier grid points")
    p_fr.add_argument("--output", help="Optional CSV output path")
    p_fr.set_defaults(func=_cmd_frontier)

    p_pr = sub.add_parser("inspect-presets", help="List available built-in strategy presets")
    p_pr.add_argument("--presets-dir", help="Optional presets directory")
    p_pr.add_argument("--json", action="store_true", help="Print JSON output")
    p_pr.set_defaults(func=_cmd_inspect_presets)

    p_tr = sub.add_parser("transition-sweep", help="Run multi-year tax transition sweep across 0%, 2%, 5%, and No-Limit gain budgets")
    p_tr.add_argument("--risk-run", help="Path to saved us_risk_model run directory (defaults to newest)")
    p_tr.add_argument("--preset", default="sma_transition", help="Transition preset (default: sma_transition)")
    p_tr.add_argument("--nav", type=float, help="Portfolio NAV in USD")
    p_tr.add_argument("--lots", help="Legacy appreciated tax lots CSV (if omitted, uses labeled synthetic 30-stock demo)")
    p_tr.add_argument("--years", type=int, default=5, help="Number of annual transition rebalances (default 5)")
    p_tr.add_argument("--output", help="Optional CSV path to write full Year x Budget trajectory")
    p_tr.set_defaults(func=_cmd_transition_sweep)

    p_ui = sub.add_parser("dashboard", help="Launch the Streamlit + Plotly Portfolio Optimizer Workbench")
    p_ui.add_argument("--port", type=int, default=8502, help="Streamlit server port (default 8502)")
    p_ui.set_defaults(func=_cmd_dashboard)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
