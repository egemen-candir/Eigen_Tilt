"""Atomic timestamped optimization audit bundle writer and saved-run loader."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analytics import OptimizationResult
from .config import DEFAULT_RESULTS_DIR


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/NaN/Inf values so JSON output is strictly RFC-8259 compliant."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_optimization_bundle(
    result: OptimizationResult,
    output_dir: Path | None = None,
    results_root: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Atomically write complete timestamped optimization audit bundle to disk."""
    target_dir = Path(output_dir) if output_dir is not None else (Path(results_root) / result.run_id)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    # Write into a sibling temporary directory first, then move atomically
    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_opt_", dir=str(target_dir.parent)))
    try:
        result.weights_df.to_csv(tmp_dir / "weights.csv", index=False)
        result.trades_df.to_csv(tmp_dir / "trades.csv", index=False)

        tax_trades = result.tax_audit.get("tax_lots_trades", pd.DataFrame())
        if not isinstance(tax_trades, pd.DataFrame):
            tax_trades = pd.DataFrame()
        tax_trades.to_csv(tmp_dir / "tax_lots_trades.csv", index=False)

        lockouts = result.tax_audit.get("wash_sale_lockout_30d", pd.DataFrame())
        if not isinstance(lockouts, pd.DataFrame):
            lockouts = pd.DataFrame()
        lockouts.to_csv(tmp_dir / "wash_sale_lockout_30d.csv", index=False)

        basis_adj = result.tax_audit.get("wash_sale_basis_adjustments", pd.DataFrame())
        if not isinstance(basis_adj, pd.DataFrame):
            basis_adj = pd.DataFrame()
        basis_adj.to_csv(tmp_dir / "wash_sale_basis_adjustments.csv", index=False)

        exc_df = result.tax_audit.get("review_desk_exceptions_df", pd.DataFrame())
        if not isinstance(exc_df, pd.DataFrame):
            exc_df = pd.DataFrame()
        exc_df.to_csv(tmp_dir / "review_desk_exceptions.csv", index=False)

        result.factor_attribution_total.to_csv(tmp_dir / "attribution_factors.csv", index=False)
        result.group_attribution_total.to_csv(tmp_dir / "attribution_groups.csv", index=False)
        if not result.factor_attribution_active.empty:
            result.factor_attribution_active.to_csv(tmp_dir / "attribution_factors_active.csv", index=False)
        result.sector_exposures.to_csv(tmp_dir / "sector_exposures.csv", index=False)
        result.style_exposures.to_csv(tmp_dir / "style_exposures.csv", index=False)
        result.constraints_report.to_csv(tmp_dir / "constraints_report.csv", index=False)
        result.summary_table.to_csv(tmp_dir / "summary_table.csv", index=False)

        tax_summary = {
            k: v
            for k, v in result.tax_audit.items()
            if k not in ("tax_lots_trades", "wash_sale_lockout_30d", "wash_sale_basis_adjustments", "review_desk_exceptions_df")
        }

        summary_payload = _sanitize_json(
            {
                "run_id": result.run_id,
                "timestamp_utc": result.timestamp_utc,
                "risk_model_run_id": result.risk_model_run_id,
                "as_of_date": result.as_of_date,
                "solver": {
                    "status": result.status,
                    "solver_used": result.solver_used,
                    "solve_time_sec": result.solve_time_sec,
                    "used_elastic_relaxation": result.used_elastic_relaxation,
                    "wash_sale_passes": result.wash_sale_passes,
                },
                "kpis": result.kpis,
                "reconciliation": result.reconciliation,
                "tax_audit": tax_summary,
                "diagnostics": result.diagnostics,
                "warnings": result.warnings,
                "config": result.config.to_dict(),
            }
        )
        (tmp_dir / "summary.json").write_text(
            json.dumps(summary_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_dir.rename(target_dir)
        os.chmod(target_dir, 0o755)
        return target_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def list_saved_opt_runs(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[dict[str, Any]]:
    """List saved optimization bundles ordered newest-first."""
    results_dir = Path(results_dir)
    if not results_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for p in sorted(results_dir.iterdir(), reverse=True):
        sf = p / "summary.json"
        if p.is_dir() and sf.exists():
            try:
                info = json.loads(sf.read_text(encoding="utf-8"))
                info["path"] = str(p)
                runs.append(info)
            except Exception:
                continue
    return runs


def load_saved_opt_run(run_dir: str | Path) -> dict[str, Any]:
    """Load summary JSON and tabular CSV artifacts of a saved optimization run for side-by-side comparison."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    def _read_opt_csv(name: str) -> pd.DataFrame:
        p = run_dir / name
        if p.exists() and p.stat().st_size > 2:
            try:
                return pd.read_csv(p)
            except Exception:
                return pd.DataFrame()
        return pd.DataFrame()

    return {
        "summary": summary,
        "weights": _read_opt_csv("weights.csv"),
        "trades": _read_opt_csv("trades.csv"),
        "tax_lots_trades": _read_opt_csv("tax_lots_trades.csv"),
        "wash_sale_lockout_30d": _read_opt_csv("wash_sale_lockout_30d.csv"),
        "attribution_factors": _read_opt_csv("attribution_factors.csv"),
        "attribution_groups": _read_opt_csv("attribution_groups.csv"),
        "sector_exposures": _read_opt_csv("sector_exposures.csv"),
        "style_exposures": _read_opt_csv("style_exposures.csv"),
        "constraints_report": _read_opt_csv("constraints_report.csv"),
        "summary_table": _read_opt_csv("summary_table.csv"),
    }
