#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$DIR/.venv/bin/python"

echo "==> [1/3] Incrementally ingesting US equity market, fundamental & short-interest data..."
"$PY" -m us_risk_model.cli ingest --lookback-years 3 --workers 24

echo "==> [2/3] Building cross-sectional fundamental factor risk model (B, F, D) + OOS validation..."
"$PY" -m us_risk_model.cli build

echo "==> [3/3] Launching Streamlit Risk Model Workbench..."
exec "$PY" -m streamlit run "$DIR/app.py" --server.port 8501
