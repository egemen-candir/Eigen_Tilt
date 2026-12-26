#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$DIR/.venv/bin/python"
PORT="${1:-8501}"

echo "==> Launching EigenTilt US Equity Risk Model Workbench on http://localhost:$PORT ..."
exec "$PY" -m streamlit run "$DIR/app.py" --server.port "$PORT"
