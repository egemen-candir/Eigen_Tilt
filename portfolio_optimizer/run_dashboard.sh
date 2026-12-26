#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$DIR/.venv/bin/python"
PORT="${1:-8502}"

echo "==> Launching US Equity Portfolio Optimizer Workbench on http://localhost:$PORT ..."
exec "$PY" -m streamlit run "$DIR/app.py" --server.port "$PORT"
