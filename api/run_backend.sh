#!/bin/bash
# The GeoSeek backend for models: the web interface's backend as its own process, with its own logs and answers.
#   api/run_backend.sh [port]          (default 8100; run from anywhere)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PORT=${1:-8100}
export GEOSEEK_UI_CONFIG=${GEOSEEK_UI_CONFIG:-$ROOT/api/config.agent.toml}
[ -f "$GEOSEEK_UI_CONFIG" ] || cp "$ROOT/api/config.agent.example.toml" "$GEOSEEK_UI_CONFIG"
[ -x "$ROOT/.venv/bin/uvicorn" ] || { echo "no .venv: run 'make setup' in $ROOT first"; exit 1; }
cd "$ROOT"
exec .venv/bin/uvicorn geoseek_ui.app:factory --factory --app-dir backend --host 127.0.0.1 --port "$PORT"
