#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python3"
fi

echo "Starting CoinCAM on 0.0.0.0:8420 (accessible from other devices on your local network)..."
exec "$PYTHON" run.py --host 0.0.0.0 --reload "$@"
