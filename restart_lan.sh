#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIG_FILE="$SCRIPT_DIR/lan.config"
HOST="0.0.0.0"
PORT="8420"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Creating default lan.config at $CONFIG_FILE..."
  cat <<'EOF' > "$CONFIG_FILE"
# Local LAN server configuration (gitignored - edit for your machine)
# Use 0.0.0.0 to listen on all interfaces, or set a specific LAN IP (e.g. 192.168.1.50)
HOST=0.0.0.0
PORT=8420
EOF
fi

while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
  line="${raw_line%$'\r'}"
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  [[ -z "$line" || "$line" == \#* ]] && continue
  [[ "$line" != *=* ]] && continue

  key="${line%%=*}"
  val="${line#*=}"
  key="${key%"${key##*[![:space:]]}"}"
  val="${val#"${val%%[![:space:]]*}"}"
  val="${val%"${val##*[![:space:]]}"}"

  case "$key" in
    HOST) [[ -n "$val" ]] && HOST="$val" ;;
    PORT) [[ -n "$val" ]] && PORT="$val" ;;
  esac
done < "$CONFIG_FILE"

stop_port() {
  local port="$1"
  local pids=""
  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
  elif command -v ss >/dev/null 2>&1; then
    pids="$(ss -lptn "sport = :$port" 2>/dev/null | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | sort -u || true)"
  elif command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
    sleep 1
    return 0
  fi

  if [[ -n "$pids" ]]; then
    local pid ppid pcmd
    for pid in $pids; do
      ppid="$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
      if [[ -n "$ppid" && "$ppid" != "1" ]]; then
        pcmd="$(ps -o args= -p "$ppid" 2>/dev/null || true)"
        if [[ "$pcmd" == *"run.py"* || "$pcmd" == *"uvicorn"* ]]; then
          kill "$ppid" 2>/dev/null || true
        fi
      fi
      kill "$pid" 2>/dev/null || true
    done
    sleep 1
  fi
}

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python3"
fi

echo "Stopping any running CoinCAM server on port ${PORT}..."
stop_port "$PORT"

echo "Starting CoinCAM at http://${HOST}:${PORT} (LAN access, auto-reload enabled, no new browser tab)..."
exec "$PYTHON" run.py --host "$HOST" --port "$PORT" --reload --no-browser "$@"
