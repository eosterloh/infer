#!/usr/bin/env bash
# Fallback non-systemd launcher for engine.serve (use if systemd --user is unavailable).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LAUNCHER="$REPO_ROOT/deploy/launch-infer-serve.sh"
STATE_DIR="${INFER_STATE_DIR:-$HOME/infer-endpoint}"
PID_FILE="$STATE_DIR/infer-serve.pid"
LOG_FILE="${INFER_LOG_FILE:-$STATE_DIR/serve.log}"

cmd="${1:-start}"

is_running() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

case "$cmd" in
  start)
    if is_running; then
      echo "infer-serve already running (pid $(cat "$PID_FILE"))"
      exit 0
    fi
    mkdir -p "$STATE_DIR"
    nohup "$LAUNCHER" >> "$LOG_FILE" 2>&1 < /dev/null &
    pid=$!
    echo "$pid" > "$PID_FILE"
    echo "started infer-serve via nohup (pid $pid, log $LOG_FILE)"
    ;;
  stop)
    if ! is_running; then
      echo "infer-serve is not running"
      rm -f "$PID_FILE"
      exit 0
    fi
    pid="$(cat "$PID_FILE")"
    kill -TERM "$pid"
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    rm -f "$PID_FILE"
    echo "stopped infer-serve (pid $pid)"
    ;;
  status)
    if is_running; then
      echo "running (pid $(cat "$PID_FILE"))"
      exit 0
    fi
    echo "stopped"
    exit 1
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  *)
    echo "usage: $0 {start|stop|status|restart}" >&2
    exit 2
    ;;
esac
