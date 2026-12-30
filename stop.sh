#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
LOG_DIR="$DIR/logs"

stop_local() {
  if [ -f "$LOG_DIR/watchdog0.pid" ]; then
    kill -TERM "$(cat "$LOG_DIR/watchdog0.pid")" 2>/dev/null || true
    rm -f "$LOG_DIR/watchdog0.pid"
  fi
  if [ -f "$LOG_DIR/rank0.pid" ]; then
    local pid=$(cat "$LOG_DIR/rank0.pid")
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 15); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
      kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$LOG_DIR/rank0.pid"
  fi
  pkill -x chonkengine-serve 2>/dev/null || true
}

stop_local
ssh -n -o BatchMode=yes "$WORKER_HOST" "if [ -f '$LOG_DIR/watchdog1.pid' ]; then kill -TERM \$(cat '$LOG_DIR/watchdog1.pid') 2>/dev/null || true; rm -f '$LOG_DIR/watchdog1.pid'; fi; if [ -f '$LOG_DIR/rank1.pid' ]; then pid=\$(cat '$LOG_DIR/rank1.pid'); kill -TERM \$pid 2>/dev/null || true; sleep 1; kill -KILL \$pid 2>/dev/null || true; rm -f '$LOG_DIR/rank1.pid'; fi; pkill -x chonkengine-serve 2>/dev/null || true" 2>/dev/null || true
echo "Stopped chonkengine-serve on both Sparks"
