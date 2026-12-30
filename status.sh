#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8000}"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
echo "=== Processes ==="
pgrep -af chonkengine-serve || echo "rank 0: NOT RUNNING"
ssh -o BatchMode=yes "$WORKER_HOST" "pgrep -af chonkengine-serve || echo 'rank 1: NOT RUNNING'"
echo "=== Health & Models ==="
curl -s "http://127.0.0.1:$PORT/health" && echo "" || echo "health: unreachable"
curl -s "http://127.0.0.1:$PORT/v1/models" && echo "" || true
echo "=== UMA Memory Watchdog ==="
[ -f "$DIR/logs/memory_rank0.txt" ] && echo "rank 0: $(tail -n 1 "$DIR/logs/memory_rank0.txt")" || echo "rank 0: no stats yet"
ssh -o BatchMode=yes "$WORKER_HOST" "[ -f '$DIR/logs/memory_rank1.txt' ] && echo \"rank 1: \$(tail -n 1 '$DIR/logs/memory_rank1.txt')\" || echo 'rank 1: no stats yet'" 2>/dev/null || true
echo "=== Recent rank0 log ==="
tail -n 10 "$DIR/logs/rank0.log" 2>/dev/null || true
