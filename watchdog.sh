#!/usr/bin/env bash
# UMA MemAvailable safety watchdog for NVIDIA DGX Spark (inspired by prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark).
# Stops chonkengine-serve cleanly before unified-memory exhaustion can hard-freeze a Spark.
# Usage: watchdog.sh <server_pid> <floor_gib> <stats_file>
set -uo pipefail
pid="${1:?pid}"
floor_gib="${2:-3}"
stats="${3:?stats file}"

[ "$floor_gib" -gt 0 ] 2>/dev/null || exit 0
floor_kb=$(( floor_gib * 1024 * 1024 ))
total_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
min_kb=$total_kb
low=0

while kill -0 "$pid" 2>/dev/null; do
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if [ -n "$avail_kb" ] && [ "$avail_kb" -lt "$min_kb" ]; then
    min_kb=$avail_kb
    awk -v t="$total_kb" -v m="$min_kb" \
      'BEGIN {printf "peak used %.2f GiB, lowest available %.2f GiB\n", (t-m)/1048576, m/1048576}' >"$stats"
  fi
  if [ -n "$avail_kb" ] && [ "$avail_kb" -lt "$floor_kb" ]; then
    low=$((low + 1))
  else
    low=0
  fi
  if [ "$low" -ge 2 ]; then
    echo "$(date '+%Y-%m-%d %H:%M:%S') WATCHDOG stopped pid $pid: only $((avail_kb / 1024)) MiB MemAvailable (< ${floor_gib} GiB floor)" >>"$stats"
    kill -TERM "$pid" 2>/dev/null || true
    sleep 3
    kill -KILL "$pid" 2>/dev/null || true
    exit 1
  fi
  sleep 1
done
