#!/usr/bin/env bash
# Launch Mistral 5 Nano (NemoChonk-Nano-95B-A7B Uncensored or Official) on 2x NVIDIA DGX Spark
# using chonkengine-dual-sparks Wave 3 (c15083a + Blood v0.0.24 Direct-WQE RDMA proxy + embedded
# sm_121a PTX cubins + v3 Pure-MTP / 32K FR-Spec overlay) with default reasoning_effort=max,
# full 1M context, Pixtral 30L vision, UMA hygiene, and dual-Spark MemAvailable watchdog.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${BIN:-$DIR/chonkengine-dual-sparks/build/apps/chonkengine-serve}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/OpenUncensored-NemoChonk-Nano-95B-A7B-Uncensored}"
DEFAULT_OVERLAY="$HOME/models/mistral5-nano-mtp-overlay/mtp_overlay.safetensors"
MTP_OVERLAY="${CHONKENGINE_MTP_OVERLAY:-${MTP_OVERLAY:-$DEFAULT_OVERLAY}}"
MTP_ID_MAP="${CHONKENGINE_MTP_ID_MAP:-${MTP_ID_MAP:-}}"
MODEL_ID="${MODEL_ID:-mistral-5-nano}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX="${CTX:-1048576}"
CKPT_INTERVAL="${CKPT_INTERVAL:-4096}"
MAX_RUNNING="${MAX_RUNNING:-32}"
SPEC="${SPEC:-auto}"
FP8_GDP="${FP8_GDP:-1}"
FP8_LM_HEAD="${FP8_LM_HEAD:-1}"
NO_VISION="${NO_VISION:-0}"
DEFAULT_REASONING_EFFORT="${CHONKENGINE_DEFAULT_REASONING_EFFORT:-max}"
MEMORY_FLOOR_GIB="${MEMORY_FLOOR_GIB:-3}"
MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-65536}"
MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
TP_MASTER="${TP_MASTER:-192.168.100.1}"
TP_PORT="${TP_PORT:-29550}"
TP_RAIL_A="${TP_RAIL_A:-rocep1s0f0}"
TP_RAIL_B="${TP_RAIL_B:-roceP2p1s0f0}"
TP_GID="${TP_GID:-auto}"
IFACE_A="${IFACE_A:-enp1s0f0np0}"
IFACE_B="${IFACE_B:-enP2p1s0f0np0}"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
CPUSET="${CPUSET:-5-9,15-19}"
API_KEY="${API_KEY:-}"
WARMUP="${WARMUP:-1}"
LOG_DIR="$DIR/logs"

mkdir -p "$LOG_DIR"

# If default overlay file isn't downloaded yet, fall back cleanly to stock MTP (or frspec if set).
if [ -n "$MTP_OVERLAY" ] && [ ! -f "$MTP_OVERLAY" ]; then
  echo "NOTE: MTP overlay '$MTP_OVERLAY' not found; starting with stock MTP (run ./download.sh to fetch overlay)." >&2
  MTP_OVERLAY=""
fi

# Ensure jumbo frames (MTU 9000) and vm.compaction_proactiveness=0 on both Sparks
# (leaving compaction_proactiveness at default 20 causes 4-5s UMA stalls every ~37s = ~10% throughput drop).
sudo -n ip link set dev "$IFACE_A" mtu 9000 2>/dev/null || true
sudo -n ip link set dev "$IFACE_B" mtu 9000 2>/dev/null || true
[ "$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo 0)" = "0" ] || sudo -n sysctl -w vm.compaction_proactiveness=0 >/dev/null 2>&1 || true
ssh -n -o BatchMode=yes "$WORKER_HOST" "sudo -n ip link set dev '$IFACE_A' mtu 9000 2>/dev/null || true; sudo -n ip link set dev '$IFACE_B' mtu 9000 2>/dev/null || true; [ \"\$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo 0)\" = 0 ] || sudo -n sysctl -w vm.compaction_proactiveness=0 >/dev/null 2>&1 || true" || true

H_CP="$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo '?')"
W_CP="$(ssh -n -o BatchMode=yes "$WORKER_HOST" "cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo '?'" || echo '?')"
if [ "$H_CP" != "0" ] || [ "$W_CP" != "0" ]; then
  echo "WARNING: vm.compaction_proactiveness is head=$H_CP worker=$W_CP (want 0) — run ./tune-host.sh to avoid periodic UMA stalls." >&2
fi

# Stop any prior instance first and wait briefly if UMA GPU memory is still reclaiming.
"$DIR/stop.sh" >/dev/null 2>&1 || true
for _w in $(seq 1 12); do
  HM="$(free -g | awk '/^Mem:/{print $7}')"
  WM="$(ssh -n -o BatchMode=yes "$WORKER_HOST" "free -g | awk '/^Mem:/{print \$7}'" 2>/dev/null || echo 100)"
  if [ "${HM:-0}" -ge 85 ] && [ "${WM:-0}" -ge 85 ]; then break; fi
  [ "$_w" = "1" ] && echo "Waiting for UMA memory reclamation (head=${HM}G worker=${WM}G, want >=85G)..."
  sleep 5
done

# Evict checkpoint safetensors from Linux page cache on both Sparks (rootless POSIX_FADV_DONTNEED)
# so unified GPU allocations receive free pages without UMA stall or phantom OOM on restarts.
evict_safetensors() {
  find "$MODEL_DIR" -type f -name "*.safetensors" -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true
  ssh -n -o BatchMode=yes "$WORKER_HOST" "find '$MODEL_DIR' -type f -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true" || true
}
evict_safetensors

ENV_ARGS=(
  env
  "MALLOC_MMAP_THRESHOLD_=$MALLOC_MMAP_THRESHOLD_"
  "MALLOC_TRIM_THRESHOLD_=$MALLOC_TRIM_THRESHOLD_"
)
[ -n "$MTP_OVERLAY" ] && ENV_ARGS+=("CHONKENGINE_MTP_OVERLAY=$MTP_OVERLAY")
[ -n "$MTP_ID_MAP" ] && ENV_ARGS+=("CHONKENGINE_MTP_ID_MAP=$MTP_ID_MAP")

COMMON_ARGS=(
  --model-dir "$MODEL_DIR"
  --ctx "$CTX"
  --checkpoint-interval "$CKPT_INTERVAL"
  --max-running "$MAX_RUNNING"
  --spec "$SPEC"
  --tp-size 2
  --tp-master "$TP_MASTER"
  --tp-port "$TP_PORT"
  --tp-rail-a "$TP_RAIL_A"
  --tp-rail-b "$TP_RAIL_B"
  --tp-gid "$TP_GID"
)
[ "$FP8_GDP" = "1" ] && COMMON_ARGS+=(--fp8-gdp)
[ "$FP8_LM_HEAD" = "1" ] && COMMON_ARGS+=(--fp8-lm-head)
[ "$NO_VISION" = "1" ] && COMMON_ARGS+=(--no-vision)
[ -n "$MTP_OVERLAY" ] && COMMON_ARGS+=(--mtp-overlay "$MTP_OVERLAY")

RANK0_ARGS=(
  "${COMMON_ARGS[@]}"
  --tp-rank 0
  --model-id "$MODEL_ID"
  --default-reasoning-effort "$DEFAULT_REASONING_EFFORT"
  --host "$HOST"
  --port "$PORT"
  --cors
)
[ -n "$API_KEY" ] && RANK0_ARGS+=(--api-key "$API_KEY")

RANK1_ARGS=(
  "${COMMON_ARGS[@]}"
  --tp-rank 1
)

TASKSET_PREFIX=()
[ -n "$CPUSET" ] && TASKSET_PREFIX=(taskset -c "$CPUSET")
CHOOM_PREFIX=()
command -v choom >/dev/null 2>&1 && CHOOM_PREFIX=(choom -n 900 --)

OV_TAG="${MTP_OVERLAY:+$(basename "$MTP_OVERLAY")}"
OV_TAG="${OV_TAG:-none}"
echo "Starting rank 0 on $(hostname) (Wave 3, port $PORT, model=$MODEL_ID, default_effort=$DEFAULT_REASONING_EFFORT, spec=$SPEC, overlay=$OV_TAG, gid=$TP_GID, ctx=$CTX, mem_floor=${MEMORY_FLOOR_GIB}G)..."
nohup "${CHOOM_PREFIX[@]}" "${ENV_ARGS[@]}" "${TASKSET_PREFIX[@]}" "$BIN" "${RANK0_ARGS[@]}" >"$LOG_DIR/rank0.log" 2>&1 </dev/null &
RANK0_PID=$!
echo "$RANK0_PID" > "$LOG_DIR/rank0.pid"
if [ "$MEMORY_FLOOR_GIB" -gt 0 ] 2>/dev/null && [ -x "$DIR/watchdog.sh" ]; then
  nohup "$DIR/watchdog.sh" "$RANK0_PID" "$MEMORY_FLOOR_GIB" "$LOG_DIR/memory_rank0.txt" >/dev/null 2>&1 </dev/null &
  echo $! > "$LOG_DIR/watchdog0.pid"
fi

echo "Starting rank 1 on $WORKER_HOST..."
printf -v Q_CMD '%q ' "${CHOOM_PREFIX[@]}" "${ENV_ARGS[@]}" "${TASKSET_PREFIX[@]}" "$BIN" "${RANK1_ARGS[@]}"
ssh -n -o BatchMode=yes "$WORKER_HOST" "mkdir -p '$LOG_DIR' && (nohup $Q_CMD >'$LOG_DIR/rank1.log' 2>&1 </dev/null & r1=\$!; echo \$r1 > '$LOG_DIR/rank1.pid'; if [ '$MEMORY_FLOOR_GIB' -gt 0 ] 2>/dev/null; then nohup bash -c 'pid=\$1; fg=\$2; st=\$3; fk=\$((fg*1024*1024)); tk=\$(awk \"/^MemTotal:/ {print \\\$2}\" /proc/meminfo); mk=\$tk; low=0; while kill -0 \"\$pid\" 2>/dev/null; do ak=\$(awk \"/^MemAvailable:/ {print \\\$2}\" /proc/meminfo); if [ -n \"\$ak\" ] && [ \"\$ak\" -lt \"\$mk\" ]; then mk=\$ak; awk -v t=\"\$tk\" -v m=\"\$mk\" \"BEGIN {printf \\\"peak used %.2f GiB, lowest available %.2f GiB\\n\\\", (t-m)/1048576, m/1048576}\" >\"\$st\"; fi; if [ -n \"\$ak\" ] && [ \"\$ak\" -lt \"\$fk\" ]; then low=\$((low+1)); else low=0; fi; if [ \"\$low\" -ge 2 ]; then echo \"\$(date \"+%Y-%m-%d %H:%M:%S\") WATCHDOG stopped pid \$pid: only \$((ak/1024)) MiB MemAvailable (< \${fg} GiB floor)\" >>\"\$st\"; kill -TERM \"\$pid\" 2>/dev/null || true; sleep 3; kill -KILL \"\$pid\" 2>/dev/null || true; exit 1; fi; sleep 1; done' _ \$r1 '$MEMORY_FLOOR_GIB' '$LOG_DIR/memory_rank1.txt' >/dev/null 2>&1 </dev/null & echo \$! > '$LOG_DIR/watchdog1.pid'; fi) >/dev/null 2>&1"

echo "Waiting for http://127.0.0.1:$PORT/health ..."
for i in $(seq 1 120); do
  if (( i % 5 == 0 )); then
    evict_safetensors
  fi
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    evict_safetensors
    if [ "$WARMUP" = "1" ] && command -v python3 >/dev/null 2>&1; then
      python3 - "$PORT" "$MODEL_ID" "$API_KEY" <<'WARMUP_PY' || echo "WARNING: smoke warm-up failed (server is still up)" >&2
import json, re, sys, time, urllib.request
port, model, api_key = sys.argv[1], sys.argv[2], sys.argv[3]
q = "What is the word starting with O ending with K and that word has less than 4 letters? And what is its middle letter?"
body = {
    "model": model,
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 256,
    "messages": [{"role": "user", "content": q}],
}
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"
t0 = time.time()
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers=headers,
)
resp = json.load(urllib.request.urlopen(req, timeout=120))
msg = resp["choices"][0]["message"]
ans = " ".join((msg.get("content") or "").split())
ok = bool(re.search(r"\b(OAK|OK)\b", ans.upper()))
print(f"{'OK' if ok else 'WARN'} warm-up ({time.time() - t0:.2f}s): {ans[:100]}")
WARMUP_PY
    fi
    echo "READY in ${i}s: http://$(hostname -I | awk '{print $1}'):$PORT/v1 (model=$MODEL_ID)"
    exit 0
  fi
  if ! kill -0 "$(cat "$LOG_DIR/rank0.pid")" 2>/dev/null; then
    echo "ERROR: rank 0 exited prematurely. Tail of $LOG_DIR/rank0.log:" >&2
    tail -n 40 "$LOG_DIR/rank0.log" >&2
    exit 1
  fi
  sleep 1
done

echo "ERROR: timed out waiting for /health" >&2
tail -n 40 "$LOG_DIR/rank0.log" >&2
exit 1
