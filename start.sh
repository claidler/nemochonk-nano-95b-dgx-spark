#!/usr/bin/env bash
# Launch Mistral 5 Nano (NemoChonk-Nano-95B-A7B Uncensored or Official) on 2x NVIDIA DGX Spark
# using chonkengine-dual-sparks (TP=2 over dual-rail 200GbE ConnectX-7 RoCEv2)
# with MSE-clipped NVFP4 (GDP + Shared Experts + MTP draft), T<=32 MoE/WideRes concurrency,
# dynamic per-request MTP depth, auto-nomtp at B>=16, bit-exact LBF12 + Sparse-W2, Q6 lm_head/DSA/DenseFFN, and default max thinking.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${BIN:-$DIR/chonkengine-dual-sparks/build/apps/chonkengine-serve}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/OpenUncensored-NemoChonk-Nano-95B-A7B-Uncensored}"
MODEL_ID="${MODEL_ID:-mistral-5-nano}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX="${CTX:-1048576}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
CKPT_INTERVAL="${CKPT_INTERVAL:-4096}"
MAX_RUNNING="${MAX_RUNNING:-32}"
SPEC="${SPEC:-auto}"
MTP_DRAFTS="${MTP_DRAFTS:-3}"
FP8_GDP="${FP8_GDP:-1}"
FP8_LM_HEAD="${FP8_LM_HEAD:-1}"
NO_VISION="${NO_VISION:-0}"
DEFAULT_REASONING_EFFORT="${CHONKENGINE_DEFAULT_REASONING_EFFORT:-max}"
NVFP4_DRAFT_HEAD="${CHONKENGINE_NVFP4_DRAFT_HEAD:-1}"
NVFP4_MTP_LAYER="${CHONKENGINE_NVFP4_MTP_LAYER:-1}"
NVFP4_GDP="${CHONKENGINE_NVFP4_GDP:-1}"
NVFP4_SHARED="${CHONKENGINE_NVFP4_SHARED:-1}"
NVFP4_TRUNK_MAX_T="${CHONKENGINE_NVFP4_TRUNK_MAX_T:-4}"
MOE_DECODE_MAX_T="${CHONKENGINE_MOE_DECODE_MAX_T:-32}"
AUTO_DYNAMIC_MTP="${CHONKENGINE_AUTO_DYNAMIC_MTP:-1}"
DYN_POLICY="${CHONKENGINE_DYN_POLICY:-mbx}"
DYN_GREEDY="${CHONKENGINE_DYN_GREEDY:-1}"
BLOCK_VERIFY="${CHONKENGINE_BLOCK_VERIFY:-1}"
AUTO_NOMTP_MIN_B="${CHONKENGINE_AUTO_NOMTP_MIN_B:-17}"
EXTRA_B_BUCKETS="${CHONKENGINE_EXTRA_B_BUCKETS:-2}"
MOE_PREFILL_W2COL="${CHONKENGINE_MOE_PREFILL_W2COL:-1}"
MOE_SINGLE_W2="${CHONKENGINE_MOE_SINGLE_W2:-1}"
MEMORY_FLOOR_GIB="${MEMORY_FLOOR_GIB:-3}"
MTP_SHORTLIST="${CHONKENGINE_MTP_SHORTLIST:-65536}"
MTP_SHORTLIST_FP8="${CHONKENGINE_MTP_SHORTLIST_FP8:-0}"
LBF12="${CHONKENGINE_LBF12:-1}"
SPARSE_W2="${CHONKENGINE_SPARSE_W2:-1}"
SPARSE_W2_MAX_CNT="${CHONKENGINE_SPARSE_W2_MAX_CNT:-32}"
SPARSE_W2_BATCH="${CHONKENGINE_SPARSE_W2_BATCH:-6}"
SPARSE_W2_THRESH="${CHONKENGINE_SPARSE_W2_THRESH:-0.01}"
Q6_LM_HEAD="${CHONKENGINE_Q6_LM_HEAD:-1}"
Q6_TRUNK="${CHONKENGINE_Q6_TRUNK:-1}"
Q6_MAX_T="${CHONKENGINE_Q6_MAX_T:-4}"
Q2_LM_HEAD="${CHONKENGINE_Q2_LM_HEAD:-1}"
Q2_LM_HEAD_BF16="${CHONKENGINE_Q2_LM_HEAD_BF16:-1}"
Q2_MMA="${CHONKENGINE_Q2_MMA:-1}"
Q2_ZERO_LOGITS="${CHONKENGINE_Q2_ZERO_LOGITS:-1}"
Q2_LM_HEAD_MAX_T="${CHONKENGINE_Q2_LM_HEAD_MAX_T:-16}"
Q2_LM_HEAD_MARGIN="${CHONKENGINE_Q2_LM_HEAD_MARGIN:-10.0}"
MAIN_STREAM_PRIO="${CHONKENGINE_MAIN_STREAM_PRIO:-1}"
MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-65536}"
MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
TP_MASTER="${TP_MASTER:-192.168.100.1}"
TP_PORT="${TP_PORT:-29550}"
TP_RAIL_A="${TP_RAIL_A:-rocep1s0f0}"
TP_RAIL_B="${TP_RAIL_B:-roceP2p1s0f0}"
TP_GID="${TP_GID:-3}"
IFACE_A="${IFACE_A:-enp1s0f0np0}"
IFACE_B="${IFACE_B:-enP2p1s0f0np0}"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
CPUSET="${CPUSET:-5-9,15-19}"
API_KEY="${API_KEY:-}"
WARMUP="${WARMUP:-1}"
LOG_DIR="$DIR/logs"

mkdir -p "$LOG_DIR"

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

# Auto-probe live RoCEv2 IPv4 GID index per box (can shift e.g. 3 -> 4 after reboot/link flap); falls back to TP_GID.
GID_PROBE='hca=$1; ifc=$2; p=/sys/class/infiniband/$hca/ports/1; best=""
for i in $(ls "$p/gids" 2>/dev/null | sort -n); do
  g=$(cat "$p/gids/$i" 2>/dev/null); t=$(cat "$p/gid_attrs/types/$i" 2>/dev/null); n=$(cat "$p/gid_attrs/ndevs/$i" 2>/dev/null)
  case "$g" in 0000:0000:0000:0000:0000:ffff:*) case "$t" in *v2*)
    [ "$n" = "$ifc" ] && { echo "$i"; exit 0; }; [ -z "$best" ] && best=$i;; esac;; esac
done; [ -n "$best" ] && echo "$best"; true'
HEAD_GID="$(bash -c "$GID_PROBE" _ "$TP_RAIL_A" "$IFACE_A" 2>/dev/null || true)"
WORKER_GID="$(ssh -n -o BatchMode=yes "$WORKER_HOST" "bash -c $(printf '%q' "$GID_PROBE") _ $(printf '%q' "$TP_RAIL_A") $(printf '%q' "$IFACE_A")" 2>/dev/null || true)"
HEAD_GID="${HEAD_GID:-$TP_GID}"
WORKER_GID="${WORKER_GID:-$TP_GID}"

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
  "CHONKENGINE_DEFAULT_REASONING_EFFORT=$DEFAULT_REASONING_EFFORT"
  "CHONKENGINE_NVFP4_DRAFT_HEAD=$NVFP4_DRAFT_HEAD"
  "CHONKENGINE_NVFP4_MTP_LAYER=$NVFP4_MTP_LAYER"
  "CHONKENGINE_NVFP4_GDP=$NVFP4_GDP"
  "CHONKENGINE_NVFP4_SHARED=$NVFP4_SHARED"
  "CHONKENGINE_NVFP4_TRUNK_MAX_T=$NVFP4_TRUNK_MAX_T"
  "CHONKENGINE_MOE_DECODE_MAX_T=$MOE_DECODE_MAX_T"
  "CHONKENGINE_AUTO_DYNAMIC_MTP=$AUTO_DYNAMIC_MTP"
  "CHONKENGINE_DYN_POLICY=$DYN_POLICY"
  "CHONKENGINE_DYN_GREEDY=$DYN_GREEDY"
  "CHONKENGINE_BLOCK_VERIFY=$BLOCK_VERIFY"
  "CHONKENGINE_AUTO_NOMTP_MIN_B=$AUTO_NOMTP_MIN_B"
  "CHONKENGINE_MTP_SHORTLIST=$MTP_SHORTLIST"
  "CHONKENGINE_MTP_SHORTLIST_FP8=$MTP_SHORTLIST_FP8"
  "CHONKENGINE_LBF12=$LBF12"
  "CHONKENGINE_SPARSE_W2=$SPARSE_W2"
  "CHONKENGINE_W1_SCALE_S2=${CHONKENGINE_W1_SCALE_S2:-1}"
  "CHONKENGINE_W2_SCALE_S2=${CHONKENGINE_W2_SCALE_S2:-1}"
  "CHONKENGINE_KL_ARB=${CHONKENGINE_KL_ARB:-1}"
  "CHONKENGINE_Q2_MAX_CANDS=${CHONKENGINE_Q2_MAX_CANDS:-128}"
  "CHONKENGINE_SAM_LOOKUP=${CHONKENGINE_SAM_LOOKUP:-1}"
  "CHONKENGINE_MOE_PREFILL_SPARSE_MAX_T=${CHONKENGINE_MOE_PREFILL_SPARSE_MAX_T:-32}"
  "CHONKENGINE_LOOKUP_TUNE=${CHONKENGINE_LOOKUP_TUNE:-1}"
  "CHONKENGINE_MTP_DRAFT_TEMP_SCALE=${CHONKENGINE_MTP_DRAFT_TEMP_SCALE:-1.50}"
  "CHONKENGINE_MTP_DRAFT_MIN_P=${CHONKENGINE_MTP_DRAFT_MIN_P:-0.05}"
  "CHONKENGINE_LOOKUP_MAX_K=${CHONKENGINE_LOOKUP_MAX_K:-15}"
  "CHONKENGINE_GDP_FUSED_CONV=${CHONKENGINE_GDP_FUSED_CONV:-1}"
  "CHONKENGINE_MOE_PREFILL_K128=${CHONKENGINE_MOE_PREFILL_K128:-1}"
  "CHONKENGINE_DSA_FAST=${CHONKENGINE_DSA_FAST:-1}"
  "CHONKENGINE_DSA_U8=${CHONKENGINE_DSA_U8:-1}"
  "CHONKENGINE_SPARSE_W2_MAX_CNT=$SPARSE_W2_MAX_CNT"
  "CHONKENGINE_SPARSE_W2_BATCH=$SPARSE_W2_BATCH"
  "CHONKENGINE_SPARSE_W2_THRESH=$SPARSE_W2_THRESH"
  "CHONKENGINE_Q6_LM_HEAD=$Q6_LM_HEAD"
  "CHONKENGINE_Q6_TRUNK=$Q6_TRUNK"
  "CHONKENGINE_Q6_MAX_T=$Q6_MAX_T"
  "CHONKENGINE_Q2_LM_HEAD=$Q2_LM_HEAD"
  "CHONKENGINE_Q2_LM_HEAD_BF16=$Q2_LM_HEAD_BF16"
  "CHONKENGINE_Q2_MMA=$Q2_MMA"
  "CHONKENGINE_Q2_ZERO_LOGITS=$Q2_ZERO_LOGITS"
  "CHONKENGINE_Q2_LM_HEAD_MAX_T=$Q2_LM_HEAD_MAX_T"
  "CHONKENGINE_Q2_LM_HEAD_MARGIN=$Q2_LM_HEAD_MARGIN"
  "CHONKENGINE_MAIN_STREAM_PRIO=$MAIN_STREAM_PRIO"
  "CHONKENGINE_EXTRA_B_BUCKETS=$EXTRA_B_BUCKETS"
  "CHONKENGINE_MOE_PREFILL_W2COL=$MOE_PREFILL_W2COL"
  "CHONKENGINE_MOE_SINGLE_W2=$MOE_SINGLE_W2"
  "CHONKENGINE_SAM_BLOCK_IMG=${CHONKENGINE_SAM_BLOCK_IMG:-1}"
  "CHONKENGINE_SAM_COUNTER=${CHONKENGINE_SAM_COUNTER:-1}"
  "MALLOC_MMAP_THRESHOLD_=$MALLOC_MMAP_THRESHOLD_"
  "MALLOC_TRIM_THRESHOLD_=$MALLOC_TRIM_THRESHOLD_"
)

COMMON_ARGS=(
  --model-dir "$MODEL_DIR"
  --ctx "$CTX"
  --prefill-chunk "$PREFILL_CHUNK"
  --checkpoint-interval "$CKPT_INTERVAL"
  --max-running "$MAX_RUNNING"
  --spec "$SPEC"
  --mtp-drafts "$MTP_DRAFTS"
  --tp-size 2
  --tp-master "$TP_MASTER"
  --tp-port "$TP_PORT"
  --tp-rail-a "$TP_RAIL_A"
  --tp-rail-b "$TP_RAIL_B"
)
[ "$FP8_GDP" = "1" ] && COMMON_ARGS+=(--fp8-gdp)
[ "$FP8_LM_HEAD" = "1" ] && COMMON_ARGS+=(--fp8-lm-head)
[ "$NO_VISION" = "1" ] && COMMON_ARGS+=(--no-vision)

RANK0_ARGS=(
  "${COMMON_ARGS[@]}"
  --tp-rank 0
  --tp-gid "$HEAD_GID"
  --model-id "$MODEL_ID"
  --host "$HOST"
  --port "$PORT"
  --cors
)
[ -n "$API_KEY" ] && RANK0_ARGS+=(--api-key "$API_KEY")

RANK1_ARGS=(
  "${COMMON_ARGS[@]}"
  --tp-rank 1
  --tp-gid "$WORKER_GID"
)

TASKSET_PREFIX=()
[ -n "$CPUSET" ] && TASKSET_PREFIX=(taskset -c "$CPUSET")
CHOOM_PREFIX=()
command -v choom >/dev/null 2>&1 && CHOOM_PREFIX=(choom -n 900 --)

echo "Starting rank 0 on $(hostname) (port $PORT, model=$MODEL_ID, default_effort=$DEFAULT_REASONING_EFFORT, nvfp4=draft:$NVFP4_DRAFT_HEAD/mtp:$NVFP4_MTP_LAYER/gdp:$NVFP4_GDP/sh:$NVFP4_SHARED, lbf12=$LBF12, sw2=$SPARSE_W2/$SPARSE_W2_MAX_CNT/b$SPARSE_W2_BATCH/t$SPARSE_W2_THRESH, w2col=$MOE_PREFILL_W2COL/single:$MOE_SINGLE_W2, q6=$Q6_LM_HEAD/$Q6_TRUNK/t$Q6_MAX_T, q2=$Q2_LM_HEAD/bf16:$Q2_LM_HEAD_BF16/mma:$Q2_MMA/zl:$Q2_ZERO_LOGITS/t$Q2_LM_HEAD_MAX_T, dsa_u8=${CHONKENGINE_DSA_U8:-1}, prio=$MAIN_STREAM_PRIO, sl=$MTP_SHORTLIST/fp8:$MTP_SHORTLIST_FP8, spec=$SPEC/$MTP_DRAFTS, bv=$BLOCK_VERIFY, dyn=$AUTO_DYNAMIC_MTP/$DYN_POLICY/g:$DYN_GREEDY, gid=$HEAD_GID/$WORKER_GID, chunk=$PREFILL_CHUNK, bkt=$EXTRA_B_BUCKETS, nomtp_b=$AUTO_NOMTP_MIN_B, mem_floor=${MEMORY_FLOOR_GIB}G)..."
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
  # Keep shards out of Linux page cache while weights load so post-load KV/graph allocations see free UMA pages.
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
