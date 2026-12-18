#!/usr/bin/env bash
# Fast parallel downloader for OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored (63.3 GB)
# or mistralai/NemoChonk-Nano-95B-A7B-Preview, plus optional 200GbE rsync to worker Spark.
set -euo pipefail

REPO="${REPO:-OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored}"
OUT_DIR="${OUT_DIR:-$HOME/models/$(basename "$REPO")}"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
SYNC_WORKER="${SYNC_WORKER:-1}"
JOBS="${JOBS:-4}"
HF_TOKEN="${HF_TOKEN:-}"

mkdir -p "$OUT_DIR"

echo "Listing files for https://huggingface.co/$REPO ..."
AUTH_HEADER=()
[ -n "$HF_TOKEN" ] && AUTH_HEADER=(-H "Authorization: Bearer $HF_TOKEN")

FILES=$(curl -fsSL "${AUTH_HEADER[@]}" "https://huggingface.co/api/models/$REPO/tree/main" | python3 -c '
import json, sys
for item in json.load(sys.stdin):
    if item.get("type") == "file":
        p = item["path"]
        if p.endswith((".safetensors", ".json", ".txt", ".model")) or p == "tekken.json":
            print(p)
')

echo "Downloading $(echo "$FILES" | wc -l) files to $OUT_DIR with $JOBS parallel streams..."
export REPO OUT_DIR HF_TOKEN
echo "$FILES" | xargs -P "$JOBS" -I {} bash -c '
  f="$1"
  url="https://huggingface.co/$REPO/resolve/main/$f"
  dst="$OUT_DIR/$f"
  mkdir -p "$(dirname "$dst")"
  hdr=()
  [ -n "$HF_TOKEN" ] && hdr=(-H "Authorization: Bearer $HF_TOKEN")
  echo "  -> $f"
  curl -fL --retry 5 --retry-delay 3 -C - "${hdr[@]}" -o "$dst" "$url"
' _ {}

echo "Download complete: $(du -sh "$OUT_DIR" | awk "{print \$1}")"

if [ "$SYNC_WORKER" = "1" ] && [ -n "$WORKER_HOST" ]; then
  echo "Syncing weights to worker $WORKER_HOST:$OUT_DIR over 200GbE..."
  ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p '$OUT_DIR'"
  rsync -ah --info=progress2 "$OUT_DIR/" "$WORKER_HOST:$OUT_DIR/"
  echo "Worker sync complete."
fi
