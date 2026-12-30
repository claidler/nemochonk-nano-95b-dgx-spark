#!/usr/bin/env bash
# Fast parallel downloader for OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored (63.3 GB)
# or mistralai/NemoChonk-Nano-95B-A7B-Preview, plus svpg-labs/mistral5-nano-mtp-overlay
# (v3 zero-overhead Pure-MTP + embedded 32K FR-Spec), and 200GbE rsync to worker Spark.
set -euo pipefail

REPO="${REPO:-OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored}"
OUT_DIR="${OUT_DIR:-$HOME/models/$(basename "$REPO")}"
OVERLAY_REPO="${OVERLAY_REPO:-svpg-labs/mistral5-nano-mtp-overlay}"
OVERLAY_DIR="${OVERLAY_DIR:-$HOME/models/mistral5-nano-mtp-overlay}"
DOWNLOAD_OVERLAY="${DOWNLOAD_OVERLAY:-1}"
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

echo "Model download complete: $(du -sh "$OUT_DIR" | awk '{print $1}')"

if [ "$DOWNLOAD_OVERLAY" = "1" ]; then
  mkdir -p "$OVERLAY_DIR"
  echo "Downloading MTP v3 overlay + 32K FR-Spec from https://huggingface.co/$OVERLAY_REPO ..."
  for f in mtp_overlay.safetensors frspec_32k.bin LICENSE.md README.md; do
    echo "  -> $f"
    curl -fL --retry 5 --retry-delay 3 -C - "${AUTH_HEADER[@]}" \
      "https://huggingface.co/$OVERLAY_REPO/resolve/main/$f" -o "$OVERLAY_DIR/$f"
  done
  echo "Overlay download complete: $(du -sh "$OVERLAY_DIR" | awk '{print $1}')"
fi

if [ "$SYNC_WORKER" = "1" ] && [ -n "$WORKER_HOST" ]; then
  echo "Syncing weights to worker $WORKER_HOST:$OUT_DIR over 200GbE..."
  ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p '$OUT_DIR'"
  rsync -ah --info=progress2 "$OUT_DIR/" "$WORKER_HOST:$OUT_DIR/"
  if [ "$DOWNLOAD_OVERLAY" = "1" ] && [ -d "$OVERLAY_DIR" ]; then
    echo "Syncing MTP overlay to worker $WORKER_HOST:$OVERLAY_DIR..."
    ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p '$OVERLAY_DIR'"
    rsync -ah "$OVERLAY_DIR/" "$WORKER_HOST:$OVERLAY_DIR/"
  fi
  echo "Worker sync complete."
fi
