#!/usr/bin/env bash
# Clone pinned upstream totally-tim/chonkengine-dual-sparks, apply lossless NVFP4 draft
# lm_head + reasoning_effort alias patches, build with exact IEEE FP32 CUDA flags and
# Cortex-X925 native host flags, run all 23 GPU superkernel tests, and sync to worker.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/totally-tim/chonkengine-dual-sparks.git}"
UPSTREAM_COMMIT="${UPSTREAM_COMMIT:-e51828e9}"
SRC_DIR="${SRC_DIR:-$DIR/chonkengine-dual-sparks}"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
SYNC_WORKER="${SYNC_WORKER:-1}"
JOBS="${JOBS:-16}"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone "$UPSTREAM_URL" "$SRC_DIR"
fi

cd "$SRC_DIR"
git fetch origin
git checkout -f "$UPSTREAM_COMMIT"
git reset --hard "$UPSTREAM_COMMIT"

for p in "$DIR"/patches/*.patch; do
  echo "Applying $(basename "$p")..."
  git apply "$p"
done

# IMPORTANT: Do NOT pass --use_fast_math! In isolated A/B testing on GB10 (sm_121a),
# global --use_fast_math dropped MTP acceptance from 88.5% -> 33.3% due to draft/verify drift.
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DCHONKENGINE_BUILD_TESTS=ON \
  -DCMAKE_CXX_FLAGS="-O3 -mcpu=native" \
  -DCMAKE_CUDA_FLAGS=""

cmake --build build --target test_comm_cpu test_block_verify test_superkernels chonkengine-profile chonkengine-serve -j "$JOBS"

echo "Running CPU comm, Block Verification, and GPU superkernel verification suites..."
./build/tests/test_comm_cpu
./build/tests/test_block_verify
./build/tests/test_superkernels

if [ "$SYNC_WORKER" = "1" ] && [ -n "$WORKER_HOST" ]; then
  echo "Syncing binaries to worker $WORKER_HOST..."
  ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p '$SRC_DIR/build/apps'"
  rsync -az build/apps/chonkengine-serve build/apps/chonkengine-profile "$WORKER_HOST:$SRC_DIR/build/apps/"
fi

echo "Build, superkernel verification, and worker sync complete!"
