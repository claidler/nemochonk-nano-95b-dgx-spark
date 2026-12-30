#!/usr/bin/env bash
# Clone pinned upstream totally-tim/chonkengine-dual-sparks (Wave 3 / Blood rewrite @ c15083a),
# apply recipe patches, build with Blood v0.0.24 Direct-WQE RDMA proxy + host accelerator (when
# available, or C++ fallback + 58 embedded sm_121a Blood PTX cubins), run ctest, and sync to worker.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/totally-tim/chonkengine-dual-sparks.git}"
UPSTREAM_COMMIT="${UPSTREAM_COMMIT:-c15083a}"
SRC_DIR="${SRC_DIR:-$DIR/chonkengine-dual-sparks}"
WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
SYNC_WORKER="${SYNC_WORKER:-1}"
JOBS="${JOBS:-16}"
USE_BLOOD="${CHONKENGINE_USE_BLOOD:-auto}"

export PATH="$HOME/.blood/bin:$HOME/.blood:/usr/local/cuda/bin:$PATH"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone "$UPSTREAM_URL" "$SRC_DIR"
fi

cd "$SRC_DIR"
git fetch origin
git checkout -f "$UPSTREAM_COMMIT"
git reset --hard "$UPSTREAM_COMMIT"

shopt -s nullglob
for p in "$DIR"/patches/*.patch; do
  echo "Applying $(basename "$p")..."
  git apply "$p"
done
shopt -u nullglob

CMAKE_BLOOD_ARGS=()
if [ "$USE_BLOOD" = "0" ] || [ "$USE_BLOOD" = "OFF" ]; then
  CMAKE_BLOOD_ARGS=(-DCHONKENGINE_USE_BLOOD=OFF)
elif command -v blood >/dev/null 2>&1; then
  if [ -z "${BLOOD_CC:-}" ]; then
    if command -v clang-19 >/dev/null 2>&1; then
      export BLOOD_CC=clang-19
    elif command -v clang >/dev/null 2>&1; then
      export BLOOD_CC=clang
    fi
  fi
  if [ -n "${BLOOD_CC:-}" ]; then
    echo "Using Blood ($(blood --version | head -n 1)) with BLOOD_CC=$BLOOD_CC"
    CMAKE_BLOOD_ARGS=(-DCHONKENGINE_USE_BLOOD=ON)
  else
    echo "Blood found but clang not installed; falling back to -DCHONKENGINE_USE_BLOOD=OFF (embedded Blood PTX cubins still active)"
    CMAKE_BLOOD_ARGS=(-DCHONKENGINE_USE_BLOOD=OFF)
  fi
else
  echo "Blood not installed; using C++ fallback (58 embedded sm_121a Blood PTX cubins remain active)"
  CMAKE_BLOOD_ARGS=(-DCHONKENGINE_USE_BLOOD=OFF)
fi

rm -rf build
cmake --preset spark-dev "${CMAKE_BLOOD_ARGS[@]}" -DCMAKE_CXX_FLAGS="-O3 -mcpu=native"
cmake --build --preset spark-dev -j "$JOBS"

echo "Running Wave 3 ctest verification suite (CPU + GPU superkernels + lowbit + e2m3 + moe_prefill + gdp_wave3 + block_verify)..."
ctest --preset spark-dev --output-on-failure

if [ "$SYNC_WORKER" = "1" ] && [ -n "$WORKER_HOST" ]; then
  echo "Syncing binaries to worker $WORKER_HOST..."
  ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p '$SRC_DIR/build/apps'"
  rsync -az build/apps/chonkengine-serve build/apps/chonkengine-bench build/apps/chonkengine-profile "$WORKER_HOST:$SRC_DIR/build/apps/"
fi

echo "Build, ctest verification, and worker sync complete!"
