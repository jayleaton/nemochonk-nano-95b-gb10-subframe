#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

SUBFRAME_REPO="${SUBFRAME_REPO:-https://github.com/jayleaton/subframe}"
SUBFRAME_REF="${SUBFRAME_REF:-bacc93dee20f7613695ee3f79427a5ff0659ab1f}"
SUBFRAME_DIR="${SUBFRAME_DIR:-../subframe}"
ZIG="${ZIG:-zig}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
SM="${SM:-121}"
OPTIMIZE="${OPTIMIZE:-ReleaseFast}"

for tool in git cargo "$ZIG" "$NVCC"; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "missing required tool: $tool" >&2
    exit 1
  fi
done

if [ ! -d "$SUBFRAME_DIR/.git" ]; then
  echo "cloning SubFrame into $SUBFRAME_DIR ..."
  git clone "$SUBFRAME_REPO" "$SUBFRAME_DIR"
fi
git -C "$SUBFRAME_DIR" fetch --all --tags
git -C "$SUBFRAME_DIR" checkout --detach "$SUBFRAME_REF"

echo "building subframe (cargo build --release) ..."
(cd "$SUBFRAME_DIR" && cargo build --release)

echo "building libnemochonk_nano_subframe.so (Zig + CUDA sm_${SM}) ..."
make ZIG="$ZIG" NVCC="$NVCC" SM="$SM" OPTIMIZE="$OPTIMIZE"

echo "done: $SUBFRAME_DIR/target/release/subframe and ./libnemochonk_nano_subframe.so"
