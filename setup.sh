#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

SUBFRAME_REPO="${SUBFRAME_REPO:-https://github.com/jayleaton/subframe}"
# Standard build/serve pins SubFrame bacc93dee20f7613695ee3f79427a5ff0659ab1f.
# scripts/rc-gate.sh requires jayleaton/subframe with PR #71 + PR #72 merged
# (combined commit 5348d367829d2540d5a0421d50228bfb772c5772) because bacc93d's
# kl-eval lacks --release-matrix and --precision-matrix. Point SUBFRAME_DIR or
# SUBFRAME_BIN at an RC-capable build when running scripts/rc-gate.sh.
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
echo "note: standard build/serve uses SubFrame bacc93d; scripts/rc-gate.sh requires PR #71 + PR #72 (combined commit 5348d367)."
