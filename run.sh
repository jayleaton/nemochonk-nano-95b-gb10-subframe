#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL_DIR:-../models/NemoChonk-Nano-95B-A7B-Preview}"
PORT="8080"
MAX_CONTEXT_TOKENS="32768"
SPEC_MODE="mtp"
SUBFRAME_DIR="${SUBFRAME_DIR:-../subframe}"
SUBFRAME_BIN="${SUBFRAME_BIN:-$SUBFRAME_DIR/target/release/subframe}"

usage() {
  cat <<'EOF'
Usage: ./run.sh [--model PATH] [--port PORT] [--max-context-tokens N] [--spec-mode MODE]

Launches the SubFrame OpenAI-compatible server with the NemoChonk-Nano core.
Defaults: model=../models/NemoChonk-Nano-95B-A7B-Preview, port=8080,
max-context-tokens=32768, spec-mode=mtp.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:?--model requires a value}"; shift 2 ;;
    --model=*) MODEL="${1#*=}"; shift ;;
    --port) PORT="${2:?--port requires a value}"; shift 2 ;;
    --port=*) PORT="${1#*=}"; shift ;;
    --max-context-tokens) MAX_CONTEXT_TOKENS="${2:?--max-context-tokens requires a value}"; shift 2 ;;
    --max-context-tokens=*) MAX_CONTEXT_TOKENS="${1#*=}"; shift ;;
    --spec-mode) SPEC_MODE="${2:?--spec-mode requires a value}"; shift 2 ;;
    --spec-mode=*) SPEC_MODE="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ ! -x "$SUBFRAME_BIN" ]; then
  if command -v subframe >/dev/null 2>&1; then
    SUBFRAME_BIN="$(command -v subframe)"
  else
    echo "subframe binary not found at $SUBFRAME_BIN; run ./setup.sh first" >&2
    exit 1
  fi
fi
if [ ! -f "./libnemochonk_nano_subframe.so" ]; then
  echo "core library ./libnemochonk_nano_subframe.so not found; run ./setup.sh first" >&2
  exit 1
fi
if [ ! -d "$MODEL" ]; then
  echo "model directory $MODEL not found; run ./fetch.sh first" >&2
  exit 1
fi

exec "$SUBFRAME_BIN" serve \
  --manifest subframe.toml \
  --core ./libnemochonk_nano_subframe.so \
  --model "$MODEL" \
  --port "$PORT" \
  --spec-mode "$SPEC_MODE" \
  --drafter none \
  --max-batch-size 8 \
  --max-context-tokens "$MAX_CONTEXT_TOKENS"
