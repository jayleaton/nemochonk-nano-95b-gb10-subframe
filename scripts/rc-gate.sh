#!/usr/bin/env bash
# Run the SubFrame release-candidate gate against this recipe checkout.
# Steps: subframe kl-eval --release-matrix, subframe gate --release-candidate --kl-receipt,
# subframe bench-decode --verify-kl-receipt, and recipe_testkit publish-check --history.
# All defaults are relative to this checkout; override with flags or environment variables.
set -euo pipefail
cd "$(dirname "$0")/.."

SUBFRAME_BIN="${SUBFRAME_BIN:-../subframe/target/release/subframe}"
SUBFRAME_REPO="${SUBFRAME_REPO:-../subframe}"
MODEL_DIR="${MODEL_DIR:-../models/NemoChonk-Nano-95B-A7B-Preview}"
CORE_LIB="${CORE_LIB:-./libnemochonk_nano_subframe.so}"
MODEL_NAME="${MODEL_NAME:-nemochonk-nano-95b-a7b-subframe}"
OUT_DIR="${OUT_DIR:-receipts/release-v2-lossless}"
PRECISION_MATRIX="${PRECISION_MATRIX:-$OUT_DIR/precision-matrix.json}"
REF_LOGITS="${REF_LOGITS:-}"
REF_URL="${REF_URL:-}"
REF_MODEL="${REF_MODEL:-}"
TOKENS_FILE="${TOKENS_FILE:-$OUT_DIR/tokens.json}"
SEED="${SEED:-5929916125316268364}"
PORT="${PORT:-18080}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-32768}"
SPEC_MODE="${SPEC_MODE:-mtp}"
LONG_CONTEXT="${LONG_CONTEXT:-8192}"
GPU_SKU="${GPU_SKU:-GB10}"
DEV_MODE="${DEV_MODE:-0}"
PUBLISH_REPO="${PUBLISH_REPO:-.}"
HASHES="${HASHES:-}"
HEAD_JSON="${HEAD_JSON:-}"
SERVER_LOG="${SERVER_LOG:-${TMPDIR:-/tmp}/rc-gate-server.log}"

usage() {
  cat <<'EOF'
Usage: scripts/rc-gate.sh [options]

Required (one of):
  --ref-logits PATH          Normalized independent reference logits JSON
  --ref-url URL --ref-model ID   Live independent reference server

Options:
  --tokens-file PATH         Token IDs JSON (default: receipts/release-v2-lossless/tokens.json)
  --precision-matrix PATH    Precision audit JSON (default: receipts/release-v2-lossless/precision-matrix.json)
  --out DIR                  Receipt/output dir (default: receipts/release-v2-lossless)
  --subframe-bin PATH        SubFrame binary (default: ../subframe/target/release/subframe)
  --subframe-repo PATH       SubFrame repo with testkit/src (default: ../subframe)
  --model PATH               Model weights dir (default: ../models/NemoChonk-Nano-95B-A7B-Preview)
  --core PATH                Core library (default: ./libnemochonk_nano_subframe.so)
  --model-name NAME          Served model name (default: nemochonk-nano-95b-a7b-subframe)
  --hashes PATH              Pre-generated hashes table (default: generated from server)
  --head JSON                Receipt header JSON (default: generated)
  --port PORT                Candidate server port (default: 18080)
  --long-context N           Long-context probe length (default: 8192)
  --publish-repo PATH        Git checkout scanned by publish-check --history (default: .)
  -h, --help                 Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --ref-logits) REF_LOGITS="$2"; shift 2 ;;
    --ref-url) REF_URL="$2"; shift 2 ;;
    --ref-model) REF_MODEL="$2"; shift 2 ;;
    --tokens-file) TOKENS_FILE="$2"; shift 2 ;;
    --precision-matrix) PRECISION_MATRIX="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --subframe-bin) SUBFRAME_BIN="$2"; shift 2 ;;
    --subframe-repo) SUBFRAME_REPO="$2"; shift 2 ;;
    --model) MODEL_DIR="$2"; shift 2 ;;
    --core) CORE_LIB="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --hashes) HASHES="$2"; shift 2 ;;
    --head) HEAD_JSON="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --long-context) LONG_CONTEXT="$2"; shift 2 ;;
    --publish-repo) PUBLISH_REPO="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -x "$SUBFRAME_BIN" ] || { echo "subframe binary not executable: $SUBFRAME_BIN" >&2; exit 2; }

preflight_help() {
  local name="$1" flag="$2" help
  help="$("$SUBFRAME_BIN" "$name" --help 2>&1)" || {
    echo "subframe $name --help failed; RC gating requires jayleaton/subframe with PR #71 + PR #72 merged (combined commit 5348d367) or SUBFRAME_BIN pointing to an RC-capable build" >&2
    exit 2
  }
  if ! grep -Fq -- "$flag" <<<"$help"; then
    echo "subframe $name --help lacks $flag; RC gating requires jayleaton/subframe with PR #71 + PR #72 merged (combined commit 5348d367) or SUBFRAME_BIN pointing to an RC-capable build" >&2
    exit 2
  fi
}
preflight_help kl-eval --release-matrix
preflight_help kl-eval --precision-matrix
preflight_help gate --release-candidate
preflight_help bench-decode --verify-kl-receipt
[ -f "$CORE_LIB" ] || { echo "core library not found: $CORE_LIB" >&2; exit 2; }
[ -d "$MODEL_DIR" ] || { echo "model directory not found: $MODEL_DIR" >&2; exit 2; }
[ -f "$TOKENS_FILE" ] || { echo "tokens file not found: $TOKENS_FILE" >&2; exit 2; }
[ -f "$PRECISION_MATRIX" ] || { echo "precision matrix not found: $PRECISION_MATRIX" >&2; exit 2; }
if [ -n "$REF_URL" ]; then
  [ -n "$REF_MODEL" ] || { echo "--ref-url requires --ref-model" >&2; exit 2; }
  REF_ARGS=(--ref-url "$REF_URL" --ref-model "$REF_MODEL")
elif [ -n "$REF_LOGITS" ]; then
  [ -f "$REF_LOGITS" ] || { echo "ref logits not found: $REF_LOGITS" >&2; exit 2; }
  REF_ARGS=(--ref-logits "$REF_LOGITS")
else
  echo "provide --ref-logits PATH or --ref-url URL --ref-model ID" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
KL_RECEIPT="$OUT_DIR/kl_rc_receipt.json"

echo "[rc-gate] kl-eval --release-matrix"
"$SUBFRAME_BIN" kl-eval \
  --manifest subframe.toml \
  --core "$CORE_LIB" \
  --model "$MODEL_DIR" \
  --tokens-file "$TOKENS_FILE" \
  --seed "$SEED" \
  --release-matrix \
  --top-k 64 \
  "${REF_ARGS[@]}" \
  --precision-matrix "$PRECISION_MATRIX" \
  --out "$KL_RECEIPT"

CAND_URL="http://127.0.0.1:$PORT"
SERVER_PID=""
stop_server() {
  if [ -n "${SERVER_PID:-}" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT

if [ -x ./run.sh ]; then
  SUBFRAME_BIN="$SUBFRAME_BIN" ./run.sh --model "$MODEL_DIR" --port "$PORT" \
    --max-context-tokens "$MAX_CONTEXT_TOKENS" --spec-mode "$SPEC_MODE" > "$SERVER_LOG" 2>&1 &
else
  "$SUBFRAME_BIN" serve --manifest subframe.toml --core "$CORE_LIB" --model "$MODEL_DIR" \
    --port "$PORT" --spec-mode "$SPEC_MODE" --drafter none --max-batch-size 8 \
    --max-context-tokens "$MAX_CONTEXT_TOKENS" > "$SERVER_LOG" 2>&1 &
fi
SERVER_PID=$!
for _ in $(seq 1 1800); do
  if curl -fsS --max-time 2 "$CAND_URL/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "candidate server exited before becoming healthy; see $SERVER_LOG" >&2
    tail -50 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  sleep 1
done
curl -fsS --max-time 2 "$CAND_URL/health" >/dev/null 2>&1 || { echo "candidate server did not become healthy" >&2; exit 1; }

if [ -z "$HASHES" ]; then
  HASHES="$OUT_DIR/gates/hashes.json"
  mkdir -p "$(dirname "$HASHES")"
  PYTHONPATH="$SUBFRAME_REPO/testkit/src" python3 - "$CAND_URL" "$MODEL_NAME" "$HASHES" <<'PY'
import json, pathlib, sys
from recipe_testkit.client import Client
from recipe_testkit.gates import hashes as H
url, model, out_path = sys.argv[1:4]
table = H.sample_table()
client = Client(url, model)
for name, row in table["expected"]["*"].items():
    cases = [("greedy", table["greedy_seed"], False)] + [("sampled", s, True) for s in table["seeds"]]
    sampled_hashes = []
    for mode, seed, sampled in cases:
        reply = client.post(*H.request(table, name, seed, sampled), stream=False)
        got = reply.token_hash()
        if not got:
            raise SystemExit(f"hash capture failed for {name} {mode} seed {seed}: {reply.error or 'no token hash'}")
        if mode == "greedy":
            row["greedy"] = got
        else:
            sampled_hashes.append(got)
    row["sampled"] = sampled_hashes
pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out_path).write_text(json.dumps(table, indent=2) + "\n")
print(f"wrote {out_path}")
PY
fi

if [ -z "$HEAD_JSON" ]; then
  HEAD_JSON="$(python3 - "$MODEL_NAME" "$GPU_SKU" "$DEV_MODE" <<'PY'
import json, sys
model, sku, dev = sys.argv[1], sys.argv[2], sys.argv[3].lower() in ("1", "true", "yes")
print(json.dumps({
    "kit": "subframe-0.1",
    "dev": dev,
    "recipe": model,
    "machine": {"gpu_sku": sku, "gpu_count": 1, "card_topology": "single"},
}))
PY
)"
fi

echo "[rc-gate] gate --release-candidate --kl-receipt"
"$SUBFRAME_BIN" gate --release-candidate \
  --testkit-dir "$SUBFRAME_REPO/testkit/src" \
  --url "$CAND_URL" \
  --model "$MODEL_NAME" \
  --hashes "$HASHES" \
  --long-context "$LONG_CONTEXT" \
  --mmlu testkit:mmlu200 \
  --grounded testkit:office-grounded \
  --tool-chains testkit:office-tools \
  --kl-receipt "$KL_RECEIPT" \
  --head "$HEAD_JSON" \
  --receipt "$OUT_DIR/gate_rc.json"

# Free the server's GPU memory before the in-process bench-decode step.
stop_server

echo "[rc-gate] bench-decode --verify-kl-receipt"
"$SUBFRAME_BIN" bench-decode \
  --manifest subframe.toml \
  --core "$CORE_LIB" \
  --model "$MODEL_DIR" \
  --mode decode \
  --batch-size 1 \
  --prompt-tokens 64 \
  --steps 64 \
  --warmup 8 \
  --profile \
  --json \
  --verify-kl-receipt "$KL_RECEIPT" > "$OUT_DIR/bench_decode_rc.json"

echo "[rc-gate] publish-check --history"
PYTHONPATH="$SUBFRAME_REPO/testkit/src" python3 -m recipe_testkit publish-check --history "$PUBLISH_REPO"

echo "[rc-gate] PASS; receipts in $OUT_DIR"
