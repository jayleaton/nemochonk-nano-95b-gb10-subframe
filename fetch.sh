#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODEL_REPO="${MODEL_REPO:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$MODEL_DIR"

have_weights=0
if [ -f "$MODEL_DIR/consolidated.safetensors.index.json" ] && compgen -G "$MODEL_DIR/*.safetensors" >/dev/null; then
  have_weights=1
fi
if [ "$have_weights" = "0" ]; then
  echo "downloading $MODEL_REPO into $MODEL_DIR ..."
  if command -v hf >/dev/null 2>&1; then
    hf download "$MODEL_REPO" --local-dir "$MODEL_DIR"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$MODEL_REPO" --local-dir "$MODEL_DIR"
  elif "$PYTHON" -c 'import huggingface_hub' >/dev/null 2>&1; then
    "$PYTHON" - "$MODEL_REPO" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
PY
  else
    echo "missing Hugging Face downloader (install huggingface_hub or use the hf CLI)" >&2
    exit 1
  fi
else
  echo "weights already present in $MODEL_DIR; skipping download"
fi

echo "generating tokenizer.json from Tekken v15 ..."
"$PYTHON" scripts/make_tokenizer.py --tekken "$MODEL_DIR/tekken.json" --out "$MODEL_DIR/tokenizer.json"

echo "generating tokenizer_config.json ..."
"$PYTHON" scripts/make_tokenizer_config.py --model-dir "$MODEL_DIR"

# PCA-256 LM-head shortlist sidecar (sf_pca256.bin).
# The PCA-256 shortlist idea is credited to MiaAI-Lab (NemoChonk-Engine, nc_pca256.bin);
# this clean-room implementation builds the sidecar the core loads (sf_pca256.bin).
PCA_PYTHON="${PCA_PYTHON:-$PYTHON}"
if ! "$PCA_PYTHON" -c 'import numpy' >/dev/null 2>&1; then
  for cand in python3 ../tools/bbvenv/bin/python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import numpy' >/dev/null 2>&1; then
      PCA_PYTHON="$cand"
      break
    fi
  done
fi
if ! "$PCA_PYTHON" -c 'import numpy' >/dev/null 2>&1; then
  echo "numpy is required to build the PCA-256 sidecar (pip install numpy, or set PCA_PYTHON)" >&2
  exit 1
fi
echo "building PCA-256 shortlist sidecar (sf_pca256.bin; inspired by MiaAI-Lab's nc_pca256.bin) ..."
"$PCA_PYTHON" scripts/build_pca_head.py --model-dir "$MODEL_DIR" --out "$MODEL_DIR/sf_pca256.bin"

echo "model ready in $MODEL_DIR"
