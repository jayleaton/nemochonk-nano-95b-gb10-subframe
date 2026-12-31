#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}../subframe/testkit/src" \
python3 -m recipe_testkit cold-warm \
  --server-cmd "subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe --host 127.0.0.1 --port 18091 --max-batch-size 8 --max-context-tokens 32768 --spec-mode off --drafter none" \
  --port 18091 \
  --model nemochonk-nano-95b-a7b-subframe \
  --target candidate \
  --receipt receipts/cold-warm.json \
  --out /tmp/cold-warm.json
