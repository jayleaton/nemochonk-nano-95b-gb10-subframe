#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="${BETTERBENCH_BIN_DIR:-../tools/bbvenv/bin}:$PATH"
pkill -x subframe 2>/dev/null || true
sleep 1
mkdir -p ../logs
nohup subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe --host 127.0.0.1 --port 18080 --max-batch-size 8 --max-context-tokens 32768 --spec-mode off --drafter none > ../logs/serve-bench.log 2>&1 &
echo $! > /tmp/serve-bench.pid
ready=0
for i in $(seq 1 300); do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18080/health || true)
  if [ "$code" = "200" ]; then ready=1; break; fi
  sleep 1
done
if [ "$ready" != "1" ]; then
  echo "server did not become ready" >&2
  tail -20 ../logs/serve-bench.log >&2
  exit 1
fi
subframe bench --url http://127.0.0.1:18080 --model nemochonk-nano-95b-a7b-subframe --target candidate \
  --extra-arg=--config --extra-arg=configs/betterbench-baseline.json \
  --extra-arg=--no-html \
  --out /tmp/betterbench-raw.json
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}../subframe/testkit/src" \
python3 scripts/make_bench_receipt.py \
  --raw /tmp/betterbench-raw.json \
  --model nemochonk-nano-95b-a7b-subframe \
  --target candidate \
  --receipt receipts/bench.json
pkill -x subframe 2>/dev/null || true
