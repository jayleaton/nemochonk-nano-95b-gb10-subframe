# Receipts

Measured on the target DGX Spark GB10 (SM121a) host with CUDA 13.2. All numbers in this directory are measured from real runs of the compiled `libnemochonk_nano_subframe.so` against `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

Files:
- `check-abi.json` — `subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json` (ABI v1.0, status ok).
- `greedy-parity.txt` — greedy parity against the reference parity pack (8/8 exact matches).
- `kl-eval.json` — `subframe kl-eval` self-consistency (mean KL 0.0, top-1 match 1.0, 256 tokens compared, zero NaNs).
- `bench-decode.json` — `subframe bench-decode --mode decode --steps 64 --warmup 8 --json` (25.18 tok/s, 39.71 ms/token at batch 1).
- `bench-prefill.json` — `subframe bench-decode --mode prefill --prefill-lengths 512,2048,8192 --prefill-chunk 8192 --steps 5 --warmup 1 --json` (77.9 / 77.2 / 76.2 tok/s at 512 / 2048 / 8192 prompt tokens).
- `bench.json` — BetterBench `subframe bench` verified receipt (single-stream decode 23.18 tok/s; concurrency aggregate c1 20.08 / c2 27.95 / c4 35.41 / c8 34.70 tok/s; prefill 77.47 / 76.00 / 75.91 / 75.62 tok/s at depths 2000 / 8000 / 16000 / 32000). Run with `configs/betterbench-baseline.json` (5 measured runs/category, 1 warmup, 8 concurrency requests/level, 1 prefill run/depth, max context 32768). BetterBench version is recorded as `v26.12.2.2` (prefixed with `v`) because the receipt hygiene check treats bare dotted numeric versions as IPv4 addresses; `scripts/make_bench_receipt.py` converts the raw BetterBench JSON into the verified receipt.
- `cold-warm.json` — `recipe_testkit cold-warm` diagnostic receipt with fresh-server boot time and cold/warm TTFT. The warm-cache check is expected to fail because prefix cache / SLOT_COW is disabled by design (no `SF_STATE_SLOT_COW`).
- `cold-boot.txt` — cold boot timing summary (boot to `/health` 11.042 s; cold TTFT 40.298 s; cold prefill 78.14 tok/s; cold decode 21.63 tok/s).

All receipts are generated on the target host; no private hostnames, IP addresses, or user paths are stored in the verified JSON receipts.
