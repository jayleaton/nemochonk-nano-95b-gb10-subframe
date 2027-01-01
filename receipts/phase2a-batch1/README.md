# Phase 2a Batch 1 — Decode, Concurrency & MTP Speculative Drafting Hill-Climb

Target: DGX Spark GB10 (SM121a), CUDA 13.2, clean-room Zig+CUDA SubFrame core for `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
Branch: `opt/decode-batch1` (base `e2d5f66`). All receipts measured from the final clean build of `libnemochonk_nano_subframe.so`.

## Commands

```bash
# Build (the target DGX Spark GB10 host, the recipe worktree)
rm -f libnemochonk_nano_subframe.so && ZIG=~/nemochonk-subframe-lab/tools/zig/zig make

# ABI + parity + KL self-consistency
subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json
python3 tests/parity_test.py ./libnemochonk_nano_subframe.so ../models/NemoChonk-Nano-95B-A7B-Preview ../reference-bench
python3 /tmp/mtp_parity_probe.py
subframe kl-eval --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --ref-core ./libnemochonk_nano_subframe.so --mode decode16 --tokens 256 --top-k 64 --json --out receipts/phase2a-batch1/kl-eval.json

# In-process decode / MTP benchmarks
for mode in decode mtp; do for b in 1 2 4 8; do
  subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --mode $mode --batch-size $b --steps 64 --warmup 8 --json > receipts/phase2a-batch1/bench-decode-$mode-c$b.json
done; done

# BetterBench greedy MTP (server with spec-mode mtp, drafter none)
export PATH="$HOME/nemochonk-subframe-lab/subframe/target/release:$HOME/nemochonk-subframe-lab/tools/bbvenv/bin:$PATH"
export PYTHONPATH="$HOME/nemochonk-subframe-lab/subframe/testkit/src"
subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe --host 127.0.0.1 --port 18080 --max-batch-size 8 --max-context-tokens 32768 --spec-mode mtp --drafter none &
subframe bench --url http://127.0.0.1:18080 --model nemochonk-nano-95b-a7b-subframe --target candidate --extra-arg=--config --extra-arg=configs/betterbench-mtp-greedy.json --extra-arg=--no-html --out /tmp/betterbench-mtp-greedy-raw.json
python3 scripts/make_bench_receipt.py --raw /tmp/betterbench-mtp-greedy-raw.json --model nemochonk-nano-95b-a7b-subframe --target candidate --receipt receipts/phase2a-batch1/bench.json

# Cold boot / cold-warm diagnostic
python3 -m recipe_testkit cold-warm --server-cmd "subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe --host 127.0.0.1 --port 18091 --max-batch-size 8 --max-context-tokens 32768 --spec-mode mtp --drafter none" --port 18091 --model nemochonk-nano-95b-a7b-subframe --target candidate --receipt receipts/phase2a-batch1/cold-warm.json --out /tmp/cold-warm-mtp.json

# nsys decode-kernel profile
nsys profile --force-overwrite true -o /tmp/prof_final --trace=cuda --cuda-graph-trace=node subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --mode mtp --batch-size 1 --steps 8 --warmup 2 --json
nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv /tmp/prof_final.nsys-rep
python3 /tmp/nsys_top15.py /tmp/prof_final.sqlite 8
```

## Results

### Correctness
- `check-abi`: ABI 1.0, status `ok`, all checks pass including `in_model_mtp`.
- Greedy parity: 8/8 exact matches plain decode and 8/8 with MTP=3 (`ALL_PARITY_OK True`).
- `kl-eval` self-consistency: mean KL 0.0, top-1 match 1.0, 256 tokens compared, 0 NaNs, 0 missing support.

### In-process decode (64 steps, 8 warmup)
| mode | batch | tok/s | step ms | ms/tok | mean tok/slot-step |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 37.25 | 26.85 | 26.85 | 1.0 |
| plain | 2 | 66.38 | 30.13 | 15.07 | 1.0 |
| plain | 4 | 109.14 | 36.65 | 9.16 | 1.0 |
| plain | 8 | 144.16 | 55.49 | 6.94 | 1.0 |
| MTP | 1 | 95.42 | 40.94 | 10.48 | 3.906 |
| MTP | 2 | 102.88 | 38.88 | 9.72 | 2.000 |
| MTP | 4 | 137.42 | 58.21 | 7.28 | 2.000 |
| MTP | 8 | 171.80 | 93.13 | 5.82 | 2.000 |

MTP graphs replayed/step: 2.0. Synthetic-prompt acceptance ramps up over longer runs; for batch 1 (K=3) the measured mean is 3.906 tokens/slot-step (bonus 2.906/step, 96.9% of 3 drafts); for batch >=2 (K=1) mean is 2.000 (bonus 1.0/step).

### BetterBench greedy MTP (`configs/betterbench-mtp-greedy.json`)
- Single-stream decode: **61.89 tok/s**, TTFT p50 1151.92 ms, 40/40 ok.
- Categories: chat 54.77, code 71.71, file_edit 72.93, json 81.08, math 64.62, prose 38.91, reasoning 56.32, summarization 68.58 tok/s.
- Concurrency aggregate: c1 **42.45** (59.67 med/req, TTFT p50 1223.93 ms), c2 **54.75** (39.32, 1276.57 ms), c4 **60.50** (24.02, 1431.70 ms), c8 **68.10** (18.16, 9964.22 ms).
- Prefill: 2000 **77.55** tok/s (TTFT p50 19613.93 ms), 8000 **76.55** (77285.78 ms), 16000 **76.34** (157669.64 ms), 32000 **76.30** (310432.05 ms).
- Served greedy MTP acceptance (prose request, 128 tokens): bonus_emitted 56 / 63 steps = **0.889 bonus/step**; capacity 189 = 63*3, so **29.6% of 3 drafts** accepted; bonus_delivered 55.

### Cold boot
- Boot to `/health` 200: **11.042 s**; health probe 1.46 ms.
- Cold request (3155 prompt tokens, 32 completion): TTFT **40.2825 s**, prefill **78.32 tok/s**, decode **43.44 tok/s**, cached 0.
- Warm check fails as designed (no prefix cache / SLOT_COW); diagnostic retained in `cold-warm.json`.

### nsys decode-kernel top-15 (MTP batch 1, 8 steps)
See `nsys-top15.txt`. Total decode kernel time 424.270 ms (sum of overlapping kernel durations); top-15 sum 386.352 ms = 91.1% of total. Leading kernels:
1. `moe_w2_decode_kernel` 87.137 ms (10.892 ms/step, 21.3% of top-25)
2. `gemv_mxfp8_multi_kernel` (1152x1) 81.290 ms (10.161 ms/step, 19.9%)
3. `moe_w1_decode_reg_kernel` 60.866 ms (7.608 ms/step, 14.9%)
4. `gemv_mxfp8_multi_kernel` (192x1) 40.247 ms (5.031 ms/step, 9.8%)
5. `gemv_mxfp8_multi_kernel` (16384x1) 35.192 ms (4.399 ms/step, 8.6%)

## Comparison vs Phase 1 and Mia v1.1 targets
| metric | Phase 1 | This batch | Mia v1.1 target |
|---|---:|---:|---:|
| BetterBench single-stream decode | 23.18 | **61.89** | 76.4 |
| BetterBench c1 agg | 20.08 | **42.45** | 76.4 |
| BetterBench c2 agg | 27.95 | **54.75** | 127.4 |
| BetterBench c4 agg | 35.41 | **60.50** | 204.8 |
| BetterBench c8 agg | 34.70 | **68.10** | 307.3 |
| In-process plain c1 | 25.18 | **37.25** | no-spec ceiling 47.9 |
| In-process MTP c1 | — | **95.42** | MTP=3 ideal 187.4 |
| In-process MTP c8 | — | **171.80** | — |
| Prefill (2000/8000/16000/32000) | 77.47/76.00/75.91/75.62 | **77.55/76.55/76.34/76.30** | — |
| Cold boot to /health | 11.042 s | **11.042 s** | — |

GB10 roofline DRAM reference: 260.3 GB/s. The in-process MTP c1/c8 numbers exceed the no-spec ceiling (47.9 tok/s) and approach the MTP=3 ideal (187.4 tok/s) on the synthetic benchmark; served BetterBench remains below Mia v1.1 targets due to decode step time (~95–105 ms at n=8), MTP acceptance, and prefill/scheduler overhead.

## Top Batch 2 bottlenecks
1. **Prefill TTFT / scheduling**: prefill is ~76–78 tok/s; cold TTFT is 40.3 s for 3155 tokens and c8 TTFT p50 is 9.96 s. Prefill steps (~0.7 s for 45 tokens, ~4.8 s for 315 tokens) dominate scheduler step-duration sums and stagger concurrency.
2. **Prose MTP acceptance (~29.6%)**: natural-language acceptance is ~0.889 bonus/step (0.284 of 3 drafts). PCA shortlist is not the bottleneck (identical acceptance with PCA on/off/full LM head); the MTP head itself limits prose acceptance.
3. **w2 / MXFP8 bandwidth gaps**: `moe_w2_decode_kernel` (21.3%) and `gemv_mxfp8_multi_kernel` (19.9% + 9.8% + 8.6%) dominate. Register-cached split-K w2 and rpw2 MXFP8 GEMV improved bandwidth but broke coding_fib parity (FP accumulation order), so they were reverted.
4. **Compute-bound norm/attention kernels**: `wide_write_dual_read_rmsnorm` (1.7%, 0.851 ms/step), `gdp_householder3_slots` (1.7%, 0.856 ms/step), and attention remain compute-bound; further gains need parity-safe restructuring.
5. **Graph capture / batch-size variation**: served c8 decode steps are ~95–105 ms; short-context draft/verify graphs are now pre-captured for n=1..8 in `coreWarmup`, but long-context graphs still capture on demand and prefill steps inflate scheduler telemetry.

## Files
- `check-abi.json`, `greedy-parity.txt`, `kl-eval.json`
- `bench-decode-{decode,mtp}-c{1,2,4,8}.json`
- `bench.json` (BetterBench verified receipt)
- `cold-warm.json`, `cold-boot.txt`
- `nsys-top15.txt`
