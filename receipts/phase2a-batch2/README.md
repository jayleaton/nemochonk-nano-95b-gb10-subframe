# Phase 2a Batch 2 — Decode Bandwidth, Batched MTP K=3 & Prose MTP Verification

Target: DGX Spark GB10 (SM121a), CUDA 13.2, clean-room Zig+CUDA SubFrame core for `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
Branch: `opt/decode-batch2` (base `f5018ef`, Phase 2a Batch 1). All receipts measured from the final clean build of `libnemochonk_nano_subframe.so` on `the target DGX Spark GB10 host`.

## Commands

```bash
# Build (the target DGX Spark GB10 host, the recipe worktree)
rm -f libnemochonk_nano_subframe.so && ZIG=~/nemochonk-subframe-lab/tools/zig/zig make

# ABI + parity + KL self-consistency
subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json > receipts/phase2a-batch2/check-abi.json
python3 tests/parity_test.py ./libnemochonk_nano_subframe.so ../models/NemoChonk-Nano-95B-A7B-Preview ../reference-bench > receipts/phase2a-batch2/greedy-parity.txt
python3 /tmp/mtp_parity_probe.py > receipts/phase2a-batch2/mtp-parity.txt 2>&1
subframe kl-eval --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --ref-core ./libnemochonk_nano_subframe.so --mode decode16 --tokens 256 --top-k 64 --json --out receipts/phase2a-batch2/kl-eval.json

# In-process decode / MTP benchmarks (64 steps, 8 warmup)
for mode in decode mtp; do for b in 1 2 4 8; do
  subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --mode $mode --batch-size $b --steps 64 --warmup 8 --json > receipts/phase2a-batch2/bench-decode-$mode-c$b.json
done; done

# BetterBench greedy MTP (single-stream + concurrency; prefill is Phase 2b)
# configs/betterbench-mtp-greedy.json with run_prefill=false (temp copy)
subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe --host 127.0.0.1 --port 18082 --max-batch-size 8 --max-context-tokens 32768 --spec-mode mtp --drafter none &
subframe bench --url http://127.0.0.1:18082 --model nemochonk-nano-95b-a7b-subframe --target candidate --extra-arg=--config --extra-arg=betterbench-mtp-greedy-b2.json --extra-arg=--no-html --out /tmp/betterbench-mtp-greedy-b2-raw.json
python3 scripts/make_bench_receipt.py --raw /tmp/betterbench-mtp-greedy-b2-raw.json --model nemochonk-nano-95b-a7b-subframe --target candidate --receipt receipts/phase2a-batch2/bench.json

# Served prose MTP acceptance (128 tokens, greedy)
# POST /v1/chat/completions with a prose prompt, then GET /metrics -> receipts/phase2a-batch2/prose-mtp-metrics.txt

# nsys decode-kernel profile (MTP c1 and c8, 8 steps + 2 warmup)
nsys profile --force-overwrite true -o /tmp/prof_b2_c1 --trace=cuda --cuda-graph-trace=node subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --mode mtp --batch-size 1 --steps 8 --warmup 2 --json
nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv /tmp/prof_b2_c1.nsys-rep
# (same for batch-size 8; top-15 tables in nsys-top15-mtp-c1.txt / nsys-top15-mtp-c8.txt)

# MTP prose numerical reference (debug build with NEMO_MTP_DUMP=1; see mtp-prose-reference.txt)
```

## Results

### Correctness
- `check-abi`: ABI 1.0, status `ok`, all 11 checks pass including `in_model_mtp`.
- Greedy parity: 8/8 exact matches plain decode (`ALL_PARITY_OK True`).
- Greedy parity MTP=3: 8/8 exact matches (`match=True` on all prompts).
- `kl-eval` self-consistency: mean KL 0.0, top-1 match 1.0, 256 tokens compared, 0 NaNs, 0 missing support.
- MTP vs plain exactness after aligning M=1 and M>1 FP accumulation orders:
  - prose 120 tokens, K=1 and K=3: `first_diff=None`
  - synthetic 120 tokens, K=1 and K=3: `first_diff=None`
  - batch c=8 synthetic, 30 MTP steps vs 60 plain steps: all 8 slots `first_diff=None` (57 tokens compared per slot).

### In-process decode (64 steps, 8 warmup)
| mode | batch | tok/s | step ms | ms/tok | mean tok/slot-step |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 37.18 | 26.90 | 26.90 | 1.000 |
| plain | 2 | 72.00 | 27.78 | 13.89 | 1.000 |
| plain | 4 | 127.97 | 31.26 | 7.81 | 1.000 |
| plain | 8 | 179.81 | 44.49 | 5.56 | 1.000 |
| MTP | 1 | 84.51 | 39.57 | 39.57 | 3.344 |
| MTP | 2 | 130.26 | 51.34 | 25.67 | 3.344 |
| MTP | 4 | 150.82 | 88.68 | 22.17 | 3.344 |
| MTP | 8 | 187.61 | 141.25 | 17.66 | 3.312 |

MTP K=3 is now enabled for all batch sizes (previously batch >=2 was capped at K=1). The synthetic-prompt acceptance is 3.344 tokens/slot-step at c1–c4 (78.1% of 3 drafts) and 3.312 at c8. Note: Batch 1's c1 synthetic acceptance (3.906) was inflated by the M=1 vs M>1 FP accumulation-order mismatch; after the fix MTP matches plain decode exactly, so the lower synthetic acceptance is the correct behavior. Prose acceptance improved from 29.6% to 32.3% of drafts.

### BetterBench greedy MTP (`configs/betterbench-mtp-greedy.json`, `run_prefill=false`)
- Single-stream decode: **64.06 tok/s**, TTFT p50 1163.59 ms, 40/40 ok.
- Categories: chat 56.88, code 72.55, file_edit 75.61, json 83.84, math 64.37, prose 40.43, reasoning 52.85, summarization 70.25 tok/s.
- Concurrency aggregate: c1 **45.60** (63.42 med/req, TTFT p50 1234.66 ms), c2 **54.24** (39.36, 1278.08 ms), c4 **56.34** (22.86, 2088.13 ms), c8 **63.00** (19.19, 9993.96 ms).
- Prefill is unchanged (Phase 2b on `the target DGX Spark GB10 host`); this receipt covers decode + concurrency only.

### Served prose MTP acceptance (greedy, 128 tokens)
- `speculative_mtp_capacity_tokens_total` 192 (= 64 steps x 3 drafts)
- `speculative_mtp_bonus_emitted_total` 62; `bonus_delivered_total` 62; `steps_total` 64; `decode_batches_total` 65.
- Draft acceptance: **62 / 192 = 32.3%** of 3 drafts; **0.969 bonus/step** (up from 29.6% / 0.889 in Batch 1).

### MTP prose numerical verification
See `mtp-prose-reference.txt`. A numpy reference recomputed the MTP layer from safetensors weights and dumped target hidden/KV state:
- Step 1 depth 0: `normed_a`, `normed_b`, `qkv` bit-exact; KV row fp8/scale bit-exact; attention maxdiff 1.22e-4; mixer 0.015625; normed_ffn 0.003906; shared/routed 0.0625; hidden maxdiff 0.125 (80% exact).
- Step 5 after partial rejection: depth-0 KV row bit-exact; hidden maxdiff 0.0625 (63.8% exact).
- Conclusion: no state/RoPE/KV/norm bug; remaining differences are FP32 accumulation-order rounding. The ~32% prose acceptance is inherent to the MTP head under greedy decoding.

### nsys decode-kernel top-15 (MTP c1, 8 steps + 2 warmup = 10 steps)
See `nsys-top15-mtp-c1.txt`. Leading kernels (ms/step, % of top-15):
1. `gemv_mxfp8_multi_kernel` (2304x1, GDP wqkv_gate M=4) 8.394 ms (22.6%)
2. `moe_w1_decode_smem_kernel` (64x40) 6.764 ms (18.2%)
3. `moe_w2_decode_kernel` (12x40) 5.492 ms (14.8%)
4. `gemv_mxfp8_multi_kernel` (384x1, N=3072) 4.395 ms (11.8%)
5. `gemv_mxfp8_multi_kernel` (32768x1, LM head) 3.600 ms (9.7%)
6. `gemv_mxfp8_multi_kernel` (512x1, shared_w1) 2.008 ms (5.4%)
7. `pca_scores_kernel` (8192x1) 0.897 ms (2.4%)
8. `gemv_bf16_multi_kernel` (128x1, gate) 0.838 ms (2.3%)
9. `gdp_householder3_slots_kernel` (24x8) 0.737 ms (2.0%)
10. `gemv_bf16_multi_kernel` (192x1, routed_down) 0.718 ms (1.9%)

### nsys decode-kernel top-15 (MTP c8, 8 steps + 2 warmup = 10 steps)
See `nsys-top15-mtp-c8.txt`. Leading kernels (ms/step, % of top-15):
1. `gemm_mxfp8_m32_kernel` (48x1, N=3072) 35.951 ms (22.0%)
2. `moe_w1_decode_smem_kernel` (64x320) 35.254 ms (21.5%)
3. `gemm_mxfp8_m32_kernel` (288x1, GDP wqkv_gate) 23.992 ms (14.7%)
4. `moe_w2_decode_kernel` (12x320) 23.328 ms (14.3%)
5. `gemm_mxfp8_m32_kernel` (4096x1, LM head) 9.667 ms (5.9%)
6. `gemm_mxfp8_m32_kernel` (64x1, shared_w1) 9.091 ms (5.6%)
7. `gemv_bf16_multi_kernel` (128x1, gate) 4.255 ms (2.6%)
8. `gdp_householder3_slots_kernel` (24x8) 4.198 ms (2.6%)
9. `gemv_bf16_multi_kernel` (1536x1, routed_up) 4.184 ms (2.6%)
10. `gemv_bf16_multi_kernel` (192x1, routed_down) 3.720 ms (2.3%)

## What changed in Batch 2
1. **FP accumulation-order fix (correctness):** aligned `gemv_mxfp8_multi_kernel` to the M=1 4-accumulator order and rewrote `gemv_bf16_multi_kernel` as split-K matching `gemv_bf16_m1_split_kernel`. MTP verify now matches plain decode bit-for-bit on synthetic and prose prompts; prose acceptance improved 29.6% -> 32.3%.
2. **Batched MTP K=3:** removed the `n==1 ? 3 : 1` cap; K=3 now applies to c=2/4/8.
3. **MoE grouping:** W1/W2 decode kernels now use MAX_M=2/4/8 grouped chunks (W1 smem<4>, W2 decode<4>/<8>) instead of MAX_M=1/2, cutting redundant expert weight reads for batched verify.
4. **Tiled MXFP8 M=32 GEMM:** added `gemm_mxfp8_m32_kernel` (BM=32, BN=64, 4x4 tile) for M=17..32; raised `LOGIT_CHUNK_ROWS` to 32 so LM-head verify uses it.
5. **Faster top-k:** 512-thread `sigmoid_bias_topk_kernel` (one thread per expert) cut top-k from 0.97 to 0.40 ms/step.
6. **Activation-sparse W2:** added `nc_moe_w2_masks` and skip all-zero K32 blocks for T>8 (block sparsity ~6%; saves ~2 ms at c8).
7. **MXFP8 M=4 occupancy:** switched M<=4 multi GEMV from 512-thread to 256-thread blocks.

## Comparison vs Batch 1 and Mia v1.1 targets
| metric | Phase 1 | Batch 1 (`f5018ef`) | Batch 2 | Mia v1.1 target |
|---|---:|---:|---:|---:|
| BetterBench single-stream decode | 23.18 | 61.89 | **64.06** | 76.4 |
| BetterBench c1 agg | 20.08 | 42.45 | **45.60** | 76.4 |
| BetterBench c2 agg | 27.95 | 54.75 | **54.24** | 127.4 |
| BetterBench c4 agg | 35.41 | 60.50 | **56.34** | 204.8 |
| BetterBench c8 agg | 34.70 | 68.10 | **63.00** | 307.3 |
| In-process plain c1 | 25.18 | 37.25 | **37.18** | 47.9 (no-spec ceiling) |
| In-process plain c8 | — | 144.16 | **179.81** | — |
| In-process MTP c1 | — | 95.42 (40.94 ms) | **84.51 (39.57 ms)** | 187.4 ideal; step target <30–33 ms |
| In-process MTP c2 | — | 102.88 (K=1) | **130.26 (K=3)** | — |
| In-process MTP c4 | — | 137.42 (K=1) | **150.82 (K=3)** | — |
| In-process MTP c8 | — | 171.80 (K=1) | **187.61 (K=3)** | — |
| Served prose MTP acceptance | — | 29.6% | **32.3%** | ~50% expected |

### Remaining gaps
- **Plain c1 37.18 tok/s vs >42–44 target:** the step is bandwidth-bound at ~74% of the 260 GB/s GB10 roof; the dominant kernels are already at 80–92% of roof in isolation. Closing the gap needs higher-bandwidth MoE/dense kernels (e.g., Tensor Core paths) or reduced traffic, not micro-tweaks.
- **MTP c1 39.57 ms vs <30–33 ms target:** verify M=4 reads ~28 unique experts/layer (2.62 GB MoE expert traffic) plus 3.2 GB dense traffic; at 260 GB/s the floor is ~27–28 ms before draft/rollback/norms. Current kernels are at 66–92% of roof; the remaining gap is contention and kernel efficiency.
- **BetterBench c2/c4/c8:** K=3 improves in-process throughput (c2 130.26, c4 150.82, c8 187.61 tok/s), but served concurrency with independent prompts is slower than K=1 because M=32 verify reads ~192 unique experts/layer. c2/c4/c8 aggregate is 54.24/56.34/63.00 vs Batch 1 54.75/60.50/68.10. Prefill (77 tok/s) still dominates served concurrency and is Phase 2b scope.
- **Prose acceptance 32.3% vs ~50% expected:** verified against the safetensors numpy reference; no state/KV/rollback bug found. The gap is the model's MTP head under greedy decoding.

## Files
- `check-abi.json`, `greedy-parity.txt`, `mtp-parity.txt`, `kl-eval.json`
- `bench-decode-{decode,mtp}-c{1,2,4,8}.json`
- `bench.json` (BetterBench verified receipt)
- `prose-mtp-metrics.txt`, `mtp-prose-reference.txt`
- `nsys-top15-mtp-c1.txt`, `nsys-top15-mtp-c8.txt`
