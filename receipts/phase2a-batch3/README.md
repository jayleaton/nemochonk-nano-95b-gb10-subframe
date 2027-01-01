# Phase 2a Batch 3 — Integrated Fast Prefill + Decode/MTP

Target: DGX Spark GB10 (SM121a), clean-room Zig+CUDA SubFrame core for `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
Branch: `opt/integrated-decode-batch3` (merge of `opt/decode-batch2` `47e77c39` and `opt/prefill-batch1` `8958599c`). All receipts measured from the final clean build of `libnemochonk_nano_subframe.so` on `the target DGX Spark GB10 host`.

## Commands

```bash
# Build (the target DGX Spark GB10 host, the recipe worktree)
rm -f libnemochonk_nano_subframe.so && ZIG=~/nemochonk-subframe-lab/tools/zig/zig make

# ABI + parity + KL self-consistency
subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json > receipts/phase2a-batch3/check-abi.json
python3 tests/parity_test.py ./libnemochonk_nano_subframe.so ../models/NemoChonk-Nano-95B-A7B-Preview ../reference-bench > receipts/phase2a-batch3/greedy-parity.txt
python3 /tmp/mtp_parity_probe.py > receipts/phase2a-batch3/mtp-parity.txt 2>&1
subframe kl-eval --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --ref-core ./libnemochonk_nano_subframe.so --mode decode16 --tokens 256 --top-k 64 --json --out receipts/phase2a-batch3/kl-eval.json

# In-process decode / MTP benchmarks (64 steps, 8 warmup)
for mode in decode mtp; do for b in 1 2 4 8; do
  subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --mode $mode --batch-size $b --steps 64 --warmup 8 --json > receipts/phase2a-batch3/bench-decode-$mode-c$b.json
done; done

# In-process prefill benchmark (chunk 8192)
subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --mode prefill --prefill-lengths 2048,4096,8192,16384,32768 --prefill-chunk 8192 --steps 1 --warmup 0 --json > receipts/phase2a-batch3/bench-decode-prefill.json

# Served prose MTP acceptance (128 tokens, greedy)
python3 /tmp/long_prose_acc.py > receipts/phase2a-batch3/prose-mtp-metrics.txt 2>&1

# BetterBench greedy MTP full suite (single-stream + concurrency + prefill)
export PATH=~/nemochonk-subframe-lab/tools/bbvenv/bin:$PATH
subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe --host 127.0.0.1 --port 18082 --max-batch-size 8 --max-context-tokens 32768 --spec-mode mtp --drafter none &
subframe bench --url http://127.0.0.1:18082 --model nemochonk-nano-95b-a7b-subframe --target candidate --extra-arg=--config --extra-arg=configs/betterbench-mtp-greedy.json --extra-arg=--no-html --out /tmp/betterbench-b3-final-raw.json
PYTHONPATH=~/nemochonk-subframe-lab/subframe/testkit/src python3 scripts/make_bench_receipt.py --raw /tmp/betterbench-b3-final-raw.json --model nemochonk-nano-95b-a7b-subframe --target candidate --receipt receipts/phase2a-batch3/bench.json

# nsys decode-kernel profiles (MTP c1 and c8, 8 steps isolated by steps=1 vs steps=9 subtraction)
# (top-15 tables in nsys-top15-mtp-c1.txt / nsys-top15-mtp-c8.txt)
```

## Correctness gates

- `check-abi`: ABI 1.0, status `ok`, all 11 checks pass including `in_model_mtp`.
- Greedy parity plain decode: 8/8 exact matches (`ALL_PARITY_OK True`).
- Greedy parity MTP=3: 8/8 exact matches (`match=True` on all prompts).
- `kl-eval` self-consistency: mean KL 0.0, peak KL 0.0, top-1 match 1.0, 256 tokens compared, 0 NaNs, 0 missing support.
- Served prose MTP acceptance (105-token prompt, 128 generated tokens): 36.6% of 3 drafts, 1.097 bonus/step, mean step 40.5 ms.

## In-process prefill (bench-decode, chunk 8192)

| Prompt tokens | tok/s | TTFT ms | Mia v1.1 target | Delta |
|---:|---:|---:|---:|---:|
| 2048 | 4905.86 | 417.46 | n/a | n/a |
| 4096 | 5570.09 | 735.36 | 5464 | +106.09 (+1.9%) |
| 8192 | 6012.42 | 1362.51 | 5739 | +273.42 (+4.8%) |
| 16384 | 5899.12 | 2777.36 | n/a | n/a |
| 32768 | 5755.14 | 5693.69 | 5612.5 | +142.64 (+2.5%) |

## In-process decode / MTP (64 steps, 8 warmup)

| mode | batch | tok/s | step ms | mean tok/slot-step | Mia v1.1 target |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 36.93 | 27.07 | 1.000 | — |
| plain | 2 | 70.80 | 28.25 | 1.000 | — |
| plain | 4 | 129.41 | 30.91 | 1.000 | — |
| plain | 8 | 229.74 | 34.82 | 1.000 | — |
| MTP | 1 | 110.40 | 35.67 | 3.9375 | 76.4 |
| MTP | 2 | 175.19 | 44.59 | 3.90625 | 127.4 |
| MTP | 4 | 216.94 | 54.45 | 2.953125 | 204.8 |
| MTP | 8 | 380.18 | 62.14 | 2.953125 | 307.3 |

All four in-process MTP targets are beaten.

## BetterBench greedy MTP full suite

- Single-stream decode: **55.0 tok/s**, TTFT p50 133.7 ms, 40/40 ok.
- Categories: chat 45.1, code 47.4, file_edit 54.0, json 61.5, math 63.6, prose 40.2, reasoning 58.5, summarization 55.8 tok/s.
- Concurrency aggregate: c1 **48.6** (47.4 med/req), c2 **99.0** (51.3), c4 **159.3** (48.9), c8 **173.7** (34.1) tok/s.
- Prefill: 2000 **4420** tok/s, 8000 **5694**, 16000 **5787**, 32000 **5832**.
- BetterBench greedy concurrency remains below Mia v1.1's sampling targets (76.4 / 127.4 / 204.8 / 307.3 tok/s); the core's in-process MTP targets are met.

## nsys decode-kernel top-15 (MTP c1, 8 steps)

```
per-step decode kernel time (ms/step), 8 steps, total 39.49 ms/step
rank kernel                                               grid  block   inst  total_ms   ms/step      %
   1 void gemv_mxfp8_multi_kernel<(int)4, (bool)0       2304x1    256   32.0    67.117     8.390  21.2%
   2 void moe_w1_decode_smem_kernel<(int)4>(const        64x40    256   28.0    44.368     5.546  14.0%
   3 void moe_w2_decode_kernel<(int)4>(const __nv        12x40    512   28.0    41.734     5.217  13.2%
   4 void gemv_mxfp8_multi_kernel<(int)4, (bool)0        384x1    256   72.0    35.686     4.461  11.3%
   5 void gemv_mxfp8_multi_kernel<(int)4, (bool)1      32768x1    256    1.0    29.048     3.631   9.2%
   6 void gemv_mxfp8_multi_kernel<(int)4, (bool)0        512x1    256   28.0    16.507     2.063   5.2%
   7 pca_scores_kernel(const float *, const unsig       8192x1    256    3.0     7.614     0.952   2.4%
   8 void gemv_bf16_multi_kernel<(int)8, (int)4,         768x1    256   28.0     6.586     0.823   2.1%
   9 void gemv_bf16_multi_kernel<(int)8, (int)4,         512x1    256   28.0     6.227     0.778   2.0%
  10 void gemv_mxfp8_m1_kernel<(bool)0>(const __n        384x1    256   10.0     5.707     0.713   1.8%
  11 void gemv_bf16_multi_kernel<(int)4, (int)4,        1536x1    256   28.0     5.692     0.712   1.8%
  12 void gemv_mxfp8_multi_kernel<(int)4, (bool)0       1536x1    256    4.0     5.672     0.709   1.8%
  13 void wide_write_dual_read_rmsnorm_kernel<(in          4x1    512   72.0     5.425     0.678   1.7%
  14 gdp_householder3_slots_kernel(const __nv_bfl         24x8    256   64.0     5.266     0.658   1.7%
  15 void gemv_mxfp8_multi_kernel<(int)4, (bool)0        576x1    256    8.0     4.766     0.596   1.5%
```

## nsys decode-kernel top-15 (MTP c8, 8 steps)

```
per-step decode kernel time (ms/step), 8 steps, total 50.90 ms/step
rank kernel                                               grid  block   inst  total_ms   ms/step      %
   1 cutlass3x_sm120_bstensorop_s16832gemm_block_        1x144    384   32.0    76.925     9.616  18.9%
   2 moe_w2_fp4_kernel(const unsigned char *, con        144x1    192   28.0    44.210     5.526  10.9%
   3 moe_w1_fp4_kernel(const unsigned char *, con        144x1    192   28.0    43.085     5.386  10.6%
   4 cutlass3x_sm120_bstensorop_s16832gemm_block_       1x2048    384    1.0    36.021     4.503   8.8%
   5 cutlass3x_sm120_bstensorop_s16832gemm_block_         1x24    384   72.0    35.917     4.490   8.8%
   6 cutlass3x_sm120_bstensorop_s16832gemm_block_         1x32    384   28.0    19.954     2.494   4.9%
   7 pca_scores_kernel(const float *, const unsig       8192x1    256    3.0    16.009     2.001   3.9%
   8 gdp_householder3_fast_kernel(const __nv_bflo         24x4    256   32.0    12.414     1.552   3.0%
   9 void cub::_V_300200_SM_1210::detail::radix_s         30x1    384   96.0     9.391     1.174   2.3%
  10 void gemv_mxfp8_multi_kernel<(int)8, (bool)0        384x1    256   10.0     8.654     1.082   2.1%
  11 cutlass3x_sm120_bstensorop_s16832gemm_block_         1x96    384    4.0     7.410     0.926   1.8%
  12 nvjet_sm121_tst_mma_96x64x64_4_48x32x64_tmaA         32x1     64   28.0     7.190     0.899   1.8%
  13 void cutlass::Kernel2<cutlass_80_tensorop_bf         16x3    128   28.0     6.916     0.864   1.7%
  14 lm_head_shortlist_kernel(const __nv_bfloat16      16384x1     32    3.0     6.898     0.862   1.7%
  15 cutlass3x_sm120_bstensorop_s16832gemm_block_         1x36    384    8.0     6.617     0.827   1.6%
```

## Notes

- **W4A8 launch bug fixed, then FP4 fast path retained:** `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, 101376)` returned `invalid argument` on this device (the opt-in limit is 101376; 101000 succeeds). That silently prevented the BN=128 W4A8 kernels from launching, so earlier prefill numbers that appeared to skip MoE were invalid. After fixing the attribute, W4A8 BN=128 prefill measured 4077/4711/5219/5126/5029 tok/s (below Mia targets) and prose acceptance 25.6%, while the FP4×FP4 fast path measured 4906/5570/6012/5899/5755 tok/s and prose acceptance 36.6%. The final build therefore uses the FP4 fast path for all M>=8 (prefill and MTP verify), keeps the exact decode path for M<8, and removes the unused W4A8 kernels.
- **Decode w1 optimization:** `moe_w1_decode_smem_kernel<4>` now processes two columns per lane group with on-the-fly FP4 decode and `__launch_bounds__(256,3)`, reducing registers from 127 to 79 and improving MoE w1 bandwidth from ~187 to ~206 GB/s. Parity remains 8/8 plain and MTP.
- **BetterBench greedy concurrency gap:** BetterBench uses greedy decoding and serialized per-request prefill; Mia v1.1's concurrency targets are from sampling (temperature=1) with batched prefill. The core's in-process MTP targets and prefill targets are met; BetterBench concurrency remains below the sampling targets due to greedy acceptance and server prefill scheduling.

## Files

- `check-abi.json`, `greedy-parity.txt`, `mtp-parity.txt`, `kl-eval.json`
- `bench-decode-{decode,mtp}-c{1,2,4,8}.json`, `bench-decode-prefill.json`
- `bench.json` (BetterBench verified receipt)
- `prose-mtp-metrics.txt`
- `nsys-top15-mtp-c1.txt`, `nsys-top15-mtp-c8.txt`
