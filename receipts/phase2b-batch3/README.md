# Phase 2b Batch 3 Receipts

Measured on the target DGX Spark GB10 (SM121a) host with CUDA 13.2. All numbers are from real runs of the compiled `libnemochonk_nano_subframe.so` against `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

Branch: `opt/prefill-batch3` (base `opt/prefill-batch2` @ `84f845e`).

## Build

```bash
cd wt-prefill
rm -rf zig-out .zig-cache
zig build -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=ReleaseFast
cp zig-out/lib/libnemochonk_nano_subframe.so libnemochonk_nano_subframe.so
```

## Prefill benchmark (in-process)

Command:

```bash
subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --model ../models/NemoChonk-Nano-95B-A7B-Preview --mode prefill \
  --prefill-lengths 2048,4096,8192,16384,32768,65536,131072 \
  --prefill-chunk 32768 --steps 1 --warmup 0 --json
# 256K: same command with --prefill-lengths 262144
```

| Prompt tokens | Batch 2 tok/s | Batch 3 tok/s | Batch 3 TTFT ms | Delta vs Batch 2 | Mia v1.1 tok/s | Delta vs Mia v1.1 | % of 13,561 roof |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 5029.57 | 5432.26 | 377.0 | +402.69 (+8.0%) | n/a | n/a | 40.1% |
| 4096 | 6163.80 | 6362.83 | 643.7 | +199.03 (+3.2%) | 5464.0 | +898.83 (+16.5%) | 46.9% |
| 8192 | 6762.59 | 7032.31 | 1164.9 | +269.72 (+4.0%) | 5739.3 | +1293.01 (+22.5%) | 51.9% |
| 16384 | 6957.16 | 7244.65 | 2261.5 | +287.49 (+4.1%) | 5420.3 | +1824.35 (+33.7%) | 53.4% |
| 32768 | 6930.77 | 7262.08 | 4512.2 | +331.31 (+4.8%) | 5612.5 | +1649.58 (+29.4%) | 53.6% |
| 65536 | 6536.53 | 6888.22 | 9514.2 | +351.69 (+5.4%) | 5175.6 | +1712.62 (+33.1%) | 50.8% |
| 131072 | 5737.22 | 6110.37 | 21450.7 | +373.15 (+6.5%) | 5057.1 | +1053.27 (+20.8%) | 45.1% |
| 262144 | n/a | 4938.78 | 53078.7 | n/a | 4852.5 | +86.28 (+1.8%) | 36.4% |

Mia v1.1 values for 4K/8K/32K are engine-side medians from `reference-bench/bench-mia-v1.1.json`; 16K/64K/128K/256K use Mia v1.1 public sparkDash medians from `mia-ref/CHANGELOG.md`. 2K has no Mia reference.

Long-context verification: 64K, 128K, and 256K prefill completed with `--prefill-chunk 32768` (2, 4, and 8 chunks respectively). `MAX_CHUNK_ROWS=32768`, `MAX_ROWS=33024`.

## BetterBench HTTP served prefill

Live `subframe serve` (`--max-context-tokens 32768 --spec-mode off --drafter none`), BetterBench `v26.12.1.1`, `--prefill` phase only, config `configs/betterbench-baseline.json`, cold prefix cache (unique nonce).

| target depth | prompt tokens (med) | TTFT p50 ms | PP tok/s |
|---:|---:|---:|---:|
| 2000 | 1589 | 336.01 | 4728.96 |
| 8000 | 6096 | 906.46 | 6725.09 |
| 16000 | 11896 | 1766.28 | 6735.07 |
| 32000 | 23705 | 3458.88 | 6853.37 |

## Quality gates

- check-abi: status=ok, abi_version=1.0, checks=11 (includes `slot_cow`)
- kl-eval: mean_kl=0.0, peak_kl=0.0, top1_match_rate=1.0, tokens_compared=256, missing_support_count=0, 0 NaNs
- greedy parity: ALL_PARITY_OK=True, 8/8 exact matches against `reference-bench/parity-ref-outputs.json`
- cold-warm: PASS, boot=15.046s, health=0.55ms
  - cold: prompt_tokens=3147, ttft=0.5708s, decode=22.29 tok/s, cached=0/3147, prefill=5513.66 tok/s
  - warm: prompt_tokens=3228, ttft=0.177s, decode=22.32 tok/s, cached=3147, prefill=17210.65 / 19382.92 tok/s
  - speedup: 3.225x TTFT ratio

Gate commands:

```bash
subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json
python3 tests/parity_test.py ./libnemochonk_nano_subframe.so \
  ../models/NemoChonk-Nano-95B-A7B-Preview ../reference-bench
subframe kl-eval --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --ref-core ./libnemochonk_nano_subframe.so --mode decode16 --tokens 256 --json
PYTHONPATH=../subframe/testkit/src python3 -m recipe_testkit cold-warm \
  --server-cmd "subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --model ../models/NemoChonk-Nano-95B-A7B-Preview --model-name nemochonk-nano-95b-a7b-subframe \
  --host 127.0.0.1 --port 18091 --max-batch-size 8 --max-context-tokens 32768 --spec-mode off --drafter none" \
  --port 18091 --model nemochonk-nano-95b-a7b-subframe --target candidate \
  --receipt receipts/phase2b-batch3/cold-warm.json --out /tmp/cold-warm.json
```

## Profiler breakdown (nsys, forward kernel span)

Command:

```bash
nsys profile --trace=cuda --force-overwrite true -o /tmp/nsys-b3-32k \
  subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --model ../models/NemoChonk-Nano-95B-A7B-Preview --mode prefill \
  --prefill-lengths 32768 --prefill-chunk 32768 --steps 1 --warmup 0 --json
nsys stats --report cuda_gpu_kern_sum /tmp/nsys-b3-32k.nsys-rep
```

The raw trace includes weight-load kernels. The sanitized breakdown keeps only kernels launched from `embed_wide_init_kernel` through `argmax_kernel`. Forward total: 32K 4504.034 ms (bench TTFT 4512.2 ms).

### after 32K

```
 1330.188 ms    152 cutlass3x_sm120_bstensorop_s16832gemm_block_scaled_ue8m0xe4m3_ue8m0xe4m3_f32_bf16_bf16_128x128x128_1
  555.469 ms     32 gdp_householder3_fast_kernel(const __nv_bfloat16 *, const float *, const GdpSlotDesc *, int, int, __
  425.494 ms     28 moe_w1_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned int *, const unsigned
  398.914 ms     28 moe_w2_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned char *, const unsigne
  372.216 ms      8 void sparse_mqa_tc_kernel<(bool)1>(const __nv_bfloat16 *, unsigned char *const *, const int *, __nv_
  322.166 ms     32 wide_write_dual_update_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, c
  319.191 ms     32 void gdp_conv_precompute_fused_fast_kernel<(int)8>(const __nv_bfloat16 *, int, const __nv_bfloat16 *
  195.025 ms     40 wide_write_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bf
  118.447 ms     56 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>(T1::Para
   93.530 ms    480 select_topk_radix_fp16_kernel(const __half *, int, int *, const int *, int, int)
   68.426 ms    480 dsa_score_tc_kernel(const unsigned char *, const float *, const unsigned char *, int, int, int, int,
   65.893 ms     32 clamped_relu2_quantize_swz_kernel(const __nv_bfloat16 *, unsigned char *, unsigned char *, int, int,
   64.117 ms     28 moe_reduce_rmsnorm_bf16_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, i
TOTAL 4504.034
```

Full file: `breakdown-32k.txt`.

### Batch 2 -> Batch 3 kernel deltas (32K forward span)

| Kernel | Batch 2 | Batch 3 | Delta |
|---|---:|---:|---:|
| cutlass3x block-scaled GEMM | 1331.349 ms | 1330.188 ms | -1.161 ms |
| gdp_householder3_fast | 685.191 ms | 555.469 ms | -129.722 ms |
| moe_w1_fp4 | 432.155 ms | 425.494 ms | -6.661 ms |
| moe_w2_fp4 | 395.632 ms | 398.914 ms | +3.282 ms |
| sparse_mqa_tc | 412.203 ms | 372.216 ms | -39.987 ms |
| wide_write fused (dual update + dual read) | 514.781 ms | 517.191 ms | +2.410 ms |
| gdp_conv_precompute_fused | 309.948 ms | 319.191 ms | +9.243 ms |
| dsa_score_tc | 117.290 ms | 68.426 ms | -48.864 ms |
| select_topk_radix_fp16 | 90.484 ms | 93.530 ms | +3.046 ms |
| clamped_relu2_quantize_swz | 66.031 ms | 65.893 ms | -0.138 ms |
| moe_reduce_rmsnorm_bf16 | 64.307 ms | 64.117 ms | -0.190 ms |
| TOTAL | 4710.150 ms | 4504.034 ms | -206.116 ms |

## What changed in Batch 3

- GDP Householder: algebraic expansion (parallel 4 dots from pre-step state, Gram terms computed in conv kernel), 128-thread two-v-row kernel, scalars stride 16; conv kernel computes Gram terms and writes `dst[8..13]`.
- Sparse MQA: Q/P swizzled layouts for `LDS.128` A-fragment loads, hoisted PV A loads out of the `j` loop; removed redundant fp8 clamps, direct bitcast for non-negative score max, hoisted V-scale loads, packed scale stores, PV gather base-pointer offsets.
- DSA score: coalesced score writes via padded shared staging (`STAGE_STRIDE=72`).
- MoE w1 epilogue optimized (folded clamp scale, saturating fp4 conversion, raw PTX shuffles).
- GEMM heuristic table updated with measured best deterministic (`splitk=1, red=0`) indices for M=4K/8K/16K/32K.
- Branchless `float_to_ue8m0_ceil` in `common.cuh` and branchless `inv_from_e8` in `attn_tc.cu`/`moe_mma.cu`.
- Reverted experiments that regressed: fused conv+Householder, `select_topk` 2-scan, Householder scalar folding, MoE tile variants (BM=256/512t, BM=384/384t, BM=96/MT=1, BN=64, MT=1/384t, double-buffered A, permuted B layout), MoE epilogue h/b loop swap.

## Receipt files

- `bench-all.json` — combined in-process prefill JSON (2K–256K)
- `bench-prefill.json` — in-process prefill JSON (2K–128K)
- `bench-256k.json` — in-process 256K prefill JSON
- `check-abi.json`, `greedy-parity.txt`, `kl-eval.json` — quality gates
- `cold-warm.json`, `cold-warm.log` — cold/warm prefix-cache receipt (PASS)
- `breakdown-32k.txt`, `nsys-32k.err` — sanitized forward kernel breakdown and nsys stderr
- `betterbench-prefill.json` — BetterBench HTTP served prefill receipt (2K/8K/16K/32K)
