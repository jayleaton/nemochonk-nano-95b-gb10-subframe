# Phase 2b Batch 2 Receipts

Measured on the target DGX Spark GB10 (SM121a) host with CUDA 13.0. All numbers are from real runs of the compiled `libnemochonk_nano_subframe.so` against `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

Branch: `opt/prefill-batch2` (base `opt/prefill-batch1` @ `8958599c94e0ce4d68f82bbd37c2aa7c3f100a8b`).

## Build

```bash
export PATH=$HOME/opt/zig-aarch64-linux-0.17.0:$HOME/nemochonk-subframe-lab/subframe/target/release:$PATH
cd ~/nemochonk-subframe-lab/wt-prefill
rm -rf zig-out .zig-cache
zig build -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=ReleaseFast
cp zig-out/lib/libnemochonk_nano_subframe.so libnemochonk_nano_subframe.so
```

## Prefill benchmark

Command:

```bash
subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --model ../models/NemoChonk-Nano-95B-A7B-Preview --mode prefill \
  --prefill-lengths 2048,4096,8192,16384,32768,65536,131072 \
  --prefill-chunk 32768 --steps 1 --warmup 0 --json
```

| Prompt tokens | Batch 1 tok/s | Batch 1 TTFT ms | Batch 2 tok/s | Batch 2 TTFT ms | Speedup vs Batch 1 | % of 13,561 roof | Delta vs Batch 1 | Delta vs Mia v1.1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 4780.44 | 428.4 | 5029.57 | 407.2 | 1.05x | 37.1% | +249.13 (+5.2%) | n/a (Mia ref only 4K/8K/32K) |
| 4096 | 5796.35 | 706.6 | 6163.80 | 664.5 | 1.06x | 45.5% | +367.45 (+6.3%) | +699.85 (+12.8%) |
| 8192 | 6251.82 | 1310.3 | 6762.59 | 1211.4 | 1.08x | 49.9% | +510.77 (+8.2%) | +1023.27 (+17.8%) |
| 16384 | 6177.71 | 2652.1 | 6957.16 | 2355.0 | 1.13x | 51.3% | +779.45 (+12.6%) | n/a (Mia ref only 4K/8K/32K) |
| 32768 | 6009.27 | 5452.9 | 6930.77 | 4727.9 | 1.15x | 51.1% | +921.50 (+15.3%) | +1318.30 (+23.5%) |
| 65536 | n/a | n/a | 6536.53 | 10026.1 | n/a | 48.2% | n/a | n/a |
| 131072 | n/a | n/a | 5737.22 | 22845.9 | n/a | 42.3% | n/a | n/a |

Long-context verification: 64K and 128K prefill completed with `--prefill-chunk 32768` (2 chunks at 64K, 4 chunks at 128K). `MAX_CHUNK_ROWS=32768`, `MAX_ROWS=33024`.

## Quality gates

- check-abi: status=ok, abi_version=1.0, checks=11 (includes `slot_cow`)
- kl-eval: mean_kl=0.0, peak_kl=0.0, top1_match_rate=1.0, tokens_compared=256, missing_support_count=0
- greedy parity: ALL_PARITY_OK=True, matches=8/8 against `reference-bench/parity-ref-outputs.json`
- cold-warm: PASS, boot=32.063s, health=1.41ms
  - cold: prompt_tokens=3141, ttft=0.587s, decode=22.24 tok/s, cached=0/3141, prefill=5350.92 tok/s
  - warm: prompt_tokens=3220, ttft=0.1726s, decode=22.21 tok/s, cached=3141, prefill=17990.34 / 19358.60 tok/s
  - speedup: 3.401x TTFT ratio

Gate commands:

```bash
subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json
python3 tests/parity_test.py ./libnemochonk_nano_subframe.so \
  ../models/NemoChonk-Nano-95B-A7B-Preview ../reference-bench
subframe kl-eval --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --ref-core ./libnemochonk_nano_subframe.so --mode decode16 --tokens 256 --json
bash scripts/run_cold_warm.sh
```

## Profiler breakdown (nsys, forward kernel span)

Commands:

```bash
nsys profile --trace=cuda --force-overwrite true -o /tmp/nsys-8k-final \
  subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so \
  --model ../models/NemoChonk-Nano-95B-A7B-Preview --mode prefill \
  --prefill-lengths 8192 --prefill-chunk 32768 --steps 1 --warmup 0 --json
nsys stats --report cuda_gpu_kern_sum /tmp/nsys-8k-final.nsys-rep
# same for --prefill-lengths 32768 -> /tmp/nsys-32k-final
```

The raw traces include weight-load kernels. Sanitized breakdowns below keep only kernels launched from `embed_wide_init_kernel` through the forward step (excluding load-time `reorder_experts_tiled_kernel`, 56 instances / 396.7 ms, and load-time `quantize_bf16_to_mxfp8_swz` instances). Forward totals: 8K 1208.236 ms (bench TTFT 1211.4 ms), 32K 4710.150 ms (bench TTFT 4727.9 ms).

### after 8K

```
  332.896 ms    152 cutlass3x_sm120_bstensorop_s16832gemm_block_scaled_ue8m0xe4m3_ue8m0xe4m3_f32_bf16_bf16_128x128x128_1
  171.688 ms     32 gdp_householder3_fast_kernel(const __nv_bfloat16 *, const float *, const GdpSlotDesc *, int, int, __
  142.189 ms     28 moe_w2_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned char *, const unsigne
  139.056 ms     28 moe_w1_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned int *, const unsigned
   92.347 ms      8 void sparse_mqa_tc_kernel<(bool)1>(const __nv_bfloat16 *, unsigned char *const *, const int *, __nv_
   80.346 ms     32 wide_write_dual_update_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, c
   75.457 ms     32 void gdp_conv_precompute_fused_fast_kernel<(int)8>(const __nv_bfloat16 *, int, const __nv_bfloat16 *
   49.494 ms     40 wide_write_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bf
   16.197 ms     28 moe_reduce_rmsnorm_bf16_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, i
   16.048 ms     32 clamped_relu2_quantize_swz_kernel(const __nv_bfloat16 *, unsigned char *, unsigned char *, int, int,
   15.944 ms     28 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>(T1::Para
   13.175 ms     28 nvjet_sm121_tst_mma_128x208x64_2_32x104x64_tmaAB_bz_TNNN
TOTAL 1208.236
```

### after 32K

```
 1331.349 ms    152 cutlass3x_sm120_bstensorop_s16832gemm_block_scaled_ue8m0xe4m3_ue8m0xe4m3_f32_bf16_bf16_128x128x128_1
  685.191 ms     32 gdp_householder3_fast_kernel(const __nv_bfloat16 *, const float *, const GdpSlotDesc *, int, int, __
  432.155 ms     28 moe_w1_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned int *, const unsigned
  412.203 ms      8 void sparse_mqa_tc_kernel<(bool)1>(const __nv_bfloat16 *, unsigned char *const *, const int *, __nv_
  395.632 ms     28 moe_w2_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned char *, const unsigne
  322.181 ms     32 wide_write_dual_update_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, c
  309.948 ms     32 void gdp_conv_precompute_fused_fast_kernel<(int)8>(const __nv_bfloat16 *, int, const __nv_bfloat16 *
  192.600 ms     40 wide_write_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bf
  117.290 ms    480 dsa_score_tc_kernel(const unsigned char *, const float *, const unsigned char *, int, int, int, int,
   90.484 ms    480 select_topk_radix_fp16_kernel(const __half *, int, int *, const int *, int, int)
   66.031 ms     32 clamped_relu2_quantize_swz_kernel(const __nv_bfloat16 *, unsigned char *, unsigned char *, int, int,
   65.290 ms     28 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>(T1::Para
TOTAL 4710.150
```

### Batch 1 -> Batch 2 kernel deltas (forward span)

| Kernel | 8K Batch 1 | 8K Batch 2 | 32K Batch 1 | 32K Batch 2 |
|---|---:|---:|---:|---:|
| cutlass3x block-scaled GEMM | 336.165 ms | 332.896 ms | 1339.624 ms | 1331.349 ms |
| gdp_householder3_fast | 181.217 ms | 171.688 ms | 726.477 ms | 685.191 ms |
| moe_w1_fp4 | 180.504 ms | 139.056 ms | 718.861 ms | 432.155 ms |
| moe_w2_fp4 | 155.221 ms | 142.189 ms | 616.115 ms | 395.632 ms |
| sparse_mqa_tc | 109.802 ms | 92.347 ms | 490.415 ms | 412.203 ms |
| wide_write fused (dual update + dual read) | 146.788 ms | 129.840 ms | 584.979 ms | 514.781 ms |
| gdp_conv_precompute_fused | 76.798 ms | 75.457 ms | 301.939 ms | 309.948 ms |
| dsa_score_tc | 8.682 ms | 8.525 ms | 122.948 ms | 117.290 ms |
| select_topk_radix_fp16 | 5.727 ms | 5.836 ms | 92.050 ms | 90.484 ms |
| clamped_relu2_quantize_swz | 16.120 ms | 16.048 ms | 64.429 ms | 66.031 ms |
| moe_reduce_rmsnorm_bf16 | 16.178 ms | 16.197 ms | 64.344 ms | 64.307 ms |

## What changed in Batch 2

- `SLOT_COW`: implemented full-prefix clone and advertised `SF_CORE_CAP_SLOT_COW`; partial prefix returns `SF_ERR_STATE_NOT_REPLAYABLE` for recurrent SSM state.
- Chunked prefill: `MAX_CHUNK_ROWS=32768`, `MAX_ROWS=33024`; 64K/128K verified with 2/4 chunks.
- MoE: `BM=192` with grouped `w1` work items (`n_tiles_w1 / 16`), per-tile `w2`, double-buffered B operand pipeline with single-buffered A.
- GDP: 8-lane Householder groups, `TILE_T=8` conv precompute.
- Wide-stream FFN update: deferred `wide_write_dual_update_dual_read_rmsnorm_fused_fast_kernel` path.
- Attention: single-buffer 64-key `sparse_mqa_tc` kernel launched with 256 threads (Q quantization guarded by `tid < 128`); DSA Q double-buffering.
- Tokenizer: `scripts/make_tokenizer_config.py` honors `enable_thinking=false` by omitting `[THINK][/THINK]`, making the cold prompt a true prefix of the warm prompt; remote `tokenizer_config.json` regenerated.
- Reverted experiments that regressed: double-buffered MoE both operands, BN=64 MoE, 1024-thread GDP, 1-v_tile GDP, TILE_T=16 GDP conv, w1 epilogue staging, split GDP dot accumulators, cp.async `.cg`, MoE w2 grouping, bitmap top-k sorting, `fast_tanh` in quantize.

## Receipt files

- `bench-all.json`, `bench-prefill.json` — full prefill benchmark JSON (2K/4K/8K/16K/32K/64K/128K)
- `check-abi.json`, `greedy-parity.txt`, `kl-eval.json` — quality gates
- `cold-warm.json` — cold/warm prefix-cache receipt (PASS)
- `breakdown-8k.txt`, `breakdown-32k.txt` — sanitized forward kernel breakdowns
- `nsys-8k.err`, `nsys-32k.err` — nsys stderr (CPU profiling warning only; raw `.nsys-rep`/`.sqlite` traces remain on the measurement host)
