# Phase 2b Batch 1 Receipts

Measured on the target DGX Spark GB10 (SM121a) host with CUDA 13.0. All numbers are from real runs of the compiled libnemochonk_nano_subframe.so against mistralai/NemoChonk-Nano-95B-A7B-Preview.

## Prefill benchmark (subframe bench-decode --mode prefill, chunk 8192)

| Prompt tokens | Before tok/s | Before TTFT ms | After tok/s | After TTFT ms | Speedup | % of 13,561 roof | Delta vs Mia v1.1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 74.35 | 27545.4 | 4780.44 | 428.4 | 64.3x | 35.3% | n/a (Mia ref only 4K/8K/32K) |
| 4096 | 73.91 | 55420.3 | 5796.35 | 706.6 | 78.4x | 42.7% | +332.4 tok/s (+6.1%) |
| 8192 | 74.00 | 110696.1 | 6251.82 | 1310.3 | 84.5x | 46.1% | +512.5 tok/s (+8.9%) |
| 16384 | 73.54 | 222787.3 | 6177.71 | 2652.1 | 84.0x | 45.6% | n/a (Mia ref only 4K/8K/32K) |
| 32768 | 73.22 | 447553.0 | 6009.27 | 5452.9 | 82.1x | 44.3% | +396.8 tok/s (+7.1%) |

## Quality gates

- check-abi: status=ok, abi_version=1.0, checks=10
- kl-eval: mean_kl=0.0, peak_kl=0.0, top1_match_rate=1.0, tokens_compared=256, missing_support_count=0
- greedy parity: ALL_PARITY_OK=True, matches=8/8
- BetterBench prefill: 2000=4525.03 tok/s (TTFT 344.31 ms), 8000=5914.63 tok/s (TTFT 1007.67 ms), 16000=6024.11 tok/s (TTFT 1988.51 ms), 32000=6091.42 tok/s (TTFT 3905.49 ms)

## Profiler breakdown (nsys, forward kernel span)

### before 2K

12049.943 ms   112 moe_w2_grouped_kernel(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, const uns
 9376.539 ms   112 moe_w1_grouped_kernel(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, const uns
 5062.734 ms   608 void gemm_mxfp8_kernel<(bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *,
  326.411 ms   384 void gemm_bf16_kernel<(bool)0>(const __nv_bfloat16 *, const __nv_bfloat16 *, void *, int, int, int)
  150.340 ms   128 gdp_householder3_slots_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, c
  124.818 ms   112 void gemm_bf16_kernel<(bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, void *, int, int, int)
  123.990 ms    32 sparse_mqa_fp8_attn_kernel(const __nv_bfloat16 *, const unsigned char *const *, const int *, __nv_bf
   35.025 ms   288 wide_write_dual_read_rmsnorm_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, c
   23.798 ms   112 moe_scatter_kernel(const int *, const float *, const unsigned int *, unsigned int *, unsigned int *,
   19.698 ms   128 gdp_causal_conv1d_silu_slots_kernel(const __nv_bfloat16 *, int, const __nv_bfloat16 *, const GdpSlot
   10.441 ms   112 moe_count_kernel(const int *, unsigned int *, int, int)
    6.638 ms   112 moe_reduce_topk_kernel(const float *, float *, int, int, int)

TOTAL 27324.694

### before 8K

48516.366 ms   448 moe_w2_grouped_kernel(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, const uns
37491.752 ms   448 moe_w1_grouped_kernel(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, const uns
20233.078 ms  2432 void gemm_mxfp8_kernel<(bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *,
 1301.509 ms  1536 void gemm_bf16_kernel<(bool)0>(const __nv_bfloat16 *, const __nv_bfloat16 *, void *, int, int, int)
  906.050 ms   128 sparse_mqa_fp8_attn_kernel(const __nv_bfloat16 *, const unsigned char *const *, const int *, __nv_bf
  601.673 ms   512 gdp_householder3_slots_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, c
  498.937 ms   448 void gemm_bf16_kernel<(bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, void *, int, int, int)
  154.432 ms  3072 dsa_score_kernel(const unsigned char *, const float *, const unsigned char *const *, float *, const 
  139.674 ms  1152 wide_write_dual_read_rmsnorm_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, c
   94.741 ms   448 moe_scatter_kernel(const int *, const float *, const unsigned int *, unsigned int *, unsigned int *,
   87.495 ms  3072 select_topk_radix_kernel(const float *, int, int *, const int *, int, int)
   79.499 ms   512 gdp_causal_conv1d_silu_slots_kernel(const __nv_bfloat16 *, int, const __nv_bfloat16 *, const GdpSlot

TOTAL 110217.701

### before 32K

195499.489 ms  1792 moe_w2_grouped_kernel(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, const uns
149982.409 ms  1792 moe_w1_grouped_kernel(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, const uns
80921.001 ms  9728 void gemm_mxfp8_kernel<(bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *,
 5209.730 ms  6144 void gemm_bf16_kernel<(bool)0>(const __nv_bfloat16 *, const __nv_bfloat16 *, void *, int, int, int)
 4090.303 ms   512 sparse_mqa_fp8_attn_kernel(const __nv_bfloat16 *, const unsigned char *const *, const int *, __nv_bf
 2416.265 ms 15360 dsa_score_kernel(const unsigned char *, const float *, const unsigned char *const *, float *, const 
 2310.546 ms  2048 gdp_householder3_slots_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, c
 1996.624 ms  1792 void gemm_bf16_kernel<(bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, void *, int, int, int)
 1161.920 ms 15360 select_topk_radix_kernel(const float *, int, int *, const int *, int, int)
  557.511 ms  4608 wide_write_dual_read_rmsnorm_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, c
  378.934 ms  1792 moe_scatter_kernel(const int *, const float *, const unsigned int *, unsigned int *, unsigned int *,
  316.609 ms  2048 gdp_causal_conv1d_silu_slots_kernel(const __nv_bfloat16 *, int, const __nv_bfloat16 *, const GdpSlot

TOTAL 445281.271

### after 2K

92.063 ms   152 cutlass3x_sm120_bstensorop_s16832gemm_block_scaled_ue8m0xe4m3_ue8m0xe4m3_f32_bf16_bf16_128x128x128_1
   85.027 ms    28 moe_w1_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned int *, const unsigned
   81.402 ms    28 moe_w2_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned char *, const unsigne
   45.930 ms    32 gdp_householder3_fast_kernel(const __nv_bfloat16 *, const float *, const GdpSlotDesc *, int, int, __
   35.880 ms    72 wide_write_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bf
   18.795 ms    32 void gdp_conv_precompute_fused_fast_kernel<(int)8>(const __nv_bfloat16 *, int, const __nv_bfloat16 *
   15.823 ms     8 void sparse_mqa_tc_kernel<(bool)1>(const __nv_bfloat16 *, unsigned char *const *, const int *, __nv_
    3.792 ms    28 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(T1::Para
    3.780 ms    28 moe_reduce_rmsnorm_bf16_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, i
    3.659 ms     1 void gemv_mxfp8_kernel<(int)16, (bool)1>(const __nv_bfloat16 *, const unsigned char *, const unsigne
    3.057 ms    32 clamped_relu2_quantize_swz_kernel(const __nv_bfloat16 *, unsigned char *, unsigned char *, int, int,
    3.007 ms    28 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>(T1::Para

TOTAL 404.123

### after 8K

336.165 ms   152 cutlass3x_sm120_bstensorop_s16832gemm_block_scaled_ue8m0xe4m3_ue8m0xe4m3_f32_bf16_bf16_128x128x128_1
  181.217 ms    32 gdp_householder3_fast_kernel(const __nv_bfloat16 *, const float *, const GdpSlotDesc *, int, int, __
  180.504 ms    28 moe_w1_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned int *, const unsigned
  155.221 ms    28 moe_w2_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned char *, const unsigne
  146.788 ms    72 wide_write_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bf
  109.802 ms     8 void sparse_mqa_tc_kernel<(bool)1>(const __nv_bfloat16 *, unsigned char *const *, const int *, __nv_
   76.798 ms    32 void gdp_conv_precompute_fused_fast_kernel<(int)8>(const __nv_bfloat16 *, int, const __nv_bfloat16 *
   16.178 ms    28 moe_reduce_rmsnorm_bf16_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, i
   16.120 ms    32 clamped_relu2_quantize_swz_kernel(const __nv_bfloat16 *, unsigned char *, unsigned char *, int, int,
   15.883 ms    28 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>(T1::Para
   12.813 ms    28 nvjet_sm121_tst_mma_128x208x64_2_32x104x64_tmaAB_bz_TNNN
   10.194 ms    28 nvjet_sm121_tss_mma_128x176x64_2_32x88x64_tmaAB_bz_TNNN

TOTAL 1309.718

### after 32K

1339.624 ms   608 cutlass3x_sm120_bstensorop_s16832gemm_block_scaled_ue8m0xe4m3_ue8m0xe4m3_f32_bf16_bf16_128x128x128_1
  726.477 ms   128 gdp_householder3_fast_kernel(const __nv_bfloat16 *, const float *, const GdpSlotDesc *, int, int, __
  718.861 ms   112 moe_w1_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned int *, const unsigned
  616.115 ms   112 moe_w2_fp4_kernel(const unsigned char *, const unsigned char *, const unsigned char *, const unsigne
  584.979 ms   288 wide_write_dual_read_rmsnorm_fused_fast_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bf
  490.415 ms    32 void sparse_mqa_tc_kernel<(bool)1>(const __nv_bfloat16 *, unsigned char *const *, const int *, __nv_
  301.939 ms   128 void gdp_conv_precompute_fused_fast_kernel<(int)8>(const __nv_bfloat16 *, int, const __nv_bfloat16 *
  122.948 ms   480 dsa_score_tc_kernel(const unsigned char *, const float *, const unsigned char *, int, int, int, int,
   92.050 ms   480 select_topk_radix_fp16_kernel(const __half *, int, int *, const int *, int, int)
   65.724 ms   112 void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>(T1::Para
   64.429 ms   128 clamped_relu2_quantize_swz_kernel(const __nv_bfloat16 *, unsigned char *, unsigned char *, int, int,
   64.344 ms   112 moe_reduce_rmsnorm_bf16_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, i

TOTAL 5420.014

## Receipt files

- before/bench-all.out, after/bench-all.out — full prefill benchmark JSON (2K/4K/8K/16K/32K)
- before/after breakdown-{2k,8k,32k}.txt and nsys-{2k,8k,32k}.err — profiler kernel breakdowns (raw nsys-rep/sqlite traces remain on the measurement host)
- check-abi.json, greedy-parity.txt, kl-eval.json — quality gates
- bench-prefill.json — copy of after/bench-all.out
- bench.json — verified BetterBench receipt
