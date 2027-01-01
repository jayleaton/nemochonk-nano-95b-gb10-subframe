// Modified for SubFrame.
// Small low-level quantization/scaling helpers in this file are adapted from
// MiaAI-Lab/NemoChonk-Engine (Apache-2.0),
// https://github.com/MiaAI-Lab/NemoChonk-Engine.
// See the NOTICE file for attribution.
#include "common.cuh"

static __device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    uint16_t storage;
    asm("{ .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n mov.b16 %0, {t, 0};\n }"
        : "=h"(storage) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(storage);
}


// BF16 -> MXFP8 (block-32, UE8M0). If opt_qscale_f32 != null, use checkpoint power-of-two scales.
__global__ void quantize_bf16_to_mxfp4_kernel(
    const bf16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int nbk = K / 32;
    int64_t total_blocks = static_cast<int64_t>(N) * nbk;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int block_in_warp = lane >> 2;
    int lane4 = lane & 3;
    int64_t blk = static_cast<int64_t>(warp_global) * 8 + block_in_warp;
    if (blk >= total_blocks) return;
    int row = static_cast<int>(blk / nbk);
    int b = static_cast<int>(blk % nbk);
    int64_t base = blk * 32 + lane4 * 8;
    uint4 v = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(v2[j]);
        vals[2 * j] = f.x;
        vals[2 * j + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    uint32_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo = fminf(fmaxf(vals[2 * j] * inv_scale, -6.0f), 6.0f);
        float hi = fminf(fmaxf(vals[2 * j + 1] * inv_scale, -6.0f), 6.0f);
        packed |= static_cast<uint32_t>(f32x2_to_e2m1x2(lo, hi)) << (8 * j);
    }
    *reinterpret_cast<uint32_t*>(dst_fp4 + static_cast<int64_t>(row) * (K / 2) + b * 16 + lane4 * 4) = packed;
    if (lane4 == 0) dst_ue8m0[blk] = e8m0;
}

extern "C" void nc_quantize_bf16_to_mxfp4(
    const void* src, void* dst_fp4, void* dst_ue8m0,
    int N, int K, void* stream)
{
    int nbk = K / 32;
    int64_t total_blocks = static_cast<int64_t>(N) * nbk;
    int blocks_per_cta = 8 * 8;
    int grid = static_cast<int>((total_blocks + blocks_per_cta - 1) / blocks_per_cta);
    quantize_bf16_to_mxfp4_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src),
        static_cast<uint8_t*>(dst_fp4),
        static_cast<uint8_t*>(dst_ue8m0),
        N, K);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, bf16* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2bf(src[i]);
}
extern "C" void nc_f32_to_bf16(const void* src, void* dst, int64_t n, void* stream) {
    int grid = static_cast<int>((n + 255) / 256);
    f32_to_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(src), static_cast<bf16*>(dst), n);
}

// Swizzled (tiled 128x4) UE8M0 scale offset for cuBLASLt block-scaled matmul.
__device__ __forceinline__ size_t sf_offset(int outer, int inner, int inner_pad) {
    size_t tile = static_cast<size_t>(outer / 128) * static_cast<size_t>(inner_pad / 4) + static_cast<size_t>(inner / 4);
    return tile * 512u + static_cast<size_t>(outer % 32) * 16u + static_cast<size_t>((outer % 128) / 32) * 4u + static_cast<size_t>(inner % 4);
}

// BF16 -> MXFP8 with swizzled UE8M0 scales for cuBLASLt. Rows >= rows_valid are zero-filled.
// Each warp processes 8 blocks of 32 elements; each lane loads 8 BF16 (16B) and reduces over 4 lanes.
__global__ void quantize_bf16_to_mxfp8_swz_kernel(
    const bf16* __restrict__ src,
    const float* __restrict__ opt_qscale_f32,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_ue8m0,
    int rows_valid, int rows_pad, int K)
{
    int nbk = K / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    int64_t total_blocks = static_cast<int64_t>(rows_pad) * nbk;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int block_in_warp = lane >> 2;
    int lane4 = lane & 3;
    int64_t blk = static_cast<int64_t>(warp_global) * 8 + block_in_warp;
    if (blk >= total_blocks) return;
    int row = static_cast<int>(blk / nbk);
    int b = static_cast<int>(blk % nbk);
    int64_t base = blk * 32 + lane4 * 8;
    uint8_t e8m0 = 0;
    uint8_t out_bytes[8];
    if (row < rows_valid) {
        uint4 v = *reinterpret_cast<const uint4*>(src + base);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(v2[j]);
            vals[2 * j] = f.x;
            vals[2 * j + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (opt_qscale_f32 != nullptr) {
            float sc = opt_qscale_f32[blk];
            if (sc > 0.0f) {
                uint32_t bits = __float_as_uint(sc);
                uint32_t exp = (bits >> 23) & 0xFFu;
                e8m0 = static_cast<uint8_t>(exp > 254u ? 254u : exp);
            }
        } else {
            e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        }
        float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
            out_bytes[i] = fp8_e4m3_bits(qf);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_bytes[i] = 0;
    }
    *reinterpret_cast<uint2*>(dst_fp8 + base) = *reinterpret_cast<const uint2*>(out_bytes);
    if (lane4 == 0) dst_ue8m0[sf_offset(row, b, inner_pad)] = e8m0;
}

extern "C" void nc_quantize_bf16_to_mxfp8_swz(
    const void* src, const void* opt_qscale_f32, void* dst_fp8, void* dst_ue8m0,
    int rows_valid, int rows_pad, int K, void* stream)
{
    int nbk = K / 32;
    int64_t total_blocks = static_cast<int64_t>(rows_pad) * nbk;
    int blocks_per_cta = 8 * 8;
    int grid = static_cast<int>((total_blocks + blocks_per_cta - 1) / blocks_per_cta);
    quantize_bf16_to_mxfp8_swz_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src),
        static_cast<const float*>(opt_qscale_f32),
        static_cast<uint8_t*>(dst_fp8),
        static_cast<uint8_t*>(dst_ue8m0),
        rows_valid, rows_pad, K);
}

// MXFP8 (row-major data, swizzled UE8M0 scales) -> BF16 row-major.
__global__ void dequant_mxfp8_to_bf16_kernel(
    const uint8_t* __restrict__ src_fp8,
    const uint8_t* __restrict__ src_scale,
    bf16* __restrict__ dst_bf16,
    int N, int K)
{
    int nbk = K / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    int64_t total = static_cast<int64_t>(N) * K;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int row = static_cast<int>(idx / K);
    int col = static_cast<int>(idx % K);
    int b = col / 32;
    uint8_t qb = src_fp8[idx];
    uint8_t sb = src_scale[sf_offset(row, b, inner_pad)];
    float v = fp8_e4m3_to_float(qb) * ue8m0_to_float(sb);
    dst_bf16[idx] = f2bf(v);
}

extern "C" void nc_dequant_mxfp8_to_bf16(
    const void* src_fp8, const void* src_scale, void* dst_bf16,
    int N, int K, void* stream)
{
    int64_t total = static_cast<int64_t>(N) * K;
    int grid = static_cast<int>((total + 255) / 256);
    dequant_mxfp8_to_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src_fp8),
        static_cast<const uint8_t*>(src_scale),
        static_cast<bf16*>(dst_bf16), N, K);
}

// Fused clamped-ReLU^2 + BF16 -> MXFP8 swizzled quantization.
__global__ void clamped_relu2_quantize_swz_kernel(
    const bf16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_ue8m0,
    int rows_valid, int rows_pad, int K, float clamp_scale)
{
    int nbk = K / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    int64_t total_blocks = static_cast<int64_t>(rows_pad) * nbk;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int block_in_warp = lane >> 2;
    int lane4 = lane & 3;
    int64_t blk = static_cast<int64_t>(warp_global) * 8 + block_in_warp;
    if (blk >= total_blocks) return;
    int row = static_cast<int>(blk / nbk);
    int b = static_cast<int>(blk % nbk);
    int64_t base = blk * 32 + lane4 * 8;
    uint8_t e8m0 = 0;
    uint8_t out_bytes[8];
    if (row < rows_valid) {
        uint4 v = *reinterpret_cast<const uint4*>(src + base);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(v2[j]);
            float c0 = clamp_scale * tanhf(f.x / clamp_scale);
            float c1 = clamp_scale * tanhf(f.y / clamp_scale);
            float r0 = fmaxf(0.0f, c0);
            float r1 = fmaxf(0.0f, c1);
            float o0 = r0 * r0;
            float o1 = r1 * r1;
            vals[2 * j] = o0;
            vals[2 * j + 1] = o1;
            amax = fmaxf(amax, fmaxf(o0, o1));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
            out_bytes[i] = fp8_e4m3_bits(qf);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_bytes[i] = 0;
    }
    *reinterpret_cast<uint2*>(dst_fp8 + base) = *reinterpret_cast<const uint2*>(out_bytes);
    if (lane4 == 0) dst_ue8m0[sf_offset(row, b, inner_pad)] = e8m0;
}

extern "C" void nc_clamped_relu2_quantize_mxfp8_swz(
    const void* src, void* dst_fp8, void* dst_ue8m0,
    int rows_valid, int rows_pad, int K, float clamp_scale, void* stream)
{
    int nbk = K / 32;
    int64_t total_blocks = static_cast<int64_t>(rows_pad) * nbk;
    int blocks_per_cta = 8 * 8;
    int grid = static_cast<int>((total_blocks + blocks_per_cta - 1) / blocks_per_cta);
    clamped_relu2_quantize_swz_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src),
        static_cast<uint8_t*>(dst_fp8),
        static_cast<uint8_t*>(dst_ue8m0),
        rows_valid, rows_pad, K, clamp_scale);
}




// BF16 -> MXFP8 with row-major UE8M0 scales (one byte per 32-element block).
__global__ void quantize_bf16_to_mxfp8_row_kernel(
    const bf16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int nbk = K / 32;
    int64_t total_blocks = static_cast<int64_t>(N) * nbk;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int block_in_warp = lane >> 2;
    int lane4 = lane & 3;
    int64_t blk = static_cast<int64_t>(warp_global) * 8 + block_in_warp;
    if (blk >= total_blocks) return;
    int row = static_cast<int>(blk / nbk);
    int b = static_cast<int>(blk % nbk);
    int64_t base = blk * 32 + lane4 * 8;
    uint4 v = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(v2[j]);
        vals[2 * j] = f.x;
        vals[2 * j + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    uint8_t out_bytes[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        out_bytes[i] = fp8_e4m3_bits(qf);
    }
    *reinterpret_cast<uint2*>(dst_fp8 + base) = *reinterpret_cast<const uint2*>(out_bytes);
    if (lane4 == 0) dst_ue8m0[blk] = e8m0;
}

extern "C" void nc_quantize_bf16_to_mxfp8_row(
    const void* src, void* dst_fp8, void* dst_ue8m0,
    int N, int K, void* stream)
{
    int nbk = K / 32;
    int64_t total_blocks = static_cast<int64_t>(N) * nbk;
    int blocks_per_cta = 8 * 8;
    int grid = static_cast<int>((total_blocks + blocks_per_cta - 1) / blocks_per_cta);
    quantize_bf16_to_mxfp8_row_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src),
        static_cast<uint8_t*>(dst_fp8),
        static_cast<uint8_t*>(dst_ue8m0),
        N, K);
}


// BF16 -> FP16 conversion (for W4A16 FP16 MMA path).
__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}
extern "C" void nc_bf16_to_fp16(const void* src, void* dst, int64_t n, void* stream) {
    int grid = static_cast<int>((n + 255) / 256);
    bf16_to_fp16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), n);
}
