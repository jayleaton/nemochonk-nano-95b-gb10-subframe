// Modified for SubFrame.
// Small low-level quantization/scaling helpers in this file are adapted from
// MiaAI-Lab/NemoChonk-Engine (Apache-2.0),
// https://github.com/MiaAI-Lab/NemoChonk-Engine.
// See the NOTICE file for attribution.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cmath>
#include <cfloat>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2bf(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_sum(float val, float* smem) {
    val = warp_sum(val);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    constexpr int NW = BLOCK_THREADS / 32;
    float total = (threadIdx.x < NW) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ uint8_t float_to_ue8m0_ceil(float scale) {
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0u) & ((exp != 0u) | (mant > 0x400000u));
    uint32_t e8m0 = exp + round_up;
    e8m0 = e8m0 > 254u ? 254u : e8m0;
    uint32_t pos = (scale > 0.0f) ? 0xFFFFFFFFu : 0u;
    return static_cast<uint8_t>(e8m0 & pos);
}

// Upward power-of-two FP32 scale (matches UE8M0 semantics used by the model).
__device__ __forceinline__ float ue8m0_scale_f32(float amax, float floor_val) {
    amax = fmaxf(amax, floor_val);
    float sc = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(sc) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float2 decode_fp8x2(uint16_t packed) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(packed));
    __half2 h2 = *reinterpret_cast<__half2*>(&h);
    return __half22float2(h2);
}

__device__ __forceinline__ float2 decode_fp4x2(uint8_t byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

__device__ __forceinline__ uint8_t quantize_fp4_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t code;
    if (ax < 0.25f)      code = 0u;
    else if (ax < 0.75f) code = 1u;
    else if (ax < 1.25f) code = 2u;
    else if (ax < 1.75f) code = 3u;
    else if (ax < 2.50f) code = 4u;
    else if (ax < 3.50f) code = 5u;
    else if (ax < 5.00f) code = 6u;
    else                 code = 7u;
    return sign | code;
}

__device__ __forceinline__ uint8_t fp8_e4m3_bits(float x) {
    __nv_fp8_e4m3 q(x);
    return q.__x;
}

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_ca_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}
