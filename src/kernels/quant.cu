#include "common.cuh"

// BF16 -> MXFP8 (block-32, UE8M0). If opt_qscale_f32 != null, use checkpoint power-of-two scales.
__global__ void quantize_bf16_to_mxfp8_kernel(
    const bf16* __restrict__ src,
    const float* __restrict__ opt_qscale_f32,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;
    int64_t base = blk * 32;
    float val = bf2f(src[base + lane]);
    uint8_t e8m0 = 0;
    if (opt_qscale_f32 != nullptr) {
        float sc = opt_qscale_f32[blk];
        if (sc > 0.0f) {
            uint32_t bits = __float_as_uint(sc);
            uint32_t exp = (bits >> 23) & 0xFFu;
            e8m0 = static_cast<uint8_t>(exp > 254u ? 254u : exp);
        }
    } else {
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    }
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    float qf = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
    dst_fp8[base + lane] = fp8_e4m3_bits(qf);
    if (lane == 0) dst_ue8m0[blk] = e8m0;
}

extern "C" void nc_quantize_bf16_to_mxfp8(
    const void* src, const void* opt_qscale_f32, void* dst_fp8, void* dst_ue8m0,
    int N, int K, void* stream)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int warps_per_blk = 8;
    int grid = static_cast<int>((total_blocks + warps_per_blk - 1) / warps_per_blk);
    quantize_bf16_to_mxfp8_kernel<<<grid, warps_per_blk * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src),
        static_cast<const float*>(opt_qscale_f32),
        static_cast<uint8_t*>(dst_fp8),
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
