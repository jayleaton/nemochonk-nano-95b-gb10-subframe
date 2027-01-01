#include "common.cuh"

__device__ __forceinline__ size_t sf_offset(int outer, int inner, int inner_pad) {
    size_t tile = static_cast<size_t>(outer / 128) * static_cast<size_t>(inner_pad / 4) + static_cast<size_t>(inner / 4);
    return tile * 512u + static_cast<size_t>(outer % 32) * 16u + static_cast<size_t>((outer % 128) / 32) * 4u + static_cast<size_t>(inner % 4);
}

template <int MAX_M, bool F32_OUT>
__global__ void gemv_mxfp8_kernel(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    int nbk = K / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    const uint8_t* wrow = W_data + static_cast<int64_t>(n) * K;
    for (int bk = lane; bk < nbk; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(W_scale + sf_offset(n, bk, inner_pad)));
        const uint4* wp = reinterpret_cast<const uint4*>(wrow + bk * 32);
        uint4 w0 = ld_cs_u4(wp);
        uint4 w1 = ld_cs_u4(wp + 1);
        const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&w0);
        const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&w1);
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j]     = decode_fp8x2(w16_0[j]);
            wf[8 + j] = decode_fp8x2(w16_1[j]);
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                float bs = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        bs = fmaf(wf[c * 4 + j].x, xf.x, bs);
                        bs = fmaf(wf[c * 4 + j].y, xf.y, bs);
                    }
                }
                acc[m] = fmaf(bs, sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = sum;
                } else {
                    reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = f2bf(sum);
                }
            }
        }
    }
}

template <int MAX_M, bool F32_OUT>
__global__ void gemv_bf16_kernel(
    const bf16* __restrict__ X,
    const bf16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    const bf16* wrow = W + static_cast<int64_t>(n) * K;
    for (int base = lane * 8; base < K; base += 256) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(wrow + base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(w2[j]);
            wf[2 * j] = f.x;
            wf[2 * j + 1] = f.y;
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + base));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float bs = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    bs = fmaf(wf[2 * j], xf.x, bs);
                    bs = fmaf(wf[2 * j + 1], xf.y, bs);
                }
                acc[m] += bs;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = sum;
                } else {
                    reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = f2bf(sum);
                }
            }
        }
    }
}

template <bool F32_OUT>
__global__ void gemm_mxfp8_kernel(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ float sA[BM][BK];
    __shared__ float sB[BN][BK];
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int r0 = ty * 4;
    int c0 = tx * 4;
    int nbk = K / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK;
            int c = idx % BK;
            int gm = m0 + r;
            int gk = k0 + c;
            sA[r][c] = (gm < M) ? bf2f(X[static_cast<int64_t>(gm) * K + gk]) : 0.0f;
            int gn = n0 + r;
            if (gn < N) {
                uint8_t qb = W_data[static_cast<int64_t>(gn) * K + gk];
                uint8_t sb = W_scale[sf_offset(gn, k0 / 32, inner_pad)];
                sB[r][c] = fp8_e4m3_to_float(qb) * ue8m0_to_float(sb);
            } else {
                sB[r][c] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a0 = sA[r0][k], a1 = sA[r0 + 1][k], a2 = sA[r0 + 2][k], a3 = sA[r0 + 3][k];
            float b0 = sB[c0][k], b1 = sB[c0 + 1][k], b2 = sB[c0 + 2][k], b3 = sB[c0 + 3][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + r0 + r;
        if (gm >= M) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int gn = n0 + c0 + c;
            if (gn >= N) continue;
            if constexpr (F32_OUT) {
                reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(gm) * N + gn] = acc[r][c];
            } else {
                reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(gm) * N + gn] = f2bf(acc[r][c]);
            }
        }
    }
}

template <bool F32_OUT>
__global__ void gemm_bf16_kernel(
    const bf16* __restrict__ X,
    const bf16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ float sA[BM][BK];
    __shared__ float sB[BN][BK];
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int r0 = ty * 4;
    int c0 = tx * 4;
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK;
            int c = idx % BK;
            int gm = m0 + r;
            int gk = k0 + c;
            sA[r][c] = (gm < M) ? bf2f(X[static_cast<int64_t>(gm) * K + gk]) : 0.0f;
            int gn = n0 + r;
            sB[r][c] = (gn < N) ? bf2f(W[static_cast<int64_t>(gn) * K + gk]) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a0 = sA[r0][k], a1 = sA[r0 + 1][k], a2 = sA[r0 + 2][k], a3 = sA[r0 + 3][k];
            float b0 = sB[c0][k], b1 = sB[c0 + 1][k], b2 = sB[c0 + 2][k], b3 = sB[c0 + 3][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + r0 + r;
        if (gm >= M) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int gn = n0 + c0 + c;
            if (gn >= N) continue;
            if constexpr (F32_OUT) {
                reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(gm) * N + gn] = acc[r][c];
            } else {
                reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(gm) * N + gn] = f2bf(acc[r][c]);
            }
        }
    }
}

extern "C" void nc_linear_mxfp8_bf16(
    const void* X, const void* W_data, const void* W_scale, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        int warps = 8;
        int grid = (N + warps - 1) / warps;
        gemv_mxfp8_kernel<16, false><<<grid, warps * 32, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const uint8_t*>(W_data),
            static_cast<const uint8_t*>(W_scale), Y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_mxfp8_kernel<false><<<grid, 256, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const uint8_t*>(W_data),
            static_cast<const uint8_t*>(W_scale), Y, M, N, K);
    }
}

extern "C" void nc_linear_mxfp8_f32(
    const void* X, const void* W_data, const void* W_scale, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        int warps = 8;
        int grid = (N + warps - 1) / warps;
        gemv_mxfp8_kernel<16, true><<<grid, warps * 32, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const uint8_t*>(W_data),
            static_cast<const uint8_t*>(W_scale), Y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_mxfp8_kernel<true><<<grid, 256, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const uint8_t*>(W_data),
            static_cast<const uint8_t*>(W_scale), Y, M, N, K);
    }
}

extern "C" void nc_linear_bf16_bf16(
    const void* X, const void* W, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        int warps = 8;
        int grid = (N + warps - 1) / warps;
        gemv_bf16_kernel<16, false><<<grid, warps * 32, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const bf16*>(W), Y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_bf16_kernel<false><<<grid, 256, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const bf16*>(W), Y, M, N, K);
    }
}

extern "C" void nc_linear_bf16_f32(
    const void* X, const void* W, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        int warps = 8;
        int grid = (N + warps - 1) / warps;
        gemv_bf16_kernel<16, true><<<grid, warps * 32, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const bf16*>(W), Y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_bf16_kernel<true><<<grid, 256, 0, st>>>(
            static_cast<const bf16*>(X), static_cast<const bf16*>(W), Y, M, N, K);
    }
}
