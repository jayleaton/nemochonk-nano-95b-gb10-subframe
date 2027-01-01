#include "common.cuh"

// ---------------------------------------------------------------------------
// MXFP8 decode GEMV
// ---------------------------------------------------------------------------

template <bool F32_OUT>
__global__ void gemv_mxfp8_m1_kernel(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    int nbk = K / 32;
    const uint8_t* wrow = W_data + static_cast<int64_t>(n) * K;
    const uint8_t* srow = W_scale + static_cast<int64_t>(n) * nbk;
    float acc = 0.0f;
    for (int bk = lane; bk < nbk; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(srow + bk));
        const uint4* wp = reinterpret_cast<const uint4*>(wrow + bk * 32);
        uint4 w0 = ld_cs_u4(wp);
        uint4 w1 = ld_cs_u4(wp + 1);
        const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&w0);
        const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&w1);
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j] = decode_fp8x2(w16_0[j]);
            wf[8 + j] = decode_fp8x2(w16_1[j]);
        }
        const uint4* xp = reinterpret_cast<const uint4*>(X + bk * 32);
        float bs0 = 0.f, bs1 = 0.f, bs2 = 0.f, bs3 = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xv = ld_ca_u4(xp + c);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                int idx = c * 4 + j;
                if ((idx & 3) == 0) { bs0 = fmaf(wf[idx].x, xf.x, bs0); bs0 = fmaf(wf[idx].y, xf.y, bs0); }
                else if ((idx & 3) == 1) { bs1 = fmaf(wf[idx].x, xf.x, bs1); bs1 = fmaf(wf[idx].y, xf.y, bs1); }
                else if ((idx & 3) == 2) { bs2 = fmaf(wf[idx].x, xf.x, bs2); bs2 = fmaf(wf[idx].y, xf.y, bs2); }
                else { bs3 = fmaf(wf[idx].x, xf.x, bs3); bs3 = fmaf(wf[idx].y, xf.y, bs3); }
            }
        }
        acc = fmaf((bs0 + bs1) + (bs2 + bs3), sc, acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) {
        if constexpr (F32_OUT) reinterpret_cast<float*>(Y_ptr)[n] = sum;
        else reinterpret_cast<bf16*>(Y_ptr)[n] = f2bf(sum);
    }
}

template <int MAX_M, bool F32_OUT>
__global__ void gemv_mxfp8_multi_kernel(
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
    const uint8_t* wrow = W_data + static_cast<int64_t>(n) * K;
    const uint8_t* srow = W_scale + static_cast<int64_t>(n) * nbk;
    for (int bk = lane; bk < nbk; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(srow + bk));
        const uint4* wp = reinterpret_cast<const uint4*>(wrow + bk * 32);
        uint4 w0 = ld_cs_u4(wp);
        uint4 w1 = ld_cs_u4(wp + 1);
        const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&w0);
        const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&w1);
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j] = decode_fp8x2(w16_0[j]);
            wf[8 + j] = decode_fp8x2(w16_1[j]);
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                float bs0 = 0.f, bs1 = 0.f, bs2 = 0.f, bs3 = 0.f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        int idx = c * 4 + j;
                        if ((idx & 3) == 0) { bs0 = fmaf(wf[idx].x, xf.x, bs0); bs0 = fmaf(wf[idx].y, xf.y, bs0); }
                        else if ((idx & 3) == 1) { bs1 = fmaf(wf[idx].x, xf.x, bs1); bs1 = fmaf(wf[idx].y, xf.y, bs1); }
                        else if ((idx & 3) == 2) { bs2 = fmaf(wf[idx].x, xf.x, bs2); bs2 = fmaf(wf[idx].y, xf.y, bs2); }
                        else { bs3 = fmaf(wf[idx].x, xf.x, bs3); bs3 = fmaf(wf[idx].y, xf.y, bs3); }
                    }
                }
                acc[m] = fmaf((bs0 + bs1) + (bs2 + bs3), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = sum;
                else reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = f2bf(sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BF16 decode GEMV
// ---------------------------------------------------------------------------

template <int SPLIT, bool F32_OUT>
__global__ void gemv_bf16_m1_split_kernel(
    const bf16* __restrict__ X,
    const bf16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_BLOCK = WARPS / SPLIT;
    int row_in_block = warp / SPLIT;
    int split_id = warp % SPLIT;
    int n = blockIdx.x * ROWS_PER_BLOCK + row_in_block;
    if (n >= N) return;
    const bf16* wrow = W + static_cast<int64_t>(n) * K;
    int chunk = K / SPLIT;
    int base0 = split_id * chunk;
    float acc = 0.0f;
    for (int base = base0 + lane * 8; base < base0 + chunk; base += 256) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(wrow + base));
        uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(w2[j]);
            float2 xf = __bfloat1622float2(x2[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    acc = warp_sum(acc);
    __shared__ float s_part[ROWS_PER_BLOCK][SPLIT];
    if (lane == 0) s_part[row_in_block][split_id] = acc;
    __syncthreads();
    if (split_id == 0 && lane == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) total += s_part[row_in_block][s];
        if constexpr (F32_OUT) reinterpret_cast<float*>(Y_ptr)[n] = total;
        else reinterpret_cast<bf16*>(Y_ptr)[n] = f2bf(total);
    }
}

template <int SPLIT, int MAX_M, bool F32_OUT>
__global__ void gemv_bf16_multi_kernel(
    const bf16* __restrict__ X,
    const bf16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_BLOCK = WARPS / SPLIT;
    int row_in_block = warp / SPLIT;
    int split_id = warp % SPLIT;
    int n = blockIdx.x * ROWS_PER_BLOCK + row_in_block;
    if (n >= N) return;
    const bf16* wrow = W + static_cast<int64_t>(n) * K;
    int chunk = K / SPLIT;
    int base0 = split_id * chunk;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int base = base0 + lane * 8; base < base0 + chunk; base += 256) {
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
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[2 * j], xf.x, acc[m]);
                    acc[m] = fmaf(wf[2 * j + 1], xf.y, acc[m]);
                }
            }
        }
    }
    __shared__ float s_part[ROWS_PER_BLOCK][SPLIT][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) s_part[row_in_block][split_id][m] = sum;
        }
    }
    __syncthreads();
    if (split_id == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float total = 0.0f;
                #pragma unroll
                for (int s = 0; s < SPLIT; ++s) total += s_part[row_in_block][s][m];
                if constexpr (F32_OUT) reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = total;
                else reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(m) * N + n] = f2bf(total);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill GEMM (M > 16)
// ---------------------------------------------------------------------------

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
                uint8_t sb = W_scale[static_cast<int64_t>(gn) * nbk + (k0 / 32)];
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

// Tiled MXFP8 GEMM for decode M=17..32 (BM=32, BN=64, BK=32, 128 threads, 4x4 tile).
template <bool F32_OUT>
__global__ void gemm_mxfp8_m32_kernel(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    constexpr int BM = 32, BN = 64, BK = 32;
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int nbk = K / 32;
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            int m = tid >> 2;
            int c0 = (tid & 3) * 8;
            int gm = m0 + m;
            if (gm < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(gm) * K + k0 + c0);
                uint4 xv = *xp;
                const bf16* xb = reinterpret_cast<const bf16*>(&xv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sA[m][c0 + j] = bf2f(xb[j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sA[m][c0 + j] = 0.0f;
            }
        }
        {
            int r = tid >> 1;
            int c0 = (tid & 1) * 16;
            int gn = n0 + r;
            if (gn < N) {
                float sc = ue8m0_to_float(W_scale[static_cast<int64_t>(gn) * nbk + (k0 / 32)]);
                const uint4* wp = reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(gn) * K + k0 + c0);
                uint4 wv = *wp;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 f = decode_fp8x2(w16[j]);
                    sB[r][c0 + 2 * j] = f.x * sc;
                    sB[r][c0 + 2 * j + 1] = f.y * sc;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) sB[r][c0 + j] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float b0 = sB[tx][k], b1 = sB[tx + 16][k], b2 = sB[tx + 32][k], b3 = sB[tx + 48][k];
            float a0 = sA[ty][k], a1 = sA[ty + 8][k], a2 = sA[ty + 16][k], a3 = sA[ty + 24][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]); acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]); acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]); acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]); acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 8;
        if (gm >= M) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int gn = n0 + tx + c * 16;
            if (gn >= N) continue;
            if constexpr (F32_OUT) reinterpret_cast<float*>(Y_ptr)[static_cast<int64_t>(gm) * N + gn] = acc[r][c];
            else reinterpret_cast<bf16*>(Y_ptr)[static_cast<int64_t>(gm) * N + gn] = f2bf(acc[r][c]);
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

template <bool F32_OUT>
static void launch_mxfp8(
    const bf16* X, const uint8_t* W_data, const uint8_t* W_scale, void* Y,
    int M, int N, int K, cudaStream_t st)
{
    if (M == 1) {
        int grid = (N + 7) / 8;
        gemv_mxfp8_m1_kernel<F32_OUT><<<grid, 256, 0, st>>>(X, W_data, W_scale, Y, N, K);
    } else if (M <= 2) {
        int grid = (N + 7) / 8;
        gemv_mxfp8_multi_kernel<2, F32_OUT><<<grid, 256, 0, st>>>(X, W_data, W_scale, Y, M, N, K);
    } else if (M <= 4) {
        int grid = (N + 7) / 8;
        gemv_mxfp8_multi_kernel<4, F32_OUT><<<grid, 256, 0, st>>>(X, W_data, W_scale, Y, M, N, K);
    } else if (M <= 8) {
        int grid = (N + 7) / 8;
        gemv_mxfp8_multi_kernel<8, F32_OUT><<<grid, 256, 0, st>>>(X, W_data, W_scale, Y, M, N, K);
    } else if (M <= 16) {
        int grid = (N + 7) / 8;
        gemv_mxfp8_multi_kernel<16, F32_OUT><<<grid, 256, 0, st>>>(X, W_data, W_scale, Y, M, N, K);
    } else if (M <= 32) {
        dim3 grid((N + 63) / 64, (M + 31) / 32);
        gemm_mxfp8_m32_kernel<F32_OUT><<<grid, 128, 0, st>>>(X, W_data, W_scale, Y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_mxfp8_kernel<F32_OUT><<<grid, 256, 0, st>>>(X, W_data, W_scale, Y, M, N, K);
    }
}

template <bool F32_OUT>
static void launch_bf16(
    const bf16* X, const bf16* W, void* Y,
    int M, int N, int K, cudaStream_t st)
{
    if (M == 1) {
        if (N <= 256) {
            int grid = (N + 1) / 2;
            gemv_bf16_m1_split_kernel<4, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, N, K);
        } else if (N <= 1024) {
            int grid = (N + 3) / 4;
            gemv_bf16_m1_split_kernel<2, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, N, K);
        } else {
            int grid = (N + 1) / 2;
            gemv_bf16_m1_split_kernel<4, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, N, K);
        }
    } else if (M <= 2) {
        if (N <= 256) {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 2, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else if (N <= 1024) {
            int grid = (N + 3) / 4;
            gemv_bf16_multi_kernel<2, 2, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 2, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        }
    } else if (M <= 4) {
        if (N <= 256) {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 4, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else if (N <= 1024) {
            int grid = (N + 3) / 4;
            gemv_bf16_multi_kernel<2, 4, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 4, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        }
    } else if (M <= 8) {
        if (N <= 256) {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 8, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else if (N <= 1024) {
            int grid = (N + 3) / 4;
            gemv_bf16_multi_kernel<2, 8, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 8, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        }
    } else if (M <= 16) {
        if (N <= 256) {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 16, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else if (N <= 1024) {
            int grid = (N + 3) / 4;
            gemv_bf16_multi_kernel<2, 16, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 16, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        }
    } else if (M <= 32) {
        if (N <= 256) {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 32, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else if (N <= 1024) {
            int grid = (N + 3) / 4;
            gemv_bf16_multi_kernel<2, 32, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        } else {
            int grid = (N + 1) / 2;
            gemv_bf16_multi_kernel<4, 32, F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
        }
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_bf16_kernel<F32_OUT><<<grid, 256, 0, st>>>(X, W, Y, M, N, K);
    }
}

extern "C" void nc_linear_mxfp8_bf16(
    const void* X, const void* W_data, const void* W_scale, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    launch_mxfp8<false>(static_cast<const bf16*>(X), static_cast<const uint8_t*>(W_data),
                        static_cast<const uint8_t*>(W_scale), Y, M, N, K, static_cast<cudaStream_t>(stream));
}

extern "C" void nc_linear_mxfp8_f32(
    const void* X, const void* W_data, const void* W_scale, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    launch_mxfp8<true>(static_cast<const bf16*>(X), static_cast<const uint8_t*>(W_data),
                       static_cast<const uint8_t*>(W_scale), Y, M, N, K, static_cast<cudaStream_t>(stream));
}

extern "C" void nc_linear_bf16_bf16(
    const void* X, const void* W, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    launch_bf16<false>(static_cast<const bf16*>(X), static_cast<const bf16*>(W), Y, M, N, K,
                       static_cast<cudaStream_t>(stream));
}

extern "C" void nc_linear_bf16_f32(
    const void* X, const void* W, void* Y,
    int M, int N, int K, void* stream)
{
    if (M <= 0 || N <= 0) return;
    launch_bf16<true>(static_cast<const bf16*>(X), static_cast<const bf16*>(W), Y, M, N, K,
                      static_cast<cudaStream_t>(stream));
}
