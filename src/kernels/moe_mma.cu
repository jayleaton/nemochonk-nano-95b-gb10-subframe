#include "common.cuh"

static __device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float inv_from_e8(uint8_t e8) {
    uint32_t e = e8;
    uint32_t bits = (e == 0u) ? 0u : ((254u - e) << 23);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ void cp_async4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem_ptr));
}
static __device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
}

static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
static __device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }
static __device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n"); }

// Reorder expert weights from [E][N][K/2] to tiled [E][n_tiles][n_stages][128][64] (KSTAGE=128 packed FP4).
__global__ void reorder_experts_tiled_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int E, int N, int K) {
    int n_tiles = N / 128;
    int n_stages = K / 128;
    int64_t total_chunks = (int64_t)E * n_tiles * n_stages * 128 * 4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;
    int chunk = (int)(idx & 3);
    int64_t t = idx >> 2;
    int col = (int)(t & 127);
    t >>= 7;
    int stage = (int)(t % n_stages);
    t /= n_stages;
    int n_tile = (int)(t % n_tiles);
    int e = (int)(t / n_tiles);
    int n = n_tile * 128 + col;
    const uint8_t* s = src + ((size_t)e * N + n) * (size_t)(K / 2) + stage * 64 + chunk * 16;
    size_t tile_index = ((size_t)e * n_tiles + n_tile) * n_stages + stage;
    uint8_t* d = dst + tile_index * (128 * 64) + col * 64 + chunk * 16;
    *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(s);
}

extern "C" void nc_reorder_experts_tiled(const void* src, void* dst, int E, int N, int K, void* stream) {
    int n_tiles = N / 128;
    int n_stages = K / 128;
    int64_t total_chunks = (int64_t)E * n_tiles * n_stages * 128 * 4;
    int grid = (int)((total_chunks + 255) / 256);
    reorder_experts_tiled_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), E, N, K);
}

// ---------------------------------------------------------------------------
// FP4xFP4 fast path (prefill/verify, BM=192, BN=128)
// ---------------------------------------------------------------------------
constexpr int BM = 192, BN = 128, THREADS = 192, MT = 2;

static __device__ __forceinline__ uint8_t f32x2_to_e2m1x2_m(float lo, float hi) {
    uint16_t storage;
    asm("{ .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n mov.b16 %0, {t, 0};\n }"
        : "=h"(storage) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(storage);
}
static __device__ __forceinline__ uint32_t prmt_b32_m(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
static __device__ __forceinline__ float shfl_xor_f32(float v, int off) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(off));
    return r;
}
static __device__ __forceinline__ uint32_t shfl_idx_u32(uint32_t v, int lane) {
    uint32_t r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(lane));
    return r;
}
static __device__ __forceinline__ void mma_mxf4_1x(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "n"((uint16_t)0), "n"((uint16_t)0),
          "r"(sfb), "n"((uint16_t)0), "n"((uint16_t)0));
}

constexpr int FP4_SA_STRIDE = 80, FP4_SB_STRIDE = 80;

static __device__ __forceinline__ void stage_w1_A(
    int stage, int tid, uint32_t start, int m0, int rows_valid, int active_rows,
    int K, int nbk, const uint8_t* qlat, const uint8_t* qlat_s, const uint32_t* gt,
    uint8_t* sA, uint8_t* sSA)
{
    int base = stage * 4;
    int k_stage_base = stage * 64;
    int arow = tid >> 2;
    int achunk = tid & 3;
    constexpr int ROWS_PER_ITER = THREADS / 4;
    #pragma unroll 1
    for (int it = 0; it < BM / ROWS_PER_ITER; ++it) {
        int r = arow + it * ROWS_PER_ITER;
        if (r >= active_rows) continue;
        uint8_t* dst = sA + r * FP4_SA_STRIDE + achunk * 16;
        if (r < rows_valid) {
            uint32_t assignment = start + (uint32_t)m0 + (uint32_t)r;
            uint32_t token = gt[assignment];
            cp_async16(dst, qlat + (size_t)token * (K / 2) + k_stage_base + achunk * 16);
            if (achunk == 0) cp_async4(sSA + r * 4, qlat_s + (size_t)token * nbk + base);
        } else {
            *reinterpret_cast<uint32_t*>(dst) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 4) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 8) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 12) = 0u;
            if (achunk == 0) *reinterpret_cast<uint32_t*>(sSA + r * 4) = 0u;
        }
    }
}

static __device__ __forceinline__ void stage_w1_B(
    int stage, int tid, int e, int n_tile, int N, int K, int nbk,
    const uint8_t* w1, const uint8_t* w1s, uint8_t* sB, uint8_t* sSB)
{
    int base = stage * 4;
    int n_tiles = N / BN;
    int n_stages = K / 128;
    const uint8_t* tile = w1 + (((size_t)e * n_tiles + n_tile) * n_stages + stage) * (BN * 64);
    for (int task = tid; task < 4 * BN; task += THREADS) {
        int col = task >> 2;
        int chunk = task & 3;
        int n = n_tile * BN + col;
        uint8_t* dst = sB + col * FP4_SB_STRIDE + chunk * 16;
        if (n < N) {
            cp_async16(dst, tile + task * 16);
            if (chunk == 0) cp_async4(sSB + col * 4, w1s + ((size_t)e * N + n) * nbk + base);
        } else {
            *reinterpret_cast<uint32_t*>(dst) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 4) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 8) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 12) = 0u;
            if (chunk == 0) *reinterpret_cast<uint32_t*>(sSB + col * 4) = 0u;
        }
    }
}

static __device__ __forceinline__ void stage_w2_A(
    int stage, int tid, uint32_t start, int m0, int rows_valid, int active_rows,
    int K, int nbk, const uint8_t* inter, const uint8_t* inter_s,
    uint8_t* sA, uint8_t* sSA)
{
    int base = stage * 4;
    int k_stage_base = stage * 64;
    int arow = tid >> 2;
    int achunk = tid & 3;
    constexpr int ROWS_PER_ITER = THREADS / 4;
    #pragma unroll 1
    for (int it = 0; it < BM / ROWS_PER_ITER; ++it) {
        int r = arow + it * ROWS_PER_ITER;
        if (r >= active_rows) continue;
        uint8_t* dst = sA + r * FP4_SA_STRIDE + achunk * 16;
        if (r < rows_valid) {
            uint32_t row_global = start + (uint32_t)m0 + (uint32_t)r;
            cp_async16(dst, inter + (size_t)row_global * (K / 2) + k_stage_base + achunk * 16);
            if (achunk == 0) cp_async4(sSA + r * 4, inter_s + (size_t)row_global * nbk + base);
        } else {
            *reinterpret_cast<uint32_t*>(dst) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 4) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 8) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 12) = 0u;
            if (achunk == 0) *reinterpret_cast<uint32_t*>(sSA + r * 4) = 0u;
        }
    }
}

static __device__ __forceinline__ void stage_w2_B(
    int stage, int tid, int e, int n_tile, int N, int K, int nbk,
    const uint8_t* w2, const uint8_t* w2s, uint8_t* sB, uint8_t* sSB)
{
    int base = stage * 4;
    int n_tiles = N / BN;
    int n_stages = K / 128;
    const uint8_t* tile = w2 + (((size_t)e * n_tiles + n_tile) * n_stages + stage) * (BN * 64);
    for (int task = tid; task < 4 * BN; task += THREADS) {
        int col = task >> 2;
        int chunk = task & 3;
        int n = n_tile * BN + col;
        uint8_t* dst = sB + col * FP4_SB_STRIDE + chunk * 16;
        if (n < N) {
            cp_async16(dst, tile + task * 16);
            if (chunk == 0) cp_async4(sSB + col * 4, w2s + ((size_t)e * N + n) * nbk + base);
        } else {
            *reinterpret_cast<uint32_t*>(dst) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 4) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 8) = 0u;
            *reinterpret_cast<uint32_t*>(dst + 12) = 0u;
            if (chunk == 0) *reinterpret_cast<uint32_t*>(sSB + col * 4) = 0u;
        }
    }
}

__global__ void __launch_bounds__(THREADS, 2) moe_w1_fp4_kernel(
    const uint8_t* __restrict__ quant_latent, const uint8_t* __restrict__ quant_latent_scale,
    const uint32_t* __restrict__ group_token, const uint32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w1_data, const uint8_t* __restrict__ w1_scale,
    uint8_t* __restrict__ inter_fp4, uint8_t* __restrict__ inter_scale,
    const uint32_t* __restrict__ tile_offsets, uint32_t* __restrict__ counter,
    int E, int N, int K, int n_tiles, float clamp_scale)
{
    __shared__ __align__(16) uint8_t sA[BM * FP4_SA_STRIDE];
    __shared__ __align__(16) uint8_t sB[2][BN * FP4_SB_STRIDE];
    __shared__ __align__(16) uint8_t sSA[BM * 4];
    __shared__ __align__(16) uint8_t sSB[2][BN * 4];
    __shared__ uint32_t s_tile_idx;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int nbk = K / 32;
    const int n_stages = nbk / 4;
    const float inv_clamp = 1.0f / clamp_scale;
    const float clamp_sq = clamp_scale * clamp_scale;
    const uint32_t total_tiles = tile_offsets[E];
    while (true) {
        if (tid == 0) s_tile_idx = atomicAdd(counter, 1u);
        __syncthreads();
        uint32_t idx = s_tile_idx;
        if (idx >= total_tiles) break;
        int lo = 1, hi = E;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tile_offsets[mid] > idx) hi = mid; else lo = mid + 1; }
        int e = lo - 1;
        int n_groups = n_tiles / 16;
        uint32_t local = idx - tile_offsets[e];
        int m_tile = (int)(local / (uint32_t)n_groups);
        int group = (int)(local % (uint32_t)n_groups);
        uint32_t start = offsets[e], end = offsets[e + 1];
        int M_e = (int)(end - start);
        int m0 = m_tile * BM;
        if (m0 >= M_e) continue;
        int rows_valid = min(BM, M_e - m0);
        int active_rows = min(BM, ((rows_valid + 15) / 16) * 16);
        bool active = (warp * 32 < rows_valid);
        for (int nt = group * 16; nt < min((group + 1) * 16, n_tiles); ++nt) {
        int n_tile = nt;
        float acc[2][16][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) for (int j = 0; j < 16; ++j) for (int i = 0; i < 4; ++i) acc[m][j][i] = 0.0f;
        stage_w1_A(0, tid, start, m0, rows_valid, active_rows, K, nbk,
                   quant_latent, quant_latent_scale, group_token, sA, sSA);
        cp_commit();
        stage_w1_B(0, tid, e, n_tile, N, K, nbk, w1_data, w1_scale, sB[0], sSB[0]);
        cp_commit();
        for (int stage = 0; stage < n_stages; ++stage) {
            int cur = stage & 1;
            if (stage + 1 < n_stages) {
                int nxt = cur ^ 1;
                stage_w1_B(stage + 1, tid, e, n_tile, N, K, nbk, w1_data, w1_scale, sB[nxt], sSB[nxt]);
                cp_commit();
                cp_wait1();
            } else {
                cp_wait0();
            }
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    int rb = warp * 32;
                    const uint8_t* r00 = sA + (rb + groupID) * FP4_SA_STRIDE + kb * 32;
                    const uint8_t* r01 = sA + (rb + groupID + 8) * FP4_SA_STRIDE + kb * 32;
                    const uint8_t* r10 = sA + (rb + 16 + groupID) * FP4_SA_STRIDE + kb * 32;
                    const uint8_t* r11 = sA + (rb + 16 + groupID + 8) * FP4_SA_STRIDE + kb * 32;
                    uint32_t a0[4], a1[4];
                    a0[0] = *reinterpret_cast<const uint32_t*>(r00 + tid4 * 4);
                    a0[1] = *reinterpret_cast<const uint32_t*>(r01 + tid4 * 4);
                    a0[2] = *reinterpret_cast<const uint32_t*>(r00 + tid4 * 4 + 16);
                    a0[3] = *reinterpret_cast<const uint32_t*>(r01 + tid4 * 4 + 16);
                    a1[0] = *reinterpret_cast<const uint32_t*>(r10 + tid4 * 4);
                    a1[1] = *reinterpret_cast<const uint32_t*>(r11 + tid4 * 4);
                    a1[2] = *reinterpret_cast<const uint32_t*>(r10 + tid4 * 4 + 16);
                    a1[3] = *reinterpret_cast<const uint32_t*>(r11 + tid4 * 4 + 16);
                    uint32_t sfa0 = 0, sfa1 = 0;
                    if (tid4 == 0) {
                        sfa0 = *reinterpret_cast<const uint16_t*>(sSA + (rb + groupID) * 4 + kb * 2);
                        sfa1 = *reinterpret_cast<const uint16_t*>(sSA + (rb + 16 + groupID) * 4 + kb * 2);
                    } else if (tid4 == 1) {
                        sfa0 = *reinterpret_cast<const uint16_t*>(sSA + (rb + groupID + 8) * 4 + kb * 2);
                        sfa1 = *reinterpret_cast<const uint16_t*>(sSA + (rb + 16 + groupID + 8) * 4 + kb * 2);
                    }
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col = j * 8 + groupID;
                        const uint8_t* brow = sB[cur] + col * FP4_SB_STRIDE + kb * 32;
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(brow + tid4 * 4),
                                         *reinterpret_cast<const uint32_t*>(brow + tid4 * 4 + 16)};
                        uint32_t sfb = (tid4 == 0) ? *reinterpret_cast<const uint16_t*>(sSB[cur] + col * 4 + kb * 2) : 0;
                        mma_mxf4_1x(acc[0][j], a0, b, sfa0, sfb);
                        mma_mxf4_1x(acc[1][j], a1, b, sfa1, sfb);
                    }
                }
            }
            __syncthreads();
            if (stage + 1 < n_stages) {
                stage_w1_A(stage + 1, tid, start, m0, rows_valid, active_rows, K, nbk,
                           quant_latent, quant_latent_scale, group_token, sA, sSA);
                cp_commit();
            }
        }
        if (active) {
            int rb = warp * 32;
            int quad_base = lane & ~3;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int row_local = rb + m * 16 + groupID + 8 * h;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float vals[8];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        int j = b * 4 + jj;
                        float v0 = acc[m][j][h * 2];
                        float v1 = acc[m][j][h * 2 + 1];
                        float t0 = fast_tanh(v0 * inv_clamp);
                        float t1 = fast_tanh(v1 * inv_clamp);
                        float r0 = fmaxf(0.0f, t0); r0 = r0 * r0;
                        float r1 = fmaxf(0.0f, t1); r1 = r1 * r1;
                        vals[jj * 2] = r0; vals[jj * 2 + 1] = r1;
                        amax = fmaxf(amax, fmaxf(r0, r1));
                    }
                    amax = fmaxf(amax, shfl_xor_f32(amax, 1));
                    amax = fmaxf(amax, shfl_xor_f32(amax, 2));
                    uint8_t e8 = float_to_ue8m0_ceil((amax * clamp_sq) * (1.0f / 6.0f));
                    float inv = inv_from_e8(e8);
                    float qscale = clamp_sq * inv;
                    uint32_t x = 0;
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        float q0 = vals[jj * 2] * qscale;
                        float q1 = vals[jj * 2 + 1] * qscale;
                        x |= static_cast<uint32_t>(f32x2_to_e2m1x2_m(q0, q1)) << (8 * jj);
                    }
                    uint32_t x0 = shfl_idx_u32(x, quad_base + 0);
                    uint32_t x1 = shfl_idx_u32(x, quad_base + 1);
                    uint32_t x2 = shfl_idx_u32(x, quad_base + 2);
                    uint32_t x3 = shfl_idx_u32(x, quad_base + 3);
                    // Why: generic prmt.b32 has no zeroing selector (a 0 nibble copies byte 0 of the first
                    // operand), so OR-ing two half-filled permutes leaks foreign codes; merge with a third prmt.
                    uint32_t sel = (uint32_t)tid4 | ((uint32_t)(4 + tid4) << 4);
                    uint32_t outv = prmt_b32_m(prmt_b32_m(x0, x1, sel), prmt_b32_m(x2, x3, sel), 0x5410u);
                    if (row_local < rows_valid) {
                        uint32_t row_global = start + (uint32_t)m0 + (uint32_t)row_local;
                        *reinterpret_cast<uint32_t*>(inter_fp4 + (size_t)row_global * (N / 2) + n_tile * (BN / 2) + b * 16 + tid4 * 4) = outv;
                        if (tid4 == 0) {
                            int blk = n_tile * 4 + b;
                            inter_scale[(size_t)row_global * (N / 32) + blk] = e8;
                        }
                    }
                }
            }
            }
        }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(THREADS, 2) moe_w2_fp4_kernel(
    const uint8_t* __restrict__ inter_fp4, const uint8_t* __restrict__ inter_scale,
    const uint8_t* __restrict__ w2_data, const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ group_weight, const uint32_t* __restrict__ group_slot,
    const uint32_t* __restrict__ offsets,
    bf16* __restrict__ assign_out,
    const uint32_t* __restrict__ tile_offsets, uint32_t* __restrict__ counter,
    int E, int N, int K, int n_tiles)
{
    __shared__ __align__(16) uint8_t sA[BM * FP4_SA_STRIDE];
    __shared__ __align__(16) uint8_t sB[2][BN * FP4_SB_STRIDE];
    __shared__ __align__(16) uint8_t sSA[BM * 4];
    __shared__ __align__(16) uint8_t sSB[2][BN * 4];
    __shared__ uint32_t s_tile_idx;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int nbk = K / 32;
    const int n_stages = nbk / 4;
    const uint32_t total_tiles = tile_offsets[E];
    while (true) {
        if (tid == 0) s_tile_idx = atomicAdd(counter, 1u);
        __syncthreads();
        uint32_t idx = s_tile_idx;
        if (idx >= total_tiles) break;
        int lo = 1, hi = E;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (tile_offsets[mid] > idx) hi = mid; else lo = mid + 1; }
        int e = lo - 1;
        uint32_t local = idx - tile_offsets[e];
        int m_tile = (int)(local / (uint32_t)n_tiles);
        int n_tile = (int)(local % (uint32_t)n_tiles);
        uint32_t start = offsets[e], end = offsets[e + 1];
        int M_e = (int)(end - start);
        int m0 = m_tile * BM;
        if (m0 >= M_e) continue;
        int rows_valid = min(BM, M_e - m0);
        int active_rows = min(BM, ((rows_valid + 15) / 16) * 16);
        bool active = (warp * 32 < rows_valid);
        float acc[2][16][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) for (int j = 0; j < 16; ++j) for (int i = 0; i < 4; ++i) acc[m][j][i] = 0.0f;
        stage_w2_A(0, tid, start, m0, rows_valid, active_rows, K, nbk,
                   inter_fp4, inter_scale, sA, sSA);
        cp_commit();
        stage_w2_B(0, tid, e, n_tile, N, K, nbk, w2_data, w2_scale, sB[0], sSB[0]);
        cp_commit();
        for (int stage = 0; stage < n_stages; ++stage) {
            int cur = stage & 1;
            if (stage + 1 < n_stages) {
                int nxt = cur ^ 1;
                stage_w2_B(stage + 1, tid, e, n_tile, N, K, nbk, w2_data, w2_scale, sB[nxt], sSB[nxt]);
                cp_commit();
                cp_wait1();
            } else {
                cp_wait0();
            }
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    int rb = warp * 32;
                    const uint8_t* r00 = sA + (rb + groupID) * FP4_SA_STRIDE + kb * 32;
                    const uint8_t* r01 = sA + (rb + groupID + 8) * FP4_SA_STRIDE + kb * 32;
                    const uint8_t* r10 = sA + (rb + 16 + groupID) * FP4_SA_STRIDE + kb * 32;
                    const uint8_t* r11 = sA + (rb + 16 + groupID + 8) * FP4_SA_STRIDE + kb * 32;
                    uint32_t a0[4], a1[4];
                    a0[0] = *reinterpret_cast<const uint32_t*>(r00 + tid4 * 4);
                    a0[1] = *reinterpret_cast<const uint32_t*>(r01 + tid4 * 4);
                    a0[2] = *reinterpret_cast<const uint32_t*>(r00 + tid4 * 4 + 16);
                    a0[3] = *reinterpret_cast<const uint32_t*>(r01 + tid4 * 4 + 16);
                    a1[0] = *reinterpret_cast<const uint32_t*>(r10 + tid4 * 4);
                    a1[1] = *reinterpret_cast<const uint32_t*>(r11 + tid4 * 4);
                    a1[2] = *reinterpret_cast<const uint32_t*>(r10 + tid4 * 4 + 16);
                    a1[3] = *reinterpret_cast<const uint32_t*>(r11 + tid4 * 4 + 16);
                    uint32_t sfa0 = 0, sfa1 = 0;
                    if (tid4 == 0) {
                        sfa0 = *reinterpret_cast<const uint16_t*>(sSA + (rb + groupID) * 4 + kb * 2);
                        sfa1 = *reinterpret_cast<const uint16_t*>(sSA + (rb + 16 + groupID) * 4 + kb * 2);
                    } else if (tid4 == 1) {
                        sfa0 = *reinterpret_cast<const uint16_t*>(sSA + (rb + groupID + 8) * 4 + kb * 2);
                        sfa1 = *reinterpret_cast<const uint16_t*>(sSA + (rb + 16 + groupID + 8) * 4 + kb * 2);
                    }
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col = j * 8 + groupID;
                        const uint8_t* brow = sB[cur] + col * FP4_SB_STRIDE + kb * 32;
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(brow + tid4 * 4),
                                         *reinterpret_cast<const uint32_t*>(brow + tid4 * 4 + 16)};
                        uint32_t sfb = (tid4 == 0) ? *reinterpret_cast<const uint16_t*>(sSB[cur] + col * 4 + kb * 2) : 0;
                        mma_mxf4_1x(acc[0][j], a0, b, sfa0, sfb);
                        mma_mxf4_1x(acc[1][j], a1, b, sfa1, sfb);
                    }
                }
            }
            __syncthreads();
            if (stage + 1 < n_stages) {
                stage_w2_A(stage + 1, tid, start, m0, rows_valid, active_rows, K, nbk,
                           inter_fp4, inter_scale, sA, sSA);
                cp_commit();
            }
        }
        if (active) {
            int rb = warp * 32;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int col_base = n_tile * BN + j * 8 + tid4 * 2;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int row_local = rb + m * 16 + groupID + 8 * h;
                    if (row_local < rows_valid) {
                        uint32_t row_global = start + (uint32_t)m0 + (uint32_t)row_local;
                        uint32_t slot = group_slot[row_global];
                        float w = group_weight[row_global];
                        float v0 = acc[m][j][h * 2] * w;
                        float v1 = acc[m][j][h * 2 + 1] * w;
                        if (col_base + 1 < N) {
                            __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                            *reinterpret_cast<uint32_t*>(assign_out + (size_t)slot * N + col_base) = *reinterpret_cast<const uint32_t*>(&b2);
                        } else if (col_base < N) {
                            assign_out[(size_t)slot * N + col_base] = f2bf(v0);
                        }
                    }
                }
            }
            }
        }
        __syncthreads();
    }
}

extern "C" void nc_moe_w1_fp4(
    const void* quant_latent, const void* quant_latent_scale,
    const void* group_token, const void* offsets,
    const void* w1_data, const void* w1_scale,
    void* inter_fp4, void* inter_scale,
    const void* tile_offsets, void* counter,
    int E, int N, int K, int n_tiles, float clamp_scale, void* stream)
{
    moe_w1_fp4_kernel<<<144, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(quant_latent), static_cast<const uint8_t*>(quant_latent_scale),
        static_cast<const uint32_t*>(group_token), static_cast<const uint32_t*>(offsets),
        static_cast<const uint8_t*>(w1_data), static_cast<const uint8_t*>(w1_scale),
        static_cast<uint8_t*>(inter_fp4), static_cast<uint8_t*>(inter_scale),
        static_cast<const uint32_t*>(tile_offsets), static_cast<uint32_t*>(counter),
        E, N, K, n_tiles, clamp_scale);
}
extern "C" void nc_moe_w2_fp4(
    const void* inter_fp4, const void* inter_scale,
    const void* w2_data, const void* w2_scale,
    const void* group_weight, const void* group_slot, const void* offsets,
    void* assign_out,
    const void* tile_offsets, void* counter,
    int E, int N, int K, int n_tiles, void* stream)
{
    moe_w2_fp4_kernel<<<144, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(inter_fp4), static_cast<const uint8_t*>(inter_scale),
        static_cast<const uint8_t*>(w2_data), static_cast<const uint8_t*>(w2_scale),
        static_cast<const float*>(group_weight), static_cast<const uint32_t*>(group_slot),
        static_cast<const uint32_t*>(offsets),
        static_cast<bf16*>(assign_out),
        static_cast<const uint32_t*>(tile_offsets), static_cast<uint32_t*>(counter),
        E, N, K, n_tiles);
}
