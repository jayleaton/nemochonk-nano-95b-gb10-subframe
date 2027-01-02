#include "common.cuh"

static __device__ __forceinline__ float fast_tanh(float x) {
    return tanhf(x);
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
// W4A16 fast path (prefill/verify, BM=96, BN=128, KSTAGE=64):
// BF16 activations x MXFP4 weights (dequantized to BF16 in smem).
// Padded shared-memory strides avoid bank conflicts on MMA fragment loads:
//   A/B row stride 144 B (36 words -> bank = lane), packed-B stride 48 B.
// Single-buffered A/B, double-buffered packed-B/scales.
// smem = 45568 B -> 2 blocks/SM on sm_121.
// ---------------------------------------------------------------------------
constexpr int BM = 96, BN = 128, THREADS = 192;
constexpr int KSTAGE = 64;
constexpr int STRIDE_A = 144;
constexpr int STRIDE_B = 144;
constexpr int STRIDE_BP = 48;
constexpr int SMEM_A = BM * STRIDE_A;
constexpr int SMEM_BP = BN * STRIDE_BP;
constexpr int SMEM_B = BN * STRIDE_B;
constexpr int SMEM_SB = BN * 4;
constexpr int SMEM_BYTES = SMEM_A + 2 * SMEM_BP + SMEM_B + 2 * SMEM_SB;

static __device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ uint2 dequant_fp4x4_to_bf16x4(uint16_t p, float scale) {
    uint8_t b0 = static_cast<uint8_t>(p & 0xFF);
    uint8_t b1 = static_cast<uint8_t>(p >> 8);
    float2 f0 = decode_fp4x2(b0);
    float2 f1 = decode_fp4x2(b1);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&o0);
    out.y = *reinterpret_cast<const uint32_t*>(&o1);
    return out;
}

static __device__ __forceinline__ void stage_A_w1_bf16(
    int stage64, int tid, uint32_t start, int m0, int rows_valid, int active_rows,
    int K, const uint8_t* src, const uint32_t* gt, uint8_t* sA)
{
    int k0 = stage64 * KSTAGE;
    for (int task = tid; task < BM * 8; task += THREADS) {
        int r = task >> 3;
        int chunk = task & 7;
        if (r >= active_rows) continue;
        uint8_t* dst = sA + r * STRIDE_A + chunk * 16;
        if (r < rows_valid) {
            uint32_t assignment = start + (uint32_t)m0 + (uint32_t)r;
            uint32_t token = gt[assignment];
            cp_async16(dst, src + (size_t)token * K * 2 + (size_t)k0 * 2 + chunk * 16);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ void stage_A_w2_bf16(
    int stage64, int tid, uint32_t start, int m0, int rows_valid, int active_rows,
    int K, const uint8_t* src, uint8_t* sA)
{
    int k0 = stage64 * KSTAGE;
    for (int task = tid; task < BM * 8; task += THREADS) {
        int r = task >> 3;
        int chunk = task & 7;
        if (r >= active_rows) continue;
        uint8_t* dst = sA + r * STRIDE_A + chunk * 16;
        if (r < rows_valid) {
            uint32_t row_global = start + (uint32_t)m0 + (uint32_t)r;
            cp_async16(dst, src + (size_t)row_global * K * 2 + (size_t)k0 * 2 + chunk * 16);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ void stage_B_packed_64(
    int stage64, int tid, int e, int n_tile, int N, int K, int nbk,
    const uint8_t* w, uint8_t* sBp)
{
    int n_tiles = N / BN;
    int n_stages_128 = K / 128;
    int stage128 = stage64 >> 1;
    int sub = stage64 & 1;
    const uint8_t* tile = w + (((size_t)e * n_tiles + n_tile) * n_stages_128 + stage128) * (BN * 64);
    const uint8_t* sub_tile = tile + sub * 32;
    for (int task = tid; task < BN * 2; task += THREADS) {
        int col = task >> 1;
        int chunk = task & 1;
        cp_async16(sBp + col * STRIDE_BP + chunk * 16, sub_tile + col * 64 + chunk * 16);
    }
}

static __device__ __forceinline__ void load_scales_128(
    int stage128, int tid, int e, int n_tile, int N, int K, int nbk,
    const uint8_t* ws, uint8_t* sSB)
{
    for (int col = tid; col < BN; col += THREADS) {
        int n = n_tile * BN + col;
        if (n < N) {
            const uint8_t* sp = ws + ((size_t)e * N + n) * nbk + stage128 * 4;
            cp_async4(sSB + col * 4, sp);
        } else {
            *reinterpret_cast<uint32_t*>(sSB + col * 4) = 0u;
        }
    }
}

static __device__ __forceinline__ void dequant_B_bf16(int tid, const uint8_t* sBp, const uint8_t* sSB, int sub, uint8_t* sB) {
    for (int task = tid; task < BN * 8; task += THREADS) {
        int col = task >> 3;
        int chunk = task & 7;
        uint32_t word = *reinterpret_cast<const uint32_t*>(sBp + col * STRIDE_BP + chunk * 4);
        int block = chunk >> 2;
        float scale = ue8m0_to_float(sSB[col * 4 + sub * 2 + block]);
        uint2 lo = dequant_fp4x4_to_bf16x4(static_cast<uint16_t>(word & 0xFFFFu), scale);
        uint2 hi = dequant_fp4x4_to_bf16x4(static_cast<uint16_t>(word >> 16), scale);
        uint4 out = make_uint4(lo.x, lo.y, hi.x, hi.y);
        *reinterpret_cast<uint4*>(sB + col * STRIDE_B + chunk * 16) = out;
    }
}

__global__ void __launch_bounds__(THREADS, 2) moe_w1_w4a16_kernel(
    const uint8_t* __restrict__ latent_bf16, const uint32_t* __restrict__ group_token,
    const uint32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w1_data, const uint8_t* __restrict__ w1_scale,
    uint8_t* __restrict__ inter_bf16,
    const uint32_t* __restrict__ tile_offsets, uint32_t* __restrict__ counter,
    int E, int N, int K, int n_tiles, float clamp_scale)
{
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sA = smem;
    uint8_t* sBp0 = sA + SMEM_A;
    uint8_t* sBp1 = sBp0 + SMEM_BP;
    uint8_t* sB = sBp1 + SMEM_BP;
    uint8_t* sSB0 = sB + SMEM_B;
    uint8_t* sSB1 = sSB0 + SMEM_SB;
    __shared__ uint32_t s_tile_idx;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int nbk = K / 32;
    const int n_stages64 = K / KSTAGE;
    const float inv_clamp = 1.0f / clamp_scale;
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
        bool active = (warp * 16 < rows_valid);
        for (int nt = group * 16; nt < min((group + 1) * 16, n_tiles); ++nt) {
        int n_tile = nt;
        float acc[16][4];
        #pragma unroll
        for (int j = 0; j < 16; ++j) for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
        stage_A_w1_bf16(0, tid, start, m0, rows_valid, active_rows, K, latent_bf16, group_token, sA);
        stage_B_packed_64(0, tid, e, n_tile, N, K, nbk, w1_data, sBp0);
        load_scales_128(0, tid, e, n_tile, N, K, nbk, w1_scale, sSB0);
        cp_commit();
        cp_wait0();
        __syncthreads();
        dequant_B_bf16(tid, sBp0, sSB0, 0, sB);
        __syncthreads();
        for (int stage64 = 0; stage64 < n_stages64; ++stage64) {
            int cur = stage64 & 1;
            int nxt = cur ^ 1;
            uint8_t* sBp_nxt = (nxt == 0) ? sBp0 : sBp1;
            if (stage64 + 1 < n_stages64) {
                stage_B_packed_64(stage64 + 1, tid, e, n_tile, N, K, nbk, w1_data, sBp_nxt);
                if (((stage64 + 1) & 1) == 0) {
                    int next_scale_idx = ((stage64 + 1) >> 1) & 1;
                    uint8_t* sSB_nxt = (next_scale_idx == 0) ? sSB0 : sSB1;
                    load_scales_128((stage64 + 1) >> 1, tid, e, n_tile, N, K, nbk, w1_scale, sSB_nxt);
                }
                cp_commit();
            }
            if (active) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int rb = warp * 16;
                    const uint8_t* a00 = sA + (rb + groupID) * STRIDE_A + ks * 32 + tid4 * 4;
                    const uint8_t* a01 = sA + (rb + groupID + 8) * STRIDE_A + ks * 32 + tid4 * 4;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(a00);
                    a[1] = *reinterpret_cast<const uint32_t*>(a01);
                    a[2] = *reinterpret_cast<const uint32_t*>(a00 + 16);
                    a[3] = *reinterpret_cast<const uint32_t*>(a01 + 16);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col = j * 8 + groupID;
                        const uint8_t* brow = sB + col * STRIDE_B + ks * 32;
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(brow + tid4 * 4),
                                         *reinterpret_cast<const uint32_t*>(brow + tid4 * 4 + 16)};
                        mma_bf16(acc[j], a, b);
                    }
                }
            }
            __syncthreads();
            if (stage64 + 1 < n_stages64) {
                cp_wait0();
                __syncthreads();
                int next_scale_idx = ((stage64 + 1) >> 1) & 1;
                uint8_t* sSB_next_cur = (next_scale_idx == 0) ? sSB0 : sSB1;
                int next_sub = (stage64 + 1) & 1;
                dequant_B_bf16(tid, sBp_nxt, sSB_next_cur, next_sub, sB);
                stage_A_w1_bf16(stage64 + 1, tid, start, m0, rows_valid, active_rows, K, latent_bf16, group_token, sA);
                cp_commit();
                cp_wait0();
                __syncthreads();
            }
        }
        if (active) {
            int rb = warp * 16;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int row_local = rb + groupID + 8 * h;
                if (row_local < rows_valid) {
                    uint32_t row_global = start + (uint32_t)m0 + (uint32_t)row_local;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col_base = n_tile * BN + j * 8 + tid4 * 2;
                        float v0 = acc[j][h * 2];
                        float v1 = acc[j][h * 2 + 1];
                        float t0 = tanhf(v0 * inv_clamp);
                        float t1 = tanhf(v1 * inv_clamp);
                        float r0 = fmaxf(0.0f, t0) * clamp_scale; r0 = r0 * r0;
                        float r1 = fmaxf(0.0f, t1) * clamp_scale; r1 = r1 * r1;
                        __nv_bfloat162 b2 = __floats2bfloat162_rn(r0, r1);
                        *reinterpret_cast<uint32_t*>(inter_bf16 + (size_t)row_global * N * 2 + col_base * 2) = *reinterpret_cast<const uint32_t*>(&b2);
                    }
                }
            }
        }
        __syncthreads();
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(THREADS, 2) moe_w2_w4a16_kernel(
    const uint8_t* __restrict__ inter_bf16,
    const uint8_t* __restrict__ w2_data, const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ group_weight, const uint32_t* __restrict__ group_slot,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ assign_out,
    const uint32_t* __restrict__ tile_offsets, uint32_t* __restrict__ counter,
    int E, int N, int K, int n_tiles)
{
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sA = smem;
    uint8_t* sBp0 = sA + SMEM_A;
    uint8_t* sBp1 = sBp0 + SMEM_BP;
    uint8_t* sB = sBp1 + SMEM_BP;
    uint8_t* sSB0 = sB + SMEM_B;
    uint8_t* sSB1 = sSB0 + SMEM_SB;
    __shared__ uint32_t s_tile_idx;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int nbk = K / 32;
    const int n_stages64 = K / KSTAGE;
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
        bool active = (warp * 16 < rows_valid);
        float acc[16][4];
        #pragma unroll
        for (int j = 0; j < 16; ++j) for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
        stage_A_w2_bf16(0, tid, start, m0, rows_valid, active_rows, K, inter_bf16, sA);
        stage_B_packed_64(0, tid, e, n_tile, N, K, nbk, w2_data, sBp0);
        load_scales_128(0, tid, e, n_tile, N, K, nbk, w2_scale, sSB0);
        cp_commit();
        cp_wait0();
        __syncthreads();
        dequant_B_bf16(tid, sBp0, sSB0, 0, sB);
        __syncthreads();
        for (int stage64 = 0; stage64 < n_stages64; ++stage64) {
            int cur = stage64 & 1;
            int nxt = cur ^ 1;
            uint8_t* sBp_nxt = (nxt == 0) ? sBp0 : sBp1;
            if (stage64 + 1 < n_stages64) {
                stage_B_packed_64(stage64 + 1, tid, e, n_tile, N, K, nbk, w2_data, sBp_nxt);
                if (((stage64 + 1) & 1) == 0) {
                    int next_scale_idx = ((stage64 + 1) >> 1) & 1;
                    uint8_t* sSB_nxt = (next_scale_idx == 0) ? sSB0 : sSB1;
                    load_scales_128((stage64 + 1) >> 1, tid, e, n_tile, N, K, nbk, w2_scale, sSB_nxt);
                }
                cp_commit();
            }
            if (active) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int rb = warp * 16;
                    const uint8_t* a00 = sA + (rb + groupID) * STRIDE_A + ks * 32 + tid4 * 4;
                    const uint8_t* a01 = sA + (rb + groupID + 8) * STRIDE_A + ks * 32 + tid4 * 4;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(a00);
                    a[1] = *reinterpret_cast<const uint32_t*>(a01);
                    a[2] = *reinterpret_cast<const uint32_t*>(a00 + 16);
                    a[3] = *reinterpret_cast<const uint32_t*>(a01 + 16);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col = j * 8 + groupID;
                        const uint8_t* brow = sB + col * STRIDE_B + ks * 32;
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(brow + tid4 * 4),
                                         *reinterpret_cast<const uint32_t*>(brow + tid4 * 4 + 16)};
                        mma_bf16(acc[j], a, b);
                    }
                }
            }
            __syncthreads();
            if (stage64 + 1 < n_stages64) {
                cp_wait0();
                __syncthreads();
                int next_scale_idx = ((stage64 + 1) >> 1) & 1;
                uint8_t* sSB_next_cur = (next_scale_idx == 0) ? sSB0 : sSB1;
                int next_sub = (stage64 + 1) & 1;
                dequant_B_bf16(tid, sBp_nxt, sSB_next_cur, next_sub, sB);
                stage_A_w2_bf16(stage64 + 1, tid, start, m0, rows_valid, active_rows, K, inter_bf16, sA);
                cp_commit();
                cp_wait0();
                __syncthreads();
            }
        }
        if (active) {
            int rb = warp * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int col_base = n_tile * BN + j * 8 + tid4 * 2;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int row_local = rb + groupID + 8 * h;
                    if (row_local < rows_valid) {
                        uint32_t row_global = start + (uint32_t)m0 + (uint32_t)row_local;
                        uint32_t slot = group_slot[row_global];
                        float w = group_weight[row_global];
                        float v0 = acc[j][h * 2] * w;
                        float v1 = acc[j][h * 2 + 1] * w;
                        assign_out[(size_t)slot * N + col_base] = v0;
                        assign_out[(size_t)slot * N + col_base + 1] = v1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" void nc_moe_w1_w4a16(
    const void* latent_bf16, const void* group_token, const void* offsets,
    const void* w1_data, const void* w1_scale,
    void* inter_bf16,
    const void* tile_offsets, void* counter,
    int E, int N, int K, int n_tiles, float clamp_scale, void* stream)
{
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(moe_w1_w4a16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        attr_set = true;
    }
    moe_w1_w4a16_kernel<<<96, THREADS, SMEM_BYTES, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(latent_bf16), static_cast<const uint32_t*>(group_token),
        static_cast<const uint32_t*>(offsets),
        static_cast<const uint8_t*>(w1_data), static_cast<const uint8_t*>(w1_scale),
        static_cast<uint8_t*>(inter_bf16),
        static_cast<const uint32_t*>(tile_offsets), static_cast<uint32_t*>(counter),
        E, N, K, n_tiles, clamp_scale);
}

extern "C" void nc_moe_w2_w4a16(
    const void* inter_bf16,
    const void* w2_data, const void* w2_scale,
    const void* group_weight, const void* group_slot, const void* offsets,
    void* assign_out,
    const void* tile_offsets, void* counter,
    int E, int N, int K, int n_tiles, void* stream)
{
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(moe_w2_w4a16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        attr_set = true;
    }
    moe_w2_w4a16_kernel<<<96, THREADS, SMEM_BYTES, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(inter_bf16),
        static_cast<const uint8_t*>(w2_data), static_cast<const uint8_t*>(w2_scale),
        static_cast<const float*>(group_weight), static_cast<const uint32_t*>(group_slot),
        static_cast<const uint32_t*>(offsets),
        static_cast<float*>(assign_out),
        static_cast<const uint32_t*>(tile_offsets), static_cast<uint32_t*>(counter),
        E, N, K, n_tiles);
}
