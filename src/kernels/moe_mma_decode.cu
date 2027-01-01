#include "common.cuh"

static __device__ __forceinline__ float fast_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float inv_from_e8(uint8_t e8) {
    if (e8 == 0) return 0.0f;
    return __uint_as_float((254u - (uint32_t)e8) << 23);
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

// ---------------------------------------------------------------------------
// W4A8 fast path (decode/verify, BM=96, BN=128): e4m3 activations x e2m1 MXFP4 weights
// ---------------------------------------------------------------------------
constexpr int BM = 96, BN = 128, THREADS = 192;

static __device__ __forceinline__ float shfl_xor_f32(float v, int off) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(off));
    return r;
}

static __device__ __forceinline__ void mma_mxf8_e4m3_e2m1(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "n"((uint16_t)0), "n"((uint16_t)0),
          "r"(sfb), "n"((uint16_t)0), "n"((uint16_t)0));
}

static __device__ __forceinline__ void expand_fp4_chunk(const uint4& p, uint4& out0, uint4& out1) {
    uint32_t words[4] = {p.x, p.y, p.z, p.w};
    uint32_t exp[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t x = words[i];
        uint32_t lo = (x & 0x0F0F0F0Fu) << 2;
        uint32_t hi = ((x >> 4) & 0x0F0F0F0Fu) << 2;
        exp[2 * i] = (lo & 0x000000FFu) | ((hi & 0x000000FFu) << 8) |
                     ((lo & 0x0000FF00u) << 8) | ((hi & 0x0000FF00u) << 16);
        exp[2 * i + 1] = ((lo >> 16) & 0x000000FFu) | (((hi >> 16) & 0x000000FFu) << 8) |
                         (((lo >> 24) & 0x000000FFu) << 16) | (((hi >> 24) & 0x000000FFu) << 24);
    }
    out0 = make_uint4(exp[0], exp[1], exp[2], exp[3]);
    out1 = make_uint4(exp[4], exp[5], exp[6], exp[7]);
}

static __device__ __forceinline__ void stage_A(
    int stage, int tid, uint32_t start, int m0, int rows_valid, int active_rows,
    int K, int nbk, const uint8_t* qlat, const uint8_t* qlat_s, const uint32_t* gt,
    uint8_t* sA, uint8_t* sSA)
{
    int base = stage * 4;
    int k_stage_base = stage * 128;
    for (int task = tid; task < BM * 8; task += THREADS) {
        int r = task >> 3;
        int chunk = task & 7;
        if (r >= active_rows) continue;
        uint8_t* dst = sA + r * 128 + chunk * 16;
        if (r < rows_valid) {
            uint32_t assignment = start + (uint32_t)m0 + (uint32_t)r;
            uint32_t token = gt[assignment];
            cp_async16(dst, qlat + (size_t)token * K + k_stage_base + chunk * 16);
            if (chunk == 0) cp_async4(sSA + r * 4, qlat_s + (size_t)token * nbk + base);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            if (chunk == 0) *reinterpret_cast<uint32_t*>(sSA + r * 4) = 0u;
        }
    }
}

static __device__ __forceinline__ void stage_A_w2(
    int stage, int tid, uint32_t start, int m0, int rows_valid, int active_rows,
    int K, int nbk, const uint8_t* inter, const uint8_t* inter_s,
    uint8_t* sA, uint8_t* sSA)
{
    int base = stage * 4;
    int k_stage_base = stage * 128;
    for (int task = tid; task < BM * 8; task += THREADS) {
        int r = task >> 3;
        int chunk = task & 7;
        if (r >= active_rows) continue;
        uint8_t* dst = sA + r * 128 + chunk * 16;
        if (r < rows_valid) {
            uint32_t row_global = start + (uint32_t)m0 + (uint32_t)r;
            cp_async16(dst, inter + (size_t)row_global * K + k_stage_base + chunk * 16);
            if (chunk == 0) cp_async4(sSA + r * 4, inter_s + (size_t)row_global * nbk + base);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            if (chunk == 0) *reinterpret_cast<uint32_t*>(sSA + r * 4) = 0u;
        }
    }
}

static __device__ __forceinline__ void stage_B_packed(
    int stage, int tid, int e, int n_tile, int N, int K, int nbk,
    const uint8_t* w, const uint8_t* ws, uint8_t* sBp, uint8_t* sSB)
{
    int base = stage * 4;
    int n_tiles = N / BN;
    int n_stages = K / 128;
    const uint8_t* tile = w + (((size_t)e * n_tiles + n_tile) * n_stages + stage) * (BN * 64);
    for (int task = tid; task < 4 * BN; task += THREADS) {
        int col = task >> 2;
        int chunk = task & 3;
        cp_async16(sBp + col * 64 + chunk * 16, tile + task * 16);
    }
    for (int col = tid; col < BN; col += THREADS) {
        int n = n_tile * BN + col;
        if (n < N) cp_async4(sSB + col * 4, ws + ((size_t)e * N + n) * nbk + base);
        else *reinterpret_cast<uint32_t*>(sSB + col * 4) = 0u;
    }
}

static __device__ __forceinline__ void expand_B(int tid, const uint8_t* sBp, uint8_t* sB) {
    for (int task = tid; task < 4 * BN; task += THREADS) {
        int col = task >> 2;
        int chunk = task & 3;
        uint4 p = *reinterpret_cast<const uint4*>(sBp + col * 64 + chunk * 16);
        uint4 o0, o1;
        expand_fp4_chunk(p, o0, o1);
        uint4* dst = reinterpret_cast<uint4*>(sB + col * 128 + chunk * 32);
        dst[0] = o0;
        dst[1] = o1;
    }
}

__global__ void moe_w1_w4a8_decode_kernel(
    const uint8_t* __restrict__ quant_latent, const uint8_t* __restrict__ quant_latent_scale,
    const uint32_t* __restrict__ group_token, const uint32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w1_data, const uint8_t* __restrict__ w1_scale,
    uint8_t* __restrict__ inter_fp8, uint8_t* __restrict__ inter_scale,
    const uint32_t* __restrict__ tile_offsets, uint32_t* __restrict__ counter,
    int E, int N, int K, int n_tiles, float clamp_scale)
{
    __shared__ __align__(16) uint8_t sA[BM * 128];
    __shared__ __align__(16) uint8_t sSA[BM * 4];
    __shared__ __align__(16) uint8_t sBp[BN * 64];
    __shared__ __align__(16) uint8_t sB[BN * 128];
    __shared__ __align__(16) uint8_t sSB[BN * 4];
    __shared__ uint32_t s_tile_idx;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int nbk = K / 32;
    const int n_stages = nbk / 4;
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
        for (int stage = 0; stage < n_stages; ++stage) {
            stage_A(stage, tid, start, m0, rows_valid, active_rows, K, nbk,
                    quant_latent, quant_latent_scale, group_token, sA, sSA);
            stage_B_packed(stage, tid, e, n_tile, N, K, nbk, w1_data, w1_scale, sBp, sSB);
            cp_commit(); cp_wait0();
            __syncthreads();
            expand_B(tid, sBp, sB);
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int rb = warp * 16;
                    const uint8_t* a0p = sA + (rb + groupID) * 128 + kb * 32 + tid4 * 4;
                    const uint8_t* a1p = sA + (rb + groupID + 8) * 128 + kb * 32 + tid4 * 4;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(a0p);
                    a[1] = *reinterpret_cast<const uint32_t*>(a1p);
                    a[2] = *reinterpret_cast<const uint32_t*>(a0p + 16);
                    a[3] = *reinterpret_cast<const uint32_t*>(a1p + 16);
                    uint32_t sfa = 0;
                    if (tid4 == 0) sfa = sSA[(rb + groupID) * 4 + kb];
                    else if (tid4 == 1) sfa = sSA[(rb + groupID + 8) * 4 + kb];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col = j * 8 + groupID;
                        const uint8_t* brow = sB + col * 128 + kb * 32;
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(brow + tid4 * 4),
                                         *reinterpret_cast<const uint32_t*>(brow + tid4 * 4 + 16)};
                        uint32_t sfb = (tid4 == 0) ? sSB[col * 4 + kb] : 0;
                        mma_mxf8_e4m3_e2m1(acc[j], a, b, sfa, sfb);
                    }
                }
            }
            __syncthreads();
        }
        if (active) {
            int rb = warp * 16;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int row_local = rb + groupID + 8 * h;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float vals[8];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        int j = b * 4 + jj;
                        float v0 = acc[j][h * 2];
                        float v1 = acc[j][h * 2 + 1];
                        float t0 = fast_tanh(v0 * inv_clamp);
                        float t1 = fast_tanh(v1 * inv_clamp);
                        float r0 = fmaxf(0.0f, t0) * clamp_scale; r0 = r0 * r0;
                        float r1 = fmaxf(0.0f, t1) * clamp_scale; r1 = r1 * r1;
                        vals[jj * 2] = r0; vals[jj * 2 + 1] = r1;
                        amax = fmaxf(amax, fmaxf(r0, r1));
                    }
                    amax = fmaxf(amax, shfl_xor_f32(amax, 1));
                    amax = fmaxf(amax, shfl_xor_f32(amax, 2));
                    uint8_t e8 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
                    float inv = inv_from_e8(e8);
                    if (row_local < rows_valid) {
                        uint32_t row_global = start + (uint32_t)m0 + (uint32_t)row_local;
                        #pragma unroll
                        for (int jj = 0; jj < 4; ++jj) {
                            int j = b * 4 + jj;
                            int col0 = n_tile * BN + j * 8 + tid4 * 2;
                            float q0 = fminf(fmaxf(vals[jj * 2] * inv, -448.0f), 448.0f);
                            float q1 = fminf(fmaxf(vals[jj * 2 + 1] * inv, -448.0f), 448.0f);
                            uint16_t packed = (uint16_t)fp8_e4m3_bits(q0) | ((uint16_t)fp8_e4m3_bits(q1) << 8);
                            *reinterpret_cast<uint16_t*>(inter_fp8 + (size_t)row_global * N + col0) = packed;
                        }
                        if (tid4 == 0) {
                            int blk = n_tile * 4 + b;
                            inter_scale[(size_t)row_global * (N / 32) + blk] = e8;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void moe_w2_w4a8_decode_kernel(
    const uint8_t* __restrict__ inter_fp8, const uint8_t* __restrict__ inter_scale,
    const uint8_t* __restrict__ w2_data, const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ group_weight, const uint32_t* __restrict__ group_slot,
    const uint32_t* __restrict__ offsets,
    bf16* __restrict__ assign_out,
    const uint32_t* __restrict__ tile_offsets, uint32_t* __restrict__ counter,
    int E, int N, int K, int n_tiles)
{
    __shared__ __align__(16) uint8_t sA[BM * 128];
    __shared__ __align__(16) uint8_t sSA[BM * 4];
    __shared__ __align__(16) uint8_t sBp[BN * 64];
    __shared__ __align__(16) uint8_t sB[BN * 128];
    __shared__ __align__(16) uint8_t sSB[BN * 4];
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
        bool active = (warp * 16 < rows_valid);
        float acc[16][4];
        #pragma unroll
        for (int j = 0; j < 16; ++j) for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
        for (int stage = 0; stage < n_stages; ++stage) {
            stage_A_w2(stage, tid, start, m0, rows_valid, active_rows, K, nbk,
                       inter_fp8, inter_scale, sA, sSA);
            stage_B_packed(stage, tid, e, n_tile, N, K, nbk, w2_data, w2_scale, sBp, sSB);
            cp_commit(); cp_wait0();
            __syncthreads();
            expand_B(tid, sBp, sB);
            __syncthreads();
            if (active) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int rb = warp * 16;
                    const uint8_t* a0p = sA + (rb + groupID) * 128 + kb * 32 + tid4 * 4;
                    const uint8_t* a1p = sA + (rb + groupID + 8) * 128 + kb * 32 + tid4 * 4;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(a0p);
                    a[1] = *reinterpret_cast<const uint32_t*>(a1p);
                    a[2] = *reinterpret_cast<const uint32_t*>(a0p + 16);
                    a[3] = *reinterpret_cast<const uint32_t*>(a1p + 16);
                    uint32_t sfa = 0;
                    if (tid4 == 0) sfa = sSA[(rb + groupID) * 4 + kb];
                    else if (tid4 == 1) sfa = sSA[(rb + groupID + 8) * 4 + kb];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int col = j * 8 + groupID;
                        const uint8_t* brow = sB + col * 128 + kb * 32;
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(brow + tid4 * 4),
                                         *reinterpret_cast<const uint32_t*>(brow + tid4 * 4 + 16)};
                        uint32_t sfb = (tid4 == 0) ? sSB[col * 4 + kb] : 0;
                        mma_mxf8_e4m3_e2m1(acc[j], a, b, sfa, sfb);
                    }
                }
            }
            __syncthreads();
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
        __syncthreads();
    }
}

extern "C" void nc_moe_w1_w4a8_decode(
    const void* quant_latent, const void* quant_latent_scale,
    const void* group_token, const void* offsets,
    const void* w1_data, const void* w1_scale,
    void* inter_fp8, void* inter_scale,
    const void* tile_offsets, void* counter,
    int E, int N, int K, int n_tiles, float clamp_scale, void* stream)
{
    moe_w1_w4a8_decode_kernel<<<144, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(quant_latent), static_cast<const uint8_t*>(quant_latent_scale),
        static_cast<const uint32_t*>(group_token), static_cast<const uint32_t*>(offsets),
        static_cast<const uint8_t*>(w1_data), static_cast<const uint8_t*>(w1_scale),
        static_cast<uint8_t*>(inter_fp8), static_cast<uint8_t*>(inter_scale),
        static_cast<const uint32_t*>(tile_offsets), static_cast<uint32_t*>(counter),
        E, N, K, n_tiles, clamp_scale);
}
extern "C" void nc_moe_w2_w4a8_decode(
    const void* inter_fp8, const void* inter_scale,
    const void* w2_data, const void* w2_scale,
    const void* group_weight, const void* group_slot, const void* offsets,
    void* assign_out,
    const void* tile_offsets, void* counter,
    int E, int N, int K, int n_tiles, void* stream)
{
    moe_w2_w4a8_decode_kernel<<<144, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(inter_fp8), static_cast<const uint8_t*>(inter_scale),
        static_cast<const uint8_t*>(w2_data), static_cast<const uint8_t*>(w2_scale),
        static_cast<const float*>(group_weight), static_cast<const uint32_t*>(group_slot),
        static_cast<const uint32_t*>(offsets),
        static_cast<bf16*>(assign_out),
        static_cast<const uint32_t*>(tile_offsets), static_cast<uint32_t*>(counter),
        E, N, K, n_tiles);
}
