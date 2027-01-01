#include "common.cuh"

static __device__ __forceinline__ void mma_fp8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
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

__global__ void dsa_score_tc_kernel(
    const uint8_t* __restrict__ idx_q_fp8,
    const float* __restrict__ idx_weights,
    const uint8_t* __restrict__ idx_cache_base,
    int row_start_base, int rows_total, int chunk_pos, int max_seq_len, int layer,
    float* __restrict__ scores_buf, int score_stride)
{
    __shared__ __align__(16) uint8_t sQ[2][128][144];
    __shared__ __align__(16) uint8_t sK[64][144];
    __shared__ float sKScale[64];
    int rb = blockIdx.y;
    int row_start = row_start_base + rb * 128;
    int rows_in_block = min(128, rows_total - row_start);
    if (rows_in_block <= 0) return;
    int max_pos = chunk_pos + row_start + rows_in_block - 1;
    int key_start = blockIdx.x * 64;
    if (key_start > max_pos) return;
    int row_buf_base = rb * 128;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid4 = lane & 3;
    int warp_row = warp & 7;
    int warp_col = warp >> 3;

    if (tid < 256) {
        int key_local = tid >> 2;
        int chunk = tid & 3;
        int key_global = key_start + key_local;
        if (key_global < max_seq_len) {
            const uint8_t* row = idx_cache_base + ((size_t)layer * max_seq_len + key_global) * 132;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                cp_async4(sK[key_local] + chunk * 32 + q * 4, row + chunk * 32 + q * 4);
            }
            if (chunk == 0) sKScale[key_local] = *reinterpret_cast<const float*>(row + 128);
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) *reinterpret_cast<uint32_t*>(sK[key_local] + chunk * 32 + q * 4) = 0u;
            if (chunk == 0) sKScale[key_local] = 0.0f;
        }
    }
    cp_commit();
    cp_wait0();
    __syncthreads();

    float score_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) score_acc[j][i] = 0.0f;

    {
        int row_local = tid >> 2;
        int chunk = tid & 3;
        int row_global = row_start + row_local;
        if (row_local < rows_in_block) {
            const uint8_t* src = idx_q_fp8 + (size_t)row_global * 512 + chunk * 32;
            cp_async16(sQ[0][row_local] + chunk * 32, src);
            cp_async16(sQ[0][row_local] + chunk * 32 + 16, src + 16);
        } else {
            *reinterpret_cast<uint4*>(sQ[0][row_local] + chunk * 32) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sQ[0][row_local] + chunk * 32 + 16) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_commit();
    for (int h = 0; h < 4; ++h) {
        int cur = h & 1;
        if (h + 1 < 4) {
            int nxt = cur ^ 1;
            int row_local = tid >> 2;
            int chunk = tid & 3;
            int row_global = row_start + row_local;
            if (row_local < rows_in_block) {
                const uint8_t* src = idx_q_fp8 + (size_t)row_global * 512 + (h + 1) * 128 + chunk * 32;
                cp_async16(sQ[nxt][row_local] + chunk * 32, src);
                cp_async16(sQ[nxt][row_local] + chunk * 32 + 16, src + 16);
            } else {
                *reinterpret_cast<uint4*>(sQ[nxt][row_local] + chunk * 32) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(sQ[nxt][row_local] + chunk * 32 + 16) = make_uint4(0, 0, 0, 0);
            }
            cp_commit();
            cp_wait1();
        } else {
            cp_wait0();
        }
        __syncthreads();
        int row0_local = warp_row * 16 + groupID;
        int row1_local = row0_local + 8;
        float w0 = (row0_local < rows_in_block) ? idx_weights[(size_t)(row_start + row0_local) * 4 + h] : 0.0f;
        float w1 = (row1_local < rows_in_block) ? idx_weights[(size_t)(row_start + row1_local) * 4 + h] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float dot[4] = {0, 0, 0, 0};
            int key_col = warp_col * 32 + j * 8 + groupID;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t a[4];
                int col_a = kb * 32 + tid4 * 4;
                a[0] = *reinterpret_cast<const uint32_t*>(&sQ[cur][row0_local][col_a]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sQ[cur][row1_local][col_a]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sQ[cur][row0_local][col_a + 16]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sQ[cur][row1_local][col_a + 16]);
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sK[key_col][kb * 32 + tid4 * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sK[key_col][kb * 32 + tid4 * 4 + 16]);
                mma_fp8(dot, a, b);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float relu = fmaxf(0.0f, dot[i]);
                float w = (i < 2) ? w0 : w1;
                score_acc[j][i] = fmaf(w, relu, score_acc[j][i]);
            }
        }
        __syncthreads();
    }

    __half* sStage = reinterpret_cast<__half*>(&sQ[0][0][0]);
    constexpr int STAGE_STRIDE = 72;
    int row0_local = warp_row * 16 + groupID;
    int row1_local = row0_local + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int key_local_base = warp_col * 32 + j * 8 + tid4 * 2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row_local = (i < 2) ? row0_local : row1_local;
            int key_local = key_local_base + (i & 1);
            if (row_local < rows_in_block) {
                float sc = score_acc[j][i] * sKScale[key_local];
                sStage[row_local * STAGE_STRIDE + key_local] = __float2half_rn(sc);
            }
        }
    }
    __syncthreads();
    __half* scores_h = reinterpret_cast<__half*>(scores_buf);
    int out_warp = tid >> 5;
    int out_lane = tid & 31;
    int row_base = out_warp * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int out_row = row_base + r;
        if (out_row < rows_in_block) {
            const __half* src = sStage + out_row * STAGE_STRIDE;
            __half* dstp = scores_h + (size_t)(row_buf_base + out_row) * score_stride + key_start;
            if (key_start + out_lane < max_seq_len) dstp[out_lane] = src[out_lane];
            if (key_start + 32 + out_lane < max_seq_len) dstp[32 + out_lane] = src[32 + out_lane];
        }
    }
}

extern "C" void nc_dsa_score_tc(
    const void* idx_q_fp8, const void* idx_weights, const void* idx_cache_base,
    int row_start_base, int rows_total, int chunk_pos, int max_seq_len, int layer,
    void* scores_buf, int score_stride, int key_blocks, int batch_blocks, void* stream)
{
    dim3 grid(key_blocks, batch_blocks, 1);
    dsa_score_tc_kernel<<<grid, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(idx_q_fp8),
        static_cast<const float*>(idx_weights),
        static_cast<const uint8_t*>(idx_cache_base),
        row_start_base, rows_total, chunk_pos, max_seq_len, layer,
        static_cast<float*>(scores_buf), score_stride);
}
