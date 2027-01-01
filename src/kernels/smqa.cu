#include "common.cuh"

__device__ __forceinline__ int64_t idx_row_off(int layer, int pos, int max_seq_len) {
    return (static_cast<int64_t>(layer) * max_seq_len + pos) * 132;
}
__device__ __forceinline__ int64_t kv_row_off(int layer, int pos, int max_seq_len) {
    return (static_cast<int64_t>(layer) * max_seq_len + pos) * 528;
}

__global__ void dsa_indexer_prep_cache_kernel(
    const bf16* __restrict__ q_raw,
    const bf16* __restrict__ k_normed,
    const bf16* __restrict__ weights_raw,
    int weights_stride,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ weights_out,
    uint8_t* const* __restrict__ slot_idx_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_slot,
    int T, int max_seq_len, int layer, int num_layers, int dsa_n_heads)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr float AMAX_FLOOR = 1e-10f;
    const float weights_scale = rsqrtf(128.0f * static_cast<float>(dsa_n_heads));
    if (warp < dsa_n_heads) {
        int h = warp;
        const bf16* q_src = q_raw + (static_cast<int64_t>(t) * dsa_n_heads + h) * 128;
        float v0 = bf2f(q_src[lane]);
        float v1 = bf2f(q_src[lane + 32]);
        float v2 = bf2f(q_src[lane + 64]);
        float v3 = bf2f(q_src[lane + 96]);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = warp_max(amax);
        float q_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
        uint8_t* q_dst = q_fp8_out + (static_cast<int64_t>(t) * dsa_n_heads + h) * 128;
        q_dst[lane]      = fp8_e4m3_bits(fminf(fmaxf(v0 * inv, -448.0f), 448.0f));
        q_dst[lane + 32] = fp8_e4m3_bits(fminf(fmaxf(v1 * inv, -448.0f), 448.0f));
        q_dst[lane + 64] = fp8_e4m3_bits(fminf(fmaxf(v2 * inv, -448.0f), 448.0f));
        q_dst[lane + 96] = fp8_e4m3_bits(fminf(fmaxf(v3 * inv, -448.0f), 448.0f));
        if (lane == 0) {
            float w = bf2f(weights_raw[static_cast<int64_t>(t) * weights_stride + h]);
            weights_out[static_cast<int64_t>(t) * dsa_n_heads + h] = w * q_sc * weights_scale;
        }
    } else if (warp == dsa_n_heads) {
        const bf16* k_src = k_normed + static_cast<int64_t>(t) * 128;
        float v0 = bf2f(k_src[lane]);
        float v1 = bf2f(k_src[lane + 32]);
        float v2 = bf2f(k_src[lane + 64]);
        float v3 = bf2f(k_src[lane + 96]);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = warp_max(amax);
        float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
        uint8_t* row = slot_idx_base[row_slot[t]] + idx_row_off(layer, row_pos[t], max_seq_len);
        row[lane]      = fp8_e4m3_bits(fminf(fmaxf(v0 * inv, -448.0f), 448.0f));
        row[lane + 32] = fp8_e4m3_bits(fminf(fmaxf(v1 * inv, -448.0f), 448.0f));
        row[lane + 64] = fp8_e4m3_bits(fminf(fmaxf(v2 * inv, -448.0f), 448.0f));
        row[lane + 96] = fp8_e4m3_bits(fminf(fmaxf(v3 * inv, -448.0f), 448.0f));
        if (lane == 0) reinterpret_cast<float*>(row + 128)[0] = k_sc;
    }
}

extern "C" void nc_dsa_indexer_prep_cache(
    const void* q_raw, const void* k_normed, const void* weights_raw, int weights_stride,
    void* q_fp8_out, void* weights_out, const void* slot_idx_base,
    const void* row_pos, const void* row_slot,
    int T, int max_seq_len, int layer, int num_layers, int dsa_n_heads, void* stream)
{
    dsa_indexer_prep_cache_kernel<<<T, (dsa_n_heads + 1) * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(q_raw), static_cast<const bf16*>(k_normed),
        static_cast<const bf16*>(weights_raw), weights_stride,
        static_cast<uint8_t*>(q_fp8_out), static_cast<float*>(weights_out),
        static_cast<uint8_t* const*>(slot_idx_base), static_cast<const int*>(row_pos),
        static_cast<const int*>(row_slot), T, max_seq_len, layer, num_layers, dsa_n_heads);
}

__global__ void dsa_score_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const uint8_t* const* __restrict__ slot_idx_base,
    float* __restrict__ scores,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_slot,
    int T, int max_seq_len, int layer, int num_layers, int dsa_n_heads)
{
    int t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x;
    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    for (int i = tid; i < dsa_n_heads * 128; i += blockDim.x) {
        int h = i >> 7;
        int d = i & 127;
        s_q[h][d] = fp8_e4m3_to_float(q_fp8[(static_cast<int64_t>(t) * dsa_n_heads + h) * 128 + d]);
    }
    if (tid < dsa_n_heads) s_w[tid] = weights[static_cast<int64_t>(t) * dsa_n_heads + tid];
    __syncthreads();
    int valid_len = row_pos[t] + 1;
    for (int j = blockIdx.x * blockDim.x + tid; j < valid_len; j += gridDim.x * blockDim.x) {
        const uint8_t* row = slot_idx_base[row_slot[t]] + idx_row_off(layer, j, max_seq_len);
        float k_scale = reinterpret_cast<const float*>(row + 128)[0];
        float total = 0.0f;
        for (int h = 0; h < dsa_n_heads; ++h) {
            float dot = 0.0f;
            const uint8_t* kp = row;
            #pragma unroll
            for (int d = 0; d < 128; ++d) {
                dot = fmaf(s_q[h][d], fp8_e4m3_to_float(kp[d]), dot);
            }
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        scores[static_cast<int64_t>(t) * max_seq_len + j] = total * k_scale;
    }
}

extern "C" void nc_dsa_score(
    const void* q_fp8, const void* weights, const void* slot_idx_base, void* scores,
    const void* row_pos, const void* row_slot,
    int T, int max_seq_len, int layer, int num_layers, int dsa_n_heads, int grid_blocks, void* stream)
{
    int gx = grid_blocks > 0 ? grid_blocks : 1;
    dim3 grid(gx, T);
    dsa_score_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(q_fp8), static_cast<const float*>(weights),
        static_cast<const uint8_t* const*>(slot_idx_base), static_cast<float*>(scores),
        static_cast<const int*>(row_pos), static_cast<const int*>(row_slot),
        T, max_seq_len, layer, num_layers, dsa_n_heads);
}

__global__ void dsa_gather_subrows_kernel(
    const uint8_t* __restrict__ q_fp8_rows,
    const float* __restrict__ weights_rows,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_slot,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ weights_out,
    int* __restrict__ sub_pos,
    int* __restrict__ sub_slot,
    int row0, int sub, int dsa_n_heads)
{
    int i = blockIdx.x;
    if (i >= sub) return;
    int r = row0 + i;
    int tid = threadIdx.x;
    if (tid < 128) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(q_fp8_rows + static_cast<int64_t>(r) * 512);
        uint32_t* dst = reinterpret_cast<uint32_t*>(q_fp8_out + static_cast<int64_t>(i) * 512);
        dst[tid] = src[tid];
    }
    if (tid < dsa_n_heads) weights_out[static_cast<int64_t>(i) * dsa_n_heads + tid] = weights_rows[static_cast<int64_t>(r) * dsa_n_heads + tid];
    if (tid == 0) {
        sub_pos[i] = row_pos[r];
        sub_slot[i] = row_slot[r];
    }
}

extern "C" void nc_dsa_gather_subrows(
    const void* q_fp8_rows, const void* weights_rows, const void* row_pos, const void* row_slot,
    void* q_fp8_out, void* weights_out, void* sub_pos, void* sub_slot,
    int row0, int sub, int dsa_n_heads, void* stream)
{
    dsa_gather_subrows_kernel<<<sub, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(q_fp8_rows), static_cast<const float*>(weights_rows),
        static_cast<const int*>(row_pos), static_cast<const int*>(row_slot),
        static_cast<uint8_t*>(q_fp8_out), static_cast<float*>(weights_out),
        static_cast<int*>(sub_pos), static_cast<int*>(sub_slot),
        row0, sub, dsa_n_heads);
}

__global__ void dsa_scatter_topk_kernel(
    const int32_t* __restrict__ topk_tmp,
    int32_t* __restrict__ idx_topk,
    int row0, int sub, int topk)
{
    int i = blockIdx.x;
    if (i >= sub) return;
    const int32_t* src = topk_tmp + static_cast<int64_t>(i) * topk;
    int32_t* dst = idx_topk + static_cast<int64_t>(row0 + i) * topk;
    for (int j = threadIdx.x; j < topk; j += blockDim.x) dst[j] = src[j];
}

extern "C" void nc_dsa_scatter_topk(
    const void* topk_tmp, void* idx_topk, int row0, int sub, int topk, void* stream)
{
    dsa_scatter_topk_kernel<<<sub, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(topk_tmp), static_cast<int32_t*>(idx_topk), row0, sub, topk);
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__global__ void select_topk_radix_kernel(
    const float* __restrict__ scores,
    int stride,
    int32_t* __restrict__ topk_indices,
    const int* __restrict__ row_pos,
    int T, int topk)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int valid_len = row_pos[t] + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(t) * topk;
    if (valid_len <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) dst[i] = (i < valid_len) ? i : -1;
        return;
    }
    const float* row = scores + static_cast<int64_t>(t) * stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;
    if (threadIdx.x == 0) {
        prefix_bits = 0u;
        remaining_k = static_cast<uint32_t>(topk);
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
            uint32_t ord = float_to_ord(row[j]);
            if ((ord & pfx_mask) == pfx) {
                uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }
    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

extern "C" void nc_select_topk(
    const void* scores, int stride, void* topk_indices, const void* row_pos,
    int T, int topk, void* stream)
{
    select_topk_radix_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(scores), stride, static_cast<int32_t*>(topk_indices),
        static_cast<const int*>(row_pos), T, topk);
}

__global__ void sparse_mqa_write_fp8_kv_kernel(
    const bf16* __restrict__ qkv,
    uint8_t* const* __restrict__ slot_kv_base,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_slot,
    int T, int max_seq_len, int layer, int num_layers)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int part = warp >> 1;
    int group = warp & 1;
    const bf16* src = qkv + static_cast<int64_t>(t) * 4608 + 4096 + part * 256 + group * 128;
    float v0 = bf2f(src[lane]);
    float v1 = bf2f(src[lane + 32]);
    float v2 = bf2f(src[lane + 64]);
    float v3 = bf2f(src[lane + 96]);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    float sc = ue8m0_scale_f32(amax, 0.0f);
    float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
    uint8_t* row = slot_kv_base[row_slot[t]] + kv_row_off(layer, row_pos[t], max_seq_len);
    uint8_t* dst = row + part * 256 + group * 128;
    dst[lane]      = fp8_e4m3_bits(fminf(fmaxf(v0 * inv, -448.0f), 448.0f));
    dst[lane + 32] = fp8_e4m3_bits(fminf(fmaxf(v1 * inv, -448.0f), 448.0f));
    dst[lane + 64] = fp8_e4m3_bits(fminf(fmaxf(v2 * inv, -448.0f), 448.0f));
    dst[lane + 96] = fp8_e4m3_bits(fminf(fmaxf(v3 * inv, -448.0f), 448.0f));
    if (lane == 0) reinterpret_cast<float*>(row + 512)[warp] = sc;
}

extern "C" void nc_sparse_mqa_write_kv(
    const void* qkv, const void* slot_kv_base, const void* row_pos, const void* row_slot,
    int T, int max_seq_len, int layer, int num_layers, void* stream)
{
    sparse_mqa_write_fp8_kv_kernel<<<T, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv), static_cast<uint8_t* const*>(slot_kv_base),
        static_cast<const int*>(row_pos), static_cast<const int*>(row_slot),
        T, max_seq_len, layer, num_layers);
}

__global__ void sparse_mqa_fp8_attn_kernel(
    const bf16* __restrict__ qkv,
    const uint8_t* const* __restrict__ slot_kv_base,
    const int32_t* __restrict__ topk_indices,
    bf16* __restrict__ out,
    const int* __restrict__ row_pos,
    const int* __restrict__ row_slot,
    int T, int max_seq_len, int layer, int num_layers, int n_heads, int topk)
{
    constexpr int HEAD_DIM = 256;
    constexpr int NUM_WARPS = 4;
    constexpr float SCALE = 0.0625f;
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const bf16* q_ptr = qkv + static_cast<int64_t>(t) * 4608 + h * HEAD_DIM;
    float q0[4], q1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = bf2f(q_ptr[lane * 4 + i]) * SCALE;
        q1[i] = bf2f(q_ptr[128 + lane * 4 + i]) * SCALE;
    }
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    int max_valid_pos = row_pos[t];
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;
    for (int ki = warp; ki < eff_topk; ki += NUM_WARPS) {
        int pos = (max_valid_pos < topk) ? ki : topk_indices[static_cast<int64_t>(t) * topk + ki];
        if (pos < 0 || pos > max_valid_pos) continue;
        const uint8_t* row = slot_kv_base[row_slot[t]] + kv_row_off(layer, pos, max_seq_len);
        const float* scales = reinterpret_cast<const float*>(row + 512);
        float ks0 = scales[0], ks1 = scales[1];
        float vs0 = scales[2], vs1 = scales[3];
        uint32_t k0_p = *reinterpret_cast<const uint32_t*>(row + lane * 4);
        uint32_t k1_p = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
        const uint8_t* k0b = reinterpret_cast<const uint8_t*>(&k0_p);
        const uint8_t* k1b = reinterpret_cast<const uint8_t*>(&k1_p);
        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot0 = fmaf(q0[i], fp8_e4m3_to_float(k0b[i]), dot0);
            dot1 = fmaf(q1[i], fp8_e4m3_to_float(k1b[i]), dot1);
        }
        float score = warp_sum(dot0 * ks0 + dot1 * ks1);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        uint32_t v0_p = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
        uint32_t v1_p = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
        const uint8_t* v0b = reinterpret_cast<const uint8_t*>(&v0_p);
        const uint8_t* v1b = reinterpret_cast<const uint8_t*>(&v1_p);
        float p_vs0 = p * vs0;
        float p_vs1 = p * vs1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc0[i] = fmaf(p_vs0, fp8_e4m3_to_float(v0b[i]), acc0[i] * alpha);
            acc1[i] = fmaf(p_vs1, fp8_e4m3_to_float(v1b[i]), acc1[i] * alpha);
        }
    }
    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HEAD_DIM];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp][lane * 4 + i] = acc0[i];
        s_o[warp][128 + lane * 4 + i] = acc1[i];
    }
    __syncthreads();
    if (warp == 0) {
        float m_global = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) m_global = fmaxf(m_global, s_m[w]);
        float l_global = 0.0f;
        float w_scale[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_global) : 0.0f;
            l_global += s_l[w] * w_scale[w];
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        bf16* o_dst = out + static_cast<int64_t>(t) * (n_heads * HEAD_DIM) + h * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sum0 = fmaf(s_o[w][lane * 4 + i], w_scale[w], sum0);
                sum1 = fmaf(s_o[w][128 + lane * 4 + i], w_scale[w], sum1);
            }
            o_dst[lane * 4 + i] = f2bf(sum0 * inv_l);
            o_dst[128 + lane * 4 + i] = f2bf(sum1 * inv_l);
        }
    }
}

extern "C" void nc_sparse_mqa_attn(
    const void* qkv, const void* slot_kv_base, const void* topk_indices, void* out,
    const void* row_pos, const void* row_slot,
    int T, int max_seq_len, int layer, int num_layers, int n_heads, int topk, void* stream)
{
    dim3 grid(T, n_heads);
    sparse_mqa_fp8_attn_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv), static_cast<const uint8_t* const*>(slot_kv_base),
        static_cast<const int32_t*>(topk_indices), static_cast<bf16*>(out),
        static_cast<const int*>(row_pos), static_cast<const int*>(row_slot),
        T, max_seq_len, layer, num_layers, n_heads, topk);
}
