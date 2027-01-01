#include "common.cuh"
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

__device__ __forceinline__ void warp_argmax(float& v, int32_t& i) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}

__global__ void argmax_kernel(
    const float* __restrict__ logits, uint32_t* __restrict__ out_ids,
    int rows, int vocab)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* r = logits + static_cast<int64_t>(row) * vocab;
    float best_v = -FLT_MAX;
    int32_t best_i = 0x7FFFFFFF;
    for (int j = tid; j < vocab; j += blockDim.x) {
        float v = r[j];
        if (v > best_v || (v == best_v && j < best_i)) { best_v = v; best_i = j; }
    }
    warp_argmax(best_v, best_i);
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        out_ids[row] = (bi >= 0) ? static_cast<uint32_t>(bi) : 0u;
    }
}

extern "C" void nc_argmax(const void* logits, void* out_ids, int rows, int vocab, void* stream)
{
    argmax_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(logits), static_cast<uint32_t*>(out_ids), rows, vocab);
}

__global__ void argmax_partial_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int rows, int vocab, int blocks_per_row)
{
    int row = blockIdx.y;
    int bidx = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* r = logits + static_cast<int64_t>(row) * vocab;
    float best_v = -FLT_MAX;
    int32_t best_i = 0x7FFFFFFF;
    int stride = blocks_per_row * blockDim.x;
    for (int j = bidx * blockDim.x + tid; j < vocab; j += stride) {
        float v = r[j];
        if (v > best_v || (v == best_v && j < best_i)) { best_v = v; best_i = j; }
    }
    warp_argmax(best_v, best_i);
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        part_vals[static_cast<int64_t>(row) * blocks_per_row + bidx] = bv;
        part_ids[static_cast<int64_t>(row) * blocks_per_row + bidx] = bi;
    }
}

__global__ void argmax_reduce_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    uint32_t* __restrict__ out_ids,
    int rows, int blocks_per_row)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -FLT_MAX;
    int32_t best_i = 0x7FFFFFFF;
    for (int j = tid; j < blocks_per_row; j += blockDim.x) {
        float v = part_vals[static_cast<int64_t>(row) * blocks_per_row + j];
        int32_t i = part_ids[static_cast<int64_t>(row) * blocks_per_row + j];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    warp_argmax(best_v, best_i);
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        out_ids[row] = (bi >= 0) ? static_cast<uint32_t>(bi) : 0u;
    }
}

extern "C" void nc_argmax_multi(
    const void* logits, void* out_ids, void* part_vals, void* part_ids,
    int rows, int vocab, int blocks_per_row, void* stream)
{
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid(blocks_per_row, rows);
    argmax_partial_kernel<<<grid, 256, 0, st>>>(
        static_cast<const float*>(logits), static_cast<float*>(part_vals),
        static_cast<int32_t*>(part_ids), rows, vocab, blocks_per_row);
    argmax_reduce_kernel<<<rows, 256, 0, st>>>(
        static_cast<const float*>(part_vals), static_cast<const int32_t*>(part_ids),
        static_cast<uint32_t*>(out_ids), rows, blocks_per_row);
}

__device__ __forceinline__ float block_max8(float v, float* smem) {
    v = warp_max(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem[threadIdx.x] : -FLT_MAX;
    if (warp == 0) {
        total = warp_max(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_sum8(float v, float* smem) {
    v = warp_sum(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__global__ void topk_lse_kernel(
    float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_logits,
    float* __restrict__ out_lse,
    int rows, int vocab, int top_k)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_tmp[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float* r = logits + static_cast<int64_t>(row) * vocab;

    float lmax = -FLT_MAX;
    for (int j = tid; j < vocab; j += blockDim.x) lmax = fmaxf(lmax, r[j]);
    float row_max = block_max8(lmax, s_tmp);
    float lsum = 0.0f;
    for (int j = tid; j < vocab; j += blockDim.x) lsum += expf(r[j] - row_max);
    float row_sum = block_sum8(lsum, s_tmp);
    if (tid == 0) out_lse[row] = row_max + logf(row_sum);

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (int j = tid; j < vocab; j += blockDim.x) {
            float v = r[j];
            if (v > best_v || (v == best_v && j < best_i)) { best_v = v; best_i = j; }
        }
        warp_argmax(best_v, best_i);
        if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_val[0];
            int32_t bi = s_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
            }
            if (bi < 0 || bi >= vocab) bi = 0;
            out_ids[static_cast<int64_t>(row) * top_k + k] = static_cast<uint32_t>(bi);
            out_logits[static_cast<int64_t>(row) * top_k + k] = bv;
            r[bi] = -INFINITY;
        }
        __syncthreads();
    }
}

extern "C" void nc_topk_lse(
    void* logits, void* out_ids, void* out_logits, void* out_lse,
    int rows, int vocab, int top_k, void* stream)
{
    topk_lse_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(logits), static_cast<uint32_t*>(out_ids),
        static_cast<float*>(out_logits), static_cast<float*>(out_lse),
        rows, vocab, top_k);
}

// ---------------------------------------------------------------------------
// Two-stage PCA draft LM head
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t float_to_ord_ml(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
    return u ^ mask;
}

// approx_scores[t, v] = (U_r_fp8[v] . h_proj[t]) * U_r_scale[v]
__global__ void pca_scores_kernel(
    const float* __restrict__ h_proj,
    const uint8_t* __restrict__ u_fp8,
    const float* __restrict__ u_scale,
    float* __restrict__ approx_scores,
    int T, int vocab, int rank)
{
    extern __shared__ float s_h[]; // [T][rank] transposed: s_h[t*rank + j*32 + lane]
    int tid = threadIdx.x;
    int total_h = T * rank;
    int per_lane = rank / 32; // 8 for rank 256
    for (int i = tid; i < total_h; i += blockDim.x) {
        int t = i / rank;
        int r = i % rank;
        int lane_src = r / per_lane;
        int j = r % per_lane;
        s_h[t * rank + j * 32 + lane_src] = h_proj[i];
    }
    __syncthreads();
    int warp = tid >> 5;
    int lane = tid & 31;
    int base = lane * per_lane;
    for (int rr = 0; rr < 4; ++rr) {
        int v = blockIdx.x * 32 + warp * 4 + rr;
        if (v >= vocab) break;
        const uint8_t* row = u_fp8 + static_cast<int64_t>(v) * rank + base;
        float w[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint16_t packed = *reinterpret_cast<const uint16_t*>(row + 2 * j);
            float2 f = decode_fp8x2(packed);
            w[2 * j] = f.x;
            w[2 * j + 1] = f.y;
        }
        float sc = u_scale[v];
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
            const float* hp_base = s_h + t * rank + lane;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(w[j], hp_base[j * 32], acc);
            acc = warp_sum(acc);
            if (lane == 0) approx_scores[static_cast<int64_t>(t) * vocab + v] = acc * sc;
        }
    }
}

extern "C" void nc_pca_scores(
    const void* h_proj, const void* u_fp8, const void* u_scale, void* approx_scores,
    int T, int vocab, int rank, void* stream)
{
    int grid = (vocab + 31) / 32;
    size_t smem = static_cast<size_t>(T) * rank * sizeof(float);
    pca_scores_kernel<<<grid, 256, smem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(h_proj), static_cast<const uint8_t*>(u_fp8),
        static_cast<const float*>(u_scale), static_cast<float*>(approx_scores), T, vocab, rank);
}

__global__ void fill_indices_kernel(int32_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

extern "C" void nc_fill_indices(void* dst, int n, void* stream)
{
    int grid = (n + 255) / 256;
    fill_indices_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<int32_t*>(dst), n);
}

// Select top-k_short vocab ids per row from approx_scores via capturable CUB radix sort.
extern "C" void nc_pca_select_topk(
    const void* scores, void* out_ids,
    int T, int vocab, int k_short,
    const void* sort_in_vals, void* sort_keys, void* sort_vals,
    void* temp_storage, int temp_bytes, void* stream)
{
    const float* s = static_cast<const float*>(scores);
    int32_t* out = static_cast<int32_t*>(out_ids);
    const int32_t* inv = static_cast<const int32_t*>(sort_in_vals);
    float* sk = static_cast<float*>(sort_keys);
    int32_t* sv = static_cast<int32_t*>(sort_vals);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    size_t tb = static_cast<size_t>(temp_bytes);
    for (int t = 0; t < T; ++t) {
        const float* row_scores = s + static_cast<int64_t>(t) * vocab;
        cub::DeviceRadixSort::SortPairsDescending(
            temp_storage, tb,
            row_scores, sk,
            inv, sv,
            vocab, 0, 32, st);
        cudaMemcpyAsync(out + static_cast<int64_t>(t) * k_short, sv,
                        static_cast<size_t>(k_short) * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, st);
    }
}

// Exact dot product of mtp_hidden rows with lm_head rows for shortlist ids.
__device__ __forceinline__ size_t sf_offset_lm(int outer, int inner, int inner_pad) {
    size_t tile = static_cast<size_t>(outer / 128) * static_cast<size_t>(inner_pad / 4) + static_cast<size_t>(inner / 4);
    return tile * 512u + static_cast<size_t>(outer % 32) * 16u + static_cast<size_t>((outer % 128) / 32) * 4u + static_cast<size_t>(inner % 4);
}

__global__ void lm_head_shortlist_kernel(
    const bf16* __restrict__ hidden,
    const uint8_t* __restrict__ lm_data,
    const uint8_t* __restrict__ lm_scale,
    const int32_t* __restrict__ short_ids,
    float* __restrict__ out_logits,
    int T, int k_short, int K)
{
    int row = blockIdx.x; // t * k_short + k
    int t = row / k_short;
    if (t >= T) return;
    int32_t id = short_ids[row];
    if (id < 0) return;
    int lane = threadIdx.x & 31;
    int nbk = K / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    const uint8_t* wrow = lm_data + static_cast<int64_t>(id) * K;
    const bf16* xrow = hidden + static_cast<int64_t>(t) * K;
    float acc = 0.0f;
    for (int bk = lane; bk < nbk; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(lm_scale + sf_offset_lm(id, bk, inner_pad)));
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
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + bk * 32);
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
    if (lane == 0) out_logits[row] = sum;
}

extern "C" void nc_lm_head_shortlist(
    const void* hidden, const void* lm_data, const void* lm_scale, const void* short_ids,
    void* out_logits, int T, int k_short, int K, void* stream)
{
    lm_head_shortlist_kernel<<<T * k_short, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(hidden), static_cast<const uint8_t*>(lm_data),
        static_cast<const uint8_t*>(lm_scale), static_cast<const int32_t*>(short_ids),
        static_cast<float*>(out_logits), T, k_short, K);
}

__global__ void shortlist_argmax_kernel(
    const int32_t* __restrict__ short_ids,
    const float* __restrict__ short_logits,
    uint32_t* __restrict__ out_tokens,
    int T, int k_short)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -FLT_MAX;
    int32_t best_id = 0x7FFFFFFF;
    for (int i = tid; i < k_short; i += blockDim.x) {
        float lv = short_logits[static_cast<int64_t>(t) * k_short + i];
        int32_t id = short_ids[static_cast<int64_t>(t) * k_short + i];
        if (lv > best_v || (lv == best_v && id < best_id)) { best_v = lv; best_id = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) { s_val[warp] = best_v; s_id[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) { bv = s_val[w]; bi = s_id[w]; }
        }
        out_tokens[t] = (bi >= 0) ? static_cast<uint32_t>(bi) : 0u;
    }
}

extern "C" void nc_shortlist_argmax(
    const void* short_ids, const void* short_logits, void* out_tokens,
    int T, int k_short, void* stream)
{
    shortlist_argmax_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(short_ids), static_cast<const float*>(short_logits),
        static_cast<uint32_t*>(out_tokens), T, k_short);
}
