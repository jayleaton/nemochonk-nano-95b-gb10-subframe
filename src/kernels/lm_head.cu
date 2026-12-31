#include "common.cuh"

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
