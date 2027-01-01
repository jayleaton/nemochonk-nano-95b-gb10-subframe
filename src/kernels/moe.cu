#include "common.cuh"

__global__ void sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int num_experts, int top_k, float routed_scale, int bias_in_logit_space)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_scores[512];
    __shared__ float s_keys[512];
    __shared__ int32_t s_ids[16];
    __shared__ float s_wts[16];
    __shared__ float s_best_val[4];
    __shared__ int32_t s_best_idx[4];
    const float* row = logits + static_cast<int64_t>(t) * num_experts;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float lg = row[e];
        float sc = sigmoidf(lg);
        s_scores[e] = sc;
        s_keys[e] = (bias_in_logit_space ? lg : sc) + router_bias[e];
    }
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
            float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && e < best_i)) { best_v = kv; best_i = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_best_val[warp] = best_v; s_best_idx[warp] = best_i; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = s_best_val[0];
            int32_t bi = s_best_idx[0];
            for (int w = 1; w < 4; ++w) {
                if (s_best_val[w] > bv || (s_best_val[w] == bv && s_best_idx[w] < bi)) {
                    bv = s_best_val[w]; bi = s_best_idx[w];
                }
            }
            if (bi < 0 || bi >= num_experts) {
                s_ids[k] = (num_experts > 0) ? (k % num_experts) : 0;
                s_wts[k] = 0.0f;
            } else {
                s_ids[k] = bi;
                s_wts[k] = isfinite(s_scores[bi]) ? s_scores[bi] : 0.0f;
                s_keys[bi] = -FLT_MAX;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_w += s_wts[k];
        float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[static_cast<int64_t>(t) * top_k + k] = s_ids[k];
            topk_weights[static_cast<int64_t>(t) * top_k + k] = s_wts[k] * inv_sum;
        }
    }
}

extern "C" void nc_sigmoid_bias_topk(
    const void* logits, const void* router_bias, void* topk_ids, void* topk_weights,
    int T, int num_experts, int top_k, float routed_scale, int bias_in_logit_space, void* stream)
{
    sigmoid_bias_topk_kernel<<<T, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(logits), static_cast<const float*>(router_bias),
        static_cast<int32_t*>(topk_ids), static_cast<float*>(topk_weights),
        T, num_experts, top_k, routed_scale, bias_in_logit_space);
}

__global__ void moe_count_kernel(const int32_t* __restrict__ topk_ids, uint32_t* __restrict__ counts, int total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        atomicAdd(&counts[topk_ids[i]], 1u);
    }
}

extern "C" void nc_moe_count(const void* topk_ids, void* counts, int total, int num_experts, void* stream)
{
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(counts, 0, static_cast<size_t>(num_experts) * 4, st);
    int grid = (total + 255) / 256;
    moe_count_kernel<<<grid, 256, 0, st>>>(
        static_cast<const int32_t*>(topk_ids), static_cast<uint32_t*>(counts), total);
}

__global__ void moe_prefix_sum_kernel(
    const uint32_t* __restrict__ counts, uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ cursor, int num_experts)
{
    if (threadIdx.x != 0) return;
    uint32_t run = 0u;
    for (int e = 0; e < num_experts; ++e) {
        offsets[e] = run;
        cursor[e] = run;
        run += counts[e];
    }
    offsets[num_experts] = run;
}

extern "C" void nc_moe_prefix_sum(const void* counts, void* offsets, void* cursor, int num_experts, void* stream)
{
    moe_prefix_sum_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(counts), static_cast<uint32_t*>(offsets),
        static_cast<uint32_t*>(cursor), num_experts);
}

__global__ void moe_scatter_kernel(
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    uint32_t* __restrict__ cursor, uint32_t* __restrict__ group_token,
    uint32_t* __restrict__ group_slot, float* __restrict__ group_weight,
    int total, int top_k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int e = topk_ids[i];
    uint32_t pos = atomicAdd(&cursor[e], 1u);
    group_token[pos] = static_cast<uint32_t>(i / top_k);
    group_slot[pos] = static_cast<uint32_t>(i);
    group_weight[pos] = topk_weights[i];
}

extern "C" void nc_moe_scatter(
    const void* topk_ids, const void* topk_weights, const void* cursor,
    void* group_token, void* group_slot, void* group_weight, int total, int top_k, int num_experts, void* stream)
{
    (void)num_experts;
    int grid = (total + 255) / 256;
    moe_scatter_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(topk_ids), static_cast<const float*>(topk_weights),
        static_cast<uint32_t*>(const_cast<void*>(cursor)), static_cast<uint32_t*>(group_token),
        static_cast<uint32_t*>(group_slot), static_cast<float*>(group_weight), total, top_k);
}

__global__ void moe_w1_grouped_kernel(
    const bf16* __restrict__ x_latent,
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const uint32_t* __restrict__ group_token,
    const uint32_t* __restrict__ offsets,
    bf16* __restrict__ inter_out,
    int T, int latent_dim, int hidden_dim, float clamp_scale, int num_experts)
{
    __shared__ bf16 s_x[16][768];
    int e = blockIdx.y;
    if (e >= num_experts) return;
    int n0 = blockIdx.x * 64;
    if (n0 >= hidden_dim) return;
    uint32_t start = offsets[e];
    uint32_t end = offsets[e + 1];
    if (start >= end) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    int nbk = latent_dim / 32;
    for (uint32_t cs = start; cs < end; cs += 16) {
        int clen = static_cast<int>(min(16u, end - cs));
        for (int m = 0; m < clen; ++m) {
            uint32_t tok = group_token[cs + m];
            const bf16* src = x_latent + static_cast<int64_t>(tok) * latent_dim;
            for (int d = tid; d < latent_dim; d += 256) s_x[m][d] = src[d];
        }
        __syncthreads();
        for (int rr = 0; rr < 8; ++rr) {
            int n = n0 + warp * 8 + rr;
            if (n >= hidden_dim) break;
            int64_t row_idx = static_cast<int64_t>(e) * hidden_dim + n;
            const uint8_t* s_ptr = w1_scale + row_idx * nbk;
            int n_tiles = hidden_dim / 128;
            int n_stages = latent_dim / 128;
            int n_tile = n >> 7;
            int col = n & 127;
            float acc[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
            for (int bk = lane; bk < nbk; bk += 32) {
                int stage = bk >> 2;
                int kb = bk & 3;
                const uint8_t* tile = w1_data + (((size_t)e * n_tiles + n_tile) * n_stages + stage) * 8192;
                uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(tile + col * 64 + kb * 16));
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float2 wf[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2(wb[j]);
                for (int m = 0; m < clen; ++m) {
                    float bs = 0.0f;
                    const bf16* xp = &s_x[m][bk * 32];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        bs = fmaf(wf[j].x, bf2f(xp[2 * j]), bs);
                        bs = fmaf(wf[j].y, bf2f(xp[2 * j + 1]), bs);
                    }
                    acc[m] = fmaf(bs, sc, acc[m]);
                }
            }
            for (int m = 0; m < clen; ++m) {
                float sum = warp_sum(acc[m]);
                if (lane == 0) {
                    float clamped = clamp_scale * tanhf(sum / clamp_scale);
                    float r = fmaxf(0.0f, clamped);
                    inter_out[static_cast<int64_t>(cs + m) * hidden_dim + n] = f2bf(r * r);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" void nc_moe_w1_grouped(
    const void* x_latent, const void* w1_data, const void* w1_scale,
    const void* group_token, const void* offsets, void* inter_out,
    int T, int latent_dim, int hidden_dim, float clamp_scale, int num_experts, void* stream)
{
    dim3 grid((hidden_dim + 63) / 64, num_experts);
    moe_w1_grouped_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x_latent), static_cast<const uint8_t*>(w1_data),
        static_cast<const uint8_t*>(w1_scale), static_cast<const uint32_t*>(group_token),
        static_cast<const uint32_t*>(offsets), static_cast<bf16*>(inter_out),
        T, latent_dim, hidden_dim, clamp_scale, num_experts);
}

__global__ void moe_w2_grouped_kernel(
    const bf16* __restrict__ inter_out,
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    const uint32_t* __restrict__ group_token,
    const uint32_t* __restrict__ group_slot,
    const float* __restrict__ group_weight,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ assign_out,
    int T, int latent_dim, int hidden_dim, int num_experts)
{
    int e = blockIdx.y;
    if (e >= num_experts) return;
    int n0 = blockIdx.x * 64;
    if (n0 >= latent_dim) return;
    uint32_t start = offsets[e];
    uint32_t end = offsets[e + 1];
    if (start >= end) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nbk = hidden_dim / 32;
    for (uint32_t cs = start; cs < end; cs += 16) {
        int clen = static_cast<int>(min(16u, end - cs));
        for (int rr = 0; rr < 8; ++rr) {
            int n = n0 + warp * 8 + rr;
            if (n >= latent_dim) break;
            int64_t row_idx = static_cast<int64_t>(e) * latent_dim + n;
            const uint8_t* s_ptr = w2_scale + row_idx * nbk;
            int n_tiles = latent_dim / 128;
            int n_stages = hidden_dim / 128;
            int n_tile = n >> 7;
            int col = n & 127;
            float acc[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
            for (int bk = lane; bk < nbk; bk += 32) {
                int stage = bk >> 2;
                int kb = bk & 3;
                const uint8_t* tile = w2_data + (((size_t)e * n_tiles + n_tile) * n_stages + stage) * 8192;
                uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(tile + col * 64 + kb * 16));
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float2 wf[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2(wb[j]);
                for (int m = 0; m < clen; ++m) {
                    const bf16* xp = inter_out + static_cast<int64_t>(cs + m) * hidden_dim + bk * 32;
                    float bs = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        bs = fmaf(wf[j].x, bf2f(xp[2 * j]), bs);
                        bs = fmaf(wf[j].y, bf2f(xp[2 * j + 1]), bs);
                    }
                    acc[m] = fmaf(bs, sc, acc[m]);
                }
            }
            for (int m = 0; m < clen; ++m) {
                float sum = warp_sum(acc[m]);
                if (lane == 0) {
                    uint32_t slot = group_slot[cs + m];
                    assign_out[static_cast<int64_t>(slot) * latent_dim + n] = sum * group_weight[cs + m];
                }
            }
        }
    }
}

extern "C" void nc_moe_w2_grouped(
    const void* inter_out, const void* w2_data, const void* w2_scale,
    const void* group_token, const void* group_slot, const void* group_weight, const void* offsets,
    void* assign_out, int T, int latent_dim, int hidden_dim, int num_experts, void* stream)
{
    dim3 grid((latent_dim + 63) / 64, num_experts);
    moe_w2_grouped_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(inter_out), static_cast<const uint8_t*>(w2_data),
        static_cast<const uint8_t*>(w2_scale), static_cast<const uint32_t*>(group_token),
        static_cast<const uint32_t*>(group_slot), static_cast<const float*>(group_weight),
        static_cast<const uint32_t*>(offsets), static_cast<float*>(assign_out),
        T, latent_dim, hidden_dim, num_experts);
}

__global__ void moe_reduce_topk_kernel(
    const float* __restrict__ assign_out, float* __restrict__ latent_o_f32,
    int T, int latent_dim, int top_k)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(T) * latent_dim;
    if (idx >= total) return;
    int t = static_cast<int>(idx / latent_dim);
    int n = static_cast<int>(idx % latent_dim);
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        sum += assign_out[(static_cast<int64_t>(t) * top_k + k) * latent_dim + n];
    }
    latent_o_f32[idx] = sum;
}

extern "C" void nc_moe_reduce_topk(
    const void* assign_out, void* latent_o_f32, int T, int latent_dim, int top_k, void* stream)
{
    int64_t total = static_cast<int64_t>(T) * latent_dim;
    int grid = static_cast<int>((total + 255) / 256);
    moe_reduce_topk_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(assign_out), static_cast<float*>(latent_o_f32), T, latent_dim, top_k);
}

__global__ void moe_reduce_rmsnorm_bf16_kernel(
    const bf16* __restrict__ assign_out, const bf16* __restrict__ weight,
    bf16* __restrict__ latent_n, int T, int latent_dim, int top_k, float eps)
{
    __shared__ float smem[8];
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const bf16* base = assign_out + static_cast<int64_t>(t) * top_k * latent_dim;
    float ss = 0.0f;
    bf16 vals[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int d = tid + i * 256;
        if (d < latent_dim) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                sum += bf2f(base[static_cast<int64_t>(k) * latent_dim + d]);
            }
            bf16 ob = f2bf(sum);
            vals[i] = ob;
            float v = bf2f(ob);
            ss += v * v;
        } else {
            vals[i] = f2bf(0.0f);
        }
    }
    float inv = rsqrtf(block_sum<256>(ss, smem) / static_cast<float>(latent_dim) + eps);
    bf16* dst = latent_n + static_cast<int64_t>(t) * latent_dim;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int d = tid + i * 256;
        if (d < latent_dim) {
            float v = bf2f(vals[i]);
            dst[d] = f2bf(v * inv * bf2f(weight[d]));
        }
    }
}

extern "C" void nc_moe_reduce_rmsnorm_bf16(
    const void* assign_out, const void* weight, void* latent_n,
    int T, int latent_dim, int top_k, float eps, void* stream)
{
    moe_reduce_rmsnorm_bf16_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(assign_out), static_cast<const bf16*>(weight),
        static_cast<bf16*>(latent_n), T, latent_dim, top_k, eps);
}

// Fused MoE prep: count + prefix sum + scatter + tile worklist offsets + counter reset in one block.
__global__ void moe_count_prefix_worklist_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ offsets, uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ tile_offsets_w1, uint32_t* __restrict__ tile_offsets_w2,
    uint32_t* __restrict__ counters,
    int total, int num_experts, int bm, int n_tiles_w1, int n_tiles_w2)
{
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_mt1[512];
    __shared__ uint32_t s_mt2[512];
    int tid = threadIdx.x;
    if (tid < 512) s_cnt[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        int ex = topk_ids[i];
        atomicAdd(&s_cnt[ex], 1u);
    }
    __syncthreads();
    int e = tid;
    uint32_t c = 0u, mt = 0u, mt1 = 0u, mt2 = 0u;
    if (e < num_experts) {
        c = s_cnt[e];
        mt = (c + static_cast<uint32_t>(bm) - 1u) / static_cast<uint32_t>(bm);
        mt1 = mt * static_cast<uint32_t>(n_tiles_w1);
        mt2 = mt * static_cast<uint32_t>(n_tiles_w2);
        s_cnt[e] = c;
        s_mt1[e] = mt1;
        s_mt2[e] = mt2;
    }
    __syncthreads();
    for (int off = 1; off < 512; off <<= 1) {
        uint32_t a = (e < 512 && e >= off) ? s_cnt[e - off] : 0u;
        uint32_t b = (e < 512 && e >= off) ? s_mt1[e - off] : 0u;
        uint32_t d = (e < 512 && e >= off) ? s_mt2[e - off] : 0u;
        __syncthreads();
        if (e < 512 && e >= off) {
            s_cnt[e] += a;
            s_mt1[e] += b;
            s_mt2[e] += d;
        }
        __syncthreads();
    }
    if (e < num_experts) {
        uint32_t off = s_cnt[e] - c;
        offsets[e] = off;
        cursor[e] = off;
        tile_offsets_w1[e] = s_mt1[e] - mt1;
        tile_offsets_w2[e] = s_mt2[e] - mt2;
        if (e == num_experts - 1) {
            offsets[num_experts] = s_cnt[e];
            tile_offsets_w1[num_experts] = s_mt1[e];
            tile_offsets_w2[num_experts] = s_mt2[e];
        }
    }
    if (e == 0) {
        counters[0] = 0u;
        counters[1] = 0u;
    }
}

extern "C" void nc_moe_count_prefix_worklist(
    const void* topk_ids, void* offsets, void* cursor,
    void* tile_offsets_w1, void* tile_offsets_w2, void* counters,
    int total, int num_experts, int bm, int n_tiles_w1, int n_tiles_w2, void* stream)
{
    moe_count_prefix_worklist_kernel<<<1, 1024, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(topk_ids), static_cast<uint32_t*>(offsets),
        static_cast<uint32_t*>(cursor), static_cast<uint32_t*>(tile_offsets_w1),
        static_cast<uint32_t*>(tile_offsets_w2), static_cast<uint32_t*>(counters),
        total, num_experts, bm, n_tiles_w1, n_tiles_w2);
}


// Warp-level top-k router selection (fast path). Same selection order/tie-break as sigmoid_bias_topk_kernel.
__global__ void sigmoid_bias_topk_fast_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int num_experts, int top_k, float routed_scale, int bias_in_logit_space)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_scores[512];
    __shared__ float s_warp_val[4][10];
    __shared__ int32_t s_warp_idx[4][10];
    __shared__ int32_t s_ids[16];
    __shared__ float s_wts[16];
    const float* row = logits + static_cast<int64_t>(t) * num_experts;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float my_key[4];
    int32_t my_idx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = tid + i * 128;
        if (e < num_experts) {
            float lg = row[e];
            float sc = sigmoidf(lg);
            float key = (bias_in_logit_space ? lg : sc) + router_bias[e];
            s_scores[e] = sc;
            my_key[i] = key;
            my_idx[i] = e;
        } else {
            s_scores[e] = 0.0f;
            my_key[i] = -FLT_MAX;
            my_idx[i] = e;
        }
    }
    __syncthreads();
    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (my_key[i] > best_v || (my_key[i] == best_v && my_idx[i] < best_i)) {
                best_v = my_key[i];
                best_i = my_idx[i];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_warp_val[warp][k] = best_v; s_warp_idx[warp][k] = best_i; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (my_idx[i] == best_i) my_key[i] = -FLT_MAX;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float cand_v[2];
        int32_t cand_i[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c = lane + j * 32;
            if (c < 40) {
                int w = c / 10;
                int kk = c % 10;
                cand_v[j] = s_warp_val[w][kk];
                cand_i[j] = s_warp_idx[w][kk];
            } else {
                cand_v[j] = -FLT_MAX;
                cand_i[j] = 0x7FFFFFFF;
            }
        }
        for (int k = 0; k < top_k; ++k) {
            float best_v = -FLT_MAX;
            int32_t best_i = 0x7FFFFFFF;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (cand_v[j] > best_v || (cand_v[j] == best_v && cand_i[j] < best_i)) {
                    best_v = cand_v[j];
                    best_i = cand_i[j];
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
            }
            if (lane == 0) {
                if (best_i < 0 || best_i >= num_experts) {
                    s_ids[k] = (num_experts > 0) ? (k % num_experts) : 0;
                    s_wts[k] = 0.0f;
                } else {
                    s_ids[k] = best_i;
                    s_wts[k] = isfinite(s_scores[best_i]) ? s_scores[best_i] : 0.0f;
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (cand_i[j] == best_i) cand_v[j] = -FLT_MAX;
            }
        }
        if (lane == 0) {
            float sum_w = 0.0f;
            for (int k = 0; k < top_k; ++k) sum_w += s_wts[k];
            float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
            for (int k = 0; k < top_k; ++k) {
                topk_ids[static_cast<int64_t>(t) * top_k + k] = s_ids[k];
                topk_weights[static_cast<int64_t>(t) * top_k + k] = s_wts[k] * inv_sum;
            }
        }
    }
}

extern "C" void nc_sigmoid_bias_topk_fast(
    const void* logits, const void* router_bias, void* topk_ids, void* topk_weights,
    int T, int num_experts, int top_k, float routed_scale, int bias_in_logit_space, void* stream)
{
    sigmoid_bias_topk_fast_kernel<<<T, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(logits), static_cast<const float*>(router_bias),
        static_cast<int32_t*>(topk_ids), static_cast<float*>(topk_weights),
        T, num_experts, top_k, routed_scale, bias_in_logit_space);
}

