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
    __shared__ int32_t s_ids[16];
    __shared__ float s_wts[16];
    __shared__ float s_best_val[16];
    __shared__ int32_t s_best_idx[16];
    __shared__ int32_t s_sel_id;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float key = -FLT_MAX;
    int id = 0x7FFFFFFF;
    if (tid < num_experts) {
        float lg = logits[static_cast<int64_t>(t) * num_experts + tid];
        float sc = sigmoidf(lg);
        s_scores[tid] = sc;
        key = (bias_in_logit_space ? lg : sc) + router_bias[tid];
        id = tid;
    }
    for (int k = 0; k < top_k; ++k) {
        float bv = key;
        int bi = id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_best_val[warp] = bv; s_best_idx[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float best_v = s_best_val[0];
            int best_i = s_best_idx[0];
            for (int w = 1; w < 16; ++w) {
                if (s_best_val[w] > best_v || (s_best_val[w] == best_v && s_best_idx[w] < best_i)) {
                    best_v = s_best_val[w]; best_i = s_best_idx[w];
                }
            }
            if (best_i < 0 || best_i >= num_experts) {
                s_ids[k] = (num_experts > 0) ? (k % num_experts) : 0;
                s_wts[k] = 0.0f;
                s_sel_id = -1;
            } else {
                s_ids[k] = best_i;
                s_wts[k] = isfinite(s_scores[best_i]) ? s_scores[best_i] : 0.0f;
                s_sel_id = best_i;
            }
        }
        __syncthreads();
        if (tid == s_sel_id) key = -FLT_MAX;
    }
    if (tid == 0) {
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
    sigmoid_bias_topk_kernel<<<T, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(logits), static_cast<const float*>(router_bias),
        static_cast<int32_t*>(topk_ids), static_cast<float*>(topk_weights),
        T, num_experts, top_k, routed_scale, bias_in_logit_space);
}

// Fused count + warp-level exclusive scan + scatter + active-expert compaction in one block.
__global__ void moe_dispatch_fused_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ group_token,
    uint32_t* __restrict__ group_slot,
    float* __restrict__ group_weight,
    int32_t* __restrict__ active_experts,
    int total, int top_k, int num_experts, int max_active)
{
    __shared__ uint32_t s_counts[512];
    __shared__ uint32_t s_cursor[512];
    __shared__ uint32_t s_warp_sums[16];
    __shared__ uint32_t s_warp_offsets[16];
    __shared__ int32_t s_active[512];
    __shared__ uint32_t s_nactive;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (tid < num_experts) s_counts[tid] = 0u;
    if (tid == 0) s_nactive = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        int id = topk_ids[i];
        if (id >= 0 && id < num_experts) atomicAdd(&s_counts[id], 1u);
    }
    __syncthreads();
    uint32_t c = (tid < num_experts) ? s_counts[tid] : 0u;
    uint32_t inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += v;
    }
    if (lane == 31) s_warp_sums[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = (lane < 16) ? s_warp_sums[lane] : 0u;
        uint32_t winc = wv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xffffffffu, winc, off);
            if (lane >= off) winc += v;
        }
        if (lane < 16) s_warp_offsets[lane] = winc - wv;
    }
    __syncthreads();
    if (tid < num_experts) {
        uint32_t exc = s_warp_offsets[warp] + (inc - c);
        offsets[tid] = exc;
        s_cursor[tid] = exc;
        if (c > 0u) {
            uint32_t pos = atomicAdd(&s_nactive, 1u);
            s_active[pos] = tid;
        }
    }
    if (tid == 0) offsets[num_experts] = static_cast<uint32_t>(total);
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        int id = topk_ids[i];
        if (id >= 0 && id < num_experts) {
            uint32_t pos = atomicAdd(&s_cursor[id], 1u);
            group_token[pos] = static_cast<uint32_t>(i / top_k);
            group_slot[pos] = static_cast<uint32_t>(i);
            group_weight[pos] = topk_weights[i];
        }
    }
    uint32_t nact = s_nactive;
    for (int i = tid; i < max_active; i += blockDim.x) {
        active_experts[i] = (i < static_cast<int>(nact)) ? s_active[i] : -1;
    }
    if (tid < num_experts) cursor[tid] = s_cursor[tid];
}

extern "C" void nc_moe_dispatch_fused(
    const void* topk_ids, const void* topk_weights, void* offsets, void* cursor,
    void* group_token, void* group_slot, void* group_weight, void* active_experts,
    int total, int top_k, int num_experts, int max_active, void* stream)
{
    moe_dispatch_fused_kernel<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(topk_ids), static_cast<const float*>(topk_weights),
        static_cast<uint32_t*>(offsets), static_cast<uint32_t*>(cursor),
        static_cast<uint32_t*>(group_token), static_cast<uint32_t*>(group_slot),
        static_cast<float*>(group_weight), static_cast<int32_t*>(active_experts),
        total, top_k, num_experts, max_active);
}

// Decode w1: register-resident X, one warp per 8 output rows, ILP 4 accumulators.
template <int MAX_M>
__global__ void moe_w1_decode_reg_kernel(
    const bf16* __restrict__ x_latent,
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const uint32_t* __restrict__ group_token,
    const uint32_t* __restrict__ offsets,
    const int32_t* __restrict__ active_experts,
    bf16* __restrict__ inter_out,
    int T, int latent_dim, int hidden_dim, float clamp_scale)
{
    int e = active_experts[blockIdx.y];
    if (e < 0) return;
    int n0 = blockIdx.x * 64;
    if (n0 >= hidden_dim) return;
    uint32_t start = offsets[e];
    uint32_t end = offsets[e + 1];
    if (start >= end) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nbk = latent_dim / 32;
    for (uint32_t cs = start; cs < end; cs += MAX_M) {
        int clen = static_cast<int>(min(static_cast<uint32_t>(MAX_M), end - cs));
        uint4 xr[MAX_M][4];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < clen) {
                uint32_t tok = group_token[cs + m];
                if (lane < nbk) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x_latent + static_cast<int64_t>(tok) * latent_dim + lane * 32);
                    xr[m][0] = ld_ca_u4(xp + 0);
                    xr[m][1] = ld_ca_u4(xp + 1);
                    xr[m][2] = ld_ca_u4(xp + 2);
                    xr[m][3] = ld_ca_u4(xp + 3);
                }
            }
        }
        for (int rr = 0; rr < 8; ++rr) {
            int n = n0 + warp * 8 + rr;
            if (n >= hidden_dim) break;
            int64_t row_idx = static_cast<int64_t>(e) * hidden_dim + n;
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
            const uint8_t* s_ptr = w1_scale + row_idx * nbk;
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
            if (lane < nbk) {
                uint4 wv = ld_cs_u4(w_ptr + lane);
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + lane));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float2 wf[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2(wb[j]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < clen) {
                        float bs0 = 0.f, bs1 = 0.f, bs2 = 0.f, bs3 = 0.f;
                        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(&xr[m]);
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            __nv_bfloat162 xb = *reinterpret_cast<const __nv_bfloat162*>(&x32[j]);
                            float2 xf = __bfloat1622float2(xb);
                            if ((j & 3) == 0) { bs0 = fmaf(wf[j].x, xf.x, bs0); bs0 = fmaf(wf[j].y, xf.y, bs0); }
                            else if ((j & 3) == 1) { bs1 = fmaf(wf[j].x, xf.x, bs1); bs1 = fmaf(wf[j].y, xf.y, bs1); }
                            else if ((j & 3) == 2) { bs2 = fmaf(wf[j].x, xf.x, bs2); bs2 = fmaf(wf[j].y, xf.y, bs2); }
                            else { bs3 = fmaf(wf[j].x, xf.x, bs3); bs3 = fmaf(wf[j].y, xf.y, bs3); }
                        }
                        acc[m] = fmaf((bs0 + bs1) + (bs2 + bs3), sc, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < clen) {
                    float sum = warp_sum(acc[m]);
                    if (lane == 0) {
                        float clamped = clamp_scale * tanhf(sum / clamp_scale);
                        float r = fmaxf(0.0f, clamped);
                        inter_out[static_cast<int64_t>(cs + m) * hidden_dim + n] = f2bf(r * r);
                    }
                }
            }
        }
    }
}

// Decode w1 with transposed shared X for larger MAX_M (conflict-free shared reads).
template <int MAX_M>
__global__ void moe_w1_decode_smem_kernel(
    const bf16* __restrict__ x_latent,
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const uint32_t* __restrict__ group_token,
    const uint32_t* __restrict__ offsets,
    const int32_t* __restrict__ active_experts,
    bf16* __restrict__ inter_out,
    int T, int latent_dim, int hidden_dim, float clamp_scale)
{
    extern __shared__ float s_x[]; // [MAX_M][32][nbk]
    int e = active_experts[blockIdx.y];
    if (e < 0) return;
    int n0 = blockIdx.x * 64;
    if (n0 >= hidden_dim) return;
    uint32_t start = offsets[e];
    uint32_t end = offsets[e + 1];
    if (start >= end) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    int nbk = latent_dim / 32;
    for (uint32_t cs = start; cs < end; cs += MAX_M) {
        int clen = static_cast<int>(min(static_cast<uint32_t>(MAX_M), end - cs));
        for (int m = 0; m < clen; ++m) {
            uint32_t tok = group_token[cs + m];
            const bf16* src = x_latent + static_cast<int64_t>(tok) * latent_dim;
            for (int idx = tid; idx < latent_dim; idx += 256) {
                int bk = idx >> 5;
                int j = idx & 31;
                s_x[(m * 32 + j) * nbk + bk] = bf2f(src[idx]);
            }
        }
        __syncthreads();
        for (int rr = 0; rr < 8; ++rr) {
            int n = n0 + warp * 8 + rr;
            if (n >= hidden_dim) break;
            int64_t row_idx = static_cast<int64_t>(e) * hidden_dim + n;
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
            const uint8_t* s_ptr = w1_scale + row_idx * nbk;
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
            if (lane < nbk) {
                uint4 wv = ld_cs_u4(w_ptr + lane);
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + lane));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float2 wf[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2(wb[j]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < clen) {
                        float bs0 = 0.f, bs1 = 0.f, bs2 = 0.f, bs3 = 0.f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            float x0 = s_x[(m * 32 + 2 * j) * nbk + lane];
                            float x1 = s_x[(m * 32 + 2 * j + 1) * nbk + lane];
                            if ((j & 3) == 0) { bs0 = fmaf(wf[j].x, x0, bs0); bs0 = fmaf(wf[j].y, x1, bs0); }
                            else if ((j & 3) == 1) { bs1 = fmaf(wf[j].x, x0, bs1); bs1 = fmaf(wf[j].y, x1, bs1); }
                            else if ((j & 3) == 2) { bs2 = fmaf(wf[j].x, x0, bs2); bs2 = fmaf(wf[j].y, x1, bs2); }
                            else { bs3 = fmaf(wf[j].x, x0, bs3); bs3 = fmaf(wf[j].y, x1, bs3); }
                        }
                        acc[m] = fmaf((bs0 + bs1) + (bs2 + bs3), sc, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < clen) {
                    float sum = warp_sum(acc[m]);
                    if (lane == 0) {
                        float clamped = clamp_scale * tanhf(sum / clamp_scale);
                        float r = fmaxf(0.0f, clamped);
                        inter_out[static_cast<int64_t>(cs + m) * hidden_dim + n] = f2bf(r * r);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Prefill w1 (original chunked shared-X kernel, used for total_rows > 32).
__global__ void moe_w1_prefill_kernel(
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
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
            const uint8_t* s_ptr = w1_scale + row_idx * nbk;
            float acc[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
            for (int bk = lane; bk < nbk; bk += 32) {
                uint4 wv = ld_cs_u4(w_ptr + bk);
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
    const void* group_token, const void* offsets, const void* active_experts, void* inter_out,
    int T, int latent_dim, int hidden_dim, float clamp_scale, int num_experts, int max_active, void* stream)
{
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid((hidden_dim + 63) / 64, max_active);
    if (T <= 1) {
        moe_w1_decode_reg_kernel<1><<<grid, 256, 0, st>>>(
            static_cast<const bf16*>(x_latent), static_cast<const uint8_t*>(w1_data),
            static_cast<const uint8_t*>(w1_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(offsets), static_cast<const int32_t*>(active_experts),
            static_cast<bf16*>(inter_out), T, latent_dim, hidden_dim, clamp_scale);
    } else if (T <= 2) {
        moe_w1_decode_reg_kernel<2><<<grid, 256, 0, st>>>(
            static_cast<const bf16*>(x_latent), static_cast<const uint8_t*>(w1_data),
            static_cast<const uint8_t*>(w1_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(offsets), static_cast<const int32_t*>(active_experts),
            static_cast<bf16*>(inter_out), T, latent_dim, hidden_dim, clamp_scale);
    } else if (T <= 32) {
        size_t smem = static_cast<size_t>(4) * 32 * (latent_dim / 32) * sizeof(float);
        moe_w1_decode_smem_kernel<4><<<grid, 256, smem, st>>>(
            static_cast<const bf16*>(x_latent), static_cast<const uint8_t*>(w1_data),
            static_cast<const uint8_t*>(w1_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(offsets), static_cast<const int32_t*>(active_experts),
            static_cast<bf16*>(inter_out), T, latent_dim, hidden_dim, clamp_scale);
    } else {
        dim3 pgrid((hidden_dim + 63) / 64, num_experts);
        moe_w1_prefill_kernel<<<pgrid, 256, 0, st>>>(
            static_cast<const bf16*>(x_latent), static_cast<const uint8_t*>(w1_data),
            static_cast<const uint8_t*>(w1_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(offsets), static_cast<bf16*>(inter_out),
            T, latent_dim, hidden_dim, clamp_scale, num_experts);
    }
}

__global__ void moe_w2_mask_kernel(
    const bf16* __restrict__ inter_out,
    uint8_t* __restrict__ mask,
    int total_assign, int hidden_dim)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * (blockDim.x >> 5) + warp;
    int nbk = hidden_dim / 32;
    if (idx >= total_assign * nbk) return;
    int t = idx / nbk;
    int bk = idx % nbk;
    const uint16_t* row = reinterpret_cast<const uint16_t*>(inter_out + static_cast<int64_t>(t) * hidden_dim + bk * 32);
    uint16_t bits = row[lane];
    int nz = ((bits & 0x7FFFu) != 0) ? 1 : 0;
    unsigned ballot = __ballot_sync(0xffffffffu, nz);
    if (lane == 0) mask[idx] = (ballot != 0u) ? 1u : 0u;
}

extern "C" void nc_moe_w2_masks(
    const void* inter_out, void* mask, int total_assign, int hidden_dim, void* stream)
{
    int nbk = hidden_dim / 32;
    int total = total_assign * nbk;
    int grid = (total + 7) / 8;
    moe_w2_mask_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(inter_out), static_cast<uint8_t*>(mask), total_assign, hidden_dim);
}

// Decode w2: transposed shared X (conflict-free), ILP 4 accumulators, activation-sparse blocks.
template <int MAX_M>
__global__ void moe_w2_decode_kernel(
    const bf16* __restrict__ inter_out,
    const uint8_t* __restrict__ x_mask,
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    const uint32_t* __restrict__ group_token,
    const uint32_t* __restrict__ group_slot,
    const float* __restrict__ group_weight,
    const uint32_t* __restrict__ offsets,
    const int32_t* __restrict__ active_experts,
    float* __restrict__ assign_out,
    int T, int latent_dim, int hidden_dim)
{
    extern __shared__ uint32_t s_xp[]; // [MAX_M][16][nbk] packed bf16x2
    int e = active_experts[blockIdx.y];
    if (e < 0) return;
    int n0 = blockIdx.x * 64;
    if (n0 >= latent_dim) return;
    uint32_t start = offsets[e];
    uint32_t end = offsets[e + 1];
    if (start >= end) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = threadIdx.x;
    int nbk = hidden_dim / 32;
    for (uint32_t cs = start; cs < end; cs += MAX_M) {
        int clen = static_cast<int>(min(static_cast<uint32_t>(MAX_M), end - cs));
        for (int m = 0; m < clen; ++m) {
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(inter_out + static_cast<int64_t>(cs + m) * hidden_dim);
            for (int idx = tid; idx < hidden_dim / 2; idx += blockDim.x) {
                int bk = idx >> 4;
                int j2 = idx & 15;
                s_xp[(m * 16 + j2) * nbk + bk] = src32[idx];
            }
        }
        __syncthreads();
        for (int rr = 0; rr < 4; ++rr) {
            int n = n0 + warp * 4 + rr;
            if (n >= latent_dim) break;
            int64_t row_idx = static_cast<int64_t>(e) * latent_dim + n;
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim / 2));
            const uint8_t* s_ptr = w2_scale + row_idx * nbk;
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
            for (int bk = lane; bk < nbk; bk += 32) {
                int active_m = 0;
                if (x_mask == nullptr) {
                    active_m = (1 << clen) - 1;
                } else {
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < clen && x_mask[static_cast<int64_t>(cs + m) * nbk + bk] != 0) active_m |= (1 << m);
                    }
                }
                if (active_m == 0) continue;
                uint4 wv = ld_cs_u4(w_ptr + bk);
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float2 wf[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2(wb[j]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < clen && (active_m & (1 << m))) {
                        float bs0 = 0.f, bs1 = 0.f, bs2 = 0.f, bs3 = 0.f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            uint32_t packed = s_xp[(m * 16 + j) * nbk + bk];
                            float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed));
                            if ((j & 3) == 0) { bs0 = fmaf(wf[j].x, xf.x, bs0); bs0 = fmaf(wf[j].y, xf.y, bs0); }
                            else if ((j & 3) == 1) { bs1 = fmaf(wf[j].x, xf.x, bs1); bs1 = fmaf(wf[j].y, xf.y, bs1); }
                            else if ((j & 3) == 2) { bs2 = fmaf(wf[j].x, xf.x, bs2); bs2 = fmaf(wf[j].y, xf.y, bs2); }
                            else { bs3 = fmaf(wf[j].x, xf.x, bs3); bs3 = fmaf(wf[j].y, xf.y, bs3); }
                        }
                        acc[m] = fmaf((bs0 + bs1) + (bs2 + bs3), sc, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < clen) {
                    float sum = warp_sum(acc[m]);
                    if (lane == 0) {
                        uint32_t slot = group_slot[cs + m];
                        assign_out[static_cast<int64_t>(slot) * latent_dim + n] = sum * group_weight[cs + m];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Prefill w2 (original chunked kernel, used for total_rows > 32).
__global__ void moe_w2_prefill_kernel(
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
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim / 2));
            const uint8_t* s_ptr = w2_scale + row_idx * nbk;
            float acc[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
            for (int bk = lane; bk < nbk; bk += 32) {
                uint4 wv = ld_cs_u4(w_ptr + bk);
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
    const void* inter_out, const void* x_mask, const void* w2_data, const void* w2_scale,
    const void* group_token, const void* group_slot, const void* group_weight, const void* offsets,
    const void* active_experts, void* assign_out,
    int T, int latent_dim, int hidden_dim, int num_experts, int max_active, void* stream)
{
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid((latent_dim + 63) / 64, max_active);
    if (T <= 1) {
        size_t smem = static_cast<size_t>(1) * 16 * (hidden_dim / 32) * sizeof(uint32_t);
        moe_w2_decode_kernel<1><<<grid, 512, smem, st>>>(
            static_cast<const bf16*>(inter_out), static_cast<const uint8_t*>(x_mask),
            static_cast<const uint8_t*>(w2_data),
            static_cast<const uint8_t*>(w2_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(group_slot), static_cast<const float*>(group_weight),
            static_cast<const uint32_t*>(offsets), static_cast<const int32_t*>(active_experts),
            static_cast<float*>(assign_out), T, latent_dim, hidden_dim);
    } else if (T <= 16) {
        size_t smem = static_cast<size_t>(4) * 16 * (hidden_dim / 32) * sizeof(uint32_t);
        moe_w2_decode_kernel<4><<<grid, 512, smem, st>>>(
            static_cast<const bf16*>(inter_out), static_cast<const uint8_t*>(x_mask),
            static_cast<const uint8_t*>(w2_data),
            static_cast<const uint8_t*>(w2_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(group_slot), static_cast<const float*>(group_weight),
            static_cast<const uint32_t*>(offsets), static_cast<const int32_t*>(active_experts),
            static_cast<float*>(assign_out), T, latent_dim, hidden_dim);
    } else if (T <= 32) {
        static bool w2_attr_set = false;
        if (!w2_attr_set) {
            cudaFuncSetAttribute(moe_w2_decode_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 100000);
            w2_attr_set = true;
        }
        size_t smem = static_cast<size_t>(8) * 16 * (hidden_dim / 32) * sizeof(uint32_t);
        moe_w2_decode_kernel<8><<<grid, 512, smem, st>>>(
            static_cast<const bf16*>(inter_out), static_cast<const uint8_t*>(x_mask),
            static_cast<const uint8_t*>(w2_data),
            static_cast<const uint8_t*>(w2_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(group_slot), static_cast<const float*>(group_weight),
            static_cast<const uint32_t*>(offsets), static_cast<const int32_t*>(active_experts),
            static_cast<float*>(assign_out), T, latent_dim, hidden_dim);
    } else {
        dim3 pgrid((latent_dim + 63) / 64, num_experts);
        moe_w2_prefill_kernel<<<pgrid, 256, 0, st>>>(
            static_cast<const bf16*>(inter_out), static_cast<const uint8_t*>(w2_data),
            static_cast<const uint8_t*>(w2_scale), static_cast<const uint32_t*>(group_token),
            static_cast<const uint32_t*>(group_slot), static_cast<const float*>(group_weight),
            static_cast<const uint32_t*>(offsets), static_cast<float*>(assign_out),
            T, latent_dim, hidden_dim, num_experts);
    }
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
