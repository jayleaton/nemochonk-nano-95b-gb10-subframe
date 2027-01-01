#include "common.cuh"

static __device__ __forceinline__ float warp_sum16(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ float warp_sum8(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ void bf16x8_to_f32(const bf16* p, float (&out)[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i * 2]     = __uint_as_float(w[i] << 16);
        out[i * 2 + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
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
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

struct GdpSlotDesc {
    int row0;
    int rows;
    int start_pos;
    int pad;
    void* conv_state;
    void* ssm_state;
};

static __device__ __forceinline__ void gdp_hh_issue_loads(
    int t0, int nb, int tid, int head, int n_heads, int conv_dim, int v_tile,
    const bf16* qkv_conv, const float* scalars, int d_row0,
    bf16* sKbuf, bf16* sVbuf, bf16* sQbuf, float* sScbuf)
{
    constexpr int K_DIM = 128, V_DIM = 64, H_STEPS = 3;
    constexpr int K_CHUNKS = H_STEPS * K_DIM / 8;
    constexpr int V_TILE = 32;
    constexpr int V_CHUNKS = H_STEPS * V_TILE / 8;
    constexpr int Q_CHUNKS = K_DIM / 8;
    constexpr int SC_CHUNKS = 8;
    constexpr int PER_ROW = K_CHUNKS + V_CHUNKS + Q_CHUNKS + SC_CHUNKS;
    int q_off = 0;
    int k_off = n_heads * K_DIM;
    int v_off = n_heads * (K_DIM + H_STEPS * K_DIM);
    int total_tasks = nb * PER_ROW;
    for (int task = tid; task < total_tasks; task += blockDim.x) {
        int b = task / PER_ROW;
        int local = task % PER_ROW;
        int row = d_row0 + t0 + b;
        const bf16* tok_qkv = qkv_conv + (size_t)row * conv_dim;
        if (local < K_CHUNKS) {
            cp_async16(sKbuf + b * (H_STEPS * K_DIM) + local * 8, tok_qkv + k_off + head * H_STEPS * K_DIM + local * 8);
        } else if (local < K_CHUNKS + V_CHUNKS) {
            int idx = local - K_CHUNKS;
            int r = idx >> 2;
            int c = idx & 3;
            int v_off_local = v_tile * V_TILE + c * 8;
            cp_async16(sVbuf + b * (H_STEPS * V_DIM) + r * V_DIM + v_off_local,
                       tok_qkv + v_off + head * H_STEPS * V_DIM + r * V_DIM + v_off_local);
        } else if (local < K_CHUNKS + V_CHUNKS + Q_CHUNKS) {
            int idx = local - (K_CHUNKS + V_CHUNKS);
            cp_async16(sQbuf + b * K_DIM + idx * 8, tok_qkv + q_off + head * K_DIM + idx * 8);
        } else {
            int idx = local - (K_CHUNKS + V_CHUNKS + Q_CHUNKS);
            cp_async4(sScbuf + b * 8 + idx, scalars + ((size_t)row * n_heads + head) * 8 + idx);
        }
    }
    cp_commit();
}

__global__ void gdp_householder3_fast_kernel(
    const bf16* __restrict__ qkv_conv, const float* __restrict__ scalars,
    const GdpSlotDesc* __restrict__ descs, int num_slots, int gdp_idx,
    bf16* __restrict__ out, int n_heads)
{
    constexpr int K_DIM = 128, V_DIM = 64, H_STEPS = 3, BATCH = 16;
    __shared__ __align__(16) bf16 sK[2][BATCH][H_STEPS * K_DIM];
    __shared__ __align__(16) bf16 sV[2][BATCH][H_STEPS * V_DIM];
    __shared__ __align__(16) bf16 sQ[2][BATCH][K_DIM];
    __shared__ float sSc[2][BATCH][8];
    int head = blockIdx.x;
    int v_tile = blockIdx.y;
    int slot = blockIdx.z;
    if (head >= n_heads || slot >= num_slots) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 3;
    int lane8 = lane & 7;
    int v = v_tile * 32 + warp * 4 + group;
    int k_base = lane8 * 16;
    const GdpSlotDesc d = descs[slot];
    int conv_dim = n_heads * (K_DIM + H_STEPS * K_DIM + H_STEPS * V_DIM);
    float* ssm = static_cast<float*>(d.ssm_state) + (size_t)gdp_idx * n_heads * V_DIM * K_DIM;
    float* p = ssm + ((size_t)head * V_DIM + v) * K_DIM + k_base;
    float st[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v4 = *reinterpret_cast<float4*>(p + i * 4);
        st[i * 4 + 0] = v4.x; st[i * 4 + 1] = v4.y; st[i * 4 + 2] = v4.z; st[i * 4 + 3] = v4.w;
    }
    int num_batches = (d.rows + BATCH - 1) / BATCH;
    if (num_batches <= 0) return;
    int nb0 = min(BATCH, d.rows);
    gdp_hh_issue_loads(0, nb0, tid, head, n_heads, conv_dim, v_tile, qkv_conv, scalars, d.row0,
                       &sK[0][0][0], &sV[0][0][0], &sQ[0][0][0], &sSc[0][0][0]);
    for (int bi = 0; bi < num_batches; ++bi) {
        int cur = bi & 1;
        int next = cur ^ 1;
        int t0 = bi * BATCH;
        int nb = min(BATCH, d.rows - t0);
        bool has_next = (bi + 1 < num_batches);
        if (has_next) {
            int nt0 = (bi + 1) * BATCH;
            int nnb = min(BATCH, d.rows - nt0);
            gdp_hh_issue_loads(nt0, nnb, tid, head, n_heads, conv_dim, v_tile, qkv_conv, scalars, d.row0,
                               &sK[next][0][0], &sV[next][0][0], &sQ[next][0][0], &sSc[next][0][0]);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            float g_exp = sSc[cur][b][0];
            #pragma unroll
            for (int i = 0; i < 16; ++i) st[i] *= g_exp;
            #pragma unroll
            for (int r = 0; r < H_STEPS; ++r) {
                float kf[16];
                bf16x8_to_f32(&sK[cur][b][r * K_DIM + k_base], *reinterpret_cast<float (*)[8]>(&kf[0]));
                bf16x8_to_f32(&sK[cur][b][r * K_DIM + k_base + 8], *reinterpret_cast<float (*)[8]>(&kf[8]));
                float kinv = sSc[cur][b][1 + r];
                float beta_r = sSc[cur][b][4 + r];
                float tv = bf2f(sV[cur][b][r * V_DIM + v]);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) dot = fmaf(st[i], kf[i], dot);
                float pred = warp_sum8(dot) * kinv;
                float dlt = beta_r * (tv - pred) * kinv;
                #pragma unroll
                for (int i = 0; i < 16; ++i) st[i] = fmaf(dlt, kf[i], st[i]);
            }
            float qf[16];
            bf16x8_to_f32(&sQ[cur][b][k_base], *reinterpret_cast<float (*)[8]>(&qf[0]));
            bf16x8_to_f32(&sQ[cur][b][k_base + 8], *reinterpret_cast<float (*)[8]>(&qf[8]));
            float qinv = sSc[cur][b][7];
            float odot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) odot = fmaf(st[i], qf[i], odot);
            float o = warp_sum8(odot) * qinv;
            if (lane8 == 0) {
                bf16* o_row = out + (size_t)(d.row0 + t0 + b) * (n_heads * V_DIM) + head * V_DIM;
                o_row[v] = f2bf(o);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v4 = make_float4(st[i * 4 + 0], st[i * 4 + 1], st[i * 4 + 2], st[i * 4 + 3]);
        *reinterpret_cast<float4*>(p + i * 4) = v4;
    }
}

extern "C" void nc_gdp_householder3_fast(
    const void* qkv_conv, const void* scalars, const void* descs,
    int num_slots, int gdp_idx, void* out, int n_heads, void* stream)
{
    dim3 grid(n_heads, 2, num_slots);
    gdp_householder3_fast_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv_conv), static_cast<const float*>(scalars),
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx,
        static_cast<bf16*>(out), n_heads);
}

// Fused GDP causal conv1d + SiLU + precompute (norm scalars) with sliding-window shared input.
// Replaces gdp_causal_conv1d_silu_slots + gdp_precompute in the fast path.
template <int TILE_T>
__global__ void gdp_conv_precompute_fused_fast_kernel(
    const bf16* __restrict__ qkv_in, int in_row_stride,
    const bf16* __restrict__ conv_w, const bf16* __restrict__ decay_beta,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias,
    const GdpSlotDesc* __restrict__ descs, int num_slots, int gdp_idx,
    bf16* __restrict__ qkv_out, int conv_dim, float* __restrict__ scalars,
    int n_heads, float decay_lower_bound)
{
    constexpr int K_DIM = 128, H_STEPS = 3, CH = 704;
    constexpr int IN_ROWS = TILE_T + 3;
    __shared__ __align__(16) bf16 s_w[CH][4];
    __shared__ __align__(16) bf16 s_in[IN_ROWS][CH];
    __shared__ float s_ss[TILE_T][4];
    int head = blockIdx.x;
    int tile = blockIdx.y;
    int slot = blockIdx.z;
    if (head >= n_heads || slot >= num_slots) return;
    const GdpSlotDesc d = descs[slot];
    int t0 = tile * TILE_T;
    if (t0 >= d.rows) return;
    int nb = min(TILE_T, d.rows - t0);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int k_off = n_heads * K_DIM;
    int v_off = n_heads * (K_DIM + H_STEPS * K_DIM);
    int db_dim = n_heads * (1 + H_STEPS);
    for (int lc = tid; lc < CH; lc += blockDim.x) {
        int gc;
        if (lc < 128) gc = head * 128 + lc;
        else if (lc < 512) gc = k_off + head * 384 + (lc - 128);
        else gc = v_off + head * 192 + (lc - 512);
        const bf16* w = conv_w + (size_t)gc * 4;
        s_w[lc][0] = w[0]; s_w[lc][1] = w[1]; s_w[lc][2] = w[2]; s_w[lc][3] = w[3];
    }
    int nload = (t0 == 0) ? nb : (nb + 3);
    int total_tasks = nload * 88;
    for (int task = tid; task < total_tasks; task += blockDim.x) {
        int r = task / 88;
        int chunk = task % 88;
        int dst_row = (t0 == 0) ? (r + 3) : r;
        int src_row = (t0 == 0) ? r : (t0 - 3 + r);
        int row = d.row0 + src_row;
        if (chunk < 16) {
            int off = head * 128 + chunk * 8;
            *reinterpret_cast<uint4*>(&s_in[dst_row][chunk * 8]) = *reinterpret_cast<const uint4*>(qkv_in + (size_t)row * in_row_stride + off);
        } else if (chunk < 64) {
            int kc = chunk - 16;
            int off = k_off + head * 384 + kc * 8;
            *reinterpret_cast<uint4*>(&s_in[dst_row][128 + kc * 8]) = *reinterpret_cast<const uint4*>(qkv_in + (size_t)row * in_row_stride + off);
        } else {
            int vc = chunk - 64;
            int off = v_off + head * 192 + vc * 8;
            *reinterpret_cast<uint4*>(&s_in[dst_row][512 + vc * 8]) = *reinterpret_cast<const uint4*>(qkv_in + (size_t)row * in_row_stride + off);
        }
    }
    if (t0 == 0) {
        const bf16* st = static_cast<const bf16*>(d.conv_state) + (size_t)gdp_idx * conv_dim * 3;
        for (int lc = tid; lc < CH; lc += blockDim.x) {
            int gc;
            if (lc < 128) gc = head * 128 + lc;
            else if (lc < 512) gc = k_off + head * 384 + (lc - 128);
            else gc = v_off + head * 192 + (lc - 512);
            s_in[0][lc] = st[(size_t)gc * 3 + 0];
            s_in[1][lc] = st[(size_t)gc * 3 + 1];
            s_in[2][lc] = st[(size_t)gc * 3 + 2];
        }
    }
    __syncthreads();
    int seg_base, per_thread;
    bool is_norm = (warp < 4);
    if (warp < 4) { seg_base = warp * 128; per_thread = 4; }
    else if (warp < 7) { seg_base = 512 + (warp - 4) * 64; per_thread = 2; }
    else { seg_base = 0; per_thread = 0; }
    for (int lt = 0; lt < nb; ++lt) {
        if (per_thread > 0) {
            int lc0 = seg_base + lane * per_thread;
            int gc0;
            if (seg_base < 128) gc0 = head * 128 + lc0;
            else if (seg_base < 512) gc0 = k_off + head * 384 + (lc0 - 128);
            else gc0 = v_off + head * 192 + (lc0 - 512);
            int row = d.row0 + t0 + lt;
            float ss = 0.0f;
            if (per_thread == 4) {
                uint2 a0 = *reinterpret_cast<const uint2*>(&s_in[lt][lc0]);
                uint2 a1 = *reinterpret_cast<const uint2*>(&s_in[lt + 1][lc0]);
                uint2 a2 = *reinterpret_cast<const uint2*>(&s_in[lt + 2][lc0]);
                uint2 a3 = *reinterpret_cast<const uint2*>(&s_in[lt + 3][lc0]);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
                const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
                uint2 outv;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int lc = lc0 + c;
                    float w0 = bf2f(s_w[lc][0]), w1 = bf2f(s_w[lc][1]), w2 = bf2f(s_w[lc][2]), w3 = bf2f(s_w[lc][3]);
                    float x0, x1, x2, x3;
                    if ((c & 1) == 0) {
                        x0 = __bfloat162float(p0[c >> 1].x); x1 = __bfloat162float(p1[c >> 1].x);
                        x2 = __bfloat162float(p2[c >> 1].x); x3 = __bfloat162float(p3[c >> 1].x);
                    } else {
                        x0 = __bfloat162float(p0[c >> 1].y); x1 = __bfloat162float(p1[c >> 1].y);
                        x2 = __bfloat162float(p2[c >> 1].y); x3 = __bfloat162float(p3[c >> 1].y);
                    }
                    float y = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
                    float sv = siluf(y);
                    bf16 ob = f2bf(sv);
                    o2[c >> 1] = (c & 1) ? __halves2bfloat162(o2[c >> 1].x, ob) : __halves2bfloat162(ob, o2[c >> 1].y);
                    float svb = bf2f(ob);
                    ss = fmaf(svb, svb, ss);
                }
                *reinterpret_cast<uint2*>(qkv_out + (size_t)row * conv_dim + gc0) = outv;
            } else {
                uint a0 = *reinterpret_cast<const uint*>(&s_in[lt][lc0]);
                uint a1 = *reinterpret_cast<const uint*>(&s_in[lt + 1][lc0]);
                uint a2 = *reinterpret_cast<const uint*>(&s_in[lt + 2][lc0]);
                uint a3 = *reinterpret_cast<const uint*>(&s_in[lt + 3][lc0]);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
                const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
                uint outv;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    int lc = lc0 + c;
                    float w0 = bf2f(s_w[lc][0]), w1 = bf2f(s_w[lc][1]), w2 = bf2f(s_w[lc][2]), w3 = bf2f(s_w[lc][3]);
                    float x0 = (c == 0) ? __bfloat162float(p0[0].x) : __bfloat162float(p0[0].y);
                    float x1 = (c == 0) ? __bfloat162float(p1[0].x) : __bfloat162float(p1[0].y);
                    float x2 = (c == 0) ? __bfloat162float(p2[0].x) : __bfloat162float(p2[0].y);
                    float x3 = (c == 0) ? __bfloat162float(p3[0].x) : __bfloat162float(p3[0].y);
                    float y = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
                    float sv = siluf(y);
                    bf16 ob = f2bf(sv);
                    o2[0] = (c == 0) ? __halves2bfloat162(ob, o2[0].y) : __halves2bfloat162(o2[0].x, ob);
                }
                *reinterpret_cast<uint*>(qkv_out + (size_t)row * conv_dim + gc0) = outv;
            }
            if (is_norm) {
                float sum = warp_sum(ss);
                if (lane == 0) s_ss[lt][warp] = sum;
            }
        }
    }
    __syncthreads();
    if (tid < nb) {
        int lt = tid;
        int row = d.row0 + t0 + lt;
        float q_ss = s_ss[lt][0], k0_ss = s_ss[lt][1], k1_ss = s_ss[lt][2], k2_ss = s_ss[lt][3];
        float q_inv = rsqrtf(q_ss + 1e-6f) * 0.08838834764831845f;
        float kinv0 = rsqrtf(k0_ss + 1e-6f), kinv1 = rsqrtf(k1_ss + 1e-6f), kinv2 = rsqrtf(k2_ss + 1e-6f);
        const bf16* tok_db = decay_beta + (size_t)row * db_dim;
        float a_neg_exp = -expf(bf2f(A_log[head]));
        float dt_b = bf2f(dt_bias[head]);
        float decay_raw = bf2f(tok_db[head]) + dt_b;
        float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
        float g_log = a_neg_exp * sp;
        if (decay_lower_bound > -1e8f) g_log = fmaxf(g_log, decay_lower_bound);
        float g_exp = expf(g_log);
        float beta0 = sigmoidf(bf2f(tok_db[n_heads + head * 3 + 0]));
        float beta1 = sigmoidf(bf2f(tok_db[n_heads + head * 3 + 1]));
        float beta2 = sigmoidf(bf2f(tok_db[n_heads + head * 3 + 2]));
        float* dst = scalars + ((size_t)row * n_heads + head) * 8;
        dst[0] = g_exp; dst[1] = kinv0; dst[2] = kinv1; dst[3] = kinv2;
        dst[4] = beta0; dst[5] = beta1; dst[6] = beta2; dst[7] = q_inv;
    }
    if (t0 + nb == d.rows) {
        bf16* st = static_cast<bf16*>(d.conv_state) + (size_t)gdp_idx * conv_dim * 3;
        int rows = d.rows;
        for (int lc = tid; lc < CH; lc += blockDim.x) {
            int gc;
            if (lc < 128) gc = head * 128 + lc;
            else if (lc < 512) gc = k_off + head * 384 + (lc - 128);
            else gc = v_off + head * 192 + (lc - 512);
            bf16* dst = st + (size_t)gc * 3;
            float s0, s1, s2;
            if (rows >= 3) {
                s0 = bf2f(qkv_in[(size_t)(d.row0 + rows - 3) * in_row_stride + gc]);
                s1 = bf2f(qkv_in[(size_t)(d.row0 + rows - 2) * in_row_stride + gc]);
                s2 = bf2f(qkv_in[(size_t)(d.row0 + rows - 1) * in_row_stride + gc]);
            } else if (rows == 2) {
                float o2 = bf2f(dst[2]);
                s0 = o2;
                s1 = bf2f(qkv_in[(size_t)(d.row0) * in_row_stride + gc]);
                s2 = bf2f(qkv_in[(size_t)(d.row0 + 1) * in_row_stride + gc]);
            } else {
                float o1 = bf2f(dst[1]), o2 = bf2f(dst[2]);
                s0 = o1; s1 = o2;
                s2 = bf2f(qkv_in[(size_t)(d.row0) * in_row_stride + gc]);
            }
            dst[0] = f2bf(s0); dst[1] = f2bf(s1); dst[2] = f2bf(s2);
        }
    }
}

extern "C" void nc_gdp_conv_precompute_fused_fast(
    const void* qkv_in, int in_row_stride, const void* conv_w,
    const void* decay_beta, const void* A_log, const void* dt_bias,
    const void* descs, int num_slots, int gdp_idx,
    void* qkv_out, int conv_dim, void* scalars, int n_heads,
    float decay_lower_bound, int max_rows, void* stream)
{
    dim3 grid(n_heads, (max_rows + 7) / 8, num_slots);
    gdp_conv_precompute_fused_fast_kernel<8><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv_in), in_row_stride, static_cast<const bf16*>(conv_w),
        static_cast<const bf16*>(decay_beta), static_cast<const bf16*>(A_log), static_cast<const bf16*>(dt_bias),
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx,
        static_cast<bf16*>(qkv_out), conv_dim, static_cast<float*>(scalars),
        n_heads, decay_lower_bound);
}

