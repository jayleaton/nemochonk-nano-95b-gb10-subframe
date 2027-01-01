#include "common.cuh"

struct GdpSlotDesc {
    int row0;
    int rows;
    int start_pos;
    int pad;
    void* conv_state;
    void* ssm_state;
};

__global__ void embed_wide_init_kernel(
    const int* __restrict__ token_ids,
    const bf16* __restrict__ tok_embeddings,
    bf16* __restrict__ wide_streams,
    int T, int D, int num_streams)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tok = token_ids[t];
    const uint4* src = reinterpret_cast<const uint4*>(tok_embeddings + static_cast<int64_t>(tok) * D);
    bf16* dst_base = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    int d_vec = D / 8;
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        uint4 v = src[i];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(s) * D)[i] = v;
            }
        }
    }
}

extern "C" void nc_embed_wide_init(
    const void* token_ids, const void* tok_embeddings, void* wide_streams,
    int T, int D, int num_streams, void* stream)
{
    embed_wide_init_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(token_ids), static_cast<const bf16*>(tok_embeddings),
        static_cast<bf16*>(wide_streams), T, D, num_streams);
}

__global__ void wide_read_rmsnorm_kernel(
    const bf16* __restrict__ wide_streams,
    const bf16* __restrict__ read_logit,
    const bf16* __restrict__ norm_weight,
    bf16* __restrict__ out,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    __shared__ float s_r[4];
    __shared__ bf16 s_mix[3072];
    if (threadIdx.x < num_streams) {
        float f = sigmoidf(bf2f(read_logit[threadIdx.x]));
        s_r[threadIdx.x] = bf2f(f2bf(f));
    }
    __syncthreads();
    const bf16* row = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float m = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) m = fmaf(s_r[s], bf2f(row[static_cast<int64_t>(s) * D + d]), m);
        }
        bf16 b = f2bf(m);
        float x = bf2f(b);
        s_mix[d] = b;
        ss += x * x;
    }
    float inv = rsqrtf(block_sum<256>(ss, smem) / static_cast<float>(D) + eps);
    bf16* dst = out + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = f2bf(bf2f(s_mix[d]) * inv * bf2f(norm_weight[d]));
    }
}

extern "C" void nc_wide_read_rmsnorm(
    const void* wide_streams, const void* read_logit, const void* norm_weight, void* out,
    int T, int D, int num_streams, float eps, void* stream)
{
    wide_read_rmsnorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(wide_streams), static_cast<const bf16*>(read_logit),
        static_cast<const bf16*>(norm_weight), static_cast<bf16*>(out), T, D, num_streams, eps);
}

template <int BLOCK_THREADS>
__global__ void wide_write_dual_read_rmsnorm_kernel(
    bf16* __restrict__ wide_streams,
    const bf16* __restrict__ update,
    const bf16* __restrict__ extra_update,
    const bf16* __restrict__ write_logit,
    const bf16* __restrict__ retention_logit,
    float max_forget,
    const bf16* __restrict__ read1_logit,
    const bf16* __restrict__ norm1_weight,
    bf16* __restrict__ out1,
    const bf16* __restrict__ read2_logit,
    const bf16* __restrict__ norm2_weight,
    bf16* __restrict__ out2,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_w[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];
    __shared__ bf16 s_mix1[3072];
    __shared__ bf16 s_mix2[3072];
    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        s_w[s] = sigmoidf(bf2f(write_logit[s])) * 2.0f;
        s_ret[s] = 1.0f - max_forget * sigmoidf(-bf2f(retention_logit[s]));
        s_r1[s] = bf2f(f2bf(sigmoidf(bf2f(read1_logit[s]))));
        if (read2_logit != nullptr) s_r2[s] = bf2f(f2bf(sigmoidf(bf2f(read2_logit[s]))));
    }
    __syncthreads();
    bf16* row = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const bf16* upd = update + static_cast<int64_t>(t) * D;
    const bf16* ext = (extra_update != nullptr) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;
    bool do2 = (read2_logit != nullptr && out2 != nullptr);
    float ss1 = 0.0f, ss2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float u = bf2f(upd[d]);
        if (ext != nullptr) u += bf2f(ext[d]);
        float m1 = 0.0f, m2 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                bf16* sp = row + static_cast<int64_t>(s) * D + d;
                float xv = bf2f(*sp);
                xv = fmaf(u, s_w[s], xv * s_ret[s]);
                bf16 xb = f2bf(xv);
                *sp = xb;
                xv = bf2f(xb);
                m1 = fmaf(s_r1[s], xv, m1);
                if (do2) m2 = fmaf(s_r2[s], xv, m2);
            }
        }
        bf16 b1 = f2bf(m1);
        float x1 = bf2f(b1);
        s_mix1[d] = b1;
        ss1 += x1 * x1;
        if (do2) {
            bf16 b2 = f2bf(m2);
            float x2 = bf2f(b2);
            s_mix2[d] = b2;
            ss2 += x2 * x2;
        }
    }
    float inv1 = rsqrtf(block_sum<BLOCK_THREADS>(ss1, smem) / static_cast<float>(D) + eps);
    bf16* dst1 = out1 + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst1[d] = f2bf(bf2f(s_mix1[d]) * inv1 * bf2f(norm1_weight[d]));
    }
    if (do2) {
        float inv2 = rsqrtf(block_sum<BLOCK_THREADS>(ss2, smem) / static_cast<float>(D) + eps);
        bf16* dst2 = out2 + static_cast<int64_t>(t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst2[d] = f2bf(bf2f(s_mix2[d]) * inv2 * bf2f(norm2_weight[d]));
        }
    }
}

extern "C" void nc_wide_write_dual_read_rmsnorm(
    void* wide_streams, const void* update, const void* extra_update,
    const void* write_logit, const void* retention_logit, float max_forget,
    const void* read1_logit, const void* norm1_weight, void* out1,
    const void* read2_logit, const void* norm2_weight, void* out2,
    int T, int D, int num_streams, float eps, void* stream)
{
    wide_write_dual_read_rmsnorm_kernel<512><<<T, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<bf16*>(wide_streams), static_cast<const bf16*>(update),
        static_cast<const bf16*>(extra_update), static_cast<const bf16*>(write_logit),
        static_cast<const bf16*>(retention_logit), max_forget,
        static_cast<const bf16*>(read1_logit), static_cast<const bf16*>(norm1_weight),
        static_cast<bf16*>(out1), static_cast<const bf16*>(read2_logit),
        static_cast<const bf16*>(norm2_weight), static_cast<bf16*>(out2),
        T, D, num_streams, eps);
}

__global__ void rmsnorm_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ weight, bf16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    const bf16* xr = x + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf2f(xr[d]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum<256>(ss, smem) / static_cast<float>(D) + eps);
    bf16* dst = out + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = f2bf(bf2f(xr[d]) * inv * bf2f(weight[d]));
    }
}

extern "C" void nc_rmsnorm(const void* x, const void* weight, void* out, int T, int D, float eps, void* stream)
{
    rmsnorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(weight), static_cast<bf16*>(out), T, D, eps);
}

__global__ void layernorm_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ weight, const bf16* __restrict__ bias,
    bf16* __restrict__ out, int T, int D, int in_stride, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    const bf16* xr = x + static_cast<int64_t>(t) * in_stride;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += bf2f(xr[d]);
    float mean = block_sum<256>(sum, smem) / static_cast<float>(D);
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = bf2f(xr[d]) - mean;
        var += diff * diff;
    }
    float inv = rsqrtf(block_sum<256>(var, smem) / static_cast<float>(D) + eps);
    bf16* dst = out + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm = (bf2f(xr[d]) - mean) * inv;
        float w = bf2f(weight[d]);
        float b = (bias != nullptr) ? bf2f(bias[d]) : 0.0f;
        dst[d] = f2bf(norm * w + b);
    }
}

extern "C" void nc_layernorm(
    const void* x, const void* weight, const void* bias, void* out,
    int T, int D, int in_stride, float eps, void* stream)
{
    layernorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(weight), static_cast<const bf16*>(bias),
        static_cast<bf16*>(out), T, D, in_stride, eps);
}

__global__ void clamped_relu2_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, int64_t n, float clamp_scale)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf2f(x[i]);
    float clamped = clamp_scale * tanhf(v / clamp_scale);
    float r = fmaxf(0.0f, clamped);
    out[i] = f2bf(r * r);
}

extern "C" void nc_clamped_relu2(const void* x, void* out, int64_t n, float clamp_scale, void* stream)
{
    int grid = static_cast<int>((n + 255) / 256);
    clamped_relu2_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x), static_cast<bf16*>(out), n, clamp_scale);
}

__global__ void gdp_gated_rmsnorm_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ gate, int gate_stride,
    const bf16* __restrict__ weight, bf16* __restrict__ out,
    int T, int n_heads, int head_dim, float eps)
{
    int total = T * n_heads;
    int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= total) return;
    int t = warp_global / n_heads;
    int h = warp_global % n_heads;
    const bf16* xp = x + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;
    const bf16* gp = gate + static_cast<int64_t>(t) * gate_stride + h * head_dim;
    const bf16* wp = weight + h * head_dim;
    bf16* op = out + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;
    float z0 = 0.0f, z1 = 0.0f;
    if (lane < head_dim) z0 = bf2f(xp[lane]) * siluf(bf2f(gp[lane]));
    if (lane + 32 < head_dim) z1 = bf2f(xp[lane + 32]) * siluf(bf2f(gp[lane + 32]));
    float ss = warp_sum(z0 * z0 + z1 * z1);
    float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    if (lane < head_dim) op[lane] = f2bf(z0 * inv * bf2f(wp[lane]));
    if (lane + 32 < head_dim) op[lane + 32] = f2bf(z1 * inv * bf2f(wp[lane + 32]));
}

extern "C" void nc_gdp_gated_rmsnorm(
    const void* x, const void* gate, int gate_stride, const void* weight, void* out,
    int T, int n_heads, int head_dim, float eps, void* stream)
{
    int total = T * n_heads;
    int grid = (total + 7) / 8;
    gdp_gated_rmsnorm_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(gate), gate_stride,
        static_cast<const bf16*>(weight), static_cast<bf16*>(out), T, n_heads, head_dim, eps);
}

__global__ void gdp_causal_conv1d_silu_slots_kernel(
    const bf16* __restrict__ qkv_in, int in_row_stride,
    const bf16* __restrict__ conv_w,
    const GdpSlotDesc* __restrict__ descs, int num_slots, int gdp_idx,
    bf16* __restrict__ qkv_out, int conv_dim)
{
    constexpr int TILE_T = 16;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    const GdpSlotDesc d = descs[slot];
    int t0 = blockIdx.z * TILE_T;
    if (t0 >= d.rows) return;
    int t_end = min(t0 + TILE_T, d.rows);
    const bf16* w = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = bf2f(w[0]), w1 = bf2f(w[1]), w2 = bf2f(w[2]), w3 = bf2f(w[3]);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (t0 < 3) {
        const bf16* st = static_cast<const bf16*>(d.conv_state) + static_cast<int64_t>(gdp_idx) * conv_dim * 3 + static_cast<int64_t>(c) * 3;
        s0 = bf2f(st[0]); s1 = bf2f(st[1]); s2 = bf2f(st[2]);
    }
    for (int t = t0; t < t_end; ++t) {
        int row = d.row0 + t;
        float a3 = bf2f(qkv_in[static_cast<int64_t>(row) * in_row_stride + c]);
        float a2, a1, a0;
        if (t >= 3) {
            a2 = bf2f(qkv_in[static_cast<int64_t>(row - 1) * in_row_stride + c]);
            a1 = bf2f(qkv_in[static_cast<int64_t>(row - 2) * in_row_stride + c]);
            a0 = bf2f(qkv_in[static_cast<int64_t>(row - 3) * in_row_stride + c]);
        } else if (t == 0) {
            a0 = s0; a1 = s1; a2 = s2;
        } else if (t == 1) {
            a0 = s1; a1 = s2; a2 = bf2f(qkv_in[static_cast<int64_t>(row - 1) * in_row_stride + c]);
        } else {
            a0 = s2;
            a1 = bf2f(qkv_in[static_cast<int64_t>(row - 2) * in_row_stride + c]);
            a2 = bf2f(qkv_in[static_cast<int64_t>(row - 1) * in_row_stride + c]);
        }
        float y = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, a3 * w3)));
        qkv_out[static_cast<int64_t>(row) * conv_dim + c] = f2bf(siluf(y));
    }
}

__global__ void gdp_conv_state_update_kernel(
    const bf16* __restrict__ qkv_in, int in_row_stride,
    const GdpSlotDesc* __restrict__ descs, int num_slots, int gdp_idx,
    int conv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    const GdpSlotDesc d = descs[slot];
    if (d.rows <= 0) return;
    bf16* st = static_cast<bf16*>(d.conv_state) + static_cast<int64_t>(gdp_idx) * conv_dim * 3 + static_cast<int64_t>(c) * 3;
    float s0 = bf2f(st[0]), s1 = bf2f(st[1]), s2 = bf2f(st[2]);
    int row0 = d.row0;
    int rows = d.rows;
    if (rows >= 3) {
        s0 = bf2f(qkv_in[static_cast<int64_t>(row0 + rows - 3) * in_row_stride + c]);
        s1 = bf2f(qkv_in[static_cast<int64_t>(row0 + rows - 2) * in_row_stride + c]);
        s2 = bf2f(qkv_in[static_cast<int64_t>(row0 + rows - 1) * in_row_stride + c]);
    } else if (rows == 2) {
        s0 = s2;
        s1 = bf2f(qkv_in[static_cast<int64_t>(row0) * in_row_stride + c]);
        s2 = bf2f(qkv_in[static_cast<int64_t>(row0 + 1) * in_row_stride + c]);
    } else {
        s0 = s1;
        s1 = s2;
        s2 = bf2f(qkv_in[static_cast<int64_t>(row0) * in_row_stride + c]);
    }
    st[0] = f2bf(s0); st[1] = f2bf(s1); st[2] = f2bf(s2);
}

extern "C" void nc_gdp_causal_conv1d_silu_slots(
    const void* qkv_in, int in_row_stride, const void* conv_w,
    const void* descs, int num_slots, int gdp_idx, void* qkv_out, int conv_dim, int max_rows, void* stream)
{
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid((conv_dim + 255) / 256, num_slots, (max_rows + 15) / 16);
    gdp_causal_conv1d_silu_slots_kernel<<<grid, 256, 0, st>>>(
        static_cast<const bf16*>(qkv_in), in_row_stride, static_cast<const bf16*>(conv_w),
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx, static_cast<bf16*>(qkv_out), conv_dim);
    dim3 sgrid((conv_dim + 255) / 256, num_slots);
    gdp_conv_state_update_kernel<<<sgrid, 256, 0, st>>>(
        static_cast<const bf16*>(qkv_in), in_row_stride,
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx, conv_dim);
}

__global__ void gdp_householder3_slots_kernel(
    const bf16* __restrict__ qkv_conv,
    const bf16* __restrict__ decay_beta,
    const bf16* __restrict__ A_log,
    const bf16* __restrict__ dt_bias,
    const GdpSlotDesc* __restrict__ descs, int num_slots, int gdp_idx,
    bf16* __restrict__ out, int n_heads, float decay_lower_bound)
{
    constexpr int K_DIM = 128, V_DIM = 64, H_STEPS = 3;
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS = 1e-6f;
    int head = blockIdx.x;
    int v_tile = blockIdx.y;
    int slot = blockIdx.z;
    if (head >= n_heads || slot >= num_slots) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v0 = v_tile * 8 + warp;
    if (v0 >= V_DIM) return;
    int k_base = lane * 4;
    const GdpSlotDesc d = descs[slot];
    if (d.rows <= 0) return;
    const int q_off = 0;
    const int k_off = n_heads * K_DIM;
    const int v_off = n_heads * (K_DIM + H_STEPS * K_DIM);
    const int conv_dim = n_heads * (K_DIM + H_STEPS * K_DIM + H_STEPS * V_DIM);
    const int db_dim = n_heads * (1 + H_STEPS);
    float a_neg_exp = -expf(bf2f(A_log[head]));
    float dt_b = bf2f(dt_bias[head]);
    float* ssm = static_cast<float*>(d.ssm_state) + static_cast<int64_t>(gdp_idx) * n_heads * V_DIM * K_DIM;
    float4* p0 = reinterpret_cast<float4*>(ssm + (static_cast<int64_t>(head) * V_DIM + v0) * K_DIM + k_base);
    float4 st0 = *p0;
    for (int t = 0; t < d.rows; ++t) {
        int row = d.row0 + t;
        const bf16* tok_qkv = qkv_conv + static_cast<int64_t>(row) * conv_dim;
        const bf16* tok_db = decay_beta + static_cast<int64_t>(row) * db_dim;
        float decay_raw = bf2f(tok_db[head]) + dt_b;
        float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
        float g_log = a_neg_exp * sp;
        if (decay_lower_bound > -1e8f) g_log = fmaxf(g_log, decay_lower_bound);
        float g_exp = expf(g_log);
        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            const bf16* kp = tok_qkv + k_off + (head * H_STEPS + r) * K_DIM + k_base;
            float k0 = bf2f(kp[0]), k1 = bf2f(kp[1]), k2 = bf2f(kp[2]), k3 = bf2f(kp[3]);
            float k_ss = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float k_inv = rsqrtf(k_ss + L2_EPS);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
            float beta_r = sigmoidf(bf2f(tok_db[n_heads + head * H_STEPS + r]));
            const bf16* vp = tok_qkv + v_off + (head * H_STEPS + r) * V_DIM;
            float tv0 = bf2f(vp[v0]);
            float pred0 = warp_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
            float d0 = beta_r * (tv0 - pred0);
            st0.x = fmaf(d0, k0, st0.x); st0.y = fmaf(d0, k1, st0.y);
            st0.z = fmaf(d0, k2, st0.z); st0.w = fmaf(d0, k3, st0.w);
        }
        const bf16* qp = tok_qkv + q_off + head * K_DIM + k_base;
        float q0 = bf2f(qp[0]), q1 = bf2f(qp[1]), q2 = bf2f(qp[2]), q3 = bf2f(qp[3]);
        float q_ss = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
        float o0 = warp_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
        if (lane == 0) {
            bf16* o_row = out + static_cast<int64_t>(row) * (n_heads * V_DIM) + head * V_DIM;
            o_row[v0] = f2bf(o0);
        }
    }
    *p0 = st0;
}

extern "C" void nc_gdp_householder3_slots(
    const void* qkv_conv, const void* decay_beta, const void* A_log, const void* dt_bias,
    const void* descs, int num_slots, int gdp_idx, void* out, int n_heads, float decay_lower_bound, void* stream)
{
    dim3 grid(n_heads, 8, num_slots);
    gdp_householder3_slots_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv_conv), static_cast<const bf16*>(decay_beta),
        static_cast<const bf16*>(A_log), static_cast<const bf16*>(dt_bias),
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx, static_cast<bf16*>(out),
        n_heads, decay_lower_bound);
}

__global__ void copy_rows_strided_kernel(
    const bf16* __restrict__ src, int src_stride,
    bf16* __restrict__ dst, int dst_stride,
    int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[static_cast<int64_t>(r) * dst_stride + c] = src[static_cast<int64_t>(r) * src_stride + c];
}

extern "C" void nc_copy_rows_strided(
    const void* src, int src_stride, void* dst, int dst_stride,
    int rows, int cols, void* stream)
{
    int total = rows * cols;
    int grid = (total + 255) / 256;
    copy_rows_strided_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src), src_stride,
        static_cast<bf16*>(dst), dst_stride, rows, cols);
}

__global__ void mtp_concat_norms_kernel(
    const bf16* __restrict__ embed,
    const bf16* __restrict__ hidden,
    const bf16* __restrict__ norm_e,
    const bf16* __restrict__ norm_h,
    bf16* __restrict__ concat,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    const bf16* e = embed + static_cast<int64_t>(t) * D;
    const bf16* h = hidden + static_cast<int64_t>(t) * D;
    float sse = 0.0f, ssh = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ve = bf2f(e[d]);
        float vh = bf2f(h[d]);
        sse += ve * ve;
        ssh += vh * vh;
    }
    float inv_e = rsqrtf(block_sum<256>(sse, smem) / static_cast<float>(D) + eps);
    float inv_h = rsqrtf(block_sum<256>(ssh, smem) / static_cast<float>(D) + eps);
    bf16* dst = concat + static_cast<int64_t>(t) * (2 * D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = f2bf(bf2f(e[d]) * inv_e * bf2f(norm_e[d]));
        dst[D + d] = f2bf(bf2f(h[d]) * inv_h * bf2f(norm_h[d]));
    }
}

extern "C" void nc_mtp_concat_norms(
    const void* embed, const void* hidden, const void* norm_e, const void* norm_h, void* concat,
    int T, int D, float eps, void* stream)
{
    mtp_concat_norms_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(embed), static_cast<const bf16*>(hidden),
        static_cast<const bf16*>(norm_e), static_cast<const bf16*>(norm_h),
        static_cast<bf16*>(concat), T, D, eps);
}

__global__ void add_rmsnorm_kernel(
    const bf16* __restrict__ a, bf16* __restrict__ residual, const bf16* __restrict__ weight,
    bf16* __restrict__ out, int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    const bf16* ap = a + static_cast<int64_t>(t) * D;
    bf16* rp = residual + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf2f(ap[d]) + bf2f(rp[d]);
        bf16 vb = f2bf(v);
        rp[d] = vb;
        float vf = bf2f(vb);
        ss += vf * vf;
    }
    float inv = rsqrtf(block_sum<256>(ss, smem) / static_cast<float>(D) + eps);
    bf16* dst = out + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf2f(rp[d]);
        dst[d] = f2bf(v * inv * bf2f(weight[d]));
    }
}

extern "C" void nc_add_rmsnorm(
    const void* a, void* residual, const void* weight, void* out,
    int T, int D, float eps, void* stream)
{
    add_rmsnorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(a), static_cast<bf16*>(residual), static_cast<const bf16*>(weight),
        static_cast<bf16*>(out), T, D, eps);
}

__global__ void add2_rmsnorm_kernel(
    const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ residual,
    const bf16* __restrict__ weight, bf16* __restrict__ out, int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    const bf16* ap = a + static_cast<int64_t>(t) * D;
    const bf16* bp = b + static_cast<int64_t>(t) * D;
    bf16* rp = residual + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v1 = bf2f(rp[d]) + bf2f(ap[d]);
        float v2 = bf2f(f2bf(v1)) + bf2f(bp[d]);
        bf16 vb = f2bf(v2);
        rp[d] = vb;
        float vf = bf2f(vb);
        ss += vf * vf;
    }
    float inv = rsqrtf(block_sum<256>(ss, smem) / static_cast<float>(D) + eps);
    bf16* dst = out + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf2f(rp[d]);
        dst[d] = f2bf(v * inv * bf2f(weight[d]));
    }
}

extern "C" void nc_add2_rmsnorm(
    const void* a, const void* b, void* residual, const void* weight, void* out,
    int T, int D, float eps, void* stream)
{
    add2_rmsnorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(a), static_cast<const bf16*>(b), static_cast<bf16*>(residual),
        static_cast<const bf16*>(weight), static_cast<bf16*>(out), T, D, eps);
}

__global__ void gather_slot_hidden_kernel(
    void* const* __restrict__ src_ptrs,
    const uint32_t* __restrict__ slot_ids,
    bf16* __restrict__ dst_hidden,
    int n, int D)
{
    int i = blockIdx.x;
    if (i >= n) return;
    const bf16* src = static_cast<const bf16*>(src_ptrs[slot_ids[i]]);
    bf16* dst = dst_hidden + static_cast<int64_t>(i) * D;
    int nvec = D / 8;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (int j = threadIdx.x; j < nvec; j += blockDim.x) dp[j] = sp[j];
}

extern "C" void nc_gather_slot_hidden(
    const void* src_ptrs, const void* slot_ids, void* dst_hidden, int n, int D, void* stream)
{
    gather_slot_hidden_kernel<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<void* const*>(src_ptrs), static_cast<const uint32_t*>(slot_ids),
        static_cast<bf16*>(dst_hidden), n, D);
}

__global__ void gather_hidden_to_slots_kernel(
    const bf16* __restrict__ src_hidden,
    const uint32_t* __restrict__ slot_ids,
    void* const* __restrict__ dst_ptrs,
    int n, int D)
{
    int i = blockIdx.x;
    if (i >= n) return;
    const bf16* src = src_hidden + static_cast<int64_t>(i) * D;
    bf16* dst = static_cast<bf16*>(dst_ptrs[slot_ids[i]]);
    int nvec = D / 8;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (int j = threadIdx.x; j < nvec; j += blockDim.x) dp[j] = sp[j];
}

extern "C" void nc_gather_hidden_to_slots(
    const void* src_hidden, const void* slot_ids, const void* dst_ptrs, int n, int D, void* stream)
{
    gather_hidden_to_slots_kernel<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(src_hidden), static_cast<const uint32_t*>(slot_ids),
        static_cast<void* const*>(dst_ptrs), n, D);
}

__global__ void mtp_update_hidden_kernel(
    const bf16* __restrict__ final_hidden,
    const uint32_t* __restrict__ accepted,
    const uint32_t* __restrict__ slot_ids,
    void* const* __restrict__ dst_ptrs,
    int n, int K, int D)
{
    int i = blockIdx.x;
    if (i >= n) return;
    int row = i * (K + 1) + static_cast<int>(accepted[i]);
    const bf16* src = final_hidden + static_cast<int64_t>(row) * D;
    bf16* dst = static_cast<bf16*>(dst_ptrs[slot_ids[i]]);
    int nvec = D / 8;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (int j = threadIdx.x; j < nvec; j += blockDim.x) dp[j] = sp[j];
}

extern "C" void nc_mtp_update_hidden(
    const void* final_hidden, const void* accepted, const void* slot_ids, const void* dst_ptrs,
    int n, int K, int D, void* stream)
{
    mtp_update_hidden_kernel<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(final_hidden), static_cast<const uint32_t*>(accepted),
        static_cast<const uint32_t*>(slot_ids), static_cast<void* const*>(dst_ptrs), n, K, D);
}

__global__ void mtp_build_verify_kernel(
    const uint32_t* __restrict__ anchor,
    const uint32_t* __restrict__ drafts,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos_offsets,
    void* const* __restrict__ conv_ptrs,
    void* const* __restrict__ ssm_ptrs,
    uint32_t* __restrict__ tokens_flat,
    uint32_t* __restrict__ row_slot,
    uint32_t* __restrict__ row_pos,
    GdpSlotDesc* __restrict__ descs,
    int n, int K)
{
    int i = blockIdx.x;
    if (i >= n) return;
    uint32_t slot = slot_ids[i];
    uint32_t pos = pos_offsets[i];
    if (threadIdx.x == 0) {
        descs[i].row0 = i * (K + 1);
        descs[i].rows = K + 1;
        descs[i].start_pos = static_cast<int>(pos);
        descs[i].pad = 0;
        descs[i].conv_state = conv_ptrs[slot];
        descs[i].ssm_state = ssm_ptrs[slot];
    }
    for (int r = threadIdx.x; r <= K; r += blockDim.x) {
        int row = i * (K + 1) + r;
        tokens_flat[row] = (r == 0) ? anchor[i] : drafts[(r - 1) * n + i];
        row_slot[row] = slot;
        row_pos[row] = pos + static_cast<uint32_t>(r);
    }
}

extern "C" void nc_mtp_build_verify(
    const void* anchor, const void* drafts, const void* slot_ids, const void* pos_offsets,
    const void* conv_ptrs, const void* ssm_ptrs,
    void* tokens_flat, void* row_slot, void* row_pos, void* descs,
    int n, int K, void* stream)
{
    mtp_build_verify_kernel<<<n, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(anchor), static_cast<const uint32_t*>(drafts),
        static_cast<const uint32_t*>(slot_ids), static_cast<const uint32_t*>(pos_offsets),
        static_cast<void* const*>(conv_ptrs), static_cast<void* const*>(ssm_ptrs),
        static_cast<uint32_t*>(tokens_flat), static_cast<uint32_t*>(row_slot),
        static_cast<uint32_t*>(row_pos), static_cast<GdpSlotDesc*>(descs), n, K);
}

__global__ void mtp_build_draft_rows_kernel(
    const uint32_t* __restrict__ anchor,
    const uint32_t* __restrict__ drafts,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos_offsets,
    uint32_t* __restrict__ tokens_out,
    uint32_t* __restrict__ row_slot,
    uint32_t* __restrict__ row_pos,
    int n, int depth)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    tokens_out[i] = (depth == 0) ? anchor[i] : drafts[(depth - 1) * n + i];
    row_slot[i] = slot_ids[i];
    row_pos[i] = pos_offsets[i] - 1u + static_cast<uint32_t>(depth);
}

extern "C" void nc_mtp_build_draft_rows(
    const void* anchor, const void* drafts, const void* slot_ids, const void* pos_offsets,
    void* tokens_out, void* row_slot, void* row_pos, int n, int depth, void* stream)
{
    int grid = (n + 63) / 64;
    mtp_build_draft_rows_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(anchor), static_cast<const uint32_t*>(drafts),
        static_cast<const uint32_t*>(slot_ids), static_cast<const uint32_t*>(pos_offsets),
        static_cast<uint32_t*>(tokens_out), static_cast<uint32_t*>(row_slot),
        static_cast<uint32_t*>(row_pos), n, depth);
}

__global__ void mtp_accept_greedy_kernel(
    const uint32_t* __restrict__ draft_tokens,
    const uint32_t* __restrict__ target_tokens,
    uint32_t* __restrict__ accepted,
    uint32_t* __restrict__ out_accepted_counts,
    uint32_t* __restrict__ out_tokens,
    int n, int K)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t cursor = 0;
    for (int i = 0; i < n; ++i) {
        int acc = 0;
        for (int j = 0; j < K; ++j) {
            if (target_tokens[i * (K + 1) + j] == draft_tokens[j * n + i]) ++acc;
            else break;
        }
        accepted[i] = static_cast<uint32_t>(acc);
        out_accepted_counts[i] = static_cast<uint32_t>(acc + 1);
        for (int j = 0; j < acc; ++j) out_tokens[cursor++] = draft_tokens[j * n + i];
        out_tokens[cursor++] = target_tokens[i * (K + 1) + acc];
    }
}

extern "C" void nc_mtp_accept_greedy(
    const void* draft_tokens, const void* target_tokens,
    void* accepted, void* out_accepted_counts, void* out_tokens,
    int n, int K, void* stream)
{
    mtp_accept_greedy_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(draft_tokens), static_cast<const uint32_t*>(target_tokens),
        static_cast<uint32_t*>(accepted), static_cast<uint32_t*>(out_accepted_counts),
        static_cast<uint32_t*>(out_tokens), n, K);
}

__global__ void copy_state_cond_kernel(
    void* const* __restrict__ snap_conv,
    void* const* __restrict__ conv,
    void* const* __restrict__ snap_ssm,
    void* const* __restrict__ ssm,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ accepted,
    int n, int K, size_t conv_bytes, size_t ssm_bytes)
{
    int i = blockIdx.y;
    if (i >= n) return;
    if (accepted[i] >= static_cast<uint32_t>(K)) return;
    uint32_t slot = slot_ids[i];
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4* sc = reinterpret_cast<uint4*>(snap_conv[slot]);
    uint4* dc = reinterpret_cast<uint4*>(conv[slot]);
    size_t nvec_c = conv_bytes / 16;
    for (size_t j = tid; j < nvec_c; j += stride) dc[j] = sc[j];
    uint4* ss = reinterpret_cast<uint4*>(snap_ssm[slot]);
    uint4* ds = reinterpret_cast<uint4*>(ssm[slot]);
    size_t nvec_s = ssm_bytes / 16;
    for (size_t j = tid; j < nvec_s; j += stride) ds[j] = ss[j];
}

extern "C" void nc_copy_state_cond(
    const void* snap_conv, const void* conv, const void* snap_ssm, const void* ssm,
    const void* slot_ids, const void* accepted,
    int n, int K, int conv_bytes, int ssm_bytes, void* stream)
{
    size_t max_vec = static_cast<size_t>(conv_bytes > ssm_bytes ? conv_bytes : ssm_bytes) / 16;
    int gx = static_cast<int>((max_vec + 255) / 256);
    if (gx < 1) gx = 1;
    dim3 grid(gx, n);
    copy_state_cond_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<void* const*>(snap_conv), static_cast<void* const*>(conv),
        static_cast<void* const*>(snap_ssm), static_cast<void* const*>(ssm),
        static_cast<const uint32_t*>(slot_ids), static_cast<const uint32_t*>(accepted),
        n, K, static_cast<size_t>(conv_bytes), static_cast<size_t>(ssm_bytes));
}

__global__ void build_rollback_descs_kernel(
    const uint32_t* __restrict__ accepted,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos_offsets,
    void* const* __restrict__ conv_ptrs,
    void* const* __restrict__ ssm_ptrs,
    GdpSlotDesc* __restrict__ descs,
    int n, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t slot = slot_ids[i];
    uint32_t acc = accepted[i];
    descs[i].row0 = i * (K + 1);
    descs[i].rows = (acc >= static_cast<uint32_t>(K)) ? 0 : static_cast<int>(acc + 1);
    descs[i].start_pos = static_cast<int>(pos_offsets[i]);
    descs[i].pad = 0;
    descs[i].conv_state = conv_ptrs[slot];
    descs[i].ssm_state = ssm_ptrs[slot];
}

extern "C" void nc_build_rollback_descs(
    const void* accepted, const void* slot_ids, const void* pos_offsets,
    const void* conv_ptrs, const void* ssm_ptrs, void* descs,
    int n, int K, void* stream)
{
    int grid = (n + 63) / 64;
    build_rollback_descs_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(accepted), static_cast<const uint32_t*>(slot_ids),
        static_cast<const uint32_t*>(pos_offsets), static_cast<void* const*>(conv_ptrs),
        static_cast<void* const*>(ssm_ptrs), static_cast<GdpSlotDesc*>(descs), n, K);
}

__global__ void mtp_build_catchup_kernel(
    const uint32_t* __restrict__ drafts_last,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos_offsets,
    uint32_t* __restrict__ tokens_out,
    uint32_t* __restrict__ row_slot,
    uint32_t* __restrict__ row_pos,
    int n, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    tokens_out[i] = drafts_last[i];
    row_slot[i] = slot_ids[i];
    row_pos[i] = pos_offsets[i] + static_cast<uint32_t>(K) - 1u;
}

extern "C" void nc_mtp_build_catchup(
    const void* drafts_last, const void* slot_ids, const void* pos_offsets,
    void* tokens_out, void* row_slot, void* row_pos, int n, int K, void* stream)
{
    int grid = (n + 63) / 64;
    mtp_build_catchup_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(drafts_last), static_cast<const uint32_t*>(slot_ids),
        static_cast<const uint32_t*>(pos_offsets), static_cast<uint32_t*>(tokens_out),
        static_cast<uint32_t*>(row_slot), static_cast<uint32_t*>(row_pos), n, K);
}

__global__ void mtp_gather_catchup_hidden_kernel(
    const bf16* __restrict__ final_hidden,
    bf16* __restrict__ dst_hidden,
    int n, int K, int D)
{
    int i = blockIdx.x;
    if (i >= n) return;
    int row = i * (K + 1) + K - 1;
    const bf16* src = final_hidden + static_cast<int64_t>(row) * D;
    bf16* dst = dst_hidden + static_cast<int64_t>(i) * D;
    int nvec = D / 8;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dp = reinterpret_cast<uint4*>(dst);
    for (int j = threadIdx.x; j < nvec; j += blockDim.x) dp[j] = sp[j];
}

extern "C" void nc_mtp_gather_catchup_hidden(
    const void* final_hidden, void* dst_hidden, int n, int K, int D, void* stream)
{
    mtp_gather_catchup_hidden_kernel<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(final_hidden), static_cast<bf16*>(dst_hidden), n, K, D);
}

static __device__ __forceinline__ size_t sf_offset_norm(int outer, int inner, int inner_pad) {
    size_t tile = static_cast<size_t>(outer / 128) * static_cast<size_t>(inner_pad / 4) + static_cast<size_t>(inner / 4);
    return tile * 512u + static_cast<size_t>(outer % 32) * 16u + static_cast<size_t>((outer % 128) / 32) * 4u + static_cast<size_t>(inner % 4);
}

// Fused wide_write + dual read RMSNorm + optional MXFP8 swizzled quantization of out1.
// If write_bf16_1 == 0, out1 bf16 is not written (only quantized fp8/scales).
__global__ void wide_write_dual_read_rmsnorm_fused_fast_kernel(
    bf16* __restrict__ wide_streams,
    const bf16* __restrict__ update,
    const bf16* __restrict__ extra_update,
    const bf16* __restrict__ write_logit,
    const bf16* __restrict__ retention_logit,
    float max_forget,
    const bf16* __restrict__ read1_logit,
    const bf16* __restrict__ norm1_weight,
    bf16* __restrict__ out1,
    uint8_t* __restrict__ q1_fp8,
    uint8_t* __restrict__ q1_scale,
    int write_bf16_1,
    const bf16* __restrict__ read2_logit,
    const bf16* __restrict__ norm2_weight,
    bf16* __restrict__ out2,
    int write_bf16_2,
    int write_wide,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    __shared__ float s_w[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];
    __shared__ __align__(16) bf16 s_mix1[3072];
    __shared__ __align__(16) bf16 s_mix2[3072];
    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        s_w[s] = sigmoidf(bf2f(write_logit[s])) * 2.0f;
        s_ret[s] = 1.0f - max_forget * sigmoidf(-bf2f(retention_logit[s]));
        s_r1[s] = bf2f(f2bf(sigmoidf(bf2f(read1_logit[s]))));
        if (read2_logit != nullptr) s_r2[s] = bf2f(f2bf(sigmoidf(bf2f(read2_logit[s]))));
    }
    __syncthreads();
    bf16* row = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const bf16* upd = update + static_cast<int64_t>(t) * D;
    const bf16* ext = (extra_update != nullptr) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;
    bool do2 = (read2_logit != nullptr && out2 != nullptr);
    bool doq1 = (q1_fp8 != nullptr);
    float ss1 = 0.0f, ss2 = 0.0f;
    int dvec = D / 8;
    int nbk = D / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    int tid4 = threadIdx.x & 3;
    for (int idx = threadIdx.x; idx < dvec; idx += blockDim.x) {
        int d = idx * 8;
        uint4 uv = *reinterpret_cast<const uint4*>(upd + d);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float uf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(u2[j]);
            uf[2 * j] = f.x;
            uf[2 * j + 1] = f.y;
        }
        if (ext != nullptr) {
            uint4 ev = *reinterpret_cast<const uint4*>(ext + d);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&ev);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(e2[j]);
                uf[2 * j] += f.x;
                uf[2 * j + 1] += f.y;
            }
        }
        float m1[8], m2[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { m1[i] = 0.0f; m2[i] = 0.0f; }
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                bf16* sp = row + static_cast<int64_t>(s) * D + d;
                uint4 xv = *reinterpret_cast<const uint4*>(sp);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                uint4 outv;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    float x0 = fmaf(uf[2 * j], s_w[s], xf.x * s_ret[s]);
                    float x1 = fmaf(uf[2 * j + 1], s_w[s], xf.y * s_ret[s]);
                    __nv_bfloat162 xb = __floats2bfloat162_rn(x0, x1);
                    o2[j] = xb;
                    float2 xbf = __bfloat1622float2(xb);
                    m1[2 * j] = fmaf(s_r1[s], xbf.x, m1[2 * j]);
                    m1[2 * j + 1] = fmaf(s_r1[s], xbf.y, m1[2 * j + 1]);
                    if (do2) {
                        m2[2 * j] = fmaf(s_r2[s], xbf.x, m2[2 * j]);
                        m2[2 * j + 1] = fmaf(s_r2[s], xbf.y, m2[2 * j + 1]);
                    }
                }
                if (write_wide) *reinterpret_cast<uint4*>(sp) = outv;
            }
        }
        uint4 mix1v;
        __nv_bfloat162* mix1_2 = reinterpret_cast<__nv_bfloat162*>(&mix1v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 b = __floats2bfloat162_rn(m1[2 * j], m1[2 * j + 1]);
            mix1_2[j] = b;
            float2 bf = __bfloat1622float2(b);
            ss1 = fmaf(bf.x, bf.x, ss1);
            ss1 = fmaf(bf.y, bf.y, ss1);
        }
        *reinterpret_cast<uint4*>(s_mix1 + d) = mix1v;
        if (do2) {
            uint4 mix2v;
            __nv_bfloat162* mix2_2 = reinterpret_cast<__nv_bfloat162*>(&mix2v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 b = __floats2bfloat162_rn(m2[2 * j], m2[2 * j + 1]);
                mix2_2[j] = b;
                float2 bf = __bfloat1622float2(b);
                ss2 = fmaf(bf.x, bf.x, ss2);
                ss2 = fmaf(bf.y, bf.y, ss2);
            }
            *reinterpret_cast<uint4*>(s_mix2 + d) = mix2v;
        }
    }
    float inv1 = rsqrtf(block_sum<128>(ss1, smem) / static_cast<float>(D) + eps);
    bf16* dst1 = write_bf16_1 ? (out1 + static_cast<int64_t>(t) * D) : nullptr;
    for (int idx = threadIdx.x; idx < dvec; idx += blockDim.x) {
        int d = idx * 8;
        uint4 mv = *reinterpret_cast<const uint4*>(s_mix1 + d);
        uint4 wv = *reinterpret_cast<const uint4*>(norm1_weight + d);
        const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 outv;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mf = __bfloat1622float2(m2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(mf.x * inv1 * wf.x, mf.y * inv1 * wf.y);
        }
        if (write_bf16_1) *reinterpret_cast<uint4*>(dst1 + d) = outv;
        if (doq1) {
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&outv);
            float vals[8];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(q2[j]);
                vals[2 * j] = f.x;
                vals[2 * j + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
            float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
            uint8_t out_bytes[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
                out_bytes[i] = fp8_e4m3_bits(qf);
            }
            int b = idx >> 2;
            int64_t base = static_cast<int64_t>(t) * D + b * 32 + tid4 * 8;
            *reinterpret_cast<uint2*>(q1_fp8 + base) = *reinterpret_cast<const uint2*>(out_bytes);
            if (tid4 == 0) q1_scale[sf_offset_norm(t, b, inner_pad)] = e8m0;
        }
    }
    if (do2) {
        float inv2 = rsqrtf(block_sum<128>(ss2, smem) / static_cast<float>(D) + eps);
        bf16* dst2 = write_bf16_2 ? (out2 + static_cast<int64_t>(t) * D) : nullptr;
        for (int idx = threadIdx.x; idx < dvec; idx += blockDim.x) {
            int d = idx * 8;
            uint4 mv = *reinterpret_cast<const uint4*>(s_mix2 + d);
            uint4 wv = *reinterpret_cast<const uint4*>(norm2_weight + d);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 outv;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 mf = __bfloat1622float2(m2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(mf.x * inv2 * wf.x, mf.y * inv2 * wf.y);
            }
            if (write_bf16_2) *reinterpret_cast<uint4*>(dst2 + d) = outv;
        }
    }
}

extern "C" void nc_wide_write_dual_read_rmsnorm_fused_fast(
    void* wide_streams, const void* update, const void* extra_update,
    const void* write_logit, const void* retention_logit, float max_forget,
    const void* read1_logit, const void* norm1_weight, void* out1,
    void* q1_fp8, void* q1_scale, int write_bf16_1,
    const void* read2_logit, const void* norm2_weight, void* out2, int write_bf16_2,
    int write_wide, int T, int D, int num_streams, float eps, void* stream)
{
    wide_write_dual_read_rmsnorm_fused_fast_kernel<<<T, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<bf16*>(wide_streams), static_cast<const bf16*>(update),
        static_cast<const bf16*>(extra_update), static_cast<const bf16*>(write_logit),
        static_cast<const bf16*>(retention_logit), max_forget,
        static_cast<const bf16*>(read1_logit), static_cast<const bf16*>(norm1_weight),
        static_cast<bf16*>(out1), static_cast<uint8_t*>(q1_fp8), static_cast<uint8_t*>(q1_scale),
        write_bf16_1, static_cast<const bf16*>(read2_logit), static_cast<const bf16*>(norm2_weight),
        static_cast<bf16*>(out2), write_bf16_2, write_wide,
        T, D, num_streams, eps);
}

// Fused two-stage wide_write (mixer update + FFN update) + dual read RMSNorm + optional MXFP8 quantize.
__global__ void wide_write_dual_update_dual_read_rmsnorm_fused_fast_kernel(
    bf16* __restrict__ wide_streams,
    const bf16* __restrict__ update1,
    const bf16* __restrict__ write_logit1,
    const bf16* __restrict__ retention_logit1,
    const bf16* __restrict__ update2,
    const bf16* __restrict__ extra_update2,
    const bf16* __restrict__ write_logit2,
    const bf16* __restrict__ retention_logit2,
    float max_forget,
    const bf16* __restrict__ read1_logit,
    const bf16* __restrict__ norm1_weight,
    bf16* __restrict__ out1,
    uint8_t* __restrict__ q1_fp8,
    uint8_t* __restrict__ q1_scale,
    int write_bf16_1,
    const bf16* __restrict__ read2_logit,
    const bf16* __restrict__ norm2_weight,
    bf16* __restrict__ out2,
    int write_bf16_2,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];
    __shared__ float s_w1[4];
    __shared__ float s_ret1[4];
    __shared__ float s_w2[4];
    __shared__ float s_ret2[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];
    __shared__ __align__(16) bf16 s_mix1[3072];
    __shared__ __align__(16) bf16 s_mix2[3072];
    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        s_w1[s] = sigmoidf(bf2f(write_logit1[s])) * 2.0f;
        s_ret1[s] = 1.0f - max_forget * sigmoidf(-bf2f(retention_logit1[s]));
        s_w2[s] = sigmoidf(bf2f(write_logit2[s])) * 2.0f;
        s_ret2[s] = 1.0f - max_forget * sigmoidf(-bf2f(retention_logit2[s]));
        s_r1[s] = bf2f(f2bf(sigmoidf(bf2f(read1_logit[s]))));
        if (read2_logit != nullptr) s_r2[s] = bf2f(f2bf(sigmoidf(bf2f(read2_logit[s]))));
    }
    __syncthreads();
    bf16* row = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const bf16* upd1 = update1 + static_cast<int64_t>(t) * D;
    const bf16* upd2 = update2 + static_cast<int64_t>(t) * D;
    const bf16* ext2 = (extra_update2 != nullptr) ? (extra_update2 + static_cast<int64_t>(t) * D) : nullptr;
    bool do2 = (read2_logit != nullptr && out2 != nullptr);
    bool doq1 = (q1_fp8 != nullptr);
    float ss1 = 0.0f, ss2 = 0.0f;
    int dvec = D / 8;
    int nbk = D / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    int tid4 = threadIdx.x & 3;
    for (int idx = threadIdx.x; idx < dvec; idx += blockDim.x) {
        int d = idx * 8;
        uint4 uv1 = *reinterpret_cast<const uint4*>(upd1 + d);
        const __nv_bfloat162* u1_2 = reinterpret_cast<const __nv_bfloat162*>(&uv1);
        float u1f[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(u1_2[j]);
            u1f[2 * j] = f.x;
            u1f[2 * j + 1] = f.y;
        }
        uint4 uv2 = *reinterpret_cast<const uint4*>(upd2 + d);
        const __nv_bfloat162* u2_2 = reinterpret_cast<const __nv_bfloat162*>(&uv2);
        float u2f[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(u2_2[j]);
            u2f[2 * j] = f.x;
            u2f[2 * j + 1] = f.y;
        }
        if (ext2 != nullptr) {
            uint4 ev = *reinterpret_cast<const uint4*>(ext2 + d);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&ev);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(e2[j]);
                u2f[2 * j] += f.x;
                u2f[2 * j + 1] += f.y;
            }
        }
        float m1[8], m2[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { m1[i] = 0.0f; m2[i] = 0.0f; }
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                bf16* sp = row + static_cast<int64_t>(s) * D + d;
                uint4 xv = *reinterpret_cast<const uint4*>(sp);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                uint4 outv;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    float x0 = fmaf(u1f[2 * j], s_w1[s], xf.x * s_ret1[s]);
                    float x1 = fmaf(u1f[2 * j + 1], s_w1[s], xf.y * s_ret1[s]);
                    __nv_bfloat162 xb1 = __floats2bfloat162_rn(x0, x1);
                    float2 xbf1 = __bfloat1622float2(xb1);
                    float y0 = fmaf(u2f[2 * j], s_w2[s], xbf1.x * s_ret2[s]);
                    float y1 = fmaf(u2f[2 * j + 1], s_w2[s], xbf1.y * s_ret2[s]);
                    __nv_bfloat162 xb2 = __floats2bfloat162_rn(y0, y1);
                    o2[j] = xb2;
                    float2 xbf2 = __bfloat1622float2(xb2);
                    m1[2 * j] = fmaf(s_r1[s], xbf2.x, m1[2 * j]);
                    m1[2 * j + 1] = fmaf(s_r1[s], xbf2.y, m1[2 * j + 1]);
                    if (do2) {
                        m2[2 * j] = fmaf(s_r2[s], xbf2.x, m2[2 * j]);
                        m2[2 * j + 1] = fmaf(s_r2[s], xbf2.y, m2[2 * j + 1]);
                    }
                }
                *reinterpret_cast<uint4*>(sp) = outv;
            }
        }
        uint4 mix1v;
        __nv_bfloat162* mix1_2 = reinterpret_cast<__nv_bfloat162*>(&mix1v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 b = __floats2bfloat162_rn(m1[2 * j], m1[2 * j + 1]);
            mix1_2[j] = b;
            float2 bf = __bfloat1622float2(b);
            ss1 = fmaf(bf.x, bf.x, ss1);
            ss1 = fmaf(bf.y, bf.y, ss1);
        }
        *reinterpret_cast<uint4*>(s_mix1 + d) = mix1v;
        if (do2) {
            uint4 mix2v;
            __nv_bfloat162* mix2_2 = reinterpret_cast<__nv_bfloat162*>(&mix2v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 b = __floats2bfloat162_rn(m2[2 * j], m2[2 * j + 1]);
                mix2_2[j] = b;
                float2 bf = __bfloat1622float2(b);
                ss2 = fmaf(bf.x, bf.x, ss2);
                ss2 = fmaf(bf.y, bf.y, ss2);
            }
            *reinterpret_cast<uint4*>(s_mix2 + d) = mix2v;
        }
    }
    float inv1 = rsqrtf(block_sum<128>(ss1, smem) / static_cast<float>(D) + eps);
    bf16* dst1 = write_bf16_1 ? (out1 + static_cast<int64_t>(t) * D) : nullptr;
    for (int idx = threadIdx.x; idx < dvec; idx += blockDim.x) {
        int d = idx * 8;
        uint4 mv = *reinterpret_cast<const uint4*>(s_mix1 + d);
        uint4 wv = *reinterpret_cast<const uint4*>(norm1_weight + d);
        const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 outv;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mf = __bfloat1622float2(m2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(mf.x * inv1 * wf.x, mf.y * inv1 * wf.y);
        }
        if (write_bf16_1) *reinterpret_cast<uint4*>(dst1 + d) = outv;
        if (doq1) {
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&outv);
            float vals[8];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(q2[j]);
                vals[2 * j] = f.x;
                vals[2 * j + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
            float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
            uint8_t out_bytes[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
                out_bytes[i] = fp8_e4m3_bits(qf);
            }
            int b = idx >> 2;
            int64_t base = static_cast<int64_t>(t) * D + b * 32 + tid4 * 8;
            *reinterpret_cast<uint2*>(q1_fp8 + base) = *reinterpret_cast<const uint2*>(out_bytes);
            if (tid4 == 0) q1_scale[sf_offset_norm(t, b, inner_pad)] = e8m0;
        }
    }
    if (do2) {
        float inv2 = rsqrtf(block_sum<128>(ss2, smem) / static_cast<float>(D) + eps);
        bf16* dst2 = write_bf16_2 ? (out2 + static_cast<int64_t>(t) * D) : nullptr;
        for (int idx = threadIdx.x; idx < dvec; idx += blockDim.x) {
            int d = idx * 8;
            uint4 mv = *reinterpret_cast<const uint4*>(s_mix2 + d);
            uint4 wv = *reinterpret_cast<const uint4*>(norm2_weight + d);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 outv;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 mf = __bfloat1622float2(m2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(mf.x * inv2 * wf.x, mf.y * inv2 * wf.y);
            }
            if (write_bf16_2) *reinterpret_cast<uint4*>(dst2 + d) = outv;
        }
    }
}

extern "C" void nc_wide_write_dual_update_dual_read_rmsnorm_fused_fast(
    void* wide_streams,
    const void* update1, const void* write_logit1, const void* retention_logit1,
    const void* update2, const void* extra_update2, const void* write_logit2, const void* retention_logit2,
    float max_forget,
    const void* read1_logit, const void* norm1_weight, void* out1,
    void* q1_fp8, void* q1_scale, int write_bf16_1,
    const void* read2_logit, const void* norm2_weight, void* out2, int write_bf16_2,
    int T, int D, int num_streams, float eps, void* stream)
{
    wide_write_dual_update_dual_read_rmsnorm_fused_fast_kernel<<<T, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<bf16*>(wide_streams),
        static_cast<const bf16*>(update1), static_cast<const bf16*>(write_logit1), static_cast<const bf16*>(retention_logit1),
        static_cast<const bf16*>(update2), static_cast<const bf16*>(extra_update2), static_cast<const bf16*>(write_logit2), static_cast<const bf16*>(retention_logit2),
        max_forget,
        static_cast<const bf16*>(read1_logit), static_cast<const bf16*>(norm1_weight),
        static_cast<bf16*>(out1), static_cast<uint8_t*>(q1_fp8), static_cast<uint8_t*>(q1_scale),
        write_bf16_1, static_cast<const bf16*>(read2_logit), static_cast<const bf16*>(norm2_weight),
        static_cast<bf16*>(out2), write_bf16_2,
        T, D, num_streams, eps);
}


// Fused GDP gated RMSNorm + MXFP8 swizzled quantization (skips bf16 output write).
// Preserves the exact norm reduction order of gdp_gated_rmsnorm_kernel.
__global__ void gdp_gated_rmsnorm_quantize_fast_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ gate, int gate_stride,
    const bf16* __restrict__ weight, uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_ue8m0,
    int T, int n_heads, int head_dim, float eps)
{
    __shared__ __align__(16) bf16 s_out[8][64];
    int total = T * n_heads;
    int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (warp_global >= total) return;
    int t = warp_global / n_heads;
    int h = warp_global % n_heads;
    const bf16* xp = x + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;
    const bf16* gp = gate + static_cast<int64_t>(t) * gate_stride + h * head_dim;
    const bf16* wp = weight + h * head_dim;
    float z0 = 0.0f, z1 = 0.0f;
    if (lane < head_dim) z0 = bf2f(xp[lane]) * siluf(bf2f(gp[lane]));
    if (lane + 32 < head_dim) z1 = bf2f(xp[lane + 32]) * siluf(bf2f(gp[lane + 32]));
    float ss = warp_sum(z0 * z0 + z1 * z1);
    float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    if (lane < head_dim) s_out[warp][lane] = f2bf(z0 * inv * bf2f(wp[lane]));
    if (lane + 32 < head_dim) s_out[warp][lane + 32] = f2bf(z1 * inv * bf2f(wp[lane + 32]));
    __syncwarp();
    float vals[8];
    float amax = 0.0f;
    if (lane < 8) {
        uint4 v = *reinterpret_cast<const uint4*>(&s_out[warp][lane * 8]);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(v2[j]);
            vals[2 * j] = f.x;
            vals[2 * j + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (lane < 8) {
        uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        uint8_t out_bytes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
            out_bytes[i] = fp8_e4m3_bits(qf);
        }
        int K = n_heads * head_dim;
        int nbk = K / 32;
        int inner_pad = ((nbk + 3) / 4) * 4;
        int b = h * 2 + (lane >> 2);
        int64_t base = static_cast<int64_t>(t) * K + b * 32 + (lane & 3) * 8;
        *reinterpret_cast<uint2*>(dst_fp8 + base) = *reinterpret_cast<const uint2*>(out_bytes);
        if ((lane & 3) == 0) dst_ue8m0[sf_offset_norm(t, b, inner_pad)] = e8m0;
    }
}

extern "C" void nc_gdp_gated_rmsnorm_quantize_fast(
    const void* x, const void* gate, int gate_stride, const void* weight,
    void* dst_fp8, void* dst_ue8m0, int T, int n_heads, int head_dim, float eps, void* stream)
{
    int total = T * n_heads;
    int grid = (total + 7) / 8;
    gdp_gated_rmsnorm_quantize_fast_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(gate), gate_stride,
        static_cast<const bf16*>(weight), static_cast<uint8_t*>(dst_fp8),
        static_cast<uint8_t*>(dst_ue8m0), T, n_heads, head_dim, eps);
}


// Fused LayerNorm + MXFP8 swizzled quantization (skips bf16 output write).
// Preserves the exact 256-thread reduction order of layernorm_kernel.
__global__ void layernorm_quantize_fast_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ weight, const bf16* __restrict__ bias,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_ue8m0,
    int T, int D, int in_stride, float eps)
{
    __shared__ float smem[8];
    __shared__ __align__(16) bf16 s_out[3072];
    int t = blockIdx.x;
    if (t >= T) return;
    const bf16* xr = x + static_cast<int64_t>(t) * in_stride;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += bf2f(xr[d]);
    float mean = block_sum<256>(sum, smem) / static_cast<float>(D);
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = bf2f(xr[d]) - mean;
        var += diff * diff;
    }
    float inv = rsqrtf(block_sum<256>(var, smem) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm = (bf2f(xr[d]) - mean) * inv;
        float w = bf2f(weight[d]);
        float b = (bias != nullptr) ? bf2f(bias[d]) : 0.0f;
        s_out[d] = f2bf(norm * w + b);
    }
    __syncthreads();
    int nbk = D / 32;
    int inner_pad = ((nbk + 3) / 4) * 4;
    if (threadIdx.x < nbk) {
        int b = threadIdx.x;
        const bf16* src = s_out + b * 32;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            uint4 v = *reinterpret_cast<const uint4*>(src + i);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(v2[j]);
                vals[i + 2 * j] = f.x;
                vals[i + 2 * j + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        uint8_t out_bytes[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float qf = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
            out_bytes[i] = fp8_e4m3_bits(qf);
        }
        uint8_t* dst = dst_fp8 + static_cast<int64_t>(t) * D + b * 32;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out_bytes);
        *reinterpret_cast<uint4*>(dst + 16) = *reinterpret_cast<const uint4*>(out_bytes + 16);
        dst_ue8m0[sf_offset_norm(t, b, inner_pad)] = e8m0;
    }
}

extern "C" void nc_layernorm_quantize_fast(
    const void* x, const void* weight, const void* bias,
    void* dst_fp8, void* dst_ue8m0, int T, int D, int in_stride, float eps, void* stream)
{
    layernorm_quantize_fast_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(weight), static_cast<const bf16*>(bias),
        static_cast<uint8_t*>(dst_fp8), static_cast<uint8_t*>(dst_ue8m0), T, D, in_stride, eps);
}

