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
    __shared__ float smem[8];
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
    float inv1 = rsqrtf(block_sum<256>(ss1, smem) / static_cast<float>(D) + eps);
    bf16* dst1 = out1 + static_cast<int64_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst1[d] = f2bf(bf2f(s_mix1[d]) * inv1 * bf2f(norm1_weight[d]));
    }
    if (do2) {
        float inv2 = rsqrtf(block_sum<256>(ss2, smem) / static_cast<float>(D) + eps);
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
    wide_write_dual_read_rmsnorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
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
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const bf16* w = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = bf2f(w[0]), w1 = bf2f(w[1]), w2 = bf2f(w[2]), w3 = bf2f(w[3]);
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    const GdpSlotDesc d = descs[slot];
    bf16* st = static_cast<bf16*>(d.conv_state) + static_cast<int64_t>(gdp_idx) * conv_dim * 3 + static_cast<int64_t>(c) * 3;
    float s0 = bf2f(st[0]), s1 = bf2f(st[1]), s2 = bf2f(st[2]);
    for (int t = 0; t < d.rows; ++t) {
        float x = bf2f(qkv_in[static_cast<int64_t>(d.row0 + t) * in_row_stride + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[static_cast<int64_t>(d.row0 + t) * conv_dim + c] = f2bf(siluf(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = f2bf(s0); st[1] = f2bf(s1); st[2] = f2bf(s2);
}

extern "C" void nc_gdp_causal_conv1d_silu_slots(
    const void* qkv_in, int in_row_stride, const void* conv_w,
    const void* descs, int num_slots, int gdp_idx, void* qkv_out, int conv_dim, void* stream)
{
    dim3 grid((conv_dim + 255) / 256, num_slots);
    gdp_causal_conv1d_silu_slots_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv_in), in_row_stride, static_cast<const bf16*>(conv_w),
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx, static_cast<bf16*>(qkv_out), conv_dim);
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
    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;
    const GdpSlotDesc d = descs[slot];
    const int q_off = 0;
    const int k_off = n_heads * K_DIM;
    const int v_off = n_heads * (K_DIM + H_STEPS * K_DIM);
    const int conv_dim = n_heads * (K_DIM + H_STEPS * K_DIM + H_STEPS * V_DIM);
    const int db_dim = n_heads * (1 + H_STEPS);
    float a_neg_exp = -expf(bf2f(A_log[head]));
    float dt_b = bf2f(dt_bias[head]);
    float* ssm = static_cast<float*>(d.ssm_state) + static_cast<int64_t>(gdp_idx) * n_heads * V_DIM * K_DIM;
    float4* p0 = reinterpret_cast<float4*>(ssm + (static_cast<int64_t>(head) * V_DIM + v0) * K_DIM + k_base);
    float4* p1 = reinterpret_cast<float4*>(ssm + (static_cast<int64_t>(head) * V_DIM + v1) * K_DIM + k_base);
    float4 st0 = *p0;
    float4 st1 = *p1;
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
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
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
            float tv1 = bf2f(vp[v1]);
            float pred0 = warp_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
            float pred1 = warp_sum(fmaf(st1.x, k0, fmaf(st1.y, k1, fmaf(st1.z, k2, st1.w * k3))));
            float d0 = beta_r * (tv0 - pred0);
            float d1 = beta_r * (tv1 - pred1);
            st0.x = fmaf(d0, k0, st0.x); st0.y = fmaf(d0, k1, st0.y);
            st0.z = fmaf(d0, k2, st0.z); st0.w = fmaf(d0, k3, st0.w);
            st1.x = fmaf(d1, k0, st1.x); st1.y = fmaf(d1, k1, st1.y);
            st1.z = fmaf(d1, k2, st1.z); st1.w = fmaf(d1, k3, st1.w);
        }
        const bf16* qp = tok_qkv + q_off + head * K_DIM + k_base;
        float q0 = bf2f(qp[0]), q1 = bf2f(qp[1]), q2 = bf2f(qp[2]), q3 = bf2f(qp[3]);
        float q_ss = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;
        float o0 = warp_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
        float o1 = warp_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));
        if (lane == 0) {
            bf16* o_row = out + static_cast<int64_t>(row) * (n_heads * V_DIM) + head * V_DIM;
            o_row[v0] = f2bf(o0);
            o_row[v1] = f2bf(o1);
        }
    }
    *p0 = st0;
    *p1 = st1;
}

extern "C" void nc_gdp_householder3_slots(
    const void* qkv_conv, const void* decay_beta, const void* A_log, const void* dt_bias,
    const void* descs, int num_slots, int gdp_idx, void* out, int n_heads, float decay_lower_bound, void* stream)
{
    dim3 grid(n_heads, 4, num_slots);
    gdp_householder3_slots_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv_conv), static_cast<const bf16*>(decay_beta),
        static_cast<const bf16*>(A_log), static_cast<const bf16*>(dt_bias),
        static_cast<const GdpSlotDesc*>(descs), num_slots, gdp_idx, static_cast<bf16*>(out),
        n_heads, decay_lower_bound);
}
