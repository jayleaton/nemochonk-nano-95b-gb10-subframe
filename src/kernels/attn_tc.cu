#include "common.cuh"

static __device__ __forceinline__ float inv_from_e8(uint8_t e8) {
    uint32_t e = e8;
    uint32_t bits = (e == 0u) ? 0u : ((254u - e) << 23);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ void mma_mxf8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint8_t sfa, uint8_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"((uint32_t)sfa), "n"((uint16_t)0), "n"((uint16_t)0),
          "r"((uint32_t)sfb), "n"((uint16_t)0), "n"((uint16_t)0));
}

static __device__ __forceinline__ uint32_t float_to_ordered(float f){
  uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
static __device__ __forceinline__ float ordered_to_float(uint32_t k){
  uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return __uint_as_float(b);
}
static __device__ __forceinline__ uint32_t redux_max_u32(uint32_t v, uint32_t mask){
  uint32_t r;
  asm volatile("redux.sync.max.u32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(mask));
  return r;
}
static __device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
static __device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }

static __device__ __forceinline__ size_t sf_offset_attn(int outer, int inner, int inner_pad) {
    size_t tile = static_cast<size_t>(outer / 128) * static_cast<size_t>(inner_pad / 4) + static_cast<size_t>(inner / 4);
    return tile * 512u + static_cast<size_t>(outer % 32) * 16u + static_cast<size_t>((outer % 128) / 32) * 4u + static_cast<size_t>(inner % 4);
}
static __device__ __forceinline__ int swz_block(int kb, int lane) {
    return kb * 32 + ((lane + kb) & 31);
}
static __device__ __forceinline__ int swz_offset(int head, int k) {
    int kb = k >> 5;
    int kl = k & 31;
    int tid4 = (kl & 15) >> 2;
    int kh = kl >> 4;
    int row_hi = head >> 3;
    int groupID = head & 7;
    int lane = groupID * 4 + tid4;
    int chunk = row_hi + 2 * kh;
    return swz_block(kb, lane) * 16 + chunk * 4 + (kl & 3);
}

template <bool QUANT>
__global__ void sparse_mqa_tc_kernel(
    const bf16* __restrict__ qkv, uint8_t* const* __restrict__ slot_kv_base,
    const int32_t* __restrict__ topk_indices, bf16* __restrict__ out,
    uint8_t* __restrict__ dst_fp8, uint8_t* __restrict__ dst_scale,
    const int* __restrict__ row_pos, const int* __restrict__ row_slot,
    int T, int max_seq_len, int layer, int num_layers, int n_heads, int topk)
{
    __shared__ __align__(16) uint8_t sQ[4096];
    __shared__ __align__(16) uint8_t sK[64][272];
    __shared__ float sScores[16][64];
    __shared__ __align__(16) uint8_t sP0[1024];
    __shared__ __align__(16) uint8_t sP1[1024];
    __shared__ uint8_t sQScale[16][2];
    __shared__ uint8_t sKScale[64][2];
    __shared__ float sVScale[64][2];
    __shared__ uint8_t sP0Scale[16][2];
    __shared__ uint8_t sP1Scale[16][2];
    __shared__ float sM[16];
    __shared__ float sL[16];
    __shared__ float sAlpha[16];

    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid4 = lane & 3;
    int max_valid_pos = row_pos[t];
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;
    int slot = row_slot[t];
    const uint8_t* slot_base = slot_kv_base[slot];

    if (tid < 128) {
        int half_id = tid >> 2;
        int lane4 = tid & 3;
        int head = half_id >> 1;
        int half = half_id & 1;
        float vals[32];
        float amax = 0.0f;
        const bf16* qbase = qkv + (size_t)t * 4608 + head * 256 + half * 128 + lane4 * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = bf2f(qbase[i]);
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint8_t e8 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv = inv_from_e8(e8);
        int kb = half * 4 + lane4;
        int groupID_q = head & 7;
        int row_hi_q = head >> 3;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int tid4 = g & 3;
            int kh = g >> 2;
            int lane_q = groupID_q * 4 + tid4;
            int block = kb * 32 + ((lane_q + kb) & 31);
            int off = block * 16 + (row_hi_q + 2 * kh) * 4;
            uint32_t packed = (uint32_t)fp8_e4m3_bits(vals[g * 4 + 0] * inv)
                            | ((uint32_t)fp8_e4m3_bits(vals[g * 4 + 1] * inv) << 8)
                            | ((uint32_t)fp8_e4m3_bits(vals[g * 4 + 2] * inv) << 16)
                            | ((uint32_t)fp8_e4m3_bits(vals[g * 4 + 3] * inv) << 24);
            *reinterpret_cast<uint32_t*>(&sQ[off]) = packed;
        }
        if (lane4 == 0) sQScale[head][half] = e8;
    }
    if (tid < 16) { sM[tid] = -FLT_MAX; sL[tid] = 0.0f; sAlpha[tid] = 0.0f; }
    float acc_pv[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) acc_pv[j][i] = 0.0f;
    __syncthreads();

    for (int tile_start = 0; tile_start < eff_topk; tile_start += 64) {
        int nkeys = min(64, eff_topk - tile_start);
        int kk = tid >> 2;
        int chunk = tid & 3;
        if (kk < nkeys) {
            int ki = tile_start + kk;
            int pos = (max_valid_pos < topk) ? ki : topk_indices[(size_t)t * topk + ki];
            const uint8_t* row = slot_base + ((size_t)layer * max_seq_len + pos) * 528;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                cp_async16(sK[kk] + chunk * 64 + q * 16, row + chunk * 64 + q * 16);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                *reinterpret_cast<uint4*>(sK[kk] + chunk * 64 + q * 16) = make_uint4(0, 0, 0, 0);
            }
        }
        if (kk < nkeys) {
            int ki = tile_start + kk;
            int pos = (max_valid_pos < topk) ? ki : topk_indices[(size_t)t * topk + ki];
            const uint8_t* row = slot_base + ((size_t)layer * max_seq_len + pos) * 528;
            const uint8_t* sc = row + 512;
            if (chunk < 2) {
                sKScale[kk][chunk] = sc[chunk];
            } else {
                uint8_t e8 = sc[chunk];
                sVScale[kk][chunk - 2] = (e8 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e8) << 23);
            }
        } else {
            if (chunk < 2) sKScale[kk][chunk] = 0; else sVScale[kk][chunk - 2] = 0.0f;
        }
        cp_commit();
        cp_wait0();
        __syncthreads();

        {
            float acc_qk[4] = {0, 0, 0, 0};
            int key_col = warp * 8 + groupID;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                uint32_t a[4];
                int blk = kb * 32 + ((lane + kb) & 31);
                uint4 av = *reinterpret_cast<const uint4*>(sQ + blk * 16);
                a[0] = av.x; a[1] = av.y; a[2] = av.z; a[3] = av.w;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sK[key_col][kb * 32 + tid4 * 4]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sK[key_col][kb * 32 + tid4 * 4 + 16]);
                int half = kb >> 2;
                uint8_t sfa = ((lane & 3) < 2) ? sQScale[groupID + 8 * (lane & 1)][half] : 0;
                uint8_t sfb = ((lane & 3) == 0) ? sKScale[key_col][half] : 0;
                mma_mxf8(acc_qk, a, b, sfa, sfb);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int head = (i < 2) ? groupID : groupID + 8;
                int key = warp * 8 + tid4 * 2 + (i & 1);
                sScores[head][key] = acc_qk[i];
            }
        }
        __syncthreads();

        if (kk < nkeys) {
            int ki = tile_start + kk;
            int pos = (max_valid_pos < topk) ? ki : topk_indices[(size_t)t * topk + ki];
            const uint8_t* row = slot_base + ((size_t)layer * max_seq_len + pos) * 528;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                cp_async16(sK[kk] + chunk * 64 + q * 16, row + 256 + chunk * 64 + q * 16);
            }
        }
        cp_commit();

        int k0 = lane;
        int k1 = lane + 32;
        float vs00 = (k0 < nkeys) ? sVScale[k0][0] : 0.0f;
        float vs01 = (k0 < nkeys) ? sVScale[k0][1] : 0.0f;
        float vs10 = (k1 < nkeys) ? sVScale[k1][0] : 0.0f;
        float vs11 = (k1 < nkeys) ? sVScale[k1][1] : 0.0f;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int h = warp * 2 + hh;
            float score0 = (k0 < nkeys) ? sScores[h][k0] * 0.0625f : -FLT_MAX;
            float score1 = (k1 < nkeys) ? sScores[h][k1] * 0.0625f : -FLT_MAX;
            float local_max = fmaxf(score0, score1);
            // Why: raw IEEE bits do not order negative floats under an unsigned max.
            uint32_t skey = float_to_ordered(local_max);
            float tile_max = ordered_to_float(redux_max_u32(skey, 0xFFFFFFFFu));
            float m_old = sM[h];
            float m_new = fmaxf(m_old, tile_max);
            float alpha = (m_old == -FLT_MAX) ? 0.0f : ((m_new == m_old) ? 1.0f : expf(m_old - m_new));
            float p0 = (k0 < nkeys) ? expf(score0 - m_new) : 0.0f;
            float p1 = (k1 < nkeys) ? expf(score1 - m_new) : 0.0f;
            float tile_sum = warp_sum(p0 + p1);
            float l_new = sL[h] * alpha + tile_sum;
            if (lane == 0) { sM[h] = m_new; sL[h] = l_new; sAlpha[h] = alpha; }
            float p00 = p0 * vs00;
            float p01 = p0 * vs01;
            float p10 = p1 * vs10;
            float p11 = p1 * vs11;
            float max_p0_b0 = __uint_as_float(redux_max_u32(__float_as_uint(p00), 0xFFFFFFFFu));
            float max_p0_b1 = __uint_as_float(redux_max_u32(__float_as_uint(p10), 0xFFFFFFFFu));
            float max_p1_b0 = __uint_as_float(redux_max_u32(__float_as_uint(p01), 0xFFFFFFFFu));
            float max_p1_b1 = __uint_as_float(redux_max_u32(__float_as_uint(p11), 0xFFFFFFFFu));
            uint8_t e8_00 = float_to_ue8m0_ceil(max_p0_b0 * (1.0f / 448.0f));
            uint8_t e8_01 = float_to_ue8m0_ceil(max_p0_b1 * (1.0f / 448.0f));
            uint8_t e8_10 = float_to_ue8m0_ceil(max_p1_b0 * (1.0f / 448.0f));
            uint8_t e8_11 = float_to_ue8m0_ceil(max_p1_b1 * (1.0f / 448.0f));
            float inv00 = inv_from_e8(e8_00);
            float inv01 = inv_from_e8(e8_01);
            float inv10 = inv_from_e8(e8_10);
            float inv11 = inv_from_e8(e8_11);
            sP0[swz_offset(h, k0)] = fp8_e4m3_bits(p00 * inv00);
            sP0[swz_offset(h, k1)] = fp8_e4m3_bits(p10 * inv01);
            sP1[swz_offset(h, k0)] = fp8_e4m3_bits(p01 * inv10);
            sP1[swz_offset(h, k1)] = fp8_e4m3_bits(p11 * inv11);
            if (lane == 0) {
                *reinterpret_cast<uint16_t*>(&sP0Scale[h][0]) = (uint16_t)e8_00 | ((uint16_t)e8_01 << 8);
                *reinterpret_cast<uint16_t*>(&sP1Scale[h][0]) = (uint16_t)e8_10 | ((uint16_t)e8_11 << 8);
            }
        }
        cp_wait0();
        __syncthreads();

        {
            uint8_t* sP = (warp < 4) ? sP0 : sP1;
            uint8_t* sPScale = (warp < 4) ? &sP0Scale[0][0] : &sP1Scale[0][0];
            int dim_base_warp = warp * 32;
            float alpha0 = sAlpha[groupID];
            float alpha1 = sAlpha[groupID + 8];
            uint32_t a4[2][4];
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int blk = kb * 32 + ((lane + kb) & 31);
                uint4 av = *reinterpret_cast<const uint4*>(sP + blk * 16);
                a4[kb][0] = av.x; a4[kb][1] = av.y; a4[kb][2] = av.z; a4[kb][3] = av.w;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_pv[j][0] *= alpha0; acc_pv[j][1] *= alpha0;
                acc_pv[j][2] *= alpha1; acc_pv[j][3] *= alpha1;
                int dim_col = dim_base_warp + j * 8 + groupID;
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint32_t a[4] = {a4[kb][0], a4[kb][1], a4[kb][2], a4[kb][3]};
                    const uint8_t* vb = &sK[kb * 32 + tid4 * 4][dim_col];
                    uint32_t b0 = (uint32_t)vb[0] | ((uint32_t)vb[272] << 8) | ((uint32_t)vb[544] << 16) | ((uint32_t)vb[816] << 24);
                    uint32_t b1 = (uint32_t)vb[4352] | ((uint32_t)vb[4624] << 8) | ((uint32_t)vb[4896] << 16) | ((uint32_t)vb[5168] << 24);
                    uint32_t b[2] = {b0, b1};
                    uint8_t sfa = ((lane & 3) < 2) ? sPScale[(groupID + 8 * (lane & 1)) * 2 + kb] : 0;
                    uint8_t sfb = ((lane & 3) == 0) ? 127 : 0;
                    mma_mxf8(acc_pv[j], a, b, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

    int dim_base_warp = warp * 32;
    if constexpr (QUANT) {
        bf16* sOut = reinterpret_cast<bf16*>(&sK[0][0]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int head = (i < 2) ? groupID : groupID + 8;
                int dim = dim_base_warp + j * 8 + tid4 * 2 + (i & 1);
                float val = acc_pv[j][i] / sL[head];
                sOut[head * 256 + dim] = f2bf(val);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const bf16* src = sOut + tid * 32;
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
                out_bytes[i] = fp8_e4m3_bits(vals[i] * inv_scale);
            }
            uint8_t* dst = dst_fp8 + (size_t)t * 4096 + tid * 32;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out_bytes);
            *reinterpret_cast<uint4*>(dst + 16) = *reinterpret_cast<const uint4*>(out_bytes + 16);
            dst_scale[sf_offset_attn(t, tid, 128)] = e8m0;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int head = (i < 2) ? groupID : groupID + 8;
                int dim = dim_base_warp + j * 8 + tid4 * 2 + (i & 1);
                float val = acc_pv[j][i] / sL[head];
                out[(size_t)t * 4096 + head * 256 + dim] = f2bf(val);
            }
        }
    }
}

extern "C" void nc_sparse_mqa_tc(
    const void* qkv, const void* slot_kv_base, const void* topk_indices,
    void* out, const void* row_pos, const void* row_slot,
    int T, int max_seq_len, int layer, int num_layers, int n_heads, int topk, void* stream)
{
    sparse_mqa_tc_kernel<false><<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv),
        static_cast<uint8_t* const*>(const_cast<void*>(slot_kv_base)),
        static_cast<const int32_t*>(topk_indices),
        static_cast<bf16*>(out), nullptr, nullptr,
        static_cast<const int*>(row_pos),
        static_cast<const int*>(row_slot),
        T, max_seq_len, layer, num_layers, n_heads, topk);
}

extern "C" void nc_sparse_mqa_tc_quant(
    const void* qkv, const void* slot_kv_base, const void* topk_indices,
    void* dst_fp8, void* dst_scale, const void* row_pos, const void* row_slot,
    int T, int max_seq_len, int layer, int num_layers, int n_heads, int topk, void* stream)
{
    sparse_mqa_tc_kernel<true><<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(qkv),
        static_cast<uint8_t* const*>(const_cast<void*>(slot_kv_base)),
        static_cast<const int32_t*>(topk_indices),
        nullptr, static_cast<uint8_t*>(dst_fp8), static_cast<uint8_t*>(dst_scale),
        static_cast<const int*>(row_pos),
        static_cast<const int*>(row_slot),
        T, max_seq_len, layer, num_layers, n_heads, topk);
}
