const std = @import("std");

pub const DIM: u32 = 3072;
pub const N_BLOCKS: u32 = 40;
pub const N_SUBLAYERS: u32 = 72;
pub const VOCAB_SIZE: u32 = 262144;
pub const MAX_POSITION_EMBEDDINGS: u32 = 1048576;
pub const NORM_EPS: f32 = 1e-5;
pub const CLAMP_SCALE: f32 = 16.0;
pub const NUM_RESIDUAL_STREAMS: u32 = 3;
pub const WIDE_MAX_FORGET: f32 = 0.1;

pub const N_GDP: u32 = 32;
pub const N_SMQA: u32 = 8;
pub const N_MOE: u32 = 28;
pub const N_DENSE: u32 = 4;

pub const GDP_HEADS: u32 = 24;
pub const GDP_QK_HEAD_DIM: u32 = 128;
pub const GDP_V_HEAD_DIM: u32 = 64;
pub const GDP_H_STEPS: u32 = 3;
pub const GDP_CONV_KERNEL: u32 = 4;
pub const GDP_Q_DIM: u32 = GDP_HEADS * GDP_QK_HEAD_DIM; // 3072
pub const GDP_K_DIM: u32 = GDP_HEADS * GDP_H_STEPS * GDP_QK_HEAD_DIM; // 9216
pub const GDP_V_DIM: u32 = GDP_HEADS * GDP_H_STEPS * GDP_V_HEAD_DIM; // 4608
pub const GDP_CONV_DIM: u32 = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM; // 16896
pub const GDP_OUT_DIM: u32 = GDP_HEADS * GDP_V_HEAD_DIM; // 1536
pub const GDP_QKVG_DIM: u32 = GDP_CONV_DIM + GDP_OUT_DIM; // 18432
pub const GDP_DB_DIM: u32 = GDP_HEADS * (1 + GDP_H_STEPS); // 96
pub const GDP_DECAY_LOWER_BOUND: f32 = -1e9;

pub const SMQA_HEADS: u32 = 16;
pub const SMQA_KV_HEADS: u32 = 1;
pub const SMQA_HEAD_DIM: u32 = 256;
pub const SMQA_Q_DIM: u32 = SMQA_HEADS * SMQA_HEAD_DIM; // 4096
pub const SMQA_KV_DIM: u32 = SMQA_KV_HEADS * SMQA_HEAD_DIM; // 256
pub const SMQA_QKV_DIM: u32 = SMQA_Q_DIM + 2 * SMQA_KV_DIM; // 4608
pub const DSA_HEADS: u32 = 4;
pub const DSA_HEAD_DIM: u32 = 128;
pub const DSA_Q_DIM: u32 = DSA_HEADS * DSA_HEAD_DIM; // 512
pub const DSA_KW_DIM: u32 = DSA_HEAD_DIM + DSA_HEADS; // 132
pub const DSA_TOPK: u32 = 2048;
pub const DSA_NORM_EPS: f32 = 1e-6;

pub const MOE_EXPERTS: u32 = 512;
pub const MOE_TOPK: u32 = 10;
pub const MOE_LATENT_DIM: u32 = 768;
pub const MOE_EXPERT_HIDDEN: u32 = 4096;
pub const MOE_SHARED_HIDDEN: u32 = 4096;
pub const MOE_ROUTED_SCALE: f32 = 3.16;
pub const DENSE_HIDDEN: u32 = 12288;

pub const KV_ROW_BYTES: u32 = 528;
pub const IDX_ROW_BYTES: u32 = 132;
pub const MTP_LAYER_IDX: u32 = N_SMQA; // 8
pub const NUM_SMQA_LAYERS: u32 = N_SMQA + 1; // trunk + MTP layer
pub const MTP_DEPTH: u32 = 3;
pub const MTP_MAX_DRAFT: u32 = 3;
pub const MTP_LINEAR_K: u32 = 2 * DIM; // 6144
pub const PCA_RANK: u32 = 256;
pub const PCA_SHORTLIST: u32 = 2048;

pub const MAX_SLOTS: u32 = 16;
pub const MAX_CHUNK_ROWS: u32 = 32768;
pub const MAX_ROWS: u32 = 33024;
pub const MAX_SLOW_ROWS: u32 = 64;
pub const MAX_MOE_ASSIGN: u32 = MAX_CHUNK_ROWS * MOE_TOPK;
pub const MAX_DSA_BATCH_ROWS: u32 = 512;
pub const DSA_SUBROWS: u32 = 16;
pub const LOGIT_CHUNK_ROWS: u32 = 32;
pub const MAX_TOPK: u32 = 1024;

pub const MixerType = enum(u8) { gdp, smqa };
pub const FfnType = enum(u8) { none, dense, moe };

pub const BlockSpec = struct {
    block_idx: u32,
    mixer_sublayer_idx: i32,
    ffn_sublayer_idx: i32,
    gdp_idx: i32,
    smqa_idx: i32,
    moe_idx: i32,
    dense_idx: i32,
    mixer: MixerType,
    ffn: FfnType,
};

pub const HYBRID_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

pub const BLOCKS: [N_BLOCKS]BlockSpec = blk: {
    var blocks: [N_BLOCKS]BlockSpec = undefined;
    var n: usize = 0;
    var gdp_i: i32 = 0;
    var smqa_i: i32 = 0;
    var moe_i: i32 = 0;
    var dense_i: i32 = 0;
    var i: usize = 0;
    while (i < HYBRID_PATTERN.len) : (i += 1) {
        const c = HYBRID_PATTERN[i];
        if (c == 'M' or c == '*') {
            var b = BlockSpec{
                .block_idx = @intCast(n),
                .mixer_sublayer_idx = @intCast(i),
                .ffn_sublayer_idx = -1,
                .gdp_idx = -1,
                .smqa_idx = -1,
                .moe_idx = -1,
                .dense_idx = -1,
                .mixer = if (c == 'M') .gdp else .smqa,
                .ffn = .none,
            };
            if (c == 'M') { b.gdp_idx = gdp_i; gdp_i += 1; } else { b.smqa_idx = smqa_i; smqa_i += 1; }
            blocks[n] = b;
            n += 1;
        } else if ((c == '-' or c == 'E') and n > 0 and blocks[n - 1].ffn == .none) {
            blocks[n - 1].ffn_sublayer_idx = @intCast(i);
            if (c == '-') {
                blocks[n - 1].ffn = .dense;
                blocks[n - 1].dense_idx = dense_i;
                dense_i += 1;
            } else {
                blocks[n - 1].ffn = .moe;
                blocks[n - 1].moe_idx = moe_i;
                moe_i += 1;
            }
        }
    }
    if (n != N_BLOCKS or gdp_i != N_GDP or smqa_i != N_SMQA or moe_i != N_MOE or dense_i != N_DENSE) {
        @compileError("hybrid layer pattern does not match Nano-95B geometry");
    }
    break :blk blocks;
};

pub const GdpSlotDesc = extern struct {
    row0: i32,
    rows: i32,
    start_pos: i32,
    pad: i32,
    conv_state: ?*anyopaque,
    ssm_state: ?*anyopaque,
};

pub const LinearMxfp8 = struct {
    data: ?[*]u8 = null,
    scale: ?[*]u8 = null,
    bf16: ?[*]u16 = null,
    N: u32 = 0,
    K: u32 = 0,
};

pub const LinearBf16 = struct {
    data: ?[*]u16 = null,
    N: u32 = 0,
    K: u32 = 0,
};

pub const MoeExperts = struct {
    w1_data: ?[*]u8 = null,
    w1_scale: ?[*]u8 = null,
    w2_data: ?[*]u8 = null,
    w2_scale: ?[*]u8 = null,
};

pub const GdpWeights = struct {
    wqkv_gate: LinearMxfp8 = .{},
    w_decay_beta: LinearBf16 = .{},
    wo: LinearMxfp8 = .{},
    conv_weight: ?[*]u16 = null,
    A_log: ?[*]u16 = null,
    dt_bias: ?[*]u16 = null,
    o_norm: ?[*]u16 = null,
};

pub const SmqaWeights = struct {
    wqkv: LinearMxfp8 = .{},
    wo: LinearMxfp8 = .{},
    idx_wq_b: LinearMxfp8 = .{},
    idx_wk_wproj: LinearBf16 = .{},
    idx_q_norm_w: ?[*]u16 = null,
    idx_q_norm_b: ?[*]u16 = null,
    idx_k_norm_w: ?[*]u16 = null,
    idx_k_norm_b: ?[*]u16 = null,
};

pub const DenseWeights = struct {
    w1: LinearMxfp8 = .{},
    w2: LinearMxfp8 = .{},
};

pub const MoeWeights = struct {
    shortcut_norm: ?[*]u16 = null,
    shortcut_read_logit: ?[*]u16 = null,
    gate_weight: LinearBf16 = .{},
    router_biases: ?[*]f32 = null,
    routed_down: LinearBf16 = .{},
    routed_norm: ?[*]u16 = null,
    routed_up: LinearBf16 = .{},
    shared_w1: LinearMxfp8 = .{},
    shared_w2: LinearMxfp8 = .{},
    experts: MoeExperts = .{},
};

pub const BlockWeights = struct {
    spec: BlockSpec,
    attn_norm: ?[*]u16 = null,
    attn_read_logit: ?[*]u16 = null,
    attn_write_logit: ?[*]u16 = null,
    attn_retention_logit: ?[*]u16 = null,
    ffn_norm: ?[*]u16 = null,
    ffn_read_logit: ?[*]u16 = null,
    ffn_write_logit: ?[*]u16 = null,
    ffn_retention_logit: ?[*]u16 = null,
    gdp: GdpWeights = .{},
    smqa: SmqaWeights = .{},
    dense: DenseWeights = .{},
    moe: MoeWeights = .{},
};

pub const MtpWeights = struct {
    mtp_linear: LinearMxfp8 = .{},
    mtp_norm: ?[*]u16 = null,
    mtp_norm_e: ?[*]u16 = null,
    mtp_norm_h: ?[*]u16 = null,
    attn_norm: ?[*]u16 = null,
    ffn_norm: ?[*]u16 = null,
    shortcut_norm: ?[*]u16 = null,
    smqa: SmqaWeights = .{},
    moe: MoeWeights = .{},
};

pub const Weights = struct {
    tok_embeddings: ?[*]u16 = null,
    lm_head: LinearMxfp8 = .{},
    wide_readout_logit: ?[*]u16 = null,
    final_norm: ?[*]u16 = null,
    blocks: [N_BLOCKS]BlockWeights = undefined,
    mtp: MtpWeights = .{},
};
