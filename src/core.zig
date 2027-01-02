const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const cuda = @import("cuda.zig");
const weights_mod = @import("weights.zig");
const libc = @import("libc.zig");

const MAX_SLOTS = config.MAX_SLOTS;
const MAX_CHUNK_ROWS = config.MAX_CHUNK_ROWS;
const MAX_DRAFT_WIDTH: u32 = 3;
const MAX_VERIFY_ROWS: u32 = 32;
const FAST_M_THRESHOLD: u32 = 8;
const KV_PAGE_TOKENS: u32 = 256;
const SUPPORTED_FLAGS: u32 = abi.SF_STEP_FLAG_DETERMINISTIC |
    abi.SF_STEP_FLAG_USE_MTP |
    abi.SF_STEP_FLAG_RETURN_TOPK |
    abi.SF_STEP_FLAG_CAPTURE_PHASE |
    abi.SF_STEP_FLAG_ALL_ROW_LOGITS |
    abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;

const CoreError = error{ OutOfMemory, Cuda, Invalid };
threadlocal var g_thread_err: [256]u8 = @splat(0);

const PROF_CAP: u32 = 1024;
const MAX_GRAPHS: u32 = 128;
const PHASE_COUNT: u32 = 28;
const PHASE_NAMES = [_][:0]const u8{
    "embed", "gdp_qkv", "gdp_conv", "gdp_ssm", "gdp_norm", "gdp_wo", "wide_norm",
    "smqa_idx", "smqa_attn", "smqa_wo", "moe_shared", "moe_router", "moe_dispatch",
    "moe_w1", "moe_w2", "moe_reduce", "moe_up", "dense", "lm_head", "argmax",
    "host_copy", "other", "mtp_draft", "mtp_head", "mtp_verify", "mtp_rollback",
    "mtp_catchup", "mtp_other",
};
const P_EMBED: u32 = 0;
const P_GDP_QKV: u32 = 1;
const P_GDP_CONV: u32 = 2;
const P_GDP_SSM: u32 = 3;
const P_GDP_NORM: u32 = 4;
const P_GDP_WO: u32 = 5;
const P_WIDE: u32 = 6;
const P_SMQA_IDX: u32 = 7;
const P_SMQA_ATTN: u32 = 8;
const P_SMQA_WO: u32 = 9;
const P_MOE_SHARED: u32 = 10;
const P_MOE_ROUTER: u32 = 11;
const P_MOE_DISPATCH: u32 = 12;
const P_MOE_W1: u32 = 13;
const P_MOE_W2: u32 = 14;
const P_MOE_REDUCE: u32 = 15;
const P_MOE_UP: u32 = 16;
const P_DENSE: u32 = 17;
const P_LMHEAD: u32 = 18;
const P_ARGMAX: u32 = 19;
const P_HOST: u32 = 20;
const P_OTHER: u32 = 21;
const P_MTP_DRAFT: u32 = 22;
const P_MTP_HEAD: u32 = 23;
const P_MTP_VERIFY: u32 = 24;
const P_MTP_ROLLBACK: u32 = 25;
const P_MTP_CATCHUP: u32 = 26;
const P_MTP_OTHER: u32 = 27;

fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

fn failThread(code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&g_thread_err, msg);
    return code;
}

fn failCore(state: *CoreState, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&state.last_error, msg);
    return code;
}

fn checkOutHeader(struct_size: u32, abi_version: u32, min_size: usize) abi.SfStatus {
    if (struct_size < min_size) return abi.SF_ERR_INVALID_ARG;
    if (abi_version != 0 and (abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return abi.SF_ERR_ABI_MISMATCH;
    return abi.SF_OK;
}

fn cudaCheck(err: c_int) CoreError!void {
    if (err != 0) return error.Cuda;
}

fn freePtr(ptr: ?*anyopaque) void {
    if (ptr != null) _ = cuda.cudaFree(ptr);
}

fn freeList(list: *std.array_list.Managed(?*anyopaque)) void {
    for (list.items) |p| freePtr(p);
    list.clearRetainingCapacity();
}

const Slot = struct {
    active: bool = false,
    seq_len: u32 = 0,
    pending_verify: u32 = 0,
    pending_count: u32 = 0,
    pending_pos: u32 = 0,
    pending_tokens: [MAX_VERIFY_ROWS]u32 = std.mem.zeroes([MAX_VERIFY_ROWS]u32),
    snap_valid: bool = false,
    snap_seq_len: u32 = 0,
    kv_base: ?[*]u8 = null,
    idx_base: ?[*]u8 = null,
    conv_state: ?[*]u16 = null,
    ssm_state: ?[*]f32 = null,
    snap_conv: ?[*]u16 = null,
    snap_ssm: ?[*]f32 = null,
    mtp_hidden: ?[*]u16 = null,
};

const CoreState = struct {
    allocator: std.mem.Allocator,
    max_slots: u32,
    max_seq_len: u32,
    device_index: u32,
    flags: u32,
    stream: cuda.Stream = null,
    stream2: cuda.Stream = null,
    moe_fork_evs: [40]?*anyopaque = std.mem.zeroes([40]?*anyopaque),
    moe_join_evs: [40]?*anyopaque = std.mem.zeroes([40]?*anyopaque),
    weights: config.Weights = .{},
    weights_loaded: bool = false,
    allocs: std.array_list.Managed(?*anyopaque),
    scratch_allocs: std.array_list.Managed(?*anyopaque),
    scratch_bytes: u64 = 0,
    active_mask: u32 = 0,
    slots: [MAX_SLOTS]Slot = std.mem.zeroes([MAX_SLOTS]Slot),
    last_error: [256]u8 = std.mem.zeroes([256]u8),

    wide_streams: ?[*]u16 = null,
    normed_a: ?[*]u16 = null,
    normed_b: ?[*]u16 = null,
    normed_ffn: ?[*]u16 = null,
    mixer_out: ?[*]u16 = null,
    routed_out: ?[*]u16 = null,
    shared_out: ?[*]u16 = null,
    final_hidden: ?[*]u16 = null,
    gdp_qkv_gate: ?[*]u16 = null,
    gdp_qkv_conv: ?[*]u16 = null,
    gdp_dec_beta: ?[*]u16 = null,
    gdp_attn_out: ?[*]u16 = null,
    gdp_norm_out: ?[*]u16 = null,
    smqa_qkv: ?[*]u16 = null,
    smqa_attn_out: ?[*]u16 = null,
    idx_q_norm: ?[*]u16 = null,
    idx_q_raw: ?[*]u16 = null,
    idx_kw_raw: ?[*]u16 = null,
    idx_k_norm: ?[*]u16 = null,
    idx_q_fp8: ?[*]u8 = null,
    idx_weights: ?[*]f32 = null,
    idx_topk: ?[*]i32 = null,
    idx_scores_dev: ?[*]f32 = null,
    moe_router_logits: ?[*]f32 = null,
    moe_topk_ids: ?[*]i32 = null,
    moe_topk_weights: ?[*]f32 = null,
    moe_latent_in: ?[*]u16 = null,
    moe_inter: ?[*]u16 = null,
    moe_accum_f32: ?[*]f32 = null,
    moe_latent_o: ?[*]u16 = null,
    moe_latent_n: ?[*]u16 = null,
    moe_group_counts: ?[*]u32 = null,
    moe_group_offsets: ?[*]u32 = null,
    moe_group_cursor: ?[*]u32 = null,
    moe_active_experts: ?[*]i32 = null,
    moe_group_token: ?[*]u32 = null,
    moe_group_slot: ?[*]u32 = null,
    moe_group_weight: ?[*]f32 = null,
    moe_assign_out: ?[*]f32 = null,
    moe_assign_bf16: ?[*]u16 = null,
    moe_inter_fp8: ?[*]u8 = null,
    moe_inter_scale: ?[*]u8 = null,
    moe_quant_latent: ?[*]u8 = null,
    moe_quant_latent_scale: ?[*]u8 = null,
    moe_tile_offsets: ?[*]u32 = null,
    moe_tile_offsets2: ?[*]u32 = null,
    moe_counter: ?[*]u32 = null,
    act_fp8: ?[*]u8 = null,
    act_scale: ?[*]u8 = null,
    gdp_scalars: ?[*]f32 = null,
    lt_handle: ?*anyopaque = null,
    moe_w2_mask: ?[*]u8 = null,
    shared_inter: ?[*]u16 = null,
    dense_inter: ?[*]u16 = null,
    logits_dev: ?[*]f32 = null,
    gather_hidden_dev: ?[*]u16 = null,
    row_slot_dev: ?[*]u32 = null,
    row_pos_dev: ?[*]u32 = null,
    d_tokens_dev: ?[*]u32 = null,
    slot_descs_dev: ?[*]config.GdpSlotDesc = null,
    slot_kv_ptrs_dev: ?[*]?*anyopaque = null,
    slot_idx_ptrs_dev: ?[*]?*anyopaque = null,
    dsa_row_pos_dev: ?[*]u32 = null,
    dsa_row_slot_dev: ?[*]u32 = null,
    dsa_q_fp8_dev: ?[*]u8 = null,
    dsa_weights_dev: ?[*]f32 = null,
    dsa_topk_tmp_dev: ?[*]i32 = null,
    out_tokens_dev: ?[*]u32 = null,
    out_top_ids_dev: ?[*]u32 = null,
    out_top_logits_dev: ?[*]f32 = null,
    out_lse_dev: ?[*]f32 = null,
    pca_vr: ?[*]u16 = null,
    pca_u_fp8: ?[*]u8 = null,
    pca_u_scale: ?[*]f32 = null,
    pca_enabled: bool = false,
    mtp_embed: ?[*]u16 = null,
    mtp_concat: ?[*]u16 = null,
    mtp_res: ?[*]u16 = null,
    mtp_hidden_cur: ?[*]u16 = null,
    mtp_anchor_dev: ?[*]u32 = null,
    mtp_pos_dev: ?[*]u32 = null,
    mtp_slot_ids_dev: ?[*]u32 = null,
    draft_tokens_dev: ?[*]u32 = null,
    draft_short_ids_dev: ?[*]i32 = null,
    draft_short_probs_dev: ?[*]f32 = null,
    pca_h_proj: ?[*]f32 = null,
    pca_approx: ?[*]f32 = null,
    pca_short_ids: ?[*]i32 = null,
    pca_short_logits: ?[*]f32 = null,
    pca_topk_temp_dev: ?[*]u8 = null,
    pca_sort_keys_dev: ?[*]f32 = null,
    pca_sort_vals_dev: ?[*]i32 = null,
    pca_sort_in_vals_dev: ?[*]i32 = null,
    argmax_partial_vals_dev: ?[*]f32 = null,
    argmax_partial_ids_dev: ?[*]i32 = null,
    accepted_dev: ?[*]u32 = null,
    out_accepted_counts_dev: ?[*]u32 = null,
    verify_target_dev: ?[*]u32 = null,
    gdp_save_qkv: ?[*]u16 = null,
    gdp_save_db: ?[*]u16 = null,
    slot_conv_ptrs_dev: ?[*]?*anyopaque = null,
    slot_ssm_ptrs_dev: ?[*]?*anyopaque = null,
    slot_snap_conv_ptrs_dev: ?[*]?*anyopaque = null,
    slot_snap_ssm_ptrs_dev: ?[*]?*anyopaque = null,
    slot_mtp_hidden_ptrs_dev: ?[*]?*anyopaque = null,
    rollback_descs_dev: ?[*]config.GdpSlotDesc = null,
    slot_sampling_dev: ?[*]abi.SfSlotSamplingParamsV1 = null,
    target_top_ids_dev: ?[*]u32 = null,
    target_top_logits_dev: ?[*]f32 = null,
    target_top_lse_dev: ?[*]f32 = null,
    prof_events: ?[*]?*anyopaque = null,
    prof_active: bool = false,
    prof_event_count: u32 = 0,
    prof_ev_phase: [PROF_CAP]u16 = std.mem.zeroes([PROF_CAP]u16),
    prof_ev_launches: [PROF_CAP]u32 = std.mem.zeroes([PROF_CAP]u32),
    prof_phase_ns: [PHASE_COUNT]u64 = std.mem.zeroes([PHASE_COUNT]u64),
    prof_phase_launches: [PHASE_COUNT]u32 = std.mem.zeroes([PHASE_COUNT]u32),
    prof_phase_used: [PHASE_COUNT]bool = std.mem.zeroes([PHASE_COUNT]bool),
    prof_host_ns: u64 = 0,
    capturing: bool = false,
    last_graphs_replayed: u32 = 0,
    graph_keys: [MAX_GRAPHS]u64 = std.mem.zeroes([MAX_GRAPHS]u64),
    graph_execs: [MAX_GRAPHS]?*anyopaque = std.mem.zeroes([MAX_GRAPHS]?*anyopaque),
    graph_count: u32 = 0,
};

fn profEnsureEvents(state: *CoreState) void {
    if (state.prof_events != null) return;
    const arr = state.allocator.alloc(?*anyopaque, PROF_CAP) catch return;
    var i: u32 = 0;
    while (i < PROF_CAP) : (i += 1) {
        var ev: ?*anyopaque = null;
        if (cuda.cudaEventCreate(&ev) != 0 or ev == null) {
            arr[i] = null;
        } else {
            arr[i] = ev;
        }
    }
    state.prof_events = arr.ptr;
}

fn profBegin(state: *CoreState) void {
    if (!state.prof_active) return;
    profEnsureEvents(state);
    if (state.prof_events == null) return;
    state.prof_event_count = 0;
    state.prof_host_ns = 0;
    var i: u32 = 0;
    while (i < PHASE_COUNT) : (i += 1) {
        state.prof_phase_ns[i] = 0;
        state.prof_phase_launches[i] = 0;
        state.prof_phase_used[i] = false;
    }
    _ = cuda.cudaEventRecord(state.prof_events.?[0], state.stream);
}

fn profMark(state: *CoreState, phase: u32, launches: u32) void {
    if (!state.prof_active or state.capturing) return;
    if (state.prof_events == null) return;
    const n = state.prof_event_count;
    if (n + 1 >= PROF_CAP) return;
    _ = cuda.cudaEventRecord(state.prof_events.?[n + 1], state.stream);
    state.prof_ev_phase[n] = @intCast(phase);
    state.prof_ev_launches[n] = launches;
    state.prof_event_count = n + 1;
}

fn profEnd(state: *CoreState) void {
    if (!state.prof_active) return;
    if (state.prof_events == null or state.prof_event_count == 0) return;
    const n = state.prof_event_count;
    _ = cuda.cudaEventSynchronize(state.prof_events.?[n]);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var ms: f32 = 0;
        if (cuda.cudaEventElapsedTime(&ms, state.prof_events.?[i], state.prof_events.?[i + 1]) == 0) {
            const ph: u32 = state.prof_ev_phase[i];
            if (ph < PHASE_COUNT) {
                state.prof_phase_ns[ph] += @intFromFloat(@as(f64, ms) * 1e6);
                state.prof_phase_launches[ph] += state.prof_ev_launches[i];
                state.prof_phase_used[ph] = true;
            }
        }
    }
    state.prof_phase_ns[P_HOST] += state.prof_host_ns;
    state.prof_phase_used[P_HOST] = true;
}

fn allocScratchTyped(state: *CoreState, comptime T: type, bytes: usize) CoreError!?[*]T {
    var raw: ?*anyopaque = null;
    if (cuda.cudaMalloc(&raw, bytes) != 0 or raw == null) return error.OutOfMemory;
    state.scratch_allocs.append(raw) catch return error.OutOfMemory;
    state.scratch_bytes += bytes;
    return @ptrCast(@alignCast(raw.?));
}

fn allocateScratch(state: *CoreState) CoreError!void {
    const T = MAX_CHUNK_ROWS;
    const D = config.DIM;
    state.wide_streams = try allocScratchTyped(state, u16, @as(usize, T) * 3 * D * 2);
    state.normed_a = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.normed_b = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.normed_ffn = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.mixer_out = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.routed_out = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.shared_out = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.final_hidden = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.gdp_qkv_gate = try allocScratchTyped(state, u16, @as(usize, T) * config.GDP_QKVG_DIM * 2);
    state.gdp_qkv_conv = try allocScratchTyped(state, u16, @as(usize, T) * config.GDP_CONV_DIM * 2);
    state.gdp_dec_beta = try allocScratchTyped(state, u16, @as(usize, T) * config.GDP_DB_DIM * 2);
    state.gdp_attn_out = try allocScratchTyped(state, u16, @as(usize, T) * config.GDP_OUT_DIM * 2);
    state.gdp_norm_out = try allocScratchTyped(state, u16, @as(usize, T) * config.GDP_OUT_DIM * 2);
    state.smqa_qkv = try allocScratchTyped(state, u16, @as(usize, T) * config.SMQA_QKV_DIM * 2);
    state.smqa_attn_out = try allocScratchTyped(state, u16, @as(usize, T) * config.SMQA_Q_DIM * 2);
    state.idx_q_norm = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.idx_q_raw = try allocScratchTyped(state, u16, @as(usize, T) * config.DSA_Q_DIM * 2);
    state.idx_kw_raw = try allocScratchTyped(state, u16, @as(usize, T) * config.DSA_KW_DIM * 2);
    state.idx_k_norm = try allocScratchTyped(state, u16, @as(usize, T) * config.DSA_HEAD_DIM * 2);
    state.idx_q_fp8 = try allocScratchTyped(state, u8, @as(usize, T) * config.DSA_Q_DIM);
    state.idx_weights = try allocScratchTyped(state, f32, @as(usize, T) * config.DSA_HEADS * 4);
    state.idx_topk = try allocScratchTyped(state, i32, @as(usize, T) * config.DSA_TOPK * 4);
    state.idx_scores_dev = try allocScratchTyped(state, f32, @as(usize, config.MAX_DSA_BATCH_ROWS) * state.max_seq_len * 4);
    state.moe_router_logits = try allocScratchTyped(state, f32, @as(usize, T) * config.MOE_EXPERTS * 4);
    state.moe_topk_ids = try allocScratchTyped(state, i32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_topk_weights = try allocScratchTyped(state, f32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_latent_in = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_LATENT_DIM * 2);
    state.moe_inter = try allocScratchTyped(state, u16, @as(usize, config.MAX_SLOW_ROWS) * config.MOE_TOPK * config.MOE_EXPERT_HIDDEN * 2);
    state.moe_accum_f32 = try allocScratchTyped(state, f32, @as(usize, config.MAX_SLOW_ROWS) * config.MOE_LATENT_DIM * 4);
    state.moe_latent_o = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_LATENT_DIM * 2);
    state.moe_latent_n = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_LATENT_DIM * 2);
    state.moe_group_counts = try allocScratchTyped(state, u32, config.MOE_EXPERTS * 4);
    state.moe_group_offsets = try allocScratchTyped(state, u32, (config.MOE_EXPERTS + 1) * 4);
    state.moe_group_cursor = try allocScratchTyped(state, u32, config.MOE_EXPERTS * 4);
    state.moe_active_experts = try allocScratchTyped(state, i32, config.MOE_EXPERTS * 4);
    state.moe_group_token = try allocScratchTyped(state, u32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_group_slot = try allocScratchTyped(state, u32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_group_weight = try allocScratchTyped(state, f32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_assign_out = try allocScratchTyped(state, f32, @as(usize, config.MAX_SLOW_ROWS) * config.MOE_TOPK * config.MOE_LATENT_DIM * 4);
    state.moe_assign_bf16 = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_TOPK * config.MOE_LATENT_DIM * 2);
    state.moe_inter_fp8 = try allocScratchTyped(state, u8, @as(usize, config.MAX_MOE_ASSIGN) * config.MOE_EXPERT_HIDDEN);
    state.moe_inter_scale = try allocScratchTyped(state, u8, @as(usize, config.MAX_MOE_ASSIGN) * (config.MOE_EXPERT_HIDDEN / 32));
    state.moe_quant_latent = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * config.MOE_LATENT_DIM);
    state.moe_quant_latent_scale = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * (config.MOE_LATENT_DIM / 32));
    state.moe_tile_offsets = try allocScratchTyped(state, u32, (config.MOE_EXPERTS + 1) * 4);
    state.moe_tile_offsets2 = try allocScratchTyped(state, u32, (config.MOE_EXPERTS + 1) * 4);
    state.moe_counter = try allocScratchTyped(state, u32, 8);
    state.act_fp8 = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * config.DENSE_HIDDEN);
    state.act_scale = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * (config.DENSE_HIDDEN / 32));
    state.gdp_scalars = try allocScratchTyped(state, f32, @as(usize, config.MAX_ROWS) * config.GDP_HEADS * 16 * 4);
    state.moe_w2_mask = try allocScratchTyped(state, u8, @as(usize, T) * config.MOE_TOPK * (config.MOE_EXPERT_HIDDEN / 32));
    state.shared_inter = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_SHARED_HIDDEN * 2);
    state.dense_inter = try allocScratchTyped(state, u16, @as(usize, T) * config.DENSE_HIDDEN * 2);
    state.logits_dev = try allocScratchTyped(state, f32, @as(usize, 128) * config.VOCAB_SIZE * 4);
    state.gather_hidden_dev = try allocScratchTyped(state, u16, @as(usize, D) * 2);
    state.row_slot_dev = try allocScratchTyped(state, u32, @as(usize, T) * 4);
    state.row_pos_dev = try allocScratchTyped(state, u32, @as(usize, T) * 4);
    state.d_tokens_dev = try allocScratchTyped(state, u32, @as(usize, T) * 4);
    state.slot_descs_dev = try allocScratchTyped(state, config.GdpSlotDesc, @as(usize, MAX_SLOTS) * @sizeOf(config.GdpSlotDesc));
    state.slot_kv_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.slot_idx_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.dsa_row_pos_dev = try allocScratchTyped(state, u32, @as(usize, config.DSA_SUBROWS) * 4);
    state.dsa_row_slot_dev = try allocScratchTyped(state, u32, @as(usize, config.DSA_SUBROWS) * 4);
    state.dsa_q_fp8_dev = try allocScratchTyped(state, u8, @as(usize, config.DSA_SUBROWS) * config.DSA_Q_DIM);
    state.dsa_weights_dev = try allocScratchTyped(state, f32, @as(usize, config.DSA_SUBROWS) * config.DSA_HEADS * 4);
    state.dsa_topk_tmp_dev = try allocScratchTyped(state, i32, @as(usize, config.MAX_DSA_BATCH_ROWS) * config.DSA_TOPK * 4);
    state.out_tokens_dev = try allocScratchTyped(state, u32, @as(usize, T) * 4);
    state.out_top_ids_dev = try allocScratchTyped(state, u32, @as(usize, config.LOGIT_CHUNK_ROWS) * config.MAX_TOPK * 4);
    state.out_top_logits_dev = try allocScratchTyped(state, f32, @as(usize, config.LOGIT_CHUNK_ROWS) * config.MAX_TOPK * 4);
    state.out_lse_dev = try allocScratchTyped(state, f32, @as(usize, config.LOGIT_CHUNK_ROWS) * 4);
    state.mtp_embed = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.mtp_concat = try allocScratchTyped(state, u16, @as(usize, T) * 2 * D * 2);
    state.mtp_res = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.mtp_hidden_cur = try allocScratchTyped(state, u16, @as(usize, T) * D * 2);
    state.mtp_anchor_dev = try allocScratchTyped(state, u32, @as(usize, MAX_SLOTS) * 4);
    state.mtp_pos_dev = try allocScratchTyped(state, u32, @as(usize, MAX_SLOTS) * 4);
    state.mtp_slot_ids_dev = try allocScratchTyped(state, u32, @as(usize, MAX_SLOTS) * 4);
    state.draft_tokens_dev = try allocScratchTyped(state, u32, @as(usize, MAX_SLOTS) * config.MTP_MAX_DRAFT * 4);
    state.draft_short_ids_dev = try allocScratchTyped(state, i32, @as(usize, MAX_SLOTS) * config.MTP_MAX_DRAFT * config.PCA_SHORTLIST * 4);
    state.draft_short_probs_dev = try allocScratchTyped(state, f32, @as(usize, MAX_SLOTS) * config.MTP_MAX_DRAFT * config.PCA_SHORTLIST * 4);
    state.pca_h_proj = try allocScratchTyped(state, f32, @as(usize, MAX_SLOTS) * config.PCA_RANK * 4);
    state.pca_approx = try allocScratchTyped(state, f32, @as(usize, MAX_SLOTS) * config.VOCAB_SIZE * 4);
    state.pca_short_ids = try allocScratchTyped(state, i32, @as(usize, MAX_SLOTS) * config.PCA_SHORTLIST * 4);
    state.pca_short_logits = try allocScratchTyped(state, f32, @as(usize, MAX_SLOTS) * config.PCA_SHORTLIST * 4);
    state.pca_topk_temp_dev = try allocScratchTyped(state, u8, 4 * 1024 * 1024);
    state.pca_sort_keys_dev = try allocScratchTyped(state, f32, @as(usize, config.VOCAB_SIZE) * 4);
    state.pca_sort_vals_dev = try allocScratchTyped(state, i32, @as(usize, config.VOCAB_SIZE) * 4);
    state.pca_sort_in_vals_dev = try allocScratchTyped(state, i32, @as(usize, config.VOCAB_SIZE) * 4);
    state.argmax_partial_vals_dev = try allocScratchTyped(state, f32, @as(usize, MAX_VERIFY_ROWS) * 64 * 4);
    state.argmax_partial_ids_dev = try allocScratchTyped(state, i32, @as(usize, MAX_VERIFY_ROWS) * 64 * 4);
    cuda.nc_fill_indices(@ptrCast(state.pca_sort_in_vals_dev.?), @intCast(config.VOCAB_SIZE), state.stream);
    state.accepted_dev = try allocScratchTyped(state, u32, @as(usize, MAX_SLOTS) * 4);
    state.out_accepted_counts_dev = try allocScratchTyped(state, u32, @as(usize, MAX_SLOTS) * 4);
    state.verify_target_dev = try allocScratchTyped(state, u32, @as(usize, MAX_VERIFY_ROWS) * 4);
    state.gdp_save_qkv = try allocScratchTyped(state, u16, @as(usize, config.N_GDP) * MAX_VERIFY_ROWS * config.GDP_CONV_DIM * 2);
    state.gdp_save_db = try allocScratchTyped(state, u16, @as(usize, config.N_GDP) * MAX_VERIFY_ROWS * config.GDP_DB_DIM * 2);
    state.slot_conv_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.slot_ssm_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.slot_snap_conv_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.slot_snap_ssm_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.slot_mtp_hidden_ptrs_dev = try allocScratchTyped(state, ?*anyopaque, @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque));
    state.rollback_descs_dev = try allocScratchTyped(state, config.GdpSlotDesc, @as(usize, MAX_SLOTS) * @sizeOf(config.GdpSlotDesc));
    state.slot_sampling_dev = try allocScratchTyped(state, abi.SfSlotSamplingParamsV1, @as(usize, MAX_SLOTS) * @sizeOf(abi.SfSlotSamplingParamsV1));
    state.target_top_ids_dev = try allocScratchTyped(state, u32, @as(usize, MAX_VERIFY_ROWS) * 64 * 4);
    state.target_top_logits_dev = try allocScratchTyped(state, f32, @as(usize, MAX_VERIFY_ROWS) * 64 * 4);
    state.target_top_lse_dev = try allocScratchTyped(state, f32, @as(usize, MAX_VERIFY_ROWS) * 4);
}

fn slotAllocBuffersRaw(state: *CoreState, slot_id: u32) CoreError!void {
    const s = &state.slots[slot_id];
    const kv_bytes: usize = @as(usize, config.NUM_SMQA_LAYERS) * state.max_seq_len * config.KV_ROW_BYTES;
    const idx_bytes: usize = @as(usize, config.NUM_SMQA_LAYERS) * state.max_seq_len * config.IDX_ROW_BYTES;
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    var raw: ?*anyopaque = null;
    if (cuda.cudaMalloc(&raw, kv_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.kv_base = @ptrCast(raw);
    raw = null;
    if (cuda.cudaMalloc(&raw, idx_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.idx_base = @ptrCast(raw);
    raw = null;
    if (cuda.cudaMalloc(&raw, conv_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.conv_state = @ptrCast(@alignCast(raw.?));
    raw = null;
    if (cuda.cudaMalloc(&raw, ssm_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.ssm_state = @ptrCast(@alignCast(raw.?));
    raw = null;
    if (cuda.cudaMalloc(&raw, conv_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.snap_conv = @ptrCast(@alignCast(raw.?));
    raw = null;
    if (cuda.cudaMalloc(&raw, ssm_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.snap_ssm = @ptrCast(@alignCast(raw.?));
    raw = null;
    const mtp_h_bytes: usize = @as(usize, config.DIM) * 2;
    if (cuda.cudaMalloc(&raw, mtp_h_bytes) != 0 or raw == null) return error.OutOfMemory;
    s.mtp_hidden = @ptrCast(@alignCast(raw.?));
    raw = null;
    try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.mtp_hidden.?), 0, mtp_h_bytes, state.stream));
}

fn slotAllocBuffers(state: *CoreState, slot_id: u32) CoreError!void {
    const s = &state.slots[slot_id];
    const kv_bytes: usize = @as(usize, config.NUM_SMQA_LAYERS) * state.max_seq_len * config.KV_ROW_BYTES;
    const idx_bytes: usize = @as(usize, config.NUM_SMQA_LAYERS) * state.max_seq_len * config.IDX_ROW_BYTES;
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    try slotAllocBuffersRaw(state, slot_id);
    try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.conv_state.?), 0, conv_bytes, state.stream));
    try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.ssm_state.?), 0, ssm_bytes, state.stream));
    try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.kv_base.?), 0, kv_bytes, state.stream));
    try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.idx_base.?), 0, idx_bytes, state.stream));
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
}

fn slotFreeBuffers(state: *CoreState, slot_id: u32) void {
    const s = &state.slots[slot_id];
    freePtr(@ptrCast(s.kv_base));
    freePtr(@ptrCast(s.idx_base));
    freePtr(@ptrCast(s.conv_state));
    freePtr(@ptrCast(s.ssm_state));
    freePtr(@ptrCast(s.snap_conv));
    freePtr(@ptrCast(s.snap_ssm));
    freePtr(@ptrCast(s.mtp_hidden));
    s.kv_base = null;
    s.idx_base = null;
    s.conv_state = null;
    s.ssm_state = null;
    s.snap_conv = null;
    s.snap_ssm = null;
    s.mtp_hidden = null;
}

fn slotResetState(state: *CoreState, slot_id: u32) CoreError!void {
    const s = &state.slots[slot_id];
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    const kv_bytes: usize = @as(usize, config.NUM_SMQA_LAYERS) * state.max_seq_len * config.KV_ROW_BYTES;
    const idx_bytes: usize = @as(usize, config.NUM_SMQA_LAYERS) * state.max_seq_len * config.IDX_ROW_BYTES;
    if (s.conv_state != null) try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.conv_state.?), 0, conv_bytes, state.stream));
    if (s.ssm_state != null) try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.ssm_state.?), 0, ssm_bytes, state.stream));
    if (s.kv_base != null) try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.kv_base.?), 0, kv_bytes, state.stream));
    if (s.idx_base != null) try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.idx_base.?), 0, idx_bytes, state.stream));
    if (s.mtp_hidden != null) try cudaCheck(cuda.cudaMemsetAsync(@ptrCast(s.mtp_hidden.?), 0, @as(usize, config.DIM) * 2, state.stream));
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
    s.seq_len = 0;
    s.pending_verify = 0;
    s.pending_count = 0;
    s.pending_pos = 0;
    s.snap_valid = false;
    s.snap_seq_len = 0;
}

fn slotSnapshotState(state: *CoreState, slot_id: u32) CoreError!void {
    const s = &state.slots[slot_id];
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(s.snap_conv.?), @ptrCast(s.conv_state.?), conv_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(s.snap_ssm.?), @ptrCast(s.ssm_state.?), ssm_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    s.snap_seq_len = s.seq_len;
    s.snap_valid = true;
}

fn slotRestoreSnapshotState(state: *CoreState, slot_id: u32) CoreError!void {
    const s = &state.slots[slot_id];
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(s.conv_state.?), @ptrCast(s.snap_conv.?), conv_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(s.ssm_state.?), @ptrCast(s.snap_ssm.?), ssm_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    s.seq_len = s.snap_seq_len;
}

fn slotCloneCowState(state: *CoreState, src_slot_id: u32, prefix_tokens: u32, dst_slot_id: u32) CoreError!void {
    const src = &state.slots[src_slot_id];
    const dst = &state.slots[dst_slot_id];
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    try slotAllocBuffersRaw(state, dst_slot_id);
    var layer: u32 = 0;
    while (layer < config.NUM_SMQA_LAYERS) : (layer += 1) {
        const kv_off: usize = @as(usize, layer) * state.max_seq_len * config.KV_ROW_BYTES;
        const idx_off: usize = @as(usize, layer) * state.max_seq_len * config.IDX_ROW_BYTES;
        const kv_n: usize = @as(usize, prefix_tokens) * config.KV_ROW_BYTES;
        const idx_n: usize = @as(usize, prefix_tokens) * config.IDX_ROW_BYTES;
        if (kv_n > 0) {
            try cudaCheck(cuda.cudaMemcpyAsync(
                @ptrCast(dst.kv_base.? + kv_off),
                @ptrCast(src.kv_base.? + kv_off),
                kv_n,
                cuda.MEMCPY_DEVICE_TO_DEVICE,
                state.stream,
            ));
        }
        if (idx_n > 0) {
            try cudaCheck(cuda.cudaMemcpyAsync(
                @ptrCast(dst.idx_base.? + idx_off),
                @ptrCast(src.idx_base.? + idx_off),
                idx_n,
                cuda.MEMCPY_DEVICE_TO_DEVICE,
                state.stream,
            ));
        }
    }
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(dst.conv_state.?), @ptrCast(src.conv_state.?), conv_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(dst.ssm_state.?), @ptrCast(src.ssm_state.?), ssm_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(dst.mtp_hidden.?), @ptrCast(src.mtp_hidden.?), @as(usize, config.DIM) * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
    dst.seq_len = prefix_tokens;
    dst.pending_verify = 0;
    dst.pending_count = 0;
    dst.pending_pos = 0;
    dst.snap_valid = false;
    dst.snap_seq_len = 0;
}

fn optConst(p: anytype) ?*const anyopaque {
    return if (p) |q| @ptrCast(q) else null;
}
fn optMut(p: anytype) ?*anyopaque {
    return if (p) |q| @ptrCast(q) else null;
}

fn runDsaLongRowsDevice(
    state: *CoreState,
    total_rows: u32,
    layer_idx: u32,
    dsa_grid_blocks: u32,
) void {
    var row0: u32 = 0;
    while (row0 < total_rows) : (row0 += config.DSA_SUBROWS) {
        const sub: u32 = @min(config.DSA_SUBROWS, total_rows - row0);
        cuda.nc_dsa_gather_subrows(
            @ptrCast(state.idx_q_fp8.?),
            @ptrCast(state.idx_weights.?),
            @ptrCast(state.row_pos_dev.?),
            @ptrCast(state.row_slot_dev.?),
            @ptrCast(state.dsa_q_fp8_dev.?),
            @ptrCast(state.dsa_weights_dev.?),
            @ptrCast(state.dsa_row_pos_dev.?),
            @ptrCast(state.dsa_row_slot_dev.?),
            @intCast(row0),
            @intCast(sub),
            @intCast(config.DSA_HEADS),
            state.stream,
        );
        cuda.nc_dsa_score(
            @ptrCast(state.dsa_q_fp8_dev.?),
            @ptrCast(state.dsa_weights_dev.?),
            @ptrCast(state.slot_idx_ptrs_dev.?),
            @ptrCast(state.idx_scores_dev.?),
            @ptrCast(state.dsa_row_pos_dev.?),
            @ptrCast(state.dsa_row_slot_dev.?),
            @intCast(sub),
            @intCast(state.max_seq_len),
            @intCast(layer_idx),
            @intCast(config.NUM_SMQA_LAYERS),
            @intCast(config.DSA_HEADS),
            @intCast(dsa_grid_blocks),
            state.stream,
        );
        cuda.nc_select_topk(
            @ptrCast(state.idx_scores_dev.?),
            @intCast(state.max_seq_len),
            @ptrCast(state.dsa_topk_tmp_dev.?),
            @ptrCast(state.dsa_row_pos_dev.?),
            @intCast(sub),
            @intCast(config.DSA_TOPK),
            state.stream,
        );
        cuda.nc_dsa_scatter_topk(
            @ptrCast(state.dsa_topk_tmp_dev.?),
            @ptrCast(state.idx_topk.?),
            @intCast(row0),
            @intCast(sub),
            @intCast(config.DSA_TOPK),
            state.stream,
        );
    }
}

fn uploadSlotPtrs(state: *CoreState) CoreError!void {
    var kv_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var idx_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var si: u32 = 0;
    while (si < state.max_slots) : (si += 1) {
        kv_host[si] = @ptrCast(state.slots[si].kv_base);
        idx_host[si] = @ptrCast(state.slots[si].idx_base);
    }
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_kv_ptrs_dev.?), @ptrCast(&kv_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_idx_ptrs_dev.?), @ptrCast(&idx_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    var conv_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var ssm_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var snap_conv_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var snap_ssm_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var mtp_h_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    si = 0;
    while (si < state.max_slots) : (si += 1) {
        conv_host[si] = @ptrCast(state.slots[si].conv_state);
        ssm_host[si] = @ptrCast(state.slots[si].ssm_state);
        snap_conv_host[si] = @ptrCast(state.slots[si].snap_conv);
        snap_ssm_host[si] = @ptrCast(state.slots[si].snap_ssm);
        mtp_h_host[si] = @ptrCast(state.slots[si].mtp_hidden);
    }
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_conv_ptrs_dev.?), @ptrCast(&conv_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_ssm_ptrs_dev.?), @ptrCast(&ssm_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_snap_conv_ptrs_dev.?), @ptrCast(&snap_conv_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_snap_ssm_ptrs_dev.?), @ptrCast(&snap_ssm_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_mtp_hidden_ptrs_dev.?), @ptrCast(&mtp_h_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
}

fn uploadStepInputs(
    state: *CoreState,
    total_rows: u32,
    num_descs: u32,
    descs_host: []const config.GdpSlotDesc,
    row_slot_host: []const u32,
    row_pos_host: []const u32,
    tokens_host: []const u32,
) CoreError!void {
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.d_tokens_dev.?), @ptrCast(tokens_host.ptr), @as(usize, total_rows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_slot_dev.?), @ptrCast(row_slot_host.ptr), @as(usize, total_rows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_pos_dev.?), @ptrCast(row_pos_host.ptr), @as(usize, total_rows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_descs_dev.?), @ptrCast(descs_host.ptr), @as(usize, num_descs) * @sizeOf(config.GdpSlotDesc), cuda.MEMCPY_HOST_TO_DEVICE));
    try uploadSlotPtrs(state);
    profMark(state, P_HOST, 0);
}

fn anyLongRow(row_pos_host: []const u32) bool {
    for (row_pos_host) |p| {
        if (p + 1 > config.DSA_TOPK) return true;
    }
    return false;
}

fn computeDsaGrid(row_pos_host: []const u32) u32 {
    var max_valid: u32 = 1;
    for (row_pos_host) |p| {
        if (p + 1 > max_valid) max_valid = p + 1;
    }
    return @max(@as(u32, 1), (max_valid + 255) / 256);
}

fn dsaGridForMax(max_valid: u32) u32 {
    return @max(@as(u32, 1), (max_valid + 255) / 256);
}

fn dsaFixedGridBlocks(state: *const CoreState) u32 {
    const blocks = (state.max_seq_len + 255) / 256;
    return @min(@as(u32, 256), @max(@as(u32, 1), blocks));
}

fn launchSharedExpert(state: *CoreState, blk: *const config.BlockWeights, total_rows: u32, stream: cuda.Stream) void {
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.normed_ffn.?), @ptrCast(blk.moe.shared_w1.data.?), @ptrCast(blk.moe.shared_w1.scale.?), @ptrCast(state.shared_inter.?), @intCast(total_rows), @intCast(config.MOE_SHARED_HIDDEN), @intCast(config.DIM), stream);
    cuda.nc_clamped_relu2(@ptrCast(state.shared_inter.?), @ptrCast(state.shared_inter.?), @as(i64, @intCast(total_rows)) * @as(i64, config.MOE_SHARED_HIDDEN), config.CLAMP_SCALE, stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.shared_inter.?), @ptrCast(blk.moe.shared_w2.data.?), @ptrCast(blk.moe.shared_w2.scale.?), @ptrCast(state.shared_out.?), @intCast(total_rows), @intCast(config.DIM), @intCast(config.MOE_SHARED_HIDDEN), stream);
    profMark(state, P_MOE_SHARED, 3);
}

fn launchRoutedMoe(state: *CoreState, blk: *const config.BlockWeights, total_rows: u32, stream: cuda.Stream) void {
    cuda.nc_linear_bf16_f32(@ptrCast(state.normed_b.?), @ptrCast(blk.moe.gate_weight.data.?), @ptrCast(state.moe_router_logits.?), @intCast(total_rows), @intCast(config.MOE_EXPERTS), @intCast(config.DIM), stream);
    cuda.nc_sigmoid_bias_topk(@ptrCast(state.moe_router_logits.?), @ptrCast(blk.moe.router_biases.?), @ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_topk_weights.?), @intCast(total_rows), @intCast(config.MOE_EXPERTS), @intCast(config.MOE_TOPK), config.MOE_ROUTED_SCALE, 0, stream);
    profMark(state, P_MOE_ROUTER, 2);
    cuda.nc_linear_bf16_bf16(@ptrCast(state.normed_b.?), @ptrCast(blk.moe.routed_down.data.?), @ptrCast(state.moe_latent_in.?), @intCast(total_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.DIM), stream);
    const total_assign: u32 = total_rows * config.MOE_TOPK;
    const max_active: u32 = @min(config.MOE_EXPERTS, total_assign);
    cuda.nc_moe_dispatch_fused(@ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_topk_weights.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_group_cursor.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_slot.?), @ptrCast(state.moe_group_weight.?), @ptrCast(state.moe_active_experts.?), @intCast(total_assign), @intCast(config.MOE_TOPK), @intCast(config.MOE_EXPERTS), @intCast(max_active), stream);
    profMark(state, P_MOE_DISPATCH, 1);
    cuda.nc_moe_w1_grouped(@ptrCast(state.moe_latent_in.?), @ptrCast(blk.moe.experts.w1_data.?), @ptrCast(blk.moe.experts.w1_scale.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_active_experts.?), @ptrCast(state.moe_inter.?), @intCast(total_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.MOE_EXPERT_HIDDEN), config.CLAMP_SCALE, @intCast(config.MOE_EXPERTS), @intCast(max_active), stream);
    profMark(state, P_MOE_W1, 1);
    const use_w2_mask = total_assign > 80;
    if (use_w2_mask) cuda.nc_moe_w2_masks(@ptrCast(state.moe_inter.?), @ptrCast(state.moe_w2_mask.?), @intCast(total_assign), @intCast(config.MOE_EXPERT_HIDDEN), stream);
    cuda.nc_moe_w2_grouped(@ptrCast(state.moe_inter.?), if (use_w2_mask) @ptrCast(state.moe_w2_mask.?) else null, @ptrCast(blk.moe.experts.w2_data.?), @ptrCast(blk.moe.experts.w2_scale.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_slot.?), @ptrCast(state.moe_group_weight.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_active_experts.?), @ptrCast(state.moe_assign_out.?), @intCast(total_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.MOE_EXPERT_HIDDEN), @intCast(config.MOE_EXPERTS), @intCast(max_active), stream);
    profMark(state, P_MOE_W2, 1);
    cuda.nc_moe_reduce_topk(@ptrCast(state.moe_assign_out.?), @ptrCast(state.moe_accum_f32.?), @intCast(total_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.MOE_TOPK), stream);
    cuda.nc_f32_to_bf16(@ptrCast(state.moe_accum_f32.?), @ptrCast(state.moe_latent_o.?), @as(i64, @intCast(total_rows)) * @as(i64, config.MOE_LATENT_DIM), stream);
    profMark(state, P_MOE_REDUCE, 2);
    cuda.nc_rmsnorm(@ptrCast(state.moe_latent_o.?), @ptrCast(blk.moe.routed_norm.?), @ptrCast(state.moe_latent_n.?), @intCast(total_rows), @intCast(config.MOE_LATENT_DIM), config.NORM_EPS, stream);
    cuda.nc_linear_bf16_bf16(@ptrCast(state.moe_latent_n.?), @ptrCast(blk.moe.routed_up.data.?), @ptrCast(state.routed_out.?), @intCast(total_rows), @intCast(config.DIM), @intCast(config.MOE_LATENT_DIM), stream);
    profMark(state, P_MOE_UP, 2);
}

fn forwardBatchCore(
    state: *CoreState,
    total_rows: u32,
    num_descs: u32,
    long_ctx: bool,
    dsa_grid_blocks: u32,
    save_gdp: bool,
) CoreError!void {
    cuda.nc_embed_wide_init(
        @ptrCast(state.d_tokens_dev.?),
        @ptrCast(state.weights.tok_embeddings.?),
        @ptrCast(state.wide_streams.?),
        @intCast(total_rows),
        @intCast(config.DIM),
        @intCast(config.NUM_RESIDUAL_STREAMS),
        state.stream,
    );
    profMark(state, P_EMBED, 1);

    const blk0 = &state.weights.blocks[0];
    cuda.nc_wide_read_rmsnorm(
        @ptrCast(state.wide_streams.?),
        @ptrCast(blk0.attn_read_logit.?),
        @ptrCast(blk0.attn_norm.?),
        @ptrCast(state.normed_a.?),
        @intCast(total_rows),
        @intCast(config.DIM),
        @intCast(config.NUM_RESIDUAL_STREAMS),
        config.NORM_EPS,
        state.stream,
    );
    if (blk0.spec.ffn == .moe) {
        cuda.nc_wide_read_rmsnorm(
            @ptrCast(state.wide_streams.?),
            @ptrCast(blk0.moe.shortcut_read_logit.?),
            @ptrCast(blk0.moe.shortcut_norm.?),
            @ptrCast(state.normed_b.?),
            @intCast(total_rows),
            @intCast(config.DIM),
            @intCast(config.NUM_RESIDUAL_STREAMS),
            config.NORM_EPS,
            state.stream,
        );
    }
    profMark(state, P_WIDE, if (blk0.spec.ffn == .moe) 2 else 1);

    var bi: u32 = 0;
    while (bi < config.N_BLOCKS) : (bi += 1) {
        const blk = &state.weights.blocks[bi];
        const spec = blk.spec;
        if (spec.mixer == .gdp) {
            cuda.nc_linear_mxfp8_bf16(
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.gdp.wqkv_gate.data.?),
                @ptrCast(blk.gdp.wqkv_gate.scale.?),
                @ptrCast(state.gdp_qkv_gate.?),
                @intCast(total_rows),
                @intCast(config.GDP_QKVG_DIM),
                @intCast(config.DIM),
                state.stream,
            );
            cuda.nc_linear_bf16_bf16(
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.gdp.w_decay_beta.data.?),
                @ptrCast(state.gdp_dec_beta.?),
                @intCast(total_rows),
                @intCast(config.GDP_DB_DIM),
                @intCast(config.DIM),
                state.stream,
            );
            if (save_gdp) {
                const gidx: usize = @intCast(spec.gdp_idx);
                const qkv_dst = state.gdp_save_qkv.? + gidx * @as(usize, MAX_VERIFY_ROWS) * config.GDP_CONV_DIM;
                const db_dst = state.gdp_save_db.? + gidx * @as(usize, MAX_VERIFY_ROWS) * config.GDP_DB_DIM;
                cuda.nc_copy_rows_strided(@ptrCast(state.gdp_qkv_gate.?), @intCast(config.GDP_QKVG_DIM), @ptrCast(qkv_dst), @intCast(config.GDP_CONV_DIM), @intCast(total_rows), @intCast(config.GDP_CONV_DIM), state.stream);
                try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(db_dst), @ptrCast(state.gdp_dec_beta.?), @as(usize, total_rows) * config.GDP_DB_DIM * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
            }
            profMark(state, P_GDP_QKV, 2);
            cuda.nc_gdp_causal_conv1d_silu_slots(
                @ptrCast(state.gdp_qkv_gate.?),
                @intCast(config.GDP_QKVG_DIM),
                @ptrCast(blk.gdp.conv_weight.?),
                @ptrCast(state.slot_descs_dev.?),
                @intCast(num_descs),
                @intCast(spec.gdp_idx),
                @ptrCast(state.gdp_qkv_conv.?),
                @intCast(config.GDP_CONV_DIM),
                @intCast(total_rows),
                state.stream,
            );
            profMark(state, P_GDP_CONV, 1);
            cuda.nc_gdp_householder3_slots(
                @ptrCast(state.gdp_qkv_conv.?),
                @ptrCast(state.gdp_dec_beta.?),
                @ptrCast(blk.gdp.A_log.?),
                @ptrCast(blk.gdp.dt_bias.?),
                @ptrCast(state.slot_descs_dev.?),
                @intCast(num_descs),
                @intCast(spec.gdp_idx),
                @ptrCast(state.gdp_attn_out.?),
                @intCast(config.GDP_HEADS),
                config.GDP_DECAY_LOWER_BOUND,
                state.stream,
            );
            profMark(state, P_GDP_SSM, 1);
            cuda.nc_gdp_gated_rmsnorm(
                @ptrCast(state.gdp_attn_out.?),
                @ptrCast(state.gdp_qkv_gate.? + @as(usize, config.GDP_CONV_DIM)),
                @intCast(config.GDP_QKVG_DIM),
                @ptrCast(blk.gdp.o_norm.?),
                @ptrCast(state.gdp_norm_out.?),
                @intCast(total_rows),
                @intCast(config.GDP_HEADS),
                @intCast(config.GDP_V_HEAD_DIM),
                config.NORM_EPS,
                state.stream,
            );
            profMark(state, P_GDP_NORM, 1);
            cuda.nc_linear_mxfp8_bf16(
                @ptrCast(state.gdp_norm_out.?),
                @ptrCast(blk.gdp.wo.data.?),
                @ptrCast(blk.gdp.wo.scale.?),
                @ptrCast(state.mixer_out.?),
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.GDP_OUT_DIM),
                state.stream,
            );
            profMark(state, P_GDP_WO, 1);
        } else {
            cuda.nc_layernorm(
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.smqa.idx_q_norm_w.?),
                @ptrCast(blk.smqa.idx_q_norm_b.?),
                @ptrCast(state.idx_q_norm.?),
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.DIM),
                config.DSA_NORM_EPS,
                state.stream,
            );
            cuda.nc_linear_mxfp8_bf16(
                @ptrCast(state.idx_q_norm.?),
                @ptrCast(blk.smqa.idx_wq_b.data.?),
                @ptrCast(blk.smqa.idx_wq_b.scale.?),
                @ptrCast(state.idx_q_raw.?),
                @intCast(total_rows),
                @intCast(config.DSA_Q_DIM),
                @intCast(config.DIM),
                state.stream,
            );
            profMark(state, P_SMQA_IDX, 2);
            cuda.nc_linear_bf16_bf16(
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.smqa.idx_wk_wproj.data.?),
                @ptrCast(state.idx_kw_raw.?),
                @intCast(total_rows),
                @intCast(config.DSA_KW_DIM),
                @intCast(config.DIM),
                state.stream,
            );
            cuda.nc_layernorm(
                @ptrCast(state.idx_kw_raw.?),
                @ptrCast(blk.smqa.idx_k_norm_w.?),
                @ptrCast(blk.smqa.idx_k_norm_b.?),
                @ptrCast(state.idx_k_norm.?),
                @intCast(total_rows),
                @intCast(config.DSA_HEAD_DIM),
                @intCast(config.DSA_KW_DIM),
                config.DSA_NORM_EPS,
                state.stream,
            );
            profMark(state, P_SMQA_IDX, 2);
            cuda.nc_linear_mxfp8_bf16(
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.smqa.wqkv.data.?),
                @ptrCast(blk.smqa.wqkv.scale.?),
                @ptrCast(state.smqa_qkv.?),
                @intCast(total_rows),
                @intCast(config.SMQA_QKV_DIM),
                @intCast(config.DIM),
                state.stream,
            );
            profMark(state, P_SMQA_IDX, 1);
            cuda.nc_dsa_indexer_prep_cache(
                @ptrCast(state.idx_q_raw.?),
                @ptrCast(state.idx_k_norm.?),
                @ptrCast(state.idx_kw_raw.? + @as(usize, config.DSA_HEAD_DIM)),
                @intCast(config.DSA_KW_DIM),
                @ptrCast(state.idx_q_fp8.?),
                @ptrCast(state.idx_weights.?),
                @ptrCast(state.slot_idx_ptrs_dev.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                @intCast(config.DSA_HEADS),
                state.stream,
            );
            profMark(state, P_SMQA_IDX, 1);
            if (long_ctx) {
                runDsaLongRowsDevice(state, total_rows, @intCast(spec.smqa_idx), dsa_grid_blocks);
            }
            profMark(state, P_SMQA_IDX, 0);
            cuda.nc_sparse_mqa_write_kv(
                @ptrCast(state.smqa_qkv.?),
                @ptrCast(state.slot_kv_ptrs_dev.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                state.stream,
            );
            profMark(state, P_SMQA_IDX, 1);
            cuda.nc_sparse_mqa_attn(
                @ptrCast(state.smqa_qkv.?),
                @ptrCast(state.slot_kv_ptrs_dev.?),
                @ptrCast(state.idx_topk.?),
                @ptrCast(state.smqa_attn_out.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                @intCast(config.SMQA_HEADS),
                @intCast(config.DSA_TOPK),
                state.stream,
            );
            profMark(state, P_SMQA_ATTN, 1);
            cuda.nc_linear_mxfp8_bf16(
                @ptrCast(state.smqa_attn_out.?),
                @ptrCast(blk.smqa.wo.data.?),
                @ptrCast(blk.smqa.wo.scale.?),
                @ptrCast(state.mixer_out.?),
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.SMQA_Q_DIM),
                state.stream,
            );
            profMark(state, P_SMQA_WO, 1);
        }

        const has_next = bi + 1 < config.N_BLOCKS;
        const next_blk = if (has_next) &state.weights.blocks[bi + 1] else null;
        const next_r1_logit: ?[*]u16 = if (has_next) next_blk.?.attn_read_logit else state.weights.wide_readout_logit;
        const next_n1_w: ?[*]u16 = if (has_next) next_blk.?.attn_norm else state.weights.final_norm;
        const next_o1: ?[*]u16 = if (has_next) state.normed_a else state.final_hidden;
        const next_is_moe = has_next and next_blk.?.spec.ffn == .moe;
        const next_r2_logit: ?[*]u16 = if (next_is_moe) next_blk.?.moe.shortcut_read_logit else null;
        const next_n2_w: ?[*]u16 = if (next_is_moe) next_blk.?.moe.shortcut_norm else null;
        const next_o2: ?[*]u16 = if (next_is_moe) state.normed_b else null;

        if (spec.ffn == .none) {
            cuda.nc_wide_write_dual_read_rmsnorm(
                @ptrCast(state.wide_streams.?),
                @ptrCast(state.mixer_out.?),
                null,
                @ptrCast(blk.attn_write_logit.?),
                @ptrCast(blk.attn_retention_logit.?),
                config.WIDE_MAX_FORGET,
                optConst(next_r1_logit),
                optConst(next_n1_w),
                optMut(next_o1),
                optConst(next_r2_logit),
                optConst(next_n2_w),
                optMut(next_o2),
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.NUM_RESIDUAL_STREAMS),
                config.NORM_EPS,
                state.stream,
            );
            profMark(state, P_WIDE, 1);
        } else {
            cuda.nc_wide_write_dual_read_rmsnorm(
                @ptrCast(state.wide_streams.?),
                @ptrCast(state.mixer_out.?),
                null,
                @ptrCast(blk.attn_write_logit.?),
                @ptrCast(blk.attn_retention_logit.?),
                config.WIDE_MAX_FORGET,
                @ptrCast(blk.ffn_read_logit.?),
                @ptrCast(blk.ffn_norm.?),
                @ptrCast(state.normed_ffn.?),
                null,
                null,
                null,
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.NUM_RESIDUAL_STREAMS),
                config.NORM_EPS,
                state.stream,
            );
            profMark(state, P_WIDE, 1);
            if (spec.ffn == .dense) {
                cuda.nc_linear_mxfp8_bf16(
                    @ptrCast(state.normed_ffn.?),
                    @ptrCast(blk.dense.w1.data.?),
                    @ptrCast(blk.dense.w1.scale.?),
                    @ptrCast(state.dense_inter.?),
                    @intCast(total_rows),
                    @intCast(config.DENSE_HIDDEN),
                    @intCast(config.DIM),
                    state.stream,
                );
                cuda.nc_clamped_relu2(
                    @ptrCast(state.dense_inter.?),
                    @ptrCast(state.dense_inter.?),
                    @as(i64, @intCast(total_rows)) * @as(i64, config.DENSE_HIDDEN),
                    config.CLAMP_SCALE,
                    state.stream,
                );
                cuda.nc_linear_mxfp8_bf16(
                    @ptrCast(state.dense_inter.?),
                    @ptrCast(blk.dense.w2.data.?),
                    @ptrCast(blk.dense.w2.scale.?),
                    @ptrCast(state.shared_out.?),
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.DENSE_HIDDEN),
                    state.stream,
                );
                profMark(state, P_DENSE, 3);
                cuda.nc_wide_write_dual_read_rmsnorm(
                    @ptrCast(state.wide_streams.?),
                    @ptrCast(state.shared_out.?),
                    null,
                    @ptrCast(blk.ffn_write_logit.?),
                    @ptrCast(blk.ffn_retention_logit.?),
                    config.WIDE_MAX_FORGET,
                    optConst(next_r1_logit),
                    optConst(next_n1_w),
                    optMut(next_o1),
                    optConst(next_r2_logit),
                    optConst(next_n2_w),
                    optMut(next_o2),
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.NUM_RESIDUAL_STREAMS),
                    config.NORM_EPS,
                    state.stream,
                );
                profMark(state, P_WIDE, 1);
            } else {
                const ev_idx: usize = @intCast(blk.spec.moe_idx);
                if (!state.prof_active) {
                    _ = cuda.cudaEventRecord(state.moe_fork_evs[ev_idx], state.stream);
                    _ = cuda.cudaStreamWaitEvent(state.stream2, state.moe_fork_evs[ev_idx], 0);
                    launchSharedExpert(state, blk, total_rows, state.stream);
                    launchRoutedMoe(state, blk, total_rows, state.stream2);
                    _ = cuda.cudaEventRecord(state.moe_join_evs[ev_idx], state.stream2);
                    _ = cuda.cudaStreamWaitEvent(state.stream, state.moe_join_evs[ev_idx], 0);
                } else {
                    launchSharedExpert(state, blk, total_rows, state.stream);
                    launchRoutedMoe(state, blk, total_rows, state.stream);
                }
                cuda.nc_wide_write_dual_read_rmsnorm(
                    @ptrCast(state.wide_streams.?),
                    @ptrCast(state.shared_out.?),
                    @ptrCast(state.routed_out.?),
                    @ptrCast(blk.ffn_write_logit.?),
                    @ptrCast(blk.ffn_retention_logit.?),
                    config.WIDE_MAX_FORGET,
                    optConst(next_r1_logit),
                    optConst(next_n1_w),
                    optMut(next_o1),
                    optConst(next_r2_logit),
                    optConst(next_n2_w),
                    optMut(next_o2),
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.NUM_RESIDUAL_STREAMS),
                    config.NORM_EPS,
                    state.stream,
                );
            }
        }
    }
}

fn roundUp(x: u32, m: u32) u32 {
    return ((x + m - 1) / m) * m;
}

fn ltCheck(rc: c_int) CoreError!void {
    if (rc != 0) return error.Cuda;
}

fn quantizeAct(state: *CoreState, src: ?[*]u16, rows_valid: u32, rows_pad: u32, K: u32) void {
    cuda.nc_quantize_bf16_to_mxfp8_swz(
        @ptrCast(src.?),
        null,
        @ptrCast(state.act_fp8.?),
        @ptrCast(state.act_scale.?),
        @intCast(rows_valid),
        @intCast(rows_pad),
        @intCast(K),
        state.stream,
    );
}

fn runDsaLongRowsFast(
    state: *CoreState,
    total_rows: u32,
    row_pos_host: []const u32,
    slot_id: u32,
    layer_idx: u32,
    chunk_pos: u32,
) CoreError!void {
    var first_long: u32 = total_rows;
    var r: u32 = 0;
    while (r < total_rows) : (r += 1) {
        if (row_pos_host[r] + 1 > config.DSA_TOPK) {
            first_long = r;
            break;
        }
    }
    if (first_long >= total_rows) return;
    const idx_base = state.slots[slot_id].idx_base orelse return error.Invalid;
    var batch_start: u32 = first_long;
    while (batch_start < total_rows) {
        const batch_rows: u32 = @min(config.MAX_DSA_BATCH_ROWS, total_rows - batch_start);
        const batch_blocks: u32 = (batch_rows + 127) / 128;
        const end_row: u32 = @min(batch_start + batch_blocks * 128, total_rows);
        const max_pos_last: u32 = chunk_pos + end_row - 1;
        const key_blocks: u32 = (max_pos_last + 64) / 64;
        cuda.nc_dsa_score_tc(
            @ptrCast(state.idx_q_fp8.?),
            @ptrCast(state.idx_weights.?),
            @ptrCast(idx_base),
            @intCast(batch_start),
            @intCast(total_rows),
            @intCast(chunk_pos),
            @intCast(state.max_seq_len),
            @intCast(layer_idx),
            @ptrCast(state.idx_scores_dev.?),
            @intCast(state.max_seq_len),
            @intCast(key_blocks),
            @intCast(batch_blocks),
            state.stream,
        );
        cuda.nc_select_topk_fp16(
            @ptrCast(state.idx_scores_dev.?),
            @intCast(state.max_seq_len),
            @ptrCast(state.dsa_topk_tmp_dev.?),
            @ptrCast(state.row_pos_dev.? + @as(usize, batch_start)),
            @intCast(batch_rows),
            @intCast(config.DSA_TOPK),
            state.stream,
        );
        const dst = state.idx_topk.? + @as(usize, batch_start) * config.DSA_TOPK;
        try cudaCheck(cuda.cudaMemcpyAsync(
            @ptrCast(dst),
            @ptrCast(state.dsa_topk_tmp_dev.?),
            @as(usize, batch_rows) * config.DSA_TOPK * 4,
            cuda.MEMCPY_DEVICE_TO_DEVICE,
            state.stream,
        ));
        batch_start += batch_rows;
    }
}

fn forwardBatchFast(
    state: *CoreState,
    total_rows: u32,
    num_descs: u32,
    descs_host: []const config.GdpSlotDesc,
    row_slot_host: []const u32,
    row_pos_host: []const u32,
    tokens_host: []const u32,
) CoreError!void {
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.d_tokens_dev.?), @ptrCast(tokens_host.ptr), @as(usize, total_rows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_slot_dev.?), @ptrCast(row_slot_host.ptr), @as(usize, total_rows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_pos_dev.?), @ptrCast(row_pos_host.ptr), @as(usize, total_rows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_descs_dev.?), @ptrCast(descs_host.ptr), @as(usize, num_descs) * @sizeOf(config.GdpSlotDesc), cuda.MEMCPY_HOST_TO_DEVICE));

    var kv_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var idx_host: [MAX_SLOTS]?*anyopaque = std.mem.zeroes([MAX_SLOTS]?*anyopaque);
    var si: u32 = 0;
    while (si < state.max_slots) : (si += 1) {
        kv_host[si] = @ptrCast(state.slots[si].kv_base);
        idx_host[si] = @ptrCast(state.slots[si].idx_base);
    }
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_kv_ptrs_dev.?), @ptrCast(&kv_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.slot_idx_ptrs_dev.?), @ptrCast(&idx_host), @as(usize, MAX_SLOTS) * @sizeOf(?*anyopaque), cuda.MEMCPY_HOST_TO_DEVICE));

    const long_ctx = anyLongRow(row_pos_host[0..total_rows]);
    const dsa_grid = computeDsaGrid(row_pos_host[0..total_rows]);
    try forwardBatchFastCore(state, total_rows, num_descs, long_ctx, dsa_grid, false, true, row_slot_host[0], row_pos_host[0], row_pos_host);
}

fn forwardBatchFastCore(
    state: *CoreState,
    total_rows: u32,
    num_descs: u32,
    long_ctx: bool,
    dsa_grid: u32,
    save_gdp: bool,
    single_slot_chunk: bool,
    slot_id: u32,
    chunk_pos: u32,
    row_pos_host: []const u32,
) CoreError!void {
    cuda.nc_embed_wide_init(
        @ptrCast(state.d_tokens_dev.?),
        @ptrCast(state.weights.tok_embeddings.?),
        @ptrCast(state.wide_streams.?),
        @intCast(total_rows),
        @intCast(config.DIM),
        @intCast(config.NUM_RESIDUAL_STREAMS),
        state.stream,
    );

    const blk0 = &state.weights.blocks[0];
    cuda.nc_wide_read_rmsnorm(
        @ptrCast(state.wide_streams.?),
        @ptrCast(blk0.attn_read_logit.?),
        @ptrCast(blk0.attn_norm.?),
        @ptrCast(state.normed_a.?),
        @intCast(total_rows),
        @intCast(config.DIM),
        @intCast(config.NUM_RESIDUAL_STREAMS),
        config.NORM_EPS,
        state.stream,
    );
    if (blk0.spec.ffn == .moe) {
        cuda.nc_wide_read_rmsnorm(
            @ptrCast(state.wide_streams.?),
            @ptrCast(blk0.moe.shortcut_read_logit.?),
            @ptrCast(blk0.moe.shortcut_norm.?),
            @ptrCast(state.normed_b.?),
            @intCast(total_rows),
            @intCast(config.DIM),
            @intCast(config.NUM_RESIDUAL_STREAMS),
            config.NORM_EPS,
            state.stream,
        );
    }

    const M128: u32 = roundUp(total_rows, 128);
    const M256: u32 = roundUp(total_rows, 256);
    const lt = state.lt_handle orelse return error.Invalid;
    const use_prefill = total_rows > config.MAX_SLOW_ROWS;

    var bi: u32 = 0;
    while (bi < config.N_BLOCKS) : (bi += 1) {
        const blk = &state.weights.blocks[bi];
        const spec = blk.spec;
        if (spec.mixer == .gdp) {
            if (bi == 0) quantizeAct(state, state.normed_a, total_rows, M128, config.DIM);
            try ltCheck(cuda.nc_lt_mxfp8_bf16(
                lt,
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(blk.gdp.wqkv_gate.data.?),
                @ptrCast(blk.gdp.wqkv_gate.scale.?),
                @ptrCast(state.gdp_qkv_gate.?),
                @intCast(M128),
                @intCast(config.GDP_QKVG_DIM),
                @intCast(config.DIM),
                state.stream,
            ));
            try ltCheck(cuda.nc_lt_bf16_bf16(
                lt,
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.gdp.w_decay_beta.data.?),
                @ptrCast(state.gdp_dec_beta.?),
                @intCast(M256),
                @intCast(config.GDP_DB_DIM),
                @intCast(config.DIM),
                state.stream,
            ));
            if (save_gdp) {
                const gidx: usize = @intCast(spec.gdp_idx);
                const qkv_dst = state.gdp_save_qkv.? + gidx * @as(usize, MAX_VERIFY_ROWS) * config.GDP_CONV_DIM;
                const db_dst = state.gdp_save_db.? + gidx * @as(usize, MAX_VERIFY_ROWS) * config.GDP_DB_DIM;
                cuda.nc_copy_rows_strided(@ptrCast(state.gdp_qkv_gate.?), @intCast(config.GDP_QKVG_DIM), @ptrCast(qkv_dst), @intCast(config.GDP_CONV_DIM), @intCast(total_rows), @intCast(config.GDP_CONV_DIM), state.stream);
                try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(db_dst), @ptrCast(state.gdp_dec_beta.?), @as(usize, total_rows) * config.GDP_DB_DIM * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
            }
            if (use_prefill) {
                cuda.nc_gdp_conv_precompute_fused_fast(
                @ptrCast(state.gdp_qkv_gate.?),
                @intCast(config.GDP_QKVG_DIM),
                @ptrCast(blk.gdp.conv_weight.?),
                @ptrCast(state.gdp_dec_beta.?),
                @ptrCast(blk.gdp.A_log.?),
                @ptrCast(blk.gdp.dt_bias.?),
                @ptrCast(state.slot_descs_dev.?),
                @intCast(num_descs),
                @intCast(spec.gdp_idx),
                @ptrCast(state.gdp_qkv_conv.?),
                @intCast(config.GDP_CONV_DIM),
                @ptrCast(state.gdp_scalars.?),
                @intCast(config.GDP_HEADS),
                config.GDP_DECAY_LOWER_BOUND,
                @intCast(total_rows),
                state.stream,
            );
                cuda.nc_gdp_householder3_fast(
                @ptrCast(state.gdp_qkv_conv.?),
                @ptrCast(state.gdp_scalars.?),
                @ptrCast(state.slot_descs_dev.?),
                @intCast(num_descs),
                @intCast(spec.gdp_idx),
                @ptrCast(state.gdp_attn_out.?),
                @intCast(config.GDP_HEADS),
                state.stream,
            );
            } else {
                cuda.nc_gdp_conv_precompute_fused_fast_decode(
                @ptrCast(state.gdp_qkv_gate.?),
                @intCast(config.GDP_QKVG_DIM),
                @ptrCast(blk.gdp.conv_weight.?),
                @ptrCast(state.gdp_dec_beta.?),
                @ptrCast(blk.gdp.A_log.?),
                @ptrCast(blk.gdp.dt_bias.?),
                @ptrCast(state.slot_descs_dev.?),
                @intCast(num_descs),
                @intCast(spec.gdp_idx),
                @ptrCast(state.gdp_qkv_conv.?),
                @intCast(config.GDP_CONV_DIM),
                @ptrCast(state.gdp_scalars.?),
                @intCast(config.GDP_HEADS),
                config.GDP_DECAY_LOWER_BOUND,
                @intCast(total_rows),
                state.stream,
            );
                cuda.nc_gdp_householder3_fast_decode(
                @ptrCast(state.gdp_qkv_conv.?),
                @ptrCast(state.gdp_scalars.?),
                @ptrCast(state.slot_descs_dev.?),
                @intCast(num_descs),
                @intCast(spec.gdp_idx),
                @ptrCast(state.gdp_attn_out.?),
                @intCast(config.GDP_HEADS),
                state.stream,
            );
            }
            cuda.nc_gdp_gated_rmsnorm_quantize_fast(
                @ptrCast(state.gdp_attn_out.?),
                @ptrCast(state.gdp_qkv_gate.? + @as(usize, config.GDP_CONV_DIM)),
                @intCast(config.GDP_QKVG_DIM),
                @ptrCast(blk.gdp.o_norm.?),
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @intCast(total_rows),
                @intCast(config.GDP_HEADS),
                @intCast(config.GDP_V_HEAD_DIM),
                config.NORM_EPS,
                state.stream,
            );
            try ltCheck(cuda.nc_lt_mxfp8_bf16(
                lt,
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(blk.gdp.wo.data.?),
                @ptrCast(blk.gdp.wo.scale.?),
                @ptrCast(state.mixer_out.?),
                @intCast(M128),
                @intCast(config.DIM),
                @intCast(config.GDP_OUT_DIM),
                state.stream,
            ));
        } else {
            cuda.nc_layernorm_quantize_fast(
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.smqa.idx_q_norm_w.?),
                @ptrCast(blk.smqa.idx_q_norm_b.?),
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.DIM),
                config.DSA_NORM_EPS,
                state.stream,
            );
            try ltCheck(cuda.nc_lt_mxfp8_bf16(
                lt,
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(blk.smqa.idx_wq_b.data.?),
                @ptrCast(blk.smqa.idx_wq_b.scale.?),
                @ptrCast(state.idx_q_raw.?),
                @intCast(M128),
                @intCast(config.DSA_Q_DIM),
                @intCast(config.DIM),
                state.stream,
            ));
            try ltCheck(cuda.nc_lt_bf16_bf16(
                lt,
                @ptrCast(state.normed_a.?),
                @ptrCast(blk.smqa.idx_wk_wproj.data.?),
                @ptrCast(state.idx_kw_raw.?),
                @intCast(M256),
                @intCast(config.DSA_KW_DIM),
                @intCast(config.DIM),
                state.stream,
            ));
            cuda.nc_layernorm(
                @ptrCast(state.idx_kw_raw.?),
                @ptrCast(blk.smqa.idx_k_norm_w.?),
                @ptrCast(blk.smqa.idx_k_norm_b.?),
                @ptrCast(state.idx_k_norm.?),
                @intCast(total_rows),
                @intCast(config.DSA_HEAD_DIM),
                @intCast(config.DSA_KW_DIM),
                config.DSA_NORM_EPS,
                state.stream,
            );
            // Why: nc_layernorm_quantize_fast above overwrote act_fp8/act_scale with the indexer
            // q_input_norm output; wqkv must read the attention-normed input (as forwardBatchCore
            // and mtpCacheOnlyForwardFast do), so requantize normed_a for every SMQA block.
            quantizeAct(state, state.normed_a, total_rows, M128, config.DIM);
            try ltCheck(cuda.nc_lt_mxfp8_bf16(
                lt,
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(blk.smqa.wqkv.data.?),
                @ptrCast(blk.smqa.wqkv.scale.?),
                @ptrCast(state.smqa_qkv.?),
                @intCast(M128),
                @intCast(config.SMQA_QKV_DIM),
                @intCast(config.DIM),
                state.stream,
            ));
            cuda.nc_dsa_indexer_prep_cache(
                @ptrCast(state.idx_q_raw.?),
                @ptrCast(state.idx_k_norm.?),
                @ptrCast(state.idx_kw_raw.? + @as(usize, config.DSA_HEAD_DIM)),
                @intCast(config.DSA_KW_DIM),
                @ptrCast(state.idx_q_fp8.?),
                @ptrCast(state.idx_weights.?),
                @ptrCast(state.slot_idx_ptrs_dev.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                @intCast(config.DSA_HEADS),
                state.stream,
            );
            if (long_ctx) {
                if (single_slot_chunk) {
                    try runDsaLongRowsFast(state, total_rows, row_pos_host, slot_id, @intCast(spec.smqa_idx), chunk_pos);
                } else {
                    runDsaLongRowsDevice(state, total_rows, @intCast(spec.smqa_idx), dsa_grid);
                }
            }
            cuda.nc_sparse_mqa_write_kv(
                @ptrCast(state.smqa_qkv.?),
                @ptrCast(state.slot_kv_ptrs_dev.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                state.stream,
            );
            if (use_prefill) {
                cuda.nc_sparse_mqa_tc_quant(
                @ptrCast(state.smqa_qkv.?),
                @ptrCast(state.slot_kv_ptrs_dev.?),
                @ptrCast(state.idx_topk.?),
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                @intCast(config.SMQA_HEADS),
                @intCast(config.DSA_TOPK),
                state.stream,
            );
            } else {
                cuda.nc_sparse_mqa_tc_quant_decode(
                @ptrCast(state.smqa_qkv.?),
                @ptrCast(state.slot_kv_ptrs_dev.?),
                @ptrCast(state.idx_topk.?),
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(state.row_pos_dev.?),
                @ptrCast(state.row_slot_dev.?),
                @intCast(total_rows),
                @intCast(state.max_seq_len),
                @intCast(spec.smqa_idx),
                @intCast(config.NUM_SMQA_LAYERS),
                @intCast(config.SMQA_HEADS),
                @intCast(config.DSA_TOPK),
                state.stream,
            );
            }
            try ltCheck(cuda.nc_lt_mxfp8_bf16(
                lt,
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                @ptrCast(blk.smqa.wo.data.?),
                @ptrCast(blk.smqa.wo.scale.?),
                @ptrCast(state.mixer_out.?),
                @intCast(M128),
                @intCast(config.DIM),
                @intCast(config.SMQA_Q_DIM),
                state.stream,
            ));
        }

        const has_next = bi + 1 < config.N_BLOCKS;
        const next_blk = if (has_next) &state.weights.blocks[bi + 1] else null;
        const next_r1_logit: ?[*]u16 = if (has_next) next_blk.?.attn_read_logit else state.weights.wide_readout_logit;
        const next_n1_w: ?[*]u16 = if (has_next) next_blk.?.attn_norm else state.weights.final_norm;
        const next_o1: ?[*]u16 = if (has_next) state.normed_a else state.final_hidden;
        const next_is_moe = has_next and next_blk.?.spec.ffn == .moe;
        const next_r2_logit: ?[*]u16 = if (next_is_moe) next_blk.?.moe.shortcut_read_logit else null;
        const next_n2_w: ?[*]u16 = if (next_is_moe) next_blk.?.moe.shortcut_norm else null;
        const next_o2: ?[*]u16 = if (next_is_moe) state.normed_b else null;
        const q1_fp8: ?*anyopaque = if (has_next) @ptrCast(state.act_fp8.?) else null;
        const q1_scale: ?*anyopaque = if (has_next) @ptrCast(state.act_scale.?) else null;

        if (spec.ffn == .none) {
            cuda.nc_wide_write_dual_read_rmsnorm_fused_fast(
                @ptrCast(state.wide_streams.?),
                @ptrCast(state.mixer_out.?),
                null,
                @ptrCast(blk.attn_write_logit.?),
                @ptrCast(blk.attn_retention_logit.?),
                config.WIDE_MAX_FORGET,
                optConst(next_r1_logit),
                optConst(next_n1_w),
                optMut(next_o1),
                q1_fp8,
                q1_scale,
                1,
                optConst(next_r2_logit),
                optConst(next_n2_w),
                optMut(next_o2),
                1,
                1,
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.NUM_RESIDUAL_STREAMS),
                config.NORM_EPS,
                state.stream,
            );
        } else {
            cuda.nc_wide_write_dual_read_rmsnorm_fused_fast(
                @ptrCast(state.wide_streams.?),
                @ptrCast(state.mixer_out.?),
                null,
                @ptrCast(blk.attn_write_logit.?),
                @ptrCast(blk.attn_retention_logit.?),
                config.WIDE_MAX_FORGET,
                @ptrCast(blk.ffn_read_logit.?),
                @ptrCast(blk.ffn_norm.?),
                @ptrCast(state.normed_ffn.?),
                @ptrCast(state.act_fp8.?),
                @ptrCast(state.act_scale.?),
                0,
                null,
                null,
                null,
                0,
                0,
                @intCast(total_rows),
                @intCast(config.DIM),
                @intCast(config.NUM_RESIDUAL_STREAMS),
                config.NORM_EPS,
                state.stream,
            );
            if (spec.ffn == .dense) {
                try ltCheck(cuda.nc_lt_mxfp8_bf16(
                    lt,
                    @ptrCast(state.act_fp8.?),
                    @ptrCast(state.act_scale.?),
                    @ptrCast(blk.dense.w1.data.?),
                    @ptrCast(blk.dense.w1.scale.?),
                    @ptrCast(state.dense_inter.?),
                    @intCast(M128),
                    @intCast(config.DENSE_HIDDEN),
                    @intCast(config.DIM),
                    state.stream,
                ));
                cuda.nc_clamped_relu2_quantize_mxfp8_swz(
                    @ptrCast(state.dense_inter.?),
                    @ptrCast(state.act_fp8.?),
                    @ptrCast(state.act_scale.?),
                    @intCast(total_rows),
                    @intCast(M128),
                    @intCast(config.DENSE_HIDDEN),
                    config.CLAMP_SCALE,
                    state.stream,
                );
                try ltCheck(cuda.nc_lt_mxfp8_bf16(
                    lt,
                    @ptrCast(state.act_fp8.?),
                    @ptrCast(state.act_scale.?),
                    @ptrCast(blk.dense.w2.data.?),
                    @ptrCast(blk.dense.w2.scale.?),
                    @ptrCast(state.shared_out.?),
                    @intCast(M128),
                    @intCast(config.DIM),
                    @intCast(config.DENSE_HIDDEN),
                    state.stream,
                ));
                cuda.nc_wide_write_dual_update_dual_read_rmsnorm_fused_fast(
                    @ptrCast(state.wide_streams.?),
                    @ptrCast(state.mixer_out.?),
                    @ptrCast(blk.attn_write_logit.?),
                    @ptrCast(blk.attn_retention_logit.?),
                    @ptrCast(state.shared_out.?),
                    null,
                    @ptrCast(blk.ffn_write_logit.?),
                    @ptrCast(blk.ffn_retention_logit.?),
                    config.WIDE_MAX_FORGET,
                    optConst(next_r1_logit),
                    optConst(next_n1_w),
                    optMut(next_o1),
                    q1_fp8,
                    q1_scale,
                    1,
                    optConst(next_r2_logit),
                    optConst(next_n2_w),
                    optMut(next_o2),
                    1,
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.NUM_RESIDUAL_STREAMS),
                    config.NORM_EPS,
                    state.stream,
                );
            } else {
                try ltCheck(cuda.nc_lt_mxfp8_bf16(
                    lt,
                    @ptrCast(state.act_fp8.?),
                    @ptrCast(state.act_scale.?),
                    @ptrCast(blk.moe.shared_w1.data.?),
                    @ptrCast(blk.moe.shared_w1.scale.?),
                    @ptrCast(state.shared_inter.?),
                    @intCast(M128),
                    @intCast(config.MOE_SHARED_HIDDEN),
                    @intCast(config.DIM),
                    state.stream,
                ));
                cuda.nc_clamped_relu2_quantize_mxfp8_swz(
                    @ptrCast(state.shared_inter.?),
                    @ptrCast(state.act_fp8.?),
                    @ptrCast(state.act_scale.?),
                    @intCast(total_rows),
                    @intCast(M128),
                    @intCast(config.MOE_SHARED_HIDDEN),
                    config.CLAMP_SCALE,
                    state.stream,
                );
                try ltCheck(cuda.nc_lt_mxfp8_bf16(
                    lt,
                    @ptrCast(state.act_fp8.?),
                    @ptrCast(state.act_scale.?),
                    @ptrCast(blk.moe.shared_w2.data.?),
                    @ptrCast(blk.moe.shared_w2.scale.?),
                    @ptrCast(state.shared_out.?),
                    @intCast(M128),
                    @intCast(config.DIM),
                    @intCast(config.MOE_SHARED_HIDDEN),
                    state.stream,
                ));
                try ltCheck(cuda.nc_lt_bf16_f32(
                    lt,
                    @ptrCast(state.normed_b.?),
                    @ptrCast(blk.moe.gate_weight.data.?),
                    @ptrCast(state.moe_router_logits.?),
                    @intCast(M256),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.DIM),
                    state.stream,
                ));
                cuda.nc_sigmoid_bias_topk_fast(
                    @ptrCast(state.moe_router_logits.?),
                    @ptrCast(blk.moe.router_biases.?),
                    @ptrCast(state.moe_topk_ids.?),
                    @ptrCast(state.moe_topk_weights.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.MOE_TOPK),
                    config.MOE_ROUTED_SCALE,
                    0,
                    state.stream,
                );
                try ltCheck(cuda.nc_lt_bf16_bf16(
                    lt,
                    @ptrCast(state.normed_b.?),
                    @ptrCast(blk.moe.routed_down.data.?),
                    @ptrCast(state.moe_latent_in.?),
                    @intCast(M256),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.DIM),
                    state.stream,
                ));
                const total_assign: u32 = total_rows * config.MOE_TOPK;
                const bm: u32 = if (use_prefill) 192 else 96;
                const bn: u32 = 128;
                const n_tiles_w1: u32 = (config.MOE_EXPERT_HIDDEN + bn - 1) / bn;
                const n_tiles_w2: u32 = (config.MOE_LATENT_DIM + bn - 1) / bn;
                const n_tiles_w1_work: u32 = if (use_prefill) n_tiles_w1 / 16 else n_tiles_w1;
                cuda.nc_moe_count_prefix_worklist(
                    @ptrCast(state.moe_topk_ids.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(state.moe_group_cursor.?),
                    @ptrCast(state.moe_tile_offsets.?),
                    @ptrCast(state.moe_tile_offsets2.?),
                    @ptrCast(state.moe_counter.?),
                    @intCast(total_assign),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(bm),
                    @intCast(n_tiles_w1_work),
                    @intCast(n_tiles_w2),
                    state.stream,
                );
                cuda.nc_moe_scatter(@ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_topk_weights.?), @ptrCast(state.moe_group_cursor.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_slot.?), @ptrCast(state.moe_group_weight.?), @intCast(total_assign), @intCast(config.MOE_TOPK), @intCast(config.MOE_EXPERTS), state.stream);
                cuda.nc_quantize_bf16_to_mxfp4(
                    @ptrCast(state.moe_latent_in.?),
                    @ptrCast(state.moe_quant_latent.?),
                    @ptrCast(state.moe_quant_latent_scale.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    state.stream,
                );
                if (use_prefill) {
                    cuda.nc_moe_w1_fp4(
                    @ptrCast(state.moe_quant_latent.?),
                    @ptrCast(state.moe_quant_latent_scale.?),
                    @ptrCast(state.moe_group_token.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(blk.moe.experts.w1_data.?),
                    @ptrCast(blk.moe.experts.w1_scale.?),
                    @ptrCast(state.moe_inter_fp8.?),
                    @ptrCast(state.moe_inter_scale.?),
                    @ptrCast(state.moe_tile_offsets.?),
                    @ptrCast(state.moe_counter.?),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.MOE_EXPERT_HIDDEN),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(n_tiles_w1),
                    config.CLAMP_SCALE,
                    state.stream,
                );
                    cuda.nc_moe_w2_fp4(
                    @ptrCast(state.moe_inter_fp8.?),
                    @ptrCast(state.moe_inter_scale.?),
                    @ptrCast(blk.moe.experts.w2_data.?),
                    @ptrCast(blk.moe.experts.w2_scale.?),
                    @ptrCast(state.moe_group_weight.?),
                    @ptrCast(state.moe_group_slot.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(state.moe_assign_bf16.?),
                    @ptrCast(state.moe_tile_offsets2.?),
                    @ptrCast(state.moe_counter.? + 1),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.MOE_EXPERT_HIDDEN),
                    @intCast(n_tiles_w2),
                    state.stream,
                );
                } else {
                    cuda.nc_moe_w1_fp4_decode(
                    @ptrCast(state.moe_quant_latent.?),
                    @ptrCast(state.moe_quant_latent_scale.?),
                    @ptrCast(state.moe_group_token.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(blk.moe.experts.w1_data.?),
                    @ptrCast(blk.moe.experts.w1_scale.?),
                    @ptrCast(state.moe_inter_fp8.?),
                    @ptrCast(state.moe_inter_scale.?),
                    @ptrCast(state.moe_tile_offsets.?),
                    @ptrCast(state.moe_counter.?),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.MOE_EXPERT_HIDDEN),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(n_tiles_w1),
                    config.CLAMP_SCALE,
                    state.stream,
                );
                    cuda.nc_moe_w2_fp4_decode(
                    @ptrCast(state.moe_inter_fp8.?),
                    @ptrCast(state.moe_inter_scale.?),
                    @ptrCast(blk.moe.experts.w2_data.?),
                    @ptrCast(blk.moe.experts.w2_scale.?),
                    @ptrCast(state.moe_group_weight.?),
                    @ptrCast(state.moe_group_slot.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(state.moe_assign_bf16.?),
                    @ptrCast(state.moe_tile_offsets2.?),
                    @ptrCast(state.moe_counter.? + 1),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.MOE_EXPERT_HIDDEN),
                    @intCast(n_tiles_w2),
                    state.stream,
                );
                }
                cuda.nc_moe_reduce_rmsnorm_bf16(
                    @ptrCast(state.moe_assign_bf16.?),
                    @ptrCast(blk.moe.routed_norm.?),
                    @ptrCast(state.moe_latent_n.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.MOE_TOPK),
                    config.NORM_EPS,
                    state.stream,
                );
                try ltCheck(cuda.nc_lt_bf16_bf16(
                    lt,
                    @ptrCast(state.moe_latent_n.?),
                    @ptrCast(blk.moe.routed_up.data.?),
                    @ptrCast(state.routed_out.?),
                    @intCast(M256),
                    @intCast(config.DIM),
                    @intCast(config.MOE_LATENT_DIM),
                    state.stream,
                ));
                cuda.nc_wide_write_dual_update_dual_read_rmsnorm_fused_fast(
                    @ptrCast(state.wide_streams.?),
                    @ptrCast(state.mixer_out.?),
                    @ptrCast(blk.attn_write_logit.?),
                    @ptrCast(blk.attn_retention_logit.?),
                    @ptrCast(state.shared_out.?),
                    @ptrCast(state.routed_out.?),
                    @ptrCast(blk.ffn_write_logit.?),
                    @ptrCast(blk.ffn_retention_logit.?),
                    config.WIDE_MAX_FORGET,
                    optConst(next_r1_logit),
                    optConst(next_n1_w),
                    optMut(next_o1),
                    q1_fp8,
                    q1_scale,
                    1,
                    optConst(next_r2_logit),
                    optConst(next_n2_w),
                    optMut(next_o2),
                    1,
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.NUM_RESIDUAL_STREAMS),
                    config.NORM_EPS,
                    state.stream,
                );
            }
        }
    }
}


fn forwardBatch(
    state: *CoreState,
    total_rows: u32,
    num_descs: u32,
    descs_host: []const config.GdpSlotDesc,
    row_slot_host: []const u32,
    row_pos_host: []const u32,
    tokens_host: []const u32,
) CoreError!void {
    if (total_rows > config.MAX_SLOW_ROWS) {
        return forwardBatchFast(state, total_rows, num_descs, descs_host, row_slot_host, row_pos_host, tokens_host);
    }
    try uploadStepInputs(state, total_rows, num_descs, descs_host, row_slot_host, row_pos_host, tokens_host);
    const long_ctx = anyLongRow(row_pos_host[0..total_rows]);
    const dsa_grid: u32 = if (state.capturing) dsaFixedGridBlocks(state) else computeDsaGrid(row_pos_host[0..total_rows]);
    try forwardBatchCore(state, total_rows, num_descs, long_ctx, dsa_grid, false);
}

fn decodeTailCore(
    state: *CoreState,
    hidden_ptr: [*]u16,
    rows: u32,
    out_tokens_dev: [*]u32,
) void {
    var start: u32 = 0;
    while (start < rows) : (start += config.LOGIT_CHUNK_ROWS) {
        const cr: u32 = @min(config.LOGIT_CHUNK_ROWS, rows - start);
        const src = hidden_ptr + @as(usize, start) * config.DIM;
        if (cr >= 8 and state.lt_handle != null) {
            const M128: u32 = roundUp(cr, 128);
            cuda.nc_quantize_bf16_to_mxfp8_swz(@ptrCast(src), null, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @intCast(cr), @intCast(M128), @intCast(config.DIM), state.stream);
            _ = cuda.nc_lt_mxfp8_f32(state.lt_handle, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @ptrCast(state.weights.lm_head.data.?), @ptrCast(state.weights.lm_head.scale.?), @ptrCast(state.logits_dev.?), @intCast(M128), @intCast(config.VOCAB_SIZE), @intCast(config.DIM), state.stream);
        } else {
            cuda.nc_linear_mxfp8_f32(
                @ptrCast(src),
                @ptrCast(state.weights.lm_head.data.?),
                @ptrCast(state.weights.lm_head.scale.?),
                @ptrCast(state.logits_dev.?),
                @intCast(cr),
                @intCast(config.VOCAB_SIZE),
                @intCast(config.DIM),
                state.stream,
            );
        }
        profMark(state, P_LMHEAD, 1);
        cuda.nc_argmax_multi(
            @ptrCast(state.logits_dev.?),
            @ptrCast(out_tokens_dev + start),
            @ptrCast(state.argmax_partial_vals_dev.?),
            @ptrCast(state.argmax_partial_ids_dev.?),
            @intCast(cr),
            @intCast(config.VOCAB_SIZE),
            64,
            state.stream,
        );
        profMark(state, P_ARGMAX, 1);
    }
}

fn computeArgmaxForRows(
    state: *CoreState,
    hidden_ptr: [*]u16,
    rows: u32,
    out_tokens_host: [*]u32,
    out_token_offset: u32,
) CoreError!void {
    decodeTailCore(state, hidden_ptr, rows, state.out_tokens_dev.?);
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
    const dst = out_tokens_host + @as(usize, out_token_offset);
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(dst), @ptrCast(state.out_tokens_dev.?), @as(usize, rows) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
    profMark(state, P_HOST, 0);
}

fn makeGraphKey(mode: u32, num_slots: u32, total_rows: u32, long_ctx: bool, tail: u32) u64 {
    return @as(u64, mode) |
        (@as(u64, num_slots) << 2) |
        (@as(u64, total_rows) << 10) |
        (@as(u64, if (long_ctx) @as(u64, 1) else @as(u64, 0)) << 18) |
        (@as(u64, tail) << 19);
}

fn findGraph(state: *const CoreState, key: u64) ?*anyopaque {
    var i: u32 = 0;
    while (i < state.graph_count) : (i += 1) {
        if (state.graph_keys[i] == key) return state.graph_execs[i];
    }
    return null;
}

fn storeGraph(state: *CoreState, key: u64, exec: ?*anyopaque) void {
    if (exec == null) return;
    var i: u32 = 0;
    while (i < state.graph_count) : (i += 1) {
        if (state.graph_keys[i] == key) {
            if (state.graph_execs[i]) |old| _ = cuda.cudaGraphExecDestroy(old);
            state.graph_execs[i] = exec;
            return;
        }
    }
    if (state.graph_count >= MAX_GRAPHS) return;
    state.graph_keys[state.graph_count] = key;
    state.graph_execs[state.graph_count] = exec;
    state.graph_count += 1;
}

fn captureTrunkGraph(
    state: *CoreState,
    num_slots: u32,
    total_rows: u32,
    long_ctx: bool,
) ?*anyopaque {
    if (cuda.cudaStreamSynchronize(state.stream) != 0) return null;
    if (cuda.cudaStreamBeginCapture(state.stream, 1) != 0) return null;
    state.capturing = true;
    if (total_rows >= FAST_M_THRESHOLD) {
        forwardBatchFastCore(state, total_rows, num_slots, long_ctx, dsaFixedGridBlocks(state), false, false, 0, 0, &.{}) catch {
            state.capturing = false;
            var g: ?*anyopaque = null;
            _ = cuda.cudaStreamEndCapture(state.stream, &g);
            if (g) |gg| _ = cuda.cudaGraphDestroy(gg);
            return null;
        };
    } else forwardBatchCore(state, total_rows, num_slots, long_ctx, dsaFixedGridBlocks(state), false) catch {
        state.capturing = false;
        var g: ?*anyopaque = null;
        _ = cuda.cudaStreamEndCapture(state.stream, &g);
        if (g) |gg| _ = cuda.cudaGraphDestroy(gg);
        return null;
    };
    decodeTailCore(state, state.final_hidden.?, total_rows, state.out_tokens_dev.?);
    state.capturing = false;
    var graph: ?*anyopaque = null;
    if (cuda.cudaStreamEndCapture(state.stream, &graph) != 0 or graph == null) return null;
    var exec: ?*anyopaque = null;
    if (cuda.cudaGraphInstantiateWithFlags(&exec, graph, 0) != 0 or exec == null) {
        _ = cuda.cudaGraphDestroy(graph);
        return null;
    }
    _ = cuda.cudaGraphDestroy(graph);
    return exec;
}

fn getOrCaptureTrunkGraph(
    state: *CoreState,
    num_slots: u32,
    total_rows: u32,
    long_ctx: bool,
) ?*anyopaque {
    const key = makeGraphKey(0, num_slots, total_rows, long_ctx, 0);
    if (findGraph(state, key)) |exec| return exec;
    const exec = captureTrunkGraph(state, num_slots, total_rows, long_ctx);
    if (exec) |e| storeGraph(state, key, e);
    return exec;
}

fn captureVerifyGraph(
    state: *CoreState,
    num_slots: u32,
    total_rows: u32,
    long_ctx: bool,
    dsa_grid: u32,
) ?*anyopaque {
    if (cuda.cudaStreamSynchronize(state.stream) != 0) return null;
    if (cuda.cudaStreamBeginCapture(state.stream, 1) != 0) return null;
    state.capturing = true;
    if (total_rows >= FAST_M_THRESHOLD) {
        forwardBatchFastCore(state, total_rows, num_slots, long_ctx, dsa_grid, true, false, 0, 0, &.{}) catch {
            state.capturing = false;
            var g: ?*anyopaque = null;
            _ = cuda.cudaStreamEndCapture(state.stream, &g);
            if (g) |gg| _ = cuda.cudaGraphDestroy(gg);
            return null;
        };
    } else forwardBatchCore(state, total_rows, num_slots, long_ctx, dsa_grid, true) catch {
        state.capturing = false;
        var g: ?*anyopaque = null;
        _ = cuda.cudaStreamEndCapture(state.stream, &g);
        if (g) |gg| _ = cuda.cudaGraphDestroy(gg);
        return null;
    };
    decodeTailCore(state, state.final_hidden.?, total_rows, state.verify_target_dev.?);
    state.capturing = false;
    var graph: ?*anyopaque = null;
    if (cuda.cudaStreamEndCapture(state.stream, &graph) != 0 or graph == null) return null;
    var exec: ?*anyopaque = null;
    if (cuda.cudaGraphInstantiateWithFlags(&exec, graph, 0) != 0 or exec == null) {
        _ = cuda.cudaGraphDestroy(graph);
        return null;
    }
    _ = cuda.cudaGraphDestroy(graph);
    return exec;
}

fn getOrCaptureVerifyGraph(
    state: *CoreState,
    num_slots: u32,
    total_rows: u32,
    long_ctx: bool,
    dsa_grid: u32,
) ?*anyopaque {
    const key = makeGraphKey(1, num_slots, total_rows, long_ctx, dsa_grid);
    if (findGraph(state, key)) |exec| return exec;
    const exec = captureVerifyGraph(state, num_slots, total_rows, long_ctx, dsa_grid);
    if (exec) |e| storeGraph(state, key, e);
    return exec;
}

fn captureDraftGraph(
    state: *CoreState,
    n: u32,
    K: u32,
    long_ctx: bool,
    dsa_grid: u32,
) ?*anyopaque {
    if (cuda.cudaStreamSynchronize(state.stream) != 0) return null;
    if (cuda.cudaStreamBeginCapture(state.stream, 1) != 0) return null;
    state.capturing = true;
    var d: u32 = 0;
    while (d < K) : (d += 1) {
        cuda.nc_mtp_build_draft_rows(@ptrCast(state.mtp_anchor_dev.?), @ptrCast(state.draft_tokens_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_pos_dev.?), @ptrCast(state.d_tokens_dev.?), @ptrCast(state.row_slot_dev.?), @ptrCast(state.row_pos_dev.?), @intCast(n), @intCast(d), state.stream);
        if (d == 0) {
            cuda.nc_gather_slot_hidden(@ptrCast(state.slot_mtp_hidden_ptrs_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_hidden_cur.?), @intCast(n), @intCast(config.DIM), state.stream);
        }
        mtpLayerForward(state, n, long_ctx, dsa_grid, d) catch {
            state.capturing = false;
            var g: ?*anyopaque = null;
            _ = cuda.cudaStreamEndCapture(state.stream, &g);
            if (g) |gg| _ = cuda.cudaGraphDestroy(gg);
            return null;
        };
        mtpDraftHead(state, n, d) catch {
            state.capturing = false;
            var g: ?*anyopaque = null;
            _ = cuda.cudaStreamEndCapture(state.stream, &g);
            if (g) |gg| _ = cuda.cudaGraphDestroy(gg);
            return null;
        };
    }
    state.capturing = false;
    var graph: ?*anyopaque = null;
    if (cuda.cudaStreamEndCapture(state.stream, &graph) != 0 or graph == null) return null;
    var exec: ?*anyopaque = null;
    if (cuda.cudaGraphInstantiateWithFlags(&exec, graph, 0) != 0 or exec == null) {
        _ = cuda.cudaGraphDestroy(graph);
        return null;
    }
    _ = cuda.cudaGraphDestroy(graph);
    return exec;
}

fn getOrCaptureDraftGraph(
    state: *CoreState,
    n: u32,
    K: u32,
    long_ctx: bool,
    dsa_grid: u32,
) ?*anyopaque {
    const key = makeGraphKey(2, n, K, long_ctx, dsa_grid);
    if (findGraph(state, key)) |exec| return exec;
    const exec = captureDraftGraph(state, n, K, long_ctx, dsa_grid);
    if (exec) |e| storeGraph(state, key, e);
    return exec;
}

fn computeTopkForRows(
    state: *CoreState,
    hidden_ptr: [*]u16,
    rows: u32,
    top_k: u32,
    out_ids_host: [*]u32,
    out_logits_host: [*]f32,
    out_lse_host: [*]f32,
    out_row_offset: u32,
) CoreError!void {
    var start: u32 = 0;
    while (start < rows) : (start += config.LOGIT_CHUNK_ROWS) {
        const cr: u32 = @min(config.LOGIT_CHUNK_ROWS, rows - start);
        const src = hidden_ptr + @as(usize, start) * config.DIM;
        if (cr >= 8 and state.lt_handle != null) {
            const M128: u32 = roundUp(cr, 128);
            cuda.nc_quantize_bf16_to_mxfp8_swz(@ptrCast(src), null, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @intCast(cr), @intCast(M128), @intCast(config.DIM), state.stream);
            _ = cuda.nc_lt_mxfp8_f32(state.lt_handle, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @ptrCast(state.weights.lm_head.data.?), @ptrCast(state.weights.lm_head.scale.?), @ptrCast(state.logits_dev.?), @intCast(M128), @intCast(config.VOCAB_SIZE), @intCast(config.DIM), state.stream);
        } else {
            cuda.nc_linear_mxfp8_f32(
                @ptrCast(src),
                @ptrCast(state.weights.lm_head.data.?),
                @ptrCast(state.weights.lm_head.scale.?),
                @ptrCast(state.logits_dev.?),
                @intCast(cr),
                @intCast(config.VOCAB_SIZE),
                @intCast(config.DIM),
                state.stream,
            );
        }
        profMark(state, P_LMHEAD, 1);
        cuda.nc_topk_lse(
            @ptrCast(state.logits_dev.?),
            @ptrCast(state.out_top_ids_dev.?),
            @ptrCast(state.out_top_logits_dev.?),
            @ptrCast(state.out_lse_dev.?),
            @intCast(cr),
            @intCast(config.VOCAB_SIZE),
            @intCast(top_k),
            state.stream,
        );
        profMark(state, P_ARGMAX, 1);
        try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
        const row0 = out_row_offset + start;
        const ids_dst = out_ids_host + @as(usize, row0) * top_k;
        const logits_dst = out_logits_host + @as(usize, row0) * top_k;
        const lse_dst = out_lse_host + @as(usize, row0);
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(ids_dst), @ptrCast(state.out_top_ids_dev.?), @as(usize, cr) * top_k * 4, cuda.MEMCPY_DEVICE_TO_HOST));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(logits_dst), @ptrCast(state.out_top_logits_dev.?), @as(usize, cr) * top_k * 4, cuda.MEMCPY_DEVICE_TO_HOST));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(lse_dst), @ptrCast(state.out_lse_dev.?), @as(usize, cr) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
        profMark(state, P_HOST, 0);
    }
}

fn gatherLastRow(state: *CoreState, final_hidden: [*]u16, last_chunk_rows: u32) CoreError!void {
    const src = final_hidden + @as(usize, last_chunk_rows - 1) * config.DIM;
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(state.gather_hidden_dev.?), @ptrCast(src), @as(usize, config.DIM) * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
}

fn replayTokens(state: *CoreState, slot_id: u32, tokens_host: []const u32, count: u32, start_pos: u32) CoreError!void {
    if (count == 0) return;
    const s = &state.slots[slot_id];
    var descs: [1]config.GdpSlotDesc = .{.{ .row0 = 0, .rows = @intCast(count), .start_pos = @intCast(start_pos), .pad = 0, .conv_state = @ptrCast(s.conv_state), .ssm_state = @ptrCast(s.ssm_state) }};
    var row_slot_host: [MAX_VERIFY_ROWS]u32 = undefined;
    var row_pos_host: [MAX_VERIFY_ROWS]u32 = undefined;
    var r: u32 = 0;
    while (r < count) : (r += 1) {
        row_slot_host[r] = slot_id;
        row_pos_host[r] = start_pos + r;
    }
    try forwardBatch(state, count, 1, descs[0..1], row_slot_host[0..count], row_pos_host[0..count], tokens_host[0..count]);
}

fn computeWeightsBytes() u64 {
    var total: u64 = 0;
    total += @as(u64, config.VOCAB_SIZE) * config.DIM * 2;
    total += @as(u64, config.VOCAB_SIZE) * config.DIM + @as(u64, config.VOCAB_SIZE) * (config.DIM / 32);
    total += 3 * 2;
    total += @as(u64, config.DIM) * 2;
    for (config.BLOCKS) |spec| {
        total += @as(u64, config.DIM) * 2;
        total += 3 * 3 * 2;
        if (spec.mixer == .gdp) {
            total += @as(u64, config.GDP_QKVG_DIM) * config.DIM + @as(u64, config.GDP_QKVG_DIM) * (config.DIM / 32);
            total += @as(u64, config.GDP_DB_DIM) * config.DIM * 2;
            total += @as(u64, config.DIM) * config.GDP_OUT_DIM + @as(u64, config.DIM) * (config.GDP_OUT_DIM / 32);
            total += @as(u64, config.GDP_CONV_DIM) * config.GDP_CONV_KERNEL * 2;
            total += @as(u64, config.GDP_HEADS) * 2 * 2;
            total += @as(u64, config.GDP_OUT_DIM) * 2;
        } else {
            total += @as(u64, config.SMQA_QKV_DIM) * config.DIM + @as(u64, config.SMQA_QKV_DIM) * (config.DIM / 32);
            total += @as(u64, config.DIM) * config.SMQA_Q_DIM + @as(u64, config.DIM) * (config.SMQA_Q_DIM / 32);
            total += @as(u64, config.DSA_Q_DIM) * config.DIM + @as(u64, config.DSA_Q_DIM) * (config.DIM / 32);
            total += @as(u64, config.DSA_KW_DIM) * config.DIM * 2;
            total += @as(u64, config.DIM) * 2 * 2 + @as(u64, config.DSA_HEAD_DIM) * 2 * 2;
        }
        if (spec.ffn != .none) {
            total += @as(u64, config.DIM) * 2;
            total += 3 * 3 * 2;
            if (spec.ffn == .dense) {
                total += @as(u64, config.DENSE_HIDDEN) * config.DIM + @as(u64, config.DENSE_HIDDEN) * (config.DIM / 32);
                total += @as(u64, config.DIM) * config.DENSE_HIDDEN + @as(u64, config.DIM) * (config.DENSE_HIDDEN / 32);
            } else {
                total += @as(u64, config.DIM) * 2;
                total += 3 * 2;
                total += @as(u64, config.MOE_EXPERTS) * config.DIM * 2;
                total += @as(u64, config.MOE_EXPERTS) * 4;
                total += @as(u64, config.MOE_LATENT_DIM) * config.DIM * 2;
                total += @as(u64, config.MOE_LATENT_DIM) * 2;
                total += @as(u64, config.DIM) * config.MOE_LATENT_DIM * 2;
                total += @as(u64, config.MOE_SHARED_HIDDEN) * config.DIM + @as(u64, config.MOE_SHARED_HIDDEN) * (config.DIM / 32);
                total += @as(u64, config.DIM) * config.MOE_SHARED_HIDDEN + @as(u64, config.DIM) * (config.MOE_SHARED_HIDDEN / 32);
                const per_expert: u64 = @as(u64, config.MOE_EXPERT_HIDDEN) * (config.MOE_LATENT_DIM / 2) +
                    @as(u64, config.MOE_EXPERT_HIDDEN) * (config.MOE_LATENT_DIM / 32) +
                    @as(u64, config.MOE_LATENT_DIM) * (config.MOE_EXPERT_HIDDEN / 2) +
                    @as(u64, config.MOE_LATENT_DIM) * (config.MOE_EXPERT_HIDDEN / 32);
                total += @as(u64, config.MOE_EXPERTS) * per_expert;
            }
        }
    }
    return total;
}

fn computeKvPagesUsed(state: *const CoreState) u32 {
    var pages: u32 = 0;
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        if (state.slots[i].active) {
            const p = (state.slots[i].seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
            pages += p * config.NUM_SMQA_LAYERS;
        }
    }
    return pages;
}

fn computeKvPagesTotal(state: *const CoreState) u32 {
    const p = (state.max_seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    return state.max_slots * config.NUM_SMQA_LAYERS * p;
}

fn asState(core: ?*abi.SfCore) ?*CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}
fn asConstState(core: ?*const abi.SfCore) ?*const CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

const CREATE_FLAG_DETERMINISTIC: u32 = 1;

fn probeCaps(device_index: u32, out_isa: ?*abi.SfIsaCaps, out_dev: ?*abi.SfDeviceCaps) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const isa = out_isa orelse return failThread(abi.SF_ERR_INVALID_ARG, "probe_caps NULL out_isa");
    const dev = out_dev orelse return failThread(abi.SF_ERR_INVALID_ARG, "probe_caps NULL out_dev");
    const st_isa = checkOutHeader(isa.struct_size, isa.abi_version, @sizeOf(abi.SfIsaCaps));
    if (st_isa != abi.SF_OK) return failThread(st_isa, "invalid SfIsaCaps header");
    const st_dev = checkOutHeader(dev.struct_size, dev.abi_version, @sizeOf(abi.SfDeviceCaps));
    if (st_dev != abi.SF_OK) return failThread(st_dev, "invalid SfDeviceCaps header");
    var count: c_int = 0;
    if (cuda.cudaGetDeviceCount(&count) != 0 or count <= 0) return failThread(abi.SF_ERR_BACKEND, "cudaGetDeviceCount failed");
    if (device_index >= @as(u32, @intCast(count))) return failThread(abi.SF_ERR_INVALID_ARG, "device_index out of range");
    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = abi.SF_BACKEND_CUDA;
    isa.arch_id = 121;
    isa.arch_variant = 1;
    isa.wave_size = 32;
    isa.feature_flags = abi.SF_ISA_FEAT_BF16_MMA | abi.SF_ISA_FEAT_FP8_MMA | abi.SF_ISA_FEAT_MXFP8 | abi.SF_ISA_FEAT_FP4_MMA | abi.SF_ISA_FEAT_ASYNC_COPY;
    dev.* = std.mem.zeroes(abi.SfDeviceCaps);
    dev.struct_size = @sizeOf(abi.SfDeviceCaps);
    dev.abi_version = abi.SF_ABI_VERSION;
    dev.device_index = device_index;
    var sm_count: c_int = 0;
    if (cuda.cudaDeviceGetAttribute(&sm_count, 16, @intCast(device_index)) == 0 and sm_count > 0) dev.sm_or_cu_count = @intCast(sm_count);
    var l2: c_int = 0;
    if (cuda.cudaDeviceGetAttribute(&l2, 38, @intCast(device_index)) == 0 and l2 > 0) dev.l2_bytes = @intCast(l2);
    dev.os_major = 7;
    dev.os_minor = 0;
    var free_mem: usize = 0;
    var total_mem: usize = 0;
    if (cuda.cudaMemGetInfo(&free_mem, &total_mem) == 0) dev.vram_bytes = @intCast(total_mem);
    dev.runtime_flags = abi.SF_DEV_FLAG_UNIFIED_MEMORY | abi.SF_DEV_FLAG_GRAPHS_SUPPORTED | abi.SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED;
    writeCStr(&dev.device_name, "NVIDIA GB10 (SM121a)");
    return abi.SF_OK;
}

fn coreCreate(params: ?*const abi.SfCoreCreateParams, out_core: ?*?*abi.SfCore) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const p = params orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_create NULL params");
    const out = out_core orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_create NULL out_core");
    if (p.struct_size < @sizeOf(abi.SfCoreCreateParams)) return failThread(abi.SF_ERR_INVALID_ARG, "SfCoreCreateParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failThread(abi.SF_ERR_ABI_MISMATCH, "ABI major version mismatch");
    if ((p.flags & ~CREATE_FLAG_DETERMINISTIC) != 0) return failThread(abi.SF_ERR_UNSUPPORTED, "unknown core_create flags");
    if (p.topology != null) {
        const topo = @as(*const abi.SfTopologyConfig, @ptrCast(p.topology));
        if (topo.tp_size > 1 or topo.pp_size > 1 or topo.ep_size > 1 or topo.world_size > 1) {
            return failThread(abi.SF_ERR_UNSUPPORTED, "multi-rank topology not supported");
        }
    }
    var count: c_int = 0;
    if (cuda.cudaGetDeviceCount(&count) != 0 or count <= 0) return failThread(abi.SF_ERR_BACKEND, "cudaGetDeviceCount failed");
    if (p.device_index >= @as(u32, @intCast(count))) return failThread(abi.SF_ERR_INVALID_ARG, "device_index out of range");
    const allocator = std.heap.c_allocator;
    const state = allocator.create(CoreState) catch return failThread(abi.SF_ERR_OUT_OF_MEMORY, "out of memory allocating SfCore");
    const req_slots = p.max_batch_slots;
    const max_slots: u32 = if (req_slots == 0) MAX_SLOTS else @min(req_slots, MAX_SLOTS);
    const req_seq = p.max_seq_len;
    const max_seq_len: u32 = if (req_seq == 0) 32768 else req_seq;
    state.* = .{
        .allocator = allocator,
        .max_slots = max_slots,
        .max_seq_len = max_seq_len,
        .device_index = p.device_index,
        .flags = p.flags,
        .allocs = std.array_list.Managed(?*anyopaque).init(allocator),
        .scratch_allocs = std.array_list.Managed(?*anyopaque).init(allocator),
    };
    if (cuda.cudaSetDevice(@intCast(p.device_index)) != 0) {
        state.allocs.deinit();
        state.scratch_allocs.deinit();
        allocator.destroy(state);
        return failThread(abi.SF_ERR_BACKEND, "cudaSetDevice failed");
    }
    var stream: cuda.Stream = null;
    if (cuda.cudaStreamCreate(&stream) != 0 or stream == null) {
        state.allocs.deinit();
        state.scratch_allocs.deinit();
        allocator.destroy(state);
        return failThread(abi.SF_ERR_BACKEND, "cudaStreamCreate failed");
    }
    state.stream = stream;
    var stream2: cuda.Stream = null;
    if (cuda.cudaStreamCreate(&stream2) != 0 or stream2 == null) {
        _ = cuda.cudaStreamDestroy(stream);
        state.allocs.deinit();
        state.scratch_allocs.deinit();
        allocator.destroy(state);
        return failThread(abi.SF_ERR_BACKEND, "cudaStreamCreate(stream2) failed");
    }
    state.stream2 = stream2;
    var ei: u32 = 0;
    while (ei < 40) : (ei += 1) {
        var fe: ?*anyopaque = null;
        if (cuda.cudaEventCreate(&fe) != 0 or fe == null) {
            var ci: u32 = 0;
            while (ci < ei) : (ci += 1) {
                if (state.moe_fork_evs[ci]) |ev| _ = cuda.cudaEventDestroy(ev);
                if (state.moe_join_evs[ci]) |ev| _ = cuda.cudaEventDestroy(ev);
            }
            _ = cuda.cudaStreamDestroy(stream2);
            _ = cuda.cudaStreamDestroy(stream);
            state.allocs.deinit();
            state.scratch_allocs.deinit();
            allocator.destroy(state);
            return failThread(abi.SF_ERR_BACKEND, "cudaEventCreate failed");
        }
        state.moe_fork_evs[ei] = fe;
        var je: ?*anyopaque = null;
        if (cuda.cudaEventCreate(&je) != 0 or je == null) {
            var ci: u32 = 0;
            while (ci <= ei) : (ci += 1) {
                if (state.moe_fork_evs[ci]) |ev| _ = cuda.cudaEventDestroy(ev);
                if (state.moe_join_evs[ci]) |ev| _ = cuda.cudaEventDestroy(ev);
            }
            _ = cuda.cudaStreamDestroy(stream2);
            _ = cuda.cudaStreamDestroy(stream);
            state.allocs.deinit();
            state.scratch_allocs.deinit();
            allocator.destroy(state);
            return failThread(abi.SF_ERR_BACKEND, "cudaEventCreate failed");
        }
        state.moe_join_evs[ei] = je;
    }
    out.* = @ptrCast(state);
    return abi.SF_OK;
}

fn readFdToDevice(fd: c_int, offset: i64, dst: [*]u8, bytes: usize, host_buf: []u8) bool {
    var done: usize = 0;
    while (done < bytes) {
        const n = @min(bytes - done, host_buf.len);
        const got = libc.pread(fd, host_buf.ptr, n, offset + @as(i64, @intCast(done)));
        if (got != @as(isize, @intCast(n))) return false;
        if (cuda.cudaMemcpy(@ptrCast(dst + done), @ptrCast(host_buf.ptr), n, cuda.MEMCPY_HOST_TO_DEVICE) != 0) return false;
        done += n;
    }
    return true;
}

fn loadPcaSidecar(state: *CoreState, model_dir: []const u8) void {
    var path_buf: [1024]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&path_buf, "{s}/sf_pca256.bin", .{model_dir}, 0) catch return;
    const fd = libc.open(path.ptr, 0, 0);
    if (fd < 0) return;
    defer _ = libc.close(fd);
    var header: [20]u8 = undefined;
    if (libc.pread(fd, &header, 20, 0) != 20) return;
    if (!std.mem.eql(u8, header[0..8], "SFPCA256")) return;
    const dim = std.mem.readInt(u32, header[8..12], .little);
    const rank = std.mem.readInt(u32, header[12..16], .little);
    const vocab = std.mem.readInt(u32, header[16..20], .little);
    if (dim != config.DIM or rank != config.PCA_RANK or vocab != config.VOCAB_SIZE) return;
    const v_bytes: usize = @as(usize, rank) * dim * 2;
    const u_bytes: usize = @as(usize, vocab) * rank;
    const s_bytes: usize = @as(usize, vocab) * 4;
    var raw: ?*anyopaque = null;
    if (cuda.cudaMalloc(&raw, v_bytes) != 0 or raw == null) return;
    state.allocs.append(raw) catch return;
    state.pca_vr = @ptrCast(@alignCast(raw.?));
    raw = null;
    if (cuda.cudaMalloc(&raw, u_bytes) != 0 or raw == null) return;
    state.allocs.append(raw) catch return;
    state.pca_u_fp8 = @ptrCast(raw.?);
    raw = null;
    if (cuda.cudaMalloc(&raw, s_bytes) != 0 or raw == null) return;
    state.allocs.append(raw) catch return;
    state.pca_u_scale = @ptrCast(@alignCast(raw.?));
    const allocator = state.allocator;
    const host_buf = allocator.alloc(u8, 8 * 1024 * 1024) catch return;
    defer allocator.free(host_buf);
    var off: i64 = 20;
    if (!readFdToDevice(fd, off, @ptrCast(state.pca_vr.?), v_bytes, host_buf)) return;
    off += @intCast(v_bytes);
    if (!readFdToDevice(fd, off, @ptrCast(state.pca_u_fp8.?), u_bytes, host_buf)) return;
    off += @intCast(u_bytes);
    if (!readFdToDevice(fd, off, @ptrCast(state.pca_u_scale.?), s_bytes, host_buf)) return;
    state.pca_enabled = true;
}

fn coreLoadWeights(core: ?*abi.SfCore, params: ?*const abi.SfWeightLoadParams) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_load_weights NULL core");
    const p = params orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "core_load_weights NULL params");
    if (p.struct_size < @sizeOf(abi.SfWeightLoadParams)) return failCore(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    if (p.flags != 0) return failCore(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.flags must be 0");
    if (p.model_dir == null) return failCore(state, abi.SF_ERR_INVALID_ARG, "model_dir is NULL");
    if (state.weights_loaded) return failCore(state, abi.SF_ERR_INVALID_ARG, "weights already loaded");
    const dir_ptr: [*:0]const u8 = @ptrCast(p.model_dir);
    const model_dir = std.mem.span(dir_ptr);
    state.weights = weights_mod.loadAll(model_dir, &state.allocs, state.stream) catch |err| {
        freeList(&state.allocs);
        return switch (err) {
            error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory loading weights"),
            error.Io => failCore(state, abi.SF_ERR_IO, "I/O error reading weights"),
            error.MissingTensor => failCore(state, abi.SF_ERR_WEIGHTS, "missing tensor in checkpoint"),
            error.BadTensor => failCore(state, abi.SF_ERR_WEIGHTS, "tensor shape/size mismatch"),
            error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error loading weights"),
        };
    };
    state.weights_loaded = true;
    allocateScratch(state) catch |err| {
        freeList(&state.scratch_allocs);
        freeList(&state.allocs);
        state.weights_loaded = false;
        return switch (err) {
            error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory allocating scratch"),
            error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error allocating scratch"),
            error.Invalid => failCore(state, abi.SF_ERR_INTERNAL, "invalid scratch allocation"),
        };
    };
    loadPcaSidecar(state, model_dir);
    state.lt_handle = cuda.nc_lt_create() orelse {
        freeList(&state.scratch_allocs);
        freeList(&state.allocs);
        state.weights_loaded = false;
        return failCore(state, abi.SF_ERR_BACKEND, "cuBLASLt init failed");
    };
    if (cuda.nc_lt_prewarm_all(state.lt_handle) != 0) {
        cuda.nc_lt_destroy(state.lt_handle);
        state.lt_handle = null;
        freeList(&state.scratch_allocs);
        freeList(&state.allocs);
        state.weights_loaded = false;
        return failCore(state, abi.SF_ERR_BACKEND, "cuBLASLt prewarm failed");
    }
    if (cuda.cudaStreamSynchronize(state.stream) != 0) return failCore(state, abi.SF_ERR_BACKEND, "CUDA stream sync failed after load");
    return abi.SF_OK;
}

fn coreDescribe(core: ?*const abi.SfCore, out_desc: ?*abi.SfModelDesc) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_describe NULL core");
    const desc = out_desc orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_describe NULL out_desc");
    const st = checkOutHeader(desc.struct_size, desc.abi_version, @sizeOf(abi.SfModelDesc));
    if (st != abi.SF_OK) return failThread(st, "invalid SfModelDesc header");
    desc.* = std.mem.zeroes(abi.SfModelDesc);
    desc.struct_size = @sizeOf(abi.SfModelDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.execution_kind = abi.SF_EXEC_CAUSAL_LM;
    desc.weight_format = abi.SF_FMT_MIXED;
    desc.physical_layers = config.N_BLOCKS;
    desc.execution_steps = config.N_BLOCKS;
    desc.vocab_size = config.VOCAB_SIZE;
    desc.max_seq_len = state.max_seq_len;
    desc.kv_page_tokens = KV_PAGE_TOKENS;
    desc.max_batch_slots = state.max_slots;
    desc.max_draft_width = MAX_DRAFT_WIDTH;
    desc.vision_placement = abi.SF_VISION_NONE;
    desc.state_flags = abi.SF_STATE_RECURRENT_SSM | abi.SF_STATE_RECURRENT_REPLAY | abi.SF_STATE_CONV_RING;
    desc.core_cap_flags = abi.SF_CORE_CAP_DETERMINISTIC | abi.SF_CORE_CAP_LOGITS_TOPK | abi.SF_CORE_CAP_BATCHED_PREFILL | abi.SF_CORE_CAP_IN_MODEL_MTP | abi.SF_CORE_CAP_SLOT_COW;
    desc.weights_bytes = computeWeightsBytes();
    desc.kv_pool_bytes = @as(u64, state.max_slots) * config.NUM_SMQA_LAYERS * state.max_seq_len * (config.KV_ROW_BYTES + config.IDX_ROW_BYTES);
    desc.recurrent_pool_bytes = @as(u64, state.max_slots) * (@as(u64, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2 + @as(u64, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4);
    desc.scratch_arena_bytes = state.scratch_bytes;
    writeCStr(&desc.model_id, "nemochonk-nano-95b-a7b-subframe");
    return abi.SF_OK;
}

const CAPABILITIES_JSON = "{\"backend\":\"cuda\",\"lang\":\"zig\",\"model_id\":\"nemochonk-nano-95b-a7b-subframe\",\"execution_kind\":\"causal_lm\",\"weight_format\":\"mixed_mxfp8_mxfp4\",\"mtp\":true,\"vision\":false}";

fn coreCapabilitiesJson(core: ?*const abi.SfCore, buf: ?[*]u8, buf_cap: usize, out_len: ?*usize) callconv(.c) abi.SfStatus {
    _ = asConstState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_capabilities_json NULL core");
    const len_out = out_len orelse return failThread(abi.SF_ERR_INVALID_ARG, "out_len is NULL");
    len_out.* = CAPABILITIES_JSON.len;
    const dst = buf orelse return failThread(abi.SF_ERR_BUFFER_TOO_SMALL, "capabilities buffer is NULL");
    if (buf_cap < CAPABILITIES_JSON.len + 1) return failThread(abi.SF_ERR_BUFFER_TOO_SMALL, "capabilities buffer too small");
    @memcpy(dst[0..CAPABILITIES_JSON.len], CAPABILITIES_JSON);
    dst[CAPABILITIES_JSON.len] = 0;
    return abi.SF_OK;
}

fn coreDestroy(core: ?*abi.SfCore) callconv(.c) void {
    const state = asState(core) orelse return;
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        if (state.slots[i].active) {
            slotFreeBuffers(state, i);
            state.slots[i].active = false;
        }
    }
    var gi: u32 = 0;
    while (gi < state.graph_count) : (gi += 1) {
        if (state.graph_execs[gi]) |e| _ = cuda.cudaGraphExecDestroy(e);
        state.graph_execs[gi] = null;
    }
    state.graph_count = 0;
    if (state.prof_events) |evs| {
        var pi: u32 = 0;
        while (pi < PROF_CAP) : (pi += 1) {
            if (evs[pi]) |ev| _ = cuda.cudaEventDestroy(ev);
        }
        state.allocator.free(evs[0..PROF_CAP]);
        state.prof_events = null;
    }
    if (state.lt_handle != null) cuda.nc_lt_destroy(state.lt_handle);
    freeList(&state.scratch_allocs);
    freeList(&state.allocs);
    var ei: u32 = 0;
    while (ei < 40) : (ei += 1) {
        if (state.moe_fork_evs[ei]) |ev| _ = cuda.cudaEventDestroy(ev);
        if (state.moe_join_evs[ei]) |ev| _ = cuda.cudaEventDestroy(ev);
    }
    if (state.stream2 != null) _ = cuda.cudaStreamDestroy(state.stream2);
    if (state.stream != null) _ = cuda.cudaStreamDestroy(state.stream);
    state.scratch_allocs.deinit();
    state.allocs.deinit();
    state.allocator.destroy(state);
}

fn coreLastError(core: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |state| return @ptrCast(&state.last_error);
    return @ptrCast(&g_thread_err);
}

fn slotAlloc(core: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_alloc NULL core");
    const out = out_slot_id orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_alloc NULL out_slot_id");
    if (!state.weights_loaded) return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((state.active_mask & bit) == 0) {
            slotAllocBuffers(state, i) catch |err| {
                slotFreeBuffers(state, i);
                return switch (err) {
                    error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory allocating slot state"),
                    error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error allocating slot state"),
                    error.Invalid => failCore(state, abi.SF_ERR_INTERNAL, "invalid slot allocation"),
                };
            };
            const s = &state.slots[i];
            s.active = true;
            s.seq_len = 0;
            s.pending_verify = 0;
            s.pending_count = 0;
            s.pending_pos = 0;
            s.snap_valid = false;
            s.snap_seq_len = 0;
            state.active_mask |= bit;
            out.* = i;
            return abi.SF_OK;
        }
    }
    return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots");
}

fn slotFree(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_free NULL core");
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    slotFreeBuffers(state, slot_id);
    const s = &state.slots[slot_id];
    s.active = false;
    s.seq_len = 0;
    s.pending_verify = 0;
    s.pending_count = 0;
    s.pending_pos = 0;
    s.snap_valid = false;
    s.snap_seq_len = 0;
    state.active_mask &= ~(@as(u32, 1) << @intCast(slot_id));
    return abi.SF_OK;
}

fn slotReset(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_reset NULL core");
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    slotResetState(state, slot_id) catch |err| {
        return switch (err) {
            error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error resetting slot state"),
            else => failCore(state, abi.SF_ERR_INTERNAL, "invalid slot reset"),
        };
    };
    return abi.SF_OK;
}

fn slotCloneCow(core: ?*abi.SfCore, src_slot_id: u32, prefix_tokens: u32, out_dst_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_clone_cow NULL core");
    const out = out_dst_slot_id orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_clone_cow NULL out_dst_slot_id");
    if (src_slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(src_slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_clone_cow src slot out of range or inactive");
    }
    const src = &state.slots[src_slot_id];
    if (prefix_tokens > src.seq_len) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_clone_cow prefix_tokens exceeds src seq_len");
    }
    if (prefix_tokens < src.seq_len) {
        return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_clone_cow partial prefix not replayable for recurrent SSM");
    }
    var dst_id: u32 = state.max_slots;
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((state.active_mask & bit) == 0) {
            dst_id = i;
            break;
        }
    }
    if (dst_id >= state.max_slots) return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "slot_clone_cow no free slots");
    slotCloneCowState(state, src_slot_id, prefix_tokens, dst_id) catch |err| {
        slotFreeBuffers(state, dst_id);
        return switch (err) {
            error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory cloning slot state"),
            error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error cloning slot state"),
            error.Invalid => failCore(state, abi.SF_ERR_INTERNAL, "invalid slot clone"),
        };
    };
    state.slots[dst_id].active = true;
    state.active_mask |= @as(u32, 1) << @intCast(dst_id);
    out.* = dst_id;
    return abi.SF_OK;
}

fn slotSnapshot(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_snapshot NULL core");
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    slotSnapshotState(state, slot_id) catch |err| {
        return switch (err) {
            error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error snapshotting slot state"),
            else => failCore(state, abi.SF_ERR_INTERNAL, "invalid slot snapshot"),
        };
    };
    return abi.SF_OK;
}

fn slotCommitBatch(
    core: ?*abi.SfCore,
    slot_ids: ?[*]const u32,
    accepted_tokens: ?[*]const u32,
    num_slots: u32,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_commit_batch NULL core");
    if (num_slots == 0) return abi.SF_OK;
    const ids = slot_ids orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_ids is NULL");
    const acc = accepted_tokens orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens is NULL");
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        if (id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(id))) == 0) {
            return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        var j: u32 = 0;
        while (j < i) : (j += 1) {
            if (ids[j] == id) return failCore(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
        }
        const s = &state.slots[id];
        if (s.pending_verify == 0) return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending verify");
        if (acc[i] > s.pending_verify) return failCore(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        if (!s.snap_valid) return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "missing verify snapshot");
        if (s.snap_seq_len > state.max_seq_len or acc[i] > state.max_seq_len - s.snap_seq_len) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const s = &state.slots[id];
        const accepted = acc[i];
        const snap_len = s.snap_seq_len;
        slotRestoreSnapshotState(state, id) catch return failCore(state, abi.SF_ERR_BACKEND, "CUDA error restoring verify snapshot");
        if (accepted > 0) {
            replayTokens(state, id, s.pending_tokens[0..@as(usize, accepted)], accepted, snap_len) catch {
                return failCore(state, abi.SF_ERR_BACKEND, "CUDA error replaying accepted tokens");
            };
        }
        s.seq_len = snap_len + accepted;
        s.pending_verify = 0;
        s.pending_count = 0;
        s.pending_pos = 0;
        s.snap_valid = false;
    }
    return abi.SF_OK;
}

fn slotRollback(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_rollback NULL core");
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    const s = &state.slots[slot_id];
    if (s.snap_valid) {
        slotRestoreSnapshotState(state, slot_id) catch |err| {
            return switch (err) {
                error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error restoring snapshot"),
                else => failCore(state, abi.SF_ERR_INTERNAL, "invalid rollback"),
            };
        };
    }
    s.pending_verify = 0;
    s.pending_count = 0;
    s.pending_pos = 0;
    s.snap_valid = false;
    return abi.SF_OK;
}

fn slotSpill(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_spill NULL core");
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_spill not supported");
}

fn slotRestore(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_restore NULL core");
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_restore not supported");
}

fn slotStats(core: ?*const abi.SfCore, out_stats: ?*abi.SfSlotStats) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_stats NULL core");
    const stats = out_stats orelse return failThread(abi.SF_ERR_INVALID_ARG, "slot_stats NULL out_stats");
    const st = checkOutHeader(stats.struct_size, stats.abi_version, @sizeOf(abi.SfSlotStats));
    if (st != abi.SF_OK) return failThread(st, "invalid SfSlotStats header");
    const active: u32 = @popCount(state.active_mask);
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = state.max_slots - active;
    stats.kv_pages_used = computeKvPagesUsed(state);
    stats.kv_pages_total = computeKvPagesTotal(state);
    stats.spilled_slots = 0;
    return abi.SF_OK;
}

fn prefillMtpCache(state: *CoreState, slot_id: u32, slot: *Slot, chunk_pos: u32, chunk_rows: u32, tok_slice: []const u32) CoreError!void {
    try uploadSlotPtrs(state);
    if (chunk_pos > 0) {
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.d_tokens_dev.?), @ptrCast(tok_slice.ptr), 4, cuda.MEMCPY_HOST_TO_DEVICE));
        var rs: [1]u32 = .{slot_id};
        var rp: [1]u32 = .{chunk_pos - 1};
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_slot_dev.?), @ptrCast(&rs), 4, cuda.MEMCPY_HOST_TO_DEVICE));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_pos_dev.?), @ptrCast(&rp), 4, cuda.MEMCPY_HOST_TO_DEVICE));
        try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(state.mtp_hidden_cur.?), @ptrCast(slot.mtp_hidden.?), @as(usize, config.DIM) * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
        var rp_host: [1]u32 = .{chunk_pos - 1};
        try mtpCacheOnlyForward(state, 1, rp_host[0..1], slot_id, chunk_pos - 1);
    }
    if (chunk_rows >= 2) {
        const nrows = chunk_rows - 1;
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.d_tokens_dev.?), @ptrCast(tok_slice.ptr + 1), @as(usize, nrows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
        var rs_buf: [MAX_CHUNK_ROWS]u32 = undefined;
        var rp_buf: [MAX_CHUNK_ROWS]u32 = undefined;
        var r: u32 = 0;
        while (r < nrows) : (r += 1) {
            rs_buf[r] = slot_id;
            rp_buf[r] = chunk_pos + r;
        }
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_slot_dev.?), @ptrCast(&rs_buf), @as(usize, nrows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.row_pos_dev.?), @ptrCast(&rp_buf), @as(usize, nrows) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
        try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(state.mtp_hidden_cur.?), @ptrCast(state.final_hidden.?), @as(usize, nrows) * config.DIM * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
        try mtpCacheOnlyForward(state, nrows, rp_buf[0..nrows], slot_id, chunk_pos);
    }
    const src = state.final_hidden.? + @as(usize, chunk_rows - 1) * config.DIM;
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(slot.mtp_hidden.?), @ptrCast(src), @as(usize, config.DIM) * 2, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
}

fn stepPrefill(
    state: *CoreState,
    in: *const abi.SfStepInput,
    out: *abi.SfStepOutput,
    flags: u32,
    top_k: u32,
) CoreError!void {
    const num_slots = in.num_slots;
    const slot_ids: [*]const u32 = @ptrCast(in.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(in.pos_offsets);
    const row_counts: [*]const u32 = @ptrCast(in.row_counts);
    const token_ids: [*]const u32 = @ptrCast(in.token_ids);
    const no_logits = (flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    const want_topk = (flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const all_rows = (flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
    const out_tokens_host: [*]u32 = if (!no_logits) @ptrCast(out.out_tokens) else undefined;
    const out_ids_host: [*]u32 = if (want_topk and !no_logits) @ptrCast(out.out_top_ids) else undefined;
    const out_logits_host: [*]f32 = if (want_topk and !no_logits) @ptrCast(out.out_top_logits) else undefined;
    const out_lse_host: [*]f32 = if (want_topk and !no_logits) @ptrCast(out.out_row_lse) else undefined;

    var cursor: u32 = 0;
    var row_offset_base: u32 = 0;
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = slot_ids[i];
        const pos = pos_offsets[i];
        const rc = row_counts[i];
        const slot = &state.slots[id];
        var chunk_start: u32 = 0;
        var last_chunk_rows: u32 = 0;
        while (chunk_start < rc) : (chunk_start += MAX_CHUNK_ROWS) {
            const chunk_rows: u32 = @min(MAX_CHUNK_ROWS, rc - chunk_start);
            const chunk_pos = pos + chunk_start;
            var descs: [1]config.GdpSlotDesc = .{.{ .row0 = 0, .rows = @intCast(chunk_rows), .start_pos = @intCast(chunk_pos), .pad = 0, .conv_state = @ptrCast(slot.conv_state), .ssm_state = @ptrCast(slot.ssm_state) }};
            var row_slot_host: [MAX_CHUNK_ROWS]u32 = undefined;
            var row_pos_host: [MAX_CHUNK_ROWS]u32 = undefined;
            var r: u32 = 0;
            while (r < chunk_rows) : (r += 1) {
                row_slot_host[r] = id;
                row_pos_host[r] = chunk_pos + r;
            }
            const tok_slice = token_ids[cursor + chunk_start .. cursor + chunk_start + chunk_rows];
            try forwardBatch(state, chunk_rows, 1, descs[0..1], row_slot_host[0..chunk_rows], row_pos_host[0..chunk_rows], tok_slice);
            slot.seq_len = chunk_pos + chunk_rows;
            last_chunk_rows = chunk_rows;
            try prefillMtpCache(state, id, slot, chunk_pos, chunk_rows, tok_slice);
            if (!no_logits and want_topk and all_rows) {
                try computeTopkForRows(state, state.final_hidden.?, chunk_rows, top_k, out_ids_host, out_logits_host, out_lse_host, row_offset_base + chunk_start);
            }
        }
        if (!no_logits) {
            if (want_topk and all_rows) {
                out_tokens_host[i] = out_ids_host[@as(usize, row_offset_base + rc - 1) * top_k];
            } else if (want_topk) {
                try gatherLastRow(state, state.final_hidden.?, last_chunk_rows);
                try computeTopkForRows(state, state.gather_hidden_dev.?, 1, top_k, out_ids_host, out_logits_host, out_lse_host, i);
                out_tokens_host[i] = out_ids_host[@as(usize, i) * top_k];
            } else {
                try gatherLastRow(state, state.final_hidden.?, last_chunk_rows);
                try computeArgmaxForRows(state, state.gather_hidden_dev.?, 1, out_tokens_host, i);
            }
        }
        row_offset_base += rc;
        cursor += rc;
    }
}


fn mtpLayerForward(state: *CoreState, n_rows: u32, long_ctx: bool, dsa_grid: u32, depth: u32) CoreError!void {
    const mtp = &state.weights.mtp;
    cuda.nc_embed_wide_init(@ptrCast(state.d_tokens_dev.?), @ptrCast(state.weights.tok_embeddings.?), @ptrCast(state.mtp_embed.?), @intCast(n_rows), @intCast(config.DIM), 1, state.stream);
    cuda.nc_mtp_concat_norms(@ptrCast(state.mtp_embed.?), @ptrCast(state.mtp_hidden_cur.?), @ptrCast(mtp.mtp_norm_e.?), @ptrCast(mtp.mtp_norm_h.?), @ptrCast(state.mtp_concat.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.mtp_concat.?), @ptrCast(mtp.mtp_linear.data.?), @ptrCast(mtp.mtp_linear.scale.?), @ptrCast(state.mtp_res.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.MTP_LINEAR_K), state.stream);
    cuda.nc_rmsnorm(@ptrCast(state.mtp_res.?), @ptrCast(mtp.attn_norm.?), @ptrCast(state.normed_a.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_rmsnorm(@ptrCast(state.mtp_res.?), @ptrCast(mtp.shortcut_norm.?), @ptrCast(state.normed_b.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_layernorm(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.idx_q_norm_w.?), @ptrCast(mtp.smqa.idx_q_norm_b.?), @ptrCast(state.idx_q_norm.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.DIM), config.DSA_NORM_EPS, state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.idx_q_norm.?), @ptrCast(mtp.smqa.idx_wq_b.data.?), @ptrCast(mtp.smqa.idx_wq_b.scale.?), @ptrCast(state.idx_q_raw.?), @intCast(n_rows), @intCast(config.DSA_Q_DIM), @intCast(config.DIM), state.stream);
    cuda.nc_linear_bf16_bf16(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.idx_wk_wproj.data.?), @ptrCast(state.idx_kw_raw.?), @intCast(n_rows), @intCast(config.DSA_KW_DIM), @intCast(config.DIM), state.stream);
    cuda.nc_layernorm(@ptrCast(state.idx_kw_raw.?), @ptrCast(mtp.smqa.idx_k_norm_w.?), @ptrCast(mtp.smqa.idx_k_norm_b.?), @ptrCast(state.idx_k_norm.?), @intCast(n_rows), @intCast(config.DSA_HEAD_DIM), @intCast(config.DSA_KW_DIM), config.DSA_NORM_EPS, state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.wqkv.data.?), @ptrCast(mtp.smqa.wqkv.scale.?), @ptrCast(state.smqa_qkv.?), @intCast(n_rows), @intCast(config.SMQA_QKV_DIM), @intCast(config.DIM), state.stream);
    cuda.nc_dsa_indexer_prep_cache(@ptrCast(state.idx_q_raw.?), @ptrCast(state.idx_k_norm.?), @ptrCast(state.idx_kw_raw.? + @as(usize, config.DSA_HEAD_DIM)), @intCast(config.DSA_KW_DIM), @ptrCast(state.idx_q_fp8.?), @ptrCast(state.idx_weights.?), @ptrCast(state.slot_idx_ptrs_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), @intCast(config.DSA_HEADS), state.stream);
    if (long_ctx) runDsaLongRowsDevice(state, n_rows, config.MTP_LAYER_IDX, dsa_grid);
    cuda.nc_sparse_mqa_write_kv(@ptrCast(state.smqa_qkv.?), @ptrCast(state.slot_kv_ptrs_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), state.stream);
    cuda.nc_sparse_mqa_attn(@ptrCast(state.smqa_qkv.?), @ptrCast(state.slot_kv_ptrs_dev.?), @ptrCast(state.idx_topk.?), @ptrCast(state.smqa_attn_out.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), @intCast(config.SMQA_HEADS), @intCast(config.DSA_TOPK), state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.smqa_attn_out.?), @ptrCast(mtp.smqa.wo.data.?), @ptrCast(mtp.smqa.wo.scale.?), @ptrCast(state.mixer_out.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.SMQA_Q_DIM), state.stream);

    cuda.nc_add_rmsnorm(@ptrCast(state.mixer_out.?), @ptrCast(state.mtp_res.?), @ptrCast(mtp.ffn_norm.?), @ptrCast(state.normed_ffn.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    const ev_idx: usize = 28 + @as(usize, @intCast(depth));
    if (!state.prof_active) {
        _ = cuda.cudaEventRecord(state.moe_fork_evs[ev_idx], state.stream);
        _ = cuda.cudaStreamWaitEvent(state.stream2, state.moe_fork_evs[ev_idx], 0);
    }
    const shared_stream: cuda.Stream = state.stream;
    const routed_stream: cuda.Stream = if (!state.prof_active) state.stream2 else state.stream;
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.normed_ffn.?), @ptrCast(mtp.moe.shared_w1.data.?), @ptrCast(mtp.moe.shared_w1.scale.?), @ptrCast(state.shared_inter.?), @intCast(n_rows), @intCast(config.MOE_SHARED_HIDDEN), @intCast(config.DIM), shared_stream);
    cuda.nc_clamped_relu2(@ptrCast(state.shared_inter.?), @ptrCast(state.shared_inter.?), @as(i64, @intCast(n_rows)) * @as(i64, config.MOE_SHARED_HIDDEN), config.CLAMP_SCALE, shared_stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.shared_inter.?), @ptrCast(mtp.moe.shared_w2.data.?), @ptrCast(mtp.moe.shared_w2.scale.?), @ptrCast(state.shared_out.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.MOE_SHARED_HIDDEN), shared_stream);
    cuda.nc_linear_bf16_bf16(@ptrCast(state.normed_b.?), @ptrCast(mtp.moe.routed_down.data.?), @ptrCast(state.moe_latent_in.?), @intCast(n_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.DIM), routed_stream);
    cuda.nc_linear_bf16_f32(@ptrCast(state.normed_b.?), @ptrCast(mtp.moe.gate_weight.data.?), @ptrCast(state.moe_router_logits.?), @intCast(n_rows), @intCast(config.MOE_EXPERTS), @intCast(config.DIM), routed_stream);
    cuda.nc_sigmoid_bias_topk(@ptrCast(state.moe_router_logits.?), @ptrCast(mtp.moe.router_biases.?), @ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_topk_weights.?), @intCast(n_rows), @intCast(config.MOE_EXPERTS), @intCast(config.MOE_TOPK), config.MOE_ROUTED_SCALE, 0, routed_stream);
    const total_assign: u32 = n_rows * config.MOE_TOPK;
    const max_active: u32 = @min(config.MOE_EXPERTS, total_assign);
    cuda.nc_moe_dispatch_fused(@ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_topk_weights.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_group_cursor.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_slot.?), @ptrCast(state.moe_group_weight.?), @ptrCast(state.moe_active_experts.?), @intCast(total_assign), @intCast(config.MOE_TOPK), @intCast(config.MOE_EXPERTS), @intCast(max_active), routed_stream);
    cuda.nc_moe_w1_grouped(@ptrCast(state.moe_latent_in.?), @ptrCast(mtp.moe.experts.w1_data.?), @ptrCast(mtp.moe.experts.w1_scale.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_active_experts.?), @ptrCast(state.moe_inter.?), @intCast(n_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.MOE_EXPERT_HIDDEN), config.CLAMP_SCALE, @intCast(config.MOE_EXPERTS), @intCast(max_active), routed_stream);
    const use_w2_mask = total_assign > 80;
    if (use_w2_mask) cuda.nc_moe_w2_masks(@ptrCast(state.moe_inter.?), @ptrCast(state.moe_w2_mask.?), @intCast(total_assign), @intCast(config.MOE_EXPERT_HIDDEN), routed_stream);
    cuda.nc_moe_w2_grouped(@ptrCast(state.moe_inter.?), if (use_w2_mask) @ptrCast(state.moe_w2_mask.?) else null, @ptrCast(mtp.moe.experts.w2_data.?), @ptrCast(mtp.moe.experts.w2_scale.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_slot.?), @ptrCast(state.moe_group_weight.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_active_experts.?), @ptrCast(state.moe_assign_out.?), @intCast(n_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.MOE_EXPERT_HIDDEN), @intCast(config.MOE_EXPERTS), @intCast(max_active), routed_stream);
    cuda.nc_moe_reduce_topk(@ptrCast(state.moe_assign_out.?), @ptrCast(state.moe_accum_f32.?), @intCast(n_rows), @intCast(config.MOE_LATENT_DIM), @intCast(config.MOE_TOPK), routed_stream);
    cuda.nc_f32_to_bf16(@ptrCast(state.moe_accum_f32.?), @ptrCast(state.moe_latent_o.?), @as(i64, @intCast(n_rows)) * @as(i64, config.MOE_LATENT_DIM), routed_stream);
    cuda.nc_rmsnorm(@ptrCast(state.moe_latent_o.?), @ptrCast(mtp.moe.routed_norm.?), @ptrCast(state.moe_latent_n.?), @intCast(n_rows), @intCast(config.MOE_LATENT_DIM), config.NORM_EPS, routed_stream);
    cuda.nc_linear_bf16_bf16(@ptrCast(state.moe_latent_n.?), @ptrCast(mtp.moe.routed_up.data.?), @ptrCast(state.routed_out.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.MOE_LATENT_DIM), routed_stream);
    if (!state.prof_active) {
        _ = cuda.cudaEventRecord(state.moe_join_evs[ev_idx], state.stream2);
        _ = cuda.cudaStreamWaitEvent(state.stream, state.moe_join_evs[ev_idx], 0);
    }

    cuda.nc_add2_rmsnorm(@ptrCast(state.routed_out.?), @ptrCast(state.shared_out.?), @ptrCast(state.mtp_res.?), @ptrCast(mtp.mtp_norm.?), @ptrCast(state.mtp_hidden_cur.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    profMark(state, P_MTP_DRAFT, 1);
}

fn mtpCacheOnlyForwardFast(state: *CoreState, n_rows: u32, row_pos_host: []const u32, slot_id: u32, base_pos: u32) CoreError!void {
    const mtp = &state.weights.mtp;
    const lt = state.lt_handle orelse return error.Invalid;
    const M128: u32 = roundUp(n_rows, 128);
    const M256: u32 = roundUp(n_rows, 256);
    cuda.nc_embed_wide_init(@ptrCast(state.d_tokens_dev.?), @ptrCast(state.weights.tok_embeddings.?), @ptrCast(state.mtp_embed.?), @intCast(n_rows), @intCast(config.DIM), 1, state.stream);
    cuda.nc_mtp_concat_norms(@ptrCast(state.mtp_embed.?), @ptrCast(state.mtp_hidden_cur.?), @ptrCast(mtp.mtp_norm_e.?), @ptrCast(mtp.mtp_norm_h.?), @ptrCast(state.mtp_concat.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_quantize_bf16_to_mxfp8_swz(@ptrCast(state.mtp_concat.?), null, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @intCast(n_rows), @intCast(M128), @intCast(config.MTP_LINEAR_K), state.stream);
    try ltCheck(cuda.nc_lt_mxfp8_bf16(lt, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @ptrCast(mtp.mtp_linear.data.?), @ptrCast(mtp.mtp_linear.scale.?), @ptrCast(state.mtp_res.?), @intCast(M128), @intCast(config.DIM), @intCast(config.MTP_LINEAR_K), state.stream));
    cuda.nc_rmsnorm(@ptrCast(state.mtp_res.?), @ptrCast(mtp.attn_norm.?), @ptrCast(state.normed_a.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_layernorm_quantize_fast(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.idx_q_norm_w.?), @ptrCast(mtp.smqa.idx_q_norm_b.?), @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.DIM), config.DSA_NORM_EPS, state.stream);
    try ltCheck(cuda.nc_lt_mxfp8_bf16(lt, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @ptrCast(mtp.smqa.idx_wq_b.data.?), @ptrCast(mtp.smqa.idx_wq_b.scale.?), @ptrCast(state.idx_q_raw.?), @intCast(M128), @intCast(config.DSA_Q_DIM), @intCast(config.DIM), state.stream));
    try ltCheck(cuda.nc_lt_bf16_bf16(lt, @ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.idx_wk_wproj.data.?), @ptrCast(state.idx_kw_raw.?), @intCast(M256), @intCast(config.DSA_KW_DIM), @intCast(config.DIM), state.stream));
    cuda.nc_layernorm(@ptrCast(state.idx_kw_raw.?), @ptrCast(mtp.smqa.idx_k_norm_w.?), @ptrCast(mtp.smqa.idx_k_norm_b.?), @ptrCast(state.idx_k_norm.?), @intCast(n_rows), @intCast(config.DSA_HEAD_DIM), @intCast(config.DSA_KW_DIM), config.DSA_NORM_EPS, state.stream);
    cuda.nc_quantize_bf16_to_mxfp8_swz(@ptrCast(state.normed_a.?), null, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @intCast(n_rows), @intCast(M128), @intCast(config.DIM), state.stream);
    try ltCheck(cuda.nc_lt_mxfp8_bf16(lt, @ptrCast(state.act_fp8.?), @ptrCast(state.act_scale.?), @ptrCast(mtp.smqa.wqkv.data.?), @ptrCast(mtp.smqa.wqkv.scale.?), @ptrCast(state.smqa_qkv.?), @intCast(M128), @intCast(config.SMQA_QKV_DIM), @intCast(config.DIM), state.stream));
    cuda.nc_dsa_indexer_prep_cache(@ptrCast(state.idx_q_raw.?), @ptrCast(state.idx_k_norm.?), @ptrCast(state.idx_kw_raw.? + @as(usize, config.DSA_HEAD_DIM)), @intCast(config.DSA_KW_DIM), @ptrCast(state.idx_q_fp8.?), @ptrCast(state.idx_weights.?), @ptrCast(state.slot_idx_ptrs_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), @intCast(config.DSA_HEADS), state.stream);
    if (anyLongRow(row_pos_host[0..n_rows])) {
        try runDsaLongRowsFast(state, n_rows, row_pos_host[0..n_rows], slot_id, config.MTP_LAYER_IDX, base_pos);
    }
    cuda.nc_sparse_mqa_write_kv(@ptrCast(state.smqa_qkv.?), @ptrCast(state.slot_kv_ptrs_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), state.stream);
}

fn mtpCacheOnlyForward(state: *CoreState, n_rows: u32, row_pos_host: []const u32, slot_id: u32, base_pos: u32) CoreError!void {
    if (n_rows > config.MAX_SLOW_ROWS) {
        return mtpCacheOnlyForwardFast(state, n_rows, row_pos_host, slot_id, base_pos);
    }
    const long_ctx = anyLongRow(row_pos_host[0..n_rows]);
    const dsa_grid = computeDsaGrid(row_pos_host[0..n_rows]);
    return mtpCacheOnlyForwardDecode(state, n_rows, long_ctx, dsa_grid);
}

fn mtpCacheOnlyForwardDecode(state: *CoreState, n_rows: u32, long_ctx: bool, dsa_grid: u32) CoreError!void {
    const mtp = &state.weights.mtp;
    cuda.nc_embed_wide_init(@ptrCast(state.d_tokens_dev.?), @ptrCast(state.weights.tok_embeddings.?), @ptrCast(state.mtp_embed.?), @intCast(n_rows), @intCast(config.DIM), 1, state.stream);
    cuda.nc_mtp_concat_norms(@ptrCast(state.mtp_embed.?), @ptrCast(state.mtp_hidden_cur.?), @ptrCast(mtp.mtp_norm_e.?), @ptrCast(mtp.mtp_norm_h.?), @ptrCast(state.mtp_concat.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.mtp_concat.?), @ptrCast(mtp.mtp_linear.data.?), @ptrCast(mtp.mtp_linear.scale.?), @ptrCast(state.mtp_res.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.MTP_LINEAR_K), state.stream);
    cuda.nc_rmsnorm(@ptrCast(state.mtp_res.?), @ptrCast(mtp.attn_norm.?), @ptrCast(state.normed_a.?), @intCast(n_rows), @intCast(config.DIM), config.NORM_EPS, state.stream);
    cuda.nc_layernorm(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.idx_q_norm_w.?), @ptrCast(mtp.smqa.idx_q_norm_b.?), @ptrCast(state.idx_q_norm.?), @intCast(n_rows), @intCast(config.DIM), @intCast(config.DIM), config.DSA_NORM_EPS, state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.idx_q_norm.?), @ptrCast(mtp.smqa.idx_wq_b.data.?), @ptrCast(mtp.smqa.idx_wq_b.scale.?), @ptrCast(state.idx_q_raw.?), @intCast(n_rows), @intCast(config.DSA_Q_DIM), @intCast(config.DIM), state.stream);
    cuda.nc_linear_bf16_bf16(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.idx_wk_wproj.data.?), @ptrCast(state.idx_kw_raw.?), @intCast(n_rows), @intCast(config.DSA_KW_DIM), @intCast(config.DIM), state.stream);
    cuda.nc_layernorm(@ptrCast(state.idx_kw_raw.?), @ptrCast(mtp.smqa.idx_k_norm_w.?), @ptrCast(mtp.smqa.idx_k_norm_b.?), @ptrCast(state.idx_k_norm.?), @intCast(n_rows), @intCast(config.DSA_HEAD_DIM), @intCast(config.DSA_KW_DIM), config.DSA_NORM_EPS, state.stream);
    cuda.nc_linear_mxfp8_bf16(@ptrCast(state.normed_a.?), @ptrCast(mtp.smqa.wqkv.data.?), @ptrCast(mtp.smqa.wqkv.scale.?), @ptrCast(state.smqa_qkv.?), @intCast(n_rows), @intCast(config.SMQA_QKV_DIM), @intCast(config.DIM), state.stream);
    cuda.nc_dsa_indexer_prep_cache(@ptrCast(state.idx_q_raw.?), @ptrCast(state.idx_k_norm.?), @ptrCast(state.idx_kw_raw.? + @as(usize, config.DSA_HEAD_DIM)), @intCast(config.DSA_KW_DIM), @ptrCast(state.idx_q_fp8.?), @ptrCast(state.idx_weights.?), @ptrCast(state.slot_idx_ptrs_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), @intCast(config.DSA_HEADS), state.stream);
    if (long_ctx) runDsaLongRowsDevice(state, n_rows, config.MTP_LAYER_IDX, dsa_grid);
    cuda.nc_sparse_mqa_write_kv(@ptrCast(state.smqa_qkv.?), @ptrCast(state.slot_kv_ptrs_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.row_slot_dev.?), @intCast(n_rows), @intCast(state.max_seq_len), @intCast(config.MTP_LAYER_IDX), @intCast(config.NUM_SMQA_LAYERS), state.stream);
}

fn mtpDraftHead(state: *CoreState, n_rows: u32, depth: u32) CoreError!void {
    const out_tok = state.draft_tokens_dev.? + @as(usize, depth) * n_rows;
    if (state.pca_enabled) {
        cuda.nc_linear_bf16_f32(@ptrCast(state.mtp_hidden_cur.?), @ptrCast(state.pca_vr.?), @ptrCast(state.pca_h_proj.?), @intCast(n_rows), @intCast(config.PCA_RANK), @intCast(config.DIM), state.stream);
        cuda.nc_pca_scores(@ptrCast(state.pca_h_proj.?), @ptrCast(state.pca_u_fp8.?), @ptrCast(state.pca_u_scale.?), @ptrCast(state.pca_approx.?), @intCast(n_rows), @intCast(config.VOCAB_SIZE), @intCast(config.PCA_RANK), state.stream);
        cuda.nc_pca_select_topk(@ptrCast(state.pca_approx.?), @ptrCast(state.pca_short_ids.?), @intCast(n_rows), @intCast(config.VOCAB_SIZE), @intCast(config.PCA_SHORTLIST), @ptrCast(state.pca_sort_in_vals_dev.?), @ptrCast(state.pca_sort_keys_dev.?), @ptrCast(state.pca_sort_vals_dev.?), @ptrCast(state.pca_topk_temp_dev.?), 4 * 1024 * 1024, state.stream);
        cuda.nc_lm_head_shortlist(@ptrCast(state.mtp_hidden_cur.?), @ptrCast(state.weights.lm_head.data.?), @ptrCast(state.weights.lm_head.scale.?), @ptrCast(state.pca_short_ids.?), @ptrCast(state.pca_short_logits.?), @intCast(n_rows), @intCast(config.PCA_SHORTLIST), @intCast(config.DIM), state.stream);
        cuda.nc_shortlist_argmax(@ptrCast(state.pca_short_ids.?), @ptrCast(state.pca_short_logits.?), @ptrCast(out_tok), @intCast(n_rows), @intCast(config.PCA_SHORTLIST), state.stream);
    } else {
        cuda.nc_linear_mxfp8_f32(@ptrCast(state.mtp_hidden_cur.?), @ptrCast(state.weights.lm_head.data.?), @ptrCast(state.weights.lm_head.scale.?), @ptrCast(state.logits_dev.?), @intCast(n_rows), @intCast(config.VOCAB_SIZE), @intCast(config.DIM), state.stream);
        cuda.nc_argmax(@ptrCast(state.logits_dev.?), @ptrCast(out_tok), @intCast(n_rows), @intCast(config.VOCAB_SIZE), state.stream);
    }
    profMark(state, P_MTP_HEAD, 1);
}

fn runPlainDecode(
    state: *CoreState,
    num_slots: u32,
    slot_ids: [*]const u32,
    pos_offsets: [*]const u32,
    token_ids: [*]const u32,
    out_tokens_host: [*]u32,
    flags: u32,
    top_k: u32,
) CoreError!void {
    _ = flags;
    _ = top_k;
    var descs: [MAX_SLOTS]config.GdpSlotDesc = undefined;
    var row_slot_host: [MAX_SLOTS]u32 = undefined;
    var row_pos_host: [MAX_SLOTS]u32 = undefined;
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = slot_ids[i];
        const pos = pos_offsets[i];
        const slot = &state.slots[id];
        descs[i] = .{ .row0 = @intCast(i), .rows = 1, .start_pos = @intCast(pos), .pad = 0, .conv_state = @ptrCast(slot.conv_state), .ssm_state = @ptrCast(slot.ssm_state) };
        row_slot_host[i] = id;
        row_pos_host[i] = pos;
    }
    try uploadStepInputs(state, num_slots, num_slots, descs[0..num_slots], row_slot_host[0..num_slots], row_pos_host[0..num_slots], token_ids[0..num_slots]);
    const long_ctx = anyLongRow(row_pos_host[0..num_slots]);
    var launched = false;
    if (!state.prof_active) {
        if (getOrCaptureTrunkGraph(state, num_slots, num_slots, long_ctx)) |exec| {
            if (cuda.cudaGraphLaunch(exec, state.stream) == 0) {
                state.last_graphs_replayed = 1;
                launched = true;
            }
        }
    }
    if (launched) {
        try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(out_tokens_host), @ptrCast(state.out_tokens_dev.?), @as(usize, num_slots) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
    } else {
        if (num_slots >= FAST_M_THRESHOLD) {
            try forwardBatchFastCore(state, num_slots, num_slots, long_ctx, computeDsaGrid(row_pos_host[0..num_slots]), false, false, 0, 0, &.{});
        } else {
            try forwardBatchCore(state, num_slots, num_slots, long_ctx, computeDsaGrid(row_pos_host[0..num_slots]), false);
        }
        try computeArgmaxForRows(state, state.final_hidden.?, num_slots, out_tokens_host, 0);
    }
    i = 0;
    while (i < num_slots) : (i += 1) {
        state.slots[slot_ids[i]].seq_len += 1;
    }
}

fn stepDecodeMtp(
    state: *CoreState,
    in: *const abi.SfStepInput,
    out: *abi.SfStepOutput,
    flags: u32,
    top_k: u32,
) CoreError!void {
    const n = in.num_slots;
    const slot_ids: [*]const u32 = @ptrCast(in.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(in.pos_offsets);
    const token_ids: [*]const u32 = @ptrCast(in.token_ids);
    const out_tokens_host: [*]u32 = @ptrCast(out.out_tokens);
    const out_acc_host: [*]u32 = @ptrCast(out.out_accepted_counts.?);
    const want_topk = (flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    _ = want_topk;
    const base_k: u32 = 3;
    const max_emit_cap: u32 = out.out_tokens_cap / n;
    const k_cap: u32 = if (max_emit_cap >= 1) @min(config.MTP_MAX_DRAFT, max_emit_cap - 1) else 0;
    var seq_cap: u32 = 0xFFFFFFFF;
    var max_pos: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const pos = pos_offsets[i];
        if (pos > max_pos) max_pos = pos;
        const rem = state.max_seq_len - pos;
        if (rem <= 1) seq_cap = 0 else if (rem - 1 < seq_cap) seq_cap = rem - 1;
    }
    const K: u32 = @min(base_k, @min(k_cap, seq_cap));
    if (K == 0) {
        try runPlainDecode(state, n, slot_ids, pos_offsets, token_ids, out_tokens_host, flags, top_k);
        i = 0;
        while (i < n) : (i += 1) out_acc_host[i] = 1;
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(slot_ids), @as(usize, n) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
        cuda.nc_gather_hidden_to_slots(@ptrCast(state.final_hidden.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.slot_mtp_hidden_ptrs_dev.?), @intCast(n), @intCast(config.DIM), state.stream);
        try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
        return;
    }
    try uploadSlotPtrs(state);
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.mtp_anchor_dev.?), @ptrCast(token_ids), @as(usize, n) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.mtp_pos_dev.?), @ptrCast(pos_offsets), @as(usize, n) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(slot_ids), @as(usize, n) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    const all_short = (max_pos + K - 1 <= config.DSA_TOPK);
    const all_long = (max_pos > config.DSA_TOPK);
    const draft_long = all_long;
    const draft_grid: u32 = if (all_long) dsaGridForMax(max_pos + K - 1) else 1;
    var draft_launched = false;
    if (!state.prof_active and (all_short or all_long)) {
        if (getOrCaptureDraftGraph(state, n, K, draft_long, draft_grid)) |exec| {
            if (cuda.cudaGraphLaunch(exec, state.stream) == 0) {
                state.last_graphs_replayed += 1;
                draft_launched = true;
            }
        }
    }
    if (!draft_launched) {
        var d: u32 = 0;
        while (d < K) : (d += 1) {
            cuda.nc_mtp_build_draft_rows(@ptrCast(state.mtp_anchor_dev.?), @ptrCast(state.draft_tokens_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_pos_dev.?), @ptrCast(state.d_tokens_dev.?), @ptrCast(state.row_slot_dev.?), @ptrCast(state.row_pos_dev.?), @intCast(n), @intCast(d), state.stream);
            if (d == 0) {
                cuda.nc_gather_slot_hidden(@ptrCast(state.slot_mtp_hidden_ptrs_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_hidden_cur.?), @intCast(n), @intCast(config.DIM), state.stream);
            }
            const q_max: u32 = max_pos - 1 + d;
            const long_d = (q_max + 1 > config.DSA_TOPK);
            try mtpLayerForward(state, n, long_d, dsaGridForMax(q_max + 1), d);
            try mtpDraftHead(state, n, d);
        }
    }
    const total_rows: u32 = n * (K + 1);
    cuda.nc_mtp_build_verify(@ptrCast(state.mtp_anchor_dev.?), @ptrCast(state.draft_tokens_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_pos_dev.?), @ptrCast(state.slot_conv_ptrs_dev.?), @ptrCast(state.slot_ssm_ptrs_dev.?), @ptrCast(state.d_tokens_dev.?), @ptrCast(state.row_slot_dev.?), @ptrCast(state.row_pos_dev.?), @ptrCast(state.slot_descs_dev.?), @intCast(n), @intCast(K), state.stream);
    i = 0;
    while (i < n) : (i += 1) {
        try slotSnapshotState(state, slot_ids[i]);
    }
    const max_valid_v: u32 = max_pos + K + 1;
    const verify_long = max_valid_v > config.DSA_TOPK;
    const verify_grid = dsaGridForMax(max_valid_v);
    var verify_launched = false;
    if (!state.prof_active) {
        if (getOrCaptureVerifyGraph(state, n, total_rows, verify_long, verify_grid)) |exec| {
            if (cuda.cudaGraphLaunch(exec, state.stream) == 0) {
                state.last_graphs_replayed += 1;
                verify_launched = true;
            }
        }
    }
    if (!verify_launched) {
        if (total_rows >= FAST_M_THRESHOLD) {
            try forwardBatchFastCore(state, total_rows, n, verify_long, verify_grid, true, false, 0, 0, &.{});
        } else {
            try forwardBatchCore(state, total_rows, n, verify_long, verify_grid, true);
        }
        profMark(state, P_MTP_VERIFY, 1);
        decodeTailCore(state, state.final_hidden.?, total_rows, state.verify_target_dev.?);
    }
    cuda.nc_mtp_accept_greedy(@ptrCast(state.draft_tokens_dev.?), @ptrCast(state.verify_target_dev.?), @ptrCast(state.accepted_dev.?), @ptrCast(state.out_accepted_counts_dev.?), @ptrCast(state.out_tokens_dev.?), @intCast(n), @intCast(K), state.stream);
    const conv_bytes: u32 = config.N_GDP * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: u32 = config.N_GDP * config.GDP_HEADS * 64 * 128 * 4;
    cuda.nc_copy_state_cond(@ptrCast(state.slot_snap_conv_ptrs_dev.?), @ptrCast(state.slot_conv_ptrs_dev.?), @ptrCast(state.slot_snap_ssm_ptrs_dev.?), @ptrCast(state.slot_ssm_ptrs_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.accepted_dev.?), @intCast(n), @intCast(K), @intCast(conv_bytes), @intCast(ssm_bytes), state.stream);
    cuda.nc_build_rollback_descs(@ptrCast(state.accepted_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_pos_dev.?), @ptrCast(state.slot_conv_ptrs_dev.?), @ptrCast(state.slot_ssm_ptrs_dev.?), @ptrCast(state.rollback_descs_dev.?), @intCast(n), @intCast(K), state.stream);
    var bi: u32 = 0;
    while (bi < config.N_BLOCKS) : (bi += 1) {
        const blk = &state.weights.blocks[bi];
        if (blk.spec.mixer != .gdp) continue;
        const gidx: usize = @intCast(blk.spec.gdp_idx);
        const qkv_in = state.gdp_save_qkv.? + gidx * @as(usize, MAX_VERIFY_ROWS) * config.GDP_CONV_DIM;
        const db_in = state.gdp_save_db.? + gidx * @as(usize, MAX_VERIFY_ROWS) * config.GDP_DB_DIM;
        cuda.nc_gdp_causal_conv1d_silu_slots(@ptrCast(qkv_in), @intCast(config.GDP_CONV_DIM), @ptrCast(blk.gdp.conv_weight.?), @ptrCast(state.rollback_descs_dev.?), @intCast(n), @intCast(blk.spec.gdp_idx), @ptrCast(state.gdp_qkv_conv.?), @intCast(config.GDP_CONV_DIM), @intCast(K + 1), state.stream);
        cuda.nc_gdp_householder3_slots(@ptrCast(state.gdp_qkv_conv.?), @ptrCast(db_in), @ptrCast(blk.gdp.A_log.?), @ptrCast(blk.gdp.dt_bias.?), @ptrCast(state.rollback_descs_dev.?), @intCast(n), @intCast(blk.spec.gdp_idx), @ptrCast(state.gdp_attn_out.?), @intCast(config.GDP_HEADS), config.GDP_DECAY_LOWER_BOUND, state.stream);
    }
    cuda.nc_mtp_update_hidden(@ptrCast(state.final_hidden.?), @ptrCast(state.accepted_dev.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.slot_mtp_hidden_ptrs_dev.?), @intCast(n), @intCast(K), @intCast(config.DIM), state.stream);
    profMark(state, P_MTP_ROLLBACK, 1);
    const drafts_last = state.draft_tokens_dev.? + @as(usize, K - 1) * n;
    cuda.nc_mtp_build_catchup(@ptrCast(drafts_last), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.mtp_pos_dev.?), @ptrCast(state.d_tokens_dev.?), @ptrCast(state.row_slot_dev.?), @ptrCast(state.row_pos_dev.?), @intCast(n), @intCast(K), state.stream);
    cuda.nc_mtp_gather_catchup_hidden(@ptrCast(state.final_hidden.?), @ptrCast(state.mtp_hidden_cur.?), @intCast(n), @intCast(K), @intCast(config.DIM), state.stream);
    const max_valid_c: u32 = max_pos + K;
    try mtpCacheOnlyForwardDecode(state, n, max_valid_c > config.DSA_TOPK, dsaGridForMax(max_valid_c));
    profMark(state, P_MTP_CATCHUP, 1);
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(out_acc_host), @ptrCast(state.out_accepted_counts_dev.?), @as(usize, n) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
    var total_emitted: u32 = 0;
    i = 0;
    while (i < n) : (i += 1) total_emitted += out_acc_host[i];
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(out_tokens_host), @ptrCast(state.out_tokens_dev.?), @as(usize, total_emitted) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
    i = 0;
    while (i < n) : (i += 1) {
        const id = slot_ids[i];
        state.slots[id].seq_len += out_acc_host[i];
        state.slots[id].snap_valid = false;
    }
}

fn stepDecode(
    state: *CoreState,
    in: *const abi.SfStepInput,
    out: *abi.SfStepOutput,
    flags: u32,
    top_k: u32,
) CoreError!void {
    if ((flags & abi.SF_STEP_FLAG_USE_MTP) != 0) {
        return stepDecodeMtp(state, in, out, flags, top_k);
    }
    const num_slots = in.num_slots;
    const slot_ids: [*]const u32 = @ptrCast(in.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(in.pos_offsets);
    const token_ids: [*]const u32 = @ptrCast(in.token_ids);
    const want_topk = (flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const out_tokens_host: [*]u32 = @ptrCast(out.out_tokens);
    const out_ids_host: [*]u32 = if (want_topk) @ptrCast(out.out_top_ids) else undefined;
    const out_logits_host: [*]f32 = if (want_topk) @ptrCast(out.out_top_logits) else undefined;
    const out_lse_host: [*]f32 = if (want_topk) @ptrCast(out.out_row_lse) else undefined;
    if (want_topk) {
        var descs: [MAX_SLOTS]config.GdpSlotDesc = undefined;
        var row_slot_host: [MAX_SLOTS]u32 = undefined;
        var row_pos_host: [MAX_SLOTS]u32 = undefined;
        var i: u32 = 0;
        while (i < num_slots) : (i += 1) {
            const id = slot_ids[i];
            const pos = pos_offsets[i];
            const slot = &state.slots[id];
            descs[i] = .{ .row0 = @intCast(i), .rows = 1, .start_pos = @intCast(pos), .pad = 0, .conv_state = @ptrCast(slot.conv_state), .ssm_state = @ptrCast(slot.ssm_state) };
            row_slot_host[i] = id;
            row_pos_host[i] = pos;
        }
        try uploadStepInputs(state, num_slots, num_slots, descs[0..num_slots], row_slot_host[0..num_slots], row_pos_host[0..num_slots], token_ids[0..num_slots]);
        const long_ctx = anyLongRow(row_pos_host[0..num_slots]);
        try forwardBatchCore(state, num_slots, num_slots, long_ctx, computeDsaGrid(row_pos_host[0..num_slots]), false);
        try computeTopkForRows(state, state.final_hidden.?, num_slots, top_k, out_ids_host, out_logits_host, out_lse_host, 0);
        var j: u32 = 0;
        while (j < num_slots) : (j += 1) {
            out_tokens_host[j] = out_ids_host[@as(usize, j) * top_k];
        }
        j = 0;
        while (j < num_slots) : (j += 1) {
            state.slots[slot_ids[j]].seq_len += 1;
        }
    } else {
        try runPlainDecode(state, num_slots, slot_ids, pos_offsets, token_ids, out_tokens_host, flags, top_k);
    }
    try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(slot_ids), @as(usize, num_slots) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
    cuda.nc_gather_hidden_to_slots(@ptrCast(state.final_hidden.?), @ptrCast(state.mtp_slot_ids_dev.?), @ptrCast(state.slot_mtp_hidden_ptrs_dev.?), @intCast(num_slots), @intCast(config.DIM), state.stream);
}

fn stepVerify(
    state: *CoreState,
    in: *const abi.SfStepInput,
    out: *abi.SfStepOutput,
    flags: u32,
    top_k: u32,
) CoreError!void {
    const num_slots = in.num_slots;
    const slot_ids: [*]const u32 = @ptrCast(in.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(in.pos_offsets);
    const row_counts: [*]const u32 = @ptrCast(in.row_counts);
    const token_ids: [*]const u32 = @ptrCast(in.token_ids);
    const want_topk = (flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const out_tokens_host: [*]u32 = @ptrCast(out.out_tokens);
    const out_ids_host: [*]u32 = if (want_topk) @ptrCast(out.out_top_ids) else undefined;
    const out_logits_host: [*]f32 = if (want_topk) @ptrCast(out.out_top_logits) else undefined;
    const out_lse_host: [*]f32 = if (want_topk) @ptrCast(out.out_row_lse) else undefined;

    var descs: [MAX_SLOTS]config.GdpSlotDesc = undefined;
    var row_slot_host: [MAX_CHUNK_ROWS]u32 = undefined;
    var row_pos_host: [MAX_CHUNK_ROWS]u32 = undefined;
    var tokens_flat: [MAX_CHUNK_ROWS]u32 = undefined;
    var cursor: u32 = 0;
    var row0: u32 = 0;
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = slot_ids[i];
        const pos = pos_offsets[i];
        const rc = row_counts[i];
        const slot = &state.slots[id];
        try slotSnapshotState(state, id);
        var r: u32 = 0;
        while (r < rc) : (r += 1) {
            slot.pending_tokens[r] = token_ids[cursor + r];
            row_slot_host[row0 + r] = id;
            row_pos_host[row0 + r] = pos + r;
            tokens_flat[row0 + r] = token_ids[cursor + r];
        }
        descs[i] = .{ .row0 = @intCast(row0), .rows = @intCast(rc), .start_pos = @intCast(pos), .pad = 0, .conv_state = @ptrCast(slot.conv_state), .ssm_state = @ptrCast(slot.ssm_state) };
        slot.pending_count = rc;
        slot.pending_pos = pos;
        row0 += rc;
        cursor += rc;
    }
    const total_rows = row0;
    try uploadStepInputs(state, total_rows, num_slots, descs[0..num_slots], row_slot_host[0..total_rows], row_pos_host[0..total_rows], tokens_flat[0..total_rows]);
    const long_ctx = anyLongRow(row_pos_host[0..total_rows]);
    if (want_topk) {
        try forwardBatchCore(state, total_rows, num_slots, long_ctx, computeDsaGrid(row_pos_host[0..total_rows]), false);
        try computeTopkForRows(state, state.final_hidden.?, total_rows, top_k, out_ids_host, out_logits_host, out_lse_host, 0);
        var r: u32 = 0;
        while (r < total_rows) : (r += 1) {
            out_tokens_host[r] = out_ids_host[@as(usize, r) * top_k];
        }
    } else {
        var launched = false;
        if (!state.prof_active) {
            if (getOrCaptureTrunkGraph(state, num_slots, total_rows, long_ctx)) |exec| {
                if (cuda.cudaGraphLaunch(exec, state.stream) == 0) {
                    state.last_graphs_replayed = 1;
                    launched = true;
                }
            }
        }
        if (launched) {
            try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
            try cudaCheck(cuda.cudaMemcpy(@ptrCast(out_tokens_host), @ptrCast(state.out_tokens_dev.?), @as(usize, total_rows) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
        } else {
            try forwardBatchCore(state, total_rows, num_slots, long_ctx, computeDsaGrid(row_pos_host[0..total_rows]), false);
            try computeArgmaxForRows(state, state.final_hidden.?, total_rows, out_tokens_host, 0);
        }
    }
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = slot_ids[i];
        try slotRestoreSnapshotState(state, id);
        state.slots[id].pending_verify = row_counts[i];
    }
}

fn step(
    core: ?*abi.SfCore,
    in_ptr: ?*const abi.SfStepInput,
    out_ptr: ?*abi.SfStepOutput,
    opt_tel: ?*abi.SfStepTelemetry,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "step NULL core");
    const inp = in_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "step NULL input");
    const out = out_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "step NULL output");
    if (inp.struct_size < @sizeOf(abi.SfStepInput) or out.struct_size < @sizeOf(abi.SfStepOutput)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.SfStepTelemetry)) return failCore(state, abi.SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        if ((tel.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
    }
    if (!state.weights_loaded) return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    const flags = inp.flags;
    if ((flags & ~SUPPORTED_FLAGS) != 0) return failCore(state, abi.SF_ERR_UNSUPPORTED, "unsupported or unknown SF_STEP_FLAG_* bit");
    if ((flags & abi.SF_STEP_FLAG_USE_MTP) != 0) {
        if (inp.mode != abi.SF_STEP_DECODE) return failCore(state, abi.SF_ERR_INVALID_ARG, "SF_STEP_FLAG_USE_MTP requires DECODE");
        if (out.out_accepted_counts == null) return failCore(state, abi.SF_ERR_INVALID_ARG, "DECODE|USE_MTP requires out_accepted_counts");
    }
    if ((flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0 and (inp.mode != abi.SF_STEP_PREFILL or (flags & abi.SF_STEP_FLAG_RETURN_TOPK) == 0)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "ALL_ROW_LOGITS requires PREFILL|RETURN_TOPK");
    }
    if (inp.mode != abi.SF_STEP_PREFILL and inp.mode != abi.SF_STEP_DECODE and inp.mode != abi.SF_STEP_VERIFY_REPLAY) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }
    const num_slots = inp.num_slots;
    const total_tokens = inp.total_tokens;
    if (num_slots == 0) {
        if (total_tokens != 0) return failCore(state, abi.SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        if (opt_tel) |tel| {
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.kv_pages_used = computeKvPagesUsed(state);
            tel.phases_written = 0;
            tel.core_host_ns = 0;
            tel.gpu_step_ns = 0;
        }
        return abi.SF_OK;
    }
    if (num_slots > MAX_SLOTS) return failCore(state, abi.SF_ERR_INVALID_ARG, "num_slots exceeds max_batch_slots");
    if (inp.slot_ids == null or inp.pos_offsets == null or inp.row_counts == null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }
    const slot_ids: [*]const u32 = @ptrCast(inp.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(inp.pos_offsets);
    const row_counts: [*]const u32 = @ptrCast(inp.row_counts);
    var sum_rows: u64 = 0;
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = slot_ids[i];
        const rc = row_counts[i];
        const pos = pos_offsets[i];
        if (id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(id))) == 0) {
            return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        const s = &state.slots[id];
        if (s.pending_verify != 0) return failCore(state, abi.SF_ERR_INVALID_ARG, "slot has pending verify state");
        if (pos != s.seq_len) return failCore(state, abi.SF_ERR_INVALID_ARG, "pos_offset does not match slot seq_len");
        if (inp.mode == abi.SF_STEP_DECODE) {
            if (rc != 1) return failCore(state, abi.SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
        } else if (rc == 0) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY and rc > MAX_DRAFT_WIDTH + 1) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "VERIFY_REPLAY row_counts exceeds max_draft_width + 1");
        }
        if (pos > state.max_seq_len or rc > state.max_seq_len - pos) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        sum_rows += rc;
    }
    if (sum_rows != total_tokens) return failCore(state, abi.SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    if (total_tokens > 0 and inp.token_ids == null) return failCore(state, abi.SF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    const token_ids: [*]const u32 = if (total_tokens > 0) @ptrCast(inp.token_ids) else undefined;
    var t: u32 = 0;
    while (t < total_tokens) : (t += 1) {
        if (token_ids[t] >= config.VOCAB_SIZE) return failCore(state, abi.SF_ERR_INVALID_ARG, "token_id out of range");
    }
    const no_logits = (flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    const want_topk = (flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const required_out: u32 = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY)
        total_tokens
    else if (inp.mode == abi.SF_STEP_DECODE or (inp.mode == abi.SF_STEP_PREFILL and !no_logits))
        num_slots
    else
        0;
    if (required_out > 0 and (out.out_tokens == null or out.out_tokens_cap < required_out)) {
        return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }
    if (want_topk) {
        var required_rows: u32 = 0;
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
            required_rows = total_tokens;
        } else if (inp.mode == abi.SF_STEP_PREFILL) {
            if (no_logits) {
                required_rows = 0;
            } else if ((flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0) {
                required_rows = total_tokens;
            } else {
                required_rows = num_slots;
            }
        } else {
            required_rows = num_slots;
        }
        if (required_rows > 0) {
            if (inp.top_k == 0 or inp.top_k > config.MAX_TOPK or inp.top_k > config.VOCAB_SIZE) {
                return failCore(state, abi.SF_ERR_INVALID_ARG, "invalid top_k");
            }
            if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) {
                return failCore(state, abi.SF_ERR_INVALID_ARG, "RETURN_TOPK requires top-k output buffers");
            }
            if (out.out_topk_rows_cap < required_rows) {
                return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_topk_rows_cap too small");
            }
        }
    }
    const start_ns = libc.nowNs();
    const capture_phase = (flags & abi.SF_STEP_FLAG_CAPTURE_PHASE) != 0 and opt_tel != null;
    state.prof_active = capture_phase;
    state.last_graphs_replayed = 0;
    if (capture_phase) profBegin(state);
    const res = switch (inp.mode) {
        abi.SF_STEP_PREFILL => stepPrefill(state, inp, out, flags, inp.top_k),
        abi.SF_STEP_DECODE => stepDecode(state, inp, out, flags, inp.top_k),
        abi.SF_STEP_VERIFY_REPLAY => stepVerify(state, inp, out, flags, inp.top_k),
        else => error.Invalid,
    };
    res catch |err| {
        return switch (err) {
            error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory during step"),
            error.Cuda => failCore(state, abi.SF_ERR_BACKEND, "CUDA error during step"),
            error.Invalid => failCore(state, abi.SF_ERR_INVALID_ARG, "invalid step"),
        };
    };
    if (cuda.cudaStreamSynchronize(state.stream) != 0) return failCore(state, abi.SF_ERR_BACKEND, "CUDA stream sync failed after step");
    const elapsed_ns: u64 = libc.nowNs() - start_ns;
    if (capture_phase) {
        profMark(state, P_OTHER, 0);
        profEnd(state);
    }
    state.prof_active = false;
    if (opt_tel) |tel| {
        tel.graphs_replayed = state.last_graphs_replayed;
        tel.total_launches = 0;
        tel.kv_pages_used = computeKvPagesUsed(state);
        var gpu_ns: u64 = 0;
        var launches: u32 = 0;
        if (capture_phase) {
            var pi: u32 = 0;
            while (pi < PHASE_COUNT) : (pi += 1) {
                gpu_ns += state.prof_phase_ns[pi];
                launches += state.prof_phase_launches[pi];
            }
        }
        tel.total_launches = launches;
        tel.gpu_step_ns = if (capture_phase and gpu_ns > 0) gpu_ns else elapsed_ns;
        tel.core_host_ns = if (elapsed_ns > tel.gpu_step_ns) elapsed_ns - tel.gpu_step_ns else 0;
        if (capture_phase and tel.phases_cap > 0 and tel.phases != null) {
            const phases: [*]abi.SfPhaseSample = @ptrCast(tel.phases);
            var written: u32 = 0;
            var pi2: u32 = 0;
            while (pi2 < PHASE_COUNT and written < tel.phases_cap) : (pi2 += 1) {
                if (!state.prof_phase_used[pi2] or state.prof_phase_ns[pi2] == 0) continue;
                phases[written] = std.mem.zeroes(abi.SfPhaseSample);
                phases[written].phase_id = pi2;
                phases[written].launches = state.prof_phase_launches[pi2];
                phases[written].duration_ns = state.prof_phase_ns[pi2];
                writeCStr(&phases[written].name, PHASE_NAMES[pi2]);
                written += 1;
            }
            tel.phases_written = written;
        } else {
            tel.phases_written = 0;
        }
    }
    return abi.SF_OK;
}

fn coreWarmup(core: ?*abi.SfCore, opt_drafter: ?*abi.SfDrafter, params: ?*const abi.SfWarmupParamsV1) callconv(.c) abi.SfStatus {
    _ = opt_drafter;
    const state = asState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_warmup NULL core");
    const p = params orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "core_warmup NULL params");
    if (p.struct_size < @sizeOf(abi.SfWarmupParamsV1)) return failCore(state, abi.SF_ERR_INVALID_ARG, "SfWarmupParamsV1.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfWarmupParamsV1 ABI major mismatch");
    if ((p.flags & ~@as(u32, abi.SF_WARMUP_FLAG_DETERMINISTIC)) != 0) return failCore(state, abi.SF_ERR_UNSUPPORTED, "unknown warmup flags");
    if (!state.weights_loaded) return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    const max_slots = if (p.max_batch_slots == 0) state.max_slots else @min(p.max_batch_slots, state.max_slots);
    var m: u32 = 1;
    while (m <= max_slots) : (m += 1) {
        _ = getOrCaptureTrunkGraph(state, m, m, false);
    }
    const dw = if (p.max_draft_width == 0) MAX_DRAFT_WIDTH else @min(p.max_draft_width, MAX_DRAFT_WIDTH);
    if (dw > 0) {
        var ns: u32 = 1;
        while (ns <= max_slots) : (ns += 1) {
            _ = getOrCaptureTrunkGraph(state, ns, ns * (dw + 1), false);
            const k: u32 = if (ns == 1) @min(3, dw) else 1;
            if (k > 0) {
                _ = getOrCaptureDraftGraph(state, ns, k, false, 1);
                _ = getOrCaptureVerifyGraph(state, ns, ns * (k + 1), false, 1);
            }
        }
    }
    return abi.SF_OK;
}

fn coreQueryLimits(core: ?*const abi.SfCore, out_limits: ?*abi.SfCoreLimitsV1) callconv(.c) abi.SfStatus {
    _ = asConstState(core) orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_query_limits NULL core");
    const lim = out_limits orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_query_limits NULL out_limits");
    if (lim.struct_size < @sizeOf(abi.SfCoreLimitsV1)) return failThread(abi.SF_ERR_INVALID_ARG, "SfCoreLimitsV1.struct_size too small");
    if ((lim.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failThread(abi.SF_ERR_ABI_MISMATCH, "SfCoreLimitsV1 ABI major mismatch");
    lim.struct_size = @sizeOf(abi.SfCoreLimitsV1);
    lim.abi_version = abi.SF_ABI_VERSION;
    lim.max_verify_tokens = MAX_SLOTS * (MAX_DRAFT_WIDTH + 1);
    lim.max_logit_rows = MAX_SLOTS * (MAX_DRAFT_WIDTH + 1);
    lim.max_prefill_tokens = 0;
    lim.flags = 0;
    return abi.SF_OK;
}

const WARMUP_EXT_V1: abi.SfWarmupExtV1 = .{
    .header = .{ .struct_size = @sizeOf(abi.SfWarmupExtV1), .abi_version = abi.SF_ABI_VERSION },
    .core_warmup = coreWarmup,
};

const CORE_LIMITS_EXT_V1: abi.SfCoreLimitsExtV1 = .{
    .header = .{ .struct_size = @sizeOf(abi.SfCoreLimitsExtV1), .abi_version = abi.SF_ABI_VERSION },
    .core_query_limits = coreQueryLimits,
};

const CORE_VTABLE_V1: abi.SfCoreVtableV1 = .{
    .struct_size = @sizeOf(abi.SfCoreVtableV1),
    .abi_version = abi.SF_ABI_VERSION,
    .probe_caps = probeCaps,
    .core_create = coreCreate,
    .core_load_weights = coreLoadWeights,
    .core_describe = coreDescribe,
    .core_capabilities_json = coreCapabilitiesJson,
    .core_destroy = coreDestroy,
    .core_last_error = coreLastError,
    .slot_alloc = slotAlloc,
    .slot_free = slotFree,
    .slot_reset = slotReset,
    .slot_clone_cow = slotCloneCow,
    .slot_snapshot = slotSnapshot,
    .slot_commit_batch = slotCommitBatch,
    .slot_rollback = slotRollback,
    .slot_spill = slotSpill,
    .slot_restore = slotRestore,
    .slot_stats = slotStats,
    .step = step,
    .draft_load = null,
    .draft_destroy = null,
    .draft_reset_slot = null,
    .draft_clone_slot = null,
    .draft_absorb = null,
    .draft_propose = null,
    .draft_spill = null,
    .draft_restore = null,
    .vision_encode = null,
    .vision_span_free = null,
};

export fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1 {
    return &CORE_VTABLE_V1;
}

export fn sf_core_query_extension_v1(ext_id_opt: ?[*:0]const u8) callconv(.c) ?*const anyopaque {
    const ext_id = ext_id_opt orelse return null;
    const id = std.mem.span(ext_id);
    if (std.mem.eql(u8, id, "subframe.warmup.v1")) return @ptrCast(&WARMUP_EXT_V1);
    if (std.mem.eql(u8, id, "subframe.core_limits.v1")) return @ptrCast(&CORE_LIMITS_EXT_V1);
    return null;
}






