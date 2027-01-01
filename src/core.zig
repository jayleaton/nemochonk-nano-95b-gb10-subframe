const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const cuda = @import("cuda.zig");
const weights_mod = @import("weights.zig");
const libc = @import("libc.zig");

const MAX_SLOTS = config.MAX_SLOTS;
const MAX_CHUNK_ROWS = config.MAX_CHUNK_ROWS;
const MAX_DRAFT_WIDTH: u32 = 3;
const MAX_VERIFY_ROWS: u32 = 16;
const KV_PAGE_TOKENS: u32 = 256;
const SUPPORTED_FLAGS: u32 = abi.SF_STEP_FLAG_DETERMINISTIC |
    abi.SF_STEP_FLAG_RETURN_TOPK |
    abi.SF_STEP_FLAG_CAPTURE_PHASE |
    abi.SF_STEP_FLAG_ALL_ROW_LOGITS |
    abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;

const CoreError = error{ OutOfMemory, Cuda, Invalid };
threadlocal var g_thread_err: [256]u8 = @splat(0);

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
};

const CoreState = struct {
    allocator: std.mem.Allocator,
    max_slots: u32,
    max_seq_len: u32,
    device_index: u32,
    flags: u32,
    stream: cuda.Stream = null,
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
    moe_group_token: ?[*]u32 = null,
    moe_group_slot: ?[*]u32 = null,
    moe_group_weight: ?[*]f32 = null,
    moe_assign_out: ?[*]f32 = null,
    moe_assign_bf16: ?[*]u16 = null,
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
    lt_handle: ?*anyopaque = null,
    act_fp8: ?[*]u8 = null,
    act_scale: ?[*]u8 = null,
    moe_inter_fp8: ?[*]u8 = null,
    moe_inter_scale: ?[*]u8 = null,
    moe_quant_latent: ?[*]u8 = null,
    moe_quant_latent_scale: ?[*]u8 = null,
    gdp_scalars: ?[*]f32 = null,
    moe_tile_offsets: ?[*]u32 = null,
    moe_tile_offsets2: ?[*]u32 = null,
    moe_counter: ?[*]u32 = null,
};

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
    state.moe_group_token = try allocScratchTyped(state, u32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_group_slot = try allocScratchTyped(state, u32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_group_weight = try allocScratchTyped(state, f32, @as(usize, T) * config.MOE_TOPK * 4);
    state.moe_assign_out = try allocScratchTyped(state, f32, @as(usize, T) * config.MOE_TOPK * config.MOE_LATENT_DIM * 4);
    state.moe_assign_bf16 = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_TOPK * config.MOE_LATENT_DIM * 2);
    state.shared_inter = try allocScratchTyped(state, u16, @as(usize, T) * config.MOE_SHARED_HIDDEN * 2);
    state.dense_inter = try allocScratchTyped(state, u16, @as(usize, T) * config.DENSE_HIDDEN * 2);
    state.logits_dev = try allocScratchTyped(state, f32, @as(usize, config.LOGIT_CHUNK_ROWS) * config.VOCAB_SIZE * 4);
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
    state.act_fp8 = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * config.DENSE_HIDDEN);
    state.act_scale = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * (config.DENSE_HIDDEN / 32));
    state.moe_inter_fp8 = try allocScratchTyped(state, u8, @as(usize, config.MAX_MOE_ASSIGN) * config.MOE_EXPERT_HIDDEN);
    state.moe_inter_scale = try allocScratchTyped(state, u8, @as(usize, config.MAX_MOE_ASSIGN) * (config.MOE_EXPERT_HIDDEN / 32));
    state.moe_quant_latent = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * config.MOE_LATENT_DIM);
    state.moe_quant_latent_scale = try allocScratchTyped(state, u8, @as(usize, config.MAX_ROWS) * (config.MOE_LATENT_DIM / 32));
    state.gdp_scalars = try allocScratchTyped(state, f32, @as(usize, config.MAX_ROWS) * config.GDP_HEADS * 16 * 4);
    state.moe_tile_offsets = try allocScratchTyped(state, u32, (config.MOE_EXPERTS + 1) * 4);
    state.moe_tile_offsets2 = try allocScratchTyped(state, u32, (config.MOE_EXPERTS + 1) * 4);
    state.moe_counter = try allocScratchTyped(state, u32, 8);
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
    s.kv_base = null;
    s.idx_base = null;
    s.conv_state = null;
    s.ssm_state = null;
    s.snap_conv = null;
    s.snap_ssm = null;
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
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
    s.snap_seq_len = s.seq_len;
    s.snap_valid = true;
}

fn slotRestoreSnapshotState(state: *CoreState, slot_id: u32) CoreError!void {
    const s = &state.slots[slot_id];
    const conv_bytes: usize = @as(usize, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2;
    const ssm_bytes: usize = @as(usize, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4;
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(s.conv_state.?), @ptrCast(s.snap_conv.?), conv_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(s.ssm_state.?), @ptrCast(s.snap_ssm.?), ssm_bytes, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
    try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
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

fn runDsaLongRows(
    state: *CoreState,
    total_rows: u32,
    row_pos_host: []const u32,
    row_slot_host: []const u32,
    layer_idx: u32,
) CoreError!void {
    var long_rows: [MAX_CHUNK_ROWS]u32 = undefined;
    var n_long: u32 = 0;
    var r: u32 = 0;
    while (r < total_rows) : (r += 1) {
        if (row_pos_host[r] + 1 > config.DSA_TOPK) {
            long_rows[n_long] = r;
            n_long += 1;
        }
    }
    var start: u32 = 0;
    while (start < n_long) {
        const sub: u32 = @min(config.DSA_SUBROWS, n_long - start);
        var max_valid: u32 = 0;
        var sub_pos_host: [config.DSA_SUBROWS]u32 = undefined;
        var sub_slot_host: [config.DSA_SUBROWS]u32 = undefined;
        var i: u32 = 0;
        while (i < sub) : (i += 1) {
            const row_idx = long_rows[start + i];
            const pos = row_pos_host[row_idx];
            sub_pos_host[i] = pos;
            sub_slot_host[i] = row_slot_host[row_idx];
            if (pos + 1 > max_valid) max_valid = pos + 1;
            const qsrc = state.idx_q_fp8.? + @as(usize, row_idx) * config.DSA_Q_DIM;
            const qdst = state.dsa_q_fp8_dev.? + @as(usize, i) * config.DSA_Q_DIM;
            try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(qdst), @ptrCast(qsrc), config.DSA_Q_DIM, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
            const wsrc = state.idx_weights.? + @as(usize, row_idx) * config.DSA_HEADS;
            const wdst = state.dsa_weights_dev.? + @as(usize, i) * config.DSA_HEADS;
            try cudaCheck(cuda.cudaMemcpyAsync(@ptrCast(wdst), @ptrCast(wsrc), config.DSA_HEADS * 4, cuda.MEMCPY_DEVICE_TO_DEVICE, state.stream));
        }
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.dsa_row_pos_dev.?), @ptrCast(&sub_pos_host), @as(usize, sub) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(state.dsa_row_slot_dev.?), @ptrCast(&sub_slot_host), @as(usize, sub) * 4, cuda.MEMCPY_HOST_TO_DEVICE));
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
            @intCast(max_valid),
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
        try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
        i = 0;
        while (i < sub) : (i += 1) {
            const row_idx = long_rows[start + i];
            const src = state.dsa_topk_tmp_dev.? + @as(usize, i) * config.DSA_TOPK;
            const dst = state.idx_topk.? + @as(usize, row_idx) * config.DSA_TOPK;
            try cudaCheck(cuda.cudaMemcpy(@ptrCast(dst), @ptrCast(src), config.DSA_TOPK * 4, cuda.MEMCPY_DEVICE_TO_DEVICE));
        }
        start += sub;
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
    const slot_id: u32 = row_slot_host[0];
    const chunk_pos: u32 = row_pos_host[0];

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
            if (bi == 0) quantizeAct(state, state.normed_a, total_rows, M128, config.DIM);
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
            try runDsaLongRowsFast(state, total_rows, row_pos_host, slot_id, @intCast(spec.smqa_idx), chunk_pos);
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
                const n_tiles_w1: u32 = (config.MOE_EXPERT_HIDDEN + 127) / 128;
                const n_tiles_w2: u32 = (config.MOE_LATENT_DIM + 127) / 128;
                cuda.nc_moe_count_prefix_worklist(
                    @ptrCast(state.moe_topk_ids.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(state.moe_group_cursor.?),
                    @ptrCast(state.moe_tile_offsets.?),
                    @ptrCast(state.moe_tile_offsets2.?),
                    @ptrCast(state.moe_counter.?),
                    @intCast(total_assign),
                    @intCast(config.MOE_EXPERTS),
                    192,
                    @intCast(n_tiles_w1 / 16),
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
            try runDsaLongRows(state, total_rows, row_pos_host, row_slot_host, @intCast(spec.smqa_idx));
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
            } else {
                cuda.nc_linear_mxfp8_bf16(
                    @ptrCast(state.normed_ffn.?),
                    @ptrCast(blk.moe.shared_w1.data.?),
                    @ptrCast(blk.moe.shared_w1.scale.?),
                    @ptrCast(state.shared_inter.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_SHARED_HIDDEN),
                    @intCast(config.DIM),
                    state.stream,
                );
                cuda.nc_clamped_relu2(
                    @ptrCast(state.shared_inter.?),
                    @ptrCast(state.shared_inter.?),
                    @as(i64, @intCast(total_rows)) * @as(i64, config.MOE_SHARED_HIDDEN),
                    config.CLAMP_SCALE,
                    state.stream,
                );
                cuda.nc_linear_mxfp8_bf16(
                    @ptrCast(state.shared_inter.?),
                    @ptrCast(blk.moe.shared_w2.data.?),
                    @ptrCast(blk.moe.shared_w2.scale.?),
                    @ptrCast(state.shared_out.?),
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.MOE_SHARED_HIDDEN),
                    state.stream,
                );
                cuda.nc_linear_bf16_f32(
                    @ptrCast(state.normed_b.?),
                    @ptrCast(blk.moe.gate_weight.data.?),
                    @ptrCast(state.moe_router_logits.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_EXPERTS),
                    @intCast(config.DIM),
                    state.stream,
                );
                cuda.nc_sigmoid_bias_topk(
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
                cuda.nc_linear_bf16_bf16(
                    @ptrCast(state.normed_b.?),
                    @ptrCast(blk.moe.routed_down.data.?),
                    @ptrCast(state.moe_latent_in.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.DIM),
                    state.stream,
                );
                const total_assign: u32 = total_rows * config.MOE_TOPK;
                cuda.nc_moe_count(@ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_group_counts.?), @intCast(total_assign), @intCast(config.MOE_EXPERTS), state.stream);
                cuda.nc_moe_prefix_sum(@ptrCast(state.moe_group_counts.?), @ptrCast(state.moe_group_offsets.?), @ptrCast(state.moe_group_cursor.?), @intCast(config.MOE_EXPERTS), state.stream);
                cuda.nc_moe_scatter(@ptrCast(state.moe_topk_ids.?), @ptrCast(state.moe_topk_weights.?), @ptrCast(state.moe_group_cursor.?), @ptrCast(state.moe_group_token.?), @ptrCast(state.moe_group_slot.?), @ptrCast(state.moe_group_weight.?), @intCast(total_assign), @intCast(config.MOE_TOPK), @intCast(config.MOE_EXPERTS), state.stream);
                cuda.nc_moe_w1_grouped(
                    @ptrCast(state.moe_latent_in.?),
                    @ptrCast(blk.moe.experts.w1_data.?),
                    @ptrCast(blk.moe.experts.w1_scale.?),
                    @ptrCast(state.moe_group_token.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(state.moe_inter.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.MOE_EXPERT_HIDDEN),
                    config.CLAMP_SCALE,
                    @intCast(config.MOE_EXPERTS),
                    state.stream,
                );
                cuda.nc_moe_w2_grouped(
                    @ptrCast(state.moe_inter.?),
                    @ptrCast(blk.moe.experts.w2_data.?),
                    @ptrCast(blk.moe.experts.w2_scale.?),
                    @ptrCast(state.moe_group_token.?),
                    @ptrCast(state.moe_group_slot.?),
                    @ptrCast(state.moe_group_weight.?),
                    @ptrCast(state.moe_group_offsets.?),
                    @ptrCast(state.moe_assign_out.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.MOE_EXPERT_HIDDEN),
                    @intCast(config.MOE_EXPERTS),
                    state.stream,
                );
                cuda.nc_moe_reduce_topk(
                    @ptrCast(state.moe_assign_out.?),
                    @ptrCast(state.moe_accum_f32.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    @intCast(config.MOE_TOPK),
                    state.stream,
                );
                cuda.nc_f32_to_bf16(
                    @ptrCast(state.moe_accum_f32.?),
                    @ptrCast(state.moe_latent_o.?),
                    @as(i64, @intCast(total_rows)) * @as(i64, config.MOE_LATENT_DIM),
                    state.stream,
                );
                cuda.nc_rmsnorm(
                    @ptrCast(state.moe_latent_o.?),
                    @ptrCast(blk.moe.routed_norm.?),
                    @ptrCast(state.moe_latent_n.?),
                    @intCast(total_rows),
                    @intCast(config.MOE_LATENT_DIM),
                    config.NORM_EPS,
                    state.stream,
                );
                cuda.nc_linear_bf16_bf16(
                    @ptrCast(state.moe_latent_n.?),
                    @ptrCast(blk.moe.routed_up.data.?),
                    @ptrCast(state.routed_out.?),
                    @intCast(total_rows),
                    @intCast(config.DIM),
                    @intCast(config.MOE_LATENT_DIM),
                    state.stream,
                );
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

fn computeArgmaxForRows(
    state: *CoreState,
    hidden_ptr: [*]u16,
    rows: u32,
    out_tokens_host: [*]u32,
    out_token_offset: u32,
) CoreError!void {
    var start: u32 = 0;
    while (start < rows) : (start += config.LOGIT_CHUNK_ROWS) {
        const cr: u32 = @min(config.LOGIT_CHUNK_ROWS, rows - start);
        const src = hidden_ptr + @as(usize, start) * config.DIM;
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
        cuda.nc_argmax(
            @ptrCast(state.logits_dev.?),
            @ptrCast(state.out_tokens_dev.?),
            @intCast(cr),
            @intCast(config.VOCAB_SIZE),
            state.stream,
        );
        try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
        const dst = out_tokens_host + @as(usize, out_token_offset + start);
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(dst), @ptrCast(state.out_tokens_dev.?), @as(usize, cr) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
    }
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
        try cudaCheck(cuda.cudaStreamSynchronize(state.stream));
        const row0 = out_row_offset + start;
        const ids_dst = out_ids_host + @as(usize, row0) * top_k;
        const logits_dst = out_logits_host + @as(usize, row0) * top_k;
        const lse_dst = out_lse_host + @as(usize, row0);
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(ids_dst), @ptrCast(state.out_top_ids_dev.?), @as(usize, cr) * top_k * 4, cuda.MEMCPY_DEVICE_TO_HOST));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(logits_dst), @ptrCast(state.out_top_logits_dev.?), @as(usize, cr) * top_k * 4, cuda.MEMCPY_DEVICE_TO_HOST));
        try cudaCheck(cuda.cudaMemcpy(@ptrCast(lse_dst), @ptrCast(state.out_lse_dev.?), @as(usize, cr) * 4, cuda.MEMCPY_DEVICE_TO_HOST));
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
    out.* = @ptrCast(state);
    return abi.SF_OK;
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
    desc.core_cap_flags = abi.SF_CORE_CAP_DETERMINISTIC | abi.SF_CORE_CAP_LOGITS_TOPK | abi.SF_CORE_CAP_BATCHED_PREFILL | abi.SF_CORE_CAP_SLOT_COW;
    desc.weights_bytes = computeWeightsBytes();
    desc.kv_pool_bytes = @as(u64, state.max_slots) * config.NUM_SMQA_LAYERS * state.max_seq_len * (config.KV_ROW_BYTES + config.IDX_ROW_BYTES);
    desc.recurrent_pool_bytes = @as(u64, state.max_slots) * (@as(u64, config.N_GDP) * config.GDP_CONV_DIM * 3 * 2 + @as(u64, config.N_GDP) * config.GDP_HEADS * 64 * 128 * 4);
    desc.scratch_arena_bytes = state.scratch_bytes;
    writeCStr(&desc.model_id, "nemochonk-nano-95b-a7b-subframe");
    return abi.SF_OK;
}

const CAPABILITIES_JSON = "{\"backend\":\"cuda\",\"lang\":\"zig\",\"model_id\":\"nemochonk-nano-95b-a7b-subframe\",\"execution_kind\":\"causal_lm\",\"weight_format\":\"mixed_mxfp8_mxfp4\",\"mtp\":false,\"vision\":false}";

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
    if (state.lt_handle != null) cuda.nc_lt_destroy(state.lt_handle);
    freeList(&state.scratch_allocs);
    freeList(&state.allocs);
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

fn stepDecode(
    state: *CoreState,
    in: *const abi.SfStepInput,
    out: *abi.SfStepOutput,
    flags: u32,
    top_k: u32,
) CoreError!void {
    const num_slots = in.num_slots;
    const slot_ids: [*]const u32 = @ptrCast(in.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(in.pos_offsets);
    const token_ids: [*]const u32 = @ptrCast(in.token_ids);
    const want_topk = (flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const out_tokens_host: [*]u32 = @ptrCast(out.out_tokens);
    const out_ids_host: [*]u32 = if (want_topk) @ptrCast(out.out_top_ids) else undefined;
    const out_logits_host: [*]f32 = if (want_topk) @ptrCast(out.out_top_logits) else undefined;
    const out_lse_host: [*]f32 = if (want_topk) @ptrCast(out.out_row_lse) else undefined;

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
    try forwardBatch(state, num_slots, num_slots, descs[0..num_slots], row_slot_host[0..num_slots], row_pos_host[0..num_slots], token_ids[0..num_slots]);
    i = 0;
    while (i < num_slots) : (i += 1) {
        state.slots[slot_ids[i]].seq_len += 1;
    }
    if (want_topk) {
        try computeTopkForRows(state, state.final_hidden.?, num_slots, top_k, out_ids_host, out_logits_host, out_lse_host, 0);
        i = 0;
        while (i < num_slots) : (i += 1) {
            out_tokens_host[i] = out_ids_host[@as(usize, i) * top_k];
        }
    } else {
        try computeArgmaxForRows(state, state.final_hidden.?, num_slots, out_tokens_host, 0);
    }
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

    var cursor: u32 = 0;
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
        }
        slot.pending_count = rc;
        slot.pending_pos = pos;
        var descs: [1]config.GdpSlotDesc = .{.{ .row0 = 0, .rows = @intCast(rc), .start_pos = @intCast(pos), .pad = 0, .conv_state = @ptrCast(slot.conv_state), .ssm_state = @ptrCast(slot.ssm_state) }};
        var row_slot_host: [MAX_VERIFY_ROWS]u32 = undefined;
        var row_pos_host: [MAX_VERIFY_ROWS]u32 = undefined;
        r = 0;
        while (r < rc) : (r += 1) {
            row_slot_host[r] = id;
            row_pos_host[r] = pos + r;
        }
        try forwardBatch(state, rc, 1, descs[0..1], row_slot_host[0..rc], row_pos_host[0..rc], token_ids[cursor..cursor + rc]);
        if (want_topk) {
            try computeTopkForRows(state, state.final_hidden.?, rc, top_k, out_ids_host, out_logits_host, out_lse_host, cursor);
            r = 0;
            while (r < rc) : (r += 1) {
                out_tokens_host[cursor + r] = out_ids_host[@as(usize, cursor + r) * top_k];
            }
        } else {
            try computeArgmaxForRows(state, state.final_hidden.?, rc, out_tokens_host, cursor);
        }
        try slotRestoreSnapshotState(state, id);
        slot.pending_verify = rc;
        cursor += rc;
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
    if ((flags & abi.SF_STEP_FLAG_USE_MTP) != 0) return failCore(state, abi.SF_ERR_UNSUPPORTED, "SF_STEP_FLAG_USE_MTP not supported");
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
    if (opt_tel) |tel| {
        tel.graphs_replayed = 0;
        tel.total_launches = 0;
        tel.kv_pages_used = computeKvPagesUsed(state);
        tel.core_host_ns = elapsed_ns;
        tel.gpu_step_ns = elapsed_ns;
        if ((flags & abi.SF_STEP_FLAG_CAPTURE_PHASE) != 0 and tel.phases_cap > 0 and tel.phases != null) {
            const phases: [*]abi.SfPhaseSample = @ptrCast(tel.phases);
            phases[0] = std.mem.zeroes(abi.SfPhaseSample);
            phases[0].phase_id = 0;
            phases[0].launches = 0;
            phases[0].duration_ns = elapsed_ns;
            writeCStr(&phases[0].name, "step");
            tel.phases_written = 1;
        } else {
            tel.phases_written = 0;
        }
    }
    return abi.SF_OK;
}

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
    _ = ext_id_opt;
    return null;
}






