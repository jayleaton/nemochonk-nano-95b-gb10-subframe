const std = @import("std");

pub const Stream = ?*anyopaque;
pub const MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub extern "c" fn cudaSetDevice(device: c_int) c_int;
pub extern "c" fn cudaGetDeviceCount(count: *c_int) c_int;
pub extern "c" fn cudaDeviceGetAttribute(value: *c_int, attr: c_int, device: c_int) c_int;
pub extern "c" fn cudaMemGetInfo(free: *usize, total: *usize) c_int;
pub extern "c" fn cudaMalloc(dev_ptr: *?*anyopaque, size: usize) c_int;
pub extern "c" fn cudaFree(dev_ptr: ?*anyopaque) c_int;
pub extern "c" fn cudaMemcpy(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: c_int) c_int;
pub extern "c" fn cudaMemcpyAsync(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: c_int, stream: Stream) c_int;
pub extern "c" fn cudaMemsetAsync(dst: ?*anyopaque, value: c_int, count: usize, stream: Stream) c_int;
pub extern "c" fn cudaStreamCreate(stream: *Stream) c_int;
pub extern "c" fn cudaStreamDestroy(stream: Stream) c_int;
pub extern "c" fn cudaStreamSynchronize(stream: Stream) c_int;
pub extern "c" fn cudaStreamWaitEvent(stream: Stream, event: ?*anyopaque, flags: c_uint) c_int;
pub extern "c" fn cudaDeviceSynchronize() c_int;
pub extern "c" fn cudaGetErrorString(err: c_int) [*:0]const u8;
pub extern "c" fn cudaGetLastError() c_int;
pub extern "c" fn cudaEventCreate(event: *?*anyopaque) c_int;
pub extern "c" fn cudaEventDestroy(event: ?*anyopaque) c_int;
pub extern "c" fn cudaEventRecord(event: ?*anyopaque, stream: Stream) c_int;
pub extern "c" fn cudaEventSynchronize(event: ?*anyopaque) c_int;
pub extern "c" fn cudaEventElapsedTime(ms: *f32, start: ?*anyopaque, end: ?*anyopaque) c_int;
pub extern "c" fn cudaStreamBeginCapture(stream: Stream, mode: c_int) c_int;
pub extern "c" fn cudaStreamEndCapture(stream: Stream, graph: *?*anyopaque) c_int;
pub extern "c" fn cudaGraphInstantiateWithFlags(exec: *?*anyopaque, graph: ?*anyopaque, flags: c_ulonglong) c_int;
pub extern "c" fn cudaGraphLaunch(exec: ?*anyopaque, stream: Stream) c_int;
pub extern "c" fn cudaGraphExecDestroy(exec: ?*anyopaque) c_int;
pub extern "c" fn cudaGraphDestroy(graph: ?*anyopaque) c_int;

pub fn check(err: c_int) bool {
    return err == 0;
}

pub fn errString(err: c_int) []const u8 {
    return std.mem.span(cudaGetErrorString(err));
}

pub extern "c" fn nc_quantize_bf16_to_mxfp4(src: ?*const anyopaque, dst_fp4: ?*anyopaque, dst_ue8m0: ?*anyopaque, N: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_quantize_bf16_to_mxfp8_row(src: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_ue8m0: ?*anyopaque, N: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_f32_to_bf16(src: ?*const anyopaque, dst: ?*anyopaque, n: i64, stream: Stream) void;
pub extern "c" fn nc_bf16_to_fp16(src: ?*const anyopaque, dst: ?*anyopaque, n: i64, stream: Stream) void;

pub extern "c" fn nc_linear_mxfp8_bf16(X: ?*const anyopaque, W_data: ?*const anyopaque, W_scale: ?*const anyopaque, Y: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_linear_mxfp8_f32(X: ?*const anyopaque, W_data: ?*const anyopaque, W_scale: ?*const anyopaque, Y: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_linear_bf16_bf16(X: ?*const anyopaque, W: ?*const anyopaque, Y: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_linear_bf16_f32(X: ?*const anyopaque, W: ?*const anyopaque, Y: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) void;

pub extern "c" fn nc_embed_wide_init(token_ids: ?*const anyopaque, tok_embeddings: ?*const anyopaque, wide_streams: ?*anyopaque, T: c_int, D: c_int, num_streams: c_int, stream: Stream) void;
pub extern "c" fn nc_wide_read_rmsnorm(wide_streams: ?*const anyopaque, read_logit: ?*const anyopaque, norm_weight: ?*const anyopaque, out: ?*anyopaque, T: c_int, D: c_int, num_streams: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_wide_write_dual_read_rmsnorm(wide_streams: ?*anyopaque, update: ?*const anyopaque, extra_update: ?*const anyopaque, write_logit: ?*const anyopaque, retention_logit: ?*const anyopaque, max_forget: f32, read1_logit: ?*const anyopaque, norm1_weight: ?*const anyopaque, out1: ?*anyopaque, read2_logit: ?*const anyopaque, norm2_weight: ?*const anyopaque, out2: ?*anyopaque, T: c_int, D: c_int, num_streams: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_wide_write_dual_read_rmsnorm_fused_fast(wide_streams: ?*anyopaque, update: ?*const anyopaque, extra_update: ?*const anyopaque, write_logit: ?*const anyopaque, retention_logit: ?*const anyopaque, max_forget: f32, read1_logit: ?*const anyopaque, norm1_weight: ?*const anyopaque, out1: ?*anyopaque, q1_fp8: ?*anyopaque, q1_scale: ?*anyopaque, write_bf16_1: c_int, read2_logit: ?*const anyopaque, norm2_weight: ?*const anyopaque, out2: ?*anyopaque, write_bf16_2: c_int, write_wide: c_int, T: c_int, D: c_int, num_streams: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_wide_write_dual_update_dual_read_rmsnorm_fused_fast(wide_streams: ?*anyopaque, update1: ?*const anyopaque, write_logit1: ?*const anyopaque, retention_logit1: ?*const anyopaque, update2: ?*const anyopaque, extra_update2: ?*const anyopaque, write_logit2: ?*const anyopaque, retention_logit2: ?*const anyopaque, max_forget: f32, read1_logit: ?*const anyopaque, norm1_weight: ?*const anyopaque, out1: ?*anyopaque, q1_fp8: ?*anyopaque, q1_scale: ?*anyopaque, write_bf16_1: c_int, read2_logit: ?*const anyopaque, norm2_weight: ?*const anyopaque, out2: ?*anyopaque, write_bf16_2: c_int, T: c_int, D: c_int, num_streams: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_rmsnorm(x: ?*const anyopaque, weight: ?*const anyopaque, out: ?*anyopaque, T: c_int, D: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_layernorm(x: ?*const anyopaque, weight: ?*const anyopaque, bias: ?*const anyopaque, out: ?*anyopaque, T: c_int, D: c_int, in_stride: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_layernorm_quantize_fast(x: ?*const anyopaque, weight: ?*const anyopaque, bias: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_ue8m0: ?*anyopaque, T: c_int, D: c_int, in_stride: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_clamped_relu2(x: ?*const anyopaque, out: ?*anyopaque, n: i64, clamp_scale: f32, stream: Stream) void;
pub extern "c" fn nc_gdp_gated_rmsnorm(x: ?*const anyopaque, gate: ?*const anyopaque, gate_stride: c_int, weight: ?*const anyopaque, out: ?*anyopaque, T: c_int, n_heads: c_int, head_dim: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_gdp_gated_rmsnorm_quantize_fast(x: ?*const anyopaque, gate: ?*const anyopaque, gate_stride: c_int, weight: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_ue8m0: ?*anyopaque, T: c_int, n_heads: c_int, head_dim: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_gdp_causal_conv1d_silu_slots(qkv_in: ?*const anyopaque, in_row_stride: c_int, conv_w: ?*const anyopaque, descs: ?*const anyopaque, num_slots: c_int, gdp_idx: c_int, qkv_out: ?*anyopaque, conv_dim: c_int, max_rows: c_int, stream: Stream) void;
pub extern "c" fn nc_gdp_householder3_slots(qkv_conv: ?*const anyopaque, decay_beta: ?*const anyopaque, A_log: ?*const anyopaque, dt_bias: ?*const anyopaque, descs: ?*const anyopaque, num_slots: c_int, gdp_idx: c_int, out: ?*anyopaque, n_heads: c_int, decay_lower_bound: f32, stream: Stream) void;
pub extern "c" fn nc_gdp_conv_precompute_fused_fast(qkv_in: ?*const anyopaque, in_row_stride: c_int, conv_w: ?*const anyopaque, decay_beta: ?*const anyopaque, A_log: ?*const anyopaque, dt_bias: ?*const anyopaque, descs: ?*const anyopaque, num_slots: c_int, gdp_idx: c_int, qkv_out: ?*anyopaque, conv_dim: c_int, scalars: ?*anyopaque, n_heads: c_int, decay_lower_bound: f32, max_rows: c_int, stream: Stream) void;
pub extern "c" fn nc_gdp_conv_precompute_fused_fast_decode(qkv_in: ?*const anyopaque, in_row_stride: c_int, conv_w: ?*const anyopaque, decay_beta: ?*const anyopaque, A_log: ?*const anyopaque, dt_bias: ?*const anyopaque, descs: ?*const anyopaque, num_slots: c_int, gdp_idx: c_int, qkv_out: ?*anyopaque, conv_dim: c_int, scalars: ?*anyopaque, n_heads: c_int, decay_lower_bound: f32, max_rows: c_int, stream: Stream) void;
pub extern "c" fn nc_gdp_householder3_fast(qkv_conv: ?*const anyopaque, scalars: ?*const anyopaque, descs: ?*const anyopaque, num_slots: c_int, gdp_idx: c_int, out: ?*anyopaque, n_heads: c_int, stream: Stream) void;
pub extern "c" fn nc_gdp_householder3_fast_decode(qkv_conv: ?*const anyopaque, scalars: ?*const anyopaque, descs: ?*const anyopaque, num_slots: c_int, gdp_idx: c_int, out: ?*anyopaque, n_heads: c_int, stream: Stream) void;

pub extern "c" fn nc_dsa_indexer_prep_cache(q_raw: ?*const anyopaque, k_normed: ?*const anyopaque, weights_raw: ?*const anyopaque, weights_stride: c_int, q_fp8_out: ?*anyopaque, weights_out: ?*anyopaque, idx_base: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, dsa_n_heads: c_int, stream: Stream) void;
pub extern "c" fn nc_dsa_score(q_fp8: ?*const anyopaque, weights: ?*const anyopaque, idx_base: ?*const anyopaque, scores: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, dsa_n_heads: c_int, grid_blocks: c_int, stream: Stream) void;
pub extern "c" fn nc_dsa_gather_subrows(q_fp8_rows: ?*const anyopaque, weights_rows: ?*const anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, q_fp8_out: ?*anyopaque, weights_out: ?*anyopaque, sub_pos: ?*anyopaque, sub_slot: ?*anyopaque, row0: c_int, sub: c_int, dsa_n_heads: c_int, stream: Stream) void;
pub extern "c" fn nc_dsa_scatter_topk(topk_tmp: ?*const anyopaque, idx_topk: ?*anyopaque, row0: c_int, sub: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_dsa_score_tc(idx_q_fp8: ?*const anyopaque, idx_weights: ?*const anyopaque, idx_cache_base: ?*const anyopaque, row_start_base: c_int, rows_total: c_int, chunk_pos: c_int, max_seq_len: c_int, layer: c_int, scores_buf: ?*anyopaque, score_stride: c_int, key_blocks: c_int, batch_blocks: c_int, stream: Stream) void;
pub extern "c" fn nc_select_topk(scores: ?*const anyopaque, stride: c_int, topk_indices: ?*anyopaque, row_pos: ?*const anyopaque, T: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_select_topk_fp16(scores: ?*const anyopaque, stride: c_int, topk_indices: ?*anyopaque, row_pos: ?*const anyopaque, T: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_sparse_mqa_write_kv(qkv: ?*const anyopaque, kv_base: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, stream: Stream) void;
pub extern "c" fn nc_sparse_mqa_attn(qkv: ?*const anyopaque, kv_base: ?*const anyopaque, topk_indices: ?*const anyopaque, out: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, n_heads: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_sparse_mqa_tc(qkv: ?*const anyopaque, slot_kv_base: ?*const anyopaque, topk_indices: ?*const anyopaque, out: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, n_heads: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_sparse_mqa_tc_quant(qkv: ?*const anyopaque, slot_kv_base: ?*const anyopaque, topk_indices: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_scale: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, n_heads: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_sparse_mqa_tc_decode(qkv: ?*const anyopaque, slot_kv_base: ?*const anyopaque, topk_indices: ?*const anyopaque, out: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, n_heads: c_int, topk: c_int, stream: Stream) void;
pub extern "c" fn nc_sparse_mqa_tc_quant_decode(qkv: ?*const anyopaque, slot_kv_base: ?*const anyopaque, topk_indices: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_scale: ?*anyopaque, row_pos: ?*const anyopaque, row_slot: ?*const anyopaque, T: c_int, max_seq_len: c_int, layer: c_int, num_layers: c_int, n_heads: c_int, topk: c_int, stream: Stream) void;

pub extern "c" fn nc_sigmoid_bias_topk(logits: ?*const anyopaque, router_bias: ?*const anyopaque, topk_ids: ?*anyopaque, topk_weights: ?*anyopaque, T: c_int, num_experts: c_int, top_k: c_int, routed_scale: f32, bias_in_logit_space: c_int, stream: Stream) void;
pub extern "c" fn nc_sigmoid_bias_topk_fast(logits: ?*const anyopaque, router_bias: ?*const anyopaque, topk_ids: ?*anyopaque, topk_weights: ?*anyopaque, T: c_int, num_experts: c_int, top_k: c_int, routed_scale: f32, bias_in_logit_space: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_count(topk_ids: ?*const anyopaque, counts: ?*anyopaque, total: c_int, num_experts: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_prefix_sum(counts: ?*const anyopaque, offsets: ?*anyopaque, cursor: ?*anyopaque, num_experts: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_count_prefix_worklist(topk_ids: ?*const anyopaque, offsets: ?*anyopaque, cursor: ?*anyopaque, tile_offsets_w1: ?*anyopaque, tile_offsets_w2: ?*anyopaque, counters: ?*anyopaque, total: c_int, num_experts: c_int, bm: c_int, n_tiles_w1: c_int, n_tiles_w2: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_scatter(topk_ids: ?*const anyopaque, topk_weights: ?*const anyopaque, cursor: ?*anyopaque, group_token: ?*anyopaque, group_slot: ?*anyopaque, group_weight: ?*anyopaque, scratch: ?*anyopaque, total: c_int, top_k: c_int, num_experts: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_dispatch_fused(topk_ids: ?*const anyopaque, topk_weights: ?*const anyopaque, offsets: ?*anyopaque, cursor: ?*anyopaque, group_token: ?*anyopaque, group_slot: ?*anyopaque, group_weight: ?*anyopaque, active_experts: ?*anyopaque, total: c_int, top_k: c_int, num_experts: c_int, max_active: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_w1_grouped(x_latent: ?*const anyopaque, w1_data: ?*const anyopaque, w1_scale: ?*const anyopaque, group_token: ?*const anyopaque, offsets: ?*const anyopaque, active_experts: ?*const anyopaque, inter_out: ?*anyopaque, T: c_int, latent_dim: c_int, hidden_dim: c_int, clamp_scale: f32, num_experts: c_int, max_active: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_w2_masks(inter_out: ?*const anyopaque, mask: ?*anyopaque, total_assign: c_int, hidden_dim: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_w2_grouped(inter_out: ?*const anyopaque, x_mask: ?*const anyopaque, w2_data: ?*const anyopaque, w2_scale: ?*const anyopaque, group_token: ?*const anyopaque, group_slot: ?*const anyopaque, group_weight: ?*const anyopaque, offsets: ?*const anyopaque, active_experts: ?*const anyopaque, assign_out: ?*anyopaque, T: c_int, latent_dim: c_int, hidden_dim: c_int, num_experts: c_int, max_active: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_reduce_topk(assign_out: ?*const anyopaque, latent_o_f32: ?*anyopaque, T: c_int, latent_dim: c_int, top_k: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_reduce_rmsnorm_bf16(assign_out: ?*const anyopaque, weight: ?*const anyopaque, latent_n: ?*anyopaque, T: c_int, latent_dim: c_int, top_k: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_moe_w1_w4a8(quant_latent: ?*const anyopaque, quant_latent_scale: ?*const anyopaque, group_token: ?*const anyopaque, offsets: ?*const anyopaque, w1_data: ?*const anyopaque, w1_scale: ?*const anyopaque, inter_fp8: ?*anyopaque, inter_scale: ?*anyopaque, tile_offsets: ?*const anyopaque, counter: ?*anyopaque, E: c_int, N: c_int, K: c_int, n_tiles: c_int, clamp_scale: f32, stream: Stream) void;
pub extern "c" fn nc_moe_w1_w4a8_decode(quant_latent: ?*const anyopaque, quant_latent_scale: ?*const anyopaque, group_token: ?*const anyopaque, offsets: ?*const anyopaque, w1_data: ?*const anyopaque, w1_scale: ?*const anyopaque, inter_fp8: ?*anyopaque, inter_scale: ?*anyopaque, tile_offsets: ?*const anyopaque, counter: ?*anyopaque, E: c_int, N: c_int, K: c_int, n_tiles: c_int, clamp_scale: f32, stream: Stream) void;
pub extern "c" fn nc_moe_w2_w4a8(inter_fp8: ?*const anyopaque, inter_scale: ?*const anyopaque, w2_data: ?*const anyopaque, w2_scale: ?*const anyopaque, group_weight: ?*const anyopaque, group_slot: ?*const anyopaque, offsets: ?*const anyopaque, assign_out: ?*anyopaque, tile_offsets: ?*const anyopaque, counter: ?*anyopaque, E: c_int, N: c_int, K: c_int, n_tiles: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_w2_w4a8_decode(inter_fp8: ?*const anyopaque, inter_scale: ?*const anyopaque, w2_data: ?*const anyopaque, w2_scale: ?*const anyopaque, group_weight: ?*const anyopaque, group_slot: ?*const anyopaque, offsets: ?*const anyopaque, assign_out: ?*anyopaque, tile_offsets: ?*const anyopaque, counter: ?*anyopaque, E: c_int, N: c_int, K: c_int, n_tiles: c_int, stream: Stream) void;
pub extern "c" fn nc_moe_w1_w4a16(latent_bf16: ?*const anyopaque, group_token: ?*const anyopaque, offsets: ?*const anyopaque, w1_data: ?*const anyopaque, w1_scale: ?*const anyopaque, inter_bf16: ?*anyopaque, tile_offsets: ?*const anyopaque, counter: ?*anyopaque, E: c_int, N: c_int, K: c_int, n_tiles: c_int, clamp_scale: f32, stream: Stream) void;
pub extern "c" fn nc_moe_w2_w4a16(inter_bf16: ?*const anyopaque, w2_data: ?*const anyopaque, w2_scale: ?*const anyopaque, group_weight: ?*const anyopaque, group_slot: ?*const anyopaque, offsets: ?*const anyopaque, assign_out: ?*anyopaque, tile_offsets: ?*const anyopaque, counter: ?*anyopaque, E: c_int, N: c_int, K: c_int, n_tiles: c_int, stream: Stream) void;
pub extern "c" fn nc_reorder_experts_tiled(src: ?*const anyopaque, dst: ?*anyopaque, E: c_int, N: c_int, K: c_int, stream: Stream) void;

pub extern "c" fn nc_quantize_bf16_to_mxfp8_swz(src: ?*const anyopaque, opt_qscale_f32: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_ue8m0: ?*anyopaque, rows_valid: c_int, rows_pad: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_dequant_mxfp8_to_bf16(src_fp8: ?*const anyopaque, src_scale: ?*const anyopaque, dst_bf16: ?*anyopaque, N: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_clamped_relu2_quantize_mxfp8_swz(src: ?*const anyopaque, dst_fp8: ?*anyopaque, dst_ue8m0: ?*anyopaque, rows_valid: c_int, rows_pad: c_int, K: c_int, clamp_scale: f32, stream: Stream) void;

pub extern "c" fn nc_lt_create() ?*anyopaque;
pub extern "c" fn nc_lt_destroy(handle: ?*anyopaque) void;
pub extern "c" fn nc_lt_prewarm_all(handle: ?*anyopaque) c_int;
pub extern "c" fn nc_lt_mxfp8_bf16(handle: ?*anyopaque, X_fp8: ?*const anyopaque, X_scale: ?*const anyopaque, W_fp8: ?*const anyopaque, W_scale: ?*const anyopaque, Y_bf16: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) c_int;
pub extern "c" fn nc_lt_mxfp8_f32(handle: ?*anyopaque, X_fp8: ?*const anyopaque, X_scale: ?*const anyopaque, W_fp8: ?*const anyopaque, W_scale: ?*const anyopaque, Y_f32: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) c_int;
pub extern "c" fn nc_lt_bf16_bf16(handle: ?*anyopaque, X: ?*const anyopaque, W: ?*const anyopaque, Y: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) c_int;
pub extern "c" fn nc_lt_bf16_f32(handle: ?*anyopaque, X: ?*const anyopaque, W: ?*const anyopaque, Y: ?*anyopaque, M: c_int, N: c_int, K: c_int, stream: Stream) c_int;

pub extern "c" fn nc_copy_rows_strided(src: ?*const anyopaque, src_stride: c_int, dst: ?*anyopaque, dst_stride: c_int, rows: c_int, cols: c_int, stream: Stream) void;
pub extern "c" fn nc_mtp_concat_norms(embed: ?*const anyopaque, hidden: ?*const anyopaque, norm_e: ?*const anyopaque, norm_h: ?*const anyopaque, concat: ?*anyopaque, T: c_int, D: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_add_rmsnorm(a: ?*const anyopaque, b: ?*const anyopaque, weight: ?*const anyopaque, out: ?*anyopaque, T: c_int, D: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_add2_rmsnorm(a: ?*const anyopaque, b: ?*const anyopaque, residual: ?*const anyopaque, weight: ?*const anyopaque, out: ?*anyopaque, T: c_int, D: c_int, eps: f32, stream: Stream) void;
pub extern "c" fn nc_gather_slot_hidden(src_ptrs: ?*const anyopaque, slot_ids: ?*const anyopaque, dst_hidden: ?*anyopaque, n: c_int, D: c_int, stream: Stream) void;
pub extern "c" fn nc_gather_hidden_to_slots(src_hidden: ?*const anyopaque, slot_ids: ?*const anyopaque, dst_ptrs: ?*const anyopaque, n: c_int, D: c_int, stream: Stream) void;
pub extern "c" fn nc_mtp_update_hidden(final_hidden: ?*const anyopaque, accepted: ?*const anyopaque, slot_ids: ?*const anyopaque, dst_ptrs: ?*const anyopaque, n: c_int, K: c_int, D: c_int, stream: Stream) void;
pub extern "c" fn nc_argmax(logits: ?*const anyopaque, out_ids: ?*anyopaque, rows: c_int, vocab: c_int, stream: Stream) void;
pub extern "c" fn nc_argmax_multi(logits: ?*const anyopaque, out_ids: ?*anyopaque, part_vals: ?*anyopaque, part_ids: ?*anyopaque, rows: c_int, vocab: c_int, blocks_per_row: c_int, stream: Stream) void;
pub extern "c" fn nc_topk_lse(logits: ?*const anyopaque, out_ids: ?*anyopaque, out_logits: ?*anyopaque, out_lse: ?*anyopaque, rows: c_int, vocab: c_int, top_k: c_int, stream: Stream) void;

pub extern "c" fn nc_pca_scores(h_proj: ?*const anyopaque, u_fp8: ?*const anyopaque, u_scale: ?*const anyopaque, approx_scores: ?*anyopaque, T: c_int, vocab: c_int, rank: c_int, stream: Stream) void;
pub extern "c" fn nc_pca_select_topk(scores: ?*const anyopaque, out_ids: ?*anyopaque, T: c_int, vocab: c_int, k_short: c_int, sort_in_vals: ?*const anyopaque, sort_keys: ?*anyopaque, sort_vals: ?*anyopaque, temp_storage: ?*anyopaque, temp_bytes: c_int, stream: Stream) void;
pub extern "c" fn nc_fill_indices(dst: ?*anyopaque, n: c_int, stream: Stream) void;
pub extern "c" fn nc_lm_head_shortlist(hidden: ?*const anyopaque, lm_data: ?*const anyopaque, lm_scale: ?*const anyopaque, short_ids: ?*const anyopaque, out_logits: ?*anyopaque, T: c_int, k_short: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_shortlist_argmax(short_ids: ?*const anyopaque, short_logits: ?*const anyopaque, out_tokens: ?*anyopaque, T: c_int, k_short: c_int, stream: Stream) void;

pub extern "c" fn nc_mtp_build_verify(anchor: ?*const anyopaque, drafts: ?*const anyopaque, slot_ids: ?*const anyopaque, pos_offsets: ?*const anyopaque, conv_ptrs: ?*const anyopaque, ssm_ptrs: ?*const anyopaque, tokens_flat: ?*anyopaque, row_slot: ?*anyopaque, row_pos: ?*anyopaque, descs: ?*anyopaque, n: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_mtp_build_draft_rows(anchor: ?*const anyopaque, drafts: ?*const anyopaque, slot_ids: ?*const anyopaque, pos_offsets: ?*const anyopaque, tokens_out: ?*anyopaque, row_slot: ?*anyopaque, row_pos: ?*anyopaque, n: c_int, depth: c_int, stream: Stream) void;
pub extern "c" fn nc_mtp_accept_greedy(draft_tokens: ?*const anyopaque, target_tokens: ?*const anyopaque, accepted: ?*anyopaque, out_accepted_counts: ?*anyopaque, out_tokens: ?*anyopaque, n: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_copy_state_cond(snap_conv: ?*const anyopaque, conv: ?*const anyopaque, snap_ssm: ?*const anyopaque, ssm: ?*const anyopaque, slot_ids: ?*const anyopaque, accepted: ?*const anyopaque, n: c_int, K: c_int, conv_bytes: c_int, ssm_bytes: c_int, stream: Stream) void;
pub extern "c" fn nc_build_rollback_descs(accepted: ?*const anyopaque, slot_ids: ?*const anyopaque, pos_offsets: ?*const anyopaque, conv_ptrs: ?*const anyopaque, ssm_ptrs: ?*const anyopaque, descs: ?*anyopaque, n: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_mtp_build_catchup(drafts_last: ?*const anyopaque, slot_ids: ?*const anyopaque, pos_offsets: ?*const anyopaque, tokens_out: ?*anyopaque, row_slot: ?*anyopaque, row_pos: ?*anyopaque, n: c_int, K: c_int, stream: Stream) void;
pub extern "c" fn nc_mtp_gather_catchup_hidden(final_hidden: ?*const anyopaque, dst_hidden: ?*anyopaque, n: c_int, K: c_int, D: c_int, stream: Stream) void;
