const std = @import("std");
const config = @import("config.zig");
const st = @import("safetensors.zig");
const cuda = @import("cuda.zig");

pub const LoadError = error{ OutOfMemory, Io, MissingTensor, BadTensor, Cuda };

fn findOrPrint(archive: *const st.Archive, name: []const u8) LoadError!st.TensorLoc {
    return archive.find(name) orelse {
        std.debug.print("missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
}

const Piece = struct {
    weight_name: []const u8,
    scale_name: ?[]const u8 = null,
    row_offset: u32,
    rows: u32,
};

const CHUNK_ROWS: u32 = 8192;
const HOST_CHUNK: usize = 64 * 1024 * 1024;
const STAGING_BF16_BYTES: usize = 256 * 1024 * 1024;
const STAGING_QSCALE_BYTES: usize = 16 * 1024 * 1024;

fn cudaMallocTracked(allocs: *std.array_list.Managed(?*anyopaque), size: usize) LoadError!?*anyopaque {
    var ptr: ?*anyopaque = null;
    const err = cuda.cudaMalloc(&ptr, size);
    if (err != 0 or ptr == null) return error.OutOfMemory;
    allocs.append(ptr) catch return error.OutOfMemory;
    return ptr;
}

fn copyTensorSlice(
    archive: *const st.Archive,
    name: []const u8,
    src_off: u64,
    dst_gpu: ?*anyopaque,
    dst_off: u64,
    bytes: u64,
    host_buf: []u8,
) LoadError!void {
    const loc = try findOrPrint(archive, name);
    if (src_off + bytes > loc.size) return error.BadTensor;
    const base: [*]u8 = @ptrCast(dst_gpu.?);
    var done: u64 = 0;
    while (done < bytes) {
        const n64 = @min(bytes - done, @as(u64, host_buf.len));
        const n: usize = @intCast(n64);
        const got = archive.readChunk(loc, src_off + done, host_buf[0..n]) catch return error.Io;
        if (got != n) return error.Io;
        const dst_ptr: ?*anyopaque = @ptrCast(base + @as(usize, @intCast(dst_off + done)));
        const err = cuda.cudaMemcpy(dst_ptr, @ptrCast(host_buf.ptr), n, cuda.MEMCPY_HOST_TO_DEVICE);
        if (err != 0) return error.Cuda;
        done += n64;
    }
}

fn loadLinearMxfp8(
    archive: *const st.Archive,
    allocs: *std.array_list.Managed(?*anyopaque),
    out: *config.LinearMxfp8,
    N: u32,
    K: u32,
    pieces: []const Piece,
    use_ckpt_scales: bool,
    host_buf: []u8,
    staging_bf16: ?*anyopaque,
    staging_qscale: ?*anyopaque,
    stream: cuda.Stream,
) LoadError!void {
    const data_bytes: usize = @as(usize, N) * @as(usize, K);
    const scale_bytes: usize = @as(usize, N) * @as(usize, K / 32);
    const data_ptr = try cudaMallocTracked(allocs, data_bytes);
    const scale_ptr = try cudaMallocTracked(allocs, scale_bytes);
    out.data = @ptrCast(data_ptr);
    out.scale = @ptrCast(scale_ptr);
    out.N = N;
    out.K = K;
    const nbk = K / 32;
    for (pieces) |pc| {
        const wloc = try findOrPrint(archive, pc.weight_name);
        const expect_w: u64 = @as(u64, pc.rows) * @as(u64, K) * 2;
        if (wloc.size != expect_w) return error.BadTensor;
        if (use_ckpt_scales) {
            const sname = pc.scale_name orelse return error.MissingTensor;
            const sloc = try findOrPrint(archive, sname);
            const expect_s: u64 = @as(u64, pc.rows) * @as(u64, nbk) * 4;
            if (sloc.size != expect_s) return error.BadTensor;
        }
        var r: u32 = 0;
        while (r < pc.rows) : (r += CHUNK_ROWS) {
            const nr = @min(CHUNK_ROWS, pc.rows - r);
            const wbytes: u64 = @as(u64, nr) * @as(u64, K) * 2;
            try copyTensorSlice(archive, pc.weight_name, @as(u64, r) * @as(u64, K) * 2, staging_bf16, 0, wbytes, host_buf);
            if (use_ckpt_scales) {
                const sbytes: u64 = @as(u64, nr) * @as(u64, nbk) * 4;
                try copyTensorSlice(archive, pc.scale_name.?, @as(u64, r) * @as(u64, nbk) * 4, staging_qscale, 0, sbytes, host_buf);
            }
            const dst_data = out.data.? + @as(usize, pc.row_offset + r) * @as(usize, K);
            const dst_scale = out.scale.? + @as(usize, pc.row_offset + r) * @as(usize, nbk);
            cuda.nc_quantize_bf16_to_mxfp8_swz(
                staging_bf16,
                if (use_ckpt_scales) staging_qscale else null,
                @ptrCast(dst_data),
                @ptrCast(dst_scale),
                @intCast(nr),
                @intCast(nr),
                @intCast(K),
                stream,
            );
            if (cuda.cudaStreamSynchronize(stream) != 0) return error.Cuda;
        }
    }
    const bf16_bytes: usize = @as(usize, N) * @as(usize, K) * 2;
    const bf16_ptr = try cudaMallocTracked(allocs, bf16_bytes);
    out.bf16 = @ptrCast(@alignCast(bf16_ptr.?));
    cuda.nc_dequant_mxfp8_to_bf16(
        @ptrCast(out.data.?),
        @ptrCast(out.scale.?),
        @ptrCast(out.bf16.?),
        @intCast(N),
        @intCast(K),
        stream,
    );
    if (cuda.cudaStreamSynchronize(stream) != 0) return error.Cuda;
}

fn loadBf16Stacked(
    archive: *const st.Archive,
    allocs: *std.array_list.Managed(?*anyopaque),
    out: *config.LinearBf16,
    N: u32,
    K: u32,
    pieces: []const Piece,
    host_buf: []u8,
) LoadError!void {
    const bytes: usize = @as(usize, N) * @as(usize, K) * 2;
    const ptr = try cudaMallocTracked(allocs, bytes);
    out.data = @ptrCast(@alignCast(ptr.?));
    out.N = N;
    out.K = K;
    for (pieces) |pc| {
        const loc = try findOrPrint(archive, pc.weight_name);
        const expect: u64 = @as(u64, pc.rows) * @as(u64, K) * 2;
        if (loc.size != expect) return error.BadTensor;
        try copyTensorSlice(archive, pc.weight_name, 0, ptr, @as(u64, pc.row_offset) * @as(u64, K) * 2, expect, host_buf);
    }
}

fn loadBf16Direct(
    archive: *const st.Archive,
    allocs: *std.array_list.Managed(?*anyopaque),
    out: *config.LinearBf16,
    N: u32,
    K: u32,
    name: []const u8,
    host_buf: []u8,
) LoadError!void {
    const bytes: usize = @as(usize, N) * @as(usize, K) * 2;
    const ptr = try cudaMallocTracked(allocs, bytes);
    out.data = @ptrCast(@alignCast(ptr.?));
    out.N = N;
    out.K = K;
    try copyTensorSlice(archive, name, 0, ptr, 0, bytes, host_buf);
}

fn loadBf16Vec(
    archive: *const st.Archive,
    allocs: *std.array_list.Managed(?*anyopaque),
    out: *?[*]u16,
    count: u32,
    name: []const u8,
    host_buf: []u8,
) LoadError!void {
    const bytes: usize = @as(usize, count) * 2;
    const ptr = try cudaMallocTracked(allocs, bytes);
    out.* = @ptrCast(@alignCast(ptr.?));
    try copyTensorSlice(archive, name, 0, ptr, 0, bytes, host_buf);
}

fn loadF32Vec(
    archive: *const st.Archive,
    allocs: *std.array_list.Managed(?*anyopaque),
    out: *?[*]f32,
    count: u32,
    name: []const u8,
    host_buf: []u8,
) LoadError!void {
    const bytes: usize = @as(usize, count) * 4;
    const ptr = try cudaMallocTracked(allocs, bytes);
    out.* = @ptrCast(@alignCast(ptr.?));
    try copyTensorSlice(archive, name, 0, ptr, 0, bytes, host_buf);
}

fn loadExpertsPrefix(
    archive: *const st.Archive,
    allocs: *std.array_list.Managed(?*anyopaque),
    out: *config.MoeExperts,
    prefix: []const u8,
    host_buf: []u8,
    stream: cuda.Stream,
) LoadError!void {
    const E = config.MOE_EXPERTS;
    const H = config.MOE_EXPERT_HIDDEN;
    const L = config.MOE_LATENT_DIM;
    const w1_bytes: usize = @as(usize, E) * @as(usize, H) * @as(usize, (L / 2));
    const s1_bytes: usize = @as(usize, E) * @as(usize, H) * @as(usize, (L / 32));
    const w2_bytes: usize = @as(usize, E) * @as(usize, L) * @as(usize, (H / 2));
    const s2_bytes: usize = @as(usize, E) * @as(usize, L) * @as(usize, (H / 32));
    const w1_ptr = try cudaMallocTracked(allocs, w1_bytes);
    const s1_ptr = try cudaMallocTracked(allocs, s1_bytes);
    const w2_ptr = try cudaMallocTracked(allocs, w2_bytes);
    const s2_ptr = try cudaMallocTracked(allocs, s2_bytes);
    out.w1_data = @ptrCast(w1_ptr);
    out.w1_scale = @ptrCast(s1_ptr);
    out.w2_data = @ptrCast(w2_ptr);
    out.w2_scale = @ptrCast(s2_ptr);
    var tmp_w1: ?*anyopaque = null;
    var tmp_w2: ?*anyopaque = null;
    if (cuda.cudaMalloc(&tmp_w1, w1_bytes) != 0 or tmp_w1 == null) return error.OutOfMemory;
    if (cuda.cudaMalloc(&tmp_w2, w2_bytes) != 0 or tmp_w2 == null) {
        _ = cuda.cudaFree(tmp_w1);
        return error.OutOfMemory;
    }
    const per_w1: u64 = @as(u64, H) * @as(u64, (L / 2));
    const per_s1: u64 = @as(u64, H) * @as(u64, (L / 32));
    const per_w2: u64 = @as(u64, L) * @as(u64, (H / 2));
    const per_s2: u64 = @as(u64, L) * @as(u64, (H / 32));
    var name_buf: [128]u8 = undefined;
    var e: u32 = 0;
    while (e < E) : (e += 1) {
        const base_off: u64 = @as(u64, e);
        const n_w1 = std.fmt.bufPrint(&name_buf, "{s}.experts.{d}.w1.weight", .{ prefix, e }) catch unreachable;
        try copyTensorSlice(archive, n_w1, 0, tmp_w1, base_off * per_w1, per_w1, host_buf);
        const n_s1 = std.fmt.bufPrint(&name_buf, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }) catch unreachable;
        try copyTensorSlice(archive, n_s1, 0, s1_ptr, base_off * per_s1, per_s1, host_buf);
        const n_w2 = std.fmt.bufPrint(&name_buf, "{s}.experts.{d}.w2.weight", .{ prefix, e }) catch unreachable;
        try copyTensorSlice(archive, n_w2, 0, tmp_w2, base_off * per_w2, per_w2, host_buf);
        const n_s2 = std.fmt.bufPrint(&name_buf, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }) catch unreachable;
        try copyTensorSlice(archive, n_s2, 0, s2_ptr, base_off * per_s2, per_s2, host_buf);
    }
    cuda.nc_reorder_experts_tiled(tmp_w1, w1_ptr, @intCast(E), @intCast(H), @intCast(L), stream);
    cuda.nc_reorder_experts_tiled(tmp_w2, w2_ptr, @intCast(E), @intCast(L), @intCast(H), stream);
    if (cuda.cudaStreamSynchronize(stream) != 0) {
        _ = cuda.cudaFree(tmp_w1);
        _ = cuda.cudaFree(tmp_w2);
        return error.Cuda;
    }
    _ = cuda.cudaFree(tmp_w1);
    _ = cuda.cudaFree(tmp_w2);
}

const NameArena = struct {
    buf: [65536]u8 = undefined,
    len: usize = 0,
    fn fmt(self: *NameArena, comptime f: []const u8, args: anytype) []const u8 {
        const out = std.fmt.bufPrint(self.buf[self.len..], f, args) catch unreachable;
        self.len += out.len + 1;
        return out;
    }
};

pub fn loadAll(
    model_dir: []const u8,
    allocs: *std.array_list.Managed(?*anyopaque),
    stream: cuda.Stream,
) LoadError!config.Weights {
    const allocator = std.heap.c_allocator;
    var archive = st.Archive.init(allocator);
    defer archive.deinit();
    archive.openDir(model_dir) catch return error.Io;

    const host_buf = allocator.alloc(u8, HOST_CHUNK) catch return error.OutOfMemory;
    defer allocator.free(host_buf);

    var staging_bf16: ?*anyopaque = null;
    var staging_qscale: ?*anyopaque = null;
    if (cuda.cudaMalloc(&staging_bf16, STAGING_BF16_BYTES) != 0) return error.OutOfMemory;
    defer _ = cuda.cudaFree(staging_bf16);
    if (cuda.cudaMalloc(&staging_qscale, STAGING_QSCALE_BYTES) != 0) return error.OutOfMemory;
    defer _ = cuda.cudaFree(staging_qscale);

    var arena = NameArena{};
    var w = config.Weights{};

    // Global tensors
    {
        const bytes: usize = @as(usize, config.VOCAB_SIZE) * @as(usize, config.DIM) * 2;
        const ptr = try cudaMallocTracked(allocs, bytes);
        w.tok_embeddings = @ptrCast(@alignCast(ptr.?));
        try copyTensorSlice(&archive, "tok_embeddings.weight", 0, ptr, 0, bytes, host_buf);
    }
    {
        const pieces = [_]Piece{.{ .weight_name = "output.weight", .row_offset = 0, .rows = config.VOCAB_SIZE }};
        try loadLinearMxfp8(&archive, allocs, &w.lm_head, config.VOCAB_SIZE, config.DIM, &pieces, false, host_buf, staging_bf16, staging_qscale, stream);
    }
    try loadBf16Vec(&archive, allocs, &w.wide_readout_logit, 3, "wide_residual_readout.read_logit", host_buf);
    try loadBf16Vec(&archive, allocs, &w.final_norm, config.DIM, "norm.weight", host_buf);

    // Blocks
    for (config.BLOCKS, 0..) |spec, bi| {
        var blk = config.BlockWeights{ .spec = spec };
        const mixer_sub: u32 = @intCast(spec.mixer_sublayer_idx);
        const pfx = arena.fmt("layers.{d}", .{mixer_sub});

        const attn_norm_name = arena.fmt("{s}.attention_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &blk.attn_norm, config.DIM, attn_norm_name, host_buf);
        const ar_name = arena.fmt("{s}.attention_connection.reader.read_logit", .{pfx});
        try loadBf16Vec(&archive, allocs, &blk.attn_read_logit, 3, ar_name, host_buf);
        const aw_name = arena.fmt("{s}.attention_connection.writer.write_logit", .{pfx});
        try loadBf16Vec(&archive, allocs, &blk.attn_write_logit, 3, aw_name, host_buf);
        const aret_name = arena.fmt("{s}.attention_connection.writer.discount.retention_logit", .{pfx});
        try loadBf16Vec(&archive, allocs, &blk.attn_retention_logit, 3, aret_name, host_buf);

        if (spec.mixer == .gdp) {
            const wq = arena.fmt("{s}.attention.wq.weight", .{pfx});
            const wk = arena.fmt("{s}.attention.wk.weight", .{pfx});
            const wv = arena.fmt("{s}.attention.wv.weight", .{pfx});
            const wog = arena.fmt("{s}.attention.wo_gate.weight", .{pfx});
            const qkvg_pieces = [_]Piece{
                .{ .weight_name = wq, .row_offset = 0, .rows = config.GDP_Q_DIM },
                .{ .weight_name = wk, .row_offset = config.GDP_Q_DIM, .rows = config.GDP_K_DIM },
                .{ .weight_name = wv, .row_offset = config.GDP_Q_DIM + config.GDP_K_DIM, .rows = config.GDP_V_DIM },
                .{ .weight_name = wog, .row_offset = config.GDP_CONV_DIM, .rows = config.GDP_OUT_DIM },
            };
            try loadLinearMxfp8(&archive, allocs, &blk.gdp.wqkv_gate, config.GDP_QKVG_DIM, config.DIM, &qkvg_pieces, false, host_buf, staging_bf16, staging_qscale, stream);

            const wdec = arena.fmt("{s}.attention.w_decay.weight", .{pfx});
            const wbeta = arena.fmt("{s}.attention.w_beta.weight", .{pfx});
            const db_pieces = [_]Piece{
                .{ .weight_name = wdec, .row_offset = 0, .rows = config.GDP_HEADS },
                .{ .weight_name = wbeta, .row_offset = config.GDP_HEADS, .rows = config.GDP_HEADS * config.GDP_H_STEPS },
            };
            try loadBf16Stacked(&archive, allocs, &blk.gdp.w_decay_beta, config.GDP_DB_DIM, config.DIM, &db_pieces, host_buf);

            const wo_name = arena.fmt("{s}.attention.wo.weight", .{pfx});
            const wo_pieces = [_]Piece{.{ .weight_name = wo_name, .row_offset = 0, .rows = config.DIM }};
            try loadLinearMxfp8(&archive, allocs, &blk.gdp.wo, config.DIM, config.GDP_OUT_DIM, &wo_pieces, false, host_buf, staging_bf16, staging_qscale, stream);

            const qc = arena.fmt("{s}.attention.q_conv1d.weight", .{pfx});
            const kc = arena.fmt("{s}.attention.k_conv1d.weight", .{pfx});
            const vc = arena.fmt("{s}.attention.v_conv1d.weight", .{pfx});
            const conv_pieces = [_]Piece{
                .{ .weight_name = qc, .row_offset = 0, .rows = config.GDP_Q_DIM },
                .{ .weight_name = kc, .row_offset = config.GDP_Q_DIM, .rows = config.GDP_K_DIM },
                .{ .weight_name = vc, .row_offset = config.GDP_Q_DIM + config.GDP_K_DIM, .rows = config.GDP_V_DIM },
            };
            var conv_lin = config.LinearBf16{};
            try loadBf16Stacked(&archive, allocs, &conv_lin, config.GDP_CONV_DIM, config.GDP_CONV_KERNEL, &conv_pieces, host_buf);
            blk.gdp.conv_weight = conv_lin.data;

            const alog_name = arena.fmt("{s}.attention.decay.A_log", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.gdp.A_log, config.GDP_HEADS, alog_name, host_buf);
            const dtb_name = arena.fmt("{s}.attention.decay.dt_bias", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.gdp.dt_bias, config.GDP_HEADS, dtb_name, host_buf);
            const onorm_name = arena.fmt("{s}.attention.o_norm.weight", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.gdp.o_norm, config.GDP_OUT_DIM, onorm_name, host_buf);
        } else {
            const wq = arena.fmt("{s}.attention.wq.weight", .{pfx});
            const wqs = arena.fmt("{s}.attention.wq.qscale_weight", .{pfx});
            const wk = arena.fmt("{s}.attention.wk.weight", .{pfx});
            const wks = arena.fmt("{s}.attention.wk.qscale_weight", .{pfx});
            const wv = arena.fmt("{s}.attention.wv.weight", .{pfx});
            const wvs = arena.fmt("{s}.attention.wv.qscale_weight", .{pfx});
            const qkv_pieces = [_]Piece{
                .{ .weight_name = wq, .scale_name = wqs, .row_offset = 0, .rows = config.SMQA_Q_DIM },
                .{ .weight_name = wk, .scale_name = wks, .row_offset = config.SMQA_Q_DIM, .rows = config.SMQA_KV_DIM },
                .{ .weight_name = wv, .scale_name = wvs, .row_offset = config.SMQA_Q_DIM + config.SMQA_KV_DIM, .rows = config.SMQA_KV_DIM },
            };
            try loadLinearMxfp8(&archive, allocs, &blk.smqa.wqkv, config.SMQA_QKV_DIM, config.DIM, &qkv_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

            const wo = arena.fmt("{s}.attention.wo.weight", .{pfx});
            const wos = arena.fmt("{s}.attention.wo.qscale_weight", .{pfx});
            const wo_pieces = [_]Piece{.{ .weight_name = wo, .scale_name = wos, .row_offset = 0, .rows = config.DIM }};
            try loadLinearMxfp8(&archive, allocs, &blk.smqa.wo, config.DIM, config.SMQA_Q_DIM, &wo_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

            const iq = arena.fmt("{s}.attention.indexer.wq_b.weight", .{pfx});
            const iqs = arena.fmt("{s}.attention.indexer.wq_b.qscale_weight", .{pfx});
            const iq_pieces = [_]Piece{.{ .weight_name = iq, .scale_name = iqs, .row_offset = 0, .rows = config.DSA_Q_DIM }};
            try loadLinearMxfp8(&archive, allocs, &blk.smqa.idx_wq_b, config.DSA_Q_DIM, config.DIM, &iq_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

            const ik = arena.fmt("{s}.attention.indexer.wk.weight", .{pfx});
            const iwp = arena.fmt("{s}.attention.indexer.weights_proj.weight", .{pfx});
            const ik_pieces = [_]Piece{
                .{ .weight_name = ik, .row_offset = 0, .rows = config.DSA_HEAD_DIM },
                .{ .weight_name = iwp, .row_offset = config.DSA_HEAD_DIM, .rows = config.DSA_HEADS },
            };
            try loadBf16Stacked(&archive, allocs, &blk.smqa.idx_wk_wproj, config.DSA_KW_DIM, config.DIM, &ik_pieces, host_buf);

            const qnw = arena.fmt("{s}.attention.indexer.q_input_norm.weight", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.smqa.idx_q_norm_w, config.DIM, qnw, host_buf);
            const qnb = arena.fmt("{s}.attention.indexer.q_input_norm.bias", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.smqa.idx_q_norm_b, config.DIM, qnb, host_buf);
            const knw = arena.fmt("{s}.attention.indexer.k_norm.weight", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.smqa.idx_k_norm_w, config.DSA_HEAD_DIM, knw, host_buf);
            const knb = arena.fmt("{s}.attention.indexer.k_norm.bias", .{pfx});
            try loadBf16Vec(&archive, allocs, &blk.smqa.idx_k_norm_b, config.DSA_HEAD_DIM, knb, host_buf);
        }

        if (spec.ffn != .none) {
            const ffn_sub: u32 = @intCast(spec.ffn_sublayer_idx);
            var ffn_lid: u32 = ffn_sub;
            var fpfx = arena.fmt("layers.{d}", .{ffn_sub});
            var fn_name = arena.fmt("{s}.ffn_norm.weight", .{fpfx});
            if (archive.find(fn_name) == null) {
                ffn_lid = mixer_sub;
                fpfx = arena.fmt("layers.{d}", .{mixer_sub});
                fn_name = arena.fmt("{s}.ffn_norm.weight", .{fpfx});
            }
            try loadBf16Vec(&archive, allocs, &blk.ffn_norm, config.DIM, fn_name, host_buf);
            const fr_name = arena.fmt("{s}.ffn_connection.reader.read_logit", .{fpfx});
            try loadBf16Vec(&archive, allocs, &blk.ffn_read_logit, 3, fr_name, host_buf);
            const fw_name = arena.fmt("{s}.ffn_connection.writer.write_logit", .{fpfx});
            try loadBf16Vec(&archive, allocs, &blk.ffn_write_logit, 3, fw_name, host_buf);
            const fret_name = arena.fmt("{s}.ffn_connection.writer.discount.retention_logit", .{fpfx});
            try loadBf16Vec(&archive, allocs, &blk.ffn_retention_logit, 3, fret_name, host_buf);

            if (spec.ffn == .dense) {
                const d1 = arena.fmt("{s}.ffn.ffn.w1.weight", .{fpfx});
                const d1s = arena.fmt("{s}.ffn.ffn.w1.qscale_weight", .{fpfx});
                const d1_pieces = [_]Piece{.{ .weight_name = d1, .scale_name = d1s, .row_offset = 0, .rows = config.DENSE_HIDDEN }};
                try loadLinearMxfp8(&archive, allocs, &blk.dense.w1, config.DENSE_HIDDEN, config.DIM, &d1_pieces, true, host_buf, staging_bf16, staging_qscale, stream);
                const d2 = arena.fmt("{s}.ffn.ffn.w2.weight", .{fpfx});
                const d2s = arena.fmt("{s}.ffn.ffn.w2.qscale_weight", .{fpfx});
                const d2_pieces = [_]Piece{.{ .weight_name = d2, .scale_name = d2s, .row_offset = 0, .rows = config.DIM }};
                try loadLinearMxfp8(&archive, allocs, &blk.dense.w2, config.DIM, config.DENSE_HIDDEN, &d2_pieces, true, host_buf, staging_bf16, staging_qscale, stream);
            } else {
                const sn = arena.fmt("{s}.shortcut_moe_pre_norm.weight", .{fpfx});
                try loadBf16Vec(&archive, allocs, &blk.moe.shortcut_norm, config.DIM, sn, host_buf);
                const srl = arena.fmt("{s}.shortcut_moe_reader.read_logit", .{fpfx});
                try loadBf16Vec(&archive, allocs, &blk.moe.shortcut_read_logit, 3, srl, host_buf);
                const gw = arena.fmt("{s}.gate.weight", .{fpfx});
                try loadBf16Direct(&archive, allocs, &blk.moe.gate_weight, config.MOE_EXPERTS, config.DIM, gw, host_buf);
                const rb = arena.fmt("{s}.router_biases", .{fpfx});
                try loadF32Vec(&archive, allocs, &blk.moe.router_biases, config.MOE_EXPERTS, rb, host_buf);
                const rd = arena.fmt("{s}.routed_expert_down_proj.weight", .{fpfx});
                try loadBf16Direct(&archive, allocs, &blk.moe.routed_down, config.MOE_LATENT_DIM, config.DIM, rd, host_buf);
                const rn = arena.fmt("{s}.routed_expert_norm.weight", .{fpfx});
                try loadBf16Vec(&archive, allocs, &blk.moe.routed_norm, config.MOE_LATENT_DIM, rn, host_buf);
                const ru = arena.fmt("{s}.routed_expert_up_proj.weight", .{fpfx});
                try loadBf16Direct(&archive, allocs, &blk.moe.routed_up, config.DIM, config.MOE_LATENT_DIM, ru, host_buf);
                const sw1 = arena.fmt("{s}.shared_experts.w1.weight", .{fpfx});
                const sw1s = arena.fmt("{s}.shared_experts.w1.qscale_weight", .{fpfx});
                const sw1_pieces = [_]Piece{.{ .weight_name = sw1, .scale_name = sw1s, .row_offset = 0, .rows = config.MOE_SHARED_HIDDEN }};
                try loadLinearMxfp8(&archive, allocs, &blk.moe.shared_w1, config.MOE_SHARED_HIDDEN, config.DIM, &sw1_pieces, true, host_buf, staging_bf16, staging_qscale, stream);
                const sw2 = arena.fmt("{s}.shared_experts.w2.weight", .{fpfx});
                const sw2s = arena.fmt("{s}.shared_experts.w2.qscale_weight", .{fpfx});
                const sw2_pieces = [_]Piece{.{ .weight_name = sw2, .scale_name = sw2s, .row_offset = 0, .rows = config.DIM }};
                try loadLinearMxfp8(&archive, allocs, &blk.moe.shared_w2, config.DIM, config.MOE_SHARED_HIDDEN, &sw2_pieces, true, host_buf, staging_bf16, staging_qscale, stream);
                var epfx_buf: [64]u8 = undefined;
                const epfx = std.fmt.bufPrint(&epfx_buf, "layers.{d}", .{ffn_lid}) catch unreachable;
                try loadExpertsPrefix(&archive, allocs, &blk.moe.experts, epfx, host_buf, stream);
            }
        }
        w.blocks[bi] = blk;
    }

    // MTP draft layer (single layer, depth 3)
    {
        const pfx = "mtp_layers.0";
        try loadBf16Vec(&archive, allocs, &w.mtp.mtp_norm, config.DIM, "mtp_norm.weight", host_buf);
        try loadBf16Vec(&archive, allocs, &w.mtp.mtp_norm_e, config.DIM, "mtp_norm_e.weight", host_buf);
        try loadBf16Vec(&archive, allocs, &w.mtp.mtp_norm_h, config.DIM, "mtp_norm_h.weight", host_buf);
        const an = arena.fmt("{s}.attention_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.attn_norm, config.DIM, an, host_buf);
        const fnw = arena.fmt("{s}.ffn_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.ffn_norm, config.DIM, fnw, host_buf);
        const sn = arena.fmt("{s}.shortcut_moe_pre_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.shortcut_norm, config.DIM, sn, host_buf);

        const ml_pieces = [_]Piece{.{ .weight_name = "mtp_linear.weight", .scale_name = "mtp_linear.qscale_weight", .row_offset = 0, .rows = config.DIM }};
        try loadLinearMxfp8(&archive, allocs, &w.mtp.mtp_linear, config.DIM, config.MTP_LINEAR_K, &ml_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

        const wq = arena.fmt("{s}.attention.wq.weight", .{pfx});
        const wqs = arena.fmt("{s}.attention.wq.qscale_weight", .{pfx});
        const wk = arena.fmt("{s}.attention.wk.weight", .{pfx});
        const wks = arena.fmt("{s}.attention.wk.qscale_weight", .{pfx});
        const wv = arena.fmt("{s}.attention.wv.weight", .{pfx});
        const wvs = arena.fmt("{s}.attention.wv.qscale_weight", .{pfx});
        const qkv_pieces = [_]Piece{
            .{ .weight_name = wq, .scale_name = wqs, .row_offset = 0, .rows = config.SMQA_Q_DIM },
            .{ .weight_name = wk, .scale_name = wks, .row_offset = config.SMQA_Q_DIM, .rows = config.SMQA_KV_DIM },
            .{ .weight_name = wv, .scale_name = wvs, .row_offset = config.SMQA_Q_DIM + config.SMQA_KV_DIM, .rows = config.SMQA_KV_DIM },
        };
        try loadLinearMxfp8(&archive, allocs, &w.mtp.smqa.wqkv, config.SMQA_QKV_DIM, config.DIM, &qkv_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

        const wo = arena.fmt("{s}.attention.wo.weight", .{pfx});
        const wos = arena.fmt("{s}.attention.wo.qscale_weight", .{pfx});
        const wo_pieces = [_]Piece{.{ .weight_name = wo, .scale_name = wos, .row_offset = 0, .rows = config.DIM }};
        try loadLinearMxfp8(&archive, allocs, &w.mtp.smqa.wo, config.DIM, config.SMQA_Q_DIM, &wo_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

        const iq = arena.fmt("{s}.attention.indexer.wq_b.weight", .{pfx});
        const iqs = arena.fmt("{s}.attention.indexer.wq_b.qscale_weight", .{pfx});
        const iq_pieces = [_]Piece{.{ .weight_name = iq, .scale_name = iqs, .row_offset = 0, .rows = config.DSA_Q_DIM }};
        try loadLinearMxfp8(&archive, allocs, &w.mtp.smqa.idx_wq_b, config.DSA_Q_DIM, config.DIM, &iq_pieces, true, host_buf, staging_bf16, staging_qscale, stream);

        const ik = arena.fmt("{s}.attention.indexer.wk.weight", .{pfx});
        const iwp = arena.fmt("{s}.attention.indexer.weights_proj.weight", .{pfx});
        const ik_pieces = [_]Piece{
            .{ .weight_name = ik, .row_offset = 0, .rows = config.DSA_HEAD_DIM },
            .{ .weight_name = iwp, .row_offset = config.DSA_HEAD_DIM, .rows = config.DSA_HEADS },
        };
        try loadBf16Stacked(&archive, allocs, &w.mtp.smqa.idx_wk_wproj, config.DSA_KW_DIM, config.DIM, &ik_pieces, host_buf);

        const qnw = arena.fmt("{s}.attention.indexer.q_input_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.smqa.idx_q_norm_w, config.DIM, qnw, host_buf);
        const qnb = arena.fmt("{s}.attention.indexer.q_input_norm.bias", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.smqa.idx_q_norm_b, config.DIM, qnb, host_buf);
        const knw = arena.fmt("{s}.attention.indexer.k_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.smqa.idx_k_norm_w, config.DSA_HEAD_DIM, knw, host_buf);
        const knb = arena.fmt("{s}.attention.indexer.k_norm.bias", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.smqa.idx_k_norm_b, config.DSA_HEAD_DIM, knb, host_buf);

        const gw = arena.fmt("{s}.gate.weight", .{pfx});
        try loadBf16Direct(&archive, allocs, &w.mtp.moe.gate_weight, config.MOE_EXPERTS, config.DIM, gw, host_buf);
        const rb = arena.fmt("{s}.router_biases", .{pfx});
        try loadF32Vec(&archive, allocs, &w.mtp.moe.router_biases, config.MOE_EXPERTS, rb, host_buf);
        const rd = arena.fmt("{s}.routed_expert_down_proj.weight", .{pfx});
        try loadBf16Direct(&archive, allocs, &w.mtp.moe.routed_down, config.MOE_LATENT_DIM, config.DIM, rd, host_buf);
        const rn = arena.fmt("{s}.routed_expert_norm.weight", .{pfx});
        try loadBf16Vec(&archive, allocs, &w.mtp.moe.routed_norm, config.MOE_LATENT_DIM, rn, host_buf);
        const ru = arena.fmt("{s}.routed_expert_up_proj.weight", .{pfx});
        try loadBf16Direct(&archive, allocs, &w.mtp.moe.routed_up, config.DIM, config.MOE_LATENT_DIM, ru, host_buf);
        const sw1 = arena.fmt("{s}.shared_experts.w1.weight", .{pfx});
        const sw1s = arena.fmt("{s}.shared_experts.w1.qscale_weight", .{pfx});
        const sw1_pieces = [_]Piece{.{ .weight_name = sw1, .scale_name = sw1s, .row_offset = 0, .rows = config.MOE_SHARED_HIDDEN }};
        try loadLinearMxfp8(&archive, allocs, &w.mtp.moe.shared_w1, config.MOE_SHARED_HIDDEN, config.DIM, &sw1_pieces, true, host_buf, staging_bf16, staging_qscale, stream);
        const sw2 = arena.fmt("{s}.shared_experts.w2.weight", .{pfx});
        const sw2s = arena.fmt("{s}.shared_experts.w2.qscale_weight", .{pfx});
        const sw2_pieces = [_]Piece{.{ .weight_name = sw2, .scale_name = sw2s, .row_offset = 0, .rows = config.DIM }};
        try loadLinearMxfp8(&archive, allocs, &w.mtp.moe.shared_w2, config.DIM, config.MOE_SHARED_HIDDEN, &sw2_pieces, true, host_buf, staging_bf16, staging_qscale, stream);
        try loadExpertsPrefix(&archive, allocs, &w.mtp.moe.experts, pfx, host_buf, stream);
        w.mtp.moe.shortcut_norm = w.mtp.shortcut_norm;
    }
    return w;
}
