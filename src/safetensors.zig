const std = @import("std");
const libc = @import("libc.zig");

pub const DType = enum { bf16, f32, u8, other };

pub const TensorLoc = struct {
    shard_idx: usize,
    offset: u64,
    size: u64,
    dtype: DType,
};

const Shard = struct {
    fd: c_int,
    data_offset: u64,
};

const SHARD_NAMES = [_][]const u8{
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
};

pub const Archive = struct {
    allocator: std.mem.Allocator,
    shards: std.array_list.Managed(Shard),
    map: std.StringHashMap(TensorLoc),

    pub fn init(allocator: std.mem.Allocator) Archive {
        return .{
            .allocator = allocator,
            .shards = std.array_list.Managed(Shard).init(allocator),
            .map = std.StringHashMap(TensorLoc).init(allocator),
        };
    }

    pub fn deinit(self: *Archive) void {
        var it = self.map.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
        }
        self.map.deinit();
        for (self.shards.items) |*s| {
            _ = libc.close(s.fd);
        }
        self.shards.deinit();
    }

    pub fn openDir(self: *Archive, model_dir: []const u8) !void {
        for (SHARD_NAMES, 0..) |name, shard_idx| {
            const full = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ model_dir, name });
            defer self.allocator.free(full);
            const full_z = try self.allocator.allocSentinel(u8, full.len, 0);
            defer self.allocator.free(full_z);
            @memcpy(full_z[0..full.len], full);
            const fd = libc.open(full_z.ptr, 0, 0);
            if (fd < 0) return error.BadSafetensors;
            errdefer _ = libc.close(fd);
            var len_buf: [8]u8 = undefined;
            if (libc.pread(fd, &len_buf, 8, 0) != 8) return error.BadSafetensors;
            const header_len = std.mem.readInt(u64, &len_buf, .little);
            if (header_len == 0 or header_len > 64 * 1024 * 1024) return error.BadSafetensors;
            const header_buf = try self.allocator.alloc(u8, @intCast(header_len));
            defer self.allocator.free(header_buf);
            if (libc.pread(fd, header_buf.ptr, header_buf.len, 8) != @as(isize, @intCast(header_len))) return error.BadSafetensors;
            const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, header_buf, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensors;
            const data_offset: u64 = 8 + header_len;
            try self.shards.append(.{ .fd = fd, .data_offset = data_offset });
            var obj_it = parsed.value.object.iterator();
            while (obj_it.next()) |entry| {
                const tname = entry.key_ptr.*;
                if (std.mem.eql(u8, tname, "__metadata__")) continue;
                const val = entry.value_ptr.*;
                if (val != .object) continue;
                const dtype_v = val.object.get("dtype") orelse continue;
                const offs_v = val.object.get("data_offsets") orelse continue;
                if (dtype_v != .string or offs_v != .array) continue;
                if (offs_v.array.items.len < 2) continue;
                const start_i = offs_v.array.items[0];
                const end_i = offs_v.array.items[1];
                if (start_i != .integer or end_i != .integer) continue;
                const start: u64 = @intCast(start_i.integer);
                const end: u64 = @intCast(end_i.integer);
                if (end < start) continue;
                const dt = if (std.mem.eql(u8, dtype_v.string, "BF16"))
                    DType.bf16
                else if (std.mem.eql(u8, dtype_v.string, "F32"))
                    DType.f32
                else if (std.mem.eql(u8, dtype_v.string, "U8"))
                    DType.u8
                else
                    DType.other;
                const key = try self.allocator.dupe(u8, tname);
                try self.map.put(key, .{
                    .shard_idx = shard_idx,
                    .offset = data_offset + start,
                    .size = end - start,
                    .dtype = dt,
                });
            }
        }
    }

    pub fn find(self: *const Archive, name: []const u8) ?TensorLoc {
        return self.map.get(name);
    }

    pub fn readChunk(self: *const Archive, loc: TensorLoc, tensor_offset: u64, dst: []u8) !usize {
        if (tensor_offset >= loc.size) return 0;
        const remain = loc.size - tensor_offset;
        const want: usize = @intCast(@min(@as(u64, dst.len), remain));
        const shard = &self.shards.items[loc.shard_idx];
        var got: usize = 0;
        while (got < want) {
            const n = libc.pread(shard.fd, dst[got..].ptr, want - got, @intCast(loc.offset + tensor_offset + got));
            if (n <= 0) break;
            got += @intCast(n);
        }
        return got;
    }
};
