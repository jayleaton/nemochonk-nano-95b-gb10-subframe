const std = @import("std");

pub extern "c" fn open(path: [*:0]const u8, flags: c_int, mode: c_int) c_int;
pub extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
pub extern "c" fn close(fd: c_int) c_int;

pub const Timespec = extern struct {
    tv_sec: i64,
    tv_nsec: i64,
};

pub extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;

pub fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(1, &ts);
    const sec: u64 = if (ts.tv_sec > 0) @intCast(ts.tv_sec) else 0;
    const nsec: u64 = if (ts.tv_nsec > 0) @intCast(ts.tv_nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}
