const std = @import("std");

const KERNELS = [_][]const u8{
    "quant",
    "gemm",
    "gemm_lt",
    "norm",
    "smqa",
    "moe",
    "moe_mma",
    "attn_tc",
    "dsa_tc",
    "gdp_fast",
    "lm_head",
    "attn_tc_decode",
    "gdp_fast_decode",
    "moe_mma_decode",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const sm = b.option(u32, "sm", "CUDA SM architecture") orelse 121;
    const nvcc = b.option([]const u8, "nvcc", "Path to nvcc") orelse "/usr/local/cuda/bin/nvcc";
    const nvcc_dir = std.fs.path.dirname(nvcc) orelse "/usr/local/cuda/bin";
    const cuda_root = std.fs.path.dirname(nvcc_dir) orelse "/usr/local/cuda";

    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });

    const mod = b.createModule(.{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = c_abi.createModule() },
        },
    });

    for (KERNELS) |name| {
        const cmd = b.addSystemCommand(&.{ nvcc, "-O3", "-std=c++17", "--use_fast_math", b.fmt("-I{s}/include/cccl", .{cuda_root}) });
        cmd.addArg(b.fmt("-gencode=arch=compute_{d}a,code=sm_{d}a", .{ sm, sm }));
        cmd.addArg("-Xcompiler");
        cmd.addArg("-fPIC");
        cmd.addArg("-Xcompiler");
        cmd.addArg("-mno-outline-atomics");
        cmd.addPrefixedDirectoryArg("-I", b.path("src/kernels"));
        cmd.addArg("-c");
        cmd.addFileArg(b.path(b.fmt("src/kernels/{s}.cu", .{name})));
        cmd.addArg("-o");
        const obj = cmd.addOutputFileArg(b.fmt("{s}.o", .{name}));
        mod.addObjectFile(obj);
    }

    mod.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib64", .{cuda_root}) });
    mod.linkSystemLibrary("cudart", .{});
    mod.linkSystemLibrary("cuda", .{});
    mod.linkSystemLibrary("cublasLt", .{});
    mod.linkSystemLibrary("cublas", .{});
    mod.linkSystemLibrary("pthread", .{});
    mod.linkSystemLibrary("dl", .{});
    mod.linkSystemLibrary("m", .{});
    mod.linkSystemLibrary("atomic", .{});
    mod.linkSystemLibrary("stdc++", .{});
    mod.linkSystemLibrary("gcc_s", .{});

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "nemochonk_nano_subframe",
        .root_module = mod,
    });
    b.installArtifact(lib);
}
