#!/usr/bin/env python3
"""Build the clean-room PCA-256 draft LM-head sidecar (sf_pca256.bin).

The PCA-256 LM-head shortlist idea is credited to MiaAI-Lab (NemoChonk-Engine,
nc_pca256.bin); this clean-room implementation writes the sidecar the core loads.

Streams output.weight (BF16 [vocab, dim]) from the safetensors shards and runs
a randomized SVD to obtain:
  V_r        [rank, dim] BF16 right singular vectors
  U_r_fp8    [vocab, rank] FP8 E4M3 (left singular vectors * singular values)
  U_r_scale  [vocab] FP32 per-row scale

Sidecar layout: magic "SFPCA256" + <III dim, rank, vocab> + V_r + U_r_fp8 + U_r_scale.
"""
import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

MAGIC = b"SFPCA256"
CHUNK_ROWS = 16384


def find_tensor(model_dir, name):
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        if name in hdr:
            info = hdr[name]
            return path, 8 + hlen + info["data_offsets"][0], info["dtype"], tuple(info["shape"])
    raise SystemExit(f"tensor {name} not found in {model_dir}")


def bf16_to_f32(raw):
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype("<u2")


def f32_to_fp8_e4m3(x):
    """Clean-room vectorized FP8 E4M3FN encoder (bias 7, max 448)."""
    x = np.asarray(x, dtype=np.float32)
    u32 = x.view(np.uint32)
    sign = ((u32 >> np.uint32(31)) & np.uint32(1)).astype(np.uint8) << np.uint8(7)
    ax = np.abs(x)
    m, e = np.frexp(ax)  # ax = m * 2^e, m in [0.5, 1)
    exp_b = (e + 6).astype(np.int32)  # biased exponent for 1.f * 2^(e-1)
    # normal path
    mant_f = (2.0 * m - 1.0) * 8.0
    mant = np.rint(mant_f).astype(np.int32)
    carry = mant == 8
    mant = np.where(carry, 0, mant)
    exp_n = exp_b + carry.astype(np.int32)
    exp_n = np.clip(exp_n, 1, 15)
    mant = np.where(exp_n >= 15, np.minimum(mant, 6), mant)
    code_n = (exp_n.astype(np.uint8) << np.uint8(3)) | mant.astype(np.uint8)
    # subnormal path (exp_b <= 0)
    sub = np.rint(ax * 512.0).astype(np.int32)
    sub = np.clip(sub, 0, 8)
    code_s = np.where(sub >= 8, np.uint8(0x08), sub.astype(np.uint8))
    code = np.where(exp_b >= 1, code_n, code_s)
    code = np.where(ax == 0.0, np.uint8(0), code)
    return (code | sign).astype(np.uint8)


def read_chunk(f, offset, rows, dim):
    nbytes = rows * dim * 2
    f.seek(offset)
    raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise SystemExit("short read on output.weight")
    return bf16_to_f32(raw).reshape(rows, dim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--oversample", type=int, default=32)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20270101)
    args = ap.parse_args()

    path, data_off, dtype, shape = find_tensor(args.model_dir, "output.weight")
    if dtype != "BF16" or len(shape) != 2:
        raise SystemExit(f"unexpected output.weight dtype/shape: {dtype} {shape}")
    vocab, dim = shape
    rank = args.rank
    l = min(rank + args.oversample, vocab, dim)
    rng = np.random.default_rng(args.seed)
    omega = rng.standard_normal((dim, l), dtype=np.float32)

    def stream_matmul_right(mat):
        # returns A @ mat  [vocab, l]
        out = np.empty((vocab, l), dtype=np.float32)
        with open(path, "rb") as f:
            r0 = 0
            while r0 < vocab:
                nr = min(CHUNK_ROWS, vocab - r0)
                chunk = read_chunk(f, data_off + r0 * dim * 2, nr, dim)
                out[r0:r0 + nr] = chunk @ mat
                r0 += nr
        return out

    def stream_matmul_left(q):
        # returns A^T @ q  [dim, l]
        out = np.zeros((dim, l), dtype=np.float32)
        with open(path, "rb") as f:
            r0 = 0
            while r0 < vocab:
                nr = min(CHUNK_ROWS, vocab - r0)
                chunk = read_chunk(f, data_off + r0 * dim * 2, nr, dim)
                out += chunk.T @ q[r0:r0 + nr]
                r0 += nr
        return out

    def stream_qt_a(q):
        # returns Q^T @ A  [l, dim]
        out = np.zeros((l, dim), dtype=np.float32)
        with open(path, "rb") as f:
            r0 = 0
            while r0 < vocab:
                nr = min(CHUNK_ROWS, vocab - r0)
                chunk = read_chunk(f, data_off + r0 * dim * 2, nr, dim)
                out += q[r0:r0 + nr].T @ chunk
                r0 += nr
        return out

    y = stream_matmul_right(omega)
    q, _ = np.linalg.qr(y, mode="reduced")
    del y
    for _ in range(args.iters):
        z = stream_matmul_left(q)
        qz, _ = np.linalg.qr(z, mode="reduced")
        del z
        y = stream_matmul_right(qz)
        del qz
        q, _ = np.linalg.qr(y, mode="reduced")
        del y
    r = stream_qt_a(q)
    u_r, s, vt = np.linalg.svd(r, full_matrices=False)
    v_r = vt[:rank].astype(np.float32)
    u = q @ (u_r[:, :rank] * s[:rank][None, :])
    del q, r, u_r, vt, s
    amax = np.max(np.abs(u), axis=1, keepdims=True)
    scales = np.maximum(amax / 448.0, 1e-12).astype(np.float32).reshape(-1)
    scaled = u / scales[:, None]
    u_fp8 = f32_to_fp8_e4m3(scaled)
    v_bf16 = f32_to_bf16_u16(v_r)

    with open(args.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", dim, rank, vocab))
        f.write(v_bf16.tobytes())
        f.write(u_fp8.tobytes())
        f.write(scales.astype("<f4").tobytes())
    print(f"wrote {args.out}: dim={dim} rank={rank} vocab={vocab} bytes={os.path.getsize(args.out)}")


if __name__ == "__main__":
    main()
