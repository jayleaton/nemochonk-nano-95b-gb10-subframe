<p align="center">
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&logoColor=white" alt="Follow @jayleaton"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee: Support"></a>
</p>

Follow me on X for more updates: https://x.com/jayleaton  
Support my work here: https://buymeacoffee.com/jayleaton

# NemoChonk-Nano-95B-A7B on SubFrame (1× NVIDIA DGX Spark GB10)

**Powered by [SubFrame](https://github.com/jayleaton/subframe) ([subframe.sh](https://subframe.sh)) — Zig + CUDA (sm_121a) standalone model core.**

An original Zig SubFrame core (`sf_core_export_v1`, `SfCoreVtableV1`) and custom CUDA kernels for **mistralai/NemoChonk-Nano-95B-A7B-Preview**. The reference engine was used as a technical reference for model architecture, tensor naming/weight layout, math/config details, and benchmark targets. Low-level quantization/attention helper patterns and the PCA-256 LM-head shortlist concept are attributed to MiaAI-Lab under Apache-2.0; see `NOTICE`.

Target hardware: **1× NVIDIA DGX Spark (GB10, sm_121a, 128 GB)**, CUDA 13.2, Zig 0.17.0, SubFrame pinned to `bacc93dee20f7613695ee3f79427a5ff0659ab1f`.

## Headline Numbers

All numbers below are measured from the final merged `libnemochonk_nano_subframe.so` on the target DGX Spark GB10 host. **In-process** numbers come from `subframe bench-decode`; the BetterBench HTTP full suite was not re-run in this release pass, so no HTTP numbers are claimed here.

### In-process decode and MTP (64 steps, 8 warmup, greedy)

| Mode | Batch | tok/s | step ms | mean tok/slot-step |
|---|---:|---:|---:|---:|
| plain decode | 1 | 36.80 | 27.14 | 1.000 |
| plain decode | 2 | 70.80 | 28.27 | 1.000 |
| plain decode | 4 | 129.40 | 30.91 | 1.000 |
| plain decode | 8 | 182.70 | 43.79 | 1.000 |
| MTP=3 | 1 | 107.90 | 36.49 | 3.9375 |
| MTP=3 | 2 | 75.80 | 57.75 | 2.1875 |
| MTP=3 | 4 | 122.80 | 68.43 | 2.1015625 |
| MTP=3 | 8 | 220.40 | 76.28 | 2.1015625 |

**Plain decode vs GB10 DRAM roof:** `36.80 tok/s` at batch 1 is **76.8%** of the theoretical weight-bound ceiling (`47.9 tok/s`, calculated from the measured `260.3 GB/s` DRAM read bandwidth and `5.436 GB` per-token traffic including LM head). MTP=3 at batch 1 reaches `107.90 tok/s`, **56.3%** of the theoretical ideal full-accept MTP3 ceiling (`191.5 tok/s`, calculated from the same measured bandwidth). These are theoretical ceilings, not measured engine throughput.

### In-process prefill (chunked, `--prefill-chunk 32768`)

| Prompt tokens | tok/s | TTFT ms | MiaAI-Lab v1.1 tok/s | Delta vs Mia v1.1 |
|---:|---:|---:|---:|---:|
| 2,048 | 3,663.80 | 559.0 | n/a | n/a |
| 4,096 | 4,357.00 | 940.1 | 5,464.0 | -20.3% |
| 8,192 | 4,840.60 | 1,692.4 | 5,739.3 | -15.7% |
| 16,384 | 5,011.80 | 3,269.1 | 5,420.3 | -7.5% |
| 32,768 | 5,044.60 | 6,495.7 | 5,612.5 | -10.1% |
| 65,536 | 4,835.00 | 13,554.5 | 5,175.6 | -6.6% |
| 131,072 | 4,379.40 | 29,929.2 | 5,057.1 | -13.4% |
| 262,144 | 3,699.10 | 70,867.0 | 4,852.5 | -23.8% |

64K, 128K, and 256K complete with `MAX_CHUNK_ROWS=32768` (2, 4, and 8 chunks). MiaAI-Lab v1.1 4K/8K/32K values are engine-side medians from the reference benchmark; 16K/64K/128K/256K are MiaAI-Lab v1.1 public sparkDash medians from the MiaAI-Lab CHANGELOG. These prefill numbers use the lossless `W4A16` routed MoE required by the `M ≥ 8` quality gate; they are below MiaAI-Lab v1.1's `W4A4` prefill targets at every size. The speed trade-off is deliberate: the lossless path passes the cross-engine KL gate, while the faster `W4A4`/`W4A8` paths did not.

### Comparison vs MiaAI-Lab/NemoChonk-Engine v1.1 (decode)

MiaAI-Lab v1.1's published sparkDash decode targets are sampling (`T=1.0`, thinking on, 512K context): **76.4 / 127.4 / 204.8 / 307.3 tok/s** at concurrency 1/2/4/8. Our in-process greedy MTP=3 numbers are **107.9 / 75.8 / 122.8 / 220.4 tok/s** at batch 1/2/4/8. Batch 1 beats Mia's c1 target; batches 2/4/8 are below Mia's targets because the lossless `W4A16` verify path replaces the faster lossy `W4A4` path for `M ≥ 8` (and the synthetic bench prompt's MTP acceptance drops under the more accurate target logits). The comparison is not apples-to-apples on sampling vs greedy; the in-process MTP numbers are the head-to-head MTP scaling measurement. Quality was prioritized over speed here.

### Cold boot and SLOT_COW prefix cache

`recipe_testkit cold-warm` verdict: **PASS**.

- Cold boot: **22.040 s** from process start to `/health` 200 (trunk + MTP weights; the trunk-only prefill-batch3 build measured ~15.0 s).
- Cold request: 3,141 prompt tokens, cached 0, TTFT **0.8561 s**, prefill **3,668.83 tok/s**, decode **31.41 tok/s**.
- Warm request: 3,141 cached tokens reused via `SLOT_COW`, TTFT **0.2306 s**, decode **30.98 tok/s**, **3.712× TTFT speedup**.

### Quality and parity gates

| Gate | Result |
|---|---|
| `subframe check-abi --json` | `status: ok`, ABI 1.0, 12 checks including `slot_cow` and `in_model_mtp` |
| Greedy parity (plain decode) | **8/8** exact matches (`ALL_PARITY_OK True`) |
| Greedy parity (MTP=3) | **8/8** exact matches (`ALL_MTP_PARITY_OK True (8/8)`) |
| Cross-engine KL vs Mia Track A, `M < 8` decode | mean KL **0.002658** (< 0.01), top-1 **96.875%** (≥ 96%) — **PASS** |
| Cross-engine KL vs Mia Track A, `M ≥ 8` prefill | mean KL **0.007954** (< 0.01), p99 **0.041136** (< 0.05), top-1 **96.094%** (≥ 96%) — **PASS** |
| Cross-engine KL vs Mia Track A, boundary M=7/8/9 | all pass (mean KL ≤ 0.009745, p99 ≤ 0.022123, top-1 100%) — **PASS** |
| Cross-engine KL vs Mia Track A, MTP verify (256 positions, full-prefix) | mean KL **0.007836**, p99 **0.040164**, top-1 **97.656%** — **PASS** |
| Cross-engine KL vs Mia Track A, MTP verify (256 positions, chunked-prefix) | mean KL **0.006015**, p99 **0.030384**, top-1 **96.875%** — **PASS** |
| `subframe kl-eval` (decode16, 256 tokens, top-64) | `mean_kl: 0.0`, `peak_kl: 0.0`, `top1_match_rate: 1.0`, `missing_support_count: 0`, **0 NaNs** |

## Precision & Quality Honesty

- **Weight and activation precision:** Routed MoE weights are original MXFP4; BF16 linear projections are quantized to MXFP8 on load (Track-B style). For `M ≥ 8` (prefill, batched decode, and MTP verify), routed MoE uses `W4A16`: BF16 activations × MXFP4 weights dequantized to BF16 in shared memory, BF16 MMA (`mma.sync.aligned.m16n8k16`), FP32 `assign_out`, and FP32 `reduce_topk` before BF16 conversion. Dense/shared linear activations remain MXFP8. The MTP layer's routed MoE and the `slot_commit_batch` replay path also use `W4A16`. The `M < 8` decode path uses the exact decode path with `W4A16` MoE.
- **Why not `W4A8` or `W4A4`:** `W4A4` failed the `M ≥ 8` gate badly (mean KL 1.4237, top-1 54.69%). `W4A8` (FP8 activations × FP4 weights, `mxf8f6f4` MMA) was faster but failed the gate (mean KL 0.01202, p99 0.0753, top-1 93.75%); the hybrid BF16 w1 + `W4A8` w2 variant also failed p99 (0.0562). `W4A16` is the precision-matched path that passes every gate.
- **Speed trade-off:** `W4A16` BF16 MMA is slower than MiaAI-Lab v1.1's `W4A4` prefill path; prefill is 7.5–23.8% below Mia's published numbers and MTP batches 2/4/8 are below Mia's targets. This is the deliberate cost of not compromising on lossless quality.
- **MTP=3 + PCA-256 shortlist:** lossless relative to the core's own full 262K LM head (`8/8` exact greedy parity plain vs MTP=3).
- **`subframe kl-eval` (`0.0`):** self-consistency determinism (`core` vs `core`), not a cross-engine accuracy measurement.
- **Real cross-engine KL divergence vs Mia Track A:** measured across every dispatch regime on a 256-position real-text evaluation (top-64 logits, direction `KL(P_mia_trackA || P_subframe)`, same fail-closed float64 `topk_truncated_kl_approx` estimator as `subframe kl-eval`, 0 NaNs; receipt: `receipts/release-v1/cross-engine-kl-vs-mia-track-a.json`, with candidate binary SHA256 and commit SHA recorded).

| Regime | mean KL | p95 KL | p99 KL | peak KL | top-1 match | tokens compared |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` decode (`W4A16`) | 0.002658 | 0.01365 | 0.01612 | 0.02330 | 96.875% (248/256) | 256 |
| Boundary `M=7` (slow path) | 0.000688 | 0.001685 | 0.001685 | 0.001685 | 100% (7/7) | 7 |
| Boundary `M=8` (fast `W4A16`) | 0.009745 | 0.022123 | 0.022123 | 0.022123 | 100% (8/8) | 8 |
| Boundary `M=9` (fast `W4A16`) | 0.009187 | 0.022123 | 0.022123 | 0.022123 | 100% (9/9) | 9 |
| `M=256` prefill (`W4A16`) | 0.007954 | 0.02556 | 0.04114 | 0.11152 | 96.094% (246/256) | 256 |
| MTP verify 256, full-prefix (`W4A16`) | 0.007836 | 0.02885 | 0.04016 | 0.07670 | 97.656% (250/256) | 256 |
| MTP verify 256, chunked-prefix (`W4A16`) | 0.006015 | 0.01966 | 0.03038 | 0.13516 | 96.875% (248/256) | 256 |
| MTP verify `c=2` (8-row single step) | 0.010748 | 0.023758 | 0.023758 | 0.023758 | 100% (8/8) | 8 |

The `M ≥ 8` rows measure the shipped prefill/batched path (MXFP8 dense/shared activations plus `W4A16` routed MoE) against Mia Track A's BF16-activation prefill; they are the real measured cost of that path, not a self-consistency check. The 8-row `c=2` single-step sample has mean KL 0.010748 (slightly above 0.01) but the 256-position MTP verification regimes pass the gate.

## Quick Start (3 Commands)

Requirements: Zig 0.17.0, CUDA 13.2 (`nvcc`), Rust/Cargo, Git, Python 3 with `numpy` for the PCA sidecar, and a Hugging Face downloader (`hf` CLI or `huggingface_hub`).

```bash
./setup.sh    # clone pinned SubFrame, cargo build --release, build libnemochonk_nano_subframe.so (Zig + CUDA sm_121a)
./fetch.sh    # download mistralai/NemoChonk-Nano-95B-A7B-Preview, build tokenizer + PCA-256 sidecar
./run.sh      # launch subframe serve (OpenAI-compatible HTTP/SSE, MTP=3, 32K context, batch 8)
```

Overrides:

```bash
MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview ./fetch.sh
./run.sh --model /path/to/NemoChonk-Nano-95B-A7B-Preview --port 8080 --max-context-tokens 32768 --spec-mode mtp
```

`fetch.sh` builds the PCA-256 LM-head shortlist sidecar `sf_pca256.bin` via `scripts/build_pca_head.py`. The PCA-256 shortlist concept is credited to MiaAI-Lab (`NemoChonk-Engine`, `nc_pca256.bin`) under Apache-2.0 (see `NOTICE`); this implementation writes the sidecar the core loads (`sf_pca256.bin`).

## What Is In This Core

- **40 blocks / 72 sublayers:** 32 Gated DeltaProduct (GDP) mixers, 8 Sparse MQA + DSA indexer mixers, 28 latent-shortcut MoE FFNs (512 experts, top-10, latent 768, hidden 4096), 4 dense clamped-ReLU² FFNs (hidden 12288).
- **Wide residual stream:** 3 streams, max forget 0.1.
- **Vocabulary 262,144; hidden 3,072; max context 1,048,576** (core KV allocation follows requested `max_seq_len`).
- **Weights:** MXFP8 (block-32 UE8M0) for GDP/SMQA/dense/shared/LM-head projections; MXFP4 (block-32 UE8M0) for routed experts; BF16 for norms, gates, latent projections, conv weights, and embeddings.
- **MTP=3 in-model draft head** with PCA-256 LM-head shortlist, exact greedy verify/accept/rollback/catch-up, and `SLOT_COW` full-prefix slot cloning.
- **Dual-path kernel dispatch:** prefill and MTP verify use the fast path (GDP Householder algebraic expansion, `attn_tc.cu` Q/P swizzle, coalesced `dsa_score_tc`, and the `W4A16` routed MoE kernel with BM=96, BN=128, KSTAGE=64, BF16 MMA, FP32 reduce); the `M < 8` decode path uses the exact decode path with `W4A16` MoE. `slot_commit_batch` replay uses the fast `W4A16` path so verify state stays lossless.
- **Long context:** `MAX_CHUNK_ROWS=32768`, `MAX_ROWS=33024`, 64K/128K/256K prefill verified.
- **Branchless `float_to_ue8m0_ceil`** in `common.cuh`.

## Layout

- `src/core.zig` — SubFrame ABI vtable, slot lifecycle, step orchestration, KV/recurrent state, MTP draft/verify/rollback/catch-up, SLOT_COW.
- `src/weights.zig`, `src/safetensors.zig` — streaming safetensors loader and on-GPU MXFP8 quantization.
- `src/kernels/*.cu` — custom CUDA kernels for MXFP8/MXFP4 GEMV/GEMM, norms/wide residual, GDP conv/Householder recurrence, DSA indexer + FP8 sparse MQA, grouped MoE, LM head argmax/top-K/LSE, and MTP (with Apache-2.0 attribution in `NOTICE` for referenced helper patterns).
- `src/kernels/*_decode.cu` — decode/MTP-verify variants of the prefill kernels (attn_tc, gdp_fast, moe_mma) dispatched by row count.
- `src/config.zig` — model geometry and hybrid block pattern.
- `include/subframe_core.h` — SubFrame C11 ABI header.
- `hardware/gb10.toml` — hardware profile.
- `subframe.toml` — SubFrame manifest.
- `setup.sh`, `fetch.sh`, `run.sh` — 3-command public quick start.
- `scripts/` — tokenizer, PCA sidecar, and receipt helpers.
- `tests/` — plain and MTP=3 greedy parity tests.
- `receipts/release-v1/` — verified receipts for this release.

## Credits & Acknowledgments

This build stands on the work of others, and their contributions are gratefully acknowledged:

- **MiaAI-Lab ([@MiaAI_lab](https://x.com/MiaAI_lab))** — for [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) and [mia-ai.net/models/NemoChonk-Nano](https://mia-ai.net/models/NemoChonk-Nano). MiaAI-Lab inspired this build, pioneered NemoChonk-Nano on DGX Spark, documented the model architecture and the PCA-256 LM-head shortlist approach, and set the v1.1 benchmark target we measured against. The Zig SubFrame core and custom CUDA kernels in this repository are original implementations; low-level quantization/attention helper patterns and the PCA-256 LM-head shortlist concept are attributed to MiaAI-Lab under Apache-2.0 (see `NOTICE`).
- **Mistral AI** — for the model checkpoint [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **SubFrame** — [https://github.com/jayleaton/subframe](https://github.com/jayleaton/subframe) and [https://subframe.sh](https://subframe.sh), for the C11 Model Core ABI, Rust serving shell, BetterBench, and testkit.

## License

Apache-2.0 (see `LICENSE`). Model weights remain under their upstream license.
