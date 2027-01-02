<p align="center">
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&logoColor=white" alt="Follow @jayleaton"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee: Support"></a>
</p>

Follow me on X for more updates: https://x.com/jayleaton  
Support my work here: https://buymeacoffee.com/jayleaton

# NemoChonk-Nano-95B-A7B on SubFrame (1× NVIDIA DGX Spark GB10)

**Powered by [SubFrame](https://github.com/jayleaton/subframe) ([subframe.sh](https://subframe.sh)) — Zig + CUDA (sm_121a) standalone model core.**

An original SubFrame-native Zig + CUDA implementation (`sf_core_export_v1`, `SfCoreVtableV1`) for **mistralai/NemoChonk-Nano-95B-A7B-Preview**, with small low-level CUDA quantization/scaling helpers adapted from `MiaAI-Lab/NemoChonk-Engine` (Apache-2.0), attributed in `NOTICE` and file headers. The reference engine was used as a technical reference for model architecture, tensor naming/weight layout, math/config details, and benchmark targets. The PCA-256 LM-head shortlist concept is also attributed to MiaAI-Lab under Apache-2.0; see `NOTICE`.

Target hardware: **1× NVIDIA DGX Spark (GB10, sm_121a, 128 GB)**, CUDA 13.2, Zig 0.17.0. Standard build/serve pins SubFrame `bacc93dee20f7613695ee3f79427a5ff0659ab1f`; `scripts/rc-gate.sh` requires `jayleaton/subframe` with PR #71 + PR #72 merged (combined commit `5348d367829d2540d5a0421d50228bfb772c5772`) because `bacc93d`'s `kl-eval` lacks `--release-matrix` and `--precision-matrix`.

## Headline Numbers

All numbers below are measured from the final merged `libnemochonk_nano_subframe.so` on the target DGX Spark GB10 host. **In-process** numbers come from `subframe bench-decode`; the BetterBench HTTP full suite was not re-run in this release pass, so no HTTP numbers are claimed here.

### In-process decode and MTP (64 steps, 8 warmup, greedy)

| Mode | Batch | tok/s | step ms | mean tok/slot-step |
|---|---:|---:|---:|---:|
| plain decode | 1 | 37.02 | 27.01 | 1.000 |
| plain decode | 2 | 71.01 | 28.16 | 1.000 |
| plain decode | 4 | 128.92 | 31.03 | 1.000 |
| plain decode | 8 | 165.98 | 48.20 | 1.000 |
| MTP=3 | 1 | 106.32 | 37.03 | 3.9375 |
| MTP=3 | 2 | 146.01 | 53.93 | 3.9375 |
| MTP=3 | 4 | 175.68 | 89.65 | 3.9375 |
| MTP=3 | 8 | 348.48 | 83.22 | 3.625 |

**Plain decode vs GB10 DRAM roof:** `37.02 tok/s` at batch 1 is **77.3%** of the theoretical weight-bound ceiling (`47.9 tok/s`, calculated from the measured `260.3 GB/s` DRAM read bandwidth and `5.436 GB` per-token traffic including LM head). MTP=3 at batch 1 reaches `106.32 tok/s`, **55.5%** of the theoretical ideal full-accept MTP3 ceiling (`191.5 tok/s`, calculated from the same measured bandwidth). These are theoretical ceilings, not measured engine throughput.

### In-process prefill (chunked, `--prefill-chunk 32768`)

| Prompt tokens | tok/s | TTFT ms | MiaAI-Lab v1.1 tok/s | Delta vs Mia v1.1 |
|---:|---:|---:|---:|---:|
| 2,048 | 2,877.89 | 711.6 | n/a | n/a |
| 4,096 | 3,522.35 | 1,162.9 | 5,464.0 | -35.5% |
| 8,192 | 3,994.88 | 2,050.6 | 5,739.3 | -30.4% |
| 16,384 | 4,182.83 | 3,917.0 | 5,420.3 | -22.8% |
| 32,768 | 4,202.68 | 7,796.9 | 5,612.5 | -25.1% |
| 65,536 | 3,974.04 | 16,491.0 | 5,175.6 | -23.2% |
| 131,072 | 3,471.91 | 37,752.2 | 5,057.1 | -31.3% |
| 262,144 | 2,744.15 | 95,528.3 | 4,852.5 | -43.4% |

64K, 128K, and 256K complete with `MAX_CHUNK_ROWS=32768` (2, 4, and 8 chunks). MiaAI-Lab v1.1 4K/8K/32K values are engine-side medians from the reference benchmark; 16K/64K/128K/256K are MiaAI-Lab v1.1 public sparkDash medians from the MiaAI-Lab CHANGELOG. These prefill numbers use BF16 activations, MXFP8/MXFP4 weights, and the precision-matched (`PRECISION_MATCHED`, zero extra quantization) `W4A16` routed MoE required by the `M ≥ 8` quality gate; they are below MiaAI-Lab v1.1's `W4A4` prefill targets at every size. The deterministic MoE scatter and top-k selection required for bit-reproducible hot/cold KV parity add overhead at long context. The speed trade-off is deliberate: the precision-matched path passes the cross-engine KL gate and the RC precision matrix, while the faster `W4A4`/`W4A8` paths did not.

### Comparison vs MiaAI-Lab/NemoChonk-Engine v1.1 (decode)

MiaAI-Lab v1.1's published sparkDash decode targets are sampling (`T=1.0`, thinking on, 512K context): **76.4 / 127.4 / 204.8 / 307.3 tok/s** at concurrency 1/2/4/8. Our in-process greedy MTP=3 numbers are **106.32 / 146.01 / 175.68 / 348.48 tok/s** at batch 1/2/4/8. Batches 1, 2, and 8 beat Mia's targets; batch 4 is 14.2% below Mia's c4 target. The comparison is not apples-to-apples on sampling vs greedy; the in-process MTP numbers are the head-to-head MTP scaling measurement. Quality was prioritized over speed here.

### Cold boot and SLOT_COW prefix cache

`recipe_testkit cold-warm` verdict: **PASS**.

- Cold boot: **37.074 s** from process start to `/health` 200 (trunk + MTP weights; the BF16 weight copies add load time).
- Cold request: 3,135 prompt tokens, cached 0, TTFT **0.9499 s**, prefill **3,300.46 tok/s**, decode **30.38 tok/s**.
- Warm request: 3,135 cached tokens reused via `SLOT_COW`, TTFT **0.2440 s**, decode **30.08 tok/s**, **3.893× TTFT speedup**.

Receipt: `receipts/release-v2-lossless/cold-warm.json`.

### Quality and parity gates

| Gate | Result |
|---|---|
| `subframe check-abi --json` | `status: ok`, ABI 1.0, 12 checks including `slot_cow` and `in_model_mtp` |
| Greedy parity (plain decode) | **8/8** exact matches (`ALL_PARITY_OK True`) |
| Greedy parity (MTP=3) | **8/8** exact matches (`ALL_MTP_PARITY_OK True (8/8)`) |
| Cross-engine KL vs Mia Track A, `M < 8` decode | mean KL **0.002658** (< 0.01), top-1 **96.875%** (≥ 96%) — **PASS** |
| Cross-engine KL vs Mia Track A, `M ≥ 8` prefill | mean KL **0.003327** (< 0.01), p99 **0.028830** (< 0.05), top-1 **97.656%** (≥ 96%) — **PASS** |
| Cross-engine KL vs Mia Track A, boundary M=7/8/9 | all pass (mean KL ≤ 0.000971, p99 ≤ 0.002956, top-1 100%) — **PASS** |
| Cross-engine KL vs Mia Track A, MTP verify (256 positions, full-prefix, c=8, M=32 fast verify) | mean KL **0.003042**, p99 **0.017508**, top-1 **98.047%** — **PASS** |
| Cross-engine KL vs Mia Track A, MTP verify (256 positions, chunked-prefix, c=8, M=32 fast verify) | mean KL **0.002443**, p99 **0.016833**, top-1 **98.828%** — **PASS** |
| Cross-engine KL vs Mia Track A, long chunked prefill 4,096 (4×1,024 chunks, tail 256) | mean KL **0.003380**, p99 **0.028126**, top-1 **98.047%** — **PASS** |
| Cross-engine KL vs Mia Track A, long KV reuse/continuation 4,096 (3,840 prefix + 256, SLOT_COW) | mean KL **0.003180**, p99 **0.023468**, top-1 **97.656%** — **PASS** |
| `subframe kl-eval` (decode16, 256 tokens, top-64) | `mean_kl: 0.0`, `peak_kl: 0.0`, `top1_match_rate: 1.0`, `missing_support_count: 0`, **0 NaNs** |
| RC release matrix (`kl-eval --release-matrix`) | **`PRECISION_MATCHED`** (zero extra quantization), 10/10 regimes; `bit_identical_logits: false`; greedy top-1 **98.05%** (5/256 greedy argmax differences) |

### Release-candidate gate (`scripts/rc-gate.sh`)

`scripts/rc-gate.sh` runs the official SubFrame RC gate end-to-end against this checkout (no hardcoded private paths or hostnames; all defaults are relative to the checkout and overridable by flags or environment variables). Runner revision: `scripts/rc-gate.sh` requires `jayleaton/subframe` with PR #71 + PR #72 merged (combined commit `5348d367829d2540d5a0421d50228bfb772c5772`); standard build/serve in `setup.sh` remains pinned to `bacc93dee20f7613695ee3f79427a5ff0659ab1f`. Receipts are in `receipts/release-v2-lossless/`, and `receipts/release-v2-lossless/MANIFEST.json` binds the code commit SHA, binary SHA256, SubFrame runner commit, and SHA256 of every receipt file.

| RC gate step | Result |
|---|---|
| `subframe kl-eval --release-matrix` | **PASS**, 10/10 regimes, `kl_verdict=PRECISION_MATCHED`; mean KL 0.00277, p99 0.02479, peak 0.03291, top-1 98.047% over 2,560 positions |
| `subframe gate --release-candidate --kl-receipt` | **PASS**, 13/13 checks: hashes, cache_parity, long_context, nondeterminism, canary, mmlu (181/200), grounded (17/17 right, 0 fabricated), tools (8/8), readiness (3/3), image_prefix_cache, cold_warm, coding_acceptance (4/4), kl_eval |
| `subframe bench-decode --verify-kl-receipt` | **PASS**, `quality_join_verified: true` |
| `recipe_testkit publish-check --history` | **PASS** |

RC gate cold-warm check: cold TTFT 0.9882 s, warm TTFT 0.2837 s, speedup 3.483×, warm cached 3,144 tokens, warm decode 47.19 tok/s.

All 10 RC regimes report `bit_identical_logits: false`; greedy top-1 matches **98.05%** (5/256 greedy argmax differences vs Mia Track A; `mean_kl = 0.00277`, `p99 = 0.02479`). The SubFrame taxonomy verdict is **`PRECISION_MATCHED` (zero extra quantization)**, not bit-identical `LOSSLESS`.

## Precision & Quality Honesty

- **Weight and activation precision:** Routed MoE weights are original MXFP4; dense/shared/trunk/LM-head weights are quantized to MXFP8 on load (same effective precision as Mia Track A). For `M ≥ 8` (prefill, batched decode, and MTP verify), routed MoE uses `W4A16`: BF16 activations × MXFP4 weights dequantized to BF16 in shared memory, BF16 MMA (`mma.sync.aligned.m16n8k16`), FP32 `assign_out`, and FP32 `reduce_topk` before BF16 conversion. Dense/shared/trunk/LM-head activations are BF16 (matching Mia Track A's BF16 activations); the MXFP8-quantized weights are stored as BF16 copies for the BF16 cuBLASLt GEMMs, preserving the same MXFP8 weight precision. The MTP layer's routed MoE and the `slot_commit_batch` replay path also use BF16 activations and `W4A16` MoE. The `M < 8` decode path uses BF16 activations and `W4A16` MoE. KV cache storage is scaled FP8 E4M3 in both Mia Track A and SubFrame; conv1d state is BF16 and SSM state is FP32 in both engines (matching `precision-matrix.json`).
- **Why not `W4A8` or `W4A4`:** `W4A4` failed the `M ≥ 8` gate badly (mean KL 1.4237, top-1 54.69%). `W4A8` (FP8 activations × FP4 weights, `mxf8f6f4` MMA) was faster but failed the gate (mean KL 0.01202, p99 0.0753, top-1 93.75%); the hybrid BF16 w1 + `W4A8` w2 variant also failed p99 (0.0562). `W4A16` is the `PRECISION_MATCHED` path that passes every gate.
- **Speed trade-off:** BF16 activations with `W4A16` BF16 MMA are slower than MiaAI-Lab v1.1's MXFP8-activation/`W4A4` prefill path; prefill is 22.8–43.4% below Mia's published numbers, and MTP batch 4 is 14.2% below Mia's c4 target (batches 1, 2, and 8 beat Mia). Deterministic MoE scatter and top-k selection add overhead at long context. This is the deliberate cost of not compromising on precision or determinism.
- **MTP=3 + PCA-256 shortlist:** exact greedy parity relative to the core's own full 262K LM head (`8/8` exact greedy parity plain vs MTP=3).
- **`PRECISION_MATCHED`, not bit-identical `LOSSLESS`:** every dispatch regime uses zero extra quantization vs Mia Track A (BF16 activations, MXFP8/MXFP4 weights, FP32 accumulation). Measured result: `bit_identical_logits: false`, 5/256 greedy argmax differences (`top-1 = 98.05%`, `mean_kl = 0.00277`, `p99 = 0.02479`); the SubFrame taxonomy verdict is `PRECISION_MATCHED`.
- **Coverage:** independently KL-scored against Mia Track A on the 272-token real-text corpus: `M=1` decode, boundary `M=7/8/9`, `M=256` prefill, batched decode `c=2/4/8`, `verify`, `M=32` 8-slot × 4-row verify (`c=8` chunked-prefix and full-prefix regimes, exercising the `M > 16` fast-verify dispatch path), and `mtp`. Long-context (`> 272` tokens) is additionally covered by independent cross-engine KL on a 4,096-token real-text prompt (tail 256 positions, 3840..4095): long chunked prefill (4×1,024 chunks) mean KL **0.003380**, p99 **0.028126**, peak **0.055815**, top-1 **98.047%** (251/256); long-context KV reuse/continuation (prefill 3,840 tokens, `SLOT_COW` clone/reuse, continue +256 tokens) mean KL **0.003180**, p99 **0.023468**, peak **0.069203**, top-1 **97.656%** (250/256); both pass mean KL < 0.01, p99 < 0.05, top-1 ≥ 96% (receipt: `receipts/release-v2-lossless/long-context-kl-vs-mia-track-a.json`). Serving gates (`long_context` 8192, `cold_warm`, `coding_acceptance`) also cover long-context serving behavior.
- **`subframe kl-eval` (`0.0`):** self-consistency determinism (`core` vs `core`), not a cross-engine accuracy measurement.
- **Real cross-engine KL divergence vs Mia Track A:** measured on the 256-position real-text evaluation and the 4,096-token long-context prompt (top-64 logits, direction `KL(P_mia_trackA || P_subframe)`, same fail-closed float64 `topk_truncated_kl_approx` estimator as `subframe kl-eval`, 0 NaNs; receipts: `receipts/release-v2-lossless/cross-engine-kl-vs-mia-track-a.json` and `receipts/release-v2-lossless/long-context-kl-vs-mia-track-a.json`, with candidate binary SHA256 and commit SHA recorded and receipt SHA256s bound in `receipts/release-v2-lossless/MANIFEST.json`).

| Regime | mean KL | p95 KL | p99 KL | peak KL | top-1 match | tokens compared |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` decode (`W4A16`) | 0.002658 | 0.01365 | 0.01612 | 0.02330 | 96.875% (248/256) | 256 |
| Boundary `M=7` (slow path) | 0.000688 | 0.001685 | 0.001685 | 0.001685 | 100% (7/7) | 7 |
| Boundary `M=8` (slow path) | 0.000971 | 0.002956 | 0.002956 | 0.002956 | 100% (8/8) | 8 |
| Boundary `M=9` (slow path) | 0.000876 | 0.002956 | 0.002956 | 0.002956 | 100% (9/9) | 9 |
| `M=256` prefill (`W4A16`, BF16 activations) | 0.003327 | 0.01247 | 0.02883 | 0.03557 | 97.656% (250/256) | 256 |
| MTP verify 256, full-prefix (c=8, M=32 fast verify) | 0.003042 | 0.01276 | 0.01751 | 0.04643 | 98.047% (251/256) | 256 |
| MTP verify 256, chunked-prefix (c=8, M=32 fast verify) | 0.002443 | 0.01025 | 0.01683 | 0.03207 | 98.828% (253/256) | 256 |
| MTP verify `c=2` (M=8 slow verify, 8-row single step) | 0.000971 | 0.002956 | 0.002956 | 0.002956 | 100% (8/8) | 8 |
| Long chunked prefill 4,096 (4×1,024 chunks, tail 256) | 0.003380 | 0.01305 | 0.02813 | 0.05582 | 98.047% (251/256) | 256 |
| Long KV reuse/continuation 4,096 (3,840 prefix + 256, SLOT_COW) | 0.003180 | 0.01189 | 0.02347 | 0.06920 | 97.656% (250/256) | 256 |

The `M ≥ 8` rows measure the shipped prefill/batched path (BF16 activations, MXFP8 dense/shared weights, and `W4A16` routed MoE) against Mia Track A's BF16-activation prefill; they are the real measured cost of that path, not a self-consistency check. All 256-position regimes pass the quality gate; the 8-row `c=2` single-step sample also passes. The full-prefix and chunked-prefix MTP verify rows use `c=8` slots × 4 rows = `M=32` rows per verify step (`> SMALL_M_VERIFY_MAX=16`), exercising the fast-verify dispatch path; `c=2` uses `M=8` rows (`<= 16`), exercising the slow path. The two 4,096-token rows measure long chunked prefill and long-context KV reuse/continuation on the same 256 tail positions (3840..4095) against Mia Track A; both pass the same quality thresholds.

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
- **Dual-path kernel dispatch:** prefill uses the fast path (GDP Householder algebraic expansion, `attn_tc.cu` Q/P swizzle, coalesced `dsa_score_tc`, BF16 activations with BF16-stored MXFP8 weights via cuBLASLt, TC BF16 attention, and the `W4A16` routed MoE kernel with BM=96, BN=128, KSTAGE=64, BF16 MMA, FP32 reduce). Decode/verify use the slow BF16-activation `W4A16` path for `M <= 16` and the fast path for `M > 16`; `slot_commit_batch` replay chooses fast or slow from the total verify rows so verify state stays precision-matched.
- **Long context:** `MAX_CHUNK_ROWS=32768`, `MAX_ROWS=33024`, 64K/128K/256K prefill verified.
- **Branchless `float_to_ue8m0_ceil`** in `common.cuh`.

## Layout

- `src/core.zig` — SubFrame ABI vtable, slot lifecycle, step orchestration, KV/recurrent state, MTP draft/verify/rollback/catch-up, SLOT_COW.
- `src/weights.zig`, `src/safetensors.zig` — streaming safetensors loader and on-GPU MXFP8 quantization.
- `src/kernels/*.cu` — custom CUDA kernels for MXFP8/MXFP4 GEMV/GEMM, norms/wide residual, GDP conv/Householder recurrence, DSA indexer + FP8 sparse MQA, grouped MoE, LM head argmax/top-K/LSE, and MTP (with Apache-2.0 attribution in `NOTICE` and file headers for adapted low-level quantization/scaling helpers).
- `src/kernels/*_decode.cu` — decode/MTP-verify variants of the prefill kernels (attn_tc, gdp_fast, moe_mma) dispatched by row count.
- `src/config.zig` — model geometry and hybrid block pattern.
- `include/subframe_core.h` — SubFrame C11 ABI header.
- `hardware/gb10.toml` — hardware profile.
- `subframe.toml` — SubFrame manifest.
- `setup.sh`, `fetch.sh`, `run.sh` — 3-command public quick start.
- `scripts/` — tokenizer, PCA sidecar, and receipt helpers.
- `tests/` — plain and MTP=3 greedy parity tests.
- `receipts/release-v1/` — verified receipts for the previous release.
- `receipts/release-v2-lossless/` — verified receipts for this precision-matched release, including the RC gate receipts (`kl_rc_receipt.json`, `gate_rc.json`, `bench_decode_rc.json`, `mia_ref_logits.json`, `gates/hashes.json`, `tokens.json`, `tokens.txt`), `MANIFEST.json`, and the cross-engine KL receipt.

## Credits & Acknowledgments

This build stands on the work of others, and their contributions are gratefully acknowledged:

- **MiaAI-Lab ([@MiaAI_lab](https://x.com/MiaAI_lab))** — for [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) and [mia-ai.net/models/NemoChonk-Nano](https://mia-ai.net/models/NemoChonk-Nano). MiaAI-Lab inspired this build, pioneered NemoChonk-Nano on DGX Spark, documented the model architecture and the PCA-256 LM-head shortlist approach, and set the v1.1 benchmark target we measured against. The Zig SubFrame core and custom CUDA kernels are an original SubFrame-native implementation; small low-level CUDA quantization/scaling helpers and the PCA-256 LM-head shortlist concept are adapted from MiaAI-Lab/NemoChonk-Engine under Apache-2.0, attributed in `NOTICE` and file headers.
- **Mistral AI** — for the model checkpoint [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **SubFrame** — [https://github.com/jayleaton/subframe](https://github.com/jayleaton/subframe) and [https://subframe.sh](https://subframe.sh), for the C11 Model Core ABI, Rust serving shell, BetterBench, and testkit.

## License

Apache-2.0 (see `LICENSE`). Model weights remain under their upstream license.
