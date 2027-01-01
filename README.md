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
| plain decode | 1 | 37.08 | 26.97 | 1.000 |
| plain decode | 2 | 71.02 | 28.16 | 1.000 |
| plain decode | 4 | 130.18 | 30.73 | 1.000 |
| plain decode | 8 | 231.35 | 34.58 | 1.000 |
| MTP=3 | 1 | 111.48 | 35.32 | 3.9375 |
| MTP=3 | 2 | 174.76 | 44.70 | 3.90625 |
| MTP=3 | 4 | 218.23 | 54.13 | 2.953125 |
| MTP=3 | 8 | 385.56 | 61.27 | 2.953125 |

**Plain decode vs GB10 DRAM roof:** `37.08 tok/s` at batch 1 is **77.4%** of the theoretical weight-bound ceiling (`47.9 tok/s`, calculated from the measured `260.3 GB/s` DRAM read bandwidth and `5.436 GB` per-token traffic including LM head). MTP=3 at batch 1 reaches `111.48 tok/s`, **58.2%** of the theoretical ideal full-accept MTP3 ceiling (`191.5 tok/s`, calculated from the same measured bandwidth). These are theoretical ceilings, not measured engine throughput.

### In-process prefill (chunked, `--prefill-chunk 32768`)

| Prompt tokens | tok/s | TTFT ms | MiaAI-Lab v1.1 tok/s | Delta vs Mia v1.1 |
|---:|---:|---:|---:|---:|
| 2,048 | 5,271.89 | 388.5 | n/a | n/a |
| 4,096 | 6,285.91 | 651.6 | 5,464.0 | +15.0% |
| 8,192 | 7,001.36 | 1,170.1 | 5,739.3 | +22.0% |
| 16,384 | 7,202.91 | 2,274.6 | 5,420.3 | +32.9% |
| 32,768 | 7,193.33 | 4,555.3 | 5,612.5 | +28.2% |
| 65,536 | 6,775.93 | 9,671.9 | 5,175.6 | +30.9% |
| 131,072 | 5,897.43 | 22,225.3 | 5,057.1 | +16.6% |
| 262,144 | 4,737.34 | 55,335.7 | 4,852.5 | -2.4% |

64K, 128K, and 256K complete with `MAX_CHUNK_ROWS=32768` (2, 4, and 8 chunks). MiaAI-Lab v1.1 4K/8K/32K values are engine-side medians from the reference benchmark; 16K/64K/128K/256K are MiaAI-Lab v1.1 public sparkDash medians from the MiaAI-Lab CHANGELOG. 4K–128K beat MiaAI-Lab v1.1; 256K is supported and measured at 4,737 tok/s in this run (2.4% below MiaAI-Lab v1.1's published 4,852.5 tok/s median).

### Comparison vs MiaAI-Lab/NemoChonk-Engine v1.1 (decode)

MiaAI-Lab v1.1's published sparkDash decode targets are sampling (`T=1.0`, thinking on, 512K context): **76.4 / 127.4 / 204.8 / 307.3 tok/s** at concurrency 1/2/4/8. Our in-process greedy MTP=3 numbers (**111.48 / 174.76 / 218.23 / 385.56 tok/s**) beat all four targets. The comparison is not apples-to-apples on sampling vs greedy; the in-process MTP numbers are the head-to-head MTP scaling measurement.

### Cold boot and SLOT_COW prefix cache

`recipe_testkit cold-warm` verdict: **PASS**.

- Cold boot: **19.047 s** from process start to `/health` 200 (trunk + MTP weights; the trunk-only prefill-batch3 build measured ~15.0 s).
- Cold request: 3,142 prompt tokens, cached 0, TTFT **0.5456 s**, prefill **5,759.19 tok/s**, decode **31.07 tok/s**.
- Warm request: 3,142 cached tokens reused via `SLOT_COW`, TTFT **0.1554 s**, decode **31.16 tok/s**, **3.511× TTFT speedup**.

### Quality and parity gates

| Gate | Result |
|---|---|
| `subframe check-abi --json` | `status: ok`, ABI 1.0, 12 checks including `slot_cow` and `in_model_mtp` |
| Greedy parity (plain decode) | **8/8** exact matches (`ALL_PARITY_OK True`) |
| Greedy parity (MTP=3) | **8/8** exact matches (`ALL_MTP_PARITY_OK True (8/8)`) |
| `subframe kl-eval` (decode16, 256 tokens, top-64) | `mean_kl: 0.0`, `peak_kl: 0.0`, `top1_match_rate: 1.0`, `missing_support_count: 0`, **0 NaNs** |

## Precision & Quality Honesty

- **Weight and activation precision:** Routed MoE weights are original MXFP4; BF16 linear projections are quantized to MXFP8 on load (Track-B style). For `M ≥ 8` (prefill and batched `c ≥ 2` decode/MTP), dense/shared linear activations are quantized to MXFP8 (Track-B style) and routed MoE activations are quantized to MXFP4 (`W4A4`). The `M < 8` decode path keeps BF16 activations (`W4A16` MoE).
- **MTP=3 + PCA-256 shortlist:** lossless relative to the core's own full 262K LM head (`8/8` exact greedy parity plain vs MTP=3).
- **`subframe kl-eval` (`0.0`):** self-consistency determinism (`core` vs `core`), not a cross-engine accuracy measurement.
- **Real cross-engine KL divergence vs Mia Track A:** measured on a 256-token real-text evaluation (top-64 logits, direction `KL(P_mia_trackA || P_subframe)`, same fail-closed float64 `topk_truncated_kl_approx` estimator as `subframe kl-eval`, 0 NaNs; receipt: `receipts/release-v1/cross-engine-kl-vs-mia-track-a.json`).

| Path | mean KL | p95 KL | p99 KL | peak KL | top-1 match | tokens compared |
|---|---:|---:|---:|---:|---:|---:|
| `M < 8` decode (`W4A16` MoE) | 0.002658 | 0.01365 | 0.01611 | 0.02330 | 96.875% (248/256) | 256 |
| `M ≥ 8` prefill/batched (`W4A4` MoE) | 1.4237 | 3.8709 | 5.2641 | 8.8863 | 54.6875% (140/256) | 256 |

The `M ≥ 8` row measures the shipped prefill/batched path (MXFP8 dense/shared activations plus `W4A4` routed MoE activations) against Mia Track A's BF16-activation prefill; it is the real measured cost of that path, not a self-consistency check.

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
- **Dual-path kernel dispatch:** prefill uses the prefill-batch3 kernels (GDP Householder algebraic expansion, `attn_tc.cu` Q/P swizzle, coalesced `dsa_score_tc`, optimized MoE w1 epilogue with BM=192); decode/MTP verify uses the decode-batch3 kernels (BM=96 FP4 fast path for M≥8, exact decode path for M<8, `moe_w1_decode_smem_kernel<4>` two-column lane groups).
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
