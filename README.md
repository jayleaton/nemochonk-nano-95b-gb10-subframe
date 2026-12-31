# NemoChonk-Nano-95B-A7B — SubFrame Zig + CUDA Core

Standalone SubFrame model core for **mistralai/NemoChonk-Nano-95B-A7B-Preview** (original MXFP8/MXFP4 checkpoint) targeting NVIDIA DGX Spark GB10 (SM121a) with CUDA 13.2.

This is a clean-room Zig + CUDA implementation built natively around SubFrame's C11 Model Core ABI (`sf_core_export_v1`, `SfCoreVtableV1`). It does not copy source files or kernels from the reference engine; the reference engine was used only as a technical reference for model architecture, tensor naming/weight layout, math/config details, and benchmark targets.

## Credits & Attribution

- Model checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral AI).
- Architecture, tensor naming, MXFP8/MXFP4 weight layout, GDP/SMQA/MoE math details, and benchmark methodology reference: **MiaAI-Lab / NemoChonk-Engine** (https://github.com/MiaAI-Lab/NemoChonk-Engine). All CUDA kernels and Zig orchestration in this repository are original clean-room implementations.
- SubFrame framework: https://github.com/jayleaton/subframe (C11 Model Core ABI v1.0-candidate, Rust serving shell, BetterBench/testkit).

## Model Summary

- 40 blocks / 72 sublayers: 32 Gated DeltaProduct (GDP) mixers, 8 Sparse MQA + DSA indexer mixers, 28 latent-shortcut MoE FFNs (512 experts, top-10, latent 768, hidden 4096), 4 dense clamped-ReLU² FFNs (hidden 12288).
- Wide residual stream: 3 streams, max forget 0.1.
- Vocabulary 262,144; hidden 3,072; max context 1,048,576 (core KV allocation follows requested `max_seq_len`).
- Weights: MXFP8 (block-32 UE8M0) for GDP/SMQA/dense/shared/LM-head projections; MXFP4 (block-32 UE8M0) for routed experts; BF16 for norms, gates, latent projections, conv weights, and embeddings.
- Phase 1 bring-up scope: text-only causal LM, plain decode, chunked prefill, speculative `VERIFY_REPLAY` with exact replay/commit, top-K logits + full-vocab LSE. MTP draft head and vision encoder are not enabled in this phase.

## Build

Requirements on the target host:
- Zig 0.17.0
- CUDA 13.2 `nvcc` at `/usr/local/cuda/bin/nvcc`
- SubFrame CLI (`subframe`) built from the pinned SubFrame checkout

```sh
make
# or: zig build -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=ReleaseFast
```

This produces `libnemochonk_nano_subframe.so` exporting `sf_core_export_v1`.

## Tokenizer

The checkpoint ships Mistral Tekken v15 (`tekken.json`). Generate the HuggingFace `tokenizer.json` and serving `tokenizer_config.json` into the model directory:

```sh
python3 scripts/make_tokenizer.py --tekken ../models/NemoChonk-Nano-95B-A7B-Preview/tekken.json --out ../models/NemoChonk-Nano-95B-A7B-Preview/tokenizer.json
python3 scripts/make_tokenizer_config.py --model-dir ../models/NemoChonk-Nano-95B-A7B-Preview
```

`make_tokenizer.py` reconstructs Tekken's byte-level BPE merge table from the vocabulary ranks and uses the Tekken pre-tokenizer pattern, matching the reference tokenization exactly on the parity prompts.

## Quickstart

```sh
# ABI validation (loads the real checkpoint)
subframe check-abi --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --json

# Serve OpenAI-compatible HTTP/SSE
subframe serve --manifest subframe.toml --core ./libnemochonk_nano_subframe.so

# In-process decode microbenchmark
subframe bench-decode --manifest subframe.toml --core ./libnemochonk_nano_subframe.so --steps 64 --warmup 8 --json
```

## Verification Receipts

Measured receipts are stored under `receipts/` (see `receipts/README.md` for the exact commands and dates). All numbers are measured on the target DGX Spark GB10 host, not estimates.

Measured baseline (DGX Spark GB10, SM121a, CUDA 13.2):
- ABI: `subframe check-abi --json` status `ok`, ABI `1.0`.
- Greedy parity: 8/8 exact matches against the reference parity pack.
- KL self-consistency: mean KL `0.0`, top-1 match `1.0`, 256 tokens compared, zero NaNs.
- Decode: `25.18 tok/s` (39.71 ms/token) in-process at batch 1; BetterBench single-stream median `23.18 tok/s`.
- Concurrency (BetterBench aggregate): c1 `20.08`, c2 `27.95`, c4 `35.41`, c8 `34.70 tok/s`.
- Prefill: `77.47 / 76.00 / 75.91 / 75.62 tok/s` at depths 2000 / 8000 / 16000 / 32000 (BetterBench); `77.9 / 77.2 / 76.2 tok/s` at 512 / 2048 / 8192 (bench-decode).
- Cold boot: `11.042 s` from process start to `/health` 200; cold first-request TTFT `40.298 s`, prefill `78.14 tok/s`, decode `21.63 tok/s`.

Defaults taken: text-only causal LM; plain decode + chunked prefill + `VERIFY_REPLAY`; `spec_mode = "off"`, `drafter = "none"`, `max_draft_width = 3`; `max_batch_size = 8`, `max_context_tokens = 32768`; flat per-slot KV/indexer caches; MXFP8 quantized on GPU from BF16 checkpoint, MXFP4 experts loaded raw, BF16 norms/gates/latent/conv/embeddings; no SLOT_COW/SPILL/IN_MODEL_MTP/EXT_DRAFTER/VISION. BetterBench baseline used `configs/betterbench-baseline.json` (5 runs/category, 1 warmup, 8 concurrency requests/level, 1 prefill run/depth, max context 32768).

## Layout

- `src/core.zig` — SubFrame ABI vtable, slot lifecycle, step orchestration, KV/recurrent state, verify replay/commit.
- `src/weights.zig`, `src/safetensors.zig` — streaming safetensors loader and on-GPU MXFP8 quantization.
- `src/kernels/*.cu` — clean-room CUDA kernels for MXFP8/MXFP4 GEMV/GEMM, norms/wide residual, GDP conv/Householder recurrence, DSA indexer + FP8 sparse MQA, grouped MoE, LM head argmax/top-K/LSE.
- `src/config.zig` — model geometry and hybrid block pattern.
- `include/subframe_core.h` — SubFrame C11 ABI header.
- `hardware/gb10.toml` — hardware profile.
- `subframe.toml` — SubFrame manifest.

## License

Apache-2.0 (see `LICENSE`). Model weights remain under their upstream license.
