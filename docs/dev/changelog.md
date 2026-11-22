---
type: Changelog
title: Changelog
description: Shipped changes for Afterburner AI, newest first.
tags: [changelog]
status: draft
---

# Changelog

## 2026-11-22

- **Added the `jeff` example**: **`jeff-legacy/Jeff-Qwen3.5-0.8B`**, a
  decision-tuned Qwen3.5-0.8B (~1.7 GB of bf16 weights), now runs on the RustGPU
  backend. The example downloads the checkpoint (single `model.safetensors` plus
  `decision_config.json` and `readout.safetensors`), loads the hybrid backbone,
  builds Jeff's `state-first` decision prompt, runs one forward pass, and scores
  the option codes through the learned `readout.safetensors` head (`[255,
  hidden]`). The option codes and readout temperature come from
  `decision_config.json`; the result is printed as JSON. It never generates free
  text.

  New primitives in `afterburner-ops` (each with a shared kernel, a SPIR-V entry
  point and host dispatch):
  - `CausalConv1d` — depthwise causal 1-D convolution with optional SiLU.
  - `GatedDeltaPrep` — Gated DeltaNet `beta` and log-decay `g` from
    `in_proj_a`/`in_proj_b` and the packed `A_log`/`dt_bias`.
  - `GatedDeltaRule` — the Gated DeltaNet recurrence (L2-normalized q/k, grouped
    value heads, `1/sqrt(head_dim)` query scale).
  - `RMSNormZeroCentered` — `x * (1 + weight) / rms`, Qwen3.5's norm convention;
    the existing `rms_norm` shader gained a weight offset.
  - Partial RoPE: `rope` now rotates only the first `rotary_dim` dimensions of
    each head (the width of the `cos`/`sin` tables), copying the rest through.

  The RustGPU backend also gained a counted dispatch (`run_shader_2_counted`) for
  kernels whose thread count is smaller than their output, which the
  Gated DeltaNet scan needs.

  Verified: `cargo test -p afterburner-rustgpu-shared` (56 tests),
  `cargo build -p afterburner-rustgpu` (SPIR-V compiles), and
  `cargo build --example jeff` (unit tests pass). Not runtime-verified end-to-end
  (needs a Vulkan GPU and the 1.7 GB checkpoint).

## 2026-11-18

- **Fixed the `qwen3` example end-to-end** on real hardware (Asahi, Vulkan via
  honeykrisp). The default checkpoint is now `Qwen/Qwen3-0.6B` (`models/qwen3-0.6b/`),
  since the 1.7B weights need ~3.4 GB of GPU memory and ran the device out of
  memory part-way through upload on a 16 GB machine. The example now also:
  - loads single-file checkpoints (`model.safetensors` with no
    `model.safetensors.index.json`), which is how Qwen3-0.6B ships;
  - downloads with `curl --fail`, so a `404` is never cached as a checkpoint
    file (the missing index used to be saved as an "Entry not found" body);
  - sizes `q_proj`/`o_proj` and the attention output by
    `num_attention_heads * head_dim` instead of `hidden_size` — the two differ
    on 0.6B (2048 vs 1024), which made the layer weights fail to load;
  - reports load progress on stderr and streams tokens as they are generated,
    instead of printing nothing until the very end.

  `afterburner-rustgpu` now also requests the adapter's
  `max_storage_buffer_binding_size`/`max_uniform_buffer_binding_size` limits: the
  128 MiB default rejects a 311 MB embedding table as a single binding. Verified
  on Qwen3-0.6B: `The capital of France is Paris. The capital of Italy is Rome.`

## 2026-11-18 (continued)

- **Added a KV cache to the `qwen3` example** (with a new `attention_cached`
  op). The example used to re-run the whole transformer over the entire token
  list for every new token, so generation was quadratic — ~0.3 s/token at 5
  tokens, 8.8 s/token at 100. It now prefills the prompt once and then pushes
  only the new token through the model, appending that token's `K`/`V` to a
  per-layer cache:
  - `afterburner-ops::attention_cached` (`AttentionCached`/`AttentionCachedImpl`)
    is a separate op from `attention`, whose contract is unchanged: `Q` is
    `[q_seq, num_heads, head_dim]` and `K`/`V` are `[kv_seq, ...]` with
    `q_seq <= kv_seq`, the queries being the tail of the keys. With
    `q_seq == kv_seq` it coincides with plain causal attention, with `q_seq == 1`
    it attends over the whole cache.
  - `afterburner-rustgpu-shared::attention_cached` holds the kernel (the same
    three-pass GQA body with a `kv_seq - q_seq + q_pos + 1` mask bound), wired up
    as an `attention_cached` entry point in `shaders/afterburner-shaders`.
  - the example keeps `K`/`V` on the GPU and extends them with the rank-4
    `concatenate` op (reshaping a rank-3 cache to `[len, heads, head_dim, 1]` is
    free), and starts RoPE at the cache length so positions stay absolute.

  Verified on Qwen3-0.6B: 24 tokens in ~7 s of generation (a constant ~0.3 s per
  token at any context), with the same text as the uncached version.

- **Known issue, unrelated:** the `slice` op hangs the GPU on
  Asahi/honeykrisp — the pre-existing `reshape::test::test_slice_center` test
  hangs, which is why this example reads back the full logits and takes the last
  row on the host rather than slicing it on the device.

## 2026-08-27 (continued)

- **Added f16 and bf16 mixed-precision weight kernels** (`add-bf16-weight-support.md`
  and the preceding f16 work): `matmul_f16`/`matmul_bf16` and `gather_f16`/
  `gather_bf16` store LLM weights as half/bfloat16 (halving the weight memory
  footprint) and convert to `f32` on the fly, keeping activations in `f32`. The
  `qwen3` example now loads weights as native bf16 (no bf16→f32→f16 round-trip)
  and uses the bf16 kernels. Also raised `wgpu`'s `max_buffer_size` limit in
  `afterburner-rustgpu` (the 256 MiB default was too small for embedding tables).

## 2026-08-27

- **Added transformer ops for LLM inference** (`qwen3-coder-1.7b`): RMSNorm,
  RoPE, SiLU/SwiGLU, embedding `gather`, and causal grouped-query attention on
  the RustGPU backend, plus rank-generalized elementwise/activation ops. Added a
  `qwen3` example that downloads a Qwen3 checkpoint (auto-download via `curl`),
  loads sharded `model-*.safetensors` + `tokenizer.json`, runs the Qwen3 forward
  pass (including QK-norm), and greedily generates text. The example targets
  `Qwen/Qwen3-1.7B` (ungated, Apache-2.0); weights are cached under
  `models/qwen3-1.7b/` (gitignored). Framework ops are build- and unit-tested;
  the end-to-end run still requires a Vulkan GPU.
