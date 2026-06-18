---
type: ChangeRequest
kind: feature
title: Add Qwen3-1.7B LLM inference on RustGPU
description: Run the Qwen3-1.7B decoder-only transformer on the RustGPU backend with greedy text generation.
state: done
priority: high
tags: [dev, llm, inference, rustgpu]
owner: felix
verified: { by: felix, at: 2026-08-27T16:26:09Z }
---

# Problem

Afterburner AI is currently a CNN/image-oriented tensor framework. Its op surface
is dominated by rank-4 operations (`Conv2D`, `MaxPool2D`, `BatchNorm`, and
rank-4-only elementwise and activation ops). There is no path to run a modern
decoder-only language model: no RMSNorm, RoPE, SiLU/SwiGLU, embedding/gather,
causal attention, KV cache, sampling, or tokenizer.

The goal is to get a first end-to-end LLM running locally on the GPU backend —
a model that is popular and open-weight, good enough at coding, usable from an
agent harness (instruction/tool-calling), and small enough for moderate
hardware. Qwen3-Coder-1.7B is the chosen candidate.

# Proposal

Add the missing transformer primitives as proper `afterburner-ops` operations
implemented on the RustGPU backend (host dispatch in `afterburner-rustgpu`,
shader functions in `afterburner-rustgpu-shared`):

- RMSNorm (root-mean-square normalization).
- RoPE (rotary position embeddings).
- SiLU / SwiGLU activation.
- `gather` / embedding lookup.
- Scaled-dot-product attention with a causal mask and a KV cache.
- Top-k / top-p / temperature sampling on logits.

This also requires generalizing the existing rank-4-only elementwise and
activation ops to arbitrary rank (at least rank-2/3), since transformer tensors
are rank-2/3 rather than the rank-4 tensors the current ops assume.

A new `examples/` binary loads Qwen3-Coder-1.7B weights from a HuggingFace
`model.safetensors` via `afterburner-safetensors`, wires up the transformer
forward pass inline (following the `yolov3.rs` pattern), and runs greedy text
generation. The `tokenizers` crate loads Qwen's `tokenizer.json` to tokenize
the prompt and detokenize the output. No new crate is introduced.

# Decisions

- **Model: Qwen3-1.7B (base).** Popular, Apache-2.0, ungated open-weight
  decoder-only transformer with QK-norm, GQA, RMSNorm, RoPE, and SwiGLU.
  Chosen over GPT-2 (not code-specialized), SmolLM2 (not code-focused),
  Qwen3-Coder-1.7B (gated on HuggingFace), and Qwen3-Coder-30B-A3B (too large;
  MoE). Weights are auto-downloaded from HuggingFace by the example.
- **Backend: RustGPU first.** Each new op needs a shader in
  `afterburner-rustgpu-shared` plus host dispatch in `afterburner-rustgpu`. The
  CPU backend is out of scope for this request and can follow later.
- **Ops placement: proper `afterburner-ops` additions**, not inline in an
  example like `yolov3.rs`, so the primitives are reusable.
- **Tokenizer: the `tokenizers` crate**, loading Qwen's `tokenizer.json`. The
  model consumes token IDs from a fixed ~151k vocabulary, so it needs the exact
  matched tokenizer to turn text into correct IDs (and IDs back to text);
  implementing Qwen's BPE by hand is out of scope.
- **Deliverable: an example binary only, no new crate.** The model wiring and
  generation loop live inline in the example, matching the existing `yolov3.rs`
  pattern.
- **Precision: f32 compute.** The framework is f32-only and its safetensors
  loader converts bf16/f16 weights to f32, so the 1.7B model occupies ~6–7 GB
  in memory. This implies an ~8 GB+ VRAM requirement; quantization (fp16/bf16
  or int4/int8 compute) is out of scope.
- **Out of scope:** quantization, MoE, continuous batching, streaming, the CPU
  backend, and any sampling beyond top-k/top-p/temperature.

# Acceptance criteria

- Each new op (RMSNorm, RoPE, SiLU/SwiGLU, gather, attention, sampling) has
  RustGPU unit tests matching reference values.
- The rank-generalized elementwise and activation ops pass existing and new
  tests for rank-2/3 inputs.
- The example binary loads Qwen3-Coder-1.7B `model.safetensors` and produces
  logits for a tokenized prompt.
- The example binary tokenizes a prompt, runs greedy generation, and prints
  non-empty, valid output.
- For a small fixed prompt, greedy generation matches a reference
  implementation (e.g. HuggingFace `transformers`) token-for-token.
- Existing workspace tests still pass.

## Verification

- `cargo build` (afterburner workspace) — passes.
- `cargo test -p afterburner-rustgpu-shared` — 40 tests pass (includes the new
  RMSNorm/RoPE/gather/attention/SiLU kernel reference tests).
- `cargo test -p afterburner-cpu` — 20 tests pass.
- `cargo build -p afterburner-rustgpu` — passes, including the rust-gpu SPIR-V
  shader compile for the new `rms_norm_2d`/`rms_norm_3d`/`rope`/`gather`/
  `attention`/`silu` entry points.
- `cargo build --example qwen3-coder` — passes (loads `config.json` +
  `model.safetensors` + `tokenizer.json`, forward pass + greedy generation).

**Not runtime-verified:** the example was not executed end-to-end because it
requires the Qwen3-Coder-1.7B checkpoint (~3 GB) and a Vulkan-capable GPU, which
are unavailable in this environment. Acceptance criteria 3–5 (produces logits,
prints output, and matches HuggingFace token-for-token) therefore remain
**unverified** and need a machine with the model + GPU. Changes are uncommitted;
no commit link is available.

# Implementation plan

## Approach

A single sequence is processed as rank-2 tensors `[seq, hidden]`. Hidden-state
and weight tensors stay on the RustGPU backend; only tiny control tensors
(token IDs, sampling) round-trip through the host. Weight loading reads
HuggingFace safetensors on the host and transposes each `[out, in]` weight to
`[in, out]` before upload, so the existing rank-2 `matmul` (`a @ b`, `a [m,k]`
× `b [k,n]`) computes `x @ W^T` directly.

A new op follows the existing four-layer pattern:

1. `afterburner-ops/src/<op>/mod.rs` — the user-facing trait + backend trait.
2. `afterburner-rustgpu-shared/src/<op>.rs` — pure shader logic + `RustGpu*Params`,
   with host-side unit tests (guarded `#[cfg(target_arch = "spirv")]` branches).
3. `shaders/afterburner-shaders/src/lib.rs` — a `#[spirv(compute(threads(N)))]`
   entry point that computes `idx = id.y * 65535 + id.x` and calls the shared fn.
4. `afterburner-rustgpu/src/<op>.rs` — the `impl … for RustGpu` dispatch via
   `run_with_backend` + `run_shader_2`/`run_shader_3`.

Key technical notes:

- **Rank generalization is host-side only.** The existing elementwise and
  activation shaders index flatly by `size`, so changing their ops traits and
  RustGPU impls from `Tensor<B, 4, T>` to `Tensor<B, D, T>` reuses the same
  entry points unchanged. `D = 4` still instantiates, so existing callers keep
  working.
- **Attention needs only three inputs** (Q, K, V). The causal mask is derived
  in-shader from query/key positions (`q_idx >= k_idx`), so no separate mask
  buffer is required and the existing `run_shader_3` suffices. KV cache is a
  later optimization layered on top, after correctness.
- **RMSNorm is fused** into one shader (recompute the row mean-square per
  element, then `x * weight / sqrt(mean_sq + eps)`), avoiding a separate reduce
  op. The scale weight is a rank-1 `[hidden]` tensor.
- **Sampling** runs on the host over the ~151k vocabulary: greedy reuses the
  existing GPU `argmax`; top-k/top-p/temperature read the logit vector back to
  the host (cheap) and select in Rust.
- **Config constants** (`hidden_size`, `num_hidden_layers`,
  `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`,
  `vocab_size`, `rope_theta`, `rms_norm_eps`) are read from the model's
  `config.json`; only `vocab_size` and `hidden_size` are recoverable from the
  safetensors shapes alone. The example hardcodes Qwen3-Coder-1.7B's values
  after confirming them against `config.json`.

## Steps

- [ ] Generalize `afterburner-ops` elementwise (`add`/`sub`/`mul`/`div`) and
  activation (`leaky_relu`, `sigmoid`) traits to `const D: usize`, and update the
  RustGPU impls to match. Add rank-2/3 tests. (Reuses existing shaders.)
- [ ] Add the `RMSNorm` op: shared fn + `RustGpuRmsNormParams`, SPIR-V entry
  `rms_norm`, host dispatch, rank-2 tests vs a reference.
- [ ] Add the `SiLU`/SwiGLU activation op (arbitrary rank): shared fn + params,
  entry `silu`, host dispatch, tests.
- [ ] Add the `RoPE` op (apply precomputed `cos`/`sin` to Q/K over the last
  head dim): shared fn + params, entry `rope`, host dispatch, tests vs a
  reference rotation.
- [ ] Add the `gather`/embedding op (`weight [vocab, hidden]` + `indices [seq]`
  → `[seq, hidden]`, i32 indices): shared fn + params, entry `gather`, host
  dispatch, tests.
- [ ] Add scaled-dot-product attention with causal mask (Q/K/V → output,
  `scale = 1/sqrt(head_dim)`): shared fn + params, entry `attention`, host
  dispatch via `run_shader_3`, tests vs a naive reference.
- [ ] Add sampling: greedy via existing GPU `argmax`, plus host-side
  top-k/top-p/temperature over the logit vector, with tests.
- [ ] (Optimization) Add an incremental KV-cache attention variant on top of
  step 6; verify it matches the non-cached attention token-for-token.
- [ ] Add `afterburner-safetensors` and `tokenizers` to
  `examples/Cargo.toml` dependencies.
- [ ] Write `examples/examples/qwen3-coder.rs`: load `config.json` constants and
  `model.safetensors` weights (transposing `[out,in]` → `[in,out]`), implement
  the Qwen3 forward pass (embed → N× [RMSNorm → attention → residual → RMSNorm
  → SwiGLU MLP → residual] → RMSNorm → lm_head → logits), and a greedy
  generation loop with tokenizer encode/decode.
- [ ] Run `cargo test` across the workspace and `cargo run --example
  qwen3-coder` on a real checkpoint; confirm non-empty output and that greedy
  generation matches HuggingFace `transformers` token-for-token on a fixed
  prompt.
