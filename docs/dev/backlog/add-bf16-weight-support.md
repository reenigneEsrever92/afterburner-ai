---
type: ChangeRequest
kind: feature
title: Add bf16 weight support for LLM inference
description: Add bf16 mixed-precision weight kernels (matmul/gather) mirroring the f16 ops, so Qwen3 weights load natively without a bf16→f16 round-trip.
state: done
priority: medium
tags: [dev, llm, inference, bf16, half]
owner: felix
verified: { by: felix, at: 2026-08-29T09:59:04Z }
---

# Problem

The f16 weight support added in [`qwen3-coder-1.7b`](qwen3-coder-1.7b.md) stores
LLM weights as IEEE half (`f16`). But the Qwen3 checkpoint ships in **bfloat16
(`bf16`)**, so the example currently converts `bf16 → f32 → f16`, an unnecessary
double conversion. `bf16` is the model's native dtype, so storing weights as
`bf16` matches the checkpoint exactly and avoids any `f16` range concern
(`f16` saturates at ±65504, `bf16` keeps the full `f32` exponent range).

The framework already has the building blocks: `bf16_bits_to_f32` /
`f32_to_bf16_bits` live in `afterburner-rustgpu-shared/src/convert.rs`, and the
`Convert` trait exposes bf16↔f32 shaders. What is missing is compute kernels
that consume bf16 weights.

# Proposal

Mirror the f16 mixed-precision ops for bf16 — store weights as `half::bf16`,
convert to `f32` on the fly in the compute kernel, keep activations in `f32`:

- `matmul_bf16` — `f32 @ bf16 → f32`, reusing `bf16_bits_to_f32`.
- `gather_bf16` — bf16 embedding weights → `f32` output.

Each op follows the existing four-layer pattern: `afterburner-ops` trait +
`afterburner-rustgpu-shared` kernel + `shaders/afterburner-shaders` entry point
+ `afterburner-rustgpu` host dispatch. Update the `qwen3` example to load weights
as native `bf16` (reading the raw bf16 bytes from the safetensors shards) instead
of converting through `f32` to `f16`.

# Decisions

- **Mixed precision (bf16 weights + f32 compute), mirroring f16.** Full bf16
  arithmetic is out of scope for the same reason as f16 (native half arithmetic
  in the rust-gpu SPIR-V target); weights dominate memory, while activations are
  tiny, so this is where the win is.
- **Scope: `matmul` and `gather` only.** These are the memory-dominant
  weight-touching ops. Norm weights (`[hidden]`/`[head_dim]`) stay `f32` — they
  are a few KB and not worth a bf16 variant.
- **Native bf16 loading in the example.** Read the raw bf16 bytes from the
  safetensors shards directly (pair of little-endian bytes per element) rather
  than `read_tensor_f32` + `f16::from_f32`. This removes the round-trip and
  matches the checkpoint bit-for-bit.
- **bf16 coexists with f16.** This adds bf16 alongside the existing f16 support;
  the `qwen3` example switches to bf16 (its native format), and f16 remains
  available in the framework.

# Acceptance criteria

- `matmul_bf16` and `gather_bf16` kernels have host unit tests that match the
  `bf16_bits_to_f32` reference (the same style as the existing f16 tests).
- `cargo build -p afterburner-rustgpu` compiles the new bf16 SPIR-V entry points.
- The `qwen3` example loads bf16 weights and `cargo build --example qwen3` passes.
- Existing `afterburner-rustgpu-shared` and `afterburner-cpu` tests still pass.
- (Runtime end-to-end run against the checkpoint requires a Vulkan GPU and is
  to be verified separately, as with the f16 change.)

## Verification

- `cargo test -p afterburner-rustgpu-shared` — 44 tests pass (includes the new
  `test_matmul_bf16`/`test_gather_bf16` reference tests).
- `cargo test -p afterburner-cpu` — 20 tests pass.
- `cargo build --example qwen3` — passes, including the rust-gpu SPIR-V compile
  of `matmul_bf16`/`gather_bf16`.
- Not runtime-verified end-to-end (needs a Vulkan GPU, as with the f16 change).

# Implementation plan

## Approach

Mirror the f16 mixed-precision work, substituting `bf16` for `f16`. The
bit-level conversion is already available — `bf16_bits_to_f32` lives in
`afterburner-rustgpu-shared/src/convert.rs` — so the kernels read bf16 as 2-byte
little-endian and convert on the fly; no new bit-level code is needed. Full bf16
arithmetic stays out of scope (same SPIR-V constraint as f16).

The one meaningful difference from f16 is weight loading: rather than
`read_tensor_f32` + `half::f16::from_f32`, the example reads the raw bf16 bytes
via `SafetensorsFile::read_tensor_raw` and reinterprets each 2-byte little-endian
pair with `half::bf16::from_bits(...)`, so the checkpoint matches bit-for-bit.

## Steps

- [ ] Add `matmul_bf16` to `afterburner-rustgpu-shared/src/matmul.rs` (`f32` A ×
      `bf16` B → `f32`, via `bf16_bits_to_f32`) + host test.
- [ ] Add `gather_bf16` to `afterburner-rustgpu-shared/src/gather.rs` (`bf16`
      weights → `f32`) + host test.
- [ ] Add `MatMulBF16`/`MatMulBF16Impl` and `GatherBF16`/`GatherBF16Impl` traits
      to `afterburner-ops` (in `matmul` + `gather` modules), using `half::bf16`.
- [ ] Add `matmul_bf16`/`gather_bf16` `#[spirv(compute)]` entry points to
      `shaders/afterburner-shaders/src/lib.rs`.
- [ ] Add host dispatch for both in `afterburner-rustgpu/src/{matmul,gather}.rs`.
- [ ] Add `ShardedWeights::read_bf16` (raw bf16 bytes → `Vec<bf16>`, with
      `[out,in]`→`[in,out]` transpose) to the example.
- [ ] Switch the example's matrix weights (`embed_tokens`, `lm_head`, and
      q/k/v/o/gate/up/down projections) from `f16` to `bf16`, and the forward pass
      to `matmul_bf16`/`gather_bf16`; norm weights stay `f32`. The f16 ops remain
      in the framework (coexist), just unused by the example.
- [ ] Verify: `cargo test -p afterburner-rustgpu-shared -p afterburner-cpu`,
      `cargo build -p afterburner-rustgpu`, `cargo build --example qwen3`.