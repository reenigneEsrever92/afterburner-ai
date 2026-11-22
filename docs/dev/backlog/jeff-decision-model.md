---
type: ChangeRequest
kind: feature
title: Add typed-decision inference (Jeff-Qwen3.5-0.8B) on RustGPU
description: Run jeff-legacy/Jeff-Qwen3.5-0.8B on the RustGPU backend and read a choice from its learned readout head.
state: done
priority: high
tags: [dev, llm, inference, rustgpu, decision-model]
owner: felix
---

# Problem

The framework can already run a Qwen3 decoder (`qwen3` example), but OpenJev —
the open-weights decision model at <https://huggingface.co/openjev/openjev> — is
built on a different architecture (`model_type: qwen3_5`). It needs operations
the framework does not have:

- **Partial RoPE** (Qwen3.5 rotates only `partial_rotary_factor = 0.25` of each
  head, 64 of 256 dimensions).
- **Zero-centered RMSNorm** (`x * (1 + weight) / rms`, not `x * weight / rms`).
- **Gated DeltaNet linear attention**: a depthwise causal `conv1d` + SiLU, a
  `beta`/log-decay preparation from `in_proj_a`/`in_proj_b`, and the recurrent
  gated delta rule.

The full-attention layers additionally use an output gate (a sigmoid on a
second half of the fused `q_proj`), but that composes from existing
`sigmoid`/`mul` ops.

# Proposal

Add the missing primitives as proper ops, following the existing four-layer
pattern (`afterburner-ops` trait → `afterburner-rustgpu-shared` kernel →
`shaders/afterburner-shaders` entry point → `afterburner-rustgpu` dispatch):

- `CausalConv1d` (`causal_conv1d`): depthwise, causal, optional SiLU.
- `GatedDeltaPrep` (`gated_delta_prep`): `beta = sigmoid(b)`,
  `g = -exp(A_log) * softplus(a + dt_bias)`.
- `GatedDeltaRule` (`gated_delta_rule`): the per-token recurrent scan with
  L2-normalized q/k and grouped value heads.
- `RMSNormZeroCentered` (`rms_norm_zero_centered`): reuses the RMSNorm shader
  with a `1 + weight` offset.
- Partial RoPE: the existing `rope` op gains a `rotary_dim` (derived from the
  width of `cos`/`sin`); the tail of each head passes through.

A new `examples/examples/jeff.rs` loads `jeff-legacy/Jeff-Qwen3.5-0.8B`, runs one
forward pass over Jeff's decision prompt, and scores the option codes through the
learned readout head with the calibrated readout temperature.

# Decisions

- **Text lane only.** Screenshots need the vision tower (a 27-block ViT plus
  packed image inputs), which is out of scope; text decisions exercise the
  hybrid language model end-to-end.
- **Reuse `rms_norm` for the gated norm.** Qwen3.5's `RMSNormGated` is
  `rms(x) * weight * silu(z)`, i.e. the existing `rms_norm` followed by
  `silu`/`mul`, so only the zero-centered variant is new.
- **The recurrent kernel scans per (value head, value dim) thread.** Each thread
  keeps one `[key_head_dim]` state column in local memory and writes the whole
  sequence column. This needed a counted dispatch
  (`run_shader_2_counted`) because a thread writes more than one output element.
- **Qwen3.5's attention gate is a sigmoid**, as in the reference
  `modeling_qwen3_5.py` (`attn_output * torch.sigmoid(gate)`), despite the
  config's `output_gate_type` string.
- **Target `jeff-legacy/Jeff-Qwen3.5-0.8B` only.** The OpenJev family shares the
  same `qwen3_5` architecture and needed the same ops, but its checkpoints are
  19-54 GB. Jeff-0.8B is decision-tuned, ~1.7 GB, and reads its choice from a
  learned `readout.safetensors` head, so the example ships as `jeff.rs` with that
  single checkpoint.
- **Text-only M-RoPE is plain partial RoPE.** All three position grids coincide
  for text, so the readout is `cat([freqs, freqs])` over the rotary window.

# Acceptance criteria

- New kernels have host unit tests matching a reference implementation.
- `cargo build -p afterburner-rustgpu` compiles the new SPIR-V entry points.
- `cargo build --example jeff` passes.
- Existing workspace tests still pass.

## Verification

- `cargo test -p afterburner-rustgpu-shared` — 56 tests pass, including
  `gated_delta`, `conv1d`, partial `rope`, and zero-centered `rms_norm`.
- `cargo build -p afterburner-rustgpu` — passes, including the rust-gpu SPIR-V
  compile of `causal_conv1d`, `gated_delta_prep`, and `gated_delta_rule`.
- `cargo build --example jeff` — passes.
- **Not runtime-verified:** the `jeff-legacy/Jeff-Qwen3.5-0.8B` checkpoint
  (~1.7 GB) and a Vulkan GPU were not available here. As with the earlier LLM
  work, the end-to-end run needs to be checked on hardware with the model and a
  Vulkan GPU.

# Implementation plan

## Steps

- [ ] Extend `RustGpuRoPEParams` with `rotary_dim` and rotate only that window.
- [ ] Add an `offset` to `RustGpuRmsNormParams` and an
      `RMSNormZeroCentered` op (`new_zero_centered`).
- [ ] Add the `conv1d` shared kernel, op trait, SPIR-V entry point and dispatch.
- [ ] Add the `gated_delta` shared kernels (prep + rule), op traits, entries and
      dispatch, plus a counted backend dispatch for the recurrence.
- [ ] Add `run_shader_2_counted`/`dispatch_elements` to the RustGPU backend.
- [ ] Write `examples/examples/jeff.rs` (download, config, weights, hybrid
      forward, Jeff prompt, readout head).
- [ ] Update `examples/README.md`, the backlog index and the changelog.

# Update: Jeff-Qwen3.5-0.8B

The example ships as `jeff.rs` and targets `jeff-legacy/Jeff-Qwen3.5-0.8B`
(~1.7 GB), a decision-tuned Qwen3.5-0.8B. Its backbone weights use the
`language_model.*` prefix (no `model.`; some mirrors re-add `model.`, which the
example also accepts), and the choice is read from a learned linear head
(`readout.safetensors`, `[255, hidden]`) over the last hidden row rather than
lm-head option-letter logits. The head's `num_codes` outputs correspond to
`decision_config.json`'s `codes`.

The readout temperature defaults to `decision_config.json`'s `temperature`, and
the prompt uses Jeff's `state-first` layout with a system turn. No new GPU ops
are needed: the readout is one small `matmul_bf16`. OpenJev support was dropped
from the example (19-54 GB checkpoints); its ops are the ones listed above.
