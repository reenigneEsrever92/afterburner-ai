---
type: Changelog
title: Changelog
description: Shipped changes for Afterburner AI, newest first.
tags: [changelog]
status: draft
---

# Changelog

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
