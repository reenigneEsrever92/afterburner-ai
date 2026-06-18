---
type: Overview
title: Afterburner AI
description: A Rust framework for GPU-accelerated tensor operations using wgpu and rust-gpu compute shaders.
tags: [rust, gpu, tensors, wgpu, rust-gpu]
status: draft
---

# Overview

**Afterburner AI** is a Rust framework for GPU-accelerated tensor operations.
It compiles compute shaders to SPIR-V and executes them on the GPU through
`wgpu`, with a CPU backend available as a fallback.

## Workspace layout

The core library lives in the [`afterburner/`](../afterburner/Cargo.toml)
Cargo workspace, which is split into several crates:

- `afterburner-core` — core tensor and backend abstractions.
- `afterburner-ops` — tensor operations.
- `afterburner-cpu` — CPU backend.
- `afterburner-rustgpu` / `afterburner-rustgpu-shared` — GPU backend and shared shader types.
- `afterburner-pytorch` — PyTorch interop.
- `afterburner-weights` — weight loading.
- `afterburner-safetensors` — safetensors format support.

Runnable examples live in [`examples/`](../examples/), including a fully
GPU-accelerated Sobel edge-detection pipeline.

## Related documentation

- [Front Matter](frontmatter.md) — the schema used by documents in this bundle.
- [Development](dev/index.md) — the change-driven workflow used to track work.
