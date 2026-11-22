# Afterburner AI Examples

This directory contains examples demonstrating the capabilities of the Afterburner AI framework for GPU-accelerated tensor operations.

## Examples

### Edge Detection (`edge-detection.rs`)

A complete implementation of edge detection using Sobel operators with GPU-accelerated convolution operations.

**Features:**
- Loads and displays images using `egui` GUI framework
- Converts RGB images to grayscale for processing
- Implements Sobel edge detection using Conv2D operations on GPU
- Batch normalization applied to edge detection results
- Side-by-side comparison of original and edge-detected images
- Real-time processing with progress indicators
- Proper error handling and reporting

**Usage:**
```bash
cd examples
cargo run --example edge-detection
```

**Status:** ✅ **FULLY GPU-ACCELERATED AND WORKING**
- Pure GPU pipeline with compute shaders for all operations
- Fixed GPU workgroup dispatch for large images (respects 65535 limit)
- Interactive GUI with real-time edge detection
- Comprehensive convert operations (u8↔f32, RGB↔Grayscale)

**GPU Pipeline Architecture:**
1. **GPU RGB → Grayscale**: Custom compute shader with luminance formula
2. **GPU Tensor Reshaping**: 1D → 4D tensors for convolution
3. **GPU Sobel Conv2D**: Edge detection with padding `[1, 1]`
4. **GPU Batch Normalization**: Stabilizes edge values with custom sqrt
5. **GPU Grayscale → RGB**: Convert back to displayable format
6. **Smart Dispatch**: 2D workgroup dispatch for large images (>65535 limit)

**Technical Features:**
- Uses Sobel X kernel: `[-1, 0, 1, -2, 0, 2, -1, 0, 1]`
- 4D tensors with shape `[batch=1, channels=1, height, width]`
- Conv2D operations with stride `[1, 1]` and padding `[1, 1]`
- Batch normalization with learnable gamma and beta parameters
- All operations execute on GPU compute shaders (SPIRV)

**Requirements:**
- Image asset: `assets/stones.jpg` (included)
- GPU with compute shader support (required)
- Vulkan, DirectX 12, or Metal graphics API support
- Sufficient GPU memory for large images (tested up to 2560×1707)

### YOLOv3 (`yolov3.rs`)

Object detection example using YOLOv3 neural network (implementation may be incomplete).

### Jeff (`jeff.rs`)

Runs **`jeff-legacy/Jeff-Qwen3.5-0.8B`**, a decision-tuned Qwen3.5-0.8B (about
1.7 GB of bf16 weights), on the RustGPU backend and answers a typed decision
about a piece of text.

**What it does:**
- Downloads the checkpoint if missing and caches it under
  `models/jeff-qwen3.5-0.8b/` (uses `curl`). No `--model-dir` is needed: the
  cache directory is derived from the model id.
- Loads `config.json`, `tokenizer.json`, `model.safetensors`,
  `decision_config.json` and `readout.safetensors`.
- Runs the hybrid Qwen3.5-0.8B backbone: zero-centered RMSNorm, partial RoPE,
  gated full attention, and Gated DeltaNet linear-attention layers.
- Builds Jeff's `state-first` decision prompt (system turn, state, question,
  option codes), runs one forward pass, and scores the option codes through the
  learned `readout.safetensors` head (the model never generates free text).
- Uses the option codes and readout temperature from `decision_config.json`;
  `--temperature` only overrides the calibrated value.

**Usage:**
```bash
cd examples
cargo run --example jeff -- \
  --state "I was charged twice for my order last week." \
  --question "Which team should handle this?" \
  --options billing,shipping,technical
```

It prints a JSON answer such as
`{"type":"choice","choice":"billing","probabilities":{"billing":0.91,...}}`.

**Status:** ✅ **GPU-ACCELERATED (correctness-first)**
- About 1.7 GB of bf16 weights, so it fits small GPUs.
- New GPU ops added for this architecture: `causal_conv1d`, `gated_delta_prep`,
  `gated_delta_rule`, zero-centered `rms_norm_zero_centered`, and partial RoPE
  (a `rotary_dim` smaller than `head_dim`). The readout head is one small
  `matmul_bf16`.
- The shaders are correctness-first, like the existing attention kernel; a long
  prompt is not fast.

**Requirements:**
- A Vulkan-capable GPU
- `curl` for the auto-download

## Running Examples

Make sure you have the required dependencies installed:

```bash
# Build all examples
cargo build --examples

# Run a specific example
cargo run --example edge-detection
```

## Assets

The `assets/` directory contains sample images and other resources used by the examples:
- `stones.jpg` - Sample image for edge detection

## Architecture

These examples demonstrate the Afterburner AI framework's key components:

1. **Tensor Operations**: Creating and manipulating multi-dimensional tensors
2. **Backend Abstraction**: Seamless switching between GPU (RustGPU) and CPU backends
3. **Conv2D Operations**: GPU-accelerated 2D convolution with configurable stride and padding
4. **Batch Normalization**: Normalizing tensor values with learnable scale and shift parameters
5. **Type Conversions**: Converting between different data types (u8 ↔ f32)
6. **GUI Integration**: Real-time visualization using `egui`

## Development Notes

- The framework uses compute shaders compiled to SPIR-V for GPU operations
- Tensor shapes follow the convention `[batch, channels, height, width]` for 4D tensors
- Conv2D operations support configurable stride and padding parameters
- Batch normalization normalizes activations with learnable gamma and beta parameters
- Padding enables control over output dimensions (same-size with padding=1, or smaller without)
- Error handling includes proper reporting when GPU operations fail
- Examples are designed to be educational and demonstrate best practices

## Troubleshooting

### Pure GPU Edge Detection Pipeline
The edge detection example uses a complete GPU-accelerated processing pipeline:

1. **GPU Memory Transfer**: Loads RGB image data directly to GPU buffers
2. **GPU RGB → Grayscale**: Custom compute shader with luminance conversion
3. **GPU Conv2D**: Sobel edge detection with proper padding handling
4. **GPU Batch Normalization**: Normalizes edge values for stable results
5. **GPU Format Conversion**: Converts processed data back to RGB for display
6. **Smart Workgroup Dispatch**: Handles large images with 2D dispatch patterns

**GPU Compute Shaders:**
- `convert_rgb_to_grayscale`: Luminance formula on GPU
- `conv2d`: Sobel kernel convolution with padding
- `batch_norm`: Normalization with custom square root
- `convert_grayscale_to_rgb`: RGB output conversion

**Performance Optimizations:**
- 2D workgroup dispatch for images requiring >65535 workgroups
- Direct GPU-to-GPU tensor operations (no CPU roundtrips)
- Efficient memory layout for compute shader access

### Common Issues
- **GPU Memory**: Large images require sufficient GPU VRAM for tensor storage
- **Workgroup Limits**: Automatically handled with 2D dispatch for >65535 workgroups
- **Shader Compilation**: Initial run may take longer due to SPIRV shader compilation
- **GPU Compatibility**: Requires modern GPU with compute shader support

**Troubleshooting GPU Issues:**
- Check GPU compute shader support in system diagnostics
- Verify sufficient GPU memory for large images
- Update graphics drivers for optimal performance
- CPU fallback available if GPU pipeline fails

## Next Steps

Potential improvements and extensions:
- Implement full Sobel gradient magnitude: `sqrt(gx² + gy²)` on GPU
- Add Laplacian and Canny edge detection GPU shaders
- Multi-scale edge detection with pyramid processing
- Real-time video processing pipeline
- Batch processing for multiple images simultaneously
- 3D convolution support for volumetric data
- Advanced GPU memory management and streaming

## GPU Operations Reference

### Conv2D Parameters
- **stride**: `Shape<2>` - Convolution step size
  - Default: `[1, 1]` (pixel-by-pixel)
  - Example: `[2, 2]` for 2×2 downsampling
- **padding**: `Shape<2>` - Zero-padding around borders
  - Default: `[0, 0]` (no padding)
  - Example: `[1, 1]` maintains input size with 3×3 kernels

### GPU Convert Operations
- **u8 ↔ f32**: Bidirectional type conversion with proper scaling
- **RGB → Grayscale**: Luminance formula: `0.299*R + 0.587*G + 0.114*B`
- **Grayscale → RGB**: Broadcast single channel to RGB triplet

### GPU Shader Dispatch
- **Automatic 2D Dispatch**: Handles >65535 workgroup limit
- **Thread Configuration**: 64 threads per workgroup optimized for GPU
- **Memory-Aware**: Buffer size-based workgroup calculation

## GPU Batch Normalization

### Parameters
- **epsilon**: `f32` - Numerical stability constant
  - Default: `1e-5`
  - Prevents division by zero in variance calculations
- **gamma**: `Tensor<_, 1, f32>` - Scale parameter per channel
  - Shape: `[num_channels]`
  - Edge detection uses: `[3.0]` forDefault: `[1.0]` (no scaling)

- **beta**: `Tensor<_, 1, f32>` - Learnable shift parameter per channel
  - Shape: `[num_channels]`
  - Default: `[0.0]` (no shift)

**Batch Normalization Formula**: `output = gamma * (input - mean) / sqrt(variance + epsilon) + beta`