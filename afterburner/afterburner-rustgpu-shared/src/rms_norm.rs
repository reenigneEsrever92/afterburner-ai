#![cfg_attr(target_arch = "spirv", no_std)]

use crate::RustGpuShape;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuRmsNormParams<const D: usize> {
    pub shape: RustGpuShape<D>,
    pub epsilon: f32,
}

impl<const D: usize> RustGpuRmsNormParams<D> {
    pub fn new(shape: RustGpuShape<D>, epsilon: f32) -> Self {
        Self { shape, epsilon }
    }
}

/// Root-mean-square normalization over the trailing (contiguous) axis.
///
/// For each trailing-axis slice, `output = input * weight / sqrt(mean(input^2) + eps)`.
/// The per-slice mean-square is recomputed for every element (correctness-first,
/// mirroring the existing reduction kernels).
pub fn rms_norm<const D: usize>(
    idx: usize,
    params: &RustGpuRmsNormParams<D>,
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
) {
    let shape = params.shape.as_slice();
    let last = shape[D - 1] as usize;
    if last == 0 {
        return;
    }

    let total: usize = {
        let mut t = 1usize;
        for i in 0..D {
            t *= shape[i] as usize;
        }
        t
    };
    if idx >= total {
        return;
    }

    // The trailing axis is contiguous in row-major layout.
    let row_base = idx - (idx % last);
    let col = idx % last;

    let mut sum_sq = 0.0f32;
    for c in 0..last {
        let v = input[row_base + c];
        sum_sq += v * v;
    }
    let mean_sq = sum_sq / (last as f32);
    let rsqrt = {
        #[cfg(target_arch = "spirv")]
        {
            use spirv_std::num_traits::Float;
            1.0 / Float::sqrt(mean_sq + params.epsilon)
        }
        #[cfg(not(target_arch = "spirv"))]
        {
            1.0 / (mean_sq + params.epsilon).sqrt()
        }
    };

    output[idx] = input[idx] * weight[col] * rsqrt;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rms_norm_2d_matches_reference() {
        // 1x2 input with weight [1, 1].
        let input = [3.0f32, 4.0f32]; // mean(x^2) = (9+16)/2 = 12.5
        let weight = [1.0f32, 1.0f32];
        let mut output = [0.0f32; 2];

        let params = RustGpuRmsNormParams::new(RustGpuShape([1, 2]), 1e-6);
        for i in 0..2 {
            rms_norm(i, &params, &input, &weight, &mut output);
        }

        // scale = 1/sqrt(12.5 + 1e-6)
        let scale = 1.0 / (12.5f32 + 1e-6).sqrt();
        assert!((output[0] - 3.0 * scale).abs() < 1e-5);
        assert!((output[1] - 4.0 * scale).abs() < 1e-5);
    }

    #[test]
    fn test_rms_norm_applies_weight() {
        let input = [2.0f32, 2.0f32]; // mean(x^2) = 4, scale = 1/2
        let weight = [1.0f32, 2.0f32];
        let mut output = [0.0f32; 2];

        let params = RustGpuRmsNormParams::new(RustGpuShape([1, 2]), 0.0);
        for i in 0..2 {
            rms_norm(i, &params, &input, &weight, &mut output);
        }

        // scale = 1/sqrt(4) = 0.5
        assert!((output[0] - 2.0 * 1.0 * 0.5).abs() < 1e-6);
        assert!((output[1] - 2.0 * 2.0 * 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_rms_norm_zero_mean_guard() {
        // All-zero input: mean(x^2) = 0; epsilon prevents division by zero.
        let input = [0.0f32, 0.0f32];
        let weight = [1.0f32, 1.0f32];
        let mut output = [0.0f32; 2];

        let params = RustGpuRmsNormParams::new(RustGpuShape([1, 2]), 1e-6);
        for i in 0..2 {
            rms_norm(i, &params, &input, &weight, &mut output);
        }
        for &v in &output {
            assert_eq!(v, 0.0);
        }
    }
}
