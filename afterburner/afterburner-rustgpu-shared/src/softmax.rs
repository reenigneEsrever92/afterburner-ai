#![cfg_attr(target_arch = "spirv", no_std)]

use crate::RustGpuShape;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuSoftmaxParams<const D: usize> {
    pub shape: RustGpuShape<D>,
    pub axis: i32, // The axis to normalize over (-1 = last axis, the default)
}

impl<const D: usize> RustGpuSoftmaxParams<D> {
    pub fn new(shape: RustGpuShape<D>, axis: Option<i32>) -> Self {
        Self {
            shape,
            axis: axis.unwrap_or(-1),
        }
    }
}

/// Numerically stable softmax along a single axis (default last axis).
///
/// Each output element first re-derives its slice, subtracts the slice max,
/// exponentiates, and divides by the slice sum. This recomputes the max/sum per
/// element (correctness-first, mirroring the existing reduction kernels).
pub fn softmax<const D: usize>(
    idx: usize,
    params: &RustGpuSoftmaxParams<D>,
    input: &[f32],
    output: &mut [f32],
) {
    let shape = params.shape.as_slice();

    let axis = if params.axis < 0 {
        D - 1
    } else {
        params.axis as usize
    };

    if axis >= D {
        return;
    }

    let axis_len = shape[axis] as usize;
    if axis_len == 0 {
        return;
    }

    // Row-major strides.
    let mut strides = [1usize; D];
    for i in (0..D - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as usize;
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

    // Linear index of the first element of this slice (axis coordinate zeroed).
    let mut coords = [0usize; D];
    let mut rem = idx;
    for i in 0..D {
        coords[i] = rem / strides[i];
        rem %= strides[i];
    }
    let slice_base = idx - coords[axis] * strides[axis];

    #[cfg(target_arch = "spirv")]
    {
        use spirv_std::num_traits::Float;

        let mut max_val = f32::NEG_INFINITY;
        for i in 0..axis_len {
            let v = input[slice_base + i * strides[axis]];
            if v > max_val {
                max_val = v;
            }
        }

        let mut sum = 0.0f32;
        for i in 0..axis_len {
            sum += Float::exp(input[slice_base + i * strides[axis]] - max_val);
        }

        output[idx] = Float::exp(input[idx] - max_val) / sum;
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..axis_len {
            let v = input[slice_base + i * strides[axis]];
            if v > max_val {
                max_val = v;
            }
        }

        let mut sum = 0.0f32;
        for i in 0..axis_len {
            sum += (input[slice_base + i * strides[axis]] - max_val).exp();
        }

        output[idx] = (input[idx] - max_val).exp() / sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_softmax_2d_rows_sum_to_one() {
        // 2x3 logits; softmax over the last axis.
        let input = [1.0, 2.0, 3.0, 1.0, 1.0, 1.0];
        let mut output = [0.0f32; 6];

        let params = RustGpuSoftmaxParams::new(RustGpuShape([2, 3]), None);

        for i in 0..output.len() {
            softmax(i, &params, &input, &mut output);
        }

        let row0: f32 = output[0] + output[1] + output[2];
        let row1: f32 = output[3] + output[4] + output[5];
        assert!((row0 - 1.0).abs() < 1e-6);
        assert!((row1 - 1.0).abs() < 1e-6);

        // Uniform row -> equal probabilities.
        assert!((output[3] - 1.0 / 3.0).abs() < 1e-6);
        assert!((output[4] - 1.0 / 3.0).abs() < 1e-6);
        assert!((output[5] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_softmax_stable_for_large_inputs() {
        let input = [1000.0, 1000.0, 1000.0];
        let mut output = [0.0f32; 3];

        let params = RustGpuSoftmaxParams::new(RustGpuShape([3]), None);

        for i in 0..output.len() {
            softmax(i, &params, &input, &mut output);
        }

        for &v in &output {
            assert!(v.is_finite());
        }

        let sum: f32 = output.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }
}
