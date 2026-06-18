#![cfg_attr(target_arch = "spirv", no_std)]

use crate::RustGpuShape;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuArgMaxParams<const D: usize> {
    pub input_shape: RustGpuShape<D>,
    pub output_shape: RustGpuShape<D>,
    pub dim: i32,       // The dimension to reduce over (-1 for global argmax)
    pub keep_dims: u32, // Whether to keep the reduced dimensions (0 = false, 1 = true)
}

impl<const D: usize> RustGpuArgMaxParams<D> {
    pub fn new(
        input_shape: RustGpuShape<D>,
        output_shape: RustGpuShape<D>,
        dim: Option<i32>,
        keep_dims: bool,
    ) -> Self {
        Self {
            input_shape,
            output_shape,
            dim: dim.unwrap_or(-1),
            keep_dims: if keep_dims { 1 } else { 0 },
        }
    }
}

/// Argmax along a single dimension, writing the winning `i32` index per output
/// slot. `keep_dims` is already encoded by `output_shape`; this kernel mirrors
/// `max`/`min` but records the index rather than the value.
pub fn argmax<const D: usize>(
    idx: usize,
    params: &RustGpuArgMaxParams<D>,
    input: &[f32],
    output: &mut [i32],
) {
    if idx >= output.len() {
        return;
    }

    let dim = if params.dim < 0 {
        (D as i32 + params.dim) as usize
    } else {
        params.dim as usize
    };

    if dim >= D {
        return;
    }

    // Row-major strides.
    let mut input_strides = [1usize; D];
    let mut output_strides = [1usize; D];
    for i in (0..D - 1).rev() {
        input_strides[i] = input_strides[i + 1] * params.input_shape.0[i + 1] as usize;
    }
    for i in (0..D - 1).rev() {
        output_strides[i] = output_strides[i + 1] * params.output_shape.0[i + 1] as usize;
    }

    // Decode the linear output index into coordinates.
    let mut output_coords = [0usize; D];
    let mut rem = idx;
    for i in 0..D {
        output_coords[i] = rem / output_strides[i];
        rem %= output_strides[i];
    }

    let mut max_val = f32::NEG_INFINITY;
    let mut max_idx = 0usize;
    let reduce_size = params.input_shape.0[dim] as usize;

    for i in 0..reduce_size {
        let mut input_coords = output_coords;
        input_coords[dim] = i;

        let mut input_idx = 0usize;
        for j in 0..D {
            input_idx += input_coords[j] * input_strides[j];
        }

        if input_idx < input.len() {
            let v = input[input_idx];
            if v > max_val {
                max_val = v;
                max_idx = i;
            }
        }
    }

    if max_val != f32::NEG_INFINITY {
        output[idx] = max_idx as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_argmax_2d_along_rows() {
        // 2x3 matrix: [[1, 2, 3], [4, 0, 6]]
        let input = [1.0, 2.0, 3.0, 4.0, 0.0, 6.0];
        let mut output = [0i32; 3];

        let params =
            RustGpuArgMaxParams::new(RustGpuShape([2, 3]), RustGpuShape([1, 3]), Some(0), false);

        for i in 0..output.len() {
            argmax(i, &params, &input, &mut output);
        }

        // argmax along dim 0 of each column: col0 max at row 1 (idx 1), etc.
        assert_eq!(output, [1, 0, 1]);
    }

    #[test]
    fn test_argmax_2d_along_last_axis() {
        // 2x3 matrix: [[1, 2, 3], [4, 0, 6]]
        let input = [1.0, 2.0, 3.0, 4.0, 0.0, 6.0];
        let mut output = [0i32; 2];

        let params =
            RustGpuArgMaxParams::new(RustGpuShape([2, 3]), RustGpuShape([2, 1]), Some(1), true);

        for i in 0..output.len() {
            argmax(i, &params, &input, &mut output);
        }

        assert_eq!(output, [2, 2]);
    }
}
