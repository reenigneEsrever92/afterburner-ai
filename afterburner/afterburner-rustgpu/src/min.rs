use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::{min::RustGpuMinParams, RustGpuShape};

use crate::{run_with_backend, RustGpu};

impl<const D: usize> MinImpl<RustGpu, f32, D> for RustGpu {
    fn min(input: &Tensor<RustGpu, D, f32>, params: MinParams) -> Tensor<RustGpu, D, f32> {
        run_with_backend(|backend| {
            let input_shape = input.shape();
            let input_slice = input_shape.as_slice();

            // Compute output shape: same dimensions as input, but reduced
            // dimensions are set to 1 (keep_dims is handled by the shader).
            let mut output_size = [0usize; D];
            if let Some(dim) = params.dim {
                let dim = if dim < 0 { D as i32 + dim } else { dim } as usize;
                for (i, &s) in input_slice.iter().enumerate() {
                    output_size[i] = if i == dim { 1 } else { s };
                }
            } else {
                // Global min: reduce all dimensions to 1
                for i in 0..D {
                    output_size[i] = 1;
                }
            }

            let output = Tensor::create(Shape::from(output_size));
            backend.create_buffer(output.id, output.size()).unwrap();

            let output_slice = output.shape().as_slice();

            // Convert to u32 arrays for the shader params
            let mut input_shape_u32 = [0u32; D];
            let mut output_shape_u32 = [0u32; D];
            for i in 0..D {
                input_shape_u32[i] = input_slice[i] as u32;
                output_shape_u32[i] = output_slice[i] as u32;
            }

            let shader_params = RustGpuMinParams {
                input_shape: RustGpuShape(input_shape_u32),
                output_shape: RustGpuShape(output_shape_u32),
                dim: params.dim.unwrap_or(-1),
                keep_dims: if params.keep_dims { 1 } else { 0 },
            };

            match D {
                1 => backend.run_shader_with_params("min", input.id, output.id, shader_params),
                2 => backend.run_shader_with_params("min_2d", input.id, output.id, shader_params),
                3 => backend.run_shader_with_params("min_3d", input.id, output.id, shader_params),
                4 => backend.run_shader_with_params("min_4d", input.id, output.id, shader_params),
                5 => backend.run_shader_with_params("min_5d", input.id, output.id, shader_params),
                6 => backend.run_shader_with_params("min_6d", input.id, output.id, shader_params),
                _ => panic!("Unsupported tensor dimension: {}", D),
            }

            output
        })
    }
}

#[cfg(test)]
mod test {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_min_global_1d() {
        init();

        let input: Tensor<RustGpu, 1, f32> =
            RustGpu::new_tensor(Shape([4]), vec![3.0, 1.0, 4.0, 2.0]);

        let result = input.min_global().unwrap();
        let output = result.to_vec();

        assert_eq!(output.len(), 1);
        assert_eq!(output[0], 1.0);
    }

    #[test]
    fn test_min_along_dimension_2d() {
        init();

        // Create a 2x3 tensor [[1, 2, 3], [4, 0, 6]]
        let input: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 4.0, 0.0, 6.0]);

        // Min along dimension 0 (rows)
        let result = input.min(0i32).unwrap();
        let output = result.to_vec();

        assert_eq!(output.len(), 3);
        assert_eq!(output[0], 1.0); // min of [1, 4]
        assert_eq!(output[1], 0.0); // min of [2, 0]
        assert_eq!(output[2], 3.0); // min of [3, 6]
    }

    #[test]
    fn test_min_along_dimension_with_keep_dims() {
        init();

        let input: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 4.0, 0.0, 6.0]);

        // Min along dimension 1 (columns) with keep_dims=true
        let result = input.min((1i32, true)).unwrap();
        let shape = result.shape().to_owned();
        let output = result.to_vec();

        assert_eq!(shape, Shape([2, 1])); // Shape preserved with dim=1
        assert_eq!(output.len(), 2);
        assert_eq!(output[0], 1.0); // min of [1, 2, 3]
        assert_eq!(output[1], 0.0); // min of [4, 0, 6]
    }

    #[test]
    fn test_min_negative_values() {
        init();

        let input: Tensor<RustGpu, 1, f32> =
            RustGpu::new_tensor(Shape([4]), vec![-3.0, -1.0, -4.0, -2.0]);

        let result = input.min_global().unwrap();
        let output = result.to_vec();

        assert_eq!(output[0], -4.0);
    }

    #[test]
    fn test_min_convenience_methods() {
        init();

        let input: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 2]), vec![1.0, 2.0, 3.0, 4.0]);

        // Test different parameter formats
        let result1 = input.min(0i32).unwrap(); // From i32
        let result2 = input.min((0i32, false)).unwrap(); // From (i32, bool)
        let result3 = input.min(Some(0i32)).unwrap(); // From Option<i32>

        let out1 = result1.to_vec();
        let out2 = result2.to_vec();
        let out3 = result3.to_vec();

        // All should produce the same result
        assert_eq!(out1, out2);
        assert_eq!(out1, out3);
        assert_eq!(out1[0], 1.0);
        assert_eq!(out1[1], 2.0);
    }
}
