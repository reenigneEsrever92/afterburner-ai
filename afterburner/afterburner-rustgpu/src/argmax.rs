use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::{argmax::RustGpuArgMaxParams, RustGpuShape};

use crate::{run_with_backend, RustGpu};

impl<const D: usize> ArgMaxImpl<RustGpu, f32, D> for RustGpu {
    fn argmax(input: &Tensor<RustGpu, D, f32>, params: ArgMaxParams) -> Tensor<RustGpu, D, i32> {
        run_with_backend(|backend| {
            let input_shape = input.shape();
            let input_slice = input_shape.as_slice();

            // Compute output shape: reduced dim collapses to 1.
            let mut output_size = [0usize; D];
            if let Some(dim) = params.dim {
                let dim = if dim < 0 { D as i32 + dim } else { dim } as usize;
                for (i, &s) in input_slice.iter().enumerate() {
                    output_size[i] = if i == dim { 1 } else { s };
                }
            } else {
                for i in 0..D {
                    output_size[i] = 1;
                }
            }

            let output = Tensor::create(Shape::from(output_size));
            backend.create_buffer(output.id, output.size()).unwrap();

            let output_slice = output.shape().as_slice();

            let mut input_shape_u32 = [0u32; D];
            let mut output_shape_u32 = [0u32; D];
            for i in 0..D {
                input_shape_u32[i] = input_slice[i] as u32;
                output_shape_u32[i] = output_slice[i] as u32;
            }

            let shader_params = RustGpuArgMaxParams {
                input_shape: RustGpuShape(input_shape_u32),
                output_shape: RustGpuShape(output_shape_u32),
                dim: params.dim.unwrap_or(-1),
                keep_dims: if params.keep_dims { 1 } else { 0 },
            };

            match D {
                1 => backend.run_shader_with_params("argmax", input.id, output.id, shader_params),
                2 => {
                    backend.run_shader_with_params("argmax_2d", input.id, output.id, shader_params)
                }
                3 => {
                    backend.run_shader_with_params("argmax_3d", input.id, output.id, shader_params)
                }
                _ => panic!("Unsupported tensor dimension: {}", D),
            }

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_argmax_global_1d() {
        init();

        let input: Tensor<RustGpu, 1, f32> =
            RustGpu::new_tensor(Shape([4]), vec![3.0, 1.0, 4.0, 2.0]);

        let result = input.argmax_global().unwrap();

        assert_eq!(result.to_vec(), vec![2]);
    }

    #[test]
    fn test_argmax_along_dimension_2d() {
        init();

        let input: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 4.0, 0.0, 6.0]);

        let result = input.argmax(1i32).unwrap();

        assert_eq!(result.shape(), &Shape([2, 1]));
        assert_eq!(result.to_vec(), vec![2, 2]);
    }
}
