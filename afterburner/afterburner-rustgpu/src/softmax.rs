use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::{softmax::RustGpuSoftmaxParams, RustGpuShape};

use crate::{run_with_backend, RustGpu};

impl<const D: usize> SoftmaxImpl<RustGpu, f32, D> for RustGpu {
    fn softmax(
        input: &Tensor<RustGpu, D, f32>,
        params: SoftmaxParams,
    ) -> Tensor<RustGpu, D, f32> {
        run_with_backend(|backend| {
            let output = Tensor::create(*input.shape());
            backend.create_buffer(output.id, output.size()).unwrap();

            let input_slice = input.shape().as_slice();
            let mut input_shape_u32 = [0u32; D];
            for i in 0..D {
                input_shape_u32[i] = input_slice[i] as u32;
            }

            let shader_params = RustGpuSoftmaxParams {
                shape: RustGpuShape(input_shape_u32),
                axis: params.axis.unwrap_or(-1),
            };

            match D {
                1 => backend.run_shader_with_params("softmax", input.id, output.id, shader_params),
                2 => {
                    backend.run_shader_with_params("softmax_2d", input.id, output.id, shader_params)
                }
                3 => {
                    backend.run_shader_with_params("softmax_3d", input.id, output.id, shader_params)
                }
                _ => panic!("Unsupported tensor dimension for softmax: {}", D),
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
    fn test_softmax_2d() {
        init();

        let input: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0]);

        let result = input.softmax(SoftmaxParams::default()).unwrap();

        let out = result.to_vec();
        let row0: f32 = out[0] + out[1] + out[2];
        let row1: f32 = out[3] + out[4] + out[5];
        assert!((row0 - 1.0).abs() < 1e-5);
        assert!((row1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_softmax_stable_large_inputs() {
        init();

        let input: Tensor<RustGpu, 1, f32> =
            RustGpu::new_tensor(Shape([3]), vec![1000.0, 1000.0, 1000.0]);

        let result = input.softmax(SoftmaxParams::default()).unwrap();

        let out = result.to_vec();
        for &v in &out {
            assert!(v.is_finite());
        }
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}
