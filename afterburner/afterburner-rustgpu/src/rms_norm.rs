use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::{rms_norm::RustGpuRmsNormParams, RustGpuShape};

use crate::{run_with_backend, RustGpu};

fn rms_norm_dispatch<const D: usize>(
    input: &Tensor<RustGpu, D, f32>,
    weight: &Tensor<RustGpu, 1, f32>,
    epsilon: f32,
    zero_centered: bool,
) -> Tensor<RustGpu, D, f32> {
    run_with_backend(|backend| {
        let output = Tensor::create(*input.shape());
        backend.create_buffer(output.id, output.size()).unwrap();

        let input_slice = input.shape().as_slice();
        let mut shape_u32 = [0u32; D];
        for i in 0..D {
            shape_u32[i] = input_slice[i] as u32;
        }

        let shape = RustGpuShape(shape_u32);
        let params = if zero_centered {
            RustGpuRmsNormParams::new_zero_centered(shape, epsilon)
        } else {
            RustGpuRmsNormParams::new(shape, epsilon)
        };

        match D {
            2 => backend.run_shader_2("rms_norm_2d", input.id, weight.id, output.id, params),
            3 => backend.run_shader_2("rms_norm_3d", input.id, weight.id, output.id, params),
            _ => panic!("Unsupported tensor dimension for RMSNorm: {}", D),
        }

        output
    })
}

impl<const D: usize> RMSNormImpl<RustGpu, f32, D> for RustGpu {
    fn rms_norm(
        input: &Tensor<RustGpu, D, f32>,
        weight: &Tensor<RustGpu, 1, f32>,
        epsilon: f32,
    ) -> Tensor<RustGpu, D, f32> {
        rms_norm_dispatch(input, weight, epsilon, false)
    }
}

impl<const D: usize> RMSNormZeroCenteredImpl<RustGpu, f32, D> for RustGpu {
    fn rms_norm_zero_centered(
        input: &Tensor<RustGpu, D, f32>,
        weight: &Tensor<RustGpu, 1, f32>,
        epsilon: f32,
    ) -> Tensor<RustGpu, D, f32> {
        rms_norm_dispatch(input, weight, epsilon, true)
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_rms_norm_2d() {
        init();
        let input: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 2]), vec![3.0, 4.0]);
        let weight: Tensor<RustGpu, 1, f32> = RustGpu::new_tensor(Shape([2]), vec![1.0, 1.0]);

        let result = input.rms_norm(&weight, 1e-6).unwrap();

        let scale = 1.0 / (12.5f32 + 1e-6).sqrt();
        let out = result.to_vec();
        assert!((out[0] - 3.0 * scale).abs() < 1e-5);
        assert!((out[1] - 4.0 * scale).abs() < 1e-5);
    }

    #[test]
    fn test_rms_norm_zero_centered_2d() {
        init();
        let input: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 2]), vec![3.0, 4.0]);
        // Zero-centered weights are offsets from one: (1 + weight).
        let weight: Tensor<RustGpu, 1, f32> = RustGpu::new_tensor(Shape([2]), vec![0.0, 1.0]);

        let result = input.rms_norm_zero_centered(&weight, 1e-6).unwrap();

        let scale = 1.0 / (12.5f32 + 1e-6).sqrt();
        let out = result.to_vec();
        assert!((out[0] - 3.0 * 1.0 * scale).abs() < 1e-5);
        assert!((out[1] - 4.0 * 2.0 * scale).abs() < 1e-5);
    }
}
