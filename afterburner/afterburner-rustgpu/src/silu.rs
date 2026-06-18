use afterburner_core::prelude::*;
use afterburner_ops::activation::SiLUImpl;
use afterburner_rustgpu_shared::activation::RustGpuSiLUParams;

use crate::{run_with_backend, RustGpu};

impl<const D: usize> SiLUImpl<RustGpu, f32, D> for RustGpu {
    fn silu(input: &Tensor<RustGpu, D, f32>) -> Tensor<RustGpu, D, f32> {
        run_with_backend(|backend| {
            let output = Tensor::create(*input.shape());

            backend.create_buffer(output.id, output.size()).unwrap();

            let gpu_params = RustGpuSiLUParams {
                size: input.shape().size() as u32,
            };

            backend.run_shader_with_params("silu", input.id, output.id, gpu_params);

            output
        })
    }
}

#[cfg(test)]
mod test {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_silu_known_values() {
        init();
        let tensor: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 2]), vec![0.0, 1.0, 2.0, -1.0]);
        let result = tensor.silu().unwrap();

        let actual = result.to_vec();
        let ref_silu = |x: f32| x / (1.0 + (-x).exp());
        for (a, x) in actual.iter().zip([0.0f32, 1.0, 2.0, -1.0].iter()) {
            assert!(
                (a - ref_silu(*x)).abs() < 1e-5,
                "silu({x}) expected {}, got {a}",
                ref_silu(*x)
            );
        }
    }
}
