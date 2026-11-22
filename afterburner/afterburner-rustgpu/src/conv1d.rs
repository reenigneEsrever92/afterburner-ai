use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::conv1d::RustGpuCausalConv1dParams;

use crate::{run_with_backend, RustGpu};

impl CausalConv1dImpl<RustGpu, f32> for RustGpu {
    fn causal_conv1d(
        tensor: &Tensor<RustGpu, 2, f32>,
        weights: &Tensor<RustGpu, 2, f32>,
        params: CausalConv1dParams,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let shape = tensor.shape().as_slice();
            let (seq, channels) = (shape[0], shape[1]);
            let kernel = weights.shape().as_slice()[1];

            let output = Tensor::create(Shape([seq, channels]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let shader_params =
                RustGpuCausalConv1dParams::new(seq, channels, kernel, params.apply_silu);

            backend.run_shader_2(
                "causal_conv1d",
                tensor.id,
                weights.id,
                output.id,
                shader_params,
            );

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;
    use afterburner_ops::conv::conv1d::{CausalConv1d, CausalConv1dParams};

    #[test]
    fn test_causal_conv1d_identity_tap() {
        init();
        // One channel over four positions; kernel [0, 1] is a one-step delay.
        let input: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([4, 1]), vec![1.0, 2.0, 3.0, 4.0]);
        let weight: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 2]), vec![0.0, 1.0]);

        let result = input
            .causal_conv1d(&weight, CausalConv1dParams::default())
            .unwrap();

        // output[t] = input[t] with a kernel that selects only the current tap.
        assert_eq!(result.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }
}
