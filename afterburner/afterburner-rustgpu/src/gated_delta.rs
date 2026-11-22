use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::gated_delta::{
    RustGpuGatedDeltaPrepParams, RustGpuGatedDeltaRuleParams,
};

use crate::{run_with_backend, RustGpu};

impl GatedDeltaPrepImpl<RustGpu, f32> for RustGpu {
    fn gated_delta_prep(
        a: &Tensor<RustGpu, 2, f32>,
        b: &Tensor<RustGpu, 2, f32>,
        ab: &Tensor<RustGpu, 1, f32>,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let shape = a.shape().as_slice();
            let (seq, heads) = (shape[0], shape[1]);

            let output = Tensor::create(Shape([seq, 2 * heads]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuGatedDeltaPrepParams::new(seq, heads);
            backend.run_shader_3("gated_delta_prep", a.id, b.id, ab.id, output.id, params);

            output
        })
    }
}

impl GatedDeltaRuleImpl<RustGpu, f32> for RustGpu {
    fn gated_delta_rule(
        mixed: &Tensor<RustGpu, 2, f32>,
        gb: &Tensor<RustGpu, 2, f32>,
        params: GatedDeltaRuleParams,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let seq = mixed.shape().as_slice()[0];
            let value_dim = params.num_v_heads * params.value_head_dim;

            let output = Tensor::create(Shape([seq, value_dim]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let scale = 1.0 / (params.key_head_dim as f32).sqrt();
            let shader_params = RustGpuGatedDeltaRuleParams::new(
                seq,
                params.num_k_heads,
                params.num_v_heads,
                params.key_head_dim,
                params.value_head_dim,
                scale,
                params.eps,
            );

            // One thread per (value head, value dim): each scans the whole
            // sequence, so the thread count is `value_dim`, not the output size.
            backend.run_shader_2_counted(
                "gated_delta_rule",
                mixed.id,
                gb.id,
                output.id,
                shader_params,
                value_dim,
            );

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;
    use afterburner_ops::gated_delta::GatedDeltaRuleParams;

    #[test]
    fn test_gated_delta_prep_gpu() {
        init();
        let a: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 1]), vec![0.0]);
        let b: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 1]), vec![0.0]);
        // A_log = ln(2), dt_bias = 0.
        let ab: Tensor<RustGpu, 1, f32> = RustGpu::new_tensor(Shape([2]), vec![2.0f32.ln(), 0.0]);

        let out = a.gated_delta_prep(&b, &ab).unwrap().to_vec();

        assert!((out[0] - 0.5).abs() < 1e-5); // sigmoid(0)
        let g = -2.0 * (1.0f32 + 1.0f32).ln(); // -exp(ln 2) * softplus(0)
        assert!((out[1] - g).abs() < 1e-5);
    }

    #[test]
    fn test_gated_delta_rule_gpu() {
        init();
        // seq=2, one key head, one value head, both width 1 -> conv_dim = 3.
        let mixed: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([2, 3]), vec![1.0; 6]);
        // beta = 1, g = 0 for both steps.
        let gb: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 2]), vec![1.0, 0.0, 1.0, 0.0]);

        let params = GatedDeltaRuleParams::new(1, 1, 1, 1);
        let out = mixed.gated_delta_rule(&gb, params).unwrap().to_vec();

        // The unit state is written once and never decays away.
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[1] - 1.0).abs() < 1e-5);
    }
}
