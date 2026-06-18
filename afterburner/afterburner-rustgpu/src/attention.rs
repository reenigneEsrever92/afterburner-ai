use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::attention::RustGpuAttentionParams;

use crate::{run_with_backend, RustGpu};

impl AttentionImpl<RustGpu, f32> for RustGpu {
    fn attention(
        q: &Tensor<RustGpu, 3, f32>,
        k: &Tensor<RustGpu, 3, f32>,
        v: &Tensor<RustGpu, 3, f32>,
        params: AttentionParams,
    ) -> Tensor<RustGpu, 3, f32> {
        run_with_backend(|backend| {
            let output = Tensor::create(*q.shape());
            backend.create_buffer(output.id, output.size()).unwrap();

            let q_shape = q.shape().as_slice();
            let k_shape = k.shape().as_slice();
            let (seq, num_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
            let num_kv_heads = k_shape[1];

            let shader_params =
                RustGpuAttentionParams::new(seq, num_heads, num_kv_heads, head_dim, params.scale);

            backend.run_shader_3("attention", q.id, k.id, v.id, output.id, shader_params);

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_attention_causal() {
        init();
        let q: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![1.0, 1.0]);
        let k: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![1.0, 1.0]);
        let v: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![100.0, 200.0]);

        let result = q.attention(&k, &v, 1.0).unwrap();

        let out = result.to_vec();
        assert!((out[0] - 100.0).abs() < 1e-4);
        assert!((out[1] - 150.0).abs() < 1e-4);
    }
}
