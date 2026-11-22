use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::rope::RustGpuRoPEParams;

use crate::{run_with_backend, RustGpu};

impl RoPEImpl<RustGpu, f32> for RustGpu {
    fn rope(
        input: &Tensor<RustGpu, 3, f32>,
        cos: &Tensor<RustGpu, 2, f32>,
        sin: &Tensor<RustGpu, 2, f32>,
    ) -> Tensor<RustGpu, 3, f32> {
        run_with_backend(|backend| {
            let output = Tensor::create(*input.shape());
            backend.create_buffer(output.id, output.size()).unwrap();

            let shape = input.shape().as_slice();
            let (seq, num_heads, head_dim) = (shape[0], shape[1], shape[2]);
            // `cos`/`sin` are `[seq, rotary_dim]`; smaller than `head_dim` means
            // partial RoPE.
            let rotary_dim = cos.shape().as_slice()[1];

            let params = RustGpuRoPEParams::new_partial(seq, num_heads, head_dim, rotary_dim);

            backend.run_shader_3("rope", input.id, cos.id, sin.id, output.id, params);

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_rope_identity() {
        init();
        // seq=1, heads=1, head_dim=4; cos=1, sin=0 -> identity.
        let input: Tensor<RustGpu, 3, f32> =
            RustGpu::new_tensor(Shape([1, 1, 4]), vec![1.0, 2.0, 3.0, 4.0]);
        let cos: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 4]), vec![1.0; 4]);
        let sin: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([1, 4]), vec![0.0; 4]);

        let result = input.rope(&cos, &sin).unwrap();

        assert_eq!(result.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }
}
