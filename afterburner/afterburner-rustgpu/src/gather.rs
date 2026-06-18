use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::gather::RustGpuGatherParams;
use half::{bf16, f16};

use crate::{run_with_backend, RustGpu};

impl GatherImpl<RustGpu, f32> for RustGpu {
    fn gather(
        weight: &Tensor<RustGpu, 2, f32>,
        indices: &Tensor<RustGpu, 1, i32>,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let seq = indices.shape().as_slice()[0];
            let hidden = weight.shape().as_slice()[1];

            let output = Tensor::create(Shape([seq, hidden]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuGatherParams::new(seq, hidden);

            // weight (binding 0) + indices (binding 1) + output (binding 2).
            backend.run_shader_2("gather", weight.id, indices.id, output.id, params);

            output
        })
    }
}

impl GatherF16Impl<RustGpu> for RustGpu {
    fn gather_f16(
        weight: &Tensor<RustGpu, 2, f16>,
        indices: &Tensor<RustGpu, 1, i32>,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let seq = indices.shape().as_slice()[0];
            let hidden = weight.shape().as_slice()[1];

            let output = Tensor::create(Shape([seq, hidden]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuGatherParams::new(seq, hidden);

            // The f16 weight buffer is read as raw bytes by the shader.
            backend.run_shader_2("gather_f16", weight.id, indices.id, output.id, params);

            output
        })
    }
}

impl GatherBF16Impl<RustGpu> for RustGpu {
    fn gather_bf16(
        weight: &Tensor<RustGpu, 2, bf16>,
        indices: &Tensor<RustGpu, 1, i32>,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let seq = indices.shape().as_slice()[0];
            let hidden = weight.shape().as_slice()[1];

            let output = Tensor::create(Shape([seq, hidden]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuGatherParams::new(seq, hidden);

            // The bf16 weight buffer is read as raw bytes by the shader.
            backend.run_shader_2("gather_bf16", weight.id, indices.id, output.id, params);

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_gather() {
        init();
        let weight: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([3, 2]), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let indices: Tensor<RustGpu, 1, i32> = RustGpu::new_tensor(Shape([3]), vec![2, 0, 1]);

        let result = weight.gather(&indices).unwrap();

        assert_eq!(result.to_vec(), vec![4.0, 5.0, 0.0, 1.0, 2.0, 3.0]);
    }
}
