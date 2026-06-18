use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::matmul::{RustGpuBatchedMatMulParams, RustGpuMatMulParams};
use half::{bf16, f16};

use crate::{run_with_backend, RustGpu};

impl MatMulImpl<RustGpu, f32> for RustGpu {
    fn matmul(a: &Tensor<RustGpu, 2, f32>, b: &Tensor<RustGpu, 2, f32>) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let m = a.shape().as_slice()[0];
            let k = a.shape().as_slice()[1];
            let n = b.shape().as_slice()[1];

            let output = Tensor::create(Shape([m, n]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuMatMulParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
            };

            backend.run_shader_2("matmul", a.id, b.id, output.id, params);

            output
        })
    }
}

impl BatchedMatMulImpl<RustGpu, f32> for RustGpu {
    fn batched_matmul(
        a: &Tensor<RustGpu, 3, f32>,
        b: &Tensor<RustGpu, 3, f32>,
    ) -> Tensor<RustGpu, 3, f32> {
        run_with_backend(|backend| {
            let batch = a.shape().as_slice()[0];
            let m = a.shape().as_slice()[1];
            let k = a.shape().as_slice()[2];
            let n = b.shape().as_slice()[2];

            let output = Tensor::create(Shape([batch, m, n]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuBatchedMatMulParams {
                batch: batch as u32,
                m: m as u32,
                k: k as u32,
                n: n as u32,
            };

            backend.run_shader_2("matmul_batched", a.id, b.id, output.id, params);

            output
        })
    }
}

impl MatMulF16Impl<RustGpu> for RustGpu {
    fn matmul_f16(
        a: &Tensor<RustGpu, 2, f32>,
        b: &Tensor<RustGpu, 2, f16>,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let m = a.shape().as_slice()[0];
            let k = a.shape().as_slice()[1];
            let n = b.shape().as_slice()[1];

            let output = Tensor::create(Shape([m, n]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuMatMulParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
            };

            // The f16 weight buffer is read as raw bytes by the shader.
            backend.run_shader_2("matmul_f16", a.id, b.id, output.id, params);

            output
        })
    }
}

impl MatMulBF16Impl<RustGpu> for RustGpu {
    fn matmul_bf16(
        a: &Tensor<RustGpu, 2, f32>,
        b: &Tensor<RustGpu, 2, bf16>,
    ) -> Tensor<RustGpu, 2, f32> {
        run_with_backend(|backend| {
            let m = a.shape().as_slice()[0];
            let k = a.shape().as_slice()[1];
            let n = b.shape().as_slice()[1];

            let output = Tensor::create(Shape([m, n]));
            backend.create_buffer(output.id, output.size()).unwrap();

            let params = RustGpuMatMulParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
            };

            // The bf16 weight buffer is read as raw bytes by the shader.
            backend.run_shader_2("matmul_bf16", a.id, b.id, output.id, params);

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_matmul() {
        init();

        let a: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b: Tensor<RustGpu, 2, f32> =
            RustGpu::new_tensor(Shape([3, 2]), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);

        let result = a.matmul(&b).unwrap();

        assert_eq!(result.shape(), &Shape([2, 2]));
        assert_eq!(result.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_batched_matmul() {
        init();

        let a: Tensor<RustGpu, 3, f32> =
            RustGpu::new_tensor(Shape([2, 1, 2]), vec![1.0, 2.0, 3.0, 4.0]);
        let b: Tensor<RustGpu, 3, f32> =
            RustGpu::new_tensor(Shape([2, 2, 1]), vec![5.0, 6.0, 7.0, 8.0]);

        let result = a.batched_matmul(&b).unwrap();

        assert_eq!(result.shape(), &Shape([2, 1, 1]));
        assert_eq!(result.to_vec(), vec![17.0, 53.0]);
    }
}
