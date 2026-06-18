use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::{maxpool2d::RustGpuMaxPool2DParams, RustGpuShape};
use tracing::debug;

use crate::{run_with_backend, RustGpu};

impl MaxPool2DImpl<RustGpu, f32> for RustGpu {
    fn max_pool_2d(
        tensor: &Tensor<RustGpu, 4, f32>,
        params: MaxPool2DParams,
    ) -> Tensor<RustGpu, 4, f32> {
        run_with_backend(|backend| {
            debug!(?tensor, ?params, "max_pool_2d");

            let in_h = tensor.shape().as_slice()[2];
            let in_w = tensor.shape().as_slice()[3];
            let kh = params.kernel.as_slice()[0];
            let kw = params.kernel.as_slice()[1];
            let sh = params.stride.as_slice()[0];
            let sw = params.stride.as_slice()[1];
            let ph = params.padding.as_slice()[0];
            let pw = params.padding.as_slice()[1];

            let out_h = (in_h + ph - kh) / sh + 1;
            let out_w = (in_w + pw - kw) / sw + 1;

            let new_shape: Shape<4> = [
                tensor.shape().as_slice()[0],
                tensor.shape().as_slice()[1],
                out_h,
                out_w,
            ]
            .into();

            let output = Tensor::create(new_shape);
            backend.create_buffer(output.id, output.size()).unwrap();

            let gpu_params = RustGpuMaxPool2DParams {
                dimensions: RustGpuShape([
                    tensor.shape.0[0] as u32,
                    tensor.shape.0[1] as u32,
                    tensor.shape.0[2] as u32,
                    tensor.shape.0[3] as u32,
                ]),
                kernel: RustGpuShape([kh as u32, kw as u32]),
                stride: RustGpuShape([sh as u32, sw as u32]),
                padding: RustGpuShape([ph as u32, pw as u32]),
            };

            backend.run_shader_with_params("maxpool2d", tensor.id, output.id, gpu_params);

            output
        })
    }
}

#[cfg(test)]
mod test {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_maxpool2d_basic() {
        init();

        // 1 batch, 1 channel, 4x4 input
        let tensor: Tensor<RustGpu, 4, f32> = RustGpu::new_tensor(
            Shape([1, 1, 4, 4]),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        );

        let result = tensor.max_pool_2d(MaxPool2DParams::default()).unwrap();
        // kernel=2x2, stride=2, padding=0 -> 2x2 output
        assert_eq!(result.shape(), &Shape([1, 1, 2, 2]));
        assert_eq!(&result.to_vec(), &[6.0, 8.0, 14.0, 16.0]);
    }

    #[test]
    fn test_maxpool2d_with_padding() {
        init();

        // 1 batch, 1 channel, 3x3 input
        let tensor: Tensor<RustGpu, 4, f32> = RustGpu::new_tensor(
            Shape([1, 1, 3, 3]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        );

        // kernel=2x2, stride=2, padding=1 -> output should be 2x2
        let params = MaxPool2DParams {
            kernel: Shape([2, 2]),
            stride: Shape([2, 2]),
            padding: Shape([1, 1]),
        };
        let result = tensor.max_pool_2d(params).unwrap();
        assert_eq!(result.shape(), &Shape([1, 1, 2, 2]));
        // padded with f32::NEG_INFINITY on the outside
        assert_eq!(&result.to_vec(), &[5.0, 6.0, 8.0, 9.0]);
    }
}
