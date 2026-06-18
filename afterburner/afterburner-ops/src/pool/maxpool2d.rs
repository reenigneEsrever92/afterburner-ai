use afterburner_core::prelude::*;

/// Parameters for 2D max pooling operation.
#[derive(Debug, Clone)]
pub struct MaxPool2DParams {
    pub kernel: Shape<2>,
    pub stride: Shape<2>,
    pub padding: Shape<2>,
}

impl Default for MaxPool2DParams {
    fn default() -> Self {
        Self {
            kernel: Shape([2, 2]),
            stride: Shape([2, 2]),
            padding: Shape([0, 0]),
        }
    }
}

/// Backend-specific implementation trait for max pooling.
pub trait MaxPool2DImpl<B: Backend, T: Clone> {
    fn max_pool_2d(tensor: &Tensor<B, 4, T>, params: MaxPool2DParams) -> Tensor<B, 4, T>;
}

/// User-facing convenience trait for max pooling on 4D tensors.
pub trait MaxPool2D<B: Backend, T: Clone> {
    fn max_pool_2d(&self, params: impl Into<MaxPool2DParams>) -> AbResult<Tensor<B, 4, T>>;
}

impl<B: Backend + MaxPool2DImpl<B, T>, T: Clone> MaxPool2D<B, T> for Tensor<B, 4, T> {
    fn max_pool_2d(&self, params: impl Into<MaxPool2DParams>) -> AbResult<Tensor<B, 4, T>> {
        Ok(B::max_pool_2d(self, params.into()))
    }
}
