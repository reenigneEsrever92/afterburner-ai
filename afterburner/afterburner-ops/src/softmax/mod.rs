use afterburner_core::prelude::*;

/// Parameters for the softmax operation.
#[derive(Debug, Clone)]
pub struct SoftmaxParams {
    /// The axis (dimension) to normalize over. `None` (the default) normalizes
    /// over the last axis.
    pub axis: Option<i32>,
}

impl Default for SoftmaxParams {
    fn default() -> Self {
        Self { axis: None }
    }
}

impl From<i32> for SoftmaxParams {
    fn from(axis: i32) -> Self {
        Self { axis: Some(axis) }
    }
}

impl From<Option<i32>> for SoftmaxParams {
    fn from(axis: Option<i32>) -> Self {
        Self { axis }
    }
}

/// Backend-specific implementation trait for softmax.
pub trait SoftmaxImpl<B: Backend, T: Clone, const D: usize> {
    fn softmax(input: &Tensor<B, D, T>, params: SoftmaxParams) -> Tensor<B, D, T>;
}

/// User-facing convenience trait for softmax.
pub trait Softmax<B: Backend, T: Clone, const D: usize> {
    /// Compute softmax over the configured axis (defaulting to the last axis).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if the requested axis is out of range.
    fn softmax(&self, params: impl Into<SoftmaxParams>) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + SoftmaxImpl<B, T, D>, T: Clone, const D: usize> Softmax<B, T, D>
    for Tensor<B, D, T>
{
    fn softmax(&self, params: impl Into<SoftmaxParams>) -> AbResult<Tensor<B, D, T>> {
        let params = params.into();

        if let Some(axis) = params.axis {
            let normalized = if axis < 0 {
                (D as i32 + axis) as usize
            } else {
                axis as usize
            };

            if normalized >= D {
                return Err(Error::InvalidDimension);
            }
        }

        Ok(B::softmax(self, params))
    }
}
