use afterburner_core::prelude::*;

/// Backend-specific implementation trait for RMSNorm over the trailing axis.
pub trait RMSNormImpl<B: Backend, T: Clone, const D: usize> {
    fn rms_norm(input: &Tensor<B, D, T>, weight: &Tensor<B, 1, T>, epsilon: f32)
        -> Tensor<B, D, T>;
}

/// Backend-specific implementation trait for *zero-centered* RMSNorm over the
/// trailing axis.
pub trait RMSNormZeroCenteredImpl<B: Backend, T: Clone, const D: usize> {
    fn rms_norm_zero_centered(
        input: &Tensor<B, D, T>,
        weight: &Tensor<B, 1, T>,
        epsilon: f32,
    ) -> Tensor<B, D, T>;
}

/// User-facing convenience trait for RMSNorm.
pub trait RMSNorm<B: Backend, T: Clone, const D: usize> {
    /// Normalize over the trailing axis: `x * weight / sqrt(mean(x^2) + epsilon)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the weight length does not equal the
    /// trailing (feature) dimension of the input.
    fn rms_norm(&self, weight: &Tensor<B, 1, T>, epsilon: f32) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + RMSNormImpl<B, T, D>, T: Clone, const D: usize> RMSNorm<B, T, D>
    for Tensor<B, D, T>
{
    fn rms_norm(&self, weight: &Tensor<B, 1, T>, epsilon: f32) -> AbResult<Tensor<B, D, T>> {
        let last = self.shape().as_slice()[D - 1];
        if weight.shape().as_slice()[0] != last {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::rms_norm(self, weight, epsilon))
    }
}

/// User-facing convenience trait for *zero-centered* RMSNorm.
pub trait RMSNormZeroCentered<B: Backend, T: Clone, const D: usize> {
    /// Normalize over the trailing axis and scale by `1 + weight`:
    /// `x * (1 + weight) / sqrt(mean(x^2) + epsilon)`.
    ///
    /// This is the Qwen3.5 RMSNorm convention, whose checkpoint stores the
    /// scale as an offset from one rather than as a direct multiplier.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the weight length does not equal the
    /// trailing (feature) dimension of the input.
    fn rms_norm_zero_centered(
        &self,
        weight: &Tensor<B, 1, T>,
        epsilon: f32,
    ) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + RMSNormZeroCenteredImpl<B, T, D>, T: Clone, const D: usize>
    RMSNormZeroCentered<B, T, D> for Tensor<B, D, T>
{
    fn rms_norm_zero_centered(
        &self,
        weight: &Tensor<B, 1, T>,
        epsilon: f32,
    ) -> AbResult<Tensor<B, D, T>> {
        let last = self.shape().as_slice()[D - 1];
        if weight.shape().as_slice()[0] != last {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::rms_norm_zero_centered(self, weight, epsilon))
    }
}
