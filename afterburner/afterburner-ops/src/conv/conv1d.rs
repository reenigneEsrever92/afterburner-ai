use afterburner_core::prelude::*;

/// Parameters for a depthwise causal 1-D convolution.
#[derive(Debug, Clone, Copy)]
pub struct CausalConv1dParams {
    /// Apply SiLU to the convolution result. Qwen3.5's Gated DeltaNet mixer
    /// always does; a plain convolution leaves this `false`.
    pub apply_silu: bool,
}

impl Default for CausalConv1dParams {
    fn default() -> Self {
        Self { apply_silu: false }
    }
}

/// Backend-specific implementation trait for a depthwise causal 1-D convolution.
///
/// `tensor` is `[seq, channels]` and `weights` is `[channels, kernel]`; the
/// output is `[seq, channels]`.
pub trait CausalConv1dImpl<B: Backend, T: Clone> {
    fn causal_conv1d(
        tensor: &Tensor<B, 2, T>,
        weights: &Tensor<B, 2, T>,
        params: CausalConv1dParams,
    ) -> Tensor<B, 2, T>;
}

/// User-facing convenience trait for a depthwise causal 1-D convolution.
pub trait CausalConv1d<B: Backend, T: Clone> {
    /// Convolve each channel over the sequence axis with a causal window.
    ///
    /// Output position `t` depends only on inputs `t - (kernel - 1) ..= t`
    /// (the input is left-padded with `kernel - 1` zeros), so no future token
    /// can leak into the past.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if `weights` does not have one row per
    /// channel, or if the kernel is empty.
    fn causal_conv1d(
        &self,
        weights: &Tensor<B, 2, T>,
        params: impl Into<CausalConv1dParams>,
    ) -> AbResult<Tensor<B, 2, T>>;
}

impl<B: Backend + CausalConv1dImpl<B, T>, T: Clone> CausalConv1d<B, T> for Tensor<B, 2, T> {
    fn causal_conv1d(
        &self,
        weights: &Tensor<B, 2, T>,
        params: impl Into<CausalConv1dParams>,
    ) -> AbResult<Tensor<B, 2, T>> {
        let input_shape = self.shape().as_slice();
        let weight_shape = weights.shape().as_slice();

        // weights: [channels, kernel]
        if input_shape[1] != weight_shape[0] || weight_shape[1] == 0 {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::causal_conv1d(self, weights, params.into()))
    }
}
