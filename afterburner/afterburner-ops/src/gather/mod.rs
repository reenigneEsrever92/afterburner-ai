use afterburner_core::prelude::*;
use half::{bf16, f16};

/// Backend-specific implementation trait for embedding lookup.
///
/// `weight` is `[vocab, hidden]`, `indices` is `[seq]` of `i32` token ids, and
/// the output is `[seq, hidden]`.
pub trait GatherImpl<B: Backend, T: Clone> {
    fn gather(weight: &Tensor<B, 2, T>, indices: &Tensor<B, 1, i32>) -> Tensor<B, 2, T>;
}

/// User-facing convenience trait for embedding lookup.
pub trait Gather<B: Backend, T: Clone> {
    /// Look up rows of `weight` at the given token `indices`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the output sequence length would not
    /// match `indices`, or the weight is empty.
    fn gather(&self, indices: &Tensor<B, 1, i32>) -> AbResult<Tensor<B, 2, T>>;
}

impl<B: Backend + GatherImpl<B, T>, T: Clone> Gather<B, T> for Tensor<B, 2, T> {
    fn gather(&self, indices: &Tensor<B, 1, i32>) -> AbResult<Tensor<B, 2, T>> {
        let weight_shape = self.shape().as_slice();
        let (_vocab, hidden) = (weight_shape[0], weight_shape[1]);

        if hidden == 0 {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::gather(self, indices))
    }
}

/// Backend-specific implementation trait for embedding lookup with `f16` weights.
pub trait GatherF16Impl<B: Backend> {
    fn gather_f16(weight: &Tensor<B, 2, f16>, indices: &Tensor<B, 1, i32>) -> Tensor<B, 2, f32>;
}

/// User-facing convenience trait for embedding lookup with `f16` weights.
pub trait GatherF16<B: Backend> {
    /// Look up rows of the `f16` weight at the given token `indices`, returning `f32`.
    fn gather_f16(&self, indices: &Tensor<B, 1, i32>) -> AbResult<Tensor<B, 2, f32>>;
}

impl<B: Backend + GatherF16Impl<B>> GatherF16<B> for Tensor<B, 2, f16> {
    fn gather_f16(&self, indices: &Tensor<B, 1, i32>) -> AbResult<Tensor<B, 2, f32>> {
        if self.shape().as_slice()[1] == 0 {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::gather_f16(self, indices))
    }
}

/// Backend-specific implementation trait for embedding lookup with `bf16` weights.
pub trait GatherBF16Impl<B: Backend> {
    fn gather_bf16(weight: &Tensor<B, 2, bf16>, indices: &Tensor<B, 1, i32>) -> Tensor<B, 2, f32>;
}

/// User-facing convenience trait for embedding lookup with `bf16` weights.
pub trait GatherBF16<B: Backend> {
    /// Look up rows of the `bf16` weight at the given token `indices`, returning `f32`.
    fn gather_bf16(&self, indices: &Tensor<B, 1, i32>) -> AbResult<Tensor<B, 2, f32>>;
}

impl<B: Backend + GatherBF16Impl<B>> GatherBF16<B> for Tensor<B, 2, bf16> {
    fn gather_bf16(&self, indices: &Tensor<B, 1, i32>) -> AbResult<Tensor<B, 2, f32>> {
        if self.shape().as_slice()[1] == 0 {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::gather_bf16(self, indices))
    }
}
