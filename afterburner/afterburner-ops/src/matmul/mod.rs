use afterburner_core::prelude::*;
use half::{bf16, f16};

/// Backend-specific implementation trait for rank-2 matrix multiplication.
///
/// `A` is `[m, k]` and `B` is `[k, n]`, producing `[m, n]`.
pub trait MatMulImpl<B: Backend, T: Clone> {
    fn matmul(a: &Tensor<B, 2, T>, b: &Tensor<B, 2, T>) -> Tensor<B, 2, T>;
}

/// User-facing convenience trait for rank-2 matrix multiplication.
pub trait MatMul<B: Backend, T: Clone> {
    /// Compute `self @ other`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the inner dimensions do not agree
    /// (`self.shape()[1] != other.shape()[0]`).
    fn matmul(&self, other: &Tensor<B, 2, T>) -> AbResult<Tensor<B, 2, T>>;
}

impl<B: Backend + MatMulImpl<B, T>, T: Clone> MatMul<B, T> for Tensor<B, 2, T> {
    fn matmul(&self, other: &Tensor<B, 2, T>) -> AbResult<Tensor<B, 2, T>> {
        // a: [m, k], b: [k, n] -> [m, n]; inner dimension is k.
        if self.shape().as_slice()[1] != other.shape().as_slice()[0] {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::matmul(self, other))
    }
}

/// Backend-specific implementation trait for batched (rank-3) matrix
/// multiplication over the leading batch dimension.
///
/// `A` is `[batch, m, k]` and `B` is `[batch, k, n]`, producing `[batch, m, n]`.
pub trait BatchedMatMulImpl<B: Backend, T: Clone> {
    fn batched_matmul(a: &Tensor<B, 3, T>, b: &Tensor<B, 3, T>) -> Tensor<B, 3, T>;
}

/// User-facing convenience trait for batched matrix multiplication.
pub trait BatchedMatMul<B: Backend, T: Clone> {
    /// Compute an independent `self @ other` for each leading batch entry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the batch dimensions disagree or the
    /// inner dimensions do not agree.
    fn batched_matmul(&self, other: &Tensor<B, 3, T>) -> AbResult<Tensor<B, 3, T>>;
}

impl<B: Backend + BatchedMatMulImpl<B, T>, T: Clone> BatchedMatMul<B, T> for Tensor<B, 3, T> {
    fn batched_matmul(&self, other: &Tensor<B, 3, T>) -> AbResult<Tensor<B, 3, T>> {
        let a = self.shape().as_slice(); // [batch, m, k]
        let b = other.shape().as_slice(); // [batch, k, n]

        if a[0] != b[0] || a[2] != b[1] {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::batched_matmul(self, other))
    }
}

/// Backend-specific implementation trait for mixed-precision matmul: `f32`
/// activations × `f16` weights → `f32` output.
///
/// `A` is `[m, k]` (f32) and `B` is `[k, n]` (f16), producing `[m, n]` (f32).
pub trait MatMulF16Impl<B: Backend> {
    fn matmul_f16(a: &Tensor<B, 2, f32>, b: &Tensor<B, 2, f16>) -> Tensor<B, 2, f32>;
}

/// User-facing convenience trait for mixed-precision matmul.
pub trait MatMulF16<B: Backend> {
    /// Compute `self @ other` where `self` is `f32` and `other` is `f16` weights.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the inner dimensions do not agree.
    fn matmul_f16(&self, other: &Tensor<B, 2, f16>) -> AbResult<Tensor<B, 2, f32>>;
}

impl<B: Backend + MatMulF16Impl<B>> MatMulF16<B> for Tensor<B, 2, f32> {
    fn matmul_f16(&self, other: &Tensor<B, 2, f16>) -> AbResult<Tensor<B, 2, f32>> {
        if self.shape().as_slice()[1] != other.shape().as_slice()[0] {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::matmul_f16(self, other))
    }
}

/// Backend-specific implementation trait for mixed-precision matmul: `f32`
/// activations × `bf16` weights → `f32` output.
///
/// `A` is `[m, k]` (f32) and `B` is `[k, n]` (bf16), producing `[m, n]` (f32).
pub trait MatMulBF16Impl<B: Backend> {
    fn matmul_bf16(a: &Tensor<B, 2, f32>, b: &Tensor<B, 2, bf16>) -> Tensor<B, 2, f32>;
}

/// User-facing convenience trait for mixed-precision matmul with bf16 weights.
pub trait MatMulBF16<B: Backend> {
    /// Compute `self @ other` where `self` is `f32` and `other` is `bf16` weights.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the inner dimensions do not agree.
    fn matmul_bf16(&self, other: &Tensor<B, 2, bf16>) -> AbResult<Tensor<B, 2, f32>>;
}

impl<B: Backend + MatMulBF16Impl<B>> MatMulBF16<B> for Tensor<B, 2, f32> {
    fn matmul_bf16(&self, other: &Tensor<B, 2, bf16>) -> AbResult<Tensor<B, 2, f32>> {
        if self.shape().as_slice()[1] != other.shape().as_slice()[0] {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::matmul_bf16(self, other))
    }
}
