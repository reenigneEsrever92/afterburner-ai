use afterburner_core::prelude::*;

/// Backend-specific implementation trait for rotary position embeddings.
///
/// Input is `[seq, num_heads, head_dim]`; `cos`/`sin` are `[seq, head_dim]`.
pub trait RoPEImpl<B: Backend, T: Clone> {
    fn rope(
        input: &Tensor<B, 3, T>,
        cos: &Tensor<B, 2, T>,
        sin: &Tensor<B, 2, T>,
    ) -> Tensor<B, 3, T>;
}

/// User-facing convenience trait for rotary position embeddings.
pub trait RoPE<B: Backend, T: Clone> {
    /// Apply rotary position embeddings using precomputed `cos`/`sin` tables.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if `cos`/`sin` are not `[seq, head_dim]`
    /// matching the input's sequence length and trailing dimension.
    fn rope(&self, cos: &Tensor<B, 2, T>, sin: &Tensor<B, 2, T>) -> AbResult<Tensor<B, 3, T>>;
}

impl<B: Backend + RoPEImpl<B, T>, T: Clone> RoPE<B, T> for Tensor<B, 3, T> {
    fn rope(&self, cos: &Tensor<B, 2, T>, sin: &Tensor<B, 2, T>) -> AbResult<Tensor<B, 3, T>> {
        let shape = self.shape().as_slice();
        let (seq, _num_heads, head_dim) = (shape[0], shape[1], shape[2]);

        let expected = [seq, head_dim];
        if cos.shape().as_slice() != &expected || sin.shape().as_slice() != &expected {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::rope(self, cos, sin))
    }
}
