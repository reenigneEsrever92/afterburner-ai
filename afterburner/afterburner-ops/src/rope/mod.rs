use afterburner_core::prelude::*;

/// Backend-specific implementation trait for rotary position embeddings.
///
/// Input is `[seq, num_heads, head_dim]`; `cos`/`sin` are `[seq, rotary_dim]`
/// with `rotary_dim <= head_dim` (partial rotation when smaller).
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
    /// `cos`/`sin` are `[seq, rotary_dim]` with `rotary_dim <= head_dim`.
    /// When `rotary_dim < head_dim` only the leading `rotary_dim` dimensions of
    /// each head are rotated (partial RoPE) and the rest pass through.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if `cos`/`sin` are not `[seq, rotary_dim]`
    /// matching the input's sequence length, or if `rotary_dim` exceeds the
    /// head dimension or is not even.
    fn rope(&self, cos: &Tensor<B, 2, T>, sin: &Tensor<B, 2, T>) -> AbResult<Tensor<B, 3, T>>;
}

impl<B: Backend + RoPEImpl<B, T>, T: Clone> RoPE<B, T> for Tensor<B, 3, T> {
    fn rope(&self, cos: &Tensor<B, 2, T>, sin: &Tensor<B, 2, T>) -> AbResult<Tensor<B, 3, T>> {
        let shape = self.shape().as_slice();
        let (seq, _num_heads, head_dim) = (shape[0], shape[1], shape[2]);

        // `cos`/`sin` are `[seq, rotary_dim]` with `rotary_dim <= head_dim`.
        // `rotary_dim == head_dim` is full RoPE; a smaller value rotates only
        // the leading dimensions of each head (partial RoPE).
        let rotary_dim = cos.shape().as_slice()[1];

        if cos.shape().as_slice() != &[seq, rotary_dim]
            || sin.shape().as_slice() != &[seq, rotary_dim]
            || rotary_dim == 0
            || rotary_dim > head_dim
            || rotary_dim % 2 != 0
        {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::rope(self, cos, sin))
    }
}
