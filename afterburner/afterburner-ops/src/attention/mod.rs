use afterburner_core::prelude::*;

/// Parameters for causal scaled-dot-product attention with grouped-query attention.
#[derive(Debug, Clone)]
pub struct AttentionParams {
    /// Scale applied to the dot product before softmax, typically `1/sqrt(head_dim)`.
    pub scale: f32,
}

impl Default for AttentionParams {
    fn default() -> Self {
        Self { scale: 0.0 }
    }
}

impl From<f32> for AttentionParams {
    fn from(scale: f32) -> Self {
        Self { scale }
    }
}

/// Backend-specific implementation trait for causal scaled-dot-product attention.
///
/// `Q` is `[seq, num_heads, head_dim]`; `K`/`V` are `[seq, num_kv_heads, head_dim]`.
/// The output has the same shape as `Q`.
pub trait AttentionImpl<B: Backend, T: Clone> {
    fn attention(
        q: &Tensor<B, 3, T>,
        k: &Tensor<B, 3, T>,
        v: &Tensor<B, 3, T>,
        params: AttentionParams,
    ) -> Tensor<B, 3, T>;
}

/// User-facing convenience trait for causal scaled-dot-product attention.
pub trait Attention<B: Backend, T: Clone> {
    /// Compute `softmax(Q·Kᵀ·scale + causal_mask)·V` with grouped-query attention.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if the sequence length or head dimension
    /// of `Q`/`K`/`V` differ, or if `num_heads` is not a multiple of `num_kv_heads`.
    fn attention(
        &self,
        k: &Tensor<B, 3, T>,
        v: &Tensor<B, 3, T>,
        params: impl Into<AttentionParams>,
    ) -> AbResult<Tensor<B, 3, T>>;
}

impl<B: Backend + AttentionImpl<B, T>, T: Clone> Attention<B, T> for Tensor<B, 3, T> {
    fn attention(
        &self,
        k: &Tensor<B, 3, T>,
        v: &Tensor<B, 3, T>,
        params: impl Into<AttentionParams>,
    ) -> AbResult<Tensor<B, 3, T>> {
        let q_shape = self.shape().as_slice();
        let k_shape = k.shape().as_slice();
        let v_shape = v.shape().as_slice();

        // seq and head_dim must agree; num_heads must be a multiple of num_kv_heads.
        if q_shape[0] != k_shape[0] || k_shape[0] != v_shape[0] {
            return Err(Error::ShapeMissmatch);
        }
        if q_shape[2] != k_shape[2] || k_shape[2] != v_shape[2] {
            return Err(Error::ShapeMissmatch);
        }
        if k_shape[1] != v_shape[1] || k_shape[1] == 0 || q_shape[1] % k_shape[1] != 0 {
            return Err(Error::ShapeMissmatch);
        }

        let params = params.into();
        Ok(B::attention(self, k, v, params))
    }
}
