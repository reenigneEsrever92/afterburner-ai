use afterburner_core::prelude::*;

/// Parameters for causal attention over cached keys/values.
#[derive(Debug, Clone)]
pub struct AttentionCachedParams {
    /// Scale applied to the dot product before softmax, typically `1/sqrt(head_dim)`.
    pub scale: f32,
}

impl Default for AttentionCachedParams {
    fn default() -> Self {
        Self { scale: 0.0 }
    }
}

impl From<f32> for AttentionCachedParams {
    fn from(scale: f32) -> Self {
        Self { scale }
    }
}

/// Backend-specific implementation trait for causal attention over a KV cache.
///
/// `Q` is `[q_seq, num_heads, head_dim]`; `K`/`V` are `[kv_seq, num_kv_heads, head_dim]`
/// with `q_seq <= kv_seq`. The queries are the most recent positions, so query `i`
/// is at absolute position `kv_seq - q_seq + i` and may attend to keys
/// `0..=(kv_seq - q_seq + i)`. The output has the same shape as `Q`.
pub trait AttentionCachedImpl<B: Backend, T: Clone> {
    fn attention_cached(
        q: &Tensor<B, 3, T>,
        k: &Tensor<B, 3, T>,
        v: &Tensor<B, 3, T>,
        params: AttentionCachedParams,
    ) -> Tensor<B, 3, T>;
}

/// User-facing trait for attention over a KV cache: the same computation as
/// [`crate::attention::Attention`], but the query may cover only the newest
/// positions of the cached keys.
pub trait AttentionCached<B: Backend, T: Clone> {
    /// Compute `softmax(Q·Kᵀ·scale + causal_mask)·V` with grouped-query attention,
    /// where `Q` is the tail of `K`/`V`.
    ///
    /// Use this for a cached decoder: append the new token's `K`/`V` to the cache
    /// and pass the single query row, or prefill a whole chunk with
    /// `q_seq == kv_seq`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if `Q` is longer than `K`/`V`, if the head
    /// dimensions differ, or if `num_heads` is not a multiple of `num_kv_heads`.
    fn attention_cached(
        &self,
        k: &Tensor<B, 3, T>,
        v: &Tensor<B, 3, T>,
        params: impl Into<AttentionCachedParams>,
    ) -> AbResult<Tensor<B, 3, T>>;
}

impl<B: Backend + AttentionCachedImpl<B, T>, T: Clone> AttentionCached<B, T> for Tensor<B, 3, T> {
    fn attention_cached(
        &self,
        k: &Tensor<B, 3, T>,
        v: &Tensor<B, 3, T>,
        params: impl Into<AttentionCachedParams>,
    ) -> AbResult<Tensor<B, 3, T>> {
        let q_shape = self.shape().as_slice();
        let k_shape = k.shape().as_slice();
        let v_shape = v.shape().as_slice();

        // The query may be a suffix of the cached positions, but never longer.
        if q_shape[0] > k_shape[0] || k_shape[0] != v_shape[0] {
            return Err(Error::ShapeMissmatch);
        }
        if q_shape[2] != k_shape[2] || k_shape[2] != v_shape[2] {
            return Err(Error::ShapeMissmatch);
        }
        if k_shape[1] != v_shape[1] || k_shape[1] == 0 || q_shape[1] % k_shape[1] != 0 {
            return Err(Error::ShapeMissmatch);
        }

        let params = params.into();
        Ok(B::attention_cached(self, k, v, params))
    }
}
