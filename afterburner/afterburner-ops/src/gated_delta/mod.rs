use afterburner_core::prelude::*;

/// Largest key-head width the recurrent kernel supports (it keeps that many
/// floats of state per value dimension in local memory).
pub const MAX_KEY_HEAD_DIM: usize = 256;

/// Parameters for the Gated DeltaNet linear-attention recurrence.
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaRuleParams {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    /// Epsilon inside the query/key L2 normalization.
    pub eps: f32,
}

impl GatedDeltaRuleParams {
    pub fn new(
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Self {
        Self {
            num_k_heads,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            eps: 1e-6,
        }
    }
}

/// Backend-specific implementation trait for turning the raw `in_proj_a` /
/// `in_proj_b` outputs into Gated DeltaNet `beta` and log-decay `g`.
///
/// `a`/`b` are `[seq, num_heads]`, `ab` is the packed per-head
/// `[A_log, dt_bias]` of length `2 * num_heads`, and the output is
/// `[seq, 2 * num_heads]`.
pub trait GatedDeltaPrepImpl<B: Backend, T: Clone> {
    fn gated_delta_prep(
        a: &Tensor<B, 2, T>,
        b: &Tensor<B, 2, T>,
        ab: &Tensor<B, 1, T>,
    ) -> Tensor<B, 2, T>;
}

/// User-facing trait for the Gated DeltaNet `beta`/decay preparation.
pub trait GatedDeltaPrep<B: Backend, T: Clone> {
    /// Compute `[beta, g]` per token from the `in_proj_a`/`in_proj_b` outputs.
    ///
    /// `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias) <= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if `a` and `b` differ in shape or `ab`
    /// is not `2 * heads` long.
    fn gated_delta_prep(
        &self,
        b: &Tensor<B, 2, T>,
        ab: &Tensor<B, 1, T>,
    ) -> AbResult<Tensor<B, 2, T>>;
}

impl<B: Backend + GatedDeltaPrepImpl<B, T>, T: Clone> GatedDeltaPrep<B, T> for Tensor<B, 2, T> {
    fn gated_delta_prep(
        &self,
        b: &Tensor<B, 2, T>,
        ab: &Tensor<B, 1, T>,
    ) -> AbResult<Tensor<B, 2, T>> {
        let a_shape = self.shape().as_slice();
        let b_shape = b.shape().as_slice();
        let heads = a_shape[1];

        if a_shape != b_shape || heads == 0 || ab.shape().as_slice()[0] != 2 * heads {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::gated_delta_prep(self, b, ab))
    }
}

/// Backend-specific implementation trait for the Gated DeltaNet recurrence.
///
/// `mixed` is `[seq, 2*key_dim + value_dim]` (query, key, value concatenated),
/// `gb` is `[seq, 2*num_v_heads]` from [`GatedDeltaPrep`], and the output is
/// `[seq, value_dim]` before the gated RMSNorm.
pub trait GatedDeltaRuleImpl<B: Backend, T: Clone> {
    fn gated_delta_rule(
        mixed: &Tensor<B, 2, T>,
        gb: &Tensor<B, 2, T>,
        params: GatedDeltaRuleParams,
    ) -> Tensor<B, 2, T>;
}

/// User-facing trait for the Gated DeltaNet linear-attention recurrence.
pub trait GatedDeltaRule<B: Backend, T: Clone> {
    /// Scan the sequence with the gated delta rule.
    ///
    /// Each value head reads key head `v * num_k_heads / num_v_heads`; queries
    /// and keys are L2-normalized and the query is scaled by
    /// `1/sqrt(key_head_dim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMissmatch`] if `mixed`/`gb` do not have the widths
    /// implied by `params`, if the value-head count is not a multiple of the
    /// key-head count, or if the key head is too wide for the kernel.
    fn gated_delta_rule(
        &self,
        gb: &Tensor<B, 2, T>,
        params: impl Into<GatedDeltaRuleParams>,
    ) -> AbResult<Tensor<B, 2, T>>;
}

impl<B: Backend + GatedDeltaRuleImpl<B, T>, T: Clone> GatedDeltaRule<B, T> for Tensor<B, 2, T> {
    fn gated_delta_rule(
        &self,
        gb: &Tensor<B, 2, T>,
        params: impl Into<GatedDeltaRuleParams>,
    ) -> AbResult<Tensor<B, 2, T>> {
        let params = params.into();
        let mixed_shape = self.shape().as_slice();
        let gb_shape = gb.shape().as_slice();

        if params.num_k_heads == 0
            || params.num_v_heads == 0
            || params.key_head_dim == 0
            || params.value_head_dim == 0
            || params.key_head_dim > MAX_KEY_HEAD_DIM
            || params.num_v_heads % params.num_k_heads != 0
        {
            return Err(Error::InvalidParameter);
        }

        let key_dim = params.num_k_heads * params.key_head_dim;
        let value_dim = params.num_v_heads * params.value_head_dim;

        if mixed_shape[1] != 2 * key_dim + value_dim
            || gb_shape[0] != mixed_shape[0]
            || gb_shape[1] != 2 * params.num_v_heads
        {
            return Err(Error::ShapeMissmatch);
        }

        Ok(B::gated_delta_rule(self, gb, params))
    }
}
