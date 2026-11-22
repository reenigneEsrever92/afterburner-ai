#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuAttentionCachedParams {
    pub q_seq: u32,
    pub kv_seq: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
}

impl RustGpuAttentionCachedParams {
    pub fn new(
        q_seq: usize,
        kv_seq: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Self {
        Self {
            q_seq: q_seq as u32,
            kv_seq: kv_seq as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            scale,
        }
    }
}

/// Causal scaled-dot-product attention with grouped-query attention (GQA) where
/// `Q` covers only the most recent positions of `K`/`V` — the decoding half of a
/// KV cache.
///
/// `Q` is `[q_seq, num_heads, head_dim]`; `K`/`V` are
/// `[kv_seq, num_kv_heads, head_dim]` (row-major) with `q_seq <= kv_seq`. The
/// queries are the *tail* of the keys, so query `i` is at absolute position
/// `kv_seq - q_seq + i` and may attend to keys `0..=(kv_seq - q_seq + i)`. With
/// `q_seq == 1` that is simply "every cached key"; with `q_seq == kv_seq` it
/// coincides with the plain causal mask of [`crate::attention`].
///
/// Each query head `h` reads key/value head `h * num_kv_heads / num_heads`.
/// Numerically stable via per-query max subtraction. Correctness-first: scores
/// are recomputed per element.
pub fn attention_cached(
    idx: usize,
    params: &RustGpuAttentionCachedParams,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
) {
    let q_seq = params.q_seq as usize;
    let kv_seq = params.kv_seq as usize;
    let num_heads = params.num_heads as usize;
    let num_kv_heads = params.num_kv_heads as usize;
    let head_dim = params.head_dim as usize;
    let scale = params.scale;

    if q_seq == 0 || kv_seq < q_seq || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return;
    }

    let total = q_seq * num_heads * head_dim;
    if idx >= total {
        return;
    }

    let q_per_head = num_heads * head_dim;
    let kv_per_head = num_kv_heads * head_dim;
    let q_pos = idx / q_per_head;
    let rem = idx % q_per_head;
    let h = rem / head_dim;
    let d = rem % head_dim;

    // Grouped-query mapping: query head h -> key/value head kv_h.
    let kv_h = h * num_kv_heads / num_heads;

    let q_base = q_pos * q_per_head + h * head_dim;

    // Query `q_pos` sits at absolute position `kv_seq - q_seq + q_pos`, so the
    // keys it may attend to are the first `visible` ones.
    let visible = kv_seq - q_seq + q_pos + 1;

    let exp = |x: f32| {
        #[cfg(target_arch = "spirv")]
        {
            use spirv_std::num_traits::Float;
            Float::exp(x)
        }
        #[cfg(not(target_arch = "spirv"))]
        {
            x.exp()
        }
    };

    // First pass: max score over the visible keys, for numerical stability.
    let mut max_score = f32::NEG_INFINITY;
    for j in 0..visible {
        let k_base = j * kv_per_head + kv_h * head_dim;
        let mut s = 0.0f32;
        for dd in 0..head_dim {
            s += q[q_base + dd] * k[k_base + dd];
        }
        s *= scale;
        if s > max_score {
            max_score = s;
        }
    }

    // Second pass: softmax denominator.
    let mut sum = 0.0f32;
    for j in 0..visible {
        let k_base = j * kv_per_head + kv_h * head_dim;
        let mut s = 0.0f32;
        for dd in 0..head_dim {
            s += q[q_base + dd] * k[k_base + dd];
        }
        s *= scale;
        sum += exp(s - max_score);
    }

    // Third pass: weighted value sum.
    let mut out = 0.0f32;
    for j in 0..visible {
        let k_base = j * kv_per_head + kv_h * head_dim;
        let v_base = j * kv_per_head + kv_h * head_dim;
        let mut s = 0.0f32;
        for dd in 0..head_dim {
            s += q[q_base + dd] * k[k_base + dd];
        }
        s *= scale;
        let w = exp(s - max_score) / sum;
        out += w * v[v_base + d];
    }

    output[idx] = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_query_sees_every_cached_key() {
        // q_seq=1 against three cached keys: equal scores -> mean of the values.
        let q = [1.0f32];
        let k = [1.0f32, 1.0, 1.0];
        let v = [10.0f32, 20.0, 30.0];
        let mut output = [0.0f32; 1];

        let params = RustGpuAttentionCachedParams::new(1, 3, 1, 1, 1, 1.0);
        attention_cached(0, &params, &q, &k, &v, &mut output);

        assert!((output[0] - 20.0).abs() < 1e-4);
    }

    #[test]
    fn test_chunk_masks_by_absolute_position() {
        // A two-token chunk against a four-token cache: query 0 is absolute
        // position 2 (sees keys 0..=2), query 1 is position 3 (sees all keys).
        let q = [1.0f32, 1.0];
        let k = [1.0f32, 1.0, 1.0, 1.0];
        let v = [10.0f32, 20.0, 30.0, 1000.0];
        let mut output = [0.0f32; 2];

        let params = RustGpuAttentionCachedParams::new(2, 4, 1, 1, 1, 1.0);
        for i in 0..2 {
            attention_cached(i, &params, &q, &k, &v, &mut output);
        }

        assert!((output[0] - 20.0).abs() < 1e-4);
        assert!((output[1] - 265.0).abs() < 1e-4);
    }

    #[test]
    fn test_matches_plain_causal_attention_without_cache() {
        // With q_seq == kv_seq the cached op is plain causal attention.
        let q = [1.0f32, 1.0];
        let k = [1.0f32, 1.0];
        let v = [100.0f32, 200.0];
        let mut cached = [0.0f32; 2];
        let mut plain = [0.0f32; 2];

        let params = RustGpuAttentionCachedParams::new(2, 2, 1, 1, 1, 1.0);
        for i in 0..2 {
            attention_cached(i, &params, &q, &k, &v, &mut cached);
        }

        let plain_params = crate::attention::RustGpuAttentionParams::new(2, 1, 1, 1, 1.0);
        for i in 0..2 {
            crate::attention::attention(i, &plain_params, &q, &k, &v, &mut plain);
        }

        assert!((cached[0] - plain[0]).abs() < 1e-6);
        assert!((cached[1] - plain[1]).abs() < 1e-6);
    }

    #[test]
    fn test_gqa_two_query_heads_share_kv_head() {
        // num_heads=2, num_kv_heads=1, head_dim=1, one cached key.
        let q = [1.0f32, 1.0];
        let k = [1.0f32];
        let v = [7.0f32];
        let mut output = [0.0f32; 2];

        let params = RustGpuAttentionCachedParams::new(1, 1, 2, 1, 1, 1.0);
        for i in 0..2 {
            attention_cached(i, &params, &q, &k, &v, &mut output);
        }

        assert!((output[0] - 7.0).abs() < 1e-5);
        assert!((output[1] - 7.0).abs() < 1e-5);
    }
}
