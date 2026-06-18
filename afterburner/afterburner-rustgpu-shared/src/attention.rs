#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuAttentionParams {
    pub seq: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
}

impl RustGpuAttentionParams {
    pub fn new(
        seq: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Self {
        Self {
            seq: seq as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            scale,
        }
    }
}

/// Causal scaled-dot-product attention with grouped-query attention (GQA).
///
/// `Q` is `[seq, num_heads, head_dim]`; `K`/`V` are `[seq, num_kv_heads, head_dim]`
/// (row-major). Each query head `h` reads key/value head `h * num_kv_heads / num_heads`.
/// For each output element `(q, h, d)` it computes the causal attention
/// `softmax(Q·Kᵀ/√d + mask)·V`, masking key positions `j > q` to `-inf`.
/// Numerically stable via per-query max subtraction. Correctness-first: scores
/// are recomputed per element.
pub fn attention(
    idx: usize,
    params: &RustGpuAttentionParams,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let num_heads = params.num_heads as usize;
    let num_kv_heads = params.num_kv_heads as usize;
    let head_dim = params.head_dim as usize;
    let scale = params.scale;

    if seq == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return;
    }

    let total = seq * num_heads * head_dim;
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

    // First pass: max score over causal keys (j <= q_pos) for stability.
    let mut max_score = f32::NEG_INFINITY;
    for j in 0..=q_pos {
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
    for j in 0..=q_pos {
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
    for j in 0..=q_pos {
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
    fn test_attention_single_token_self_attention() {
        // seq=1, num_heads=1, num_kv_heads=1, head_dim=2. A single token attends only to itself.
        let q = [1.0f32, 2.0];
        let k = [1.0f32, 2.0];
        let v = [3.0f32, 4.0];
        let mut output = [0.0f32; 2];

        let params = RustGpuAttentionParams::new(1, 1, 1, 2, 1.0 / (2.0f32).sqrt());
        for i in 0..2 {
            attention(i, &params, &q, &k, &v, &mut output);
        }

        // Only one key: softmax -> 1.0, output = V.
        assert!((output[0] - 3.0).abs() < 1e-5);
        assert!((output[1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_attention_causal_mask() {
        // seq=2, num_heads=1, num_kv_heads=1, head_dim=1. Token 1 must not attend to
        // token 0's value when it is the only key allowed by causality.
        // Use q[0]=1, q[1]=1, k[0]=1, k[1]=1, v[0]=100, v[1]=200.
        let q = [1.0f32, 1.0];
        let k = [1.0f32, 1.0];
        let v = [100.0f32, 200.0];
        let mut output = [0.0f32; 2];

        let params = RustGpuAttentionParams::new(2, 1, 1, 1, 1.0);
        for i in 0..2 {
            attention(i, &params, &q, &k, &v, &mut output);
        }

        // Token 0 attends only to key 0 -> value 100.
        assert!((output[0] - 100.0).abs() < 1e-4);
        // Token 1 attends to keys 0 and 1 equally (scores equal) -> (100+200)/2.
        assert!((output[1] - 150.0).abs() < 1e-4);
    }

    #[test]
    fn test_attention_gqa_two_query_heads_share_kv() {
        // seq=1, num_heads=2, num_kv_heads=1, head_dim=1.
        // Both query heads map to the single KV head (kv_h = h*1/2 = 0).
        let q = [1.0f32, 1.0]; // q head 0, q head 1
        let k = [1.0f32];
        let v = [7.0f32];
        let mut output = [0.0f32; 2];

        let params = RustGpuAttentionParams::new(1, 2, 1, 1, 1.0);
        for i in 0..2 {
            attention(i, &params, &q, &k, &v, &mut output);
        }

        // Single key -> softmax = 1.0 -> both heads output V=7.
        assert!((output[0] - 7.0).abs() < 1e-5);
        assert!((output[1] - 7.0).abs() < 1e-5);
    }
}
