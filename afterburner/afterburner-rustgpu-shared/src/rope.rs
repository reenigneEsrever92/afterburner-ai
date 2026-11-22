#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuRoPEParams {
    pub seq: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    /// Number of leading dimensions of each head that are rotated. Equal to
    /// `head_dim` for full RoPE; smaller for *partial* RoPE, where the tail of
    /// the head passes through unchanged (Qwen3.5 rotates only 25% of each head).
    pub rotary_dim: u32,
}

impl RustGpuRoPEParams {
    /// Full RoPE over the whole head.
    pub fn new(seq: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            seq: seq as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: head_dim as u32,
        }
    }

    /// Partial RoPE: rotate the first `rotary_dim` dimensions of each head only.
    pub fn new_partial(seq: usize, num_heads: usize, head_dim: usize, rotary_dim: usize) -> Self {
        Self {
            seq: seq as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
        }
    }
}

/// Apply rotary position embeddings (Llama/Qwen "rotate half" convention).
///
/// Input is `[seq, num_heads, head_dim]`; `cos`/`sin` are `[seq, rotary_dim]`
/// with `cos[p][d] = cos(theta_{p, d})` and the same for `sin`. For a
/// query/key element at `(p, h, d)` within the first `rotary_dim` dimensions:
///
/// ```text
/// rotate_half(x)[d] = -x[d + half]  if d < half
///                   =  x[d - half]  otherwise
/// output = x * cos + rotate_half(x) * sin
/// ```
///
/// with `half = rotary_dim / 2`. Dimensions `d >= rotary_dim` are copied
/// through unchanged (partial RoPE).
pub fn rope(
    idx: usize,
    params: &RustGpuRoPEParams,
    input: &[f32],
    cos: &[f32],
    sin: &[f32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let num_heads = params.num_heads as usize;
    let head_dim = params.head_dim as usize;
    let rotary_dim = (params.rotary_dim as usize).min(head_dim);

    if head_dim == 0 || rotary_dim == 0 {
        return;
    }
    let half = rotary_dim / 2;
    let total = seq * num_heads * head_dim;
    if idx >= total {
        return;
    }

    let per_head = num_heads * head_dim;
    let p = idx / per_head;
    let rem = idx % per_head;
    let d = rem % head_dim;

    // Tail of the head beyond the rotary window passes through untouched.
    if d >= rotary_dim {
        output[idx] = input[idx];
        return;
    }

    let c = cos[p * rotary_dim + d];
    let s = sin[p * rotary_dim + d];
    let x = input[idx];

    // rotate_half(x) at position d, within the rotary window.
    let x_rot = if d < half {
        input[idx + half]
    } else {
        input[idx - half]
    };

    let out = if d < half {
        x * c - x_rot * s
    } else {
        x * c + x_rot * s
    };

    output[idx] = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_half_rotation() {
        // seq=1, num_heads=1, head_dim=4 (half=2).
        // cos = [1, 1, 1, 1], sin = [0, 0, 0, 0] -> identity.
        let input = [1.0f32, 2.0f32, 3.0f32, 4.0f32];
        let cos = [1.0f32; 4];
        let sin = [0.0f32; 4];
        let mut output = [0.0f32; 4];

        let params = RustGpuRoPEParams::new(1, 1, 4);
        for i in 0..4 {
            rope(i, &params, &input, &cos, &sin, &mut output);
        }
        assert_eq!(output, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_rope_quarter_turn() {
        // cos = 0 for all, sin = 1 for all -> pure rotate_half.
        // rotate_half([a,b,c,d]) = [-c, -d, a, b].
        let input = [1.0f32, 2.0f32, 3.0f32, 4.0f32];
        let cos = [0.0f32; 4];
        let sin = [1.0f32; 4];
        let mut output = [0.0f32; 4];

        let params = RustGpuRoPEParams::new(1, 1, 4);
        for i in 0..4 {
            rope(i, &params, &input, &cos, &sin, &mut output);
        }
        // d<2: x*0 - x[d+2]*1 = -x[d+2]
        // d>=2: x*0 + x[d-2]*1 = x[d-2]
        let expected = [-3.0f32, -4.0, 1.0, 2.0];
        for (o, e) in output.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-6);
        }
    }

    #[test]
    fn test_partial_rope_leaves_tail_untouched() {
        // head_dim=6, rotary_dim=4, one head, one position.
        // A quarter turn rotates the first four dims and copies the last two.
        let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let cos = [0.0f32; 4];
        let sin = [1.0f32; 4];
        let mut output = [0.0f32; 6];

        let params = RustGpuRoPEParams::new_partial(1, 1, 6, 4);
        for i in 0..6 {
            rope(i, &params, &input, &cos, &sin, &mut output);
        }
        // First four dims: rotate_half over [1,2,3,4] -> [-3,-4,1,2];
        // the last two dims copy through.
        let expected = [-3.0f32, -4.0, 1.0, 2.0, 5.0, 6.0];
        for (o, e) in output.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-6, "got {output:?}");
        }
    }

    #[test]
    fn test_partial_rope_uses_rotary_stride_for_cos() {
        // Two heads with head_dim=4 and rotary_dim=2: the cos/sin table has a
        // stride of 2, and each head applies the same rotation.
        let input = [1.0f32, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let cos = [0.0f32, 0.0];
        let sin = [1.0f32, 1.0];
        let mut output = [0.0f32; 8];

        let params = RustGpuRoPEParams::new_partial(1, 2, 4, 2);
        for i in 0..8 {
            rope(i, &params, &input, &cos, &sin, &mut output);
        }
        // Head 0 rotates [1,2] by a quarter turn -> [-2, 1], then passes [10,20].
        // Head 1 rotates [3,4] -> [-4, 3], then passes [30,40].
        let expected = [-2.0f32, 1.0, 10.0, 20.0, -4.0, 3.0, 30.0, 40.0];
        for (o, e) in output.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-6, "got {output:?}");
        }
    }
}
