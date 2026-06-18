#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuRoPEParams {
    pub seq: u32,
    pub num_heads: u32,
    pub head_dim: u32,
}

impl RustGpuRoPEParams {
    pub fn new(seq: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            seq: seq as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
        }
    }
}

/// Apply rotary position embeddings (Llama/Qwen "rotate half" convention).
///
/// Input is `[seq, num_heads, head_dim]`; `cos`/`sin` are `[seq, head_dim]` with
/// `cos[p][d] = cos(theta_{p, d % (head_dim/2)})` and the same for `sin`. For a
/// query/key element at `(p, h, d)`:
///
/// ```text
/// rotate_half(x)[d] = -x[d + half]  if d < half
///                   =  x[d - half]  otherwise
/// output = x * cos + rotate_half(x) * sin
/// ```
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

    if head_dim == 0 {
        return;
    }
    let half = head_dim / 2;
    let total = seq * num_heads * head_dim;
    if idx >= total {
        return;
    }

    let per_head = num_heads * head_dim;
    let p = idx / per_head;
    let rem = idx % per_head;
    let d = rem % head_dim;

    let c = cos[p * head_dim + d];
    let s = sin[p * head_dim + d];
    let x = input[idx];

    // rotate_half(x) at position d.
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
}
