#![cfg_attr(target_arch = "spirv", no_std)]

/// Maximum key-head width the recurrent kernel keeps in local state. Qwen3.5
/// uses 128; the guard keeps the fixed-size local array bounded.
pub const MAX_KEY_HEAD_DIM: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuGatedDeltaPrepParams {
    pub seq: u32,
    pub num_heads: u32,
}

impl RustGpuGatedDeltaPrepParams {
    pub fn new(seq: usize, num_heads: usize) -> Self {
        Self {
            seq: seq as u32,
            num_heads: num_heads as u32,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuGatedDeltaRuleParams {
    pub seq: u32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    /// `1 / sqrt(key_head_dim)`, applied to the query.
    pub scale: f32,
    /// Epsilon inside the query/key L2 normalization.
    pub eps: f32,
}

impl RustGpuGatedDeltaRuleParams {
    pub fn new(
        seq: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        scale: f32,
        eps: f32,
    ) -> Self {
        Self {
            seq: seq as u32,
            num_k_heads: num_k_heads as u32,
            num_v_heads: num_v_heads as u32,
            key_head_dim: key_head_dim as u32,
            value_head_dim: value_head_dim as u32,
            scale,
            eps,
        }
    }
}

#[inline]
fn expf(x: f32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        use spirv_std::num_traits::Float;
        Float::exp(x)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        x.exp()
    }
}

#[inline]
fn lnf(x: f32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        use spirv_std::num_traits::Float;
        Float::ln(x)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        x.ln()
    }
}

#[inline]
fn sqrtf(x: f32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        use spirv_std::num_traits::Float;
        Float::sqrt(x)
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        x.sqrt()
    }
}

/// Numerically stable `log(1 + exp(x))`.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        lnf(1.0 + expf(x))
    }
}

/// Turn the raw `in_proj_a` / `in_proj_b` outputs into the Gated DeltaNet
/// per-token `beta` (the write strength) and `g` (the log decay).
///
/// `a` and `b` are `[seq, num_heads]`; `ab` packs the per-head `A_log` and
/// `dt_bias` as `[A_log (num_heads), dt_bias (num_heads)]`. The output is
/// `[seq, 2 * num_heads]`, each row holding `[beta (num_heads), g (num_heads)]`.
///
/// `beta = sigmoid(b)`; `g = -exp(A_log) * softplus(a + dt_bias) <= 0`.
pub fn gated_delta_prep(
    idx: usize,
    params: &RustGpuGatedDeltaPrepParams,
    a: &[f32],
    b: &[f32],
    ab: &[f32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let heads = params.num_heads as usize;
    if seq == 0 || heads == 0 {
        return;
    }

    let row = 2 * heads;
    if idx >= seq * row {
        return;
    }

    let t = idx / row;
    let rem = idx % row;

    if rem < heads {
        // beta = sigmoid(b)
        let x = b[t * heads + rem];
        let clamped = if x > 88.0 {
            88.0
        } else if x < -88.0 {
            -88.0
        } else {
            x
        };
        output[idx] = 1.0 / (1.0 + expf(-clamped));
    } else {
        // g = -exp(A_log) * softplus(a + dt_bias)
        let h = rem - heads;
        let a_log = ab[h];
        let dt_bias = ab[heads + h];
        output[idx] = -expf(a_log) * softplus(a[t * heads + h] + dt_bias);
    }
}

/// Gated DeltaNet (linear attention) recurrence over one value dimension.
///
/// The thread `idx` owns `(value_head, value_dim)` = `(idx / value_head_dim,
/// idx % value_head_dim)` and scans every token, maintaining that column of the
/// `[key_head_dim, value_head_dim]` recurrent state in local memory.
///
/// `mixed` is the post-convolution mixer output `[seq, 2*key_dim + value_dim]`,
/// laid out per token as `[query (key_dim), key (key_dim), value (value_dim)]`.
/// `gb` is `[seq, 2*num_v_heads]` from [`gated_delta_prep`]. The output is
/// `[seq, value_dim]`, *before* the gated RMSNorm.
///
/// Query/key heads are L2-normalized (as in `use_qk_l2norm_in_kernel`) and the
/// query is scaled by `1/sqrt(key_head_dim)`. Value head `v` reads key head
/// `v * num_k_heads / num_v_heads`.
pub fn gated_delta_rule(
    idx: usize,
    params: &RustGpuGatedDeltaRuleParams,
    mixed: &[f32],
    gb: &[f32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let num_k = params.num_k_heads as usize;
    let num_v = params.num_v_heads as usize;
    let kd = params.key_head_dim as usize;
    let vd = params.value_head_dim as usize;

    if seq == 0 || num_k == 0 || num_v == 0 || kd == 0 || vd == 0 || kd > MAX_KEY_HEAD_DIM {
        return;
    }
    if num_v % num_k != 0 {
        return;
    }

    let key_dim = num_k * kd;
    let value_dim = num_v * vd;
    let conv_dim = 2 * key_dim + value_dim;

    if idx >= value_dim {
        return;
    }

    let vh = idx / vd;
    let dv = idx % vd;
    let group = num_v / num_k;
    let kh = vh / group;

    let q_base = kh * kd;
    let k_base = key_dim + kh * kd;
    let v_base = 2 * key_dim + vh * vd + dv;

    // Recurrent state column: state[k] for this (value head, value dim).
    let mut state = [0.0f32; MAX_KEY_HEAD_DIM];

    for t in 0..seq {
        let row = t * conv_dim;

        // L2 normalization of this token's query and key for the head.
        let mut q_sq = 0.0f32;
        let mut k_sq = 0.0f32;
        for k in 0..kd {
            let q = mixed[row + q_base + k];
            let kk = mixed[row + k_base + k];
            q_sq += q * q;
            k_sq += kk * kk;
        }
        let q_inv = 1.0 / sqrtf(q_sq + params.eps);
        let k_inv = 1.0 / sqrtf(k_sq + params.eps);

        let gb_row = t * 2 * num_v;
        let beta = gb[gb_row + vh];
        let decay = expf(gb[gb_row + num_v + vh]);

        // Decay the state, then subtract what the old state already predicts.
        for k in 0..kd {
            state[k] *= decay;
        }
        let mut kv_mem = 0.0f32;
        for k in 0..kd {
            let kn = mixed[row + k_base + k] * k_inv;
            kv_mem += state[k] * kn;
        }
        let delta = (mixed[row + v_base] - kv_mem) * beta;

        // Rank-one update of the state, then read the output.
        let mut out = 0.0f32;
        for k in 0..kd {
            let kn = mixed[row + k_base + k] * k_inv;
            state[k] += kn * delta;
            let qn = mixed[row + q_base + k] * q_inv;
            out += state[k] * qn;
        }

        output[t * value_dim + vh * vd + dv] = out * params.scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gated_delta_prep() {
        // seq=2, heads=2; A_log = [0, ln(2)], dt_bias = [0, 0].
        let a = [0.0f32, 1.0, 2.0, -1.0];
        let b = [0.0f32, 2.0, -2.0, 0.0];
        let ab = [0.0f32, 2.0f32.ln(), 0.0, 0.0];
        let mut out = [0.0f32; 8];

        let params = RustGpuGatedDeltaPrepParams::new(2, 2);
        for i in 0..8 {
            gated_delta_prep(i, &params, &a, &b, &ab, &mut out);
        }

        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let softplus = |x: f32| (1.0 + x.exp()).ln();
        for t in 0..2 {
            for h in 0..2 {
                assert!((out[t * 4 + h] - sigmoid(b[t * 2 + h])).abs() < 1e-6);
                let g = -ab[h].exp() * softplus(a[t * 2 + h] + ab[2 + h]);
                assert!((out[t * 4 + 2 + h] - g).abs() < 1e-6);
                assert!(out[t * 4 + 2 + h] <= 0.0);
            }
        }
    }

    /// Straightforward host reference for the recurrent rule.
    fn reference_rule(
        mixed: &[f32],
        gb: &[f32],
        seq: usize,
        num_k: usize,
        num_v: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) -> Vec<f32> {
        let key_dim = num_k * kd;
        let value_dim = num_v * vd;
        let conv_dim = 2 * key_dim + value_dim;
        let group = num_v / num_k;
        let scale = 1.0 / (kd as f32).sqrt();

        let mut state = vec![0.0f32; num_v * kd * vd];
        let mut out = vec![0.0f32; seq * value_dim];

        for t in 0..seq {
            let row = t * conv_dim;
            for vh in 0..num_v {
                let kh = vh / group;
                let q_base = kh * kd;
                let k_base = key_dim + kh * kd;

                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for k in 0..kd {
                    let q = mixed[row + q_base + k];
                    let kk = mixed[row + k_base + k];
                    q_sq += q * q;
                    k_sq += kk * kk;
                }
                let q_inv = 1.0 / (q_sq + eps).sqrt();
                let k_inv = 1.0 / (k_sq + eps).sqrt();

                let gb_row = t * 2 * num_v;
                let beta = gb[gb_row + vh];
                let decay = gb[gb_row + num_v + vh].exp();

                for dv in 0..vd {
                    let s = (vh * kd) * vd + dv;
                    for k in 0..kd {
                        state[s + k * vd] *= decay;
                    }
                    let mut kv_mem = 0.0f32;
                    for k in 0..kd {
                        kv_mem += state[s + k * vd] * (mixed[row + k_base + k] * k_inv);
                    }
                    let delta = (mixed[row + 2 * key_dim + vh * vd + dv] - kv_mem) * beta;
                    let mut o = 0.0f32;
                    for k in 0..kd {
                        state[s + k * vd] += (mixed[row + k_base + k] * k_inv) * delta;
                        o += state[s + k * vd] * (mixed[row + q_base + k] * q_inv);
                    }
                    out[t * value_dim + vh * vd + dv] = o * scale;
                }
            }
        }
        out
    }

    #[test]
    fn test_gated_delta_rule_matches_reference() {
        let (seq, num_k, num_v, kd, vd) = (3usize, 1usize, 2usize, 2usize, 2usize);
        let key_dim = num_k * kd;
        let value_dim = num_v * vd;
        let conv_dim = 2 * key_dim + value_dim;

        // Deterministic, non-trivial data.
        let mixed: Vec<f32> = (0..seq * conv_dim)
            .map(|i| ((i as f32) * 0.37).sin() * 0.8)
            .collect();
        let gb: Vec<f32> = (0..seq * 2 * num_v)
            .map(|i| {
                if i % (2 * num_v) < num_v {
                    0.4 + 0.1 * i as f32 // beta in (0, 1)
                } else {
                    -0.2 - 0.05 * i as f32 // g <= 0
                }
            })
            .collect();

        let params = RustGpuGatedDeltaRuleParams::new(
            seq,
            num_k,
            num_v,
            kd,
            vd,
            1.0 / (kd as f32).sqrt(),
            1e-6,
        );
        let mut out = vec![0.0f32; seq * value_dim];
        for i in 0..value_dim {
            gated_delta_rule(i, &params, &mixed, &gb, &mut out);
        }

        let expected = reference_rule(&mixed, &gb, seq, num_k, num_v, kd, vd, 1e-6);
        for (i, (a, b)) in out.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "element {i}: {a} vs {b}");
        }
    }

    #[test]
    fn test_gated_delta_rule_decays_old_state() {
        // With a heavily negative g the state is wiped every step, so each
        // output depends mostly on the current token's value.
        let (seq, num_k, num_v, kd, vd) = (2usize, 1usize, 1usize, 1usize, 1usize);
        let conv_dim = 2 * num_k * kd + num_v * vd;
        let mixed = vec![1.0f32; seq * conv_dim];
        // beta = 1, g = -100 for both steps.
        let gb = vec![1.0f32, -100.0, 1.0, -100.0];

        let params = RustGpuGatedDeltaRuleParams::new(seq, num_k, num_v, kd, vd, 1.0, 0.0);
        let mut out = vec![0.0f32; seq * num_v * vd];
        for i in 0..num_v * vd {
            gated_delta_rule(i, &params, &mixed, &gb, &mut out);
        }

        // Each output equals the (unit) value times the unit query.
        for v in &out {
            assert!((v - 1.0).abs() < 1e-4, "got {out:?}");
        }
    }
}
