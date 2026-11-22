#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuCausalConv1dParams {
    pub seq: u32,
    pub channels: u32,
    pub kernel: u32,
    /// `1` applies SiLU to the convolution result (the Qwen3.5 Gated DeltaNet
    /// mixer); `0` returns the raw convolution.
    pub apply_silu: u32,
}

impl RustGpuCausalConv1dParams {
    pub fn new(seq: usize, channels: usize, kernel: usize, apply_silu: bool) -> Self {
        Self {
            seq: seq as u32,
            channels: channels as u32,
            kernel: kernel as u32,
            apply_silu: apply_silu as u32,
        }
    }
}

/// Depthwise, causal 1-D convolution over the sequence axis.
///
/// `input` is `[seq, channels]` (row-major), `weight` is `[channels, kernel]`,
/// and `output` is `[seq, channels]`. The kernel is "causal": output position
/// `t` only sees inputs at positions `t - (kernel - 1) ..= t`, i.e. the input is
/// left-padded with `kernel - 1` zeros (matching PyTorch
/// `F.conv1d(..., padding = kernel - 1, groups = channels)` truncated back to
/// `seq`). One thread handles one output element.
pub fn causal_conv1d(
    idx: usize,
    params: &RustGpuCausalConv1dParams,
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let channels = params.channels as usize;
    let kernel = params.kernel as usize;

    if seq == 0 || channels == 0 || kernel == 0 {
        return;
    }
    if idx >= seq * channels {
        return;
    }

    let t = idx / channels;
    let c = idx % channels;

    let mut acc = 0.0f32;
    for k in 0..kernel {
        // Input position after accounting for the `kernel - 1` left padding.
        // The first output (t = 0) is the last tap of the first window.
        // `i32` keeps the shader free of 64-bit integer arithmetic.
        let src = t as i32 + k as i32 - (kernel as i32 - 1);
        if src >= 0 && (src as usize) < seq {
            acc += input[src as usize * channels + c] * weight[c * kernel + k];
        }
    }

    output[idx] = if params.apply_silu != 0 {
        silu(acc)
    } else {
        acc
    };
}

#[inline]
fn silu(x: f32) -> f32 {
    let clamped = if x > 88.0 {
        88.0
    } else if x < -88.0 {
        -88.0
    } else {
        x
    };

    #[cfg(target_arch = "spirv")]
    {
        use spirv_std::num_traits::Float;
        x / (1.0 + Float::exp(-clamped))
    }
    #[cfg(not(target_arch = "spirv"))]
    {
        x / (1.0 + (-clamped).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: left-pad with `kernel - 1` zeros, then a depthwise convolution.
    fn reference(input: &[f32], channels: usize, seq: usize, w: &[f32], kernel: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * channels];
        for t in 0..seq {
            for c in 0..channels {
                let mut acc = 0.0f32;
                for k in 0..kernel {
                    let src = t as isize + k as isize - (kernel as isize - 1);
                    if src >= 0 && (src as usize) < seq {
                        acc += input[src as usize * channels + c] * w[c * kernel + k];
                    }
                }
                out[t * channels + c] = acc;
            }
        }
        out
    }

    #[test]
    fn test_causal_conv1d_matches_reference() {
        let (seq, channels, kernel) = (4usize, 2usize, 3usize);
        // Two channels: [1,2,3,4] and [10,20,30,40] over time.
        let input = vec![1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0];
        // Channel 0 kernel [1, 0, 2]; channel 1 kernel [0, 1, 0].
        let weight = vec![1.0f32, 0.0, 2.0, 0.0, 1.0, 0.0];

        let params = RustGpuCausalConv1dParams::new(seq, channels, kernel, false);
        let mut output = vec![0.0f32; seq * channels];
        for i in 0..seq * channels {
            causal_conv1d(i, &params, &input, &weight, &mut output);
        }

        let expected = reference(&input, channels, seq, &weight, kernel);
        assert_eq!(output, expected);
        // Spot check: t=0, channel 0 uses only the last tap of the window,
        // 2 * x[0] = 2.
        assert_eq!(output[0], 2.0);
        // t=2, channel 0 = 1*x[0] + 0*x[1] + 2*x[2] = 1 + 6 = 7.
        assert_eq!(output[2 * channels], 7.0);
    }

    #[test]
    fn test_causal_conv1d_does_not_look_ahead() {
        // Changing a future input must not change an earlier output.
        let (seq, channels, kernel) = (3usize, 1usize, 2usize);
        let weight = vec![1.0f32, 1.0];
        let mut a = vec![1.0f32, 2.0, 3.0];
        let b = vec![1.0f32, 2.0, 99.0];

        let params = RustGpuCausalConv1dParams::new(seq, channels, kernel, false);
        let run = |input: &[f32]| {
            let mut out = vec![0.0f32; seq * channels];
            for i in 0..seq * channels {
                causal_conv1d(i, &params, input, &weight, &mut out);
            }
            out
        };

        let out_a = run(&a);
        let out_b = run(&b);
        assert_eq!(out_a[0], out_b[0]);
        assert_eq!(out_a[1], out_b[1]);
        assert_ne!(out_a[2], out_b[2]);

        // Silu is applied on request.
        a[0] = 0.0;
        let params_silu = RustGpuCausalConv1dParams::new(seq, channels, kernel, true);
        let mut out = vec![0.0f32; seq * channels];
        for i in 0..seq * channels {
            causal_conv1d(i, &params_silu, &a, &weight, &mut out);
        }
        // out[0] is convolution 0 -> silu(0) = 0.
        assert_eq!(out[0], 0.0);
    }
}
