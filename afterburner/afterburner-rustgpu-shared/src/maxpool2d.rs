use crate::RustGpuShape;

/// Push-constant parameters for the maxpool2d GPU shader.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RustGpuMaxPool2DParams {
    pub dimensions: RustGpuShape<4>,
    pub kernel: RustGpuShape<2>,
    pub stride: RustGpuShape<2>,
    pub padding: RustGpuShape<2>,
}

/// Pure computation function for maxpool2d on a 4D tensor (NCHW layout).
/// Each GPU thread computes one output element.
pub fn maxpool2d(id: usize, params: &RustGpuMaxPool2DParams, input: &[f32], output: &mut [f32]) {
    let in_batch = params.dimensions.as_slice()[0] as usize;
    let in_ch = params.dimensions.as_slice()[1] as usize;
    let in_h = params.dimensions.as_slice()[2] as usize;
    let in_w = params.dimensions.as_slice()[3] as usize;

    let kh = params.kernel.as_slice()[0] as usize;
    let kw = params.kernel.as_slice()[1] as usize;
    let sh = params.stride.as_slice()[0] as usize;
    let sw = params.stride.as_slice()[1] as usize;
    let ph = params.padding.as_slice()[0] as usize;
    let pw = params.padding.as_slice()[1] as usize;

    if sh == 0 || sw == 0 {
        return;
    }

    // Darknet-style single-sided padding: out = (in + pad - kernel) / stride + 1
    let out_h = (in_h + ph - kh) / sh + 1;
    let out_w = (in_w + pw - kw) / sw + 1;

    let in_spatial = in_h * in_w;
    let in_ch_stride = in_spatial;
    let in_b_stride = in_ch * in_ch_stride;

    let out_spatial = out_h * out_w;
    let out_ch_stride = out_spatial;
    let out_b_stride = in_ch * out_ch_stride;

    // Decode linear output id → (b, c, y, x)
    let ob = id / out_b_stride;
    let oc = (id % out_b_stride) / out_ch_stride;
    let oy = ((id % out_b_stride) % out_ch_stride) / out_w;
    let ox = ((id % out_b_stride) % out_ch_stride) % out_w;

    if ob >= in_batch || oc >= in_ch || oy >= out_h || ox >= out_w {
        return;
    }

    let mut max_val = f32::NEG_INFINITY;

    for ky in 0..kh {
        for kx in 0..kw {
            let iy = oy * sh + ky;
            let ix = ox * sw + kx;

            if iy < in_h && ix < in_w {
                let input_idx = ob * in_b_stride + oc * in_ch_stride + iy * in_w + ix;
                max_val = max_val.max(input[input_idx]);
            }
        }
    }

    output[id] = max_val;
}
