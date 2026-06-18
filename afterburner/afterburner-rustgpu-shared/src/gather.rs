#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuGatherParams {
    pub seq: u32,
    pub hidden: u32,
}

impl RustGpuGatherParams {
    pub fn new(seq: usize, hidden: usize) -> Self {
        Self {
            seq: seq as u32,
            hidden: hidden as u32,
        }
    }
}

/// Embedding lookup: `output[i, c] = weight[indices[i], c]`.
///
/// `weight` is `[vocab, hidden]` (row-major `f32`), `indices` is `[seq]` of
/// `i32` token ids, and `output` is `[seq, hidden]`.
pub fn gather(
    idx: usize,
    params: &RustGpuGatherParams,
    weight: &[f32],
    indices: &[i32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let hidden = params.hidden as usize;
    let total = seq * hidden;
    if idx >= total || hidden == 0 {
        return;
    }

    let row = idx / hidden;
    let col = idx % hidden;
    let token = indices[row] as usize;
    output[idx] = weight[token * hidden + col];
}

/// Embedding lookup with half-precision (f16) weights: `output[i, c] =
/// weight[indices[i], c]` where `weight` is stored as 2 bytes per element.
pub fn gather_f16(
    idx: usize,
    params: &RustGpuGatherParams,
    weight: &[u8],
    indices: &[i32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let hidden = params.hidden as usize;
    let total = seq * hidden;
    if idx >= total || hidden == 0 {
        return;
    }

    let row = idx / hidden;
    let col = idx % hidden;
    let token = indices[row] as usize;
    let elem = token * hidden + col;
    let bits = (weight[elem * 2] as u16) | ((weight[elem * 2 + 1] as u16) << 8);
    output[idx] = crate::convert::f16_bits_to_f32(bits);
}

/// Embedding lookup with bfloat16 (bf16) weights: `output[i, c] =
/// weight[indices[i], c]` where `weight` is stored as 2 bytes per element.
pub fn gather_bf16(
    idx: usize,
    params: &RustGpuGatherParams,
    weight: &[u8],
    indices: &[i32],
    output: &mut [f32],
) {
    let seq = params.seq as usize;
    let hidden = params.hidden as usize;
    let total = seq * hidden;
    if idx >= total || hidden == 0 {
        return;
    }

    let row = idx / hidden;
    let col = idx % hidden;
    let token = indices[row] as usize;
    let elem = token * hidden + col;
    let bits = (weight[elem * 2] as u16) | ((weight[elem * 2 + 1] as u16) << 8);
    output[idx] = crate::convert::bf16_bits_to_f32(bits);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gather_embeddings() {
        // weight [3 vocab, 2 hidden]
        let weight = [
            0.0f32, 1.0, // token 0
            2.0, 3.0, // token 1
            4.0, 5.0, // token 2
        ];
        let indices = [2i32, 0, 1];
        let mut output = [0.0f32; 6];

        let params = RustGpuGatherParams::new(3, 2);
        for i in 0..6 {
            gather(i, &params, &weight, &indices, &mut output);
        }

        assert_eq!(output, [4.0, 5.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_gather_single_row() {
        let weight = [10.0f32, 20.0, 30.0]; // vocab=1, hidden=3
        let indices = [0i32];
        let mut output = [0.0f32; 3];

        let params = RustGpuGatherParams::new(1, 3);
        for i in 0..3 {
            gather(i, &params, &weight, &indices, &mut output);
        }

        assert_eq!(output, [10.0, 20.0, 30.0]);
    }

    #[test]
    fn test_gather_f16() {
        // weight [2 vocab, 2 hidden] in f16: [[1, 2], [3, 4]]
        let weight = [1.0f32, 2.0, 3.0, 4.0];
        let bytes: Vec<u8> = weight
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
            .collect();
        let indices = [1i32, 0];
        let mut output = [0.0f32; 4];

        let params = RustGpuGatherParams::new(2, 2);
        for i in 0..4 {
            gather_f16(i, &params, &bytes, &indices, &mut output);
        }

        // token 1 -> [3, 4]; token 0 -> [1, 2]
        assert!((output[0] - 3.0).abs() < 1e-3);
        assert!((output[1] - 4.0).abs() < 1e-3);
        assert!((output[2] - 1.0).abs() < 1e-3);
        assert!((output[3] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_gather_bf16() {
        // weight [2 vocab, 2 hidden] in bf16: [[1, 2], [3, 4]]
        let weight = [1.0f32, 2.0, 3.0, 4.0];
        let bytes: Vec<u8> = weight
            .iter()
            .flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes())
            .collect();
        let indices = [1i32, 0];
        let mut output = [0.0f32; 4];

        let params = RustGpuGatherParams::new(2, 2);
        for i in 0..4 {
            gather_bf16(i, &params, &bytes, &indices, &mut output);
        }

        assert!((output[0] - 3.0).abs() < 1e-3);
        assert!((output[1] - 4.0).abs() < 1e-3);
        assert!((output[2] - 1.0).abs() < 1e-3);
        assert!((output[3] - 2.0).abs() < 1e-3);
    }
}
