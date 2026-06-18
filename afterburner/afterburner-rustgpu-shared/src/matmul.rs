#![cfg_attr(target_arch = "spirv", no_std)]

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuMatMulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
}

/// Rank-2 matrix multiplication: `A [m, k] x B [k, n] -> C [m, n]`.
pub fn matmul(idx: usize, params: &RustGpuMatMulParams, a: &[f32], b: &[f32], output: &mut [f32]) {
    let m = params.m as usize;
    let k = params.k as usize;
    let n = params.n as usize;

    if idx >= m * n {
        return;
    }

    let row = idx / n;
    let col = idx % n;

    let mut sum = 0.0f32;
    for i in 0..k {
        sum += a[row * k + i] * b[i * n + col];
    }

    output[idx] = sum;
}

/// Read an IEEE 754 half-precision (f16) value stored as 2 little-endian bytes.
#[inline]
fn read_f16(b: &[u8], i: usize) -> f32 {
    let bits = (b[i * 2] as u16) | ((b[i * 2 + 1] as u16) << 8);
    crate::convert::f16_bits_to_f32(bits)
}

/// Read a bfloat16 (bf16) value stored as 2 little-endian bytes.
#[inline]
fn read_bf16(b: &[u8], i: usize) -> f32 {
    let bits = (b[i * 2] as u16) | ((b[i * 2 + 1] as u16) << 8);
    crate::convert::bf16_bits_to_f32(bits)
}

/// Mixed-precision rank-2 matmul: `A [m, k] (f32) x B [k, n] (f16) -> C [m, n] (f32)`.
///
/// `b` is half-precision stored as 2 bytes per element, converted to `f32` on the
/// fly for the multiply-accumulate. This halves the weight memory footprint while
/// keeping the activations and accumulator in `f32`.
pub fn matmul_f16(
    idx: usize,
    params: &RustGpuMatMulParams,
    a: &[f32],
    b: &[u8],
    output: &mut [f32],
) {
    let m = params.m as usize;
    let k = params.k as usize;
    let n = params.n as usize;

    if idx >= m * n {
        return;
    }

    let row = idx / n;
    let col = idx % n;

    let mut sum = 0.0f32;
    for i in 0..k {
        sum += a[row * k + i] * read_f16(b, i * n + col);
    }

    output[idx] = sum;
}

/// Mixed-precision rank-2 matmul: `A [m, k] (f32) x B [k, n] (bf16) -> C [m, n] (f32)`.
///
/// `b` is bfloat16 stored as 2 bytes per element, converted to `f32` on the fly
/// for the multiply-accumulate. Matches a bf16 checkpoint's native format exactly
/// (unlike f16, which needs a bf16→f32→f16 round-trip).
pub fn matmul_bf16(
    idx: usize,
    params: &RustGpuMatMulParams,
    a: &[f32],
    b: &[u8],
    output: &mut [f32],
) {
    let m = params.m as usize;
    let k = params.k as usize;
    let n = params.n as usize;

    if idx >= m * n {
        return;
    }

    let row = idx / n;
    let col = idx % n;

    let mut sum = 0.0f32;
    for i in 0..k {
        sum += a[row * k + i] * read_bf16(b, i * n + col);
    }

    output[idx] = sum;
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuBatchedMatMulParams {
    pub batch: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
}

/// Batched (rank-3) matrix multiplication over the leading batch dimension:
/// `A [batch, m, k] x B [batch, k, n] -> C [batch, m, n]`.
pub fn batched_matmul(
    idx: usize,
    params: &RustGpuBatchedMatMulParams,
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
) {
    let batch = params.batch as usize;
    let m = params.m as usize;
    let k = params.k as usize;
    let n = params.n as usize;

    if idx >= batch * m * n {
        return;
    }

    let per_batch = m * n;
    let b_idx = idx / per_batch;
    let rem = idx % per_batch;
    let row = rem / n;
    let col = rem % n;

    let a_base = b_idx * (m * k);
    let b_base = b_idx * (k * n);

    let mut sum = 0.0f32;
    for i in 0..k {
        sum += a[a_base + row * k + i] * b[b_base + i * n + col];
    }

    output[idx] = sum;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matmul() {
        // A [2, 3] x B [3, 2] -> C [2, 2]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // rows: [1,2,3], [4,5,6]
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // cols: [7,9,11], [8,10,12]
        let mut output = [0.0f32; 4];

        let params = RustGpuMatMulParams { m: 2, k: 3, n: 2 };

        for i in 0..output.len() {
            matmul(i, &params, &a, &b, &mut output);
        }

        // row 0: 1*7 + 2*9 + 3*11 = 58, 1*8 + 2*10 + 3*12 = 64
        // row 1: 4*7 + 5*9 + 6*11 = 139, 4*8 + 5*10 + 6*12 = 154
        assert_eq!(output, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_batched_matmul() {
        // batch = 2, each A [1, 2] x B [2, 1]
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let mut output = [0.0f32; 2];

        let params = RustGpuBatchedMatMulParams {
            batch: 2,
            m: 1,
            k: 2,
            n: 1,
        };

        for i in 0..output.len() {
            batched_matmul(i, &params, &a, &b, &mut output);
        }

        // batch 0: 1*5 + 2*6 = 17; batch 1: 3*7 + 4*8 = 53
        assert_eq!(output, [17.0, 53.0]);
    }

    #[test]
    fn test_matmul_f16() {
        // A [2, 2] (f32) x B [2, 1] (f16) -> C [2, 1].
        let a = [1.0f32, 2.0, 3.0, 4.0];
        // B = [[5], [6]] in f16 little-endian bytes.
        let b_f16 = [
            half::f16::from_f32(5.0).to_bits().to_le_bytes(),
            half::f16::from_f32(6.0).to_bits().to_le_bytes(),
        ]
        .concat();
        let mut output = [0.0f32; 2];

        let params = RustGpuMatMulParams { m: 2, k: 2, n: 1 };
        for i in 0..2 {
            matmul_f16(i, &params, &a, &b_f16, &mut output);
        }

        // row 0: 1*5 + 2*6 = 17; row 1: 3*5 + 4*6 = 39
        assert!((output[0] - 17.0).abs() < 1e-3);
        assert!((output[1] - 39.0).abs() < 1e-3);
    }

    #[test]
    fn test_matmul_bf16() {
        // A [2, 2] (f32) x B [2, 1] (bf16) -> C [2, 1].
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b_bf16 = [
            half::bf16::from_f32(5.0).to_bits().to_le_bytes(),
            half::bf16::from_f32(6.0).to_bits().to_le_bytes(),
        ]
        .concat();
        let mut output = [0.0f32; 2];

        let params = RustGpuMatMulParams { m: 2, k: 2, n: 1 };
        for i in 0..2 {
            matmul_bf16(i, &params, &a, &b_bf16, &mut output);
        }

        assert!((output[0] - 17.0).abs() < 1e-3);
        assert!((output[1] - 39.0).abs() < 1e-3);
    }
}
