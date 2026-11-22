use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;

use afterburner_rustgpu::{init, RustGpu};

/// Appending one token's `K`/`V` rows to a cache, the way the `qwen3` example
/// does it: the rank-3 tensors are viewed as rank-4 with a trailing 1 and
/// concatenated along the token axis.
#[test]
fn test_concat_append_one_row_at_cache_shapes() {
    init();
    let (len, heads, dim) = (5usize, 8usize, 128usize);

    let cached: Vec<f32> = (0..len * heads * dim).map(|i| i as f32).collect();
    let new: Vec<f32> = (0..heads * dim).map(|i| -(i as f32)).collect();

    let a: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([len, heads, dim]), cached);
    let b: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([1, heads, dim]), new);

    let a4 = a.reshape([len, heads, dim, 1]).unwrap();
    let b4 = b.reshape([1, heads, dim, 1]).unwrap();
    let joined = a4.concatenate(&b4, 0).unwrap();
    let out = joined.reshape([len + 1, heads, dim]).unwrap().to_vec();

    assert_eq!(out.len(), (len + 1) * heads * dim);
    assert!((out[0] - 0.0).abs() < 1e-6);
    assert!((out[(len * heads * dim) + 1] - (-1.0)).abs() < 1e-6);
}
