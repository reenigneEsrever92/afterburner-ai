use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu_shared::attention_cached::RustGpuAttentionCachedParams;

use crate::{run_with_backend, RustGpu};

impl AttentionCachedImpl<RustGpu, f32> for RustGpu {
    fn attention_cached(
        q: &Tensor<RustGpu, 3, f32>,
        k: &Tensor<RustGpu, 3, f32>,
        v: &Tensor<RustGpu, 3, f32>,
        params: AttentionCachedParams,
    ) -> Tensor<RustGpu, 3, f32> {
        run_with_backend(|backend| {
            let output = Tensor::create(*q.shape());
            backend.create_buffer(output.id, output.size()).unwrap();

            let q_shape = q.shape().as_slice();
            let k_shape = k.shape().as_slice();
            let (q_seq, num_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
            let kv_seq = k_shape[0];
            let num_kv_heads = k_shape[1];

            let shader_params = RustGpuAttentionCachedParams::new(
                q_seq,
                kv_seq,
                num_heads,
                num_kv_heads,
                head_dim,
                params.scale,
            );

            backend.run_shader_3(
                "attention_cached",
                q.id,
                k.id,
                v.id,
                output.id,
                shader_params,
            );

            output
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use afterburner_core::backend::Backend;

    #[test]
    fn test_attention_cached_decode_step() {
        init();
        // One new query over three cached keys: it sees all of them.
        let q: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([1, 1, 1]), vec![1.0]);
        let k: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([3, 1, 1]), vec![1.0, 1.0, 1.0]);
        let v: Tensor<RustGpu, 3, f32> =
            RustGpu::new_tensor(Shape([3, 1, 1]), vec![10.0, 20.0, 30.0]);

        let result = q.attention_cached(&k, &v, 1.0).unwrap();

        let out = result.to_vec();
        assert_eq!(out.len(), 1);
        assert!((out[0] - 20.0).abs() < 1e-4);
    }

    #[test]
    fn test_attention_cached_without_cache_matches_attention() {
        init();
        let q: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![1.0, 1.0]);
        let k: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![1.0, 1.0]);
        let v: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![100.0, 200.0]);

        let cached = q.attention_cached(&k, &v, 1.0).unwrap().to_vec();
        let plain = q.attention(&k, &v, 1.0).unwrap().to_vec();

        assert!((cached[0] - plain[0]).abs() < 1e-4);
        assert!((cached[1] - plain[1]).abs() < 1e-4);
    }

    #[test]
    fn test_attention_cached_rejects_longer_query() {
        init();
        let q: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([3, 1, 1]), vec![1.0; 3]);
        let k: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![1.0; 2]);
        let v: Tensor<RustGpu, 3, f32> = RustGpu::new_tensor(Shape([2, 1, 1]), vec![1.0; 2]);

        assert!(q.attention_cached(&k, &v, 1.0).is_err());
    }

    /// Deterministic values, so the comparison below is meaningful.
    fn patterned(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32) * 0.017 + seed).sin() * 0.5)
            .collect()
    }

    /// A prefill (`q_seq == kv_seq`) must match plain causal attention exactly,
    /// at the real model's head counts (GQA: 16 query heads, 8 KV heads).
    #[test]
    fn test_attention_cached_matches_attention_at_model_shapes() {
        init();
        let (seq, heads, kv_heads, dim) = (5usize, 16usize, 8usize, 128usize);
        let scale = 1.0 / (dim as f32).sqrt();

        let q = RustGpu::new_tensor(Shape([seq, heads, dim]), patterned(seq * heads * dim, 0.0));
        let k = RustGpu::new_tensor(
            Shape([seq, kv_heads, dim]),
            patterned(seq * kv_heads * dim, 1.0),
        );
        let v = RustGpu::new_tensor(
            Shape([seq, kv_heads, dim]),
            patterned(seq * kv_heads * dim, 2.0),
        );

        let cached = q.attention_cached(&k, &v, scale).unwrap().to_vec();
        let plain = q.attention(&k, &v, scale).unwrap().to_vec();

        assert_eq!(cached.len(), plain.len());
        for (i, (a, b)) in cached.iter().zip(plain.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "element {i}: {a} vs {b}");
        }
    }

    /// A decode step (one query over six cached keys) must match the last row of
    /// the equivalent full causal attention.
    #[test]
    fn test_attention_cached_decode_matches_last_row() {
        init();
        let (kv_seq, heads, kv_heads, dim) = (6usize, 16usize, 8usize, 128usize);
        let scale = 1.0 / (dim as f32).sqrt();

        let k = RustGpu::new_tensor(
            Shape([kv_seq, kv_heads, dim]),
            patterned(kv_seq * kv_heads * dim, 1.0),
        );
        let v = RustGpu::new_tensor(
            Shape([kv_seq, kv_heads, dim]),
            patterned(kv_seq * kv_heads * dim, 2.0),
        );

        // The single decode query is also the last row of the full query.
        let mut full_q = patterned(kv_seq * heads * dim, 0.0);
        let last_q = patterned(heads * dim, 3.0);
        let tail = (kv_seq - 1) * heads * dim;
        full_q[tail..].copy_from_slice(&last_q);

        let q_all = RustGpu::new_tensor(Shape([kv_seq, heads, dim]), full_q);
        let q_one = RustGpu::new_tensor(Shape([1, heads, dim]), last_q);

        let plain = q_all.attention(&k, &v, scale).unwrap().to_vec();
        let cached = q_one.attention_cached(&k, &v, scale).unwrap().to_vec();

        let plain_last = &plain[tail..];
        assert_eq!(cached.len(), plain_last.len());
        for (i, (a, b)) in cached.iter().zip(plain_last.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "element {i}: {a} vs {b}");
        }
    }
}
