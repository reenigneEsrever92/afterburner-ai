use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;

use crate::Cpu;

impl MatMulImpl<Cpu, f32> for Cpu {
    fn matmul(a: &Tensor<Cpu, 2, f32>, b: &Tensor<Cpu, 2, f32>) -> Tensor<Cpu, 2, f32> {
        let m = a.shape().as_slice()[0];
        let k = a.shape().as_slice()[1];
        let n = b.shape().as_slice()[1];

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let mut result = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a_data[i * k + p] * b_data[p * n + j];
                }
                result[i * n + j] = sum;
            }
        }

        Cpu::new_tensor(Shape([m, n]), result)
    }
}

impl BatchedMatMulImpl<Cpu, f32> for Cpu {
    fn batched_matmul(a: &Tensor<Cpu, 3, f32>, b: &Tensor<Cpu, 3, f32>) -> Tensor<Cpu, 3, f32> {
        let batch = a.shape().as_slice()[0];
        let m = a.shape().as_slice()[1];
        let k = a.shape().as_slice()[2];
        let n = b.shape().as_slice()[2];

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let mut result = vec![0.0f32; batch * m * n];
        for b_idx in 0..batch {
            let a_base = b_idx * m * k;
            let b_base = b_idx * k * n;
            let c_base = b_idx * m * n;
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        sum += a_data[a_base + i * k + p] * b_data[b_base + p * n + j];
                    }
                    result[c_base + i * n + j] = sum;
                }
            }
        }

        Cpu::new_tensor(Shape([batch, m, n]), result)
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn test_matmul_known_product() {
        let a: Tensor<Cpu, 2, f32> =
            Cpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b: Tensor<Cpu, 2, f32> =
            Cpu::new_tensor(Shape([3, 2]), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);

        let result = a.matmul(&b).unwrap();

        assert_eq!(result.shape(), &Shape([2, 2]));
        assert_eq!(result.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_matmul_inner_dim_mismatch() {
        let a: Tensor<Cpu, 2, f32> = Cpu::new_tensor(Shape([2, 3]), vec![0.0; 6]);
        let b: Tensor<Cpu, 2, f32> = Cpu::new_tensor(Shape([2, 2]), vec![0.0; 4]);

        assert!(a.matmul(&b).is_err());
    }

    #[test]
    fn test_batched_matmul() {
        let a: Tensor<Cpu, 3, f32> = Cpu::new_tensor(Shape([2, 1, 2]), vec![1.0, 2.0, 3.0, 4.0]);
        let b: Tensor<Cpu, 3, f32> = Cpu::new_tensor(Shape([2, 2, 1]), vec![5.0, 6.0, 7.0, 8.0]);

        let result = a.batched_matmul(&b).unwrap();

        assert_eq!(result.shape(), &Shape([2, 1, 1]));
        assert_eq!(result.to_vec(), vec![17.0, 53.0]);
    }
}
