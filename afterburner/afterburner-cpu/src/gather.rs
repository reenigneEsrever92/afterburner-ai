use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use half::{bf16, f16};

use crate::Cpu;

/// Embedding lookup on the CPU: `out[i, c] = weight[indices[i], c]`.
///
/// A gather is a pure row copy, so each output row `i` is a copy of
/// `weight[indices[i]]`, in input order; repeated ids produce repeated rows.
impl GatherImpl<Cpu, f32> for Cpu {
    fn gather(weight: &Tensor<Cpu, 2, f32>, indices: &Tensor<Cpu, 1, i32>) -> Tensor<Cpu, 2, f32> {
        let hidden = weight.shape().as_slice()[1];
        let weight = weight.to_vec();
        let indices = indices.to_vec();

        let mut output = Vec::with_capacity(indices.len() * hidden);
        for &token in &indices {
            let base = token as usize * hidden;
            output.extend_from_slice(&weight[base..base + hidden]);
        }

        Cpu::new_tensor(Shape([indices.len(), hidden]), output)
    }
}

/// Copy the selected rows, widening each half-precision value to `f32`.
fn gather_widened<T: Copy>(
    weight: &[T],
    indices: &[i32],
    hidden: usize,
    to_f32: impl Fn(T) -> f32,
) -> Vec<f32> {
    let mut output = Vec::with_capacity(indices.len() * hidden);
    for &token in indices {
        let base = token as usize * hidden;
        for col in 0..hidden {
            output.push(to_f32(weight[base + col]));
        }
    }
    output
}

impl GatherF16Impl<Cpu> for Cpu {
    fn gather_f16(
        weight: &Tensor<Cpu, 2, f16>,
        indices: &Tensor<Cpu, 1, i32>,
    ) -> Tensor<Cpu, 2, f32> {
        let hidden = weight.shape().as_slice()[1];
        let indices = indices.to_vec();
        let output = gather_widened(&weight.to_vec(), &indices, hidden, |v| v.to_f32());

        Cpu::new_tensor(Shape([indices.len(), hidden]), output)
    }
}

impl GatherBF16Impl<Cpu> for Cpu {
    fn gather_bf16(
        weight: &Tensor<Cpu, 2, bf16>,
        indices: &Tensor<Cpu, 1, i32>,
    ) -> Tensor<Cpu, 2, f32> {
        let hidden = weight.shape().as_slice()[1];
        let indices = indices.to_vec();
        let output = gather_widened(&weight.to_vec(), &indices, hidden, |v| v.to_f32());

        Cpu::new_tensor(Shape([indices.len(), hidden]), output)
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use half::{bf16, f16};

    #[test]
    fn test_gather_copies_rows_by_id() {
        // The worked example from the `Gather::gather` documentation.
        let weight: Tensor<Cpu, 2, f32> =
            Cpu::new_tensor(Shape([3, 2]), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let indices: Tensor<Cpu, 1, i32> = Cpu::new_tensor(Shape([3]), vec![2, 0, 1]);

        let output = weight.gather(&indices).unwrap();

        assert_eq!(output.shape(), &Shape([3, 2]));
        assert_eq!(output.to_vec(), vec![4.0, 5.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_gather_repeated_ids_repeat_rows() {
        let weight: Tensor<Cpu, 2, f32> = Cpu::new_tensor(Shape([2, 2]), vec![1.0, 2.0, 3.0, 4.0]);
        let indices: Tensor<Cpu, 1, i32> = Cpu::new_tensor(Shape([3]), vec![1, 1, 0]);

        let output = weight.gather(&indices).unwrap();

        assert_eq!(output.shape(), &Shape([3, 2]));
        assert_eq!(output.to_vec(), vec![3.0, 4.0, 3.0, 4.0, 1.0, 2.0]);
    }

    #[test]
    fn test_gather_f16_widens_to_f32() {
        let weight: Tensor<Cpu, 2, f16> = Cpu::new_tensor(
            Shape([2, 2]),
            vec![
                f16::from_f32(1.5),
                f16::from_f32(2.5),
                f16::from_f32(3.5),
                f16::from_f32(4.5),
            ],
        );
        let indices: Tensor<Cpu, 1, i32> = Cpu::new_tensor(Shape([2]), vec![1, 0]);

        let output = weight.gather_f16(&indices).unwrap();

        assert_eq!(output.shape(), &Shape([2, 2]));
        assert_eq!(output.to_vec(), vec![3.5, 4.5, 1.5, 2.5]);
    }

    #[test]
    fn test_gather_bf16_widens_to_f32() {
        let weight: Tensor<Cpu, 2, bf16> = Cpu::new_tensor(
            Shape([2, 2]),
            vec![
                bf16::from_f32(1.5),
                bf16::from_f32(2.5),
                bf16::from_f32(3.5),
                bf16::from_f32(4.5),
            ],
        );
        let indices: Tensor<Cpu, 1, i32> = Cpu::new_tensor(Shape([2]), vec![1, 0]);

        let output = weight.gather_bf16(&indices).unwrap();

        assert_eq!(output.shape(), &Shape([2, 2]));
        assert_eq!(output.to_vec(), vec![3.5, 4.5, 1.5, 2.5]);
    }
}
