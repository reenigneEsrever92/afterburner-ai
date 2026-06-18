use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;

use crate::Cpu;

impl<const D: usize> SoftmaxImpl<Cpu, f32, D> for Cpu {
    fn softmax(input: &Tensor<Cpu, D, f32>, params: SoftmaxParams) -> Tensor<Cpu, D, f32> {
        let shape = input.shape().as_slice();

        let axis = match params.axis {
            Some(a) => {
                if a < 0 {
                    (D as i32 + a) as usize
                } else {
                    a as usize
                }
            }
            None => D - 1,
        };

        let axis_len = shape[axis];

        // Row-major strides.
        let mut strides = [1usize; D];
        for i in (0..D - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        let total: usize = shape.iter().product();
        let input_data = input.to_vec();
        let mut output = vec![0.0f32; total];

        // Process each slice (over the `axis` dimension) exactly once: the first
        // element of a slice is the one whose axis coordinate is zero.
        for idx in 0..total {
            let mut coords = [0usize; D];
            let mut rem = idx;
            for d in 0..D {
                coords[d] = rem / strides[d];
                rem %= strides[d];
            }
            let slice_base = idx - coords[axis] * strides[axis];

            if idx == slice_base {
                let mut max_val = f32::NEG_INFINITY;
                for i in 0..axis_len {
                    let v = input_data[slice_base + i * strides[axis]];
                    if v > max_val {
                        max_val = v;
                    }
                }

                let mut sum = 0.0f32;
                for i in 0..axis_len {
                    sum += (input_data[slice_base + i * strides[axis]] - max_val).exp();
                }

                for i in 0..axis_len {
                    let e = slice_base + i * strides[axis];
                    output[e] = (input_data[e] - max_val).exp() / sum;
                }
            }
        }

        Cpu::new_tensor(*input.shape(), output)
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn test_softmax_rows_sum_to_one() {
        let input: Tensor<Cpu, 2, f32> =
            Cpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0]);

        let result = input.softmax(SoftmaxParams::default()).unwrap();

        let out = result.to_vec();
        let row0: f32 = out[0] + out[1] + out[2];
        let row1: f32 = out[3] + out[4] + out[5];
        assert!((row0 - 1.0).abs() < 1e-6);
        assert!((row1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_softmax_stable_for_large_inputs() {
        let input: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([3]), vec![1000.0, 1000.0, 1000.0]);

        let result = input.softmax(SoftmaxParams::default()).unwrap();

        let out = result.to_vec();
        for &v in &out {
            assert!(v.is_finite());
        }
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_softmax_invalid_axis() {
        let input: Tensor<Cpu, 2, f32> = Cpu::new_tensor(Shape([2, 3]), vec![0.0; 6]);

        assert!(input.softmax(5).is_err());
    }
}
