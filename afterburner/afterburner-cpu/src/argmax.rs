use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;

use crate::Cpu;

impl<const D: usize> ArgMaxImpl<Cpu, f32, D> for Cpu {
    fn argmax(input: &Tensor<Cpu, D, f32>, params: ArgMaxParams) -> Tensor<Cpu, D, i32> {
        let shape = input.shape().as_slice();
        let input_data = input.to_vec();

        // Compute the output shape: the reduced dim collapses to 1.
        let mut output_size = [0usize; D];
        if let Some(dim) = params.dim {
            let dim = if dim < 0 { D as i32 + dim } else { dim } as usize;
            for (i, &s) in shape.iter().enumerate() {
                output_size[i] = if i == dim { 1 } else { s };
            }
        } else {
            for i in 0..D {
                output_size[i] = 1;
            }
        }

        let output_len: usize = output_size.iter().product();
        let mut result = vec![0i32; output_len];

        // Global argmax: flatten and locate the single maximum.
        if params.dim.is_none() {
            let mut max_idx = 0usize;
            let mut max_val = f32::NEG_INFINITY;
            for (i, &v) in input_data.iter().enumerate() {
                if v > max_val {
                    max_val = v;
                    max_idx = i;
                }
            }
            result[0] = max_idx as i32;
        } else {
            let dim = if params.dim.unwrap() < 0 {
                (D as i32 + params.dim.unwrap()) as usize
            } else {
                params.dim.unwrap() as usize
            };

            let mut input_strides = [1usize; D];
            let mut output_strides = [1usize; D];
            for i in (0..D - 1).rev() {
                input_strides[i] = input_strides[i + 1] * shape[i + 1];
            }
            for i in (0..D - 1).rev() {
                output_strides[i] = output_strides[i + 1] * output_size[i + 1];
            }

            for out_idx in 0..output_len {
                let mut coords = [0usize; D];
                let mut rem = out_idx;
                for d in 0..D {
                    coords[d] = rem / output_strides[d];
                    rem %= output_strides[d];
                }

                let mut max_idx = 0usize;
                let mut max_val = f32::NEG_INFINITY;
                for i in 0..shape[dim] {
                    let mut in_coords = coords;
                    in_coords[dim] = i;

                    let mut in_idx = 0usize;
                    for j in 0..D {
                        in_idx += in_coords[j] * input_strides[j];
                    }

                    let v = input_data[in_idx];
                    if v > max_val {
                        max_val = v;
                        max_idx = i;
                    }
                }

                result[out_idx] = max_idx as i32;
            }
        }

        Cpu::new_tensor(Shape(output_size), result)
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn test_argmax_along_axis() {
        let input: Tensor<Cpu, 2, f32> =
            Cpu::new_tensor(Shape([2, 3]), vec![1.0, 2.0, 3.0, 4.0, 0.0, 6.0]);

        let result = input.argmax(1i32).unwrap();

        assert_eq!(result.shape(), &Shape([2, 1]));
        assert_eq!(result.to_vec(), vec![2, 2]);
    }

    #[test]
    fn test_argmax_global() {
        let input: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([4]), vec![3.0, 1.0, 4.0, 2.0]);

        let result = input.argmax_global().unwrap();

        assert_eq!(result.to_vec(), vec![2]);
    }

    #[test]
    fn test_argmax_invalid_dimension() {
        let input: Tensor<Cpu, 2, f32> = Cpu::new_tensor(Shape([2, 3]), vec![0.0; 6]);

        assert!(input.argmax(5i32).is_err());
    }
}
