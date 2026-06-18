use half::{bf16, f16};

use afterburner_core::prelude::*;

use crate::Cpu;

/// Implement `ConvertImpl<Cpu, D, $from, $to>` by mapping each element through
/// the given closure. The CPU backend is the reference path other backends are
/// validated against.
macro_rules! impl_convert {
    ($from:ty => $to:ty, |$x:ident| $body:expr) => {
        impl<const D: usize> ConvertImpl<Cpu, D, $from, $to> for Cpu {
            fn convert(input: &Tensor<Cpu, D, $from>) -> Tensor<Cpu, D, $to> {
                let dst: Vec<$to> = input.to_vec().into_iter().map(|$x| $body).collect();
                Cpu::new_tensor(*input.shape(), dst)
            }
        }
    };
}

// f32 <-> f16
impl_convert!(f32 => f16, |x| f16::from_f32(x));
impl_convert!(f16 => f32, |x| x.to_f32());

// f32 <-> bf16
impl_convert!(f32 => bf16, |x| bf16::from_f32(x));
impl_convert!(bf16 => f32, |x| x.to_f32());

// f16 <-> bf16 (via f32)
impl_convert!(f16 => bf16, |x| bf16::from_f32(x.to_f32()));
impl_convert!(bf16 => f16, |x| f16::from_f32(x.to_f32()));

// integer <-> f32
impl_convert!(f32 => i8, |x| x as i8);
impl_convert!(i8 => f32, |x| x as f32);
impl_convert!(f32 => u8, |x| x as u8);
impl_convert!(u8 => f32, |x| x as f32);
impl_convert!(f32 => i32, |x| x as i32);
impl_convert!(i32 => f32, |x| x as f32);
impl_convert!(f32 => i64, |x| x as i64);
impl_convert!(i64 => f32, |x| x as f32);

#[cfg(test)]
mod test {
    use super::*;
    use afterburner_core::prelude::Convert;

    #[test]
    fn test_f32_f16_roundtrip_exact() {
        // These are all exactly representable in f16.
        let values = vec![1.0f32, 2.5, -0.5, 65504.0];
        let t: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([values.len()]), values.clone());

        let c: Tensor<Cpu, 1, f16> = t.convert();
        let back: Tensor<Cpu, 1, f32> = c.convert();

        assert_eq!(back.to_vec(), values);
    }

    #[test]
    fn test_f32_f16_roundtrip_precision() {
        // 0.1 is not exactly representable; the round-trip must match the
        // nearest f16 value (half-ulp rounding), not the original f32.
        let original = 0.1f32;
        let t: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([1]), vec![original]);

        let c: Tensor<Cpu, 1, f16> = t.convert();
        let back: Tensor<Cpu, 1, f32> = c.convert();

        assert_eq!(back.to_vec(), vec![f16::from_f32(original).to_f32()]);
        assert!((back.to_vec()[0] - original).abs() > 0.0);
    }

    #[test]
    fn test_f32_bf16_roundtrip_exact() {
        // These are exactly representable in bf16.
        let values = vec![1.0f32, 2.0, -1.0, 0.5];
        let t: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([values.len()]), values.clone());

        let c: Tensor<Cpu, 1, bf16> = t.convert();
        let back: Tensor<Cpu, 1, f32> = c.convert();

        assert_eq!(back.to_vec(), values);
    }

    #[test]
    fn test_f32_bf16_truncation() {
        // bf16 keeps only the top 16 bits of f32; a value whose low mantissa
        // bits are non-zero must truncate toward the nearest representable bf16.
        let original = 1.0f32 + 1.0 / 256.0; // 1.00390625
        let t: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([1]), vec![original]);

        let c: Tensor<Cpu, 1, bf16> = t.convert();
        let back: Tensor<Cpu, 1, f32> = c.convert();

        assert_eq!(back.to_vec(), vec![bf16::from_f32(original).to_f32()]);
        assert_eq!(back.to_vec()[0], 1.0f32); // low mantissa bits dropped
    }

    #[test]
    fn test_f16_bf16_roundtrip() {
        let a = f16::from_f32(1.0);
        let b = f16::from_f32(2.5);
        let t: Tensor<Cpu, 1, f16> = Cpu::new_tensor(Shape([2]), vec![a, b]);

        let c: Tensor<Cpu, 1, bf16> = t.convert();
        let back: Tensor<Cpu, 1, f16> = c.convert();

        assert_eq!(back.to_vec(), vec![a, b]);
    }

    #[test]
    fn test_integer_roundtrips() {
        let values = vec![1.0f32, 2.0, -3.0, 127.0];

        let f: Tensor<Cpu, 1, f32> = Cpu::new_tensor(Shape([values.len()]), values.clone());
        let i: Tensor<Cpu, 1, i32> = f.convert();
        let back: Tensor<Cpu, 1, f32> = i.convert();
        assert_eq!(back.to_vec(), values);

        let u: Tensor<Cpu, 1, u8> = f.convert();
        let back: Tensor<Cpu, 1, f32> = u.convert();
        // 127.0 -> 127, -3.0 -> 0 via `as u8` truncation toward zero.
        assert_eq!(back.to_vec(), vec![1.0, 2.0, 0.0, 127.0]);
    }
}
