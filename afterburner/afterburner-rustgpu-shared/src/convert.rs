//! Bit-level conversions between `f32` and the half-precision float types.
//!
//! These functions are `no_std`/SPIR-V-compatible (they use only bit and
//! integer ops) and are shared by the host and the shader kernels so the
//! conversions match the `half` crate exactly.

/// Convert an `f32` to IEEE 754 half-precision (f16) bits, rounding to
/// nearest-even, matching `half::f16::from_f32`.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;

    // Infinity or NaN.
    if abs >= 0x7f80_0000 {
        if abs > 0x7f80_0000 {
            return 0x7e00; // canonical NaN
        }
        return sign | 0x7c00; // infinity
    }

    let mut exp = ((abs >> 23) as i32) - 127 + 15;
    let mant = abs & 0x7f_ffff;

    if exp >= 0x1f {
        // Overflow to infinity.
        return sign | 0x7c00;
    }

    if exp <= 0 {
        // Subnormal (or zero).
        if exp < -10 {
            return sign; // underflow to (signed) zero
        }
        let shift = (14 - exp) as u32;
        let m = (mant | 0x0080_0000) >> shift;
        let rem = (mant | 0x0080_0000) & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let rounded = if rem > half || (rem == half && (m & 1) == 1) {
            m + 1
        } else {
            m
        };
        return sign | (rounded as u16);
    }

    // Normal.
    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let half = 0x1000;
    let mut rounded = m;
    if rem > half || (rem == half && (m & 1) == 1) {
        rounded += 1;
        if rounded == 0x400 {
            // Mantissa carried into the exponent.
            rounded = 0;
            exp += 1;
            if exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }

    sign | ((exp as u16) << 10) | (rounded as u16)
}

/// Convert IEEE 754 half-precision (f16) bits to an `f32`, matching
/// `half::f16::to_f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let bits = bits as u32;
    let sign = (bits & 0x8000) << 16;
    let exp_field = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;

    let out = if exp_field == 0 {
        if mant == 0 {
            sign // zero
        } else {
            // Subnormal: normalize the mantissa.
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp_field == 0x1f {
        // Infinity or NaN.
        sign | (0xff << 23) | (mant << 13)
    } else {
        let e = exp_field + 127 - 15;
        sign | (e << 23) | (mant << 13)
    };

    f32::from_bits(out)
}

/// Convert an `f32` to bfloat16 bits, rounding to nearest-even, matching
/// `half::bf16::from_f32`.
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let x = value.to_bits();

    // NaN: keep the high mantissa bits and set the quiet bit.
    if x & 0x7fff_ffff > 0x7f80_0000 {
        return ((x >> 16) | 0x0040) as u16;
    }

    let round_bit = 0x0000_8000u32;
    if (x & round_bit) != 0 && (x & (3 * round_bit - 1)) != 0 {
        ((x >> 16) as u16).wrapping_add(1)
    } else {
        (x >> 16) as u16
    }
}

/// Convert bfloat16 bits to an `f32`, matching `half::bf16::to_f32`.
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f16_roundtrip(x: f32) {
        assert_eq!(
            f32_to_f16_bits(x),
            half::f16::from_f32(x).to_bits(),
            "f32_to_f16_bits({x:?})"
        );
        assert_eq!(
            f16_bits_to_f32(half::f16::from_f32(x).to_bits()),
            half::f16::from_f32(x).to_f32(),
            "f16_bits_to_f32 for {x:?}"
        );
    }

    fn assert_bf16_roundtrip(x: f32) {
        assert_eq!(
            f32_to_bf16_bits(x),
            half::bf16::from_f32(x).to_bits(),
            "f32_to_bf16_bits({x:?})"
        );
        assert_eq!(
            bf16_bits_to_f32(half::bf16::from_f32(x).to_bits()),
            half::bf16::from_f32(x).to_f32(),
            "bf16_bits_to_f32 for {x:?}"
        );
    }

    #[test]
    fn test_f16_conversion_matches_half() {
        for &x in &[
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            2.5,
            -2.5,
            0.5,
            65504.0, // f16 max
            0.1,
            1.0 / 3.0,
            3.14159,
            f32::MIN_POSITIVE,
            f32::MAX,
        ] {
            assert_f16_roundtrip(x);
        }
    }

    #[test]
    fn test_f16_subnormal() {
        // Smallest positive f16 subnormal is 2^-24.
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
        // Values below half of that round to zero.
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);
    }

    #[test]
    fn test_f16_overflow_and_inf_nan() {
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x7e00);
    }

    #[test]
    fn test_bf16_conversion_matches_half() {
        for &x in &[
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            2.5,
            -2.5,
            0.5,
            0.1,
            1.0 / 3.0,
            3.14159,
            1.0 + 1.0 / 256.0,
            f32::MIN_POSITIVE,
            f32::MAX,
        ] {
            assert_bf16_roundtrip(x);
        }
    }

    #[test]
    fn test_bf16_inf_nan() {
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16_bits(f32::NAN), 0x7fc0);
    }
}
