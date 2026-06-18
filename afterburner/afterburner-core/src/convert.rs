use crate::{backend::Backend, tensor::Tensor};

pub trait ConvertImpl<B: Backend, const D: usize, T: Clone, R: Clone> {
    fn convert(input: &Tensor<B, D, T>) -> Tensor<B, D, R>;
}

/// Convert a tensor between element types.
///
/// The source and target types are compile-time parameters, so an unsupported
/// conversion simply has no `ConvertImpl` implementation and fails to compile.
///
/// ```ignore
/// use afterburner_core::prelude::*;
/// use half::f16;
///
/// # fn example<B: Backend>() {
/// let a: Tensor<B, 1, f32> = Tensor::create([4]);
/// let h: Tensor<B, 1, f16> = a.convert();   // f32 -> f16
/// let back: Tensor<B, 1, f32> = h.convert(); // f16 -> f32
/// # }
/// ```
pub trait Convert<B: Backend, const D: usize, T: Clone, R: Clone> {
    fn convert(&self) -> Tensor<B, D, R>;
}

impl<B: Backend + ConvertImpl<B, D, T, R>, const D: usize, T: Clone, R: Clone> Convert<B, D, T, R>
    for Tensor<B, D, T>
{
    fn convert(&self) -> Tensor<B, D, R> {
        B::convert(self)
    }
}
