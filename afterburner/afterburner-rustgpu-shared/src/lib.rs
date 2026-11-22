#![cfg_attr(target_arch = "spirv", no_std)]
#![feature(generic_const_exprs)]

pub mod activation;
pub mod argmax;
pub mod attention;
pub mod attention_cached;
pub mod batch_norm;
pub mod channel_normalize;
pub mod conv1d;
pub mod conv2d;
pub mod convert;
pub mod elementwise;
pub mod gated_delta;
pub mod gather;
pub mod matmul;
pub mod max;
pub mod maxpool2d;
pub mod min;
pub mod normalize;
pub mod range_normalize;
pub mod reshape;
pub mod rms_norm;
pub mod rope;
pub mod softmax;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RustGpuShape<const D: usize>(pub [u32; D]);

impl<const D: usize> RustGpuShape<D> {
    pub fn as_slice(&self) -> &[u32; D] {
        &self.0
    }
}
