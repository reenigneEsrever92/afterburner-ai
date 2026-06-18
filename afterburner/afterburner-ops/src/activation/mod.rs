use afterburner_core::prelude::*;

#[derive(Debug, Clone)]
pub struct LeakyReLUParams {
    pub alpha: f32,
}

impl Default for LeakyReLUParams {
    fn default() -> Self {
        Self { alpha: 0.01 }
    }
}

pub trait LeakyReLUImpl<B: Backend, T: Clone, const D: usize> {
    fn leaky_relu(input: &Tensor<B, D, T>, params: LeakyReLUParams) -> Tensor<B, D, T>;
}

pub trait LeakyReLU<B: Backend, T: Clone, const D: usize> {
    fn leaky_relu(&self, alpha: f32) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + LeakyReLUImpl<B, T, D>, T: Clone, const D: usize> LeakyReLU<B, T, D>
    for Tensor<B, D, T>
{
    fn leaky_relu(&self, alpha: f32) -> AbResult<Tensor<B, D, T>> {
        Ok(B::leaky_relu(self, LeakyReLUParams { alpha }))
    }
}

pub trait SigmoidImpl<B: Backend, T: Clone, const D: usize> {
    fn sigmoid(input: &Tensor<B, D, T>) -> Tensor<B, D, T>;
}

pub trait Sigmoid<B: Backend, T: Clone, const D: usize> {
    fn sigmoid(&self) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + SigmoidImpl<B, T, D>, T: Clone, const D: usize> Sigmoid<B, T, D>
    for Tensor<B, D, T>
{
    fn sigmoid(&self) -> AbResult<Tensor<B, D, T>> {
        Ok(B::sigmoid(self))
    }
}

pub trait SiLUImpl<B: Backend, T: Clone, const D: usize> {
    fn silu(input: &Tensor<B, D, T>) -> Tensor<B, D, T>;
}

pub trait SiLU<B: Backend, T: Clone, const D: usize> {
    fn silu(&self) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + SiLUImpl<B, T, D>, T: Clone, const D: usize> SiLU<B, T, D> for Tensor<B, D, T> {
    fn silu(&self) -> AbResult<Tensor<B, D, T>> {
        Ok(B::silu(self))
    }
}
