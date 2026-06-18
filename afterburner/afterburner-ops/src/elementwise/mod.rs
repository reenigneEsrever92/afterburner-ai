use afterburner_core::prelude::*;

pub trait AddImpl<B: Backend, T: Clone, const D: usize> {
    fn add(a: &Tensor<B, D, T>, b: &Tensor<B, D, T>) -> Tensor<B, D, T>;
}

pub trait Add<B: Backend, T: Clone, const D: usize> {
    fn add(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + AddImpl<B, T, D>, T: Clone, const D: usize> Add<B, T, D> for Tensor<B, D, T> {
    fn add(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>> {
        // Check that shapes are compatible for broadcasting or exact match
        if self.shape().as_slice() != other.shape().as_slice() {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::add(self, other))
    }
}

pub trait MulImpl<B: Backend, T: Clone, const D: usize> {
    fn mul(a: &Tensor<B, D, T>, b: &Tensor<B, D, T>) -> Tensor<B, D, T>;
}

pub trait Mul<B: Backend, T: Clone, const D: usize> {
    fn mul(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + MulImpl<B, T, D>, T: Clone, const D: usize> Mul<B, T, D> for Tensor<B, D, T> {
    fn mul(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>> {
        // Check that shapes are compatible for broadcasting or exact match
        if self.shape().as_slice() != other.shape().as_slice() {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::mul(self, other))
    }
}

pub trait SubImpl<B: Backend, T: Clone, const D: usize> {
    fn sub(a: &Tensor<B, D, T>, b: &Tensor<B, D, T>) -> Tensor<B, D, T>;
}

pub trait Sub<B: Backend, T: Clone, const D: usize> {
    fn sub(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + SubImpl<B, T, D>, T: Clone, const D: usize> Sub<B, T, D> for Tensor<B, D, T> {
    fn sub(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>> {
        // Check that shapes are compatible for broadcasting or exact match
        if self.shape().as_slice() != other.shape().as_slice() {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::sub(self, other))
    }
}

pub trait DivImpl<B: Backend, T: Clone, const D: usize> {
    fn div(a: &Tensor<B, D, T>, b: &Tensor<B, D, T>) -> Tensor<B, D, T>;
}

pub trait Div<B: Backend, T: Clone, const D: usize> {
    fn div(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>>;
}

impl<B: Backend + DivImpl<B, T, D>, T: Clone, const D: usize> Div<B, T, D> for Tensor<B, D, T> {
    fn div(&self, other: &Tensor<B, D, T>) -> AbResult<Tensor<B, D, T>> {
        // Check that shapes are compatible for broadcasting or exact match
        if self.shape().as_slice() != other.shape().as_slice() {
            return Err(Error::ShapeMissmatch);
        }
        Ok(B::div(self, other))
    }
}
