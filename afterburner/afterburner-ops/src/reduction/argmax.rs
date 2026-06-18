use afterburner_core::prelude::*;

#[derive(Debug, Clone)]
pub struct ArgMaxParams {
    pub dim: Option<i32>, // The dimension to reduce over (None for global argmax)
    pub keep_dims: bool,  // Whether to keep the reduced dimensions
}

impl Default for ArgMaxParams {
    fn default() -> Self {
        Self {
            dim: None,
            keep_dims: false,
        }
    }
}

impl From<i32> for ArgMaxParams {
    fn from(dim: i32) -> Self {
        Self {
            dim: Some(dim),
            keep_dims: false,
        }
    }
}

impl From<(i32, bool)> for ArgMaxParams {
    fn from((dim, keep_dims): (i32, bool)) -> Self {
        Self {
            dim: Some(dim),
            keep_dims,
        }
    }
}

impl From<Option<i32>> for ArgMaxParams {
    fn from(dim: Option<i32>) -> Self {
        Self {
            dim,
            keep_dims: false,
        }
    }
}

/// Backend-specific implementation trait for argmax.
///
/// Returns the index of the maximum value along `params.dim` as an `i32`
/// element type (matching the existing axis/dim convention and keeping the
/// output 4 bytes wide, byte-identical to `f32`/`u32`).
pub trait ArgMaxImpl<B: Backend, T: Clone + PartialOrd, const D: usize> {
    fn argmax(input: &Tensor<B, D, T>, params: ArgMaxParams) -> Tensor<B, D, i32>;
}

/// User-facing convenience trait for argmax.
pub trait ArgMax<B: Backend, T: Clone + PartialOrd, const D: usize> {
    /// Return the index of the maximum value along `params.dim`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimension`] if the requested dimension is out of
    /// range.
    fn argmax(&self, params: impl Into<ArgMaxParams>) -> AbResult<Tensor<B, D, i32>>;

    /// Convenience method for global argmax.
    fn argmax_global(&self) -> AbResult<Tensor<B, D, i32>> {
        self.argmax(ArgMaxParams {
            dim: None,
            keep_dims: false,
        })
    }
}

impl<B: Backend + ArgMaxImpl<B, T, D>, T: Clone + PartialOrd, const D: usize> ArgMax<B, T, D>
    for Tensor<B, D, T>
{
    fn argmax(&self, params: impl Into<ArgMaxParams>) -> AbResult<Tensor<B, D, i32>> {
        let params = params.into();

        // Validate dimension parameter if specified
        if let Some(dim) = params.dim {
            let normalized_dim = if dim < 0 {
                (D as i32 + dim) as usize
            } else {
                dim as usize
            };

            if normalized_dim >= D {
                return Err(Error::InvalidDimension);
            }
        }

        Ok(B::argmax(self, params))
    }
}
