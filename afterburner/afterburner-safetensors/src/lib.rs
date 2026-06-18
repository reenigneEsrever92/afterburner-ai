//! # afterburner-safetensors
//!
//! A crate for reading HuggingFace [safetensors](https://huggingface.co/docs/safetensors)
//! files and extracting model weights.
//!
//! Safetensors files store raw tensor data prefixed by an 8-byte little-endian
//! header length and a UTF-8 JSON header that maps each tensor name to its
//! dtype, shape, and byte offsets. Unlike `.pt` (PyTorch) files, safetensors
//! never executes code, so they are safe to load from untrusted sources.
//!
//! ## Usage
//!
//! ```no_run
//! use afterburner_safetensors::SafetensorsFile;
//!
//! let sf = SafetensorsFile::open("model.safetensors").unwrap();
//! for name in sf.tensor_names() {
//!     let info = sf.tensor_info(name).unwrap();
//!     println!("{}: dtype={:?}, shape={:?}", name, info.dtype, info.shape);
//!     let data: Vec<f32> = sf.read_tensor_f32(name).unwrap();
//!     println!("  first few values: {:?}", &data[..data.len().min(5)]);
//! }
//! ```

mod error;
mod reader;

pub use error::Error;
pub use reader::{Dtype, SafetensorsFile, TensorInfo};
