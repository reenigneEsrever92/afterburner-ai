//! # afterburner-pytorch
//!
//! A crate for reading PyTorch `.pt` files and extracting model weights.
//!
//! `.pt` files are ZIP archives containing serialized Python objects
//! (via a pickle-like protocol) and raw tensor data stored in separate
//! files within the archive.
//!
//! ## Usage
//!
//! ```no_run
//! use afterburner_pytorch::PtFile;
//!
//! let pt = PtFile::open("model.pt").unwrap();
//! println!("Archive version: {}", pt.version());
//!
//! for name in pt.tensor_names() {
//!     let info = pt.tensor_info(name).unwrap();
//!     println!("{}: dtype={:?}, shape={:?}", name, info.dtype, info.shape);
//!     // Read raw bytes:
//!     let raw: Vec<u8> = pt.read_tensor_raw(name).unwrap();
//!     // Or as f32 (if the tensor is Float32):
//!     if info.dtype == afterburner_pytorch::Dtype::Float32 {
//!         let data: Vec<f32> = pt.read_tensor_f32(name).unwrap();
//!         println!("  first few values: {:?}", &data[..data.len().min(5)]);
//!     }
//! }
//! ```

mod error;
mod pt_reader;

pub use error::Error;
pub use pt_reader::{Dtype, PtFile, TensorInfo, WeightDict};
