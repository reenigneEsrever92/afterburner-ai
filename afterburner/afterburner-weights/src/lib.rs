//! # afterburner-weights
//!
//! A crate for reading Darknet `.weights` files.
//!
//! `.weights` files are binary files containing a 20-byte header
//! (3 × `i32` version fields + a `size_t` training images seen count)
//! followed by all model weights as raw little-endian `f32` values.
//!
//! Unlike `.pt` (PyTorch) files, `.weights` files do **not** contain
//! tensor names, shapes, or dtype metadata — the model architecture
//! must be known separately.
//!
//! ## Usage
//!
//! ```no_run
//! use afterburner_weights::WeightsFile;
//!
//! let wf = WeightsFile::open("yolov3.weights").unwrap();
//! println!("version: {}.{}.{}", wf.header().version.major,
//!          wf.header().version.minor, wf.header().version.revision);
//!
//! // Read all weights at once:
//! let all_weights: Vec<f32> = wf.read_all().unwrap();
//! println!("total f32 values: {}", all_weights.len());
//!
//! // Or iterate without allocating:
//! for (i, w) in wf.iter().enumerate().take(10) {
//!     println!("  weight[{i}] = {w}");
//! }
//! ```

mod error;
mod reader;

pub use error::Error;
pub use reader::{Header, Version, WeightsFile, WeightsIter};
