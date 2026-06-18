/// Errors that can occur when reading HuggingFace safetensors files.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An I/O error occurred while reading the file.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// The file is too small to contain the 8-byte header length.
    #[error("file too small for safetensors header length: got {0} bytes, need at least 8")]
    FileTooSmall(u64),

    /// The declared header length extends past the end of the file.
    #[error("header length {header_len} exceeds file size {file_len}")]
    HeaderTooLarge { header_len: u64, file_len: u64 },

    /// The header is not valid UTF-8.
    #[error("header is not valid UTF-8: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),

    /// The header is not valid JSON.
    #[error("failed to parse header JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// An unknown or unsupported dtype tag was encountered.
    #[error("unknown dtype tag: {0}")]
    UnknownDtype(String),

    /// A tensor was requested that does not exist in the file.
    #[error("tensor '{0}' not found")]
    TensorNotFound(String),

    /// A tensor's data offsets fall outside the file's data region.
    #[error("tensor '{name}' data range [{begin}..{end}] exceeds data length {data_len}")]
    OutOfBounds {
        name: String,
        begin: usize,
        end: usize,
        data_len: usize,
    },
}
