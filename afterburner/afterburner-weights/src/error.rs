/// Errors that can occur when reading Darknet `.weights` files.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An I/O error occurred while reading the file.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// The file is too small to contain a valid header (20 bytes expected).
    #[error("file too small for weights header: got {0} bytes, need at least 20")]
    FileTooSmall(u64),

    /// The file does not contain the expected amount of weight data
    /// relative to the declared header + expected size.
    #[error(
        "unexpected end of file: expected {expected} bytes of weights but only {actual} available"
    )]
    UnexpectedEof { expected: u64, actual: u64 },
}
