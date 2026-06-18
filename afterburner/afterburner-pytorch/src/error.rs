/// Errors that can occur when reading PyTorch files.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file could not be opened as a ZIP archive (PyTorch .pt files are ZIP files).
    #[error("failed to open as zip: {0}")]
    Zip(#[from] zip::result::ZipError),

    /// An I/O error occurred while reading the file.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// The file is not a valid PyTorch archive. Missing `archive/data.pkl`.
    #[error("not a valid pytorch archive: missing archive/data.pkl")]
    InvalidArchive,

    /// The file does not contain a version indicator (`archive/version`).
    #[error("not a valid pytorch archive: missing archive/version")]
    MissingVersion,

    /// The serialized data could not be parsed.
    #[error("failed to parse serialized data: {0}")]
    Parse(String),
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error::Parse(s)
    }
}
