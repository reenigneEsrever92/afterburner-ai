use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use tracing::debug;

use crate::error::Error;

/// Version information from a `.weights` file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Version {
    pub major: i32,
    pub minor: i32,
    pub revision: i32,
}

/// Number of training images the model has seen (from the header).
pub type ImagesSeen = usize;

/// Parsed header of a Darknet `.weights` file.
///
/// The header consists of 3 little-endian `i32` values (`major`, `minor`,
/// `revision`) followed by a little-endian `size_t` `seen` count (8 bytes on
/// 64-bit) — 20 bytes total.
///
/// The remaining bytes of the file are raw `f32` weight values
/// in little-endian byte order.
#[derive(Debug, Clone)]
pub struct Header {
    pub version: Version,
    pub images_seen: ImagesSeen,
}

/// A reader for Darknet `.weights` files.
///
/// `.weights` files are binary files with a 20-byte header followed
/// by all the model's weights as raw `f32` values in little-endian order.
///
/// ## Usage
///
/// ```no_run
/// use afterburner_weights::WeightsFile;
///
/// let wf = WeightsFile::open("yolov3.weights").unwrap();
/// println!("version: {}.{}.{}", wf.header().version.major,
///          wf.header().version.minor, wf.header().version.revision);
/// println!("images seen: {}", wf.header().images_seen);
///
/// // Read all weights at once:
/// let all_weights: Vec<f32> = wf.read_all().unwrap();
/// println!("total f32 values: {}", all_weights.len());
/// ```
#[derive(Debug)]
pub struct WeightsFile {
    header: Header,
    #[allow(dead_code)]
    /// Remaining raw bytes after the header, containing little-endian f32 data.
    data: Vec<u8>,
}

impl WeightsFile {
    /// Open a `.weights` file from disk and parse its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        debug!("Opening weights file: {}", path.display());

        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let file_len = metadata.len();

        if file_len < 20 {
            return Err(Error::FileTooSmall(file_len));
        }

        let mut reader = BufReader::new(file);
        let header = Self::read_header(&mut reader)?;

        // Read the remaining bytes (the raw weight data).
        let data_len = file_len as usize - 20;
        let mut data = vec![0u8; data_len];
        reader.read_exact(&mut data)?;

        debug!(
            "Loaded weights file: v{}.{}.{}, {} images, {} bytes of weights ({} f32s)",
            header.version.major,
            header.version.minor,
            header.version.revision,
            header.images_seen,
            data.len(),
            data.len() / 4
        );

        Ok(Self { header, data })
    }

    /// Parse a `.weights` file from an in-memory byte buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 20 {
            return Err(Error::FileTooSmall(bytes.len() as u64));
        }

        let mut cursor = std::io::Cursor::new(bytes);
        let header = Self::read_header(&mut cursor)?;

        let pos = cursor.position() as usize;
        let data = bytes[pos..].to_vec();

        Ok(Self { header, data })
    }

    /// Return a reference to the parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Return the raw weight bytes (little-endian f32 values).
    pub fn raw_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Read all weights as a `Vec<f32>`.
    ///
    /// Panics if the data length is not a multiple of 4, which would
    /// indicate a malformed file.
    pub fn read_all(&self) -> Result<Vec<f32>, Error> {
        let expected = self.data.len() as u64;
        if expected % 4 != 0 {
            return Err(Error::UnexpectedEof {
                expected: (expected / 4 + 1) * 4,
                actual: expected,
            });
        }

        let count = self.data.len() / 4;
        let mut floats = Vec::with_capacity(count);

        for chunk in self.data.chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            floats.push(val);
        }

        Ok(floats)
    }

    /// Return the total number of f32 weight values in the file.
    pub fn num_weights(&self) -> usize {
        self.data.len() / 4
    }

    /// Iterate over weights without allocating a full `Vec`.
    /// Returns an iterator yielding `f32` values.
    pub fn iter(&self) -> WeightsIter<'_> {
        WeightsIter {
            chunks: self.data.chunks_exact(4),
        }
    }

    // --- internals ---

    fn read_header(reader: &mut impl Read) -> Result<Header, Error> {
        let mut buf = [0u8; 20];
        reader.read_exact(&mut buf)?;

        let major = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let minor = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let revision = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let images_seen = u64::from_le_bytes([
            buf[12], buf[13], buf[14], buf[15], buf[16], buf[17], buf[18], buf[19],
        ]) as usize;

        Ok(Header {
            version: Version {
                major,
                minor,
                revision,
            },
            images_seen,
        })
    }
}

/// Iterator over little-endian f32 values in a `.weights` file.
///
/// Yields each `f32` value from the raw byte data.
pub struct WeightsIter<'a> {
    chunks: std::slice::ChunksExact<'a, u8>,
}

impl Iterator for WeightsIter<'_> {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        self.chunks
            .next()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.chunks.size_hint()
    }
}

impl ExactSizeIterator for WeightsIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_header_from_bytes() {
        // Construct a minimal valid .weights byte buffer.
        let mut buf = Vec::new();
        // major = 0, minor = 2, revision = 5, images_seen = 32013312
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&5i32.to_le_bytes());
        buf.extend_from_slice(&(32013312u64).to_le_bytes());
        // Add 8 f32 values (32 bytes)
        for i in 0..8 {
            buf.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let wf = WeightsFile::from_bytes(&buf).unwrap();

        assert_eq!(wf.header().version.major, 0);
        assert_eq!(wf.header().version.minor, 2);
        assert_eq!(wf.header().version.revision, 5);
        assert_eq!(wf.header().images_seen, 32013312);

        assert_eq!(wf.num_weights(), 8);

        let all: Vec<f32> = wf.read_all().unwrap();
        assert_eq!(all.len(), 8);
        for (i, v) in all.iter().enumerate() {
            assert!((v - i as f32).abs() < 1e-6);
        }
    }

    #[test]
    fn test_iter() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        buf.extend_from_slice(&2.0f32.to_le_bytes());
        buf.extend_from_slice(&3.0f32.to_le_bytes());

        let wf = WeightsFile::from_bytes(&buf).unwrap();
        let collected: Vec<f32> = wf.iter().collect();
        assert_eq!(collected, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_file_too_small() {
        let buf = vec![0u8; 10];
        let err = WeightsFile::from_bytes(&buf).unwrap_err();
        assert!(matches!(err, Error::FileTooSmall(10)));
    }

    #[test]
    fn test_header_20_bytes_with_trailing_weights() {
        // 3 × i32 version fields + u64 seen (20 bytes) + trailing f32 weights.
        let mut buf = Vec::new();
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&5i32.to_le_bytes());
        buf.extend_from_slice(&(32013312u64).to_le_bytes());
        for i in 0..4 {
            buf.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let wf = WeightsFile::from_bytes(&buf).unwrap();
        assert_eq!(wf.header().version.major, 0);
        assert_eq!(wf.header().version.minor, 2);
        assert_eq!(wf.header().version.revision, 5);
        assert_eq!(wf.header().images_seen, 32013312);
        assert_eq!(wf.num_weights(), 4);
        let all = wf.read_all().unwrap();
        assert_eq!(all, vec![0.0, 1.0, 2.0, 3.0]);
    }
}
