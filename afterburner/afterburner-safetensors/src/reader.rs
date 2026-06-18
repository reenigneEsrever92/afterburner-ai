use std::collections::BTreeMap;
use std::path::Path;

use tracing::debug;

use crate::error::Error;

/// Element data type, named by its safetensors tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl Dtype {
    /// Size of a single element in bytes.
    pub fn size_of(&self) -> usize {
        match self {
            Dtype::F64 | Dtype::I64 => 8,
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::BF16 | Dtype::I16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::Bool => 1,
        }
    }

    /// Parse a dtype from its safetensors tag string.
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "F64" => Some(Dtype::F64),
            "F32" => Some(Dtype::F32),
            "F16" => Some(Dtype::F16),
            "BF16" => Some(Dtype::BF16),
            "I64" => Some(Dtype::I64),
            "I32" => Some(Dtype::I32),
            "I16" => Some(Dtype::I16),
            "I8" => Some(Dtype::I8),
            "U8" => Some(Dtype::U8),
            "BOOL" => Some(Dtype::Bool),
            _ => None,
        }
    }
}

/// Metadata about a single tensor stored in a safetensors file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Name of the tensor, e.g. `"model.layers.0.weight"`.
    pub name: String,
    /// Element data type.
    pub dtype: Dtype,
    /// Shape of the tensor (from outermost to innermost dimension).
    pub shape: Vec<usize>,
    /// Byte range into the data region, `(begin, end)` (end-exclusive).
    pub data_offsets: (usize, usize),
    /// Total number of elements (product of `shape`).
    pub numel: usize,
}

/// The deserialized per-tensor entry from the JSON header.
#[derive(serde::Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// A reader for HuggingFace safetensors files.
///
/// Safetensors files consist of an 8-byte little-endian `u64` header length,
/// followed by that many bytes of UTF-8 JSON describing each tensor's dtype,
/// shape, and byte offsets, followed by the raw tensor data.
///
/// ## Usage
///
/// ```no_run
/// use afterburner_safetensors::SafetensorsFile;
///
/// let sf = SafetensorsFile::open("model.safetensors").unwrap();
/// for name in sf.tensor_names() {
///     let info = sf.tensor_info(name).unwrap();
///     println!("{name}: dtype={:?}, shape={:?}", info.dtype, info.shape);
///     let data: Vec<f32> = sf.read_tensor_f32(name).unwrap();
///     println!("  first few values: {:?}", &data[..data.len().min(5)]);
/// }
/// ```
#[derive(Debug)]
pub struct SafetensorsFile {
    /// The optional `__metadata__` string→string map.
    metadata: BTreeMap<String, String>,
    /// Parsed tensor entries, keyed by name.
    tensors: BTreeMap<String, TensorInfo>,
    /// Raw tensor data (everything after the JSON header).
    data: Vec<u8>,
}

impl SafetensorsFile {
    /// Open a safetensors file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let path = path.as_ref();
        debug!("Opening safetensors file: {}", path.display());

        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parse a safetensors file from an in-memory byte buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 8 {
            return Err(Error::FileTooSmall(bytes.len() as u64));
        }

        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let header_end = 8 + header_len;
        if header_end > bytes.len() {
            return Err(Error::HeaderTooLarge {
                header_len: header_len as u64,
                file_len: bytes.len() as u64,
            });
        }

        let header_bytes = &bytes[8..header_end];
        let data = bytes[header_end..].to_vec();
        let data_len = data.len();

        let (metadata, tensors) = Self::parse_header(header_bytes)?;

        // Validate every tensor's byte range against the data region.
        for info in tensors.values() {
            let (begin, end) = info.data_offsets;
            if begin > end || end > data_len {
                return Err(Error::OutOfBounds {
                    name: info.name.clone(),
                    begin,
                    end,
                    data_len,
                });
            }
        }

        debug!(
            "Loaded safetensors file: {} tensors, {} metadata entries, {} bytes of data",
            tensors.len(),
            metadata.len(),
            data_len
        );

        Ok(Self {
            metadata,
            tensors,
            data,
        })
    }

    /// Return the optional `__metadata__` map.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Return the names of all tensors, in alphabetical order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    /// Look up metadata for a single tensor.
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, Error> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::TensorNotFound(name.to_string()))
    }

    /// Read the raw bytes of a tensor.
    pub fn read_tensor_raw(&self, name: &str) -> Result<&[u8], Error> {
        let info = self.tensor_info(name)?;
        let (begin, end) = info.data_offsets;
        Ok(&self.data[begin..end])
    }

    /// Read a tensor's data as `Vec<f32>`, converting from its declared dtype.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, Error> {
        let info = self.tensor_info(name)?;
        let raw = self.read_tensor_raw(name)?;
        let size = info.dtype.size_of();
        Ok(raw
            .chunks_exact(size)
            .map(|b| element_to_f32(info.dtype, b))
            .collect())
    }

    /// Read a tensor's data as `Vec<f64>`, converting from its declared dtype.
    pub fn read_tensor_f64(&self, name: &str) -> Result<Vec<f64>, Error> {
        let info = self.tensor_info(name)?;
        let raw = self.read_tensor_raw(name)?;
        let size = info.dtype.size_of();
        Ok(raw
            .chunks_exact(size)
            .map(|b| element_to_f64(info.dtype, b))
            .collect())
    }

    // --- internals ---

    fn parse_header(
        header_bytes: &[u8],
    ) -> Result<(BTreeMap<String, String>, BTreeMap<String, TensorInfo>), Error> {
        let map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header_bytes)?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, value) in map {
            if key == "__metadata__" {
                metadata = serde_json::from_value(value)?;
                continue;
            }

            let raw: RawTensor = serde_json::from_value(value)?;
            let dtype = Dtype::from_tag(&raw.dtype)
                .ok_or_else(|| Error::UnknownDtype(raw.dtype.clone()))?;
            let numel = raw.shape.iter().product();
            let (begin, end) = (raw.data_offsets[0], raw.data_offsets[1]);

            tensors.insert(
                key.clone(),
                TensorInfo {
                    name: key,
                    dtype,
                    shape: raw.shape,
                    data_offsets: (begin, end),
                    numel,
                },
            );
        }

        Ok((metadata, tensors))
    }
}

/// Convert a single little-endian element to `f32` based on its dtype.
fn element_to_f32(dtype: Dtype, b: &[u8]) -> f32 {
    match dtype {
        Dtype::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Dtype::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
        Dtype::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        Dtype::BF16 => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        Dtype::I64 => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
        Dtype::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        Dtype::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
        Dtype::I8 => i8::from_le_bytes([b[0]]) as f32,
        Dtype::U8 => b[0] as f32,
        Dtype::Bool => {
            if b[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// Convert a single little-endian element to `f64` based on its dtype.
fn element_to_f64(dtype: Dtype, b: &[u8]) -> f64 {
    match dtype {
        Dtype::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        Dtype::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        Dtype::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64,
        Dtype::BF16 => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64,
        Dtype::I64 => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64,
        Dtype::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        Dtype::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
        Dtype::I8 => i8::from_le_bytes([b[0]]) as f64,
        Dtype::U8 => b[0] as f64,
        Dtype::Bool => {
            if b[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// Convert an IEEE 754 half-precision (f16) value to `f32`.
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;

    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalize the mantissa.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | (e << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        // Inf/NaN.
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };

    f32::from_bits(bits)
}

/// Convert a bfloat16 value to `f32`.
///
/// bfloat16 keeps the top 16 bits of an f32 (sign + 8-bit exponent +
/// 7-bit mantissa), so conversion is a left shift of 16 bits.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal safetensors byte buffer.
    fn build_file(json: &str, data: &[u8]) -> Vec<u8> {
        let header_len = json.len() as u64;
        let mut buf = Vec::new();
        buf.extend_from_slice(&header_len.to_le_bytes());
        buf.extend_from_slice(json.as_bytes());
        buf.extend_from_slice(data);
        buf
    }

    #[test]
    fn test_parse_single_f32_tensor() {
        let json = r#"{"weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let mut data = Vec::new();
        for i in 0..6 {
            data.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let sf = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap();

        let info = sf.tensor_info("weight").unwrap();
        assert_eq!(info.dtype, Dtype::F32);
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.data_offsets, (0, 24));
        assert_eq!(info.numel, 6);

        let floats = sf.read_tensor_f32("weight").unwrap();
        assert_eq!(floats, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

        assert!(sf.metadata().is_empty());
    }

    #[test]
    fn test_metadata_is_separate_from_tensors() {
        let json = r#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"__metadata__":{"format":"pt","p":"q"}}"#;
        let data = 1.5f32.to_le_bytes().to_vec();

        let sf = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap();

        let metadata = sf.metadata();
        assert_eq!(metadata.get("format").unwrap(), "pt");
        assert_eq!(metadata.get("p").unwrap(), "q");

        // `__metadata__` is not exposed as a tensor.
        assert!(sf.tensor_info("__metadata__").is_err());
        assert_eq!(sf.tensor_names().collect::<Vec<_>>(), vec!["weight"]);
    }

    #[test]
    fn test_header_too_large() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1000u64.to_le_bytes());
        buf.extend_from_slice(b"{}");

        let err = SafetensorsFile::from_bytes(&buf).unwrap_err();
        assert!(matches!(err, Error::HeaderTooLarge { .. }));
    }

    #[test]
    fn test_file_too_small() {
        let err = SafetensorsFile::from_bytes(&[0u8; 4]).unwrap_err();
        assert!(matches!(err, Error::FileTooSmall(4)));
    }

    #[test]
    fn test_out_of_bounds_offsets() {
        let json = r#"{"weight":{"dtype":"F32","shape":[100],"data_offsets":[0,400]}}"#;
        let data = [0u8; 4]; // only 4 bytes, not 400

        let err = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap_err();
        assert!(matches!(err, Error::OutOfBounds { .. }));
    }

    #[test]
    fn test_unknown_dtype() {
        let json = r#"{"weight":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}"#;
        let data = [0u8; 1];

        let err = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap_err();
        assert!(matches!(err, Error::UnknownDtype(t) if t == "F8_E4M3"));
    }

    #[test]
    fn test_f16_to_f32_conversion() {
        // 1.0 = 0x3C00, 2.0 = 0x4000 in f16.
        let json = r#"{"weight":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&0x3C00u16.to_le_bytes());
        data.extend_from_slice(&0x4000u16.to_le_bytes());

        let sf = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap();
        let floats = sf.read_tensor_f32("weight").unwrap();
        assert_eq!(floats, vec![1.0, 2.0]);
    }

    #[test]
    fn test_bf16_to_f32_conversion() {
        // 1.0 in bf16 = 0x3F80, 2.0 = 0x4000.
        let json = r#"{"weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&0x3F80u16.to_le_bytes());
        data.extend_from_slice(&0x4000u16.to_le_bytes());

        let sf = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap();
        let floats = sf.read_tensor_f32("weight").unwrap();
        assert_eq!(floats, vec![1.0, 2.0]);
    }

    #[test]
    fn test_read_tensor_raw() {
        let json = r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&0.0f32.to_le_bytes()); // padding before offset
        data.extend_from_slice(&7.0f32.to_le_bytes());
        data.extend_from_slice(&8.0f32.to_le_bytes());

        let sf = SafetensorsFile::from_bytes(&build_file(json, &data)).unwrap();
        let raw = sf.read_tensor_raw("weight").unwrap();
        assert_eq!(raw.len(), 8);

        let floats = sf.read_tensor_f32("weight").unwrap();
        assert_eq!(floats, vec![7.0, 8.0]);
    }
}
