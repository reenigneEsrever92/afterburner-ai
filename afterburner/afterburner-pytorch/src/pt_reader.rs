//! Core reader for PyTorch `.pt` files.
//!
//! A `.pt` file is a ZIP archive containing:
//! - `archive/data.pkl` - serialized data (custom pickle format)
//! - `archive/version`  - format version string
//! - `archive/data/N`   - raw tensor storage files (N = 0, 1, 2, ...)

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

use tracing::debug;

use crate::Error;

// ---------------------------------------------------------------------------
// Pickle opcodes (Python pickle protocol 2, extended by PyTorch)
// ---------------------------------------------------------------------------

// Opcodes used by the pickle parser.
// See PEP 3154 (protocol 4) and PyTorch's custom extensions.
const PROTO: u8 = 0x80;
const TUPLE1: u8 = 0x85;
const TUPLE2: u8 = 0x86;
const TUPLE3: u8 = 0x87;
const NEWTRUE: u8 = 0x88;
const NEWFALSE: u8 = 0x89;
const LONG1: u8 = 0x8a;
const LONG4: u8 = 0x8b;
const SHORT_BINUNICODE: u8 = 0x8c;
const BINUNICODE8: u8 = 0x8d;

const TUPLE: u8 = b't';
const EMPTY_TUPLE: u8 = b')';
const EMPTY_LIST: u8 = b']';
const EMPTY_DICT: u8 = b'}';
const MARK: u8 = b'(';
const STOP: u8 = b'.';

const BININT: u8 = b'J';
const BININT1: u8 = b'K';
const BININT2: u8 = b'M';

const BINPERSID: u8 = b'Q';
const REDUCE: u8 = b'R';

const SHORT_BINSTRING: u8 = b'U';
const BINSTRING: u8 = b'T';
const BINUNICODE: u8 = b'X';

const GLOBAL: u8 = b'c';
const SETITEMS: u8 = b'u';

const BINPUT: u8 = b'q';
const BINGET: u8 = b'h';
const LONG_BINPUT: u8 = b'r'; // 0x72, 4-byte memo index

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Data type of a tensor element (maps to PyTorch dtypes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Float32,
    Float64,
    Int32,
    Int64,
    Int16,
    Int8,
    Uint8,
    Float16,
    BFloat16,
    Bool,
    Complex64,
    Complex128,
    /// Unknown / unsupported dtype.
    Unknown(u8),
}

impl Dtype {
    /// Size of a single element in bytes.
    pub fn size_of(&self) -> usize {
        match self {
            Dtype::Float32 | Dtype::Int32 | Dtype::Complex64 => 4,
            Dtype::Float64 | Dtype::Int64 | Dtype::Complex128 => 8,
            Dtype::Int16 | Dtype::Float16 | Dtype::BFloat16 => 2,
            Dtype::Int8 | Dtype::Uint8 | Dtype::Bool => 1,
            Dtype::Unknown(_) => 1, // best-effort
        }
    }

    fn from_storage_type(name: &str) -> Self {
        // Strip module prefix if present (e.g. "torch.FloatStorage" -> "FloatStorage")
        let name = name.rsplit('.').next().unwrap_or(name);
        match name {
            "HalfStorage" => Dtype::Float16,
            "FloatStorage" => Dtype::Float32,
            "DoubleStorage" => Dtype::Float64,
            "LongStorage" => Dtype::Int64,
            "IntStorage" => Dtype::Int32,
            "ShortStorage" => Dtype::Int16,
            "CharStorage" => Dtype::Int8,
            "ByteStorage" => Dtype::Uint8,
            "BoolStorage" => Dtype::Bool,
            "BFloat16Storage" => Dtype::BFloat16,
            "ComplexFloatStorage" => Dtype::Complex64,
            "ComplexDoubleStorage" => Dtype::Complex128,
            _ => Dtype::Unknown(0),
        }
    }
}

/// Metadata about a tensor stored in the archive.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Name of the tensor in the state dict, e.g. `"layer1.weight"`.
    pub name: String,
    /// Shape of the tensor (from outermost to innermost dimension).
    pub shape: Vec<usize>,
    /// Element data type.
    pub dtype: Dtype,
    /// Total number of elements.
    pub numel: usize,
    /// Number of bytes of raw data.
    pub data_len: usize,
    /// Offset into the storage file (in elements, not bytes).
    pub storage_offset: usize,
    /// Key of the storage entry in the ZIP archive, e.g. `"archive/data/0"`.
    pub data_file: String,
}

/// A convenience wrapper around a parsed state-dict.
#[derive(Debug, Clone)]
pub struct WeightDict {
    pub tensors: BTreeMap<String, TensorInfo>,
    version: u32,
}

impl WeightDict {
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn version(&self) -> u32 {
        self.version
    }
}

// ---------------------------------------------------------------------------
// PtFile – the main entry point
// ---------------------------------------------------------------------------

/// An opened PyTorch `.pt` file.
///
/// Holds the decompressed archive in memory for fast random access
/// to tensor storage files.
pub struct PtFile {
    /// Decompressed data for each file in the ZIP, keyed by path.
    entries: BTreeMap<String, Vec<u8>>,
    /// Parsed weight dictionary (if the archive contains a state dict).
    weight_dict: WeightDict,
}

impl PtFile {
    /// Open a `.pt` file from disk.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let file = File::open(path.as_ref())?;
        let mut archive = zip::ZipArchive::new(file)?;

        // --- read all entries into memory ---
        let mut entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();

        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let name = entry.name().to_string();
            let mut buf = Vec::with_capacity(entry.size() as usize);
            entry.read_to_end(&mut buf)?;
            debug!(name = name, len = buf.len(), "read zip entry");
            entries.insert(name, buf);
        }

        // --- validate ---
        if !entries.contains_key("archive/data.pkl") {
            return Err(Error::InvalidArchive);
        }

        // --- parse version ---
        let version: u32 = match entries.get("archive/version") {
            Some(v) => {
                let s = std::str::from_utf8(v)
                    .map_err(|_| Error::Parse("invalid version string".into()))?;
                s.trim().parse().unwrap_or(0)
            }
            None => return Err(Error::MissingVersion),
        };

        // --- parse the pickle data ---
        let data = &entries["archive/data.pkl"];
        let tensors = Self::parse_state_dict(data, &entries)?;

        Ok(PtFile {
            entries,
            weight_dict: WeightDict { tensors, version },
        })
    }

    /// Construct from raw bytes (useful when the `.pt` data is already in memory).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let cursor = Cursor::new(bytes);
        let mut archive = zip::ZipArchive::new(cursor)?;

        let mut entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();

        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let name = entry.name().to_string();
            let mut buf = Vec::with_capacity(entry.size() as usize);
            entry.read_to_end(&mut buf)?;
            entries.insert(name, buf);
        }

        if !entries.contains_key("archive/data.pkl") {
            return Err(Error::InvalidArchive);
        }

        let version: u32 = match entries.get("archive/version") {
            Some(v) => {
                let s = std::str::from_utf8(v)
                    .map_err(|_| Error::Parse("invalid version string".into()))?;
                s.trim().parse().unwrap_or(0)
            }
            None => return Err(Error::MissingVersion),
        };

        let data = &entries["archive/data.pkl"];
        let tensors = Self::parse_state_dict(data, &entries)?;

        Ok(PtFile {
            entries,
            weight_dict: WeightDict { tensors, version },
        })
    }

    // --- public API ---

    /// Return the archive version number.
    pub fn version(&self) -> u32 {
        self.weight_dict.version()
    }

    /// Returns the names of all tensors found in the state dict.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.weight_dict.tensor_names()
    }

    /// Look up metadata for a single tensor.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.weight_dict.tensor_info(name)
    }

    /// Read the raw bytes of a tensor's storage slice.
    ///
    /// Returns the bytes corresponding to this tensor's view into its
    /// storage file, starting at `storage_offset` and spanning `data_len`
    /// bytes (accounting for strides if needed — callers should handle
    /// reshaping).
    pub fn read_tensor_raw(&self, name: &str) -> Result<Vec<u8>, Error> {
        let info = self
            .weight_dict
            .tensor_info(name)
            .ok_or_else(|| Error::Parse(format!("tensor '{name}' not found")))?;

        let storage = self.entries.get(&info.data_file).ok_or_else(|| {
            Error::Parse(format!(
                "storage file '{}' not found in archive",
                info.data_file
            ))
        })?;

        let byte_offset = info.storage_offset * info.dtype.size_of();
        let end = byte_offset + info.data_len;
        if end > storage.len() {
            return Err(Error::Parse(format!(
                "tensor data range [{byte_offset}..{end}] exceeds storage size {}",
                storage.len()
            )));
        }

        Ok(storage[byte_offset..end].to_vec())
    }

    /// Read a tensor's data as `Vec<f32>`.
    ///
    /// Returns an error if the tensor's dtype is not `Float32`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, Error> {
        let info = self
            .weight_dict
            .tensor_info(name)
            .ok_or_else(|| Error::Parse(format!("tensor '{name}' not found")))?;

        if info.dtype != Dtype::Float32 {
            return Err(Error::Parse(format!(
                "tensor '{name}' is {:?}, not Float32",
                info.dtype
            )));
        }

        let raw = self.read_tensor_raw(name)?;
        let floats: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(floats)
    }

    /// Read a tensor's data as `Vec<f64>`.
    ///
    /// Returns an error if the tensor's dtype is not `Float64`.
    pub fn read_tensor_f64(&self, name: &str) -> Result<Vec<f64>, Error> {
        let info = self
            .weight_dict
            .tensor_info(name)
            .ok_or_else(|| Error::Parse(format!("tensor '{name}' not found")))?;

        if info.dtype != Dtype::Float64 {
            return Err(Error::Parse(format!(
                "tensor '{name}' is {:?}, not Float64",
                info.dtype
            )));
        }

        let raw = self.read_tensor_raw(name)?;
        let floats: Vec<f64> = raw
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect();
        Ok(floats)
    }

    /// Get a reference to the decompressed entry for the given path.
    pub fn raw_entry(&self, path: &str) -> Option<&[u8]> {
        self.entries.get(path).map(|v| v.as_slice())
    }

    /// Iterate over all entry paths in the archive.
    pub fn entry_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }

    // ------------------------------------------------------------------
    // Pickle parser
    // ------------------------------------------------------------------

    fn parse_state_dict(
        data: &[u8],
        _entries: &BTreeMap<String, Vec<u8>>,
    ) -> Result<BTreeMap<String, TensorInfo>, Error> {
        let mut p = PickleReader::new(data);
        p.read_proto()?;

        let mut tensors = BTreeMap::new();

        // We expect one of two patterns:
        // 1. EMPTY_DICT, MARK — plain dict
        // 2. GLOBAL "collections\nOrderedDict\n" BINPUT EMPTY_TUPLE REDUCE BINPUT MARK
        let is_ordered_dict = p.peek() == Some(GLOBAL);
        if is_ordered_dict {
            p.read_global()?; // collections.OrderedDict
            p.skip_binput()?;
            p.expect(EMPTY_TUPLE)?;
            p.expect(REDUCE)?; // call OrderedDict()
            p.skip_binput()?;
            p.expect(MARK)?;
        } else {
            p.expect(EMPTY_DICT)?;
            p.expect(MARK)?;
        }

        // Parse key-value pairs until we hit SETITEMS
        loop {
            let pos = p.pos();
            // Check if the next byte is SETITEMS
            if p.peek() == Some(SETITEMS) || p.peek() == Some(STOP) {
                // We may hit STOP directly (empty dict).
                if p.peek() == Some(SETITEMS) {
                    p.skip(1);
                }
                if p.peek() == Some(STOP) {
                    p.skip(1);
                }
                break;
            }

            // Read the key (string)
            let key = p.read_string()?;
            p.record_binput(key.clone())?; // memoize the key
            debug!(pos, key, "parsing tensor entry");

            // Read the value – it should be a tensor rebuild call.
            let info = p.read_tensor_rebuild(key.clone(), pos)?;
            tensors.insert(key, info);

            // After each key-value pair there might not be any delimiter
            // since we're in a MARK context.  Check if we're at SETITEMS or end.
            if p.peek() == Some(SETITEMS) {
                p.skip(1);
                // After SETITEMS there may be more data (e.g. memo assignments).
                // Skip to STOP.
                p.skip_to(STOP);
                break;
            }
            if p.peek() == Some(STOP) {
                p.skip(1);
                break;
            }
        }

        Ok(tensors)
    }
}

// ---------------------------------------------------------------------------
// PickleReader – low-level reader for the pickle byte stream
// ---------------------------------------------------------------------------

struct PickleReader<'a> {
    data: &'a [u8],
    pos: usize,
    string_memo: BTreeMap<usize, String>,
    /// Maps memo index to (storage_type_name, storage_key).
    storage_memo: BTreeMap<usize, (String, String)>,
}

impl<'a> PickleReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        PickleReader {
            data,
            pos: 0,
            string_memo: BTreeMap::new(),
            storage_memo: BTreeMap::new(),
        }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    fn read_u8(&mut self) -> Result<u8, Error> {
        let b = self
            .data
            .get(self.pos)
            .copied()
            .ok_or_else(|| Error::Parse("unexpected end of data".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16_le(&mut self) -> Result<u16, Error> {
        let lo = self.read_u8()? as u16;
        let hi = self.read_u8()? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_u32_le(&mut self) -> Result<u32, Error> {
        let b0 = self.read_u8()? as u32;
        let b1 = self.read_u8()? as u32;
        let b2 = self.read_u8()? as u32;
        let b3 = self.read_u8()? as u32;
        Ok(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }

    fn read_i64_le(&mut self) -> Result<i64, Error> {
        let lo = self.read_u32_le()? as u64;
        let hi = self.read_u32_le()? as u64;
        Ok((lo | (hi << 32)) as i64)
    }

    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }

    fn skip_to(&mut self, byte: u8) {
        while self.pos < self.data.len() {
            if self.data[self.pos] == byte {
                self.pos += 1;
                return;
            }
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), Error> {
        let b = self.read_u8()?;
        if b != expected {
            return Err(Error::Parse(format!(
                "expected opcode 0x{expected:02x}, got 0x{b:02x} at pos {}",
                self.pos - 1
            )));
        }
        Ok(())
    }

    /// Skip a BINPUT or LONG_BINPUT opcode (memo store) if present.
    fn skip_binput(&mut self) -> Result<(), Error> {
        match self.peek() {
            Some(BINPUT) => {
                self.read_u8()?;
                self.read_u8()?; // skip 1-byte memo index
            }
            Some(LONG_BINPUT) => {
                self.read_u8()?;
                self.read_u32_le()?; // skip 4-byte memo index
            }
            _ => {}
        }
        Ok(())
    }

    /// Skip a BINGET opcode (memo load) if present.
    fn skip_binget(&mut self) -> Result<(), Error> {
        if self.peek() == Some(BINGET) {
            self.read_u8()?; // skip BINGET
            self.read_u8()?; // skip memo index
        }
        Ok(())
    }

    /// Record the given string to the memo if a BINPUT or LONG_BINPUT follows.
    fn record_binput(&mut self, value: String) -> Result<(), Error> {
        match self.peek() {
            Some(BINPUT) => {
                self.read_u8()?;
                let idx = self.read_u8()? as usize;
                self.string_memo.insert(idx, value);
            }
            Some(LONG_BINPUT) => {
                self.read_u8()?;
                let idx = self.read_u32_le()? as usize;
                self.string_memo.insert(idx, value);
            }
            _ => {}
        }
        Ok(())
    }

    // --- protocol ---

    fn read_proto(&mut self) -> Result<u8, Error> {
        self.expect(PROTO)?;
        let version = self.read_u8()?;
        debug!("pickle proto version {version}");
        Ok(version)
    }

    // --- string reading ---

    fn read_string(&mut self) -> Result<String, Error> {
        let op = self.read_u8()?;
        match op {
            BINGET => {
                let idx = self.read_u8()? as usize;
                self.string_memo
                    .get(&idx)
                    .cloned()
                    .ok_or_else(|| Error::Parse(format!("string memo index {idx} not found")))
            }
            SHORT_BINUNICODE => {
                let len = self.read_u8()? as usize;
                let bytes = self.read_bytes(len)?;
                Ok(String::from_utf8_lossy(bytes).to_string())
            }
            BINUNICODE => {
                let len = self.read_u32_le()? as usize;
                let bytes = self.read_bytes(len)?;
                Ok(String::from_utf8_lossy(bytes).to_string())
            }
            BINUNICODE8 => {
                let len = self.read_i64_le()? as usize;
                let bytes = self.read_bytes(len)?;
                Ok(String::from_utf8_lossy(bytes).to_string())
            }
            SHORT_BINSTRING => {
                let len = self.read_u8()? as usize;
                let bytes = self.read_bytes(len)?;
                Ok(String::from_utf8_lossy(bytes).to_string())
            }
            BINSTRING => {
                let len = self.read_u32_le()? as usize;
                let bytes = self.read_bytes(len)?;
                Ok(String::from_utf8_lossy(bytes).to_string())
            }
            _ => Err(Error::Parse(format!(
                "expected string opcode, got 0x{op:02x} at pos {}",
                self.pos - 1
            ))),
        }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&[u8], Error> {
        if self.pos + len > self.data.len() {
            return Err(Error::Parse("unexpected end of data reading bytes".into()));
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    // --- integer reading ---

    fn read_int(&mut self) -> Result<i64, Error> {
        let op = self.read_u8()?;
        match op {
            BININT1 => Ok(self.read_u8()? as i64),
            BININT2 => Ok(self.read_u16_le()? as i64),
            BININT => Ok(self.read_u32_le()? as i64),
            LONG1 => {
                let len = self.read_u8()? as usize;
                self.read_long(len)
            }
            LONG4 => {
                let len = self.read_u32_le()? as usize;
                self.read_long(len)
            }
            _ => Err(Error::Parse(format!(
                "expected int opcode, got 0x{op:02x} at pos {}",
                self.pos - 1
            ))),
        }
    }

    fn read_long(&mut self, len: usize) -> Result<i64, Error> {
        let bytes = self.read_bytes(len)?;
        // Little-endian arbitrary-precision int.
        // For our purposes (tensor sizes), i64 is enough.
        let mut val: i64 = 0;
        for (i, &b) in bytes.iter().enumerate() {
            if i < 8 {
                val |= (b as i64) << (i * 8);
            }
        }
        // Check sign bit of last byte
        if len > 0 {
            let last = bytes[len - 1];
            if last & 0x80 != 0 {
                // Negative – sign extend
                for i in len..8 {
                    val |= 0xFFi64 << (i * 8);
                }
            }
        }
        Ok(val)
    }

    // --- tensor rebuild parsing ---

    /// Parse a full `torch._utils._rebuild_tensor_v2(...)` call.
    fn read_tensor_rebuild(&mut self, name: String, _start: usize) -> Result<TensorInfo, Error> {
        // We expect: GLOBAL ("torch._utils" / "_rebuild_tensor_v2")
        //            then either:
        //
        //  Format A (storage-info-tuple):
        //    MARK MARK "storage" ... GLOBAL storage_type ... string storage_key
        //    ... TUPLE BINPUT BINPERSID storage_offset shape stride
        //    requires_grad BINGET EMPTY_TUPLE REDUCE BINPUT TUPLE BINPUT REDUCE BINPUT
        //
        //  Format B (legacy):
        //    MARK GLOBAL storage_type BINPERSID storage_key storage_offset
        //    shape stride requires_grad backward_hooks TUPLE3 REDUCE

        // Step 1: Read the rebuild function - could be GLOBAL or BINGET (memoized)
        let rebuild_fn = if self.peek() == Some(GLOBAL) {
            let fn_name = self.read_global()?;
            debug!(fn_name, "rebuild function");
            fn_name
        } else if self.peek() == Some(BINGET) {
            self.skip_binget()?;
            "<memoized>".to_string()
        } else {
            let b = self.read_u8()?;
            return Err(Error::Parse(format!(
                "expected GLOBAL or BINGET for rebuild function, got 0x{b:02x} at {}",
                self.pos - 1
            )));
        };

        // Handle BINPUT that may follow the GLOBAL
        self.skip_binput()?;

        // Step 2: MARK
        self.expect(MARK)?;

        // Handle BINPUT that may follow
        self.skip_binput()?;

        // Detect format: another MARK means storage-info-tuple format
        let is_storage_tuple_format = self.peek() == Some(MARK);

        let (storage_type, storage_key, storage_offset) = if is_storage_tuple_format {
            // ── Format A: storage-info-tuple ──
            self.expect(MARK)?; // inner MARK for storage tuple

            // Skip "storage" label
            let _label = self.read_string()?;
            self.record_binput(_label)?;

            // Storage type GLOBAL
            let storage_type = self.read_global()?;
            self.skip_binput()?;

            // Storage key string (from zip: "0", "1", etc.)
            let storage_key = self.read_string()?;
            self.record_binput(storage_key.clone())?;

            // Device string (e.g. "cpu") – skip
            let _device = self.read_string()?;
            self.record_binput(_device)?;

            // Storage size (numel of the whole storage) – skip
            let _size = self.read_int()?;

            // Close storage tuple
            self.expect(TUPLE)?;
            // Record the storage-info-tuple in storage_memo for format C lookups
            if self.peek() == Some(BINPUT) {
                self.read_u8()?; // skip BINPUT
                let idx = self.read_u8()? as usize;
                self.storage_memo
                    .insert(idx, (storage_type.clone(), storage_key.clone()));
            } else if self.peek() == Some(LONG_BINPUT) {
                self.read_u8()?; // skip LONG_BINPUT
                let idx = self.read_u32_le()? as usize;
                self.storage_memo
                    .insert(idx, (storage_type.clone(), storage_key.clone()));
            }

            // BINPERSID (stands alone, storage is already loaded)
            self.expect(BINPERSID)?;

            // storage_offset (in elements)
            let storage_offset = self.read_int()? as usize;
            self.skip_binput()?;

            (storage_type, storage_key, storage_offset)
        } else if self.peek() == Some(BINGET) {
            // ── Format C: memoized storage-info-tuple ──
            self.read_u8()?; // skip BINGET
            let memo_idx = self.read_u8()? as usize;
            let (storage_type, storage_key) =
                self.storage_memo.get(&memo_idx).cloned().ok_or_else(|| {
                    Error::Parse(format!("storage memo index {memo_idx} not found"))
                })?;

            // BINPERSID follows
            self.expect(BINPERSID)?;

            let storage_offset = self.read_int()? as usize;
            self.skip_binput()?;

            (storage_type, storage_key, storage_offset)
        } else {
            // ── Format B: legacy ──
            let storage_type = self.read_global()?;
            self.expect(BINPERSID)?;
            let storage_key = self.read_string()?;
            let storage_offset = self.read_int()? as usize;

            (storage_type, storage_key, storage_offset)
        };

        // shape
        let shape = self.read_tuple_of_ints()?;
        self.skip_binput()?;

        // stride
        let _stride = self.read_tuple_of_ints()?;
        self.skip_binput()?;

        // requires_grad
        let _requires_grad = self.read_bool()?;

        // ── backward_hooks ──
        match self.peek() {
            Some(EMPTY_DICT) | Some(EMPTY_LIST) => {
                self.skip(1);
            }
            Some(BINGET) => {
                // BINGET + EMPTY_TUPLE + REDUCE + BINPUT  (OrderedDict() call)
                self.skip_binget()?;
                self.expect(EMPTY_TUPLE)?;
                self.expect(REDUCE)?;
                self.skip_binput()?;
            }
            Some(GLOBAL) => {
                // collections.OrderedDict via GLOBAL (legacy path)
                self.read_u8()?; // consume GLOBAL
                self.skip_until_empty_dict()?;
            }
            _ => {}
        }

        if is_storage_tuple_format {
            // Close outer args TUPLE, then REDUCE
            self.expect(TUPLE)?;
            self.skip_binput()?;
            self.expect(REDUCE)?;
            self.skip_binput()?;
        } else {
            // Legacy: skip to REDUCE
            self.skip_to(REDUCE);
        }

        // Resolve dtype from storage type
        let dtype = Dtype::from_storage_type(&storage_type);

        let numel: usize = shape.iter().product();
        let data_len = numel * dtype.size_of();

        debug!(
            name,
            ?shape,
            ?dtype,
            numel,
            data_len,
            storage_key,
            "parsed tensor"
        );

        Ok(TensorInfo {
            name,
            shape,
            dtype,
            numel,
            data_len,
            storage_offset,
            data_file: format!("archive/data/{storage_key}"),
        })
    }

    fn read_global(&mut self) -> Result<String, Error> {
        if self.peek() == Some(BINGET) {
            self.read_u8()?;
            let idx = self.read_u8()? as usize;
            return self
                .string_memo
                .get(&idx)
                .cloned()
                .ok_or_else(|| Error::Parse(format!("global memo index {idx} not found")));
        }
        self.expect(GLOBAL)?;
        // A GLOBAL consists of two newline-terminated strings:
        // module\nname\n
        let module = self.read_newline_string()?;
        let name = self.read_newline_string()?;
        let result = format!("{module}.{name}");
        // Memoize the result if BINPUT or LONG_BINPUT follows
        match self.peek() {
            Some(BINPUT) => {
                self.read_u8()?; // skip BINPUT
                let idx = self.read_u8()? as usize;
                self.string_memo.insert(idx, result.clone());
            }
            Some(LONG_BINPUT) => {
                self.read_u8()?; // skip LONG_BINPUT
                let idx = self.read_u32_le()? as usize;
                self.string_memo.insert(idx, result.clone());
            }
            _ => {}
        }
        Ok(result)
    }

    fn read_newline_string(&mut self) -> Result<String, Error> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            // No newline found – read to end
            let s = String::from_utf8_lossy(&self.data[start..]).to_string();
            return Ok(s);
        }
        let s = String::from_utf8_lossy(&self.data[start..self.pos]).to_string();
        self.pos += 1; // skip newline
        Ok(s)
    }

    fn read_tuple_of_ints(&mut self) -> Result<Vec<usize>, Error> {
        let op = self.read_u8()?;
        // Handle bare int (not wrapped in tuple) for 1D shapes.
        // The format is BININT + TUPLE1 where TUPLE1 wraps the single int.
        if matches!(op, BININT1 | BININT2 | BININT | LONG1 | LONG4) {
            self.pos -= 1;
            let v = self.read_int()? as usize;
            // Consume trailing TUPLE1 if present
            if self.peek() == Some(TUPLE1) {
                self.read_u8()?;
            }
            return Ok(vec![v]);
        }
        match op {
            EMPTY_TUPLE => {
                return Ok(Vec::new());
            }
            MARK => {
                // Read ints until TUPLE
                let mut ints = Vec::new();
                loop {
                    match self.peek() {
                        Some(TUPLE) => {
                            self.skip(1);
                            break;
                        }
                        Some(_) => {
                            let v = self.read_int()?;
                            ints.push(v as usize);
                        }
                        None => {
                            return Err(Error::Parse(
                                "unexpected end while reading tuple of ints".into(),
                            ));
                        }
                    }
                }
                Ok(ints)
            }
            TUPLE1 => {
                let v = self.read_int()? as usize;
                Ok(vec![v])
            }
            TUPLE2 => {
                let v1 = self.read_int()? as usize;
                let v2 = self.read_int()? as usize;
                Ok(vec![v1, v2])
            }
            TUPLE3 => {
                let v1 = self.read_int()? as usize;
                let v2 = self.read_int()? as usize;
                let v3 = self.read_int()? as usize;
                Ok(vec![v1, v2, v3])
            }
            _ => Err(Error::Parse(format!(
                "expected tuple opcode, got 0x{op:02x} at {}",
                self.pos - 1
            ))),
        }
    }

    fn read_bool(&mut self) -> Result<bool, Error> {
        let op = self.read_u8()?;
        match op {
            NEWTRUE => Ok(true),
            NEWFALSE => Ok(false),
            _ => Err(Error::Parse(format!(
                "expected bool opcode, got 0x{op:02x} at {}",
                self.pos - 1
            ))),
        }
    }

    fn skip_until_empty_dict(&mut self) -> Result<(), Error> {
        // Skip GLOBAL + module\n + name\n then expect EMPTY_DICT
        // We already consumed the GLOBAL op
        // Read until the next opcode is EMPTY_DICT or we find one
        // Actually, we need to skip module\n and name\n
        self.read_newline_string()?; // module
        self.read_newline_string()?; // name
                                     // The next thing could be EMPTY_DICT or a complex OrderedDict init
                                     // Let's peek and see
        match self.peek() {
            Some(EMPTY_DICT) => {
                self.skip(1);
                Ok(())
            }
            Some(MARK) => {
                // Dict with items, skip until SETITEMS
                self.skip(1); // skip MARK
                let mut depth = 1;
                while self.pos < self.data.len() {
                    let b = self.data[self.pos];
                    self.pos += 1;
                    match b {
                        MARK => depth += 1,
                        SETITEMS => {
                            depth -= 1;
                            if depth == 0 {
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            _ => {
                // Just skip 2 newline-terminated strings and continue
                Ok(())
            }
        }
    }
}
