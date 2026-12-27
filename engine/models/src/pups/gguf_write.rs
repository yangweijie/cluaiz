//! Minimal streaming GGUF v3 writer for the importer.
//!
//! The header (metadata, tensor table) is built in memory and written first; the
//! tensor bytes follow in the same order as the table, each aligned to 32 bytes.
//! No tensor is buffered whole: callers stream bytes through [`CountingWriter`].

use anyhow::{bail, Context, Result};
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

pub const GGUF_VERSION: u32 = 3;
pub const GGUF_ALIGNMENT: u64 = 32;

/// `ggml_type` ids from `engine/llama/llama.cpp/ggml/include/ggml.h`.
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_BF16: u32 = 30;
/// The two Pack-of-Pups types the fork adds (design section 4.1).
pub const GGML_TYPE_PUPS_E: u32 = 44;
pub const GGML_TYPE_PUPS_L: u32 = 45;

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    Bool(bool),
    String(String),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    U64Array(Vec<u64>),
    F32Array(Vec<f32>),
    BoolArray(Vec<bool>),
    StringArray(Vec<String>),
}

impl GgufValue {
    fn type_id(&self) -> u32 {
        match self {
            Self::U32(_) => GGUF_TYPE_UINT32,
            Self::I32(_) => GGUF_TYPE_INT32,
            Self::F32(_) => GGUF_TYPE_FLOAT32,
            Self::Bool(_) => GGUF_TYPE_BOOL,
            Self::String(_) => GGUF_TYPE_STRING,
            Self::U32Array(_) | Self::I32Array(_) | Self::U64Array(_) | Self::F32Array(_)
            | Self::BoolArray(_) | Self::StringArray(_) => GGUF_TYPE_ARRAY,
            Self::U64(_) => GGUF_TYPE_UINT64,
            Self::I64(_) => GGUF_TYPE_INT64,
        }
    }

    fn array_elem_type(&self) -> Option<u32> {
        Some(match self {
            Self::U32Array(_) => GGUF_TYPE_UINT32,
            Self::I32Array(_) => GGUF_TYPE_INT32,
            Self::U64Array(_) => GGUF_TYPE_UINT64,
            Self::F32Array(_) => GGUF_TYPE_FLOAT32,
            Self::BoolArray(_) => GGUF_TYPE_BOOL,
            Self::StringArray(_) => GGUF_TYPE_STRING,
            _ => return None,
        })
    }

    fn array_len(&self) -> Option<u64> {
        Some(match self {
            Self::U32Array(v) => v.len() as u64,
            Self::I32Array(v) => v.len() as u64,
            Self::U64Array(v) => v.len() as u64,
            Self::F32Array(v) => v.len() as u64,
            Self::BoolArray(v) => v.len() as u64,
            Self::StringArray(v) => v.len() as u64,
            _ => return None,
        })
    }

    fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Bool(v) => out.push(u8::from(*v)),
            Self::String(v) => write_string(out, v),
            Self::U32Array(values) => {
                for v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::I32Array(values) => {
                for v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::U64Array(values) => {
                for v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::F32Array(values) => {
                for v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::BoolArray(values) => {
                for v in values {
                    out.push(u8::from(*v));
                }
            }
            Self::StringArray(values) => {
                for v in values {
                    write_string(out, v);
                }
            }
        }
        Ok(())
    }
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// Ordered metadata key/value pairs. Duplicate keys are refused at insert time.
#[derive(Debug, Clone, Default)]
pub struct Meta {
    entries: Vec<(String, GgufValue)>,
    keys: HashSet<String>,
}

impl Meta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, key: impl Into<String>, value: GgufValue) -> Result<()> {
        let key = key.into();
        if !self.keys.insert(key.clone()) {
            bail!("duplicate GGUF metadata key {key}");
        }
        self.entries.push((key, value));
        Ok(())
    }

    pub fn entries(&self) -> &[(String, GgufValue)] {
        &self.entries
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Removes a key so it can be replaced; tests use it to rewrite a synthetic file.
    pub fn remove(&mut self, key: &str) -> Option<GgufValue> {
        let index = self.entries.iter().position(|(k, _)| k == key)?;
        self.keys.remove(key);
        Some(self.entries.remove(index).1)
    }
}

#[derive(Debug, Clone)]
pub struct TensorHeader {
    pub name: String,
    /// Dimensions in ggml order: `dims[0]` is `ne[0]`, the contiguous axis.
    pub dims: Vec<u64>,
    pub ggml_type: u32,
}

impl TensorHeader {
    pub fn size(&self) -> Result<u64> {
        tensor_size(&self.dims, self.ggml_type)
    }
}

/// Block size (values) and block bytes of a ggml type this writer supports.
/// The importer writes F32, BF16, Q8_0 and the two ternary types itself; the
/// other types are the ones an MTP file may hold, copied byte for byte
/// (`ggml/src/ggml-common.h`).
pub fn ggml_block(ggml_type: u32) -> Result<(u64, u64)> {
    Ok(match ggml_type {
        GGML_TYPE_F32 => (1, 4),
        GGML_TYPE_F16 => (1, 2),
        GGML_TYPE_Q4_0 => (32, 18),
        GGML_TYPE_Q4_1 => (32, 20),
        GGML_TYPE_Q5_0 => (32, 22),
        GGML_TYPE_Q5_1 => (32, 24),
        GGML_TYPE_Q8_0 => (32, 34),
        GGML_TYPE_Q8_1 => (32, 36),
        GGML_TYPE_Q2_K => (256, 84),
        GGML_TYPE_Q3_K => (256, 110),
        GGML_TYPE_Q4_K => (256, 144),
        GGML_TYPE_Q5_K => (256, 176),
        GGML_TYPE_Q6_K => (256, 210),
        GGML_TYPE_Q8_K => (256, 292),
        GGML_TYPE_BF16 => (1, 2),
        GGML_TYPE_PUPS_E => (256, 70),
        GGML_TYPE_PUPS_L => (128, 28),
        other => bail!("unsupported ggml type {other}"),
    })
}

/// Row bytes of a tensor with row length `ne0`.
pub fn ggml_row_size(ggml_type: u32, ne0: u64) -> Result<u64> {
    let (block, bytes) = ggml_block(ggml_type)?;
    if ne0 % block != 0 {
        bail!("row length {ne0} is not a multiple of the block size {block} for type {ggml_type}");
    }
    Ok(ne0 / block * bytes)
}

/// Bytes of a whole tensor, in the order the tensor table stores its dimensions.
pub fn tensor_size(dims: &[u64], ggml_type: u32) -> Result<u64> {
    if dims.is_empty() || dims.len() > 4 {
        bail!("tensor has {} dimensions, expected 1 to 4", dims.len());
    }
    if dims.iter().any(|&d| d == 0) {
        bail!("tensor dims {dims:?} contain a zero");
    }
    let row = ggml_row_size(ggml_type, dims[0])?;
    let rows = dims[1..].iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .context("tensor size overflow")?;
    row.checked_mul(rows).context("tensor size overflow")
}

/// Serializes the GGUF header (magic, version, counts, metadata, tensor table)
/// and returns the bytes with the table padded to the data alignment, plus each
/// tensor's offset relative to the start of the data section.
pub fn encode_header(meta: &Meta, tensors: &[TensorHeader], alignment: u64) -> Result<(Vec<u8>, Vec<u64>)> {
    if alignment == 0 || !alignment.is_power_of_two() {
        bail!("alignment {alignment} is not a power of two");
    }
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut next = 0u64;
    let mut sizes = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        next = align_up(next, alignment);
        offsets.push(next);
        let size = tensor.size()?;
        sizes.push(size);
        next = next.checked_add(size).context("tensor data size overflow")?;
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.entries.len() as u64).to_le_bytes());
    for (key, value) in &meta.entries {
        write_string(&mut out, key);
        out.extend_from_slice(&value.type_id().to_le_bytes());
        if let (Some(elem), Some(count)) = (value.array_elem_type(), value.array_len()) {
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
        }
        value.write(&mut out)?;
    }
    for (tensor, &offset) in tensors.iter().zip(&offsets) {
        write_string(&mut out, &tensor.name);
        out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for &dim in &tensor.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&tensor.ggml_type.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    let padding = align_up(out.len() as u64, alignment) - out.len() as u64;
    out.resize(out.len() + padding as usize, 0);
    Ok((out, offsets))
}

pub fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// Wrapper that tracks how many bytes were written so tensors can be padded.
pub struct CountingWriter<W: Write> {
    inner: W,
    pub written: u64,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.written += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<W: Write> CountingWriter<W> {
    pub fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }

    pub fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    pub fn pad_to_alignment(&mut self, alignment: u64) -> Result<()> {
        let padding = align_up(self.written, alignment) - self.written;
        if padding > 0 {
            const ZEROS: [u8; 64] = [0u8; 64];
            let mut left = padding as usize;
            while left > 0 {
                let chunk = left.min(ZEROS.len());
                self.write_all(&ZEROS[..chunk])?;
                left -= chunk;
            }
        }
        Ok(())
    }

    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// Free bytes on the volume that holds `path` (or its nearest existing ancestor).
/// `None` when the platform query fails; callers decide whether that blocks them.
pub fn free_space_bytes(path: &Path) -> Option<u64> {
    let mut probe = path;
    loop {
        if probe.exists() {
            break;
        }
        probe = probe.parent()?;
    }
    free_space_of_existing(probe)
}

#[cfg(windows)]
fn free_space_of_existing(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lpDirectoryName: *const u16,
            lpFreeBytesAvailableToCaller: *mut u64,
            lpTotalNumberOfBytes: *mut u64,
            lpTotalNumberOfFreeBytes: *mut u64,
        ) -> i32;
    }

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut available = 0u64;
    let mut total = 0u64;
    let mut free = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, &mut total, &mut free)
    };
    (ok != 0).then_some(available)
}

#[cfg(unix)]
fn free_space_of_existing(path: &Path) -> Option<u64> {
    let output = std::process::Command::new("df")
        .arg("-Pk")
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let line = text.lines().nth(1)?;
    let available_kib: u64 = line.split_whitespace().nth(3)?.parse().ok()?;
    available_kib.checked_mul(1024)
}

#[cfg(not(any(windows, unix)))]
fn free_space_of_existing(_path: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prober::gguf::GgufProber;
    use std::io::BufWriter;

    #[test]
    fn tensor_sizes_match_the_ggml_block_layouts() {
        assert_eq!(ggml_row_size(GGML_TYPE_Q8_0, 2048).unwrap(), 2048 / 32 * 34);
        assert_eq!(ggml_row_size(GGML_TYPE_PUPS_E, 2048).unwrap(), 8 * 70);
        assert_eq!(ggml_row_size(GGML_TYPE_PUPS_E, 512).unwrap(), 2 * 70);
        assert_eq!(ggml_row_size(GGML_TYPE_PUPS_L, 128).unwrap(), 28);
        assert!(ggml_row_size(GGML_TYPE_PUPS_E, 300).is_err());
        assert!(ggml_row_size(GGML_TYPE_PUPS_L, 64).is_err());
        assert_eq!(tensor_size(&[512, 2048, 256], GGML_TYPE_PUPS_E).unwrap(), 512 * 2048 * 256 / 256 * 70);
        assert_eq!(tensor_size(&[128, 160003584], GGML_TYPE_PUPS_L).unwrap(), 128 * 160003584 / 128 * 28);
        assert_eq!(tensor_size(&[2048, 248320], GGML_TYPE_Q8_0).unwrap(), 2048 * 248320 / 32 * 34);
        assert!(tensor_size(&[], GGML_TYPE_F32).is_err());
        assert!(tensor_size(&[1, 2, 3, 4, 5], GGML_TYPE_F32).is_err());
    }

    #[test]
    fn header_round_trips_through_the_prober() {
        let mut meta = Meta::new();
        meta.push("general.architecture", GgufValue::String("qwen4exp".into())).unwrap();
        meta.push("general.file_type", GgufValue::U32(43)).unwrap();
        meta.push("general.quantization_version", GgufValue::U32(2)).unwrap();
        meta.push("test.u64", GgufValue::U64(23703573157769)).unwrap();
        meta.push("test.i64", GgufValue::I64(-5)).unwrap();
        meta.push("test.f32", GgufValue::F32(1.5)).unwrap();
        meta.push("test.bool", GgufValue::Bool(true)).unwrap();
        meta.push("test.u32_arr", GgufValue::U32Array(vec![11, 11, 10, 0])).unwrap();
        meta.push("test.i32_arr", GgufValue::I32Array(vec![1, 3, 5])).unwrap();
        meta.push("test.u64_arr", GgufValue::U64Array(vec![1, 2, 3])).unwrap();
        meta.push("test.f32_arr", GgufValue::F32Array(vec![-0.5, 0.25])).unwrap();
        meta.push("test.bool_arr", GgufValue::BoolArray(vec![true, false])).unwrap();
        meta.push("test.str_arr", GgufValue::StringArray(vec!["a".into(), "bb".into()])).unwrap();
        assert!(meta.push("general.architecture", GgufValue::String("x".into())).is_err());

        let tensors = vec![
            TensorHeader { name: "a.weight".into(), dims: vec![256], ggml_type: GGML_TYPE_F32 },
            TensorHeader { name: "b.weight".into(), dims: vec![256, 4], ggml_type: GGML_TYPE_BF16 },
            TensorHeader { name: "c.weight".into(), dims: vec![128, 3], ggml_type: GGML_TYPE_PUPS_L },
            TensorHeader { name: "d.weight".into(), dims: vec![512, 2], ggml_type: GGML_TYPE_PUPS_E },
        ];
        let (header, offsets) = encode_header(&meta, &tensors, GGUF_ALIGNMENT).unwrap();
        assert_eq!(header.len() % GGUF_ALIGNMENT as usize, 0);
        assert_eq!(offsets, vec![0, 1024, 3072, 3168]);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini.gguf");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = CountingWriter::new(BufWriter::new(file));
        writer.write_all(&header).unwrap();
        for tensor in &tensors {
            let size = tensor.size().unwrap();
            writer.write_all(&vec![0xABu8; size as usize]).unwrap();
            writer.pad_to_alignment(GGUF_ALIGNMENT).unwrap();
        }
        writer.into_inner().flush().unwrap();

        let parsed = GgufProber::read_header(&path).unwrap();
        assert_eq!(parsed.tensors.len(), 4);
        assert_eq!(parsed.metadata.get("general.architecture").map(String::as_str), Some("qwen4exp"));
        assert_eq!(parsed.metadata.get("general.file_type").map(String::as_str), Some("43"));
        assert_eq!(parsed.metadata.get("test.u64").map(String::as_str), Some("23703573157769"));
        assert_eq!(parsed.metadata.get("test.f32").map(String::as_str), Some("1.5"));
        assert_eq!(parsed.metadata.get("test.bool").map(String::as_str), Some("true"));
        assert_eq!(parsed.int_arrays.get("test.u32_arr"), Some(&vec![11, 11, 10, 0]));
        assert_eq!(parsed.int_arrays.get("test.i32_arr"), Some(&vec![1, 3, 5]));
        assert_eq!(parsed.int_arrays.get("test.u64_arr"), Some(&vec![1, 2, 3]));
        assert_eq!(parsed.tensors[0].dims, vec![256]);
        assert_eq!(parsed.tensors[0].ggml_type, GGML_TYPE_F32);
        assert_eq!(parsed.tensors[0].offset, 0);
        assert_eq!(parsed.tensors[1].dims, vec![256, 4]);
        assert_eq!(parsed.tensors[1].ggml_type, GGML_TYPE_BF16);
        assert_eq!(parsed.tensors[1].offset, 1024);
        assert_eq!(parsed.tensors[2].ggml_type, GGML_TYPE_PUPS_L);
        assert_eq!(parsed.tensors[2].offset, 3072);
        assert_eq!(parsed.tensors[2].size_bytes, 96); // 84 bytes plus padding to 32
        assert_eq!(parsed.tensors[3].ggml_type, GGML_TYPE_PUPS_E);
        assert_eq!(parsed.tensors[3].offset, 3168);
        assert_eq!(parsed.tensors[3].size_bytes, 288); // 280 bytes plus trailing padding
    }

    #[test]
    fn free_space_is_reported_for_an_existing_folder() {
        let dir = tempfile::tempdir().unwrap();
        let free = free_space_bytes(dir.path());
        assert!(free.is_some(), "free space query failed");
        let nested = dir.path().join("missing").join("child");
        assert!(free_space_bytes(&nested).is_some());
    }
}
