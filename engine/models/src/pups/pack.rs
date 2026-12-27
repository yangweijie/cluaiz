//! Reading and validating a Pack-of-Pups folder.
//!
//! The folder holds `pack.json`, 11 safetensors files and 128 `lookup/*.tern`
//! files. Only the safetensors headers are read at open time; tensor bytes are
//! read on demand, so a 16 GB pack never sits in memory.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const PACK_FORMAT: &str = "pack-of-pups";
pub const PACK_VERSION: u32 = 2;
pub const EXPECTED_FILES: usize = 11;
pub const EXPECTED_SHAPES: usize = 894;
pub const EXPECTED_EXPERTS: usize = 80;
pub const EXPECTED_LOOKUP: usize = 128;
pub const EXPECTED_LOGICAL_KEYS: usize = 1102;
pub const EXPECTED_Q8: usize = 426;
pub const EXPECTED_NATIVE: usize = 468;
pub const LOOKUP_ROWS: u64 = 1_250_028;
pub const LOOKUP_WIDTH: u64 = 128;

const MAX_HEADER_BYTES: u64 = 1 << 30;

#[derive(Debug, Clone, Deserialize)]
pub struct ExpertsMeta {
    pub codes: String,
    pub scale_group: u32,
    pub step_group: u32,
    pub steps: String,
    pub rotation_block: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PackMeta {
    pub format: String,
    pub version: u32,
    pub files: Vec<String>,
    pub experts: ExpertsMeta,
    pub levels: Vec<f32>,
    pub lookup_shape: Vec<u64>,
    pub lookup: BTreeMap<String, String>,
    pub expert_shapes: BTreeMap<String, Vec<u64>>,
    pub shapes: BTreeMap<String, Vec<u64>>,
    pub signs: BTreeMap<String, Vec<f32>>,
    pub weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    F16,
    Bf16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl Dtype {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I16" => Self::I16,
            "I8" => Self::I8,
            "U64" => Self::U64,
            "U32" => Self::U32,
            "U16" => Self::U16,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            _ => return None,
        })
    }

    pub fn element_size(self) -> u64 {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U64 => "U64",
            Self::U32 => "U32",
            Self::U16 => "U16",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub key: String,
    pub file: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Offset of the tensor data inside the safetensors data area.
    pub begin: u64,
    pub end: u64,
    /// Absolute file offset of the safetensors data area.
    pub data_start: u64,
}

impl TensorRef {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn byte_len(&self) -> u64 {
        self.end - self.begin
    }

    /// Absolute offset of `offset` bytes into this tensor.
    pub fn file_offset(&self, offset: u64) -> u64 {
        self.data_start + self.begin + offset
    }
}

#[derive(Debug, Clone)]
struct FileHeader {
    file_size: u64,
}

#[derive(Debug)]
pub struct Pack {
    pub dir: PathBuf,
    pub meta: PackMeta,
    files: BTreeMap<String, FileHeader>,
    /// Tensor name -> every file that holds it. Expert shard files repeat the
    /// same tensor names, so one name can have several entries.
    index: BTreeMap<String, Vec<TensorRef>>,
}

impl Pack {
    /// Opens the pack folder: reads `pack.json` and every safetensors header.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let meta_path = dir.join("pack.json");
        let text = std::fs::read_to_string(&meta_path)
            .with_context(|| format!("cannot read {}", meta_path.display()))?;
        let meta: PackMeta = serde_json::from_str(&text)
            .with_context(|| format!("cannot parse {}", meta_path.display()))?;

        let mut files = BTreeMap::new();
        let mut index = BTreeMap::new();
        for name in &meta.files {
            let path = dir.join(name);
            let (header, tensors) = read_safetensors_header(&path)?;
            for (key, tensor) in tensors {
                index.entry(key).or_insert_with(Vec::new).push(tensor);
            }
            files.insert(name.clone(), header);
        }

        let pack = Self { dir, meta, files, index };
        pack.validate()?;
        Ok(pack)
    }

    fn validate(&self) -> Result<()> {
        let meta = &self.meta;
        if meta.format != PACK_FORMAT {
            bail!("pack.json: format {:?} is not {:?}", meta.format, PACK_FORMAT);
        }
        if meta.version != PACK_VERSION {
            bail!("pack.json: version {} is not {}", meta.version, PACK_VERSION);
        }
        if meta.files.is_empty() {
            bail!("pack.json: no files");
        }
        let experts = &meta.experts;
        if experts.codes != "ternary, five base-3 digits per byte" {
            bail!("pack.json: unexpected ternary coding {:?}", experts.codes);
        }
        if experts.scale_group != 256 || experts.step_group != 4 {
            bail!(
                "pack.json: expert block scale_group {} step_group {} (expected 256 and 4)",
                experts.scale_group,
                experts.step_group
            );
        }
        if experts.steps != "2-bit" {
            bail!("pack.json: unexpected step coding {:?}", experts.steps);
        }
        if experts.rotation_block != 512 {
            bail!("pack.json: rotation_block {} is not 512", experts.rotation_block);
        }
        if meta.levels.len() != 4 || meta.levels.iter().any(|v| !v.is_finite()) {
            bail!("pack.json: levels must be 4 finite floats");
        }
        if meta.lookup_shape.len() != 2 || meta.lookup_shape[0] == 0 || meta.lookup_shape[1] == 0 {
            bail!("pack.json: lookup_shape {:?} is not [rows, width]", meta.lookup_shape);
        }
        for (width, signs) in &meta.signs {
            let width: u64 = width
                .parse()
                .with_context(|| format!("pack.json: signs key {width:?} is not a width"))?;
            if signs.len() as u64 != width {
                bail!("pack.json: signs[{width}] has {} entries", signs.len());
            }
            if signs.iter().any(|v| *v != 1.0 && *v != -1.0) {
                bail!("pack.json: signs[{width}] contains a value other than -1 or +1");
            }
        }
        // Every logical key is a shape, an expert or a lookup shard, and vice versa.
        for key in meta.weight_map.keys() {
            if !meta.shapes.contains_key(key) && !meta.expert_shapes.contains_key(key) && !meta.lookup.contains_key(key) {
                bail!("pack.json: weight_map key {key} has no shape");
            }
        }
        for key in meta.shapes.keys().chain(meta.expert_shapes.keys()).chain(meta.lookup.keys()) {
            if !meta.weight_map.contains_key(key) {
                bail!("pack.json: {key} is not in weight_map");
            }
        }

        for (key, shape) in &meta.shapes {
            let q = self.unique_tensor(&format!("{key}.q"));
            let s = self.unique_tensor(&format!("{key}.s"));
            match (q, s) {
                (Ok(q), Ok(s)) => {
                    if q.dtype != Dtype::U8 || s.dtype != Dtype::F16 {
                        bail!("{key}: q/s dtypes are {} and {}", q.dtype.name(), s.dtype.name());
                    }
                    let elements: u64 = shape.iter().product();
                    // The published pack stores `.q` flat, one 8-bit value per byte; the
                    // logical shape lives in pack.json only.
                    if q.shape != *shape && q.shape != [elements] {
                        bail!("{key}: q shape {:?} is neither {shape:?} nor flat [{elements}]", q.shape);
                    }
                    if elements % 128 != 0 {
                        bail!("{key}: {elements} values are not a multiple of 128");
                    }
                    if s.elements() != elements / 128 {
                        bail!("{key}: {} scales for {elements} values", s.elements());
                    }
                    if let Some(last) = shape.last() {
                        if last % 128 != 0 {
                            bail!("{key}: row length {last} is not a multiple of 128");
                        }
                    }
                }
                (Err(_), Err(_)) => {
                    let tensor = self.unique_tensor(key).with_context(|| {
                        format!("{key}: neither a native tensor nor a q/s pair")
                    })?;
                    if tensor.shape != *shape {
                        bail!("{key}: tensor shape {:?} differs from shape {:?}", tensor.shape, shape);
                    }
                    if tensor.dtype != Dtype::Bf16 && tensor.dtype != Dtype::I64 {
                        bail!("{key}: native dtype {} is not BF16 or I64", tensor.dtype.name());
                    }
                }
                _ => bail!("{key}: only one of q and s exists"),
            }
        }

        for (key, shape) in &meta.expert_shapes {
            if shape.len() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
                bail!("{key}: expert shape {shape:?} is not [experts, rows, columns]");
            }
            if shape[2] % 256 != 0 {
                bail!("{key}: column count {} is not a multiple of 256", shape[2]);
            }
            self.expert_parts(key)?;
        }

        for (key, relative) in &meta.lookup {
            let path = self.dir.join(relative);
            let size = std::fs::metadata(&path)
                .with_context(|| format!("cannot stat {}", path.display()))?
                .len();
            let layout = self.lookup_layout();
            if size != layout.file_size {
                bail!(
                    "{}: size {size} is not the lookup layout size {}",
                    path.display(),
                    layout.file_size
                );
            }
            if !key.contains("shard_") {
                bail!("lookup key {key} has no shard number");
            }
        }

        Ok(())
    }

    /// The exact Pack-of-Pups contract: file, key and tensor counts and the
    /// lookup shape. Synthetic packs used by unit tests call only `open`.
    pub fn validate_contract(&self) -> Result<()> {
        let meta = &self.meta;
        if meta.files.len() != EXPECTED_FILES {
            bail!("pack.json: {} files, expected {}", meta.files.len(), EXPECTED_FILES);
        }
        if meta.shapes.len() != EXPECTED_SHAPES {
            bail!("pack.json: {} shapes, expected {}", meta.shapes.len(), EXPECTED_SHAPES);
        }
        if meta.expert_shapes.len() != EXPECTED_EXPERTS {
            bail!(
                "pack.json: {} expert shapes, expected {}",
                meta.expert_shapes.len(),
                EXPECTED_EXPERTS
            );
        }
        if meta.lookup.len() != EXPECTED_LOOKUP {
            bail!("pack.json: {} lookup shards, expected {}", meta.lookup.len(), EXPECTED_LOOKUP);
        }
        if meta.weight_map.len() != EXPECTED_LOGICAL_KEYS {
            bail!(
                "pack.json: {} logical keys, expected {}",
                meta.weight_map.len(),
                EXPECTED_LOGICAL_KEYS
            );
        }
        if meta.lookup_shape != [LOOKUP_ROWS, LOOKUP_WIDTH] {
            bail!("pack.json: lookup_shape {:?} is not [{LOOKUP_ROWS}, {LOOKUP_WIDTH}]", meta.lookup_shape);
        }
        for width in [512u64, 2048, 4096] {
            if !meta.signs.contains_key(&width.to_string()) {
                bail!("pack.json: signs[{width}] is missing");
            }
        }
        let mut q8 = 0;
        let mut native = 0;
        for key in meta.shapes.keys() {
            if self.has_unique(&format!("{key}.q")) {
                q8 += 1;
            } else {
                native += 1;
            }
        }
        if q8 != EXPECTED_Q8 || native != EXPECTED_NATIVE {
            bail!("pack.json: {q8} 8-bit and {native} native tensors (expected {EXPECTED_Q8} and {EXPECTED_NATIVE})");
        }
        Ok(())
    }

    pub fn lookup_layout(&self) -> LookupLayout {
        let rows = self.meta.lookup_shape[0];
        let width = self.meta.lookup_shape[1];
        let code_bytes = (rows * width).div_ceil(5);
        LookupLayout {
            rows,
            width,
            code_bytes,
            scale_offset: code_bytes,
            scale_bytes: 2 * rows,
            file_size: code_bytes + 2 * rows,
        }
    }

    /// The expert shards of one key, sorted by shard number and paired with the
    /// `expert-steps` file of the same number.
    pub fn expert_parts(&self, key: &str) -> Result<Vec<ExpertPart>> {
        let shape = self
            .meta
            .expert_shapes
            .get(key)
            .with_context(|| format!("{key}: no expert shape"))?;
        let n = shape[2];
        let total_rows: u64 = shape[..2].iter().product();

        let mut trits = self.shards(key, ".trits")?;
        let mut ratios = self.shards(key, ".ratio")?;
        let trit_indices: Vec<u32> = trits.iter().map(|(i, _)| *i).collect();
        let ratio_indices: Vec<u32> = ratios.iter().map(|(i, _)| *i).collect();
        if trit_indices != ratio_indices {
            bail!("{key}: trits shards {trit_indices:?} differ from ratio shards {ratio_indices:?}");
        }
        if trit_indices != [1, 2, 3, 4] {
            bail!("{key}: expected shards 1..4, got {trit_indices:?}");
        }
        trits.sort_by_key(|(index, _)| *index);
        ratios.sort_by_key(|(index, _)| *index);

        let mut parts = Vec::with_capacity(4);
        let mut rows = 0;
        for ((index, trits_file), (_, ratio_file)) in trits.into_iter().zip(ratios) {
            let shape_ref = self
                .tensor_in(&format!("{key}.shape"), &trits_file)
                .with_context(|| format!("{key}.shape is missing from {trits_file}"))?;
            if shape_ref.dtype != Dtype::I64 || shape_ref.elements() != 2 {
                bail!("{key}.shape: expected I64[2], got {} {:?}", shape_ref.dtype.name(), shape_ref.shape);
            }
            let bytes = self.read_raw_in(&format!("{key}.shape"), &trits_file, 0, 16)?;
            let o = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let n_part = i64::from_le_bytes(bytes[8..16].try_into().unwrap());
            if o <= 0 {
                bail!("{key}: shard {index} has {o} rows");
            }
            if n_part as u64 != n {
                bail!("{key}: shard {index} has {n_part} columns, expected {n}");
            }
            rows += o as u64;
            parts.push(ExpertPart {
                index,
                trits_file,
                ratio_file,
                rows: o as u64,
                columns: n,
            });
        }
        if rows != total_rows {
            bail!("{key}: parts have {rows} rows, expected {total_rows}");
        }
        Ok(parts)
    }

    fn shards(&self, key: &str, suffix: &str) -> Result<Vec<(u32, String)>> {
        let name = format!("{key}{suffix}");
        let tensors = self
            .index
            .get(&name)
            .with_context(|| format!("{name} is missing"))?;
        let mut found: Vec<(u32, String)> = tensors
            .iter()
            .map(|tensor| {
                let index = shard_index(&tensor.file)
                    .with_context(|| format!("{name}: cannot read a shard number from {}", tensor.file))?;
                Ok((index, tensor.file.clone()))
            })
            .collect::<Result<_>>()?;
        if found.is_empty() {
            bail!("{name} is missing");
        }
        found.sort_by_key(|(index, _)| *index);
        Ok(found)
    }

    pub fn tensor(&self, key: &str) -> Result<&TensorRef> {
        self.unique_tensor(key)
    }

    /// True when exactly one file holds this tensor name.
    pub fn has_unique(&self, key: &str) -> bool {
        matches!(self.index.get(key).map(Vec::as_slice), Some([_]))
    }

    fn unique_tensor(&self, key: &str) -> Result<&TensorRef> {
        match self.index.get(key).map(Vec::as_slice) {
            Some([tensor]) => Ok(tensor),
            Some(tensors) => bail!("{key} exists in {} files", tensors.len()),
            None => bail!("{key} is missing from the pack"),
        }
    }

    /// Byte length of a tensor in one specific file.
    pub fn tensor_len_in(&self, key: &str, file: &str) -> Result<u64> {
        Ok(self.tensor_in(key, file)?.byte_len())
    }

    fn tensor_in(&self, key: &str, file: &str) -> Result<&TensorRef> {
        self.index
            .get(key)
            .and_then(|tensors| tensors.iter().find(|tensor| tensor.file == file))
            .with_context(|| format!("{key} is missing from {file}"))
    }

    pub fn open_file(&self, name: &str) -> Result<File> {
        let header = self
            .files
            .get(name)
            .with_context(|| format!("{name} is not in pack.json files"))?;
        let path = self.dir.join(name);
        let file = File::open(&path).with_context(|| format!("cannot open {}", path.display()))?;
        let size = file.metadata()?.len();
        if size != header.file_size {
            bail!("{} changed size while importing ({size} != {})", path.display(), header.file_size);
        }
        Ok(file)
    }

    /// Reads `len` raw bytes at `offset` inside one tensor.
    pub fn read_raw(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        let tensor = self.tensor(key)?;
        self.read_tensor(tensor, offset, len)
    }

    /// Reads a tensor of one specific file (expert shard files repeat names).
    pub fn read_raw_in(&self, key: &str, file: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        let tensor = self.tensor_in(key, file)?;
        self.read_tensor(tensor, offset, len)
    }

    fn read_tensor(&self, tensor: &TensorRef, offset: u64, len: u64) -> Result<Vec<u8>> {
        let key = &tensor.key;
        if offset.checked_add(len).map_or(true, |end| end > tensor.byte_len()) {
            bail!(
                "{key}: byte range {offset}+{len} outside {} bytes",
                tensor.byte_len()
            );
        }
        let mut file = self.open_file(&tensor.file)?;
        file.seek(SeekFrom::Start(tensor.file_offset(offset)))?;
        let mut out = vec![0u8; len as usize];
        file.read_exact(&mut out)
            .with_context(|| format!("{key}: short read at {offset}+{len}"))?;
        Ok(out)
    }

    /// Reads a whole tensor.
    pub fn read_all(&self, key: &str) -> Result<Vec<u8>> {
        let tensor = self.tensor(key)?;
        let len = tensor.byte_len();
        self.read_tensor(tensor, 0, len)
    }
}

#[derive(Debug, Clone)]
pub struct ExpertPart {
    pub index: u32,
    pub trits_file: String,
    pub ratio_file: String,
    pub rows: u64,
    pub columns: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct LookupLayout {
    pub rows: u64,
    pub width: u64,
    pub code_bytes: u64,
    pub scale_offset: u64,
    pub scale_bytes: u64,
    pub file_size: u64,
}

pub fn shard_index(name: &str) -> Option<u32> {
    let rest = name.strip_suffix(".safetensors")?;
    let (prefix, total) = rest.rsplit_once("-of-")?;
    let (_, index) = prefix.rsplit_once('-')?;
    let index: u32 = index.parse().ok()?;
    let total: u32 = total.parse().ok()?;
    ((1..=total).contains(&index)).then_some(index)
}

#[derive(Debug, Clone)]
struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

impl<'de> Deserialize<'de> for RawTensor {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Entry {
            dtype: String,
            shape: Vec<u64>,
            data_offsets: [u64; 2],
        }
        let entry = Entry::deserialize(deserializer)?;
        Ok(Self {
            dtype: entry.dtype,
            shape: entry.shape,
            data_offsets: entry.data_offsets,
        })
    }
}

fn read_safetensors_header(path: &Path) -> Result<(FileHeader, Vec<(String, TensorRef)>)> {
    let file_size = std::fs::metadata(path)
        .with_context(|| format!("cannot stat {}", path.display()))?
        .len();
    let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut length = [0u8; 8];
    file.read_exact(&mut length)
        .with_context(|| format!("{}: shorter than 8 bytes", path.display()))?;
    let header_bytes = u64::from_le_bytes(length);
    if header_bytes > MAX_HEADER_BYTES || 8 + header_bytes > file_size {
        bail!("{}: header length {header_bytes} exceeds file size {file_size}", path.display());
    }
    let mut blob = vec![0u8; header_bytes as usize];
    file.read_exact(&mut blob)?;
    let mut map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&blob)
        .with_context(|| format!("{}: cannot parse the safetensors header", path.display()))?;
    map.remove("__metadata__");

    let data_start = 8 + header_bytes;
    let data_size = file_size - data_start;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_string();

    let mut tensors = Vec::with_capacity(map.len());
    for (key, value) in map {
        let raw: RawTensor = serde_json::from_value(value)
            .with_context(|| format!("{}: cannot parse tensor {key}", path.display()))?;
        let dtype = Dtype::parse(&raw.dtype)
            .with_context(|| format!("{}: {key}: unknown dtype {}", path.display(), raw.dtype))?;
        let [begin, end] = raw.data_offsets;
        let elements: u64 = raw.shape.iter().product();
        let want = elements * dtype.element_size();
        if end < begin || end - begin != want {
            bail!(
                "{}: {key}: {} bytes for {:?} {}",
                path.display(),
                end.saturating_sub(begin),
                raw.shape,
                raw.dtype
            );
        }
        if end > data_size {
            bail!("{}: {key}: data_offsets {begin}..{end} outside {data_size}", path.display());
        }
        tensors.push((
            key.clone(),
            TensorRef {
                key,
                file: file_name.clone(),
                dtype,
                shape: raw.shape,
                begin,
                end,
                data_start,
            },
        ));
    }
    Ok((
        FileHeader { file_size },
        tensors,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pups::test_support::{mini_pack_dir, write_safetensors};

    #[test]
    fn pack_opens_and_indexes_a_synthetic_folder() {
        let dir = mini_pack_dir();
        let pack = Pack::open(dir.path()).unwrap();
        assert_eq!(pack.meta.format, PACK_FORMAT);
        assert_eq!(
            pack.meta.weight_map.len(),
            pack.meta.shapes.len() + pack.meta.expert_shapes.len() + pack.meta.lookup.len()
        );
        assert_eq!(pack.meta.lookup.len(), 2);
        // (n_embd, n_ff_exp) = (512, 512) in the mini spec: 262,144 8-bit values, 2,048 scales.
        let key = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight";
        let tensor = pack.tensor(&format!("{key}.q")).unwrap();
        assert_eq!(tensor.dtype, Dtype::U8);
        // The header is flat; the logical shape is in pack.json.
        assert_eq!(tensor.shape, vec![512 * 512]);
        assert_eq!(pack.meta.shapes[key], vec![512, 512]);
        assert_eq!(tensor.byte_len(), 512 * 512);
        assert_eq!(pack.tensor(&format!("{key}.s")).unwrap().shape, vec![2048]);
        let raw = pack.read_raw(&format!("{key}.q"), 10, 4).unwrap();
        assert_eq!(raw.len(), 4);
        assert!(pack.read_raw(&format!("{key}.q"), 0, 512 * 512 + 1).is_err());

        // One expert, 512 rows of 512 columns, split into four parts of 128 rows.
        let parts = pack.expert_parts("model.language_model.layers.0.mlp.experts.down_proj").unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts.iter().map(|p| p.rows).collect::<Vec<_>>(), vec![128, 128, 128, 128]);
        assert_eq!(parts.iter().map(|p| p.index).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
        assert_eq!(parts[0].columns, 512);
    }

    #[test]
    fn pack_rejects_a_wrong_format_or_missing_tensor() {
        let dir = mini_pack_dir();
        let meta_path = dir.path().join("pack.json");
        let text = std::fs::read_to_string(&meta_path).unwrap();
        std::fs::write(&meta_path, text.replace("\"pack-of-pups\"", "\"something-else\"")).unwrap();
        let err = Pack::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("format"), "{err}");

        let dir = mini_pack_dir();
        std::fs::remove_file(dir.path().join("shared.safetensors")).unwrap();
        assert!(Pack::open(dir.path()).is_err());

        let dir = mini_pack_dir();
        let meta_path = dir.path().join("pack.json");
        let mut meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        meta["weight_map"].as_object_mut().unwrap().insert(
            "model.language_model.layers.0.unknown".into(),
            serde_json::json!("shared.safetensors"),
        );
        std::fs::write(&meta_path, serde_json::to_string(&meta).unwrap()).unwrap();
        assert!(Pack::open(dir.path()).is_err());
    }

    #[test]
    fn shard_numbers_are_read_from_file_names() {
        assert_eq!(shard_index("experts-00003-of-00004.safetensors"), Some(3));
        assert_eq!(shard_index("expert-steps-00001-of-00004.safetensors"), Some(1));
        assert_eq!(shard_index("shared.safetensors"), None);
        assert_eq!(shard_index("experts-00004-of-00004.safetensors"), Some(4));
        assert_eq!(shard_index("experts-00005-of-00004.safetensors"), None);
    }

    #[test]
    fn safetensors_header_rejects_an_inconsistent_byte_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.safetensors");
        write_safetensors(
            &path,
            &[("x".to_string(), "U8", vec![4], vec![1, 2, 3, 4])],
        );
        // Rewrite the header with a wrong byte count.
        let mut bytes = std::fs::read(&path).unwrap();
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let text = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap().replace("\"shape\":[4]", "\"shape\":[8]");
        let new_header = text.as_bytes();
        let mut rebuilt = Vec::new();
        rebuilt.extend((new_header.len() as u64).to_le_bytes());
        rebuilt.extend(new_header);
        rebuilt.extend(&bytes[8 + header_len..]);
        bytes = rebuilt;
        std::fs::write(&path, bytes).unwrap();
        assert!(read_safetensors_header(&path).is_err());
    }
}
