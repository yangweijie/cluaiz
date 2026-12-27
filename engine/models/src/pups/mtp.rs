//! Merging the MTP block of a Qwen4-35B-A3B MTP GGUF into an imported model.
//!
//! The upstream MTP file holds one extra block `blk.<layers>.*`, the next-norm
//! tensors under `blk.<layers>.nextn.*`, and copies of `token_embd.weight` and
//! `output.weight`. The merge copies the 30 block tensors with their type and
//! bytes unchanged, skips the two duplicates, and the model becomes one block
//! longer with one next-n layer. The MTP block keeps the dense, unrotated weights
//! of its file, so it is not listed in `prism.hadamard.weight_names`.

use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::pups::gguf_write::{tensor_size, GGML_TYPE_F32, GGML_TYPE_PUPS_E, GGML_TYPE_PUPS_L};
use crate::pups::mapping::{ModelSpec, TensorPlan, TensorSource};

/// Tensors of the MTP block that are merged.
pub const MERGED_TENSORS: usize = 30;

const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT32: u32 = 4;

/// The 30 merged tensors for `spec`: the name under `blk.<layers>.`, `ne` built
/// from the model constants, and the one type a norm must have.
fn expected_tensors(spec: &ModelSpec) -> Vec<(&'static str, Vec<u64>, Option<u32>)> {
    let e = spec.n_embd;
    let head = spec.head_dim;
    let hc = spec.hc_dim();
    let low = spec.hc_low_rank;
    let ff = spec.n_ff_exp;
    let experts = spec.n_expert;
    let index_q = spec.indexer_n_head * spec.indexer_head_dim;
    let index_k = spec.indexer_head_dim;
    let f32 = Some(GGML_TYPE_F32);
    vec![
        ("attn_k", vec![e, spec.n_kv_head * head], None),
        ("attn_k_norm", vec![head], f32),
        ("attn_output", vec![spec.n_head * head, e], None),
        ("attn_q", vec![e, 2 * spec.n_head * head], None),
        ("attn_q_norm", vec![head], f32),
        ("attn_v", vec![e, spec.n_kv_head * head], None),
        ("ffn_down_exps", vec![ff, e, experts], None),
        ("ffn_down_shexp", vec![ff, e], None),
        ("ffn_gate_exps", vec![e, ff, experts], None),
        ("ffn_gate_inp", vec![e, experts], f32),
        ("ffn_gate_inp_shexp", vec![e], f32),
        ("ffn_gate_shexp", vec![e, ff], None),
        ("ffn_up_exps", vec![e, ff, experts], None),
        ("ffn_up_shexp", vec![e, ff], None),
        ("hc_attn_down_inject", vec![hc, low + spec.hc], None),
        ("hc_attn_norm", vec![hc], f32),
        ("hc_attn_up", vec![low, hc], None),
        ("hc_ffn_down_inject", vec![hc, low + spec.hc], None),
        ("hc_ffn_norm", vec![hc], f32),
        ("hc_ffn_up", vec![low, hc], None),
        ("indexer.k_norm", vec![index_k], f32),
        ("indexer.k_proj", vec![e, index_k], None),
        ("indexer.q_norm", vec![index_k], f32),
        ("indexer.q_proj", vec![e, index_q], None),
        ("nextn.eh_proj", vec![2 * e, e], None),
        ("nextn.enorm", vec![e], f32),
        ("nextn.hc_head_down", vec![hc, low], None),
        ("nextn.hc_head_norm", vec![hc], f32),
        ("nextn.hc_head_up", vec![low, hc], None),
        ("nextn.hnorm", vec![hc], f32),
    ]
}

/// The merged tensors of one MTP file, in the order of its tensor table.
#[derive(Debug, Clone)]
pub struct MtpMerge {
    pub path: PathBuf,
    pub plans: Vec<TensorPlan>,
}

/// Reads the header of an MTP GGUF and checks it against the model it is merged into.
pub fn read_mtp(path: &Path, spec: &ModelSpec) -> Result<MtpMerge> {
    let header = Header::read(path)?;
    let shown = path.display();

    let architecture = header
        .architecture
        .as_deref()
        .with_context(|| format!("{shown}: general.architecture is missing"))?;
    // Two companion MTP files exist for this model:
    // - qwen4exp: a full MTP GGUF with 32 tensors and 53 metadata keys;
    // - qwen3next: the standalone 30-tensor `mtp.gguf` with 4 metadata keys, whose bytes are
    //   verbatim from the q4idx base. It has no qwen4exp geometry keys, so the tensor table below
    //   is checked against `spec` instead.
    let compact = match architecture {
        "qwen4exp" => false,
        "qwen3next" => true,
        other => bail!("{shown}: general.architecture {other:?} is not qwen4exp or qwen3next"),
    };
    let layers = spec.n_layer();
    if !compact {
        let check = |key: &str, want: u64| -> Result<()> {
            let want = u32::try_from(want).with_context(|| format!("{key} does not fit the model"))?;
            match header.values.get(key) {
                Some(value) if *value == want => Ok(()),
                Some(value) => bail!("{shown}: {key} is {value}, but the model has {want}"),
                None => bail!("{shown}: {key} is missing"),
            }
        };
        check("qwen4exp.block_count", spec.n_layer() as u64 + 1)?;
        check("qwen4exp.nextn_predict_layers", 1)?;
        check("qwen4exp.embedding_length", spec.n_embd)?;
        check("qwen4exp.attention.head_count", spec.n_head)?;
        check("qwen4exp.attention.head_count_kv", spec.n_kv_head)?;
        check("qwen4exp.attention.key_length", spec.head_dim)?;
        check("qwen4exp.expert_count", spec.n_expert)?;
        check("qwen4exp.expert_feed_forward_length", spec.n_ff_exp)?;
        check("qwen4exp.hyper_connection.count", spec.hc)?;
        check("qwen4exp.hyper_connection.low_rank", spec.hc_low_rank)?;
        check("qwen4exp.attention.indexer.head_count", spec.indexer_n_head)?;
        check("qwen4exp.attention.indexer.key_length", spec.indexer_head_dim)?;
    }

    let prefix = format!("blk.{layers}.");
    let expected = expected_tensors(spec);
    let normalize = |dims: &[u64]| -> Vec<u64> {
        let mut dims = dims.to_vec();
        while dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
        }
        dims
    };
    let expected: Vec<(&'static str, Vec<u64>, Option<u32>)> = expected
        .into_iter()
        .map(|(suffix, dims, required)| (suffix, normalize(&dims), required))
        .collect();
    let by_name: HashMap<&str, (&[u64], Option<u32>)> = expected
        .iter()
        .map(|(suffix, dims, required)| (*suffix, (dims.as_slice(), *required)))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut plans = Vec::with_capacity(MERGED_TENSORS);
    for tensor in &header.tensors {
        // The MTP file repeats the embedding and the output; the model has its own.
        if tensor.name == "token_embd.weight" || tensor.name == "output.weight" {
            continue;
        }
        let suffix = tensor
            .name
            .strip_prefix(&prefix)
            .and_then(|rest| rest.strip_suffix(".weight"))
            .with_context(|| format!("{shown}: tensor {} is not part of the MTP block", tensor.name))?;
        let (dims, required) = *by_name
            .get(suffix)
            .with_context(|| format!("{shown}: unexpected MTP tensor {}", tensor.name))?;
        if !seen.insert(suffix) {
            bail!("{shown}: tensor {} appears twice", tensor.name);
        }
        if tensor.ggml_type == GGML_TYPE_PUPS_E || tensor.ggml_type == GGML_TYPE_PUPS_L {
            bail!("{shown}: tensor {} has a ternary type; MTP weights are dense", tensor.name);
        }
        // An unknown type fails here; the known ones are the standard ggml blocks.
        // The standalone `mtp.gguf` pads every tensor to 4-D with trailing 1s; drop them so the
        // dimensions match the model geometry (the byte size is unchanged).
        let mut actual_dims = tensor.dims.clone();
        while actual_dims.len() > 1 && actual_dims.last() == Some(&1) {
            actual_dims.pop();
        }
        let size = tensor_size(&actual_dims, tensor.ggml_type)
            .with_context(|| format!("{shown}: tensor {}", tensor.name))?;
        if let Some(required) = required {
            if tensor.ggml_type != required {
                bail!(
                    "{shown}: tensor {} has type {}, expected {required}",
                    tensor.name,
                    tensor.ggml_type
                );
            }
        }
        if actual_dims != dims {
            bail!(
                "{shown}: tensor {} has shape {:?}, expected {dims:?}",
                tensor.name,
                actual_dims
            );
        }
        plans.push(TensorPlan {
            name: tensor.name.clone(),
            dims: actual_dims,
            ggml_type: tensor.ggml_type,
            source: TensorSource::MtpCopy {
                path: path.to_path_buf(),
                offset: header.data_start + tensor.offset,
                size,
            },
        });
    }
    if seen.len() != MERGED_TENSORS {
        let missing: Vec<&str> = expected
            .iter()
            .map(|(suffix, _, _)| *suffix)
            .filter(|suffix| !seen.contains(suffix))
            .collect();
        bail!("{shown}: MTP tensors are missing: {missing:?}");
    }
    Ok(MtpMerge {
        path: path.to_path_buf(),
        plans,
    })
}

struct TensorEntry {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

/// What the merge needs from a GGUF header: the UINT32 scalars, the architecture,
/// the tensor table and where the tensor data starts.
struct Header {
    architecture: Option<String>,
    values: HashMap<String, u32>,
    tensors: Vec<TensorEntry>,
    data_start: u64,
}

impl Header {
    fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut reader = Reader { file: BufReader::new(file), pos: 0 };
        if reader.take(4)?[..] != b"GGUF"[..] {
            bail!("{}: not a GGUF file", path.display());
        }
        let version = reader.u32()?;
        if !(2..=3).contains(&version) {
            bail!("{}: GGUF version {version} is not supported", path.display());
        }
        let n_tensors = reader.u64()?;
        let n_kv = reader.u64()?;
        if n_tensors > 10_000 || n_kv > 10_000 {
            bail!("{}: {n_tensors} tensors and {n_kv} keys is not an MTP file", path.display());
        }

        let mut architecture = None;
        let mut values = HashMap::new();
        for _ in 0..n_kv {
            let key = reader.string()?;
            let kind = reader.u32()?;
            if kind == GGUF_TYPE_UINT32 {
                values.insert(key, reader.u32()?);
            } else if kind == GGUF_TYPE_STRING && key == "general.architecture" {
                architecture = Some(reader.string()?);
            } else {
                reader.skip_value(kind, 1)?;
            }
        }
        let alignment = values.get("general.alignment").copied().unwrap_or(32);
        if !alignment.is_power_of_two() || alignment < 32 {
            bail!("{}: general.alignment {alignment} is not a power of two of at least 32", path.display());
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = reader.string()?;
            let n_dims = reader.u32()?;
            if n_dims == 0 || n_dims > 4 {
                bail!("{}: tensor {name} has {n_dims} dimensions", path.display());
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(reader.u64()?);
            }
            let ggml_type = reader.u32()?;
            let offset = reader.u64()?;
            tensors.push(TensorEntry {
                name,
                dims,
                ggml_type,
                offset,
            });
        }
        let data_start = reader.pos.div_ceil(alignment as u64) * alignment as u64;
        Ok(Self {
            architecture,
            values,
            tensors,
            data_start,
        })
    }
}

/// Sequential reader over the header of a GGUF file.
struct Reader {
    file: BufReader<File>,
    pos: u64,
}

impl Reader {
    fn take(&mut self, len: usize) -> Result<Vec<u8>> {
        if len > 256 << 20 {
            bail!("a GGUF value of {len} bytes");
        }
        let mut bytes = vec![0u8; len];
        self.file
            .read_exact(&mut bytes)
            .with_context(|| format!("the GGUF header ends at byte {}", self.pos))?;
        self.pos += len as u64;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        let len = usize::try_from(len).context("a GGUF string length overflows")?;
        String::from_utf8(self.take(len)?).context("a GGUF string is not UTF-8")
    }

    fn skip(&mut self, len: u64) -> Result<()> {
        self.file.seek(SeekFrom::Current(i64::try_from(len).context("GGUF value length overflow")?))?;
        self.pos += len;
        Ok(())
    }

    /// Skips `count` values of GGUF type `kind` (nested arrays included).
    fn skip_value(&mut self, kind: u32, count: u64) -> Result<()> {
        let fixed = match kind {
            0 | 1 | GGUF_TYPE_BOOL => 1,
            2 | 3 => 2,
            GGUF_TYPE_UINT32 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            GGUF_TYPE_STRING => {
                for _ in 0..count {
                    let len = self.u64()?;
                    self.skip(len)?;
                }
                return Ok(());
            }
            GGUF_TYPE_ARRAY => {
                for _ in 0..count {
                    let element = self.u32()?;
                    let elements = self.u64()?;
                    self.skip_value(element, elements)?;
                }
                return Ok(());
            }
            other => bail!("unknown GGUF value type {other}"),
        };
        let bytes = count.checked_mul(fixed).context("GGUF value length overflow")?;
        self.skip(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pups::gguf_write::{
        encode_header, tensor_size, CountingWriter, GgufValue, Meta, TensorHeader, GGML_TYPE_BF16,
        GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q6_K, GGML_TYPE_PUPS_E, GGUF_ALIGNMENT,
    };
    use crate::pups::mapping::write_tensor_data;
    use crate::pups::pack::Pack;
    use crate::pups::test_support::{mini_pack, mini_spec};
    use std::io::Write;

    struct Synthetic {
        _dir: tempfile::TempDir,
        path: PathBuf,
        blobs: HashMap<String, Vec<u8>>,
    }

    /// Writes an MTP file for `spec` with the 30 block tensors and the two duplicates.
    /// `edit` may change one metadata value or one tensor before the file is written.
    fn synthetic_mtp(
        spec: &ModelSpec,
        edit: impl FnOnce(&mut Meta, &mut Vec<(TensorHeader, Vec<u8>)>),
    ) -> Synthetic {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mtp.gguf");
        let mut meta = Meta::new();
        let u32 = |v: u64| GgufValue::U32(v as u32);
        meta.push("general.architecture", GgufValue::String("qwen4exp".into())).unwrap();
        meta.push("general.file_type", GgufValue::U32(2)).unwrap();
        meta.push("qwen4exp.block_count", u32(spec.n_layer() as u64 + 1)).unwrap();
        meta.push("qwen4exp.nextn_predict_layers", u32(1)).unwrap();
        meta.push("qwen4exp.embedding_length", u32(spec.n_embd)).unwrap();
        meta.push("qwen4exp.attention.head_count", u32(spec.n_head)).unwrap();
        meta.push("qwen4exp.attention.head_count_kv", u32(spec.n_kv_head)).unwrap();
        meta.push("qwen4exp.attention.key_length", u32(spec.head_dim)).unwrap();
        meta.push("qwen4exp.expert_count", u32(spec.n_expert)).unwrap();
        meta.push("qwen4exp.expert_feed_forward_length", u32(spec.n_ff_exp)).unwrap();
        meta.push("qwen4exp.hyper_connection.count", u32(spec.hc)).unwrap();
        meta.push("qwen4exp.hyper_connection.low_rank", u32(spec.hc_low_rank)).unwrap();
        meta.push("qwen4exp.attention.indexer.head_count", u32(spec.indexer_n_head)).unwrap();
        meta.push("qwen4exp.attention.indexer.key_length", u32(spec.indexer_head_dim)).unwrap();
        // keys the merge must not copy
        meta.push("tokenizer.chat_template", GgufValue::String("{{ messages }}".into())).unwrap();
        meta.push("tokenizer.ggml.tokens", GgufValue::StringArray(vec!["a".into(), "b".into()])).unwrap();
        meta.push("qwen4exp.attention.recurrent_layers", GgufValue::BoolArray(vec![true, false])).unwrap();

        let mut tensors = Vec::new();
        for (suffix, dims, required) in expected_tensors(spec) {
            // every standard type of the user's MTP file appears once
            let kind = required.unwrap_or(match suffix {
                s if s.starts_with("indexer.") && s.ends_with("proj") => GGML_TYPE_BF16,
                "nextn.eh_proj" => GGML_TYPE_Q6_K,
                _ => GGML_TYPE_Q4_0,
            });
            let size = tensor_size(&dims, kind).unwrap();
            let blob: Vec<u8> = (0..size).map(|i| (i * 7 % 251) as u8).collect();
            tensors.push((
                TensorHeader {
                    name: format!("blk.{}.{suffix}.weight", spec.n_layer()),
                    dims,
                    ggml_type: kind,
                },
                blob,
            ));
        }
        let vocab = [spec.n_embd, spec.vocab_size];
        for (name, kind) in [("token_embd.weight", GGML_TYPE_Q4_0), ("output.weight", GGML_TYPE_Q6_K)] {
            let size = tensor_size(&vocab, kind).unwrap();
            tensors.push((
                TensorHeader { name: name.into(), dims: vocab.to_vec(), ggml_type: kind },
                vec![0xEE; size as usize],
            ));
        }
        edit(&mut meta, &mut tensors);

        let mut blobs = HashMap::new();
        for (tensor, blob) in &tensors {
            blobs.insert(tensor.name.clone(), blob.clone());
        }
        let headers: Vec<TensorHeader> = tensors.iter().map(|(tensor, _)| tensor.clone()).collect();
        let (header, _) = encode_header(&meta, &headers, GGUF_ALIGNMENT).unwrap();
        let file = File::create(&path).unwrap();
        let mut writer = CountingWriter::new(std::io::BufWriter::new(file));
        writer.write_all(&header).unwrap();
        for (_, blob) in &tensors {
            writer.write_all(blob).unwrap();
            writer.pad_to_alignment(GGUF_ALIGNMENT).unwrap();
        }
        writer.into_inner().flush().unwrap();
        Synthetic { _dir: dir, path, blobs }
    }

    #[test]
    fn the_mtp_block_is_read_and_copied_byte_for_byte() {
        let spec = mini_spec();
        let mtp = synthetic_mtp(&spec, |_, _| {});
        let merge = read_mtp(&mtp.path, &spec).unwrap();
        assert_eq!(merge.plans.len(), MERGED_TENSORS);
        assert!(merge.plans.iter().all(|plan| plan.name.starts_with("blk.2.")));

        let pack = Pack::open(mini_pack().dir.path()).unwrap();
        for plan in &merge.plans {
            let mut out = Vec::new();
            assert_eq!(write_tensor_data(&pack, &spec, plan, &mut out).unwrap(), plan.size().unwrap());
            assert_eq!(out, mtp.blobs[&plan.name], "{}", plan.name);
        }
        let by_name = |name: &str| merge.plans.iter().find(|plan| plan.name == name).unwrap();
        assert_eq!(by_name("blk.2.attn_q_norm.weight").ggml_type, GGML_TYPE_F32);
        assert_eq!(by_name("blk.2.indexer.q_proj.weight").ggml_type, GGML_TYPE_BF16);
        assert_eq!(by_name("blk.2.nextn.eh_proj.weight").dims, vec![1024, 512]);
        assert_eq!(by_name("blk.2.hc_attn_down_inject.weight").dims, vec![2048, 260]);
    }

    #[test]
    fn the_compact_qwen3next_mtp_file_is_read_with_padded_dims() {
        let spec = mini_spec();
        let mtp = synthetic_mtp(&spec, |meta, tensors| {
            *meta = Meta::new();
            meta.push("general.architecture", GgufValue::String("qwen3next".into())).unwrap();
            meta.push("general.alignment", GgufValue::U32(32)).unwrap();
            meta.push("qwen3next.nextn_predict_layers", GgufValue::U32(1)).unwrap();
            meta.push("qwen3next.block_count", GgufValue::U32((spec.n_layer() + 1) as u32)).unwrap();
            tensors.retain(|(t, _)| t.name != "token_embd.weight" && t.name != "output.weight");
            for (t, _) in tensors.iter_mut() {
                while t.dims.len() < 4 {
                    t.dims.push(1);
                }
            }
        });
        let merge = read_mtp(&mtp.path, &spec).unwrap();
        assert_eq!(merge.plans.len(), MERGED_TENSORS);
        let pack = Pack::open(mini_pack().dir.path()).unwrap();
        for plan in &merge.plans {
            let mut out = Vec::new();
            assert_eq!(write_tensor_data(&pack, &spec, plan, &mut out).unwrap(), plan.size().unwrap());
            assert_eq!(out, mtp.blobs[&plan.name], "{}", plan.name);
        }
        let enorm = merge.plans.iter().find(|p| p.name == "blk.2.nextn.enorm.weight").unwrap();
        assert_eq!(enorm.dims, vec![spec.n_embd]);
    }

    #[test]
    fn an_mtp_file_that_does_not_match_the_model_is_refused() {
        let spec = mini_spec();

        let mtp = synthetic_mtp(&spec, |meta, _| {
            assert!(meta.remove("qwen4exp.block_count").is_some());
            meta.push("qwen4exp.block_count", GgufValue::U32(40)).unwrap();
        });
        let err = read_mtp(&mtp.path, &spec).unwrap_err().to_string();
        assert!(err.contains("qwen4exp.block_count is 40"), "{err}");

        let mtp = synthetic_mtp(&spec, |_, tensors| {
            tensors.retain(|(tensor, _)| tensor.name != "blk.2.attn_v.weight");
        });
        let err = read_mtp(&mtp.path, &spec).unwrap_err().to_string();
        assert!(err.contains("missing: [\"attn_v\"]"), "{err}");

        let mtp = synthetic_mtp(&spec, |_, tensors| {
            tensors.retain(|(tensor, _)| tensor.name != "output.weight");
            tensors.push((
                TensorHeader { name: "blk.2.self_attn.o_proj.weight".into(), dims: vec![4, 4], ggml_type: GGML_TYPE_F32 },
                vec![0; 64],
            ));
        });
        let err = read_mtp(&mtp.path, &spec).unwrap_err().to_string();
        assert!(err.contains("unexpected MTP tensor blk.2.self_attn.o_proj.weight"), "{err}");

        let mtp = synthetic_mtp(&spec, |_, tensors| {
            for (tensor, _) in tensors.iter_mut() {
                if tensor.name == "blk.2.attn_k.weight" {
                    tensor.ggml_type = GGML_TYPE_PUPS_E;
                }
            }
        });
        let err = read_mtp(&mtp.path, &spec).unwrap_err().to_string();
        assert!(err.contains("ternary type"), "{err}");

        let mtp = synthetic_mtp(&spec, |_, tensors| {
            for (tensor, _) in tensors.iter_mut() {
                if tensor.name == "blk.2.attn_q_norm.weight" {
                    tensor.ggml_type = GGML_TYPE_Q4_0;
                }
            }
        });
        let err = read_mtp(&mtp.path, &spec).unwrap_err().to_string();
        assert!(err.contains("has type 2, expected 0"), "{err}");

        let empty = tempfile::tempdir().unwrap();
        let err = read_mtp(&empty.path().join("missing.gguf"), &spec).unwrap_err().to_string();
        assert!(err.contains("cannot open"), "{err}");
        let not_gguf = empty.path().join("text.gguf");
        std::fs::write(&not_gguf, b"not a gguf file at all").unwrap();
        assert!(read_mtp(&not_gguf, &spec).unwrap_err().to_string().contains("not a GGUF file"));
    }
}
