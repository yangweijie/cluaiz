//! Pack-of-Pups (LoyalAI ternary Qwen4-35B-A3B pack) to QWEN4EXP GGUF importer.
//!
//! Entry point: [`import_pack`]. The importer reads `pack.json`, the safetensors
//! headers, `config.json` and the tokenizer files, plans the 922 output tensors,
//! writes a single GGUF v3 file to a temporary name and renames it when complete.
//! Tensor bytes are streamed, never buffered whole.
//!
//! Unit tests use only synthetic packs and GGUF files; the real pack and the
//! golden vectors are checked by `scratch/pack-of-pups/tools/check_gguf_parity.py`.

pub mod decode;
pub mod gguf_write;
pub mod kv;
pub mod mapping;
pub mod mtp;
pub mod pack;
pub mod tokenizer;

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::pups::gguf_write::{Meta, TensorHeader, GGUF_ALIGNMENT};
use crate::pups::mapping::{Counts, TensorPlan};
use crate::pups::pack::Pack;

pub struct ImportOptions {
    pub pack_dir: PathBuf,
    /// Folder that receives `<id>.gguf` (the model's own folder).
    pub out_dir: PathBuf,
    pub id: String,
    pub overwrite: bool,
    /// Optional MTP GGUF: its MTP block is merged into the model.
    pub mtp: Option<PathBuf>,
    /// Set to stop the import between two tensors; the partial file is removed.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Called after each tensor with `(bytes_written, total_bytes)`.
    pub progress: Option<Box<dyn FnMut(u64, u64) + Send>>,
}

#[derive(Debug, Clone)]
pub struct ImportReport {
    pub gguf_path: PathBuf,
    pub tensor_count: usize,
    pub tensor_bytes: u64,
    pub total_bytes: u64,
    pub elapsed_secs: f64,
}

/// An id is the name of the model's folder and file: no separator, no `:` (a drive or a stream)
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id != "." && id != ".." && !id.contains(['/', '\\', ':'])
}

/// The id an import gets when the caller names none
pub const DEFAULT_IMPORT_ID: &str = "pups-qwen4-35b-a3b";

const EXTRA_FREE_BYTES: u64 = 2 << 30;

/// The root cause of an import error that a caller may tell apart: the model's file is there
/// already, and the import does not replace it without `overwrite`
#[derive(Debug)]
pub struct ModelExists(pub PathBuf);

impl std::fmt::Display for ModelExists {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} already exists (use overwrite to replace it)", self.0.display())
    }
}

impl std::error::Error for ModelExists {}

/// The root cause of an import error that a caller may tell apart: the cancel flag was set.
/// The partial file is removed
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("import cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// What [`import_to_vault`] added to the model registry.
#[derive(Debug, Clone)]
pub struct ImportedModel {
    pub report: ImportReport,
    pub model_id: String,
}

/// Imports one Pack-of-Pups folder into the session's model folder and registers the model,
/// so the chat pipeline lists it under `id`: `<models>/chat/<id>/<id>.gguf`.
pub fn import_to_vault(
    pack_dir: PathBuf,
    id: &str,
    mtp: Option<PathBuf>,
    overwrite: bool,
    cancel: Option<Arc<AtomicBool>>,
    progress: Option<Box<dyn FnMut(u64, u64) + Send>>,
) -> Result<ImportedModel> {
    let out_dir = crate::registry::ModelVault::session_dir().join(id);
    let report = import_pack(ImportOptions {
        pack_dir,
        out_dir: out_dir.clone(),
        id: id.to_string(),
        overwrite,
        mtp,
        cancel,
        progress,
    })?;
    let file_name = format!("{id}.gguf");
    let entry = crate::registry::InstalledStateRegistry::entry_for_folder("chat", &out_dir, Some(&file_name), "")
        .with_context(|| format!("{} holds no {file_name}", out_dir.display()))?;
    crate::registry::InstalledStateRegistry::register_model(entry)
        .map_err(|error| anyhow::anyhow!("cannot register model {id}: {error}"))?;
    Ok(ImportedModel {
        report,
        model_id: id.to_string(),
    })
}

/// Imports one Pack-of-Pups folder into `<out_dir>/<id>.gguf`.
pub fn import_pack(options: ImportOptions) -> Result<ImportReport> {
    let started = Instant::now();
    let ImportOptions {
        pack_dir,
        out_dir,
        id,
        overwrite,
        mtp,
        cancel,
        mut progress,
    } = options;
    if !valid_id(&id) {
        bail!("invalid model id {id:?}");
    }

    let pack = Pack::open(&pack_dir)?;
    pack.validate_contract()?;
    let config = kv::ConfigMeta::from_dir(&pack_dir)?;
    let spec = config.spec()?;
    let tokenizer = tokenizer::TokenizerMeta::from_dir(&pack_dir, config.bos_token_id())?;
    let mut plans = mapping::plan(&pack, &spec)?;
    let expected = mapping::expected_counts(&spec)?;
    let actual = count_plans(&plans);
    if actual != expected {
        bail!(
            "planned {} tensors (q8 {}, native {}, experts {}, lookup {}), expected {} (q8 {}, native {}, experts {}, lookup {})",
            actual.total(),
            actual.q8,
            actual.native,
            actual.experts,
            actual.lookup,
            expected.total(),
            expected.q8,
            expected.native,
            expected.experts,
            expected.lookup
        );
    }
    if plans.len() != mapping::EXPECTED_OUTPUT_TENSORS
        || actual
            != (Counts {
                q8: mapping::EXPECTED_OUTPUT_Q8,
                native: mapping::EXPECTED_OUTPUT_NATIVE,
                experts: mapping::EXPECTED_OUTPUT_EXPERTS,
                lookup: mapping::EXPECTED_OUTPUT_LOOKUP,
            })
    {
        bail!("import plan has {} tensors, expected {}", plans.len(), mapping::EXPECTED_OUTPUT_TENSORS);
    }
    // The MTP block goes last, with the type and bytes of its own file.
    let mtp_tensors = match &mtp {
        Some(path) => mtp::read_mtp(path, &spec)?.plans,
        None => Vec::new(),
    };
    plans.extend(mtp_tensors);

    let mut meta = Meta::new();
    config.push_kv(&mut meta, &pack, mtp.is_some())?;
    tokenizer.push_kv(&mut meta)?;

    let headers: Vec<TensorHeader> = plans
        .iter()
        .map(|plan| TensorHeader {
            name: plan.name.clone(),
            dims: plan.dims.clone(),
            ggml_type: plan.ggml_type,
        })
        .collect();
    let (header_bytes, _) = gguf_write::encode_header(&meta, &headers, GGUF_ALIGNMENT)?;
    let tensor_bytes: u64 = plans
        .iter()
        .map(|plan| plan.size())
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum();
    let padded_tensor_bytes: u64 = plans
        .iter()
        .map(|plan| plan.size().map(|size| gguf_write::align_up(size, GGUF_ALIGNMENT)))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum();
    let total_bytes = header_bytes.len() as u64 + padded_tensor_bytes;

    preflight_space(&out_dir, total_bytes)?;

    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("cannot create {}", out_dir.display()))?;
    let final_path = out_dir.join(format!("{id}.gguf"));
    let tmp_path = out_dir.join(format!("{id}.gguf.tmp"));
    if final_path.exists() && !overwrite {
        return Err(ModelExists(final_path).into());
    }
    if tmp_path.exists() {
        std::fs::remove_file(&tmp_path)
            .with_context(|| format!("cannot remove {}", tmp_path.display()))?;
    }

    let result = write_gguf(
        &pack,
        &spec,
        &plans,
        &header_bytes,
        &tmp_path,
        tensor_bytes,
        cancel.as_deref(),
        &mut progress,
    );
    if let Err(error) = result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(error);
    }
    std::fs::rename(&tmp_path, &final_path)
        .with_context(|| format!("cannot rename {} to {}", tmp_path.display(), final_path.display()))?;

    Ok(ImportReport {
        gguf_path: final_path,
        tensor_count: plans.len(),
        tensor_bytes,
        total_bytes,
        elapsed_secs: started.elapsed().as_secs_f64(),
    })
}

fn count_plans(plans: &[TensorPlan]) -> Counts {
    let mut counts = Counts {
        q8: 0,
        native: 0,
        experts: 0,
        lookup: 0,
    };
    for plan in plans {
        match plan.ggml_type {
            gguf_write::GGML_TYPE_Q8_0 => counts.q8 += 1,
            gguf_write::GGML_TYPE_PUPS_E => counts.experts += 1,
            gguf_write::GGML_TYPE_PUPS_L => counts.lookup += 1,
            _ => counts.native += 1,
        }
    }
    counts
}

fn preflight_space(out_dir: &std::path::Path, need_bytes: u64) -> Result<()> {
    let free = gguf_write::free_space_bytes(out_dir)
        .with_context(|| format!("cannot read free disk space for {}", out_dir.display()))?;
    let required = need_bytes.saturating_add(EXTRA_FREE_BYTES);
    if free < required {
        bail!(
            "not enough free disk space in {}: {free} bytes free, {required} needed ({} for the file plus 2 GiB margin)",
            out_dir.display(),
            need_bytes
        );
    }
    Ok(())
}

fn write_gguf(
    pack: &Pack,
    spec: &mapping::ModelSpec,
    plans: &[TensorPlan],
    header_bytes: &[u8],
    path: &std::path::Path,
    tensor_bytes: u64,
    cancel: Option<&AtomicBool>,
    progress: &mut Option<Box<dyn FnMut(u64, u64) + Send>>,
) -> Result<()> {
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut writer = gguf_write::CountingWriter::new(BufWriter::with_capacity(1 << 20, file));
    writer.write_all(header_bytes)?;
    let mut done = 0u64;
    for plan in plans {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(Cancelled.into());
        }
        mapping::write_tensor_data(pack, spec, plan, &mut writer)?;
        writer.pad_to_alignment(GGUF_ALIGNMENT)?;
        done += plan.size()?;
        if let Some(callback) = progress.as_mut() {
            callback(done, tensor_bytes);
        }
    }
    let buffered = writer.into_inner();
    let mut file = buffered
        .into_inner()
        .map_err(|error| error.into_error())
        .context("cannot flush the GGUF file")?;
    use std::io::Write;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_support {
    #![allow(dead_code)]

    use crate::pups::decode::{f32_to_bf16_bits, pack_ternary};
    use crate::pups::mapping::{LayerKind, ModelSpec};
    use serde_json::{json, Map, Value};
    use std::path::Path;

    pub type Tensor = (String, &'static str, Vec<u64>, Vec<u8>);

    /// Writes a minimal safetensors file: 8-byte header length, JSON header, data.
    pub fn write_safetensors(path: &Path, tensors: &[Tensor]) {
        let mut header = Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let begin = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [begin, end],
                }),
            );
        }
        let header_text = Value::Object(header).to_string();
        let mut out = Vec::new();
        out.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
        out.extend_from_slice(header_text.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    pub fn mini_spec() -> ModelSpec {
        ModelSpec {
            layers: vec![LayerKind::Linear, LayerKind::Full],
            vocab_size: 256,
            n_embd: 512,
            head_dim: 64,
            n_head: 2,
            n_kv_head: 1,
            gdn_k_heads: 2,
            gdn_v_heads: 4,
            gdn_head_dim: 128,
            hc: 4,
            hc_low_rank: 256,
            n_expert: 1,
            n_ff_exp: 512,
            indexer_n_head: 2,
            indexer_head_dim: 64,
            lookup_rows: 8,
            lookup_width: 128,
            lookup_shards: 2,
            ple_layer: 0,
        }
    }

    pub struct MiniPack {
        pub dir: tempfile::TempDir,
        pub spec: ModelSpec,
    }

    fn bf16_bytes(elements: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(elements * 2);
        for i in 0..elements {
            let value = 0.5f32 + (((i + seed) % 9) as f32) * 0.25;
            out.extend_from_slice(&f32_to_bf16_bits(value).to_le_bytes());
        }
        out
    }

    fn q8_bytes(elements: usize) -> Vec<u8> {
        (0..elements).map(|i| ((i * 37 + 11) % 255) as u8).collect()
    }

    fn f16_scale_bytes(groups: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(groups * 2);
        for i in 0..groups {
            let bits: u16 = if (i + seed) % 2 == 0 { 0x3C00 } else { 0x3800 };
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    struct Builder {
        shapes: Map<String, Value>,
        shared: Vec<Tensor>,
        small: Vec<Tensor>,
        expert_files: Vec<Vec<Tensor>>,
        step_files: Vec<Vec<Tensor>>,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                shapes: Map::new(),
                shared: Vec::new(),
                small: Vec::new(),
                expert_files: (0..4).map(|_| Vec::new()).collect(),
                step_files: (0..4).map(|_| Vec::new()).collect(),
            }
        }

        fn q8(&mut self, key: &str, shape: Vec<u64>) {
            self.shapes.insert(key.to_string(), json!(shape));
            let elements: u64 = shape.iter().product();
            // Like the published pack: `.q` is flat, the logical shape is in pack.json only.
            self.shared.push((
                format!("{key}.q"),
                "U8",
                vec![elements],
                q8_bytes(elements as usize),
            ));
            self.shared.push((
                format!("{key}.s"),
                "F16",
                vec![elements / 128],
                f16_scale_bytes((elements / 128) as usize, shape[0] as usize),
            ));
        }

        fn bf16(&mut self, key: &str, shape: Vec<u64>) {
            self.shapes.insert(key.to_string(), json!(shape));
            let elements: u64 = shape.iter().product();
            let data = bf16_bytes(elements as usize, shape[0] as usize);
            self.shared.push((key.to_string(), "BF16", shape, data));
        }

        fn i64(&mut self, key: &str, values: &[i64]) {
            self.shapes.insert(key.to_string(), json!([values.len()]));
            let mut bytes = Vec::with_capacity(values.len() * 8);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            self.small.push((key.to_string(), "I64", vec![values.len() as u64], bytes));
        }
    }

    pub fn mini_pack() -> MiniPack {
        mini_pack_with(mini_spec())
    }

    /// A synthetic pack laid out for `spec`: two trunk layers, one expert, small rows.
    pub fn mini_pack_with(spec: ModelSpec) -> MiniPack {
        let dir = tempfile::tempdir().unwrap();
        let mut expert_shapes: Map<String, Value> = Map::new();
        let mut lookup: Map<String, Value> = Map::new();
        let mut b = Builder::new();

        let hc_dim = spec.hc_dim();
        let vocab = spec.vocab_size;
        b.q8("lm_head.weight", vec![vocab, spec.n_embd]);
        b.q8("model.language_model.embed_tokens.weight", vec![vocab, spec.n_embd]);
        b.bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", vec![hc_dim]);
        b.q8(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            vec![spec.hc_low_rank, hc_dim],
        );
        b.q8(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            vec![hc_dim, spec.hc_low_rank],
        );

        for layer in 0..spec.layers.len() as u64 {
            let base = format!("model.language_model.layers.{layer}");
            b.bf16(&format!("{base}.attn_hyper_connection.hc_norm.weight"), vec![hc_dim]);
            b.q8(
                &format!("{base}.attn_hyper_connection.input_mix_weight_down.weight"),
                vec![spec.hc_low_rank, hc_dim],
            );
            b.bf16(
                &format!("{base}.attn_hyper_connection.block_inject_weight.weight"),
                vec![spec.hc, hc_dim],
            );
            b.q8(
                &format!("{base}.attn_hyper_connection.input_mix_weight_up.weight"),
                vec![hc_dim, spec.hc_low_rank],
            );
            b.bf16(&format!("{base}.mlp_hyper_connection.hc_norm.weight"), vec![hc_dim]);
            b.q8(
                &format!("{base}.mlp_hyper_connection.input_mix_weight_down.weight"),
                vec![spec.hc_low_rank, hc_dim],
            );
            b.bf16(
                &format!("{base}.mlp_hyper_connection.block_inject_weight.weight"),
                vec![spec.hc, hc_dim],
            );
            b.q8(
                &format!("{base}.mlp_hyper_connection.input_mix_weight_up.weight"),
                vec![hc_dim, spec.hc_low_rank],
            );
            b.bf16(&format!("{base}.mlp.gate.weight"), vec![spec.n_expert, spec.n_embd]);
            b.bf16(&format!("{base}.mlp.shared_expert_gate.weight"), vec![1, spec.n_embd]);
            b.q8(
                &format!("{base}.mlp.shared_expert.gate_proj.weight"),
                vec![spec.n_ff_exp, spec.n_embd],
            );
            b.q8(
                &format!("{base}.mlp.shared_expert.up_proj.weight"),
                vec![spec.n_ff_exp, spec.n_embd],
            );
            b.q8(
                &format!("{base}.mlp.shared_expert.down_proj.weight"),
                vec![spec.n_embd, spec.n_ff_exp],
            );

            match spec.layers[layer as usize] {
                LayerKind::Linear => {
                    b.q8(&format!("{base}.linear_attn.in_proj_qkv.weight"), vec![spec.conv_dim(), spec.n_embd]);
                    b.q8(&format!("{base}.linear_attn.in_proj_z.weight"), vec![spec.value_dim(), spec.n_embd]);
                    b.bf16(&format!("{base}.linear_attn.in_proj_b.weight"), vec![spec.gdn_v_heads, spec.n_embd]);
                    b.bf16(&format!("{base}.linear_attn.in_proj_a.weight"), vec![spec.gdn_v_heads, spec.n_embd]);
                    b.bf16(&format!("{base}.linear_attn.A_log"), vec![spec.gdn_v_heads]);
                    b.bf16(&format!("{base}.linear_attn.dt_bias"), vec![spec.gdn_v_heads]);
                    b.bf16(&format!("{base}.linear_attn.conv1d.weight"), vec![spec.conv_dim(), 1, 4]);
                    b.q8(&format!("{base}.linear_attn.out_proj.weight"), vec![spec.n_embd, spec.value_dim()]);
                    b.bf16(&format!("{base}.linear_attn.norm.weight"), vec![spec.gdn_head_dim]);
                }
                LayerKind::Full => {
                    b.q8(
                        &format!("{base}.self_attn.q_proj.weight"),
                        vec![2 * spec.n_head * spec.head_dim, spec.n_embd],
                    );
                    b.bf16(&format!("{base}.self_attn.q_norm.weight"), vec![spec.head_dim]);
                    b.q8(
                        &format!("{base}.self_attn.k_proj.weight"),
                        vec![spec.n_kv_head * spec.head_dim, spec.n_embd],
                    );
                    b.bf16(&format!("{base}.self_attn.k_norm.weight"), vec![spec.head_dim]);
                    b.q8(
                        &format!("{base}.self_attn.v_proj.weight"),
                        vec![spec.n_kv_head * spec.head_dim, spec.n_embd],
                    );
                    b.q8(
                        &format!("{base}.self_attn.o_proj.weight"),
                        vec![spec.n_embd, spec.n_head * spec.head_dim],
                    );
                    let q_rows = spec.indexer_n_head * spec.indexer_head_dim;
                    b.q8(
                        &format!("{base}.self_attn.indexer.index_qk_proj.weight"),
                        vec![q_rows + spec.indexer_head_dim, spec.n_embd],
                    );
                    b.bf16(
                        &format!("{base}.self_attn.indexer.q_layernorm.weight"),
                        vec![spec.indexer_head_dim],
                    );
                    b.bf16(
                        &format!("{base}.self_attn.indexer.k_layernorm.weight"),
                        vec![spec.indexer_head_dim],
                    );
                }
            }

            if layer == spec.ple_layer {
                b.q8(&format!("{base}.ple.key_proj.weight"), vec![hc_dim, spec.n_embd]);
                b.q8(&format!("{base}.ple.value_proj.weight"), vec![spec.n_embd, spec.n_embd]);
                b.bf16(&format!("{base}.ple.norm_key.weight"), vec![hc_dim]);
                b.bf16(&format!("{base}.ple.norm_query.weight"), vec![hc_dim]);
                b.bf16(&format!("{base}.ple.norm_conv.weight"), vec![hc_dim]);
                b.bf16(&format!("{base}.ple.conv1d.weight"), vec![hc_dim, 1, 4]);
                b.i64(
                    &format!("{base}.ple.ple_embedding.layer_multipliers"),
                    &[23703573157769, 20109073645365, 8052911324071],
                );
                b.i64(
                    &format!("{base}.ple.ple_embedding.ngram_heads_offsets"),
                    &[
                        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
                        150002747,
                    ],
                );
                b.i64(
                    &format!("{base}.ple.ple_embedding.ngram_heads_vocab_sizes"),
                    &[
                        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169,
                        10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271,
                        10000303, 10000339,
                    ],
                );
            }
        }

        // Experts: two keys per layer, four row shards each.
        for layer in 0..spec.layers.len() as u64 {
            for (tail, shape) in [
                (
                    "mlp.experts.down_proj",
                    vec![spec.n_expert, spec.n_embd, spec.n_ff_exp],
                ),
                (
                    "mlp.experts.gate_up_proj",
                    vec![spec.n_expert, 2 * spec.n_ff_exp, spec.n_embd],
                ),
            ] {
                let key = format!("model.language_model.layers.{layer}.{tail}");
                expert_shapes.insert(key.clone(), json!(shape));
                let total_rows = shape[0] * shape[1];
                let columns = shape[2];
                assert_eq!(total_rows % 4, 0);
                let rows_per_part = total_rows / 4;
                let mut global_row = 0u64;
                for part in 0..4usize {
                    let mut trits = Vec::with_capacity((rows_per_part * columns) as usize);
                    for _ in 0..rows_per_part {
                        for column in 0..columns {
                            let trit = ((global_row + column) % 3) as i8 - 1;
                            trits.push(trit);
                        }
                        global_row += 1;
                    }
                    let packed = pack_ternary(&trits);
                    let scales = f16_scale_bytes((rows_per_part * (columns / 256)) as usize, part);
                    let ratios: Vec<u8> = (0..(rows_per_part * columns / 16) as usize)
                        .map(|i| ((i * 7 + part * 13) % 256) as u8)
                        .collect();
                    let mut shape_bytes = Vec::new();
                    shape_bytes.extend_from_slice(&(rows_per_part as i64).to_le_bytes());
                    shape_bytes.extend_from_slice(&(columns as i64).to_le_bytes());
                    b.expert_files[part].push((
                        format!("{key}.shape"),
                        "I64",
                        vec![2],
                        shape_bytes,
                    ));
                    b.expert_files[part].push((
                        format!("{key}.trits"),
                        "U8",
                        vec![packed.len() as u64],
                        packed,
                    ));
                    b.expert_files[part].push((
                        format!("{key}.scale"),
                        "F16",
                        vec![(rows_per_part * (columns / 256)) as u64],
                        scales,
                    ));
                    b.step_files[part].push((
                        format!("{key}.ratio"),
                        "U8",
                        vec![ratios.len() as u64],
                        ratios,
                    ));
                }
            }
        }

        // Lookup shards: 8 rows x 128 columns each, code area then fp16 scales.
        let rows = spec.lookup_rows;
        let width = spec.lookup_width;
        let code_bytes = (rows * width).div_ceil(5);
        for shard in 0..spec.lookup_shards {
            let key = format!(
                "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
                spec.ple_layer
            );
            let relative = format!("lookup/{shard:03}.tern");
            lookup.insert(key, json!(relative));
            let mut bytes = Vec::new();
            let trits: Vec<i8> = (0..rows * width)
                .map(|i| ((i / 128 + i % 128 + shard) % 3) as i8 - 1)
                .collect();
            let packed = pack_ternary(&trits);
            bytes.extend_from_slice(&packed);
            bytes.resize(code_bytes as usize, 0);
            bytes.extend_from_slice(&f16_scale_bytes(rows as usize, shard as usize));
            let path = dir.path().join(&relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }

        write_safetensors(&dir.path().join("shared.safetensors"), &b.shared);
        write_safetensors(&dir.path().join("small.safetensors"), &b.small);
        let mut files = vec!["shared.safetensors".to_string(), "small.safetensors".to_string()];
        for part in 0..4 {
            let name = format!("expert-steps-{:05}-of-00004.safetensors", part + 1);
            write_safetensors(&dir.path().join(&name), &b.step_files[part]);
            files.push(name);
        }
        for part in 0..4 {
            let name = format!("experts-{:05}-of-00004.safetensors", part + 1);
            write_safetensors(&dir.path().join(&name), &b.expert_files[part]);
            files.push(name);
        }

        let mut weight_map = Map::new();
        for key in b.shapes.keys().chain(expert_shapes.keys()).chain(lookup.keys()) {
            weight_map.insert(key.clone(), json!("shared.safetensors"));
        }
        let signs: Vec<f32> = (0..spec.n_embd)
            .map(|i| if (i / 5) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let meta = json!({
            "format": "pack-of-pups",
            "version": 2,
            "files": files,
            "experts": {
                "codes": "ternary, five base-3 digits per byte",
                "scale_group": 256,
                "step_group": 4,
                "steps": "2-bit",
                "rotation_block": 512,
            },
            "levels": [-0.478715181350708, -0.10835796594619751, 0.3102559745311737, 0.83894282579422],
            "lookup_shape": [rows, width],
            "lookup": lookup,
            "expert_shapes": expert_shapes,
            "shapes": b.shapes,
            "signs": {"512": signs},
            "weight_map": weight_map,
        });
        std::fs::write(dir.path().join("pack.json"), serde_json::to_string(&meta).unwrap()).unwrap();
        MiniPack { dir, spec }
    }

    pub fn mini_pack_dir() -> tempfile::TempDir {
        mini_pack().dir
    }

    pub fn synthetic_config_files() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let mut layer_types = Vec::new();
        for _ in 0..10 {
            layer_types.push("linear_attention");
            layer_types.push("linear_attention");
            layer_types.push("linear_attention");
            layer_types.push("full_attention");
        }
        let config = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "image_token_id": 248056,
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "dtype": "bfloat16",
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "max_position_embeddings": 1048576,
                "rope_parameters": {
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default",
                },
                "rms_norm_eps": 1e-6,
                "layer_types": layer_types,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ple_conv_kernel_size": 4,
                "split_ngram_parts": 128,
                "eos_token_id": 248044,
                "bos_token_id": 248044,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
            },
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_string(&config).unwrap()).unwrap();
        dir
    }

    pub fn synthetic_tokenizer_files() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let mut text = String::new();
        text.push_str("{\"added_tokens\":[");
        for index in 0..33u32 {
            let id = 248_044 + index;
            let (content, special) = match index {
                0 => ("<|endoftext|>".to_string(), true),
                1 => ("<|im_start|>".to_string(), true),
                2 => ("<|im_end|>".to_string(), true),
                // marked not special in the file, but shaped like a control token
                3 => ("<|fim_prefix|>".to_string(), false),
                // an added token that is not special at all
                4 => ("added4".to_string(), false),
                other => (format!("<|added{other}|>"), true),
            };
            if index > 0 {
                text.push(',');
            }
            text.push_str(&format!(
                "{{\"id\":{id},\"content\":\"{content}\",\"special\":{special}}}"
            ));
        }
        text.push_str("],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
        for id in 0..248_044u32 {
            if id > 0 {
                text.push(',');
            }
            text.push_str(&format!("\"tok{id}\":{id}"));
        }
        text.push_str("},\"merges\":[");
        for index in 0..247_587u32 {
            if index > 0 {
                text.push(',');
            }
            text.push_str(&format!("\"a b{index}\""));
        }
        text.push_str("]}}");
        std::fs::write(dir.path().join("tokenizer.json"), text).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            "{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"add_bos_token\":false,\"clean_up_tokenization_spaces\":false}",
        )
        .unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "{{ messages }}\n").unwrap();
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_refuses_a_file_that_does_not_fit() {
        let dir = tempfile::tempdir().unwrap();
        assert!(preflight_space(dir.path(), 1024).is_ok());
        let err = preflight_space(dir.path(), u64::MAX / 2).unwrap_err().to_string();
        assert!(err.contains("not enough free disk space"), "{err}");
    }

    #[test]
    fn an_id_cannot_leave_its_folder() {
        for id in ["", ".", "..", "a/b", "a\\b", "a:b", "C:b"] {
            let err = import_pack(ImportOptions {
                pack_dir: ".".into(),
                out_dir: ".".into(),
                id: id.into(),
                overwrite: false,
                mtp: None,
                cancel: None,
                progress: None,
            })
            .unwrap_err()
            .to_string();
            assert!(err.contains("invalid model id"), "{id}: {err}");
        }
    }

    #[test]
    fn a_set_cancel_flag_stops_before_the_first_tensor() {
        let dir = crate::pups::test_support::mini_pack_dir();
        let pack = Pack::open(dir.path()).unwrap();
        let spec = crate::pups::test_support::mini_spec();
        let plans = mapping::plan(&pack, &spec).unwrap();
        let headers: Vec<TensorHeader> = plans
            .iter()
            .map(|plan| TensorHeader {
                name: plan.name.clone(),
                dims: plan.dims.clone(),
                ggml_type: plan.ggml_type,
            })
            .collect();
        let (header_bytes, _) = gguf_write::encode_header(&Meta::new(), &headers, GGUF_ALIGNMENT).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.gguf");
        let flag = Arc::new(AtomicBool::new(true));
        let mut progress = None;
        let err = write_gguf(
            &pack,
            &spec,
            &plans,
            &header_bytes,
            &path,
            0,
            Some(&flag),
            &mut progress,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("import cancelled"), "{err}");
        // the header was written, no tensor
        assert_eq!(std::fs::metadata(&path).unwrap().len(), header_bytes.len() as u64);
    }
}
