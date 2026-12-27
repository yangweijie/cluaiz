//! Hugging Face pack names to GGUF tensor names, shapes and transforms.
//!
//! The rules follow `scratch/pack-of-pups/tensor_map.md`, which transcribes the
//! fork converter (`conversion/qwen4exp.py`, `conversion/qwen.py`,
//! `conversion/base.py`): +1 on the zero-centred norm gammas, the GDN V head
//! reorder, the `index_qk_proj` row split, the `qkv+z` and `beta+alpha` row
//! merges, separate HC down/inject tensors, and fused expert `gate_up` with the
//! gate rows first. Expert trits are stored with `signs` folded into their sign.

use anyhow::{bail, Context, Result};
use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use crate::pups::decode::{
    bf16_bytes_to_f32, encode_pups_e_row, encode_pups_l_row, encode_q8_flat, encode_q8_group,
    ternary, ternary_range,
};
use crate::pups::gguf_write::{
    tensor_size, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_PUPS_E, GGML_TYPE_PUPS_L, GGML_TYPE_Q8_0,
};
use crate::pups::pack::{Dtype, Pack, PackMeta};

pub const EXPECTED_OUTPUT_TENSORS: usize = 922;
pub const EXPECTED_OUTPUT_Q8: usize = 406;
pub const EXPECTED_OUTPUT_NATIVE: usize = 435;
pub const EXPECTED_OUTPUT_EXPERTS: usize = 80;
pub const EXPECTED_OUTPUT_LOOKUP: usize = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Linear,
    Full,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub layers: Vec<LayerKind>,
    pub vocab_size: u64,
    pub n_embd: u64,
    pub head_dim: u64,
    pub n_head: u64,
    pub n_kv_head: u64,
    pub gdn_k_heads: u64,
    pub gdn_v_heads: u64,
    pub gdn_head_dim: u64,
    pub hc: u64,
    pub hc_low_rank: u64,
    pub n_expert: u64,
    pub n_ff_exp: u64,
    pub indexer_n_head: u64,
    pub indexer_head_dim: u64,
    pub lookup_rows: u64,
    pub lookup_width: u64,
    pub lookup_shards: u64,
    pub ple_layer: u64,
}

impl ModelSpec {
    /// The constants of Qwen4-35B-A3B (the only model this importer targets).
    pub fn qwen4_35b_a3b(layers: Vec<LayerKind>) -> Self {
        Self {
            layers,
            vocab_size: 248_320,
            n_embd: 2048,
            head_dim: 256,
            n_head: 16,
            n_kv_head: 2,
            gdn_k_heads: 16,
            gdn_v_heads: 32,
            gdn_head_dim: 128,
            hc: 4,
            hc_low_rank: 256,
            n_expert: 256,
            n_ff_exp: 512,
            indexer_n_head: 4,
            indexer_head_dim: 128,
            lookup_rows: 1_250_028,
            lookup_width: 128,
            lookup_shards: 128,
            ple_layer: 1,
        }
    }

    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    pub fn linear_layers(&self) -> u64 {
        self.layers.iter().filter(|kind| **kind == LayerKind::Linear).count() as u64
    }

    pub fn full_layers(&self) -> u64 {
        self.layers.iter().filter(|kind| **kind == LayerKind::Full).count() as u64
    }

    pub fn key_dim(&self) -> u64 {
        self.gdn_k_heads * self.gdn_head_dim
    }

    pub fn value_dim(&self) -> u64 {
        self.gdn_v_heads * self.gdn_head_dim
    }

    pub fn conv_dim(&self) -> u64 {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn hc_dim(&self) -> u64 {
        self.hc * self.n_embd
    }

    pub fn v_head_ratio(&self) -> u64 {
        self.gdn_v_heads / self.gdn_k_heads
    }
}

/// Expected number of output tensors and their categories for a complete pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub q8: usize,
    pub native: usize,
    pub experts: usize,
    pub lookup: usize,
}

impl Counts {
    pub fn total(&self) -> usize {
        self.q8 + self.native + self.experts + self.lookup
    }
}

pub fn expected_counts(spec: &ModelSpec) -> Result<Counts> {
    if spec.gdn_v_heads % spec.gdn_k_heads != 0 {
        bail!("{} value heads are not a multiple of {} key heads", spec.gdn_v_heads, spec.gdn_k_heads);
    }
    if spec.gdn_head_dim != 128 {
        bail!("GDN head dimension {} is not 128; the Q8_0 column reorder needs 128-value blocks", spec.gdn_head_dim);
    }
    let l = spec.layers.len() as u64;
    let lin = spec.linear_layers();
    let full = spec.full_layers();
    Ok(Counts {
        // 4 global + 7 per layer + 2 per linear layer (merged qkv+z, out_proj)
        // + 6 per full layer (q/k/v/o and the two indexer splits) + 2 PLE.
        q8: (4 + 7 * l + 2 * lin + 6 * full + 2) as usize,
        // 1 global + 6 per layer + 5 per linear layer (merged beta+alpha)
        // + 4 per full layer + 4 PLE (3 norms and conv1d).
        native: (1 + 6 * l + 5 * lin + 4 * full + 4) as usize,
        experts: (2 * l) as usize,
        lookup: 1,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Transform {
    Identity,
    /// Reorder the V head rows that start at `start_row`.
    RowsVHead { start_row: u64 },
    /// Reorder the V head columns of every row.
    ColsVHead,
}

#[derive(Debug, Clone)]
pub struct Q8Part {
    pub key: String,
    pub transform: Q8Transform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeOp {
    /// BF16 bytes copied unchanged.
    Bf16Identity,
    /// BF16 to F32.
    F32Identity,
    /// BF16 to F32 with +1 on every value (zero-centred norm gamma).
    AddOneF32,
    /// Reorder the 32 (or K*r) V head entries, then optionally negate and exponentiate.
    VHeadReorder32 { neg_exp: bool },
    /// Reorder rows with head dimension 1 (beta and alpha).
    VHeadReorderRows,
    /// Squeeze (rows, 1, kernel) and reorder the V rows of a GDN conv1d.
    Conv1dReorder,
    /// Squeeze (rows, 1, kernel) to (rows, kernel), bytes unchanged.
    SqueezeBf16,
}

#[derive(Debug, Clone)]
pub struct NativePart {
    pub key: String,
    pub op: NativeOp,
}

#[derive(Debug, Clone)]
pub enum TensorSource {
    Q8 { key: String, transform: Q8Transform },
    Q8Concat { parts: Vec<Q8Part> },
    Q8Split { key: String, start_row: u64, rows: u64 },
    Native { key: String, op: NativeOp },
    NativeConcat { parts: Vec<NativePart> },
    Expert { key: String, columns: u64 },
    Lookup { shards: Vec<(u32, String)> },
    /// The bytes of a tensor of another GGUF file, copied unchanged (MTP merge).
    MtpCopy { path: PathBuf, offset: u64, size: u64 },
}

#[derive(Debug, Clone)]
pub struct TensorPlan {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub source: TensorSource,
}

impl TensorPlan {
    pub fn size(&self) -> Result<u64> {
        tensor_size(&self.dims, self.ggml_type)
    }
}

fn permute_block(index: u64, k_heads: u64, ratio: u64) -> u64 {
    (index % k_heads) * ratio + index / k_heads
}

fn reversed(shape: &[u64]) -> Vec<u64> {
    shape.iter().rev().copied().collect()
}

fn expect_shape(key: &str, shape: &[u64], want: &[u64]) -> Result<()> {
    if shape != want {
        bail!("{key}: shape {shape:?} is not {want:?}");
    }
    Ok(())
}

fn shape_of<'a>(meta: &'a PackMeta, key: &str) -> Result<&'a [u64]> {
    meta.shapes
        .get(key)
        .map(Vec::as_slice)
        .with_context(|| format!("{key} has no shape in pack.json"))
}

fn parse_layer(local: &str) -> Option<(u64, &str)> {
    let rest = local.strip_prefix("layers.")?;
    let (number, tail) = rest.split_once('.')?;
    Some((number.parse().ok()?, tail))
}

fn strip_prefix(key: &str) -> &str {
    key.strip_prefix("model.language_model.").unwrap_or(key)
}

fn layer_kind(spec: &ModelSpec, layer: u64) -> Result<LayerKind> {
    spec.layers
        .get(layer as usize)
        .copied()
        .with_context(|| format!("layer {layer} is outside the {}-layer trunk", spec.layers.len()))
}

fn lookup_shard_index(key: &str) -> Result<u32> {
    let rest = key
        .rsplit_once("shard_")
        .with_context(|| format!("{key}: no shard number"))?
        .1;
    let number = rest
        .split('.')
        .next()
        .and_then(|value| value.parse().ok())
        .with_context(|| format!("{key}: cannot parse the shard number"))?;
    Ok(number)
}

pub fn q8_keys(pack: &Pack) -> BTreeSet<String> {
    pack.meta
        .shapes
        .keys()
        .filter(|key| pack.has_unique(&format!("{key}.q")) && pack.has_unique(&format!("{key}.s")))
        .cloned()
        .collect()
}

pub fn plan(pack: &Pack, spec: &ModelSpec) -> Result<Vec<TensorPlan>> {
    plan_from_meta(&pack.meta, &q8_keys(pack), spec)
}

/// Builds the output tensor table from pack metadata alone (no tensor bytes).
pub fn plan_from_meta(meta: &PackMeta, q8: &BTreeSet<String>, spec: &ModelSpec) -> Result<Vec<TensorPlan>> {
    let mut dense = Vec::new();
    let mut experts = Vec::new();
    let mut lookup = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut lookup_keys: Vec<(u32, String)> = Vec::new();

    for key in meta.weight_map.keys() {
        if seen.contains(key) {
            continue;
        }
        if meta.lookup.contains_key(key) {
            seen.insert(key.clone());
            lookup_keys.push((lookup_shard_index(key)?, key.clone()));
            continue;
        }
        if meta.expert_shapes.contains_key(key) {
            seen.insert(key.clone());
            experts.push(plan_expert(meta, spec, key)?);
            continue;
        }
        if q8.contains(key) {
            plan_q8(meta, spec, q8, key, &mut seen, &mut dense)?;
        } else {
            if strip_prefix(key).ends_with(".linear_attn.in_proj_b.weight") {
                let a_key = key.replacen("in_proj_b.weight", "in_proj_a.weight", 1);
                if !meta.shapes.contains_key(&a_key) {
                    bail!("{key}: in_proj_b has no matching in_proj_a");
                }
            }
            seen.insert(key.clone());
            if let Some(tensor) = plan_native(meta, spec, key)? {
                if strip_prefix(key).ends_with(".linear_attn.in_proj_a.weight") {
                    let b_key = key.replacen("in_proj_a.weight", "in_proj_b.weight", 1);
                    seen.insert(b_key);
                }
                dense.push(tensor);
            }
        }
    }

    if !lookup_keys.is_empty() {
        lookup_keys.sort_by_key(|(index, _)| *index);
        let indices: Vec<u32> = lookup_keys.iter().map(|(index, _)| *index).collect();
        let want: Vec<u32> = (0..spec.lookup_shards as u32).collect();
        if indices != want {
            bail!("lookup shards {indices:?} are not 0..{}", spec.lookup_shards);
        }
        if meta.lookup_shape != [spec.lookup_rows, spec.lookup_width] {
            bail!(
                "lookup_shape {:?} is not [{}, {}]",
                meta.lookup_shape,
                spec.lookup_rows,
                spec.lookup_width
            );
        }
        let rows = spec
            .lookup_rows
            .checked_mul(lookup_keys.len() as u64)
            .context("lookup row count overflow")?;
        lookup.push(TensorPlan {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![spec.lookup_width, rows],
            ggml_type: GGML_TYPE_PUPS_L,
            source: TensorSource::Lookup { shards: lookup_keys },
        });
    }

    let mut plans = dense;
    plans.extend(experts);
    plans.extend(lookup);

    let mut names = HashSet::new();
    for tensor in &plans {
        if !names.insert(tensor.name.clone()) {
            bail!("output tensor {} is planned twice", tensor.name);
        }
        tensor.size()?;
    }
    Ok(plans)
}

fn plan_q8(
    meta: &PackMeta,
    spec: &ModelSpec,
    q8: &BTreeSet<String>,
    key: &str,
    seen: &mut HashSet<String>,
    dense: &mut Vec<TensorPlan>,
) -> Result<()> {
    let local = strip_prefix(key);
    let shape = shape_of(meta, key)?;
    if shape.len() != 2 {
        bail!("{key}: 8-bit tensor has shape {shape:?}");
    }
    let row_len = shape[1];
    if row_len % 128 != 0 {
        bail!("{key}: row length {row_len} is not a multiple of 128");
    }

    let (name, dims) = if local == "lm_head.weight" {
        expect_shape(key, shape, &[spec.vocab_size, spec.n_embd])?;
        ("output.weight".to_string(), vec![spec.n_embd, shape[0]])
    } else if local == "embed_tokens.weight" {
        expect_shape(key, shape, &[spec.vocab_size, spec.n_embd])?;
        ("token_embd.weight".to_string(), vec![spec.n_embd, shape[0]])
    } else if local == "hyper_connection_mixer.input_mix_weight_down.weight" {
        expect_shape(key, shape, &[spec.hc_low_rank, spec.hc_dim()])?;
        ("output_hc_down.weight".to_string(), reversed(shape))
    } else if local == "hyper_connection_mixer.input_mix_weight_up.weight" {
        expect_shape(key, shape, &[spec.hc_dim(), spec.hc_low_rank])?;
        ("output_hc_up.weight".to_string(), reversed(shape))
    } else {
        let (layer, tail) = parse_layer(local)
            .with_context(|| format!("{key}: unknown 8-bit tensor"))?;
        let kind = layer_kind(spec, layer)?;
        let prefix = format!("blk.{layer}");
        if tail.starts_with("linear_attn.") && kind != LayerKind::Linear {
            bail!("{key}: linear_attn tensor on a full-attention layer");
        }
        if tail.starts_with("self_attn.") && kind != LayerKind::Full {
            bail!("{key}: self_attn tensor on a linear-attention layer");
        }
        if tail.starts_with("ple.") && layer != spec.ple_layer {
            bail!("{key}: PLE tensor on layer {layer}, expected {}", spec.ple_layer);
        }
        match tail {
            "attn_hyper_connection.input_mix_weight_down.weight" => {
                expect_shape(key, shape, &[spec.hc_low_rank, spec.hc_dim()])?;
                (format!("{prefix}.hc_attn_down.weight"), reversed(shape))
            }
            "attn_hyper_connection.input_mix_weight_up.weight" => {
                expect_shape(key, shape, &[spec.hc_dim(), spec.hc_low_rank])?;
                (format!("{prefix}.hc_attn_up.weight"), reversed(shape))
            }
            "mlp_hyper_connection.input_mix_weight_down.weight" => {
                expect_shape(key, shape, &[spec.hc_low_rank, spec.hc_dim()])?;
                (format!("{prefix}.hc_ffn_down.weight"), reversed(shape))
            }
            "mlp_hyper_connection.input_mix_weight_up.weight" => {
                expect_shape(key, shape, &[spec.hc_dim(), spec.hc_low_rank])?;
                (format!("{prefix}.hc_ffn_up.weight"), reversed(shape))
            }
            "mlp.shared_expert.gate_proj.weight" => {
                expect_shape(key, shape, &[spec.n_ff_exp, spec.n_embd])?;
                (format!("{prefix}.ffn_gate_shexp.weight"), reversed(shape))
            }
            "mlp.shared_expert.up_proj.weight" => {
                expect_shape(key, shape, &[spec.n_ff_exp, spec.n_embd])?;
                (format!("{prefix}.ffn_up_shexp.weight"), reversed(shape))
            }
            "mlp.shared_expert.down_proj.weight" => {
                expect_shape(key, shape, &[spec.n_embd, spec.n_ff_exp])?;
                (format!("{prefix}.ffn_down_shexp.weight"), reversed(shape))
            }
            "linear_attn.in_proj_qkv.weight" => {
                let z_key = format!("model.language_model.layers.{layer}.linear_attn.in_proj_z.weight");
                let z_shape = shape_of(meta, &z_key)?;
                expect_shape(key, shape, &[spec.conv_dim(), spec.n_embd])?;
                expect_shape(&z_key, z_shape, &[spec.value_dim(), spec.n_embd])?;
                if !q8.contains(&z_key) {
                    bail!("{z_key}: expected an 8-bit tensor");
                }
                seen.insert(z_key.clone());
                dense.push(TensorPlan {
                    name: format!("{prefix}.attn_qkv_gate.weight"),
                    dims: vec![spec.n_embd, spec.conv_dim() + spec.value_dim()],
                    ggml_type: GGML_TYPE_Q8_0,
                    source: TensorSource::Q8Concat {
                        parts: vec![
                            Q8Part {
                                key: key.to_string(),
                                transform: Q8Transform::RowsVHead { start_row: 2 * spec.key_dim() },
                            },
                            Q8Part { key: z_key, transform: Q8Transform::RowsVHead { start_row: 0 } },
                        ],
                    },
                });
                return Ok(());
            }
            "linear_attn.in_proj_z.weight" => {
                bail!("{key}: in_proj_z is handled together with in_proj_qkv")
            }
            "linear_attn.out_proj.weight" => {
                expect_shape(key, shape, &[spec.n_embd, spec.value_dim()])?;
                dense.push(TensorPlan {
                    name: format!("{prefix}.ssm_out.weight"),
                    dims: vec![spec.value_dim(), spec.n_embd],
                    ggml_type: GGML_TYPE_Q8_0,
                    source: TensorSource::Q8 {
                        key: key.to_string(),
                        transform: Q8Transform::ColsVHead,
                    },
                });
                return Ok(());
            }
            "self_attn.q_proj.weight" => {
                expect_shape(key, shape, &[2 * spec.n_head * spec.head_dim, spec.n_embd])?;
                (format!("{prefix}.attn_q.weight"), reversed(shape))
            }
            "self_attn.k_proj.weight" => {
                expect_shape(key, shape, &[spec.n_kv_head * spec.head_dim, spec.n_embd])?;
                (format!("{prefix}.attn_k.weight"), reversed(shape))
            }
            "self_attn.v_proj.weight" => {
                expect_shape(key, shape, &[spec.n_kv_head * spec.head_dim, spec.n_embd])?;
                (format!("{prefix}.attn_v.weight"), reversed(shape))
            }
            "self_attn.o_proj.weight" => {
                expect_shape(key, shape, &[spec.n_embd, spec.n_head * spec.head_dim])?;
                (format!("{prefix}.attn_output.weight"), reversed(shape))
            }
            "self_attn.indexer.index_qk_proj.weight" => {
                let q_rows = spec.indexer_n_head * spec.indexer_head_dim;
                expect_shape(key, shape, &[q_rows + spec.indexer_head_dim, spec.n_embd])?;
                dense.push(TensorPlan {
                    name: format!("{prefix}.indexer.q_proj.weight"),
                    dims: vec![spec.n_embd, q_rows],
                    ggml_type: GGML_TYPE_Q8_0,
                    source: TensorSource::Q8Split {
                        key: key.to_string(),
                        start_row: 0,
                        rows: q_rows,
                    },
                });
                dense.push(TensorPlan {
                    name: format!("{prefix}.indexer.k_proj.weight"),
                    dims: vec![spec.n_embd, spec.indexer_head_dim],
                    ggml_type: GGML_TYPE_Q8_0,
                    source: TensorSource::Q8Split {
                        key: key.to_string(),
                        start_row: q_rows,
                        rows: spec.indexer_head_dim,
                    },
                });
                return Ok(());
            }
            "ple.key_proj.weight" => {
                expect_shape(key, shape, &[spec.hc_dim(), spec.n_embd])?;
                (format!("{prefix}.ple_key.weight"), reversed(shape))
            }
            "ple.value_proj.weight" => {
                expect_shape(key, shape, &[spec.n_embd, spec.n_embd])?;
                (format!("{prefix}.ple_value.weight"), reversed(shape))
            }
            other => bail!("{key}: unknown 8-bit tensor ({other})"),
        }
    };

    dense.push(TensorPlan {
        name,
        dims,
        ggml_type: GGML_TYPE_Q8_0,
        source: TensorSource::Q8 {
            key: key.to_string(),
            transform: Q8Transform::Identity,
        },
    });
    Ok(())
}

fn plan_native(meta: &PackMeta, spec: &ModelSpec, key: &str) -> Result<Option<TensorPlan>> {
    let local = strip_prefix(key);
    let shape = shape_of(meta, key)?;
    let tensor = if local == "hyper_connection_mixer.hc_norm.weight" {
        expect_shape(key, shape, &[spec.hc_dim()])?;
        Some(native(key, "output_hc_norm.weight", reversed(shape), NativeOp::AddOneF32))
    } else if let Some((layer, tail)) = parse_layer(local) {
        let kind = layer_kind(spec, layer)?;
        let prefix = format!("blk.{layer}");
        if tail.starts_with("linear_attn.") && kind != LayerKind::Linear {
            bail!("{key}: linear_attn tensor on a full-attention layer");
        }
        if tail.starts_with("self_attn.") && kind != LayerKind::Full {
            bail!("{key}: self_attn tensor on a linear-attention layer");
        }
        if tail.starts_with("ple.") && layer != spec.ple_layer {
            bail!("{key}: PLE tensor on layer {layer}, expected {}", spec.ple_layer);
        }
        match tail {
            "attn_hyper_connection.hc_norm.weight" => {
                expect_shape(key, shape, &[spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.hc_attn_norm.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "mlp_hyper_connection.hc_norm.weight" => {
                expect_shape(key, shape, &[spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.hc_ffn_norm.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "attn_hyper_connection.block_inject_weight.weight" => {
                expect_shape(key, shape, &[spec.hc, spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.hc_attn_inject.weight"), reversed(shape), NativeOp::Bf16Identity))
            }
            "mlp_hyper_connection.block_inject_weight.weight" => {
                expect_shape(key, shape, &[spec.hc, spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.hc_ffn_inject.weight"), reversed(shape), NativeOp::Bf16Identity))
            }
            "mlp.gate.weight" => {
                expect_shape(key, shape, &[spec.n_expert, spec.n_embd])?;
                Some(native(key, &format!("{prefix}.ffn_gate_inp.weight"), reversed(shape), NativeOp::F32Identity))
            }
            "mlp.shared_expert_gate.weight" => {
                expect_shape(key, shape, &[1, spec.n_embd])?;
                Some(native(key, &format!("{prefix}.ffn_gate_inp_shexp.weight"), reversed(shape), NativeOp::F32Identity))
            }
            "linear_attn.A_log" => {
                expect_shape(key, shape, &[spec.gdn_v_heads])?;
                // The runtime reads `blk.N.ssm_a` (LLM_TENSOR_SSM_A_NOSCAN), without a suffix.
                Some(native(
                    key,
                    &format!("{prefix}.ssm_a"),
                    reversed(shape),
                    NativeOp::VHeadReorder32 { neg_exp: true },
                ))
            }
            "linear_attn.dt_bias" => {
                expect_shape(key, shape, &[spec.gdn_v_heads])?;
                Some(native(
                    key,
                    &format!("{prefix}.ssm_dt.bias"),
                    reversed(shape),
                    NativeOp::VHeadReorder32 { neg_exp: false },
                ))
            }
            "linear_attn.conv1d.weight" => {
                expect_shape(key, shape, &[spec.conv_dim(), 1, 4])?;
                Some(native(
                    key,
                    &format!("{prefix}.ssm_conv1d.weight"),
                    vec![shape[2], spec.conv_dim()],
                    NativeOp::Conv1dReorder,
                ))
            }
            "linear_attn.norm.weight" => {
                expect_shape(key, shape, &[spec.gdn_head_dim])?;
                Some(native(key, &format!("{prefix}.ssm_norm.weight"), reversed(shape), NativeOp::F32Identity))
            }
            "linear_attn.in_proj_a.weight" => {
                let b_key = format!("model.language_model.layers.{layer}.linear_attn.in_proj_b.weight");
                let b_shape = shape_of(meta, &b_key)?;
                expect_shape(key, shape, &[spec.gdn_v_heads, spec.n_embd])?;
                expect_shape(&b_key, b_shape, &[spec.gdn_v_heads, spec.n_embd])?;
                Some(TensorPlan {
                    name: format!("{prefix}.ssm_beta_alpha.weight"),
                    dims: vec![spec.n_embd, 2 * spec.gdn_v_heads],
                    ggml_type: GGML_TYPE_BF16,
                    source: TensorSource::NativeConcat {
                        parts: vec![
                            NativePart { key: b_key, op: NativeOp::VHeadReorderRows },
                            NativePart { key: key.to_string(), op: NativeOp::VHeadReorderRows },
                        ],
                    },
                })
            }
            "linear_attn.in_proj_b.weight" => {
                // Sorted key order reaches in_proj_a first, which consumes this tensor.
                None
            }
            "self_attn.q_norm.weight" => {
                expect_shape(key, shape, &[spec.head_dim])?;
                Some(native(key, &format!("{prefix}.attn_q_norm.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "self_attn.k_norm.weight" => {
                expect_shape(key, shape, &[spec.head_dim])?;
                Some(native(key, &format!("{prefix}.attn_k_norm.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "self_attn.indexer.q_layernorm.weight" => {
                expect_shape(key, shape, &[spec.indexer_head_dim])?;
                Some(native(key, &format!("{prefix}.indexer.q_norm.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "self_attn.indexer.k_layernorm.weight" => {
                expect_shape(key, shape, &[spec.indexer_head_dim])?;
                Some(native(key, &format!("{prefix}.indexer.k_norm.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "ple.norm_key.weight" => {
                expect_shape(key, shape, &[spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.ple_norm_key.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "ple.norm_query.weight" => {
                expect_shape(key, shape, &[spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.ple_norm_query.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "ple.norm_conv.weight" => {
                expect_shape(key, shape, &[spec.hc_dim()])?;
                Some(native(key, &format!("{prefix}.ple_norm_conv.weight"), reversed(shape), NativeOp::AddOneF32))
            }
            "ple.conv1d.weight" => {
                expect_shape(key, shape, &[spec.hc_dim(), 1, 4])?;
                Some(native(
                    key,
                    &format!("{prefix}.ple_conv1d.weight"),
                    vec![shape[2], spec.hc_dim()],
                    NativeOp::SqueezeBf16,
                ))
            }
            "ple.ple_embedding.layer_multipliers" => {
                expect_i64(meta, key, shape, &[3])?;
                None
            }
            "ple.ple_embedding.ngram_heads_offsets" => {
                expect_i64(meta, key, shape, &[16])?;
                None
            }
            "ple.ple_embedding.ngram_heads_vocab_sizes" => {
                expect_i64(meta, key, shape, &[16])?;
                None
            }
            other => bail!("{key}: unknown native tensor ({other})"),
        }
    } else {
        bail!("{key}: unknown native tensor");
    };
    Ok(tensor)
}

fn expect_i64(meta: &PackMeta, key: &str, shape: &[u64], want: &[u64]) -> Result<()> {
    expect_shape(key, shape, want)?;
    let _ = meta;
    Ok(())
}

fn native(key: &str, name: &str, dims: Vec<u64>, op: NativeOp) -> TensorPlan {
    let ggml_type = match op {
        NativeOp::Bf16Identity | NativeOp::SqueezeBf16 => GGML_TYPE_BF16,
        _ => GGML_TYPE_F32,
    };
    TensorPlan {
        name: name.to_string(),
        dims,
        ggml_type,
        source: TensorSource::Native {
            key: key.to_string(),
            op,
        },
    }
}

fn plan_expert(meta: &PackMeta, spec: &ModelSpec, key: &str) -> Result<TensorPlan> {
    let shape = meta
        .expert_shapes
        .get(key)
        .with_context(|| format!("{key}: no expert shape"))?;
    let (layer, tail) = parse_layer(strip_prefix(key))
        .with_context(|| format!("{key}: unknown expert tensor"))?;
    layer_kind(spec, layer)?;
    let (name, rows, columns) = match tail {
        "mlp.experts.down_proj" => {
            expect_shape(key, shape, &[spec.n_expert, spec.n_embd, spec.n_ff_exp])?;
            (format!("blk.{layer}.ffn_down_exps.weight"), spec.n_embd, spec.n_ff_exp)
        }
        "mlp.experts.gate_up_proj" => {
            expect_shape(key, shape, &[spec.n_expert, 2 * spec.n_ff_exp, spec.n_embd])?;
            (format!("blk.{layer}.ffn_gate_up_exps.weight"), 2 * spec.n_ff_exp, spec.n_embd)
        }
        other => bail!("{key}: unknown expert tensor ({other})"),
    };
    if !meta.signs.contains_key(&columns.to_string()) {
        bail!("{key}: pack.json has no signs[{columns}]");
    }
    Ok(TensorPlan {
        name,
        dims: vec![columns, rows, shape[0]],
        ggml_type: GGML_TYPE_PUPS_E,
        source: TensorSource::Expert {
            key: key.to_string(),
            columns,
        },
    })
}

// ---------------------------------------------------------------------------
// tensor data writers
// ---------------------------------------------------------------------------

/// Streams one planned tensor to `out` and returns the bytes written.
pub fn write_tensor_data<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    plan: &TensorPlan,
    out: &mut W,
) -> Result<u64> {
    let written = match &plan.source {
        TensorSource::Q8 { key, transform } => match transform {
            Q8Transform::Identity => write_q8_rows(pack, key, 0, plan.dims[1], plan.dims[0], out)?,
            Q8Transform::RowsVHead { start_row } => {
                write_q8_v_rows(pack, spec, key, plan.dims[1], plan.dims[0], *start_row, out)?
            }
            Q8Transform::ColsVHead => write_q8_v_cols(pack, spec, key, plan.dims[1], plan.dims[0], out)?,
        },
        TensorSource::Q8Concat { parts } => {
            let mut written = 0u64;
            for part in parts {
                // Every part is its own tensor with its own row count.
                let rows = q8_row_count(pack, &part.key)?;
                written += match part.transform {
                    Q8Transform::Identity => write_q8_rows(pack, &part.key, 0, rows, plan.dims[0], out)?,
                    Q8Transform::RowsVHead { start_row } => {
                        write_q8_v_rows(pack, spec, &part.key, rows, plan.dims[0], start_row, out)?
                    }
                    Q8Transform::ColsVHead => {
                        write_q8_v_cols(pack, spec, &part.key, rows, plan.dims[0], out)?
                    }
                };
            }
            written
        }
        TensorSource::Q8Split { key, start_row, rows } => {
            write_q8_rows(pack, key, *start_row, *rows, plan.dims[0], out)?
        }
        TensorSource::Native { key, op } => write_native(pack, spec, key, *op, plan.dims[0], out)?,
        TensorSource::NativeConcat { parts } => write_native_concat(pack, spec, parts, plan.dims[0], out)?,
        TensorSource::Expert { key, columns } => write_expert(pack, spec, key, *columns, out)?,
        TensorSource::Lookup { shards } => write_lookup(pack, spec, shards, out)?,
        TensorSource::MtpCopy { path, offset, size } => copy_file_range(path, *offset, *size, out)?,
    };
    let expected = plan.size()?;
    if written != expected {
        bail!("{}: wrote {written} bytes, expected {expected}", plan.name);
    }
    Ok(written)
}

/// Row count of one 8-bit pack tensor. The safetensors header stores `.q` flat,
/// so the rows come from the logical shape in pack.json.
fn q8_row_count(pack: &Pack, key: &str) -> Result<u64> {
    pack.meta
        .shapes
        .get(key)
        .and_then(|shape| shape.first().copied())
        .with_context(|| format!("{key}: no logical shape in pack.json"))
}

struct Q8Rows<'a> {
    q: &'a crate::pups::pack::TensorRef,
    s: &'a crate::pups::pack::TensorRef,
    row_len: u64,
    q_file: File,
    s_file: File,
}

impl<'a> Q8Rows<'a> {
    fn open(pack: &'a Pack, key: &str, row_len: u64) -> Result<Self> {
        let q = pack.tensor(&format!("{key}.q"))?;
        let s = pack.tensor(&format!("{key}.s"))?;
        Ok(Self {
            q,
            s,
            row_len,
            q_file: pack.open_file(&q.file)?,
            s_file: pack.open_file(&s.file)?,
        })
    }

    fn read_row(&mut self, row: u64) -> Result<(Vec<u8>, Vec<u8>)> {
        let q_offset = row * self.row_len;
        let s_offset = row * (self.row_len / 128) * 2;
        self.q_file.seek(SeekFrom::Start(self.q.file_offset(q_offset)))?;
        let mut q = vec![0u8; self.row_len as usize];
        self.q_file.read_exact(&mut q)?;
        self.s_file.seek(SeekFrom::Start(self.s.file_offset(s_offset)))?;
        let mut s = vec![0u8; (self.row_len / 128 * 2) as usize];
        self.s_file.read_exact(&mut s)?;
        Ok((q, s))
    }
}

fn write_q8_rows<W: Write>(
    pack: &Pack,
    key: &str,
    first_row: u64,
    rows: u64,
    row_len: u64,
    out: &mut W,
) -> Result<u64> {
    if rows == 0 {
        return Ok(0);
    }
    let q_key = format!("{key}.q");
    let s_key = format!("{key}.s");
    let chunk_rows = ((4u64 << 20) / row_len).max(1);
    let mut written = 0u64;
    let mut done = 0u64;
    while done < rows {
        let n = chunk_rows.min(rows - done);
        let start = first_row + done;
        let q = pack.read_raw(&q_key, start * row_len, n * row_len)?;
        let s = pack.read_raw(&s_key, start * (row_len / 128) * 2, n * (row_len / 128) * 2)?;
        let bytes = encode_q8_flat(&q, &s)?;
        out.write_all(&bytes)?;
        written += bytes.len() as u64;
        done += n;
    }
    Ok(written)
}

fn write_q8_v_rows<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    key: &str,
    rows: u64,
    row_len: u64,
    start_row: u64,
    out: &mut W,
) -> Result<u64> {
    let ratio = spec.v_head_ratio();
    let block = spec.gdn_head_dim;
    let value_dim = spec.value_dim();
    if value_dim % block != 0 || value_dim / block != spec.gdn_k_heads * ratio {
        bail!("{key}: value dim {value_dim} does not split into {} head blocks", spec.gdn_k_heads * ratio);
    }
    if start_row.checked_add(value_dim).map_or(true, |end| end > rows) {
        bail!("{key}: V rows {start_row}..{} outside {rows}", start_row + value_dim);
    }
    let mut written = write_q8_rows(pack, key, 0, start_row, row_len, out)?;

    let mut reader = Q8Rows::open(pack, key, row_len)?;
    let row_bytes = (row_len / 32 * 34) as usize;
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(value_dim as usize);
    for row in start_row..start_row + value_dim {
        let (q, s) = reader.read_row(row)?;
        encoded.push(encode_q8_flat(&q, &s)?);
    }
    let blocks = value_dim / block;
    for out_block in 0..blocks {
        let in_block = permute_block(out_block, spec.gdn_k_heads, ratio);
        for offset in 0..block {
            let source = in_block * block + offset;
            out.write_all(&encoded[source as usize])?;
            written += row_bytes as u64;
        }
    }
    let after = start_row + value_dim;
    written += write_q8_rows(pack, key, after, rows - after, row_len, out)?;
    Ok(written)
}

fn write_q8_v_cols<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    key: &str,
    rows: u64,
    row_len: u64,
    out: &mut W,
) -> Result<u64> {
    let ratio = spec.v_head_ratio();
    let block = spec.gdn_head_dim;
    if row_len % block != 0 || row_len / block != spec.gdn_k_heads * ratio {
        bail!("{key}: row length {row_len} does not split into {} head blocks", spec.gdn_k_heads * ratio);
    }
    let mut reader = Q8Rows::open(pack, key, row_len)?;
    let mut written = 0u64;
    let mut group = Vec::new();
    for row in 0..rows {
        let (q, s) = reader.read_row(row)?;
        for out_block in 0..row_len / block {
            let in_block = permute_block(out_block, spec.gdn_k_heads, ratio);
            let at = (in_block * block) as usize;
            group.clear();
            encode_q8_group(
                &q[at..at + block as usize],
                [s[in_block as usize * 2], s[in_block as usize * 2 + 1]],
                &mut group,
            )?;
            out.write_all(&group)?;
            written += group.len() as u64;
        }
    }
    Ok(written)
}

fn write_native<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    key: &str,
    op: NativeOp,
    _row_len: u64,
    out: &mut W,
) -> Result<u64> {
    let tensor = pack.tensor(key)?;
    if tensor.dtype != Dtype::Bf16 {
        bail!("{key}: native tensor dtype is {}", tensor.dtype.name());
    }
    let raw = pack.read_all(key)?;
    match op {
        NativeOp::Bf16Identity | NativeOp::SqueezeBf16 => {
            out.write_all(&raw)?;
            Ok(raw.len() as u64)
        }
        NativeOp::F32Identity | NativeOp::AddOneF32 => {
            let values = bf16_bytes_to_f32(&raw)?;
            let mut written = 0u64;
            for mut value in values {
                if op == NativeOp::AddOneF32 {
                    value += 1.0;
                }
                out.write_all(&value.to_le_bytes())?;
                written += 4;
            }
            Ok(written)
        }
        NativeOp::VHeadReorder32 { neg_exp } => {
            let values = bf16_bytes_to_f32(&raw)?;
            let ratio = spec.v_head_ratio();
            if values.len() as u64 != spec.gdn_v_heads {
                bail!("{key}: {} values, expected {}", values.len(), spec.gdn_v_heads);
            }
            let mut written = 0u64;
            for index in 0..values.len() as u64 {
                let source = permute_block(index, spec.gdn_k_heads, ratio);
                let mut value = values[source as usize];
                if neg_exp {
                    value = -value.exp();
                }
                out.write_all(&value.to_le_bytes())?;
                written += 4;
            }
            Ok(written)
        }
        NativeOp::Conv1dReorder => {
            let shape = &tensor.shape;
            if shape.len() != 3 || shape[1] != 1 || shape[2] == 0 {
                bail!("{key}: conv1d shape {shape:?} is not (rows, 1, kernel)");
            }
            let rows = shape[0];
            let kernel = shape[2];
            if rows != spec.conv_dim() {
                bail!("{key}: {rows} rows, expected {}", spec.conv_dim());
            }
            let values = bf16_bytes_to_f32(&raw)?;
            let ratio = spec.v_head_ratio();
            let block = spec.gdn_head_dim;
            let v_start = 2 * spec.key_dim();
            let mut written = 0u64;
            for row in 0..rows {
                let source_row = if row < v_start {
                    row
                } else {
                    let within = row - v_start;
                    v_start + permute_block(within / block, spec.gdn_k_heads, ratio) * block + within % block
                };
                for k in 0..kernel {
                    let value = values[(source_row * kernel + k) as usize];
                    out.write_all(&value.to_le_bytes())?;
                    written += 4;
                }
            }
            Ok(written)
        }
        NativeOp::VHeadReorderRows => bail!("{key}: VHeadReorderRows is only valid in a concat"),
    }
}

fn write_native_concat<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    parts: &[NativePart],
    row_len: u64,
    out: &mut W,
) -> Result<u64> {
    let ratio = spec.v_head_ratio();
    let mut written = 0u64;
    for part in parts {
        if part.op != NativeOp::VHeadReorderRows {
            bail!("{}: concat part has an unexpected op", part.key);
        }
        let tensor = pack.tensor(&part.key)?;
        if tensor.dtype != Dtype::Bf16 || tensor.shape.len() != 2 || tensor.shape[1] != row_len {
            bail!("{}: expected a BF16 tensor with {} columns", part.key, row_len);
        }
        let rows = tensor.shape[0];
        let raw = pack.read_all(&part.key)?;
        let row_bytes = (row_len * 2) as usize;
        for index in 0..rows {
            let source = permute_block(index, spec.gdn_k_heads, ratio);
            let at = (source * row_bytes as u64) as usize;
            out.write_all(&raw[at..at + row_bytes])?;
            written += row_bytes as u64;
        }
    }
    Ok(written)
}

fn write_expert<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    key: &str,
    columns: u64,
    out: &mut W,
) -> Result<u64> {
    let signs_f32 = pack
        .meta
        .signs
        .get(&columns.to_string())
        .with_context(|| format!("{key}: pack.json has no signs[{columns}]"))?;
    let mut signs = Vec::with_capacity(signs_f32.len());
    for &value in signs_f32 {
        if value == 1.0 {
            signs.push(1i8);
        } else if value == -1.0 {
            signs.push(-1i8);
        } else {
            bail!("{key}: signs[{columns}] has {value}");
        }
    }
    if signs.len() as u64 != columns {
        bail!("{key}: {} signs for {columns} columns", signs.len());
    }

    let parts = pack.expert_parts(key)?;
    let mut written = 0u64;
    let mut buffer = Vec::new();
    for part in parts {
        let trits_key = format!("{key}.trits");
        let scale_key = format!("{key}.scale");
        let ratio_key = format!("{key}.ratio");
        let trits_len = pack.tensor_len_in(&trits_key, &part.trits_file)?;
        let scale_len = pack.tensor_len_in(&scale_key, &part.trits_file)?;
        let ratio_len = pack.tensor_len_in(&ratio_key, &part.ratio_file)?;
        let trits_raw = pack.read_raw_in(&trits_key, &part.trits_file, 0, trits_len)?;
        let scale_raw = pack.read_raw_in(&scale_key, &part.trits_file, 0, scale_len)?;
        let ratio_raw = pack.read_raw_in(&ratio_key, &part.ratio_file, 0, ratio_len)?;
        let total = part.rows * columns;
        let trits = ternary(&trits_raw, total as usize)?;
        let scales_per_row = (columns / 256 * 2) as usize;
        let ratios_per_row = (columns / 16) as usize;
        if scale_raw.len() != part.rows as usize * scales_per_row {
            bail!("{key}: {} scale bytes for {} rows", scale_raw.len(), part.rows);
        }
        if ratio_raw.len() != part.rows as usize * ratios_per_row {
            bail!("{key}: {} ratio bytes for {} rows", ratio_raw.len(), part.rows);
        }
        for row in 0..part.rows {
            let trit_at = (row * columns) as usize;
            let scale_at = row as usize * scales_per_row;
            let ratio_at = row as usize * ratios_per_row;
            encode_pups_e_row(
                &trits[trit_at..trit_at + columns as usize],
                &signs,
                &scale_raw[scale_at..scale_at + scales_per_row],
                &ratio_raw[ratio_at..ratio_at + ratios_per_row],
                &mut buffer,
            )?;
            if buffer.len() >= 1 << 20 {
                out.write_all(&buffer)?;
                written += buffer.len() as u64;
                buffer.clear();
            }
        }
        let _ = spec;
    }
    out.write_all(&buffer)?;
    written += buffer.len() as u64;
    Ok(written)
}

/// Copies `size` bytes at `offset` of another file, in 4 MiB chunks.
fn copy_file_range<W: Write>(path: &std::path::Path, offset: u64, size: u64, out: &mut W) -> Result<u64> {
    let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let len = file.metadata()?.len();
    if offset.checked_add(size).map_or(true, |end| end > len) {
        bail!("{}: bytes {offset}+{size} lie outside the {} byte file", path.display(), len);
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut buffer = vec![0u8; (4u64 << 20).min(size).max(1) as usize];
    let mut left = size;
    while left > 0 {
        let n = left.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..n])
            .with_context(|| format!("{}: short read at {}", path.display(), offset + (size - left)))?;
        out.write_all(&buffer[..n])?;
        left -= n as u64;
    }
    Ok(size)
}

fn write_lookup<W: Write>(
    pack: &Pack,
    spec: &ModelSpec,
    shards: &[(u32, String)],
    out: &mut W,
) -> Result<u64> {
    let layout = pack.lookup_layout();
    let width = layout.width;
    if width != 128 {
        bail!("lookup width {width} is not 128");
    }
    let mut written = 0u64;
    let mut buffer = Vec::new();
    let chunk_rows = 32768u64;
    for (index, key) in shards {
        let relative = pack
            .meta
            .lookup
            .get(key)
            .with_context(|| format!("{key}: no lookup file"))?;
        let path = pack.dir.join(relative);
        let mut file = File::open(&path).with_context(|| format!("cannot open {}", path.display()))?;
        let size = file.metadata()?.len();
        if size != layout.file_size {
            bail!("{}: size {size} is not {}", path.display(), layout.file_size);
        }
        let rows = layout.rows;
        let mut row0 = 0u64;
        while row0 < rows {
            let n = chunk_rows.min(rows - row0);
            let start_value = row0 * width;
            let byte0 = start_value / 5;
            let nbytes = ((start_value % 5) + n * width).div_ceil(5);
            file.seek(SeekFrom::Start(byte0))?;
            let mut codes = vec![0u8; nbytes as usize];
            file.read_exact(&mut codes)?;
            file.seek(SeekFrom::Start(layout.scale_offset + 2 * row0))?;
            let mut scales = vec![0u8; (2 * n) as usize];
            file.read_exact(&mut scales)?;
            let trits = ternary_range(&codes, start_value as usize, (n * width) as usize)?;
            for row in 0..n {
                let at = (row * width) as usize;
                let scale_at = (row * 2) as usize;
                encode_pups_l_row(
                    &trits[at..at + width as usize],
                    [scales[scale_at], scales[scale_at + 1]],
                    &mut buffer,
                )?;
                if buffer.len() >= 1 << 20 {
                    out.write_all(&buffer)?;
                    written += buffer.len() as u64;
                    buffer.clear();
                }
            }
            row0 += n;
        }
        let _ = (index, spec);
    }
    out.write_all(&buffer)?;
    written += buffer.len() as u64;
    Ok(written)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::pups::decode::{
        dequantize_pups_e_block, dequantize_pups_l_block, dequantize_q8_0, f16_to_f32, ratio_codes,
        ternary, ternary_range, STEP_MAX, STEP_MIN,
    };
    use crate::pups::gguf_write::{
        align_up, encode_header, CountingWriter, GgufValue, Meta, TensorHeader, GGUF_ALIGNMENT,
    };
    use crate::pups::pack::{ExpertsMeta, Pack, PackMeta};
    use crate::pups::test_support::mini_pack;
    use std::collections::BTreeMap;
    use std::io::Write;

    fn full_meta() -> (PackMeta, BTreeSet<String>, ModelSpec) {
        let mut shapes: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        let mut q8: BTreeSet<String> = BTreeSet::new();
        let mut add = |key: String, shape: Vec<u64>, is_q8: bool| {
            shapes.insert(key.clone(), shape);
            if is_q8 {
                q8.insert(key);
            }
        };
        let mut layers = Vec::new();
        for layer in 0..40u64 {
            layers.push(if layer % 4 == 3 { LayerKind::Full } else { LayerKind::Linear });
        }
        let spec = ModelSpec::qwen4_35b_a3b(layers);

        add("lm_head.weight".into(), vec![248_320, 2048], true);
        add("model.language_model.embed_tokens.weight".into(), vec![248_320, 2048], true);
        add("model.language_model.hyper_connection_mixer.hc_norm.weight".into(), vec![8192], false);
        add(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            vec![256, 8192],
            true,
        );
        add(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            vec![8192, 256],
            true,
        );

        for layer in 0..40u64 {
            let base = format!("model.language_model.layers.{layer}");
            for side in ["attn_hyper_connection", "mlp_hyper_connection"] {
                add(format!("{base}.{side}.hc_norm.weight"), vec![8192], false);
                add(format!("{base}.{side}.input_mix_weight_down.weight"), vec![256, 8192], true);
                add(format!("{base}.{side}.block_inject_weight.weight"), vec![4, 8192], false);
                add(format!("{base}.{side}.input_mix_weight_up.weight"), vec![8192, 256], true);
            }
            add(format!("{base}.mlp.gate.weight"), vec![256, 2048], false);
            add(format!("{base}.mlp.shared_expert_gate.weight"), vec![1, 2048], false);
            add(format!("{base}.mlp.shared_expert.gate_proj.weight"), vec![512, 2048], true);
            add(format!("{base}.mlp.shared_expert.up_proj.weight"), vec![512, 2048], true);
            add(format!("{base}.mlp.shared_expert.down_proj.weight"), vec![2048, 512], true);

            if spec.layers[layer as usize] == LayerKind::Linear {
                add(format!("{base}.linear_attn.in_proj_qkv.weight"), vec![8192, 2048], true);
                add(format!("{base}.linear_attn.in_proj_z.weight"), vec![4096, 2048], true);
                add(format!("{base}.linear_attn.in_proj_b.weight"), vec![32, 2048], false);
                add(format!("{base}.linear_attn.in_proj_a.weight"), vec![32, 2048], false);
                add(format!("{base}.linear_attn.A_log"), vec![32], false);
                add(format!("{base}.linear_attn.dt_bias"), vec![32], false);
                add(format!("{base}.linear_attn.conv1d.weight"), vec![8192, 1, 4], false);
                add(format!("{base}.linear_attn.out_proj.weight"), vec![2048, 4096], true);
                add(format!("{base}.linear_attn.norm.weight"), vec![128], false);
            } else {
                add(format!("{base}.self_attn.q_proj.weight"), vec![8192, 2048], true);
                add(format!("{base}.self_attn.q_norm.weight"), vec![256], false);
                add(format!("{base}.self_attn.k_proj.weight"), vec![512, 2048], true);
                add(format!("{base}.self_attn.k_norm.weight"), vec![256], false);
                add(format!("{base}.self_attn.v_proj.weight"), vec![512, 2048], true);
                add(format!("{base}.self_attn.o_proj.weight"), vec![2048, 4096], true);
                add(format!("{base}.self_attn.indexer.index_qk_proj.weight"), vec![640, 2048], true);
                add(format!("{base}.self_attn.indexer.q_layernorm.weight"), vec![128], false);
                add(format!("{base}.self_attn.indexer.k_layernorm.weight"), vec![128], false);
            }

            if layer == 1 {
                add(format!("{base}.ple.key_proj.weight"), vec![8192, 2048], true);
                add(format!("{base}.ple.value_proj.weight"), vec![2048, 2048], true);
                add(format!("{base}.ple.norm_key.weight"), vec![8192], false);
                add(format!("{base}.ple.norm_query.weight"), vec![8192], false);
                add(format!("{base}.ple.norm_conv.weight"), vec![8192], false);
                add(format!("{base}.ple.conv1d.weight"), vec![8192, 1, 4], false);
                add(format!("{base}.ple.ple_embedding.layer_multipliers"), vec![3], false);
                add(format!("{base}.ple.ple_embedding.ngram_heads_offsets"), vec![16], false);
                add(format!("{base}.ple.ple_embedding.ngram_heads_vocab_sizes"), vec![16], false);
            }
        }

        let mut expert_shapes = BTreeMap::new();
        let mut lookup = BTreeMap::new();
        let mut weight_map = BTreeMap::new();
        for layer in 0..40u64 {
            let base = format!("model.language_model.layers.{layer}.mlp.experts");
            expert_shapes.insert(format!("{base}.down_proj"), vec![256, 2048, 512]);
            expert_shapes.insert(format!("{base}.gate_up_proj"), vec![256, 1024, 2048]);
        }
        for shard in 0..128u64 {
            lookup.insert(
                format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
                ),
                format!("lookup/{shard:03}.tern"),
            );
        }
        for key in shapes.keys().chain(expert_shapes.keys()).chain(lookup.keys()) {
            weight_map.insert(key.clone(), "model-00001-of-00033.safetensors".into());
        }

        let meta = PackMeta {
            format: "pack-of-pups".into(),
            version: 2,
            files: (0..11).map(|i| format!("file-{i}.safetensors")).collect(),
            experts: ExpertsMeta {
                codes: "ternary, five base-3 digits per byte".into(),
                scale_group: 256,
                step_group: 4,
                steps: "2-bit".into(),
                rotation_block: 512,
            },
            levels: vec![-0.478715181350708, -0.10835796594619751, 0.3102559745311737, 0.83894282579422],
            lookup_shape: vec![1_250_028, 128],
            lookup,
            expert_shapes,
            shapes,
            signs: BTreeMap::from([
                ("512".to_string(), vec![1.0; 512]),
                ("2048".to_string(), vec![1.0; 2048]),
                ("4096".to_string(), vec![1.0; 4096]),
            ]),
            weight_map,
        };
        (meta, q8, spec)
    }

    fn find<'a>(plans: &'a [TensorPlan], name: &str) -> &'a TensorPlan {
        plans
            .iter()
            .find(|plan| plan.name == name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
    }

    #[test]
    fn full_pack_plans_922_tensors_with_the_expected_heads() {
        let (meta, q8, spec) = full_meta();
        let plans = plan_from_meta(&meta, &q8, &spec).unwrap();
        let counts = expected_counts(&spec).unwrap();
        assert_eq!(
            counts,
            Counts { q8: 406, native: 435, experts: 80, lookup: 1 }
        );
        assert_eq!(counts.total(), 922);
        assert_eq!(plans.len(), 922);
        let mut actual = Counts { q8: 0, native: 0, experts: 0, lookup: 0 };
        for plan in &plans {
            match plan.ggml_type {
                GGML_TYPE_Q8_0 => actual.q8 += 1,
                GGML_TYPE_PUPS_E => actual.experts += 1,
                GGML_TYPE_PUPS_L => actual.lookup += 1,
                _ => actual.native += 1,
            }
        }
        assert_eq!(actual, counts);

        let output = find(&plans, "output.weight");
        assert_eq!(output.dims, vec![2048, 248_320]);
        assert_eq!(output.ggml_type, GGML_TYPE_Q8_0);
        let embd = find(&plans, "token_embd.weight");
        assert_eq!(embd.dims, vec![2048, 248_320]);
        let hc_norm = find(&plans, "output_hc_norm.weight");
        assert_eq!(hc_norm.dims, vec![8192]);
        assert_eq!(hc_norm.ggml_type, GGML_TYPE_F32);

        let down = find(&plans, "blk.0.hc_attn_down.weight");
        assert_eq!(down.dims, vec![8192, 256]);
        assert_eq!(down.ggml_type, GGML_TYPE_Q8_0);
        let inject = find(&plans, "blk.0.hc_attn_inject.weight");
        assert_eq!(inject.dims, vec![8192, 4]);
        assert_eq!(inject.ggml_type, GGML_TYPE_BF16);
        assert!(find(&plans, "blk.0.hc_ffn_down.weight").dims == vec![8192, 256]);
        assert!(find(&plans, "blk.0.hc_ffn_inject.weight").ggml_type == GGML_TYPE_BF16);
        assert!(!plans.iter().any(|plan| plan.name.contains("down_inject")));

        let qkv = find(&plans, "blk.0.attn_qkv_gate.weight");
        assert_eq!(qkv.dims, vec![2048, 12_288]);
        assert_eq!(qkv.ggml_type, GGML_TYPE_Q8_0);
        let beta = find(&plans, "blk.0.ssm_beta_alpha.weight");
        assert_eq!(beta.dims, vec![2048, 64]);
        assert_eq!(beta.ggml_type, GGML_TYPE_BF16);
        assert_eq!(find(&plans, "blk.0.ssm_a").dims, vec![32]);
        assert_eq!(find(&plans, "blk.0.ssm_a").ggml_type, GGML_TYPE_F32);
        assert_eq!(find(&plans, "blk.0.ssm_dt.bias").dims, vec![32]);
        let conv = find(&plans, "blk.0.ssm_conv1d.weight");
        assert_eq!(conv.dims, vec![4, 8192]);
        assert_eq!(conv.ggml_type, GGML_TYPE_F32);
        let out = find(&plans, "blk.0.ssm_out.weight");
        assert_eq!(out.dims, vec![4096, 2048]);
        assert_eq!(out.ggml_type, GGML_TYPE_Q8_0);
        assert_eq!(find(&plans, "blk.0.ssm_norm.weight").ggml_type, GGML_TYPE_F32);

        let q = find(&plans, "blk.3.attn_q.weight");
        assert_eq!(q.dims, vec![2048, 8192]);
        assert_eq!(find(&plans, "blk.3.attn_k.weight").dims, vec![2048, 512]);
        assert_eq!(find(&plans, "blk.3.attn_v.weight").dims, vec![2048, 512]);
        assert_eq!(find(&plans, "blk.3.attn_output.weight").dims, vec![4096, 2048]);
        assert_eq!(find(&plans, "blk.3.indexer.q_proj.weight").dims, vec![2048, 512]);
        assert_eq!(find(&plans, "blk.3.indexer.k_proj.weight").dims, vec![2048, 128]);
        assert_eq!(find(&plans, "blk.3.indexer.q_norm.weight").ggml_type, GGML_TYPE_F32);

        assert_eq!(find(&plans, "blk.0.ffn_gate_inp.weight").dims, vec![2048, 256]);
        assert_eq!(find(&plans, "blk.0.ffn_gate_inp.weight").ggml_type, GGML_TYPE_F32);
        assert_eq!(find(&plans, "blk.0.ffn_gate_inp_shexp.weight").dims, vec![2048, 1]);
        assert_eq!(find(&plans, "blk.0.ffn_gate_shexp.weight").dims, vec![2048, 512]);
        assert_eq!(find(&plans, "blk.0.ffn_down_shexp.weight").dims, vec![512, 2048]);

        let gate_up = find(&plans, "blk.0.ffn_gate_up_exps.weight");
        assert_eq!(gate_up.dims, vec![2048, 1024, 256]);
        assert_eq!(gate_up.ggml_type, GGML_TYPE_PUPS_E);
        let ex_down = find(&plans, "blk.0.ffn_down_exps.weight");
        assert_eq!(ex_down.dims, vec![512, 2048, 256]);
        assert_eq!(ex_down.ggml_type, GGML_TYPE_PUPS_E);

        let ple_key = find(&plans, "blk.1.ple_key.weight");
        assert_eq!(ple_key.dims, vec![2048, 8192]);
        assert_eq!(ple_key.ggml_type, GGML_TYPE_Q8_0);
        assert_eq!(find(&plans, "blk.1.ple_value.weight").dims, vec![2048, 2048]);
        assert_eq!(find(&plans, "blk.1.ple_norm_key.weight").ggml_type, GGML_TYPE_F32);
        let ple_conv = find(&plans, "blk.1.ple_conv1d.weight");
        assert_eq!(ple_conv.dims, vec![4, 8192]);
        assert_eq!(ple_conv.ggml_type, GGML_TYPE_BF16);

        let lookup = find(&plans, "per_layer_token_embd.weight");
        assert_eq!(lookup.dims, vec![128, 160_003_584]);
        assert_eq!(lookup.ggml_type, GGML_TYPE_PUPS_L);
        assert_eq!(lookup.size().unwrap(), 160_003_584u64 * 28);

        // Dense tensors come first, then experts, then the lookup table.
        let first_expert = plans.iter().position(|plan| plan.ggml_type == GGML_TYPE_PUPS_E).unwrap();
        assert_eq!(plans.last().unwrap().name, "per_layer_token_embd.weight");
        assert!(plans[..first_expert].iter().all(|plan| plan.ggml_type != GGML_TYPE_PUPS_E));
    }

    #[test]
    fn mini_pack_writes_a_gguf_whose_tensors_match_the_pack_formula() {
        let mini = mini_pack();
        let pack = Pack::open(mini.dir.path()).unwrap();
        let plans = plan(&pack, &mini.spec).unwrap();
        assert_eq!(plans.len(), expected_counts(&mini.spec).unwrap().total());

        let mut meta = Meta::new();
        meta.push("general.architecture", GgufValue::String("qwen4exp".into())).unwrap();
        meta.push("general.alignment", GgufValue::U32(32)).unwrap();
        let headers: Vec<TensorHeader> = plans
            .iter()
            .map(|plan| TensorHeader {
                name: plan.name.clone(),
                dims: plan.dims.clone(),
                ggml_type: plan.ggml_type,
            })
            .collect();
        let (header, offsets) = encode_header(&meta, &headers, GGUF_ALIGNMENT).unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let path = out_dir.path().join("mini.gguf");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = CountingWriter::new(std::io::BufWriter::new(file));
        writer.write_all(&header).unwrap();
        for plan in &plans {
            let written = write_tensor_data(&pack, &mini.spec, plan, &mut writer).unwrap();
            assert_eq!(written, plan.size().unwrap(), "{}", plan.name);
            writer.pad_to_alignment(GGUF_ALIGNMENT).unwrap();
        }
        writer.into_inner().flush().unwrap();

        let parsed = crate::prober::gguf::GgufProber::read_header(&path).unwrap();
        assert_eq!(parsed.tensors.len(), plans.len());
        assert_eq!(
            parsed.metadata.get("general.architecture").map(String::as_str),
            Some("qwen4exp")
        );
        let data_start = align_up(header.len() as u64, GGUF_ALIGNMENT);
        for (index, plan) in plans.iter().enumerate() {
            let parsed_tensor = parsed
                .tensors
                .iter()
                .find(|tensor| tensor.name == plan.name)
                .unwrap_or_else(|| panic!("{} missing from the GGUF header", plan.name));
            assert_eq!(parsed_tensor.dims, plan.dims.iter().map(|&d| d as usize).collect::<Vec<_>>());
            assert_eq!(parsed_tensor.ggml_type, plan.ggml_type);
            assert_eq!(parsed_tensor.offset, offsets[index]);
            assert!(data_start + offsets[index] < path.metadata().unwrap().len());
        }

        // Q8_0: (q - 127) * max(s, 1e-8).
        let q8_plan = find(&plans, "blk.0.ffn_down_shexp.weight");
        let key = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight";
        let mut bytes = Vec::new();
        write_tensor_data(&pack, &mini.spec, q8_plan, &mut bytes).unwrap();
        let decoded = dequantize_q8_0(&bytes).unwrap();
        let q = pack.read_all(&format!("{key}.q")).unwrap();
        let s = pack.read_all(&format!("{key}.s")).unwrap();
        let scales = crate::pups::decode::f16_bytes_to_f32(&s).unwrap();
        assert_eq!(decoded.len(), q.len());
        for i in 0..decoded.len() {
            let want = ((q[i] as f32) - 127.0) * scales[i / 128];
            assert_eq!(decoded[i].to_bits(), want.to_bits(), "q8 value {i}");
        }

        // Native norm: BF16 to F32 with +1.
        let norm_plan = find(&plans, "blk.0.hc_attn_norm.weight");
        let mut bytes = Vec::new();
        write_tensor_data(&pack, &mini.spec, norm_plan, &mut bytes).unwrap();
        assert_eq!(bytes.len(), 2048 * 4);
        let norm_key = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight";
        let raw = pack.read_all(norm_key).unwrap();
        let source = crate::pups::decode::bf16_bytes_to_f32(&raw).unwrap();
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            assert_eq!(got.to_bits(), (source[i] + 1.0).to_bits());
        }

        // Lookup: trit * max(scale, 1e-8), scales start at an odd byte offset.
        let lookup_plan = find(&plans, "per_layer_token_embd.weight");
        let mut bytes = Vec::new();
        write_tensor_data(&pack, &mini.spec, lookup_plan, &mut bytes).unwrap();
        assert_eq!(bytes.len(), 16 * 28);
        let layout = pack.lookup_layout();
        for shard in 0..2u64 {
            let relative = pack.meta.lookup.values().nth(shard as usize).unwrap();
            let file = std::fs::read(pack.dir.join(relative)).unwrap();
            for row in 0..layout.rows {
                let global_row = (shard * layout.rows + row) as usize;
                let block: [u8; 28] = bytes[global_row * 28..(global_row + 1) * 28]
                    .try_into()
                    .unwrap();
                let values = dequantize_pups_l_block(&block);
                let start = row * 128;
                let byte0 = start / 5;
                let nbytes = (((start % 5) + 128u64).div_ceil(5)) as usize;
                let trits = ternary_range(&file[byte0 as usize..byte0 as usize + nbytes], start as usize, 128).unwrap();
                let scale_at = (layout.scale_offset + 2 * row) as usize;
                let scale = f16_to_f32(u16::from_le_bytes([file[scale_at], file[scale_at + 1]])).max(1e-8);
                for col in 0..128 {
                    let want = trits[col] as f32 * scale;
                    assert_eq!(values[col].to_bits(), want.to_bits(), "lookup shard {shard} row {row} col {col}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn dump_plan_for_a_real_pack() {
        let dir = std::env::var("CLUAIZ_PUPS_PACK_DIR").unwrap();
        let out = std::env::var("CLUAIZ_PUPS_PLAN_OUT").unwrap();
        let pack = Pack::open(&dir).unwrap();
        pack.validate_contract().unwrap();
        let mut layers = Vec::new();
        for _ in 0..10 {
            layers.extend([LayerKind::Linear, LayerKind::Linear, LayerKind::Linear, LayerKind::Full]);
        }
        let spec = ModelSpec::qwen4_35b_a3b(layers);
        let plans = plan(&pack, &spec).unwrap();
        let mut text = String::new();
        for plan in &plans {
            text.push_str(&format!(
                "{}\t{}\t{}\n",
                plan.name,
                plan.ggml_type,
                plan.dims.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
            ));
        }
        std::fs::write(&out, text).unwrap();

        // The metadata too, as "key<TAB>value" lines, for a comparison with a real qwen4exp file.
        let config = crate::pups::kv::ConfigMeta::from_dir(std::path::Path::new(&dir)).unwrap();
        let tokenizer =
            crate::pups::tokenizer::TokenizerMeta::from_dir(std::path::Path::new(&dir), config.bos_token_id()).unwrap();
        let mut meta = crate::pups::gguf_write::Meta::new();
        config.push_kv(&mut meta, &pack, false).unwrap();
        tokenizer.push_kv(&mut meta).unwrap();
        let mut text = String::new();
        for (key, value) in meta.entries() {
            let shown = match value {
                GgufValue::StringArray(v) if key.starts_with("tokenizer.") => format!("[{} strings]", v.len()),
                GgufValue::I32Array(v) if key.starts_with("tokenizer.") => format!("[{} ints]", v.len()),
                other => format!("{other:?}"),
            };
            text.push_str(&format!("{key}\t{shown}\n"));
        }
        std::fs::write(format!("{out}.meta.txt"), text).unwrap();
        std::fs::write(format!("{out}.tokens.json"), serde_json::to_string(&tokenizer.tokens).unwrap()).unwrap();
        std::fs::write(format!("{out}.types.json"), serde_json::to_string(&tokenizer.token_types).unwrap()).unwrap();
        std::fs::write(format!("{out}.merges.json"), serde_json::to_string(&tokenizer.merges).unwrap()).unwrap();
        std::fs::write(format!("{out}.template.txt"), &tokenizer.chat_template).unwrap();

        // With a real MTP file: the 30 merged tensors must validate against the real model.
        if let Ok(mtp_path) = std::env::var("CLUAIZ_PUPS_MTP") {
            let merge = crate::pups::mtp::read_mtp(std::path::Path::new(&mtp_path), &spec).unwrap();
            let mut text = String::new();
            let mut bytes = 0u64;
            for plan in &merge.plans {
                bytes += plan.size().unwrap();
                text.push_str(&format!(
                    "{}\t{}\t{}\t{}\n",
                    plan.name,
                    plan.ggml_type,
                    plan.dims.iter().map(u64::to_string).collect::<Vec<_>>().join(","),
                    plan.size().unwrap()
                ));
            }
            std::fs::write(format!("{out}.mtp.tsv"), text).unwrap();
            println!("MTP: {} tensors, {} bytes", merge.plans.len(), bytes);
        }
    }

    fn expected_expert_w_pre(pack: &Pack, key: &str, columns: u64, levels: &[f32; 4]) -> Vec<Vec<f32>> {
        let signs_f32 = &pack.meta.signs[&columns.to_string()];
        let signs: Vec<i8> = signs_f32
            .iter()
            .map(|&value| if value > 0.0 { 1 } else { -1 })
            .collect();
        let parts = pack.expert_parts(key).unwrap();
        let mut rows = Vec::new();
        for part in parts {
            let trits_key = format!("{key}.trits");
            let scale_key = format!("{key}.scale");
            let ratio_key = format!("{key}.ratio");
            let trits_raw = pack
                .read_raw_in(&trits_key, &part.trits_file, 0, pack.tensor_len_in(&trits_key, &part.trits_file).unwrap())
                .unwrap();
            let scale_raw = pack
                .read_raw_in(&scale_key, &part.trits_file, 0, pack.tensor_len_in(&scale_key, &part.trits_file).unwrap())
                .unwrap();
            let ratio_raw = pack
                .read_raw_in(&ratio_key, &part.ratio_file, 0, pack.tensor_len_in(&ratio_key, &part.ratio_file).unwrap())
                .unwrap();
            let trits = ternary(&trits_raw, (part.rows * columns) as usize).unwrap();
            for local in 0..part.rows {
                let at = (local * columns) as usize;
                let trit_row = &trits[at..at + columns as usize];
                let codes = ratio_codes(
                    &ratio_raw[(local * columns / 16) as usize..((local + 1) * columns / 16) as usize],
                    (columns / 4) as usize,
                )
                .unwrap();
                let scale_row = &scale_raw[(local * columns / 256 * 2) as usize..((local + 1) * columns / 256 * 2) as usize];
                let mut row = Vec::with_capacity(columns as usize);
                for col in 0..columns as usize {
                    let group = col / 4;
                    let nonzero = trit_row[group * 4..group * 4 + 4].iter().filter(|&&t| t != 0).count();
                    let used = (nonzero.max(1) as f32).sqrt();
                    let step = (1.0f32 + levels[codes[group] as usize] / used).clamp(STEP_MIN, STEP_MAX);
                    let block = col / 256;
                    let scale = f16_to_f32(u16::from_le_bytes([scale_row[block * 2], scale_row[block * 2 + 1]]));
                    let factor = scale * step;
                    // The importer folds the sign into the integer trit, so a zero trit
                    // stays +0 whatever its sign (numerically the same as the pack's -0).
                    let folded = trit_row[col] * signs[col];
                    row.push(folded as f32 * factor);
                }
                rows.push(row);
            }
        }
        rows
    }

    #[test]
    fn gate_up_rows_keep_gate_first_and_signs_are_folded_into_the_trits() {
        let mini = mini_pack();
        let pack = Pack::open(mini.dir.path()).unwrap();
        let plans = plan(&pack, &mini.spec).unwrap();
        let levels: [f32; 4] = pack.meta.levels.as_slice().try_into().unwrap();

        for (name, key, rows, columns) in [
            (
                "blk.0.ffn_gate_up_exps.weight",
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                1024u64,
                512u64,
            ),
            (
                "blk.0.ffn_down_exps.weight",
                "model.language_model.layers.0.mlp.experts.down_proj",
                512u64,
                512u64,
            ),
        ] {
            let plan = find(&plans, name);
            let mut bytes = Vec::new();
            write_tensor_data(&pack, &mini.spec, plan, &mut bytes).unwrap();
            assert_eq!(bytes.len() as u64, plan.size().unwrap());
            let blocks_per_row = (columns / 256) as usize;
            let mut got = Vec::with_capacity(rows as usize);
            for row in 0..rows as usize {
                let mut values = Vec::with_capacity(columns as usize);
                for block in 0..blocks_per_row {
                    let at = (row * blocks_per_row + block) * 70;
                    let block_bytes: [u8; 70] = bytes[at..at + 70].try_into().unwrap();
                    values.extend_from_slice(&dequantize_pups_e_block(&block_bytes, &levels));
                }
                got.push(values);
            }
            let want = expected_expert_w_pre(&pack, key, columns, &levels);
            assert_eq!(got.len(), want.len());
            for row in 0..rows as usize {
                for col in 0..columns as usize {
                    assert_eq!(
                        got[row][col].to_bits(),
                        want[row][col].to_bits(),
                        "{name} row {row} col {col}"
                    );
                }
            }
            if rows == 1024 {
                // The first 512 rows are the gate projection and the next 512 the up
                // projection; the pack stores them in that order and the output keeps it.
                assert_ne!(want[0][0].to_bits(), want[512][0].to_bits());
                assert_ne!(want[511][7].to_bits(), want[1023][7].to_bits());
                let signs = &pack.meta.signs["512"];
                assert!(signs.iter().any(|&value| value < 0.0));
            }
        }
    }
}
