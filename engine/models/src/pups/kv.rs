//! `config.json` to `qwen4exp` GGUF metadata, plus the pack constants.
//!
//! Every value is asserted against the constants of Qwen4-35B-A3B before it is
//! written, so a changed `config.json` fails the import instead of producing a
//! model that silently loads with different shapes.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

use crate::pups::gguf_write::{GgufValue, Meta};
use crate::pups::mapping::{LayerKind, ModelSpec};
use crate::pups::pack::{Dtype, Pack};

pub const ARCHITECTURE: &str = "Qwen4MoeForConditionalGeneration";
pub const GGUF_ARCHITECTURE: &str = "qwen4exp";
pub const NAME: &str = "Pack-of-Pups";
pub const FILE_TYPE: u32 = 43;
pub const QUANTIZATION_VERSION: u32 = 2;
pub const HADAMARD_BLOCK: u32 = 512;
pub const HADAMARD_TRANSFORM: &str = "normalized-sylvester-walsh-hadamard";
pub const HADAMARD_AXIS: &str = "input-last-dimension";
pub const HADAMARD_SIGN_MODE: &str = "identity";

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub mrope_section: Vec<u32>,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub rope_type: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub dtype: String,
    pub vocab_size: u32,
    pub num_hidden_layers: u32,
    pub hidden_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub full_attention_interval: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub indexer_n_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_budget: u32,
    pub indexer_compress_ratio: u32,
    pub max_position_embeddings: u32,
    pub rope_parameters: RopeParameters,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<String>,
    pub ple_layer_ids: Vec<u32>,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub ple_conv_kernel_size: u32,
    pub split_ngram_parts: u32,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    pub linear_conv_kernel_dim: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConfigJson {
    pub architectures: Vec<String>,
    pub image_token_id: Option<u32>,
    pub text_config: TextConfig,
}

#[derive(Debug, Clone)]
pub struct ConfigMeta {
    pub config: ConfigJson,
}

impl ConfigMeta {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        let config: ConfigJson = serde_json::from_str(&text)
            .with_context(|| format!("cannot parse {}", path.display()))?;
        let meta = Self { config };
        meta.validate()?;
        Ok(meta)
    }

    fn validate(&self) -> Result<()> {
        let config = &self.config;
        let text = &config.text_config;
        if config.architectures != [ARCHITECTURE] {
            bail!("config.json: architectures {:?} is not [{ARCHITECTURE:?}]", config.architectures);
        }
        if config.image_token_id != Some(248_056) {
            bail!("config.json: image_token_id {:?} is not 248056", config.image_token_id);
        }
        expect(&"text_config.model_type", &text.model_type, "qwen4_moe_text")?;
        expect(&"text_config.dtype", &text.dtype, "bfloat16")?;
        expect_u32(&"text_config.vocab_size", text.vocab_size, 248_320)?;
        expect_u32(&"text_config.num_hidden_layers", text.num_hidden_layers, 40)?;
        expect_u32(&"text_config.hidden_size", text.hidden_size, 2048)?;
        expect_u32(&"text_config.num_attention_heads", text.num_attention_heads, 16)?;
        expect_u32(&"text_config.num_key_value_heads", text.num_key_value_heads, 2)?;
        expect_u32(&"text_config.head_dim", text.head_dim, 256)?;
        expect_u32(&"text_config.moe_intermediate_size", text.moe_intermediate_size, 512)?;
        expect_u32(
            &"text_config.shared_expert_intermediate_size",
            text.shared_expert_intermediate_size,
            512,
        )?;
        expect_u32(&"text_config.num_experts", text.num_experts, 256)?;
        expect_u32(&"text_config.num_experts_per_tok", text.num_experts_per_tok, 8)?;
        expect_u32(&"text_config.full_attention_interval", text.full_attention_interval, 4)?;
        expect_u32(&"text_config.hc_count", text.hc_count, 4)?;
        expect_u32(&"text_config.hc_lowrank", text.hc_lowrank, 256)?;
        expect_u32(&"text_config.indexer_n_heads", text.indexer_n_heads, 4)?;
        expect_u32(&"text_config.indexer_head_dim", text.indexer_head_dim, 128)?;
        expect_u32(&"text_config.indexer_budget", text.indexer_budget, 2048)?;
        expect_u32(&"text_config.indexer_compress_ratio", text.indexer_compress_ratio, 4)?;
        expect_u32(&"text_config.max_position_embeddings", text.max_position_embeddings, 1_048_576)?;
        expect_u32(&"text_config.ngram_size", text.ngram_size, 3)?;
        expect_u32(&"text_config.heads_per_ngram", text.heads_per_ngram, 8)?;
        expect_u32(&"text_config.ple_conv_kernel_size", text.ple_conv_kernel_size, 4)?;
        expect_u32(&"text_config.split_ngram_parts", text.split_ngram_parts, 128)?;
        expect_u32(&"text_config.eos_token_id", text.eos_token_id, 248_044)?;
        expect_u32(&"text_config.bos_token_id", text.bos_token_id, 248_044)?;
        expect_u32(&"text_config.linear_num_key_heads", text.linear_num_key_heads, 16)?;
        expect_u32(&"text_config.linear_num_value_heads", text.linear_num_value_heads, 32)?;
        expect_u32(&"text_config.linear_key_head_dim", text.linear_key_head_dim, 128)?;
        expect_u32(&"text_config.linear_value_head_dim", text.linear_value_head_dim, 128)?;
        expect_u32(&"text_config.linear_conv_kernel_dim", text.linear_conv_kernel_dim, 4)?;
        if text.linear_key_head_dim != text.linear_value_head_dim {
            bail!("config.json: key and value head dimensions differ");
        }
        if (text.rms_norm_eps - 1e-6).abs() > 1e-9 {
            bail!("config.json: text_config.rms_norm_eps {} is not 1e-6", text.rms_norm_eps);
        }
        if text.ple_layer_ids != [2] {
            bail!("config.json: ple_layer_ids {:?} is not [2]", text.ple_layer_ids);
        }
        let rope = &text.rope_parameters;
        if rope.mrope_section != [11, 11, 10] {
            bail!("config.json: mrope_section {:?} is not [11, 11, 10]", rope.mrope_section);
        }
        if (rope.partial_rotary_factor - 0.25).abs() > 1e-9 {
            bail!("config.json: partial_rotary_factor {} is not 0.25", rope.partial_rotary_factor);
        }
        if (rope.rope_theta - 10_000_000.0).abs() > 1.0 {
            bail!("config.json: rope_theta {} is not 10000000", rope.rope_theta);
        }
        expect(&"text_config.rope_parameters.rope_type", &rope.rope_type, "default")?;
        if text.layer_types.len() != text.num_hidden_layers as usize {
            bail!(
                "config.json: {} layer_types for {} layers",
                text.layer_types.len(),
                text.num_hidden_layers
            );
        }
        for (index, kind) in text.layer_types.iter().enumerate() {
            let want = if index % text.full_attention_interval as usize + 1 == text.full_attention_interval as usize {
                "full_attention"
            } else {
                "linear_attention"
            };
            if kind != want {
                bail!("config.json: layer {index} is {kind}, expected {want}");
            }
        }
        if text.linear_num_value_heads % text.linear_num_key_heads != 0 {
            bail!("config.json: value heads are not a multiple of key heads");
        }
        Ok(())
    }

    pub fn spec(&self) -> Result<ModelSpec> {
        let text = &self.config.text_config;
        let mut layers = Vec::with_capacity(text.layer_types.len());
        for (index, kind) in text.layer_types.iter().enumerate() {
            layers.push(match kind.as_str() {
                "linear_attention" => LayerKind::Linear,
                "full_attention" => LayerKind::Full,
                other => bail!("config.json: layer {index} has type {other:?}"),
            });
        }
        if layers.get(1) != Some(&LayerKind::Linear) {
            bail!("config.json: PLE layer 1 is not a linear-attention layer");
        }
        let mut spec = ModelSpec::qwen4_35b_a3b(layers);
        spec.vocab_size = text.vocab_size as u64;
        spec.lookup_shards = text.split_ngram_parts as u64;
        spec.ple_layer = text.ple_layer_ids[0] as u64 - 1;
        Ok(spec)
    }

    pub fn bos_token_id(&self) -> u32 {
        self.config.text_config.bos_token_id
    }

    /// Writes the architecture metadata. With `mtp` the model has one more block,
    /// the MTP block of the merged file.
    pub fn push_kv(&self, meta: &mut Meta, pack: &Pack, mtp: bool) -> Result<()> {
        let text = &self.config.text_config;
        let spec = self.spec()?;
        let block_count = text.num_hidden_layers + u32::from(mtp);

        meta.push("general.architecture", GgufValue::String(GGUF_ARCHITECTURE.into()))?;
        meta.push("general.type", GgufValue::String("model".into()))?;
        meta.push("general.name", GgufValue::String(NAME.into()))?;
        meta.push("general.file_type", GgufValue::U32(FILE_TYPE))?;
        meta.push("general.quantization_version", GgufValue::U32(QUANTIZATION_VERSION))?;
        meta.push("general.alignment", GgufValue::U32(32))?;

        let arch = |key: &str| format!("{GGUF_ARCHITECTURE}.{key}");
        meta.push(arch("block_count"), GgufValue::U32(block_count))?;
        if mtp {
            meta.push(arch("nextn_predict_layers"), GgufValue::U32(1))?;
        }
        meta.push(arch("context_length"), GgufValue::U32(text.max_position_embeddings))?;
        meta.push(arch("embedding_length"), GgufValue::U32(text.hidden_size))?;
        meta.push(arch("attention.head_count"), GgufValue::U32(text.num_attention_heads))?;
        meta.push(arch("attention.head_count_kv"), GgufValue::U32(text.num_key_value_heads))?;
        meta.push(arch("attention.key_length"), GgufValue::U32(text.head_dim))?;
        meta.push(arch("attention.value_length"), GgufValue::U32(text.head_dim))?;
        meta.push(
            arch("attention.layer_norm_rms_epsilon"),
            GgufValue::F32(text.rms_norm_eps),
        )?;
        // The MTP block is a full-attention block too.
        let mut recurrent: Vec<bool> = spec.layers.iter().map(|kind| *kind == LayerKind::Linear).collect();
        let mut compress: Vec<u32> = spec
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Linear => 0,
                LayerKind::Full => text.indexer_compress_ratio,
            })
            .collect();
        if mtp {
            recurrent.push(false);
            compress.push(text.indexer_compress_ratio);
        }
        meta.push(arch("attention.recurrent_layers"), GgufValue::BoolArray(recurrent))?;
        meta.push(arch("attention.compress_ratios"), GgufValue::U32Array(compress))?;
        meta.push(arch("expert_count"), GgufValue::U32(text.num_experts))?;
        meta.push(arch("expert_used_count"), GgufValue::U32(text.num_experts_per_tok))?;
        meta.push(arch("expert_feed_forward_length"), GgufValue::U32(text.moe_intermediate_size))?;
        meta.push(
            arch("expert_shared_feed_forward_length"),
            GgufValue::U32(text.shared_expert_intermediate_size),
        )?;
        meta.push(arch("ssm.conv_kernel"), GgufValue::U32(text.linear_conv_kernel_dim))?;
        meta.push(arch("ssm.state_size"), GgufValue::U32(text.linear_key_head_dim))?;
        meta.push(arch("ssm.group_count"), GgufValue::U32(text.linear_num_key_heads))?;
        meta.push(arch("ssm.time_step_rank"), GgufValue::U32(text.linear_num_value_heads))?;
        meta.push(
            arch("ssm.inner_size"),
            GgufValue::U32(text.linear_num_value_heads * text.linear_value_head_dim),
        )?;
        meta.push(arch("full_attention_interval"), GgufValue::U32(text.full_attention_interval))?;
        let rope_dim = (text.head_dim as f64 * text.rope_parameters.partial_rotary_factor as f64) as u32;
        meta.push(arch("rope.dimension_count"), GgufValue::U32(rope_dim))?;
        let mut sections = text.rope_parameters.mrope_section.clone();
        sections.resize(4, 0);
        meta.push(arch("rope.dimension_sections"), GgufValue::U32Array(sections))?;
        meta.push(arch("rope.freq_base"), GgufValue::F32(text.rope_parameters.rope_theta))?;
        meta.push(arch("hyper_connection.count"), GgufValue::U32(text.hc_count))?;
        meta.push(arch("hyper_connection.low_rank"), GgufValue::U32(text.hc_lowrank))?;
        meta.push(arch("attention.indexer.head_count"), GgufValue::U32(text.indexer_n_heads))?;
        meta.push(arch("attention.indexer.key_length"), GgufValue::U32(text.indexer_head_dim))?;
        meta.push(arch("attention.indexer.top_k"), GgufValue::U32(text.indexer_budget))?;
        meta.push(arch("ple.layers"), GgufValue::U32Array(vec![spec.ple_layer as u32]))?;
        meta.push(arch("ple.ngram_size"), GgufValue::U32(text.ngram_size))?;
        meta.push(arch("ple.heads_per_ngram"), GgufValue::U32(text.heads_per_ngram))?;
        meta.push(arch("ple.conv_kernel"), GgufValue::U32(text.ple_conv_kernel_size))?;
        meta.push(arch("ple.eos_token_id"), GgufValue::U32(text.eos_token_id))?;
        meta.push(
            arch("ple.image_token_id"),
            GgufValue::U32(self.config.image_token_id.expect("validated")),
        )?;
        meta.push(
            arch("embedding_length_per_layer_input"),
            GgufValue::U32(spec.lookup_width as u32),
        )?;

        meta.push("pups.levels", GgufValue::F32Array(pack.meta.levels.clone()))?;
        self.push_ple_constants(meta, pack, spec.ple_layer)?;
        self.push_hadamard(meta, &spec)?;
        Ok(())
    }

    fn push_ple_constants(&self, meta: &mut Meta, pack: &Pack, layer: u64) -> Result<()> {
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        for (suffix, key, length) in [
            ("layer_multipliers", "qwen4exp.ple.layer_multipliers", 3usize),
            ("ngram_heads_offsets", "qwen4exp.ple.head_offsets", 16),
            ("ngram_heads_vocab_sizes", "qwen4exp.ple.head_vocab_sizes", 16),
        ] {
            let name = format!("{prefix}.{suffix}");
            let tensor = pack.tensor(&name)?;
            if tensor.dtype != Dtype::I64 {
                bail!("{name}: dtype {} is not I64", tensor.dtype.name());
            }
            let raw = pack.read_all(&name)?;
            if raw.len() != length * 8 {
                bail!("{name}: {} bytes, expected {}", raw.len(), length * 8);
            }
            let mut values = Vec::with_capacity(length);
            for chunk in raw.chunks_exact(8) {
                let value = i64::from_le_bytes(chunk.try_into().unwrap());
                if value < 0 {
                    bail!("{name}: negative value {value} cannot be a UINT64 array entry");
                }
                values.push(value as u64);
            }
            meta.push(key, GgufValue::U64Array(values))?;
        }
        Ok(())
    }

    fn push_hadamard(&self, meta: &mut Meta, spec: &ModelSpec) -> Result<()> {
        let mut names = Vec::with_capacity(spec.layers.len() * 2);
        for layer in 0..spec.layers.len() {
            names.push(format!("blk.{layer}.ffn_gate_up_exps.weight"));
            names.push(format!("blk.{layer}.ffn_down_exps.weight"));
        }
        meta.push("prism.hadamard.version", GgufValue::U32(1))?;
        meta.push("prism.hadamard.block_size", GgufValue::U32(HADAMARD_BLOCK))?;
        meta.push(
            "prism.hadamard.transform",
            GgufValue::String(HADAMARD_TRANSFORM.into()),
        )?;
        meta.push("prism.hadamard.axis", GgufValue::String(HADAMARD_AXIS.into()))?;
        meta.push(
            "prism.hadamard.sign_mode",
            GgufValue::String(HADAMARD_SIGN_MODE.into()),
        )?;
        meta.push("prism.hadamard.weight_names", GgufValue::StringArray(names))?;
        Ok(())
    }
}

fn expect(field: &str, value: &str, want: &str) -> Result<()> {
    if value != want {
        bail!("config.json: {field} {value:?} is not {want:?}");
    }
    Ok(())
}

fn expect_u32(field: &str, value: u32, want: u32) -> Result<()> {
    if value != want {
        bail!("config.json: {field} {value} is not {want}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pups::pack::Pack;
    use crate::pups::test_support::synthetic_config_files;

    fn meta() -> Meta {
        Meta::new()
    }

    #[test]
    fn config_kv_matches_the_documented_values() {
        let dir = synthetic_config_files();
        let config = ConfigMeta::from_dir(dir.path()).unwrap();
        let spec = config.spec().unwrap();
        assert_eq!(spec.layers.len(), 40);
        assert_eq!(spec.linear_layers(), 30);
        assert_eq!(spec.full_layers(), 10);
        assert_eq!(spec.ple_layer, 1);

        // The config puts PLE on layer index 1, so the pack must hold the constants there.
        let mut spec = crate::pups::test_support::mini_spec();
        spec.ple_layer = 1;
        let mini = crate::pups::test_support::mini_pack_with(spec);
        let pack = Pack::open(mini.dir.path()).unwrap();
        let mut meta = meta();
        config.push_kv(&mut meta, &pack, false).unwrap();

        assert_eq!(meta.get("general.architecture"), Some(&GgufValue::String("qwen4exp".into())));
        assert_eq!(meta.get("general.file_type"), Some(&GgufValue::U32(43)));
        assert_eq!(meta.get("qwen4exp.block_count"), Some(&GgufValue::U32(40)));
        assert_eq!(meta.get("qwen4exp.embedding_length"), Some(&GgufValue::U32(2048)));
        assert_eq!(meta.get("qwen4exp.attention.head_count_kv"), Some(&GgufValue::U32(2)));
        assert_eq!(meta.get("qwen4exp.attention.key_length"), Some(&GgufValue::U32(256)));
        assert_eq!(meta.get("qwen4exp.expert_count"), Some(&GgufValue::U32(256)));
        assert_eq!(meta.get("qwen4exp.ple.layers"), Some(&GgufValue::U32Array(vec![1])));
        assert_eq!(meta.get("qwen4exp.ple.eos_token_id"), Some(&GgufValue::U32(248_044)));
        assert_eq!(meta.get("qwen4exp.ple.image_token_id"), Some(&GgufValue::U32(248_056)));
        assert_eq!(
            meta.get("qwen4exp.embedding_length_per_layer_input"),
            Some(&GgufValue::U32(128))
        );
        assert_eq!(meta.get("qwen4exp.rope.dimension_count"), Some(&GgufValue::U32(64)));
        assert_eq!(
            meta.get("qwen4exp.rope.dimension_sections"),
            Some(&GgufValue::U32Array(vec![11, 11, 10, 0]))
        );
        match meta.get("qwen4exp.attention.recurrent_layers") {
            Some(GgufValue::BoolArray(layers)) => {
                assert_eq!(layers.len(), 40);
                assert!(layers[0] && layers[1] && layers[2] && !layers[3]);
            }
            other => panic!("unexpected recurrent_layers: {other:?}"),
        }
        match meta.get("qwen4exp.attention.compress_ratios") {
            Some(GgufValue::U32Array(ratios)) => {
                assert_eq!(ratios.len(), 40);
                assert_eq!(&ratios[..4], &[0, 0, 0, 4]);
            }
            other => panic!("unexpected compress_ratios: {other:?}"),
        }
        assert_eq!(
            meta.get("qwen4exp.ple.layer_multipliers"),
            Some(&GgufValue::U64Array(vec![23703573157769, 20109073645365, 8052911324071]))
        );
        assert_eq!(
            meta.get("pups.levels"),
            Some(&GgufValue::F32Array(vec![
                -0.478715181350708f32,
                -0.10835796594619751,
                0.3102559745311737,
                0.83894282579422,
            ]))
        );
        assert_eq!(meta.get("prism.hadamard.version"), Some(&GgufValue::U32(1)));
        assert_eq!(meta.get("prism.hadamard.block_size"), Some(&GgufValue::U32(512)));
        assert_eq!(
            meta.get("prism.hadamard.sign_mode"),
            Some(&GgufValue::String("identity".into()))
        );
        match meta.get("prism.hadamard.weight_names") {
            Some(GgufValue::StringArray(names)) => {
                assert_eq!(names.len(), 80);
                assert_eq!(names[0], "blk.0.ffn_gate_up_exps.weight");
                assert_eq!(names[1], "blk.0.ffn_down_exps.weight");
                assert_eq!(names[78], "blk.39.ffn_gate_up_exps.weight");
                assert_eq!(names[79], "blk.39.ffn_down_exps.weight");
            }
            other => panic!("unexpected weight_names: {other:?}"),
        }

        // With the MTP block merged: one block more, one next-n layer.
        let mut with_mtp = Meta::new();
        config.push_kv(&mut with_mtp, &pack, true).unwrap();
        assert_eq!(with_mtp.get("qwen4exp.block_count"), Some(&GgufValue::U32(41)));
        assert_eq!(with_mtp.get("qwen4exp.nextn_predict_layers"), Some(&GgufValue::U32(1)));
        assert!(meta.get("qwen4exp.nextn_predict_layers").is_none());
        match with_mtp.get("qwen4exp.attention.recurrent_layers") {
            Some(GgufValue::BoolArray(layers)) => {
                assert_eq!(layers.len(), 41);
                assert!(!layers[40]);
            }
            other => panic!("unexpected recurrent_layers: {other:?}"),
        }
        match with_mtp.get("qwen4exp.attention.compress_ratios") {
            Some(GgufValue::U32Array(ratios)) => {
                assert_eq!(ratios.len(), 41);
                assert_eq!(ratios[40], 4);
            }
            other => panic!("unexpected compress_ratios: {other:?}"),
        }
        // the MTP block is dense and unrotated: it is not a rotation weight
        match with_mtp.get("prism.hadamard.weight_names") {
            Some(GgufValue::StringArray(names)) => {
                assert_eq!(names.len(), 80);
                assert!(!names.iter().any(|name| name.starts_with("blk.40.")));
            }
            other => panic!("unexpected weight_names: {other:?}"),
        }
    }

    #[test]
    fn a_changed_config_value_is_refused() {
        let dir = synthetic_config_files();
        let path = dir.path().join("config.json");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("\"hidden_size\":2048", "\"hidden_size\":4096")).unwrap();
        let err = ConfigMeta::from_dir(dir.path()).unwrap_err().to_string();
        assert!(err.contains("hidden_size"), "{err}");

        let dir = synthetic_config_files();
        let path = dir.path().join("config.json");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("\"linear_attention\"", "\"full_attention\"")).unwrap();
        assert!(ConfigMeta::from_dir(dir.path()).is_err());
    }
}
