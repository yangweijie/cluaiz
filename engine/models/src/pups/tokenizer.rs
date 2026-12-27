//! `tokenizer.json` to GGUF tokenizer metadata.
//!
//! The pack ships a 248,044-entry BPE vocabulary, 33 added control tokens and
//! 243 `[PAD{id}]` slots. The `qwen4` pre-tokenizer name is the only carrier of
//! `ignore_merges`, so it must be written exactly (`src/llama-vocab.cpp:2586`).

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

use crate::pups::gguf_write::{GgufValue, Meta};

pub const VOCAB_SIZE: usize = 248_044;
pub const ADDED_TOKENS: usize = 33;
pub const PAD_TOKENS: usize = 243;
pub const TOTAL_TOKENS: usize = 248_320;
pub const MERGES: usize = 247_587;
pub const BOS_ID: u32 = 248_044;
pub const EOS_ID: u32 = 248_046;
pub const PAD_ID: u32 = 248_044;
pub const PAD_FIRST_ID: u32 = 248_077;

pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
/// An added token that does not look special; the tokenizer still matches it as a whole.
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;

/// The rule of the fork converter (`conversion/base.py`, `does_token_look_special`):
/// some packs mark tokens that behave as control tokens as not special.
fn looks_special(token: &str) -> bool {
    const NAMED: [&str; 4] = ["<pad>", "<mask>", "<2mass>", "[@BOS@]"];
    NAMED.contains(&token)
        || (token.starts_with("<|") && token.ends_with("|>"))
        || (token.starts_with("<｜") && token.ends_with("｜>"))
        || (token.starts_with("<unused") && token.ends_with(">"))
}

fn added_token_type(content: &str, special: bool) -> i32 {
    if special || looks_special(content) {
        TOKEN_TYPE_CONTROL
    } else {
        TOKEN_TYPE_USER_DEFINED
    }
}

#[derive(Debug, Clone)]
pub struct TokenizerMeta {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub chat_template: String,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub padding_token_id: u32,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
    pub clean_spaces: bool,
}

#[derive(Debug, Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct ModelJson {
    vocab: BTreeMap<String, u32>,
    merges: Vec<String>,
    #[serde(default)]
    ignore_merges: bool,
}

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    added_tokens: Vec<AddedToken>,
    model: ModelJson,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfig {
    eos_token: Option<String>,
    pad_token: Option<String>,
    #[serde(default)]
    add_bos_token: Option<bool>,
    #[serde(default)]
    add_eos_token: Option<bool>,
    #[serde(default)]
    clean_up_tokenization_spaces: Option<bool>,
}

impl TokenizerMeta {
    /// Reads the tokenizer files of a pack folder. `bos_token_id` comes from
    /// `config.json` (`text_config.bos_token_id`); the tokenizer config has no BOS.
    pub fn from_dir(dir: &Path, bos_token_id: u32) -> Result<Self> {
        let json_path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&json_path)
            .with_context(|| format!("cannot read {}", json_path.display()))?;
        let json: TokenizerJson = serde_json::from_str(&text)
            .with_context(|| format!("cannot parse {}", json_path.display()))?;
        if !json.model.ignore_merges {
            bail!("tokenizer.json: model.ignore_merges is false, expected true");
        }

        let config_path = dir.join("tokenizer_config.json");
        let config_text = std::fs::read_to_string(&config_path)
            .with_context(|| format!("cannot read {}", config_path.display()))?;
        let config: TokenizerConfig = serde_json::from_str(&config_text)
            .with_context(|| format!("cannot parse {}", config_path.display()))?;

        let template_path = dir.join("chat_template.jinja");
        let chat_template = std::fs::read_to_string(&template_path)
            .with_context(|| format!("cannot read {}", template_path.display()))?;
        // The published pack carries the template with CRLF line ends, the upstream
        // Qwen template with LF. Every newline the template emits becomes part of the
        // prompt, so write the upstream form.
        let chat_template = chat_template.replace("\r\n", "\n");

        let mut tokens = vec![String::new(); VOCAB_SIZE];
        let mut seen = vec![false; VOCAB_SIZE];
        for (token, id) in &json.model.vocab {
            let id = *id as usize;
            if id >= VOCAB_SIZE {
                bail!("tokenizer.json: token {token:?} has id {id} outside the vocabulary");
            }
            if seen[id] {
                bail!("tokenizer.json: two tokens share id {id}");
            }
            seen[id] = true;
            tokens[id] = token.clone();
        }
        if let Some(missing) = seen.iter().position(|value| !*value) {
            bail!("tokenizer.json: id {missing} has no token");
        }

        if json.added_tokens.len() != ADDED_TOKENS {
            bail!(
                "tokenizer.json: {} added tokens, expected {ADDED_TOKENS}",
                json.added_tokens.len()
            );
        }
        let mut added: BTreeMap<u32, AddedToken> = BTreeMap::new();
        for token in json.added_tokens {
            if token.id < VOCAB_SIZE as u32 || token.id >= TOTAL_TOKENS as u32 {
                bail!("tokenizer.json: added token {:?} has id {}", token.content, token.id);
            }
            if added.insert(token.id, token).is_some() {
                bail!("tokenizer.json: duplicate added token id");
            }
        }
        let want_added: Vec<u32> = (VOCAB_SIZE as u32..PAD_FIRST_ID).collect();
        let got_added: Vec<u32> = added.keys().copied().collect();
        if got_added != want_added {
            bail!("tokenizer.json: added token ids {got_added:?} are not {want_added:?}");
        }

        let eos_token = config
            .eos_token
            .as_deref()
            .context("tokenizer_config.json: eos_token is missing")?;
        let pad_token = config
            .pad_token
            .as_deref()
            .context("tokenizer_config.json: pad_token is missing")?;
        let eos_token_id = added
            .values()
            .find(|token| token.content == eos_token)
            .map(|token| token.id)
            .with_context(|| format!("tokenizer.json: eos token {eos_token:?} is not an added token"))?;
        let padding_token_id = added
            .values()
            .find(|token| token.content == pad_token)
            .map(|token| token.id)
            .with_context(|| format!("tokenizer.json: pad token {pad_token:?} is not an added token"))?;
        if eos_token_id != EOS_ID {
            bail!("tokenizer_config.json: eos {eos_token:?} is id {eos_token_id}, expected {EOS_ID}");
        }
        if padding_token_id != PAD_ID {
            bail!("tokenizer_config.json: pad {pad_token:?} is id {padding_token_id}, expected {PAD_ID}");
        }
        if bos_token_id != BOS_ID {
            bail!("config.json: bos token id {bos_token_id} is not {BOS_ID}");
        }
        if config.add_bos_token == Some(true) {
            bail!("tokenizer_config.json: add_bos_token is true, expected false");
        }
        if config.add_eos_token == Some(true) {
            bail!("tokenizer_config.json: add_eos_token is true, expected false");
        }

        let mut token_types = vec![TOKEN_TYPE_NORMAL; TOTAL_TOKENS];
        for id in VOCAB_SIZE as u32..PAD_FIRST_ID {
            let token = added.get(&id).expect("added ids were checked");
            tokens.push(token.content.clone());
            token_types[id as usize] = added_token_type(&token.content, token.special);
        }
        for id in PAD_FIRST_ID..TOTAL_TOKENS as u32 {
            tokens.push(format!("[PAD{id}]"));
            token_types[id as usize] = TOKEN_TYPE_UNUSED;
        }
        if tokens.len() != TOTAL_TOKENS || token_types.len() != TOTAL_TOKENS {
            bail!("tokenizer: built {} tokens, expected {TOTAL_TOKENS}", tokens.len());
        }
        if json.model.merges.len() != MERGES {
            bail!(
                "tokenizer.json: {} merges, expected {MERGES}",
                json.model.merges.len()
            );
        }
        if tokens[PAD_FIRST_ID as usize] != "[PAD248077]" || tokens[TOTAL_TOKENS - 1] != "[PAD248319]" {
            bail!("tokenizer: PAD slots do not use absolute ids");
        }

        Ok(Self {
            tokens,
            token_types,
            merges: json.model.merges,
            chat_template,
            bos_token_id,
            eos_token_id,
            padding_token_id,
            add_bos_token: false,
            add_eos_token: false,
            clean_spaces: config.clean_up_tokenization_spaces.unwrap_or(false),
        })
    }

    pub fn push_kv(&self, meta: &mut Meta) -> Result<()> {
        meta.push("tokenizer.ggml.model", GgufValue::String("gpt2".into()))?;
        meta.push("tokenizer.ggml.pre", GgufValue::String("qwen4".into()))?;
        meta.push("tokenizer.ggml.tokens", GgufValue::StringArray(self.tokens.clone()))?;
        meta.push("tokenizer.ggml.token_type", GgufValue::I32Array(self.token_types.clone()))?;
        meta.push("tokenizer.ggml.merges", GgufValue::StringArray(self.merges.clone()))?;
        meta.push("tokenizer.ggml.bos_token_id", GgufValue::U32(self.bos_token_id))?;
        meta.push("tokenizer.ggml.eos_token_id", GgufValue::U32(self.eos_token_id))?;
        meta.push("tokenizer.ggml.padding_token_id", GgufValue::U32(self.padding_token_id))?;
        meta.push("tokenizer.ggml.add_bos_token", GgufValue::Bool(self.add_bos_token))?;
        meta.push("tokenizer.ggml.add_eos_token", GgufValue::Bool(self.add_eos_token))?;
        meta.push("tokenizer.ggml.clean_spaces", GgufValue::Bool(self.clean_spaces))?;
        meta.push("tokenizer.chat_template", GgufValue::String(self.chat_template.clone()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pups::test_support::synthetic_tokenizer_files;

    #[test]
    fn tokenizer_kv_has_absolute_pad_ids_and_the_qwen4_pre() {
        let dir = synthetic_tokenizer_files();
        let tokenizer = TokenizerMeta::from_dir(dir.path(), BOS_ID).unwrap();
        assert_eq!(tokenizer.tokens.len(), TOTAL_TOKENS);
        assert_eq!(tokenizer.token_types.len(), TOTAL_TOKENS);
        assert_eq!(tokenizer.merges.len(), MERGES);
        assert_eq!(tokenizer.tokens[0], "tok0");
        assert_eq!(tokenizer.tokens[VOCAB_SIZE - 1], "tok248043");
        assert_eq!(tokenizer.tokens[BOS_ID as usize], "<|endoftext|>");
        assert_eq!(tokenizer.tokens[248_046], "<|im_end|>");
        assert_eq!(tokenizer.token_types[248_046], TOKEN_TYPE_CONTROL);
        // Added tokens are never NORMAL: the fork converter marks as CONTROL what is
        // special or looks special, and USER_DEFINED otherwise.
        assert_eq!(tokenizer.token_types[248_047], TOKEN_TYPE_CONTROL);
        assert_eq!(tokenizer.token_types[248_048], TOKEN_TYPE_USER_DEFINED);
        assert!(tokenizer.token_types[VOCAB_SIZE..PAD_FIRST_ID as usize].iter().all(|&t| t != TOKEN_TYPE_NORMAL));
        assert_eq!(tokenizer.tokens[PAD_FIRST_ID as usize], "[PAD248077]");
        assert_eq!(tokenizer.tokens[TOTAL_TOKENS - 1], "[PAD248319]");
        assert_eq!(tokenizer.token_types[PAD_FIRST_ID as usize], TOKEN_TYPE_UNUSED);
        assert_eq!(tokenizer.eos_token_id, EOS_ID);
        assert_eq!(tokenizer.padding_token_id, PAD_ID);
        assert!(!tokenizer.add_bos_token && !tokenizer.add_eos_token && !tokenizer.clean_spaces);
        assert_eq!(tokenizer.chat_template, "{{ messages }}\n");

        let mut meta = Meta::new();
        tokenizer.push_kv(&mut meta).unwrap();
        assert_eq!(meta.get("tokenizer.ggml.model"), Some(&GgufValue::String("gpt2".into())));
        assert_eq!(meta.get("tokenizer.ggml.pre"), Some(&GgufValue::String("qwen4".into())));
        assert_eq!(meta.get("tokenizer.ggml.eos_token_id"), Some(&GgufValue::U32(EOS_ID)));
        match meta.get("tokenizer.ggml.tokens") {
            Some(GgufValue::StringArray(tokens)) => {
                assert_eq!(tokens.len(), TOTAL_TOKENS);
                assert_eq!(tokens[PAD_FIRST_ID as usize], "[PAD248077]");
            }
            other => panic!("unexpected tokens value: {other:?}"),
        }
    }

    #[test]
    fn the_chat_template_is_written_with_lf_line_ends() {
        let dir = synthetic_tokenizer_files();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{% for m in messages %}\r\n{{ m }}\r\n{% endfor %}\r\n",
        )
        .unwrap();
        let tokenizer = TokenizerMeta::from_dir(dir.path(), BOS_ID).unwrap();
        assert_eq!(tokenizer.chat_template, "{% for m in messages %}\n{{ m }}\n{% endfor %}\n");
    }

    #[test]
    fn tokenizer_rejects_a_wrong_eos_or_vocab_count() {
        let dir = synthetic_tokenizer_files();
        let path = dir.path().join("tokenizer_config.json");
        let text = std::fs::read_to_string(&path).unwrap().replace("<|im_end|>", "<|end|>");
        std::fs::write(&path, text).unwrap();
        assert!(TokenizerMeta::from_dir(dir.path(), BOS_ID).is_err());

        let dir = synthetic_tokenizer_files();
        let path = dir.path().join("tokenizer.json");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace(",\"tok248043\":248043", "")).unwrap();
        assert!(TokenizerMeta::from_dir(dir.path(), BOS_ID).is_err());

        let dir = synthetic_tokenizer_files();
        assert!(TokenizerMeta::from_dir(dir.path(), 7).is_err());
    }
}
