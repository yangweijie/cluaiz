<!-- name: engine/models
description: Model files: downloading from Hugging Face, the installed registry and vault, model kind detection and the GGUF reader. -->

# Model files and catalogue (`engine/models/`)

![cluaiz pull: model id, resolve, plan the files, download with resume, check, registry, cluaiz list](../../docs/assets/get-started/model-download.png)

Everything about model files: downloading from Hugging Face (`cluaiz pull`), the list of installed models and
their folders, telling what kind of model a file is (chat, embedding, speech) from what it declares, and the
one GGUF header reader.

## Architecture

```mermaid
graph TD
    A[fetcher] -->|Downloads GGUF/Safetensors| B[Local Disk Cache]
    B --> C[registry]
    C -->|Catalogs Installed Models| D[Vault & State]
    E[gguf] -->|Parses Geometry & SWA Math| F[ModelGeometry]
    G[taxonomy] -->|Identifies Family| H[STT / TTS / LLM]
    I["Primary GGUF and config declarations"] --> J["PackageCapabilities"]
    K["Companion GGUF encoder flags and projector profiles"] --> J
    J --> L["Persisted registry evidence and file-stat refresh"]
    J --> M["Runtime request availability gate"]
```

## Components

| Module | Responsibility |
|---|---|
| [`fetcher/`](src/fetcher/) | HuggingFace file selection, download, required-asset completion and installation gates. |
| [`registry/`](src/registry/) | Installed models catalog, local vault, and state management. |
| [`taxonomy/`](src/taxonomy/) | Audio STT/TTS family classification (Kokoro, Whisper, CosyVoice, etc.). |
| [`prober/`](src/prober/) | Vision mmproj projector and format detection. |
| [`prober/fallback.rs`](src/prober/fallback.rs) | `FallbackProber::probe_directory`: reads `config.json` and `tokenizer_config.json` when the weights carry no metadata (architecture, context, chat template). |
| [`types/`](src/types/README.md) | Manifest and registry entry shapes, slots, and the streaming reasoning filter ([README](src/types/README.md)). |
| [`taxonomy/`](src/taxonomy/README.md), [`registry/`](src/registry/README.md), [`fetcher/`](src/fetcher/README.md) | Each has its own README. |
| [`capabilities_tests.rs`](src/capabilities_tests.rs), [`test_fixtures.rs`](src/test_fixtures.rs) | Tests of capability detection, and minimal GGUF v3 fixtures for metadata tests (never compiled into the library or the CLI). |
| [`capabilities.rs`](src/capabilities.rs) | Tri-state native input declarations, actual same-folder projector inventory and conservative pairing status. |
| [`gguf.rs`](src/gguf.rs) | Model geometry from the GGUF header and the KV / weight byte math llama.cpp uses, with correct Sliding Window Attention (SWA) math: a sliding layer holds `min(n_ctx, window + ubatch)` cells. |
| [`prober/gguf.rs`](src/prober/gguf.rs) | `file_type_name`: the quantization name of a GGUF `general.file_type` number, from the `LLAMA_FTYPE_*` enum in `llama.cpp/include/llama.h` (15 is Q4_K_M; 43 is `PUPS_E`, 2026-12-27); removed or unknown numbers give none (unit test `file_type_numbers_become_llama_cpp_quantization_names`). Before this the registry saved the bare number, which the App showed as "Quantization 15". `GgufHeader::parameter_count`: the weights in a file, every tensor's element count summed (Ollama's count, `fs/gguf/metadata.go`; unit test `parameter_count_is_the_sum_of_tensor_elements`). `GgufHeader::token_count`: the length of `tokenizer.ggml.tokens`, the vocabulary size llama.cpp gives the model (`llama-vocab.cpp`, `id_to_token.resize(n_tokens)`); the API checks `logit_bias` ids against it before generating (unit test `test_unretained_vocab_strings_preserve_summary_and_reject_truncation`; 248,320 for Qwen3.5-0.8B Q4_K_M, read live on 2026-11-23). Both counts come from the same array, so they match by the code; a live comparison with `llama_vocab_n_tokens` was not made. Reads the header into `ModelGeometry`. Which layers slide comes from the file's `sliding_window_pattern` array; when the file has only `sliding_window`, llama.cpp's own period for the architecture is used (`default_swa_pattern`: 2 for gemma2 and gpt-oss, 6 for gemma3, 5 for gemma3n, 4 or 8 for others, as `load_swa_pattern` in llama.cpp's model files), and layers after the trunk (MTP heads) are full. A gguf-split set (`<prefix>-NNNNN-of-NNNNN.gguf`) is sized as a whole: `split_siblings` names the other files the way llama.cpp's `llama_split_path` does, and `geometry_from_header` adds their tensors and file sizes, because llama.cpp loads every file of the set. Before this only the opened file counted; Qwen4-35B-A3B keeps its 11.52 GB n-gram table (`per_layer_token_embd.weight`) alone in file 2, so the plan missed it (run 104). A missing part is an error, as it is in llama.cpp (unit test `split_siblings_are_the_other_files_of_the_set_in_their_own_spelling`). |
| [`pups/`](src/pups/) | The Pack-of-Pups importer: one pack folder becomes one `qwen4exp` GGUF (see [Pack-of-Pups importer](#pack-of-pups-importer-srcpups)). |

## Pack-of-Pups importer (`src/pups/`)

**What it does:** `import_pack` converts a Pack-of-Pups folder (LoyalAI's ternary format for Qwen4-35B-A3B:
`pack.json`, the `experts-*.safetensors` files, `config.json` and the tokenizer files) into one GGUF v3 of
architecture `qwen4exp`, in the layout the fork's own converter (`conversion/qwen4exp.py`) produces. The 922
output tensors keep their type: the 80 expert tensors become the CPU type `PUPS_E` (44) and the lookup table
`PUPS_L` (45) of the bundled llama.cpp, 406 stay Q8_0, the rest F32 or BF16. `import_to_vault` writes
`<models>/chat/<id>/<id>.gguf` and registers the model. The entry points are `cluaiz import` and CEP
`models.import`.

**How it works:** `pack.rs` reads `pack.json` and the safetensors headers and checks the pack against its
contract (shapes, the expert shards, the step table). `kv.rs` turns `config.json` into the `qwen4exp.*` keys.
`mapping.rs` plans the 922 tensors with the fork converter's renames, merges and row reorders, and streams the
bytes of each (`decode.rs` packs ternary rows into `pups_e` blocks with the signs folded into the trits, Q8_0
groups stay as they are, native tensors are converted or copied). `tokenizer.rs` writes the vocabulary, the
merges, the token types and the chat template. `mtp.rs` reads the 30 tensors of an MTP GGUF and appends them as
block 40. `gguf_write.rs` is the GGUF writer. Nothing is held in memory whole.

**Decisions and why:**

| Decision | Why | Alternative not taken |
|---|---|---|
| The same tensors as the fork's converter, in the same order | the loader is the fork; a plan that differs from its converter is a bug | a layout of our own |
| The experts stay ternary | 32.2 B expert weights are 8.8 GB as `pups_e` and 34 GB as Q8_0 | requantize to Q8_0 |
| The pack's signs are folded into the trits | one decode path in the engine | a second sign tensor |
| A flat `.q` header is accepted | the published pack stores `.q` flat (one value per byte); the logical shape is in `pack.json` only | require logical shapes in the headers |
| Token type by the fork's rule | the fork's converter marks a `<|...|>`-shaped token CONTROL even when `special` is false | trust `special` alone |
| The chat template with LF | the pack's template file has CRLF line ends, the upstream file LF | keep CRLF |
| MTP tensors are copied byte for byte | they are the fork's types already (Q4_0, Q6_K, BF16, F32) | dequantize and requantize |
| Typed root causes `ModelExists` and `Cancelled` | CEP maps them to `model_exists` and `cancelled` | match on message text |
| The plan is pinned: 922 tensors, 406 Q8_0, 435 native, 80 experts, 1 lookup | the real pack is the only pack there is | counts alone |

**Measured** (2026-12-27, Windows 11, Core Ultra X7 358H, `cargo build -p cmd`, a debug build): on the real
pack the importer plans 922 tensors whose names equal the fork converter's `TensorNameMap` for 41 blocks (a
script compare), the tokenizer keys, the merges and the token types equal those of an MTP GGUF made by the
fork's converter, and the import wrote `pups-qwen4-35b-a3b.gguf`: 922 tensors, 16,374,053,216 bytes, in 1382 s.
The ternary experts decode at about 8 MB/s in a debug build; an optimized build was not measured. The header
check (tensor table, the 80 rotation weights, every `qwen4exp.*` key) passed, and every row of every tensor was
compared with an independent decode of the pack: 0 differences (experts 31,457,280 rows, lookup 160,003,584
rows, Q8_0 1,863,168 rows, native 266,686 rows). The Engine loaded the file as a CPU placement (weights 15.24 GB
in RAM, context 4096) and answered four questions; the chat speed is in
[`engine/llama/README.md`](../llama/README.md#pack-of-pups-ternary-types-llamacpp-fork).

A second import with `--mtp` (the user's `mtp-Qwen4-35B-A3B-Q4_0.gguf`) wrote 952 tensors and 16,860,847,392
bytes in 1166 s; its header has `block_count` 41 and `nextn_predict_layers` 1, and the 30 `blk.40.*` tensors are
byte for byte the ones of the MTP file (486,792,192 bytes compared with SHA-256). The sampled parity check passes
for it too.

## Native package capability contract

### Download preview metadata

The HF repository metadata request supplies task declarations and the available
GGUF/config architecture together. Missing architecture is displayed as Unknown,
not a guessed Transformer label. The local GGUF header remains authoritative after
download. Selected bundle sizing includes unique primary/shard, projector, MTP and
metadata paths; it is a download estimate, not a runtime memory requirement.

`tests/download_preview.rs` covers metadata precedence and full bundle accounting.
Its opt-in `live_download_preview_metadata` check reads only public metadata and file
lists using `CLUAIZ_PREVIEW_REPO`; it does not download weights or install a model.

2026-11-02 checks: release `download_preview` tests: 2 passed; model library:
24 passed, 1 opt-in ignored. The read-only live E4B check passed with architecture
`gemma4` and BF16/Q8_0/Q4_0 bundle sizes 15.1027/8.4950/5.2546 GiB (three files
each). `cargo build --release --offline -p cmd` completed. The resulting CLI preview
showed `gemma4` and 5.25 GB for the Q4_0 bundle; it was stopped at confirmation.
No inference or completed model installation was tested for this correction.

### Anonymous registry resolution

`fetcher/client.rs` owns catalogue resolution. It sends one bounded HTTP request with the original model ID and an optional distinct tagged-base fallback. Missing IDs, rate limits, client rejection and service failure remain distinct. HTTP redirects are not followed. Complete HF coordinates bypass the website; model files still use the existing downloader. No request-count telemetry or delayed batch is sent. Client markers are identification hints, not authentication. Website proxy secrets stay on the server and are never shipped in the Engine.

- **Shared header lifetime:** the single `GgufProber` keeps at most16 immutable GGUF headers in an LRU cache, keyed by canonical file path, byte length and modification time. Callers receive independent copies. Failed/truncated files are not cached; changed/deleted primaries and companions are rechecked. This is a stat cache, not a cryptographic identity guarantee. Geometry can consume the same parsed header through `geometry_from_header`; vocabulary strings beyond the retained summary are consumed without allocating strings, while truncation still fails.
- **Selected planning:** `InstalledStateRegistry::find` reuses the authoritative JSON/versioned-cache reader and resolves one existing primary without refreshing or writing other installed packages. Normal `load` retains migration/full-refresh behavior. Chat planning rebuilds selected config/projector evidence from current files and cached headers; it does not cache settings, live hardware or a complete plan.

- **Declarations:** text comes from tokenizer/text-embedding metadata. Image/audio declarations use explicit primary encoder flags and non-empty vision/audio config objects; null config is an explicit negative, missing/malformed config stays unknown, and contradictory declarations stay unknown. Model/folder name substrings do not enable these native inputs.
- **Projector inventory:** actual companion GGUF headers identify vision/audio encoders, including renamed files. Generic and modality-specific projector types are retained. Different profiles require explicit selection; precision variants of an identical profile use the existing asset selector and quantization parser. When the model header and `config.json` declare nothing about image or audio input (GGUF repositories such as ggml-org ship no `config.json`), the selected projector's `clip.has_vision_encoder` / `clip.has_audio_encoder` decide, as llama.cpp's mtmd does; an explicit model declaration always wins.
- **Pairing:** projector presence and metadata projection dimensions do not certify model compatibility. The pinned native implementation derives final output width differently by projector type; loaded mtmd must validate the chosen pair. Metadata compatibility therefore remains unknown here.
- **Taxonomy:** native chat audio input is separate from STT/TTS. Chat can declare text/image/audio and still output text; TTS text input/audio output and STT audio input/text output retain their task roles.
- **Refresh:** registry metadata optionally persists `PackageCapabilities`. Canonical primary identity and sorted GGUF/JSON file names, byte lengths and modification times invalidate evidence after primary/projector/sidecar changes. This is a stat fingerprint, not a content hash; replacements preserving every stat are not detected by this cache.
- **Registry storage:** `model_registry.json` is the only copy on disk; there is no `.bin` cache. The parsed registry is kept in RAM with a hash of the file's bytes, so a lookup reads the JSON and parses it again only when it changed. Existing missing-model cleanup is unchanged.
- **Tests:** generated GGUF v3 fixtures exercise metadata discovery, renamed companions, ambiguity, precision selection, old JSON round trips and asset refresh. Fixtures are compiled only under `cfg(test)`. A separate ignored read-only audit inspects an explicitly provided installed package; it does not load model weights for inference or alter registry/model files.
- **Remaining:** ONNX input-signature verification is a later backend phase. Raw declarations are not proof of model execution; loaded native capabilities, typed API dispatch, real media inference and document/video providers remain pending.

## ONNX graph and helper evidence

### Manifest-owned multi-graph exports

`cluaiz-core::model_assets` owns the supported asset manifest descriptions. Discovery, `PackageCapabilities` and the native Audio8 runtime consume the same asset definition; they do not maintain separate generator/codec/tokenizer filename lists. The initial descriptor covers the Audio8 FP16 valid-prefix export. Unknown manifest families retain generic discovery; this is not automatic support for arbitrary custom ONNX pipelines.

`fetcher/package_bundler.rs` reads bounded manifest metadata, validates its declared layout/default precision and replaces that export's component choices with one full synthesis bundle. Generator precision and codec precision are independent. Optional registration graphs are not standalone synthesis variants. Existing generic ONNX/STT and GGUF shard/projector grouping remain separate owners. Only the manifest default is exposed until runtime selection can share additional precision choices.

The manifest response's `x-repo-commit` pins its graph/weight tree and URLs to one commit. The primary `download_url` carries that revision without a required registry-field migration; older manifests retain `main`. The selected-file size includes metadata and weights. Nonstandard external-data references discovered from graph headers can require additional helpers during installation, so the initial preview is not a universal full-size guarantee.

Normal CLI and manual file selection share contract reconciliation. Single-primary install callers resolve the same full bundle. `validate_package` gates installation and CLI cache decisions; an incomplete cached package enters repair instead of returning “already downloaded”. Known required corrupt graph headers fail. Helper completion re-inspects newly fetched graphs for further external weights, attempting each missing asset once. Valid existing files are reused. Registry success is emitted only after completion; the registry terminal propagates installation errors.

Serialized capability records add an optional `asset_contract`. Refresh compares the current contract as well as file stats, so older records gain the contract without deleting registrations. File/asset presence still does not establish numerical execution, provider support, voice quality or realtime playback.

```mermaid
flowchart LR
    A["Pinned HF manifest and file tree"] --> C["Shared supported asset contract"]
    C --> P["One synthesis bundle and file preview"]
    P --> D["Existing file downloader and safe layout"]
    D --> G["Graph references and complete-package gate"]
    G --> R["Registry success"]
    C --> N["Native package paths and execution validation"]
```

Document extraction/chunking now belongs to `cluaiz-media::documents`, rather than model discovery. API and CLI consumers import that implementation directly; this crate has no forwarding ingestion module. Model registry/package discovery remains here.

- **Inspection:** `prober/onnx.rs` reads bounded protobuf input/output tensor names, dtype IDs, dimensions/symbols and top-level initializer external-data locations. It seeks past raw/packed weights without creating an ONNX Runtime session. It is signature extraction, not a complete ONNX checker or numerical execution proof. Unsupported/corrupt signatures remain unknown/errors; filenames do not establish capabilities.
- **Package contract:** `capabilities.rs` records primary-first graph signatures and metadata input declarations separately from runtime availability. Recognized tensor roles supply task evidence. Existing category/task declarations are preserved; positive graph tasks are added, including image embeddings for an ingest-category package. A vector is not an OCR answer.
- **Refresh:** recursive file-stat snapshots include nested helper files and weights. Directory symlinks are not traversed; recursion has a depth ceiling. Size/mtime identity is not cryptographic integrity.
- **Required assets:** tokenizer for ID inputs, processor for pixels/features, pooling config for supported unpooled text output, and referenced top-level initializer external files. Presence is checked inside the canonical package. Sparse/subgraph/attribute external data and all TTS-family-specific voice/phoneme dependencies are not comprehensively inventoried here.
- **Installation:** graph-parent assets move together to package root; shared helper folders such as `1_Pooling` keep their hierarchy. Deduplication uses actual destinations, so pooling config no longer removes/overwrites model config. Invalid/traversing repository paths and destination collisions fail.
- **Completion:** `ModelDownloader::install` calls `complete_onnx_assets` before registration. Missing known helpers come only from the selected repository's real tree. Shared metadata can live at repository root; external weights follow graph-relative location. Missing files/repository, cancellation and download errors propagate without another model's fallback config. Failed helper completion may leave resumable assets without successful registration.
- **Boundary:** asset presence does not validate contents, pairing, semantics or EP/device support; native task execution remains authoritative.

```mermaid
flowchart LR
    A["Selected graph"] --> B["Bounded signature / external-reference reader"]
    B --> C["Declarations and missing helper inventory"]
    D["Selected repository tree"] --> E["Safe layout and genuine helper download"]
    E --> C
    C --> F["Versioned registry and planner"]
    F --> G["Native task validates execution separately"]
```

## Tests

`cargo test -p cluaiz-models` on 2026-11-21 (Windows 11): 50 passed, 8 ignored (the ignored ones need the network, a
Hugging Face file or an installed model). Integration files: `download_preview.rs`,
`media_capabilities.rs`, `package_install.rs`, `real_geometry.rs`, `registry_resolution.rs`.

On 2026-12-27 (Windows 11, `--no-default-features`): 80 passed, 2 ignored in the library, 28 of them in
`pups/` on synthetic packs and GGUF files (the ternary blocks, the row reorders and merges, the metadata,
the token types, the MTP block read, the cancel flag). The real pack is reached by the ignored
`dump_plan_for_a_real_pack` (`CLUAIZ_PUPS_PACK_DIR`), which plans it and writes the plan to compare with the
fork's converter.

## Decisions
| Decision | Why | Alternative not taken |
|---|---|---|
| Saved catalogue data is authoritative, blank values included | a console edit must not be replaced by a probe or an import (project rule, catalogue data authority) | refresh from Hugging Face on every read |
| One GGUF header reader for every caller | the planner, `cluaiz show` and the API must see the same geometry | each caller parses the header |

## Pending

| Item | Why it matters | Needs |
|---|---|---|
| The 8 ignored tests have no recorded run | download and real-geometry paths are checked only in cloud runs indirectly | a recorded run with network and models |
