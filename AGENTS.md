# AGENTS.md: Cluaiz Engine

Instructions for AI coding agents working in this repository. People read [CONTRIBUTING.md](CONTRIBUTING.md);
both say the same thing.

Cluaiz is an AI engine in Rust. One process runs GGUF models through a linked llama.cpp fork and ONNX models
through ONNX Runtime, and serves chat, speech, vision, embeddings, documents, memory, tools, agents and flows over
one API.

## Where things are

| Folder | What it holds |
|---|---|
| `cmd/` | the `cluaiz` command line |
| `api/` | the HTTP server: OpenAI-style routes, CEP at `POST /v1/cep`, MCP at `/mcp`; CEP methods are registered in `api/src/cep/methods/<group>.rs` |
| `cep/` | CEP, the Cluaiz Engine Protocol: the JSON-RPC envelope, method registry, scopes, approvals, tasks. Protocol only: no HTTP, no models |
| `engine/` | `core`, `hardware`, `models`, `plan` (placement), `runtime`, `llama`, `onnx`, `media` |
| `context/` | context planning: which parts of a conversation go into the prompt |
| `agents/` | installed tools (skills, plugins, MCP), the agent loop, approvals, the OS sandbox |
| `security/` | `permission.json`: listen address, API keys, agent permissions |
| `automation/` | flows, outside the Engine: `core` (format, checks, runner; no Engine code) and `host` (the `automations.*` methods) |
| `terminal/` | the interactive terminal client's drawing and input |
| `ffi/` | the C library (`cluaiz_cep`): `cep_call(json)` and `cep_free` |
| `tools/` | developer tools that never ship: `cluaiz-builder`, `cldr/make_numbers.py` |
| `docs/` | user and API documentation; `docs/api/cep/` has one page per CEP method |
| `test/` | tests that need a whole Engine, a real model or a real machine, and their recorded results |

Every folder has a README with its decisions. Read the README of a folder before changing it. A README starts
with `<!-- name: ... description: ... -->`; `docs/tools/check_docs.py` fails without it.

Crate names are not always the folder name: `cmd`, `cluaiz-hw` (`engine/hardware`), `llama-engine`,
`onnx-engine`, `cluaiz-automation` (`automation/core`), `cluaiz-builder` (`tools/cluaiz-builder`). The others
are `cluaiz-<folder>`.

## Build and test

```bash
cargo build -p cmd                      # the cluaiz binary; build only this package
cargo test -p <crate>                   # the crate you changed, e.g. -p cluaiz-core
cargo test -p cluaiz-cep -- --test-threads=1   # the event bus is shared by the process; parallel tests flake
python docs/tools/check_docs.py         # after any change under docs/ or to any README.md
python docs/tools/build_index.py        # after adding, moving or describing a docs page or README
CEP_DOCS_WRITE=1 cargo test --release -p cluaiz-api --test cep_docs   # rewrites the generated block of each CEP page
```

- Build only `-p cmd`. A full workspace build compiles llama.cpp and takes very long (about 25 minutes with CUDA).
- The llama.cpp source is the submodule `engine/llama/llama.cpp` (the `cluaiz/llama.cpp` fork). When it is not
  checked out, `engine/llama/build.rs` clones the fork at the commit in `engine/llama/llama-revision.txt`.
  When you move the submodule, set that file to the same full commit in the same change; CI compares the two.
- The build needs CMake, a C++ toolchain and libclang (bindgen). On Windows, clang, Ninja and LLVM OpenMP give the
  fast CPU backends; without them the build goes on with the slower MSVC ones.
- Aliases in `.cargo/config.toml`: `cargo build-core`, `cargo build-drivers`, `cargo build-all`.
- CI (`rust-tests.yml`) tests only `cluaiz-core`, `cluaiz-hw`, `cluaiz-models`, `cluaiz-plan`, `cluaiz-context`,
  `cluaiz-security`, `cluaiz-media`, `cluaiz-automation`, `cluaiz-builder` and `cluaiz-cep`. Run the tests of
  `api`, `cmd`, `agents`, `terminal`, `ffi`, `cluaiz-automation-host`, `cluaiz-runtime`, `llama-engine` and
  `onnx-engine` yourself; they are not in CI. No workflow runs `cargo fmt` or `cargo clippy`.
- Live tests start their own server on an isolated home, `CLUAIZ_HOME=<a temporary folder>`, port 8011, never the
  developer's `~/.cluaiz` or port 8000. Use a small model.
- `test/comprehensive_e2e_trace/` is excluded from the workspace; it needs a sibling `../cluaiz-tools` checkout.

## Rules for code

- One task per commit and per pull request. Title: `type(scope): description`, for example
  `fix(api): refuse an empty model id`.
- Layers: code above `engine/` reaches a model only through `engine/runtime`, and only `engine/runtime` depends
  on `llama-engine`. `cluaiz-core` depends on no other engine crate (only `context`), `cluaiz-hw` only on
  `cluaiz-core`, and nothing in `engine/` depends on `api`, `agents` or `cmd`. The Engine never depends on
  Automation: `cmd` installs it, and its steps reach the Engine only through CEP methods and the chat pipeline.
- A new Engine operation is a CEP method (`group.verb`) with its page in `docs/api/cep/`, not a new REST route.
  Its params struct has `#[serde(deny_unknown_fields)]`, it has one scope and a real example; a bad name, a
  duplicate or a missing example panics at start. CEP version 1 is frozen: add methods and optional fields,
  never rename or remove one. The `---` block of a method page is generated; `api/tests/cep_docs.rs` fails
  when a method changed and its page did not.
- Optional request fields never fail a request when they are missing.
- Unfinished code returns `not_implemented`, never a fake success or dummy data.
- Update the README of every folder you touch in the same change.
- No secrets, tokens or personal paths in code, logs, tests or docs.
- Do not change the installer or download code (`install.sh`, `install.ps1`, `cluaiz pull`) unless the issue
  agreed on it.
- Docs and READMEs: plain English, short sentences, no em dashes, only what the code does and what was measured.
  Link with relative `.md` paths. A docs page is on the website only when `docs/registry.json` lists it.

## Before you open a pull request

Work on a branch in a fork. This repository keeps only `main`, and each pull request is squash-merged.

1. Search the open pull requests and the issue. If someone already works on it, stop and tell the user.
2. A typo-only or style-only change is not a pull request. Stop and tell the user.
3. Build, run the tests, and keep their output for the template.
4. Remove stray files from the diff: notes, plans, logs, test output.
5. Keep it under 800 changed lines. Split a larger change, agreed in its issue first.
6. Fill in every section of [the pull request template](.github/pull_request_template.md): what and why, issue,
   how it was tested (commands and output), machine, tested against, status. The PR check is strict: "Issue"
   must link an issue (`Closes #123`), "Status" must say "tested and working" or "partly tested", and a
   first-time contributor keeps one open pull request.
7. Ask the user before `git push` or `gh pr create`. The user is responsible for every line.
