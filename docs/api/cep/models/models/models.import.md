---
method: "models.import"
transport: "POST /v1/cep"
category: "models"
category_title: "Models & Engine Vault"
group: "models"
summary: "Converts a Pack-of-Pups folder (LoyalAI's ternary Qwen4) into one GGUF model and registers it, as `cluaiz import` does. A task: its progress is the bytes written, its result the model's id, folder and file"
scope: "write"
execution: "task"
mcp: true
owner_only: false
destructive: false
idempotent: false
params:
  - name: "id"
    type: "string | null"
    req: false
    desc: "The id the model gets (`pups-qwen4-35b-a3b` when absent)"
    example: null
  - name: "mtp"
    type: "string | null"
    req: false
    desc: "An MTP GGUF of this model: its MTP block is merged in as the last block"
    example: "models/mtp-Qwen4-35B-A3B-Q4_0.gguf"
  - name: "overwrite"
    type: "boolean"
    req: false
    desc: "Replace the model that has this id"
    example: null
  - name: "path"
    type: "string"
    req: true
    desc: "The Pack-of-Pups folder: `pack.json`, its safetensors files, `config.json` and the tokenizer files"
    example: "models/pack-of-pups"
request_payload: |
  {
    "id": 1,
    "jsonrpc": "2.0",
    "method": "models.import",
    "params": {
      "mtp": "models/mtp-Qwen4-35B-A3B-Q4_0.gguf",
      "path": "models/pack-of-pups"
    }
  }
response: |
  {
    "id": 1,
    "jsonrpc": "2.0",
    "result": {
      "task": {
        "method": "models.import",
        "status": "working",
        "task_id": "t_9a1c…"
      }
    }
  }
errors:
  - code: -32602
    type: "invalid_params"
    when: "`path` or `mtp` is empty, or `id` holds `/`, `\\` or `:`"
  - code: -32002
    type: "forbidden"
    when: "`path` or `mtp` is outside the caller's roots (`data.needs: \"roots\"`)"
  - code: -32005
    type: "model_exists"
    when: "A model with this id is installed already (from the task's result; `overwrite: true` replaces it)"
  - code: -32008
    type: "cancelled"
    when: "`tasks.cancel` stopped the import and its partial file was removed (from the task's result)"
  - code: -32010
    type: "model_import_failed"
    when: "The folder is not a complete pack, the MTP file does not match the model, the disk is short, or a file could not be written (from the task's result)"
---

# models.import

Converts a Pack-of-Pups folder into one GGUF model and registers it, as `cluaiz import` does. A Pack-of-Pups pack is LoyalAI's ternary format for Qwen4-35B-A3B: `pack.json`, the `experts-*.safetensors` files with one ternary value per expert weight, and the Q8_0, BF16 and F32 tensors beside them. The import keeps the expert weights ternary (the CPU types `PUPS_E` and `PUPS_L`) and writes one GGUF of architecture `qwen4exp` that the bundled llama.cpp loads natively.

It is a task: the first result is a handle, and the finished task holds the model's id and file.

## Endpoint, execution and permissions

| Property | Contract |
|---|---|
| Wire endpoint | `POST /v1/cep`; logical method `models.import` |
| Execution | Task: the first result is a handle; use `tasks.get` and `tasks.result` for the outcome |
| Required scope | `write` |
| Side effects | Writes `<models>/chat/<id>/<id>.gguf` and registers the model; publishes `model.imported` |

Send a Bearer token when API authentication is enabled. A successful HTTP status alone does not prove that the import succeeded: read the task's result. See [the common CEP contract](../../README.md).

## How it works

1. Resolve `path` and `mtp` against the workspace and check both against the caller's roots.
2. Start the task. It reads `pack.json`, the safetensors headers, `config.json` and the tokenizer files, and plans the output tensors.
3. Stream the tensors into `<id>.gguf.tmp`: the ternary experts become `PUPS_E`, the lookup table `PUPS_L`, every other tensor keeps its Q8_0, BF16 or F32 bytes. The signs of the ternary weights are folded into the stored values.
4. Rename the file to `<id>.gguf` and register the model. The task's progress is the bytes written.

With `mtp`, the 30 tensors of the MTP block are copied from that GGUF as the last block (`qwen4exp.block_count` is then 41 and `qwen4exp.nextn_predict_layers` 1). The MTP file must be the MTP GGUF of this model: its metadata and tensor shapes are checked against the pack, and nothing of it is requantized.

The import needs the size of the GGUF plus 2 GiB of free disk space. It stops before writing when the folder is not a complete pack.

## Parameters, defaults and value effects

| Parameter | Type | Required | Meaning, default and constraints |
|---|---|---|---|
| `path` | string | Yes | The pack folder. Absolute, or relative to the workspace. It must hold `pack.json` |
| `id` | string | No | The id the model gets. Default `pups-qwen4-35b-a3b`. It is a folder name, so it holds no `/`, `\` or `:` |
| `mtp` | string | No | An MTP GGUF of this model, merged in as the last block. Absolute, or relative to the workspace. Not merged when absent or empty |
| `overwrite` | boolean | No | Replace the model that has this id. Default `false` |

Unknown parameters are rejected. An optional parameter that is absent never fails the request.

## Request examples

### 1. The pack alone

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "models.import",
  "params": {
    "path": "models/pack-of-pups"
  }
}
```

### 2. With the model's MTP file and another id

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "models.import",
  "params": {
    "path": "models/pack-of-pups",
    "mtp": "models/mtp-Qwen4-35B-A3B-Q4_0.gguf",
    "id": "pups-qwen4-35b-a3b-mtp"
  }
}
```

## Response and field meanings

The first result is the task handle:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "task": {
      "task_id": "t_9a1c…",
      "method": "models.import",
      "status": "working"
    }
  }
}
```

While it runs, the task's progress is in bytes. When it ended, `tasks.result` holds:

| Field | Meaning |
|---|---|
| `model` | The id the model is registered under |
| `dir` | The model's folder in the vault |
| `file` | The GGUF that was written |
| `tensors` | How many tensors the GGUF holds (922 for the pack, 952 with the MTP block) |
| `bytes` | The size of the GGUF in bytes |
| `elapsed_ms` | How long the import took |

After it the model is listed by `models.list` and loads like any other GGUF (`models.load`, the chat API, `cluaiz run`).

On a Windows laptop (Core Ultra X7, 16 threads) a debug build of the Engine imported the 35B pack in 23 minutes
(`elapsed_ms` 1,382,000) and wrote 16,374,053,216 bytes. The experts decode at about 8 MB/s unoptimized.

## Errors and recovery

| Code / boundary | Meaning | Recovery |
|---|---|---|
| HTTP 401 | Missing or invalid token while authentication is enabled | Supply the configured token |
| `-32002` / principal | The caller has no `write` scope | Use a caller with `write` scope |
| `-32602` / `invalid_params` | `path` or `mtp` is empty, or `id` holds `/`, `\` or `:` | Send a folder path and a folder name as id |
| `-32002` / `forbidden` | `path` or `mtp` is outside the caller's roots | Add the folder to the caller's roots, or answer the approval (`data.needs: "roots"`) |
| `-32004` / `file_not_found` | `path` or `mtp` does not exist | Check the path |
| `-32005` / `model_exists` | A model with this id is installed already | Send `overwrite: true`, or remove the model first with `models.delete` |
| `-32008` / `cancelled` | `tasks.cancel` stopped the import | Its partial file is removed; start again |
| `-32010` / `model_import_failed` | The folder is not a complete pack, the MTP file does not match the model, the disk is short, or a file could not be written | Read the message; nothing half-written is registered |
