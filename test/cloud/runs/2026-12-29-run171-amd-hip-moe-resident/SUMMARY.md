# Run 171 (2026-12-29): AMD RX 6600M with the ROCm build, a MoE model bigger than the VRAM, expert layers on the GPU

## Question

The MoE split keeps every expert in RAM and gives the VRAM left to llama.cpp's MoE cache. On this
machine (a laptop card with a short PCIe link) that placement was slow. Is it faster to keep the
expert layers that fit in VRAM there and read their experts from VRAM, with no cache in between?
And how far is the MTP speculative decoding of this model from the reference engine?

## Setup

| Item | Value |
|---|---|
| Machine | Windows 11 (10.0.26100), AMD Radeon RX 6600M (`gfx1032`, 8 GB), i5-13600 (14 cores), 95.75 GB RAM |
| ROCm | the Python wheel SDK of the reference project: HIP 7.17 (`_rocm_sdk_devel`), `GPU_TARGETS=gfx1032` |
| Build | `cargo build -p cmd --no-default-features --features rocm` (the `build.rs` patch for the Windows ROCm build is in the same change) |
| llama.cpp | the `cluaiz/llama.cpp` fork at `4a097ae` (matches `llama-revision.txt`), built with the ROCm `clang++`, HIP backend on |
| Model | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (28.74 GB, `qwen4exp`, 41 layers, 256 experts, 8 active, 13.62 GB of experts) |
| Settings | 9 threads, KV Q8_0, 0.4 GB of VRAM kept free, MTP on, `--n-cpu-moe` only where the table says so |
| Home | `CLUAIZ_HOME=D:/Temp/cluaiz-home` (isolated), the model is loaded from its own path |

## 1. Placements (`cluaiz bench --placements`, generation tg48, one run)

`results/bench-placements.json`, the plans of the run in `results/placement-plans.txt`:

| Placement | n_cpu_moe | t/s |
|---|---|---|
| MoE split, every expert in RAM, 4.2 GB MoE cache | 41 | 8.39 |
| **MoE split, expert layers on GPU (12 of 41 layers in VRAM)** | 29 | **14.22** |
| GPU + RAM split (16 of 41 blocks on the GPU) | 0 | 10.73 |
| CPU only | 0 | 9.82 |

The expert layers on the GPU are 1.70x faster than the cache placement, and faster than the CPU
only placement. The same run on an L4 (run 13c, gpt-oss-20b, PCIe 4.0 x16) gave the opposite order:
52.9 t/s with the cache against 35.6 t/s with whole layers resident. The link, not the model, decides.

## 2. The plan after the measurement

`results/plan-after-measurement.txt`: the next load of the same model with the same settings picks
the measured placement, and says so:

```
MoE split, expert layers on GPU: measured faster (14.2 t/s vs 8.4 t/s for MoE split)
```

## 3. MTP draft window and confidence threshold

`results/mtp-window.txt`: the same placement (`--n-cpu-moe 30`), generation of 128 tokens, greedy.
`CLUAIZ_MTP_N_MAX` is the number of tokens one draft may hold, `CLUAIZ_MTP_PMIN` the least
probability the drafter gives a guess (llama-server's `--spec-draft-p-min`).

| Draft window | p_min | t/s | Guesses kept |
|---|---|---|---|
| 1 | 0 | **18.07** | 79% |
| 2 | 0 | 15.75 | 53% |
| 3 | 0 | 13.84 | 38% |
| 4 | 0 | 11.74 | 27% |
| 6 | 0 | 9.15 | 18% |
| 8 | 0 | 7.23 | 14% |
| 4 | 0.3 | 12.18 | 31% |
| 8 | 0.3 | 10.27 | 25% |
| 4 | 0.5 | 15.21 | 58% |
| 8 | 0.5 | 16.60 | 70% |
| 4 | 0.7 | 15.43 | 70% |
| 8 | 0.7 | 15.29 | 70% |
| 4 | 0.8 | 15.22 | 76% |
| 8 | 0.8 | 15.20 | 76% |

One token per draft is the best for this model. The reason is in the model file: the NextN block of
this checkpoint carries its own experts (`blk.40.nextn.ffn_{gate,up,down}_exps.weight`, 150,994,944
bytes each), so every extra guess costs a whole MoE layer forward. The confidence threshold raises
the share of guesses that are kept (70% at 0.5 with a window of 8) but not enough to pay for the
drafts that are thrown away.

## 4. The reference engine

The reference project (PolyStrata) records in its own log for the same model on this machine:

```
strata-poly: qwen4: MTP 2-bit shortlist draft head active (rows=248320/248320, table=151.6 MiB)
strata-poly: loaded in 3.3 s; 1145 of 10496 routed experts in VRAM (1.5 GiB), 9 CPU threads
strata-poly: MTP window 8 (cumulative confidence threshold 0.52)
strata serve: prompt 34 tokens ... 4850 generated in 119696 ms (40.5 tok/s), drafts accepted 2404 of 2839
```

Its draft head is a 151.6 MiB two bit shortlist table with a window of 8 and an 85% acceptance rate.
The nextn layer of the GGUF cannot reach that: it predicts one token and it costs a full MoE layer
per guess. The expert residency is frequency based (the `expert-profile.txt` of the reference
project, one line per expert with its use count), where llama.cpp's cache is not.

## What the change in this run does

- `engine/plan`: a new candidate, `MoE split, expert layers on GPU`, keeps the expert layers that
  fit in the VRAM the plan may use on the GPU, without a MoE cache. It is a candidate and not the
  rule order pick, because the cache wins on a fast link. `cluaiz bench --placements` measures it
  and the planner then loads the faster placement.
- The MTP default for `qwen4exp` stays one token per draft. The table above measures it.
