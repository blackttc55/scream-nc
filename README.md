# Scream-NC

![Scream-NC](assets/banner.svg)

**A P100-native, Scream-P100-inspired fast engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on 2× Tesla P100.**

[![License: MIT](https://img.shields.io/badge/license-MIT-22d3ee.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__60%20(Pascal)-76b900?logo=nvidia&logoColor=white)](#requirements)
[![GPUs](https://img.shields.io/badge/GPUs-2%C3%97%20Tesla%20P100%2016GB-a78bfa)](#architecture)
[![Context](https://img.shields.io/badge/context-256K-34d399)](#benchmarks)
[![Decode](https://img.shields.io/badge/decode-96.4%20tok%2Fs%20bench-f472b6)](#benchmarks)
[![Model](https://img.shields.io/badge/model-NemoChonk%2095B--A7B%20MXFP4%2FQ8__0-fbbf24)](#the-model)

Scream-NC is the standalone engine created while bringing **Mistral 5 Nano** to a pair of
Tesla P100s. It keeps the model math, GGUF loader, tokenizer and Strata line protocol from the
phase-1 bring-up, then swaps the execution backend for the **Scream-P100** playbook:

- **Both P100s run every MoE layer** (peer expert-parallel + split `lm_head` over P2P)
- **P100-native MXFP4 expert kernels** (E2M1 `half2` LUT, W1 512-thread, sorted groups)
- **Q8_0 dense with Q8_1 activation quant + software DP4A** on `sm_60`
- **GDP recurrence rewrite**, **MoE launch/plan overlap**, **MTP depth 2**
- **Route-profile static expert cache** + **AVX-512 CPU expert fallback** (14 threads optimum)
- **256K context** for ~0.41 GiB extra VRAM

| | Strata phase-1 baseline | **Scream-NC** |
|---|---:|---:|
| Decode (tg64 bench) | 49.8 tok/s | **96.4 tok/s** |
| Prefill (pp128) | 190 tok/s | **240.5 tok/s** |
| Decode call profile | 41.7 ms | **~20 ms** |
| Live smoke (17×23 → 391) | ~44–49 tok/s | **~100 tok/s** |
| Context | 32K | **256K (262,144)** |

---

## Benchmarks

![Benchmark charts](assets/benchmark.svg)

Reference box: i9-9820X (10C/20T, AVX-512), ~110 GiB DDR4-2400, 2× Tesla P100-PCIE-16GB
(sm_60, main = watercooled `65:00` x16, peer = air `18:00` x8), CUDA 12.9.2, g++-14.
Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (51.4 GiB, 95.2B total / 6.7B active).
Config: `pp128 / tg64`, MTP depth 2, 262,144 ctx, `--promote 0`, 14 CPU threads.

### CPU thread sweep

| CPU threads | Decode tg64 (tok/s) | Prefill pp128 (tok/s) |
|---:|---:|---:|
| 8 | 90.0 | 211.2 |
| 10 | 92.8 | 226.3 |
| 12 | 95.2 | 237.3 |
| **14** | **96.4** | **240.5** |
| 16 | 85.2 | 240.0 |
| 18 | 80.9 | 243.2 |

20 threads was not tested intentionally — leave a core free for the desktop. Full breakdown,
profile table, VRAM layout and rejected experiments: [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

---

## Architecture

![Scream-NC architecture](assets/architecture.svg)

- **Main GPU (CUDA 0, watercooled P100 x16):** dense/router/GDP/DSA/wide-residual, 256K KV +
  indexer scratch, `lm_head` first half, and the first expert pool (`75/512` slots/MoE).
- **Peer GPU (CUDA 1, air P100 x8):** second expert pool (`159/512` slots/MoE), `lm_head`
  second half; both cards compute expert halves concurrently over P2P.
- **Host:** remaining experts (~25 GiB arena) run on AVX-512 CPU kernels; a route-profile file
  ranks experts per MoE layer (`75 + 159 = 234/512` VRAM slots at 256K).
- **Speculative decode:** GGUF MTP head (`blk.40`), depth 2, ~64–70% acceptance (~2.4 tok/step).

Full design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quick start

### Requirements

- 2× Tesla P100-PCIE-16GB (`sm_60`) with P2P enabled; sm_60-only CUDA kernels.
- CUDA 12.9.x, `g++-14`, CMake ≥ 3.24, Ninja, Python not required for the engine itself.
- ~110 GiB host RAM recommended for the 2-card expert-spill layout (64 GiB works if you move
  to a 3rd P100 or run only this model).
- Model files (not included — Mistral 5 Ecosystem Open-Weight License):

```bash
MODEL_DIR=$HOME/data/nano bash scripts/download-model.sh
```

The script fetches the two MXFP4_MOE shards from
`foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF` and verifies `SHA256SUMS.txt`.

### Build

```bash
git clone https://github.com/blackttc55/scream-nc.git
cd scream-nc
bash build.sh
# -> build/scream-nc, build/nc_unit_test, build/nc-quant-experts (sm_60)
```

`build.sh` looks for a local CUDA 12.9.2 at `~/Projects/Strata-build/cuda-12.9.2-glibc244`;
override with `CUDA=/opt/cuda`, `CUDACXX=/path/nvcc`, `CXX=g++-14`, `BUILD=...`, `JOBS=...`.

### Direct CLI smoke test

```bash
bash scripts/run-cli.sh
# -> 391  ("What is 17*23?")
```

### Benchmark

```bash
bash scripts/run-bench.sh
# pp128 / tg64, MTP depth 2, 262144 ctx, 14 threads -> ~96 tok/s tg / ~240 pp

# reproduced the thread sweep:
THREADS_LIST="8 10 12 14 16 18" bash scripts/bench-threads.sh
```

### OpenAI-compatible server

The engine speaks the Strata line protocol (`--serve`); to expose `/v1`, use the Strata server
fork from phase 1 (patched in [`patches/strata-phase1.patch`](patches/strata-phase1.patch)):

1. Copy and edit [`configs/strata-nemochonk-fast.example.json`](configs/strata-nemochonk-fast.example.json)
   to `~/.local/share/strata-nemochonk/strata-nemochonk-fast.json` (paths, model, tokenizer,
   route profile).
2. Install [`configs/strata-nemochonk-fast.service`](configs/strata-nemochonk-fast.service) as a
   user systemd unit.
3. Optional Pi/OpenAI client entry: [`configs/pi-models.example.json`](configs/pi-models.example.json).

GPU pinning on the reference box (`nvidia-smi 0 = 1070`, `1 = P100 18:00`, `2 = P100 65:00`):

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=2,1      # watercooled 65:00 -> CUDA0/main, air 18:00 -> CUDA1/peer
--gpu-ids 0 --peer-device 1
```

Full deployment, reasoning levels, tokenizer/alternation fix, rollback and flags:
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

---

## What made it fast

| Lever | What changed | Impact |
|---|---|---|
| **Peer expert-parallel** | both P100s compute expert halves each MoE layer over P2P | no idle card per layer; 49.8 → 72.7 tok/s stage |
| **P100 MXFP4 kernels** (`src/nc_fast_kernels.cu`) | 256-entry E2M1 `half2` LUT, shared half activations, templated group count 1–4, sorted dispatch, W1 512-thread/64-row | ~2.4× faster than old grouped kernels |
| **Q8_0 + DP4A dense** | Q8_1 activation quant + software DP4A (`sm_60` vmad), 4 rows/warp, stride-aware | ~1.8–2.2× at M=4; `gdp_fused` 0.27 → 0.146 ms |
| **Split `lm_head`** | rows split across both GPUs, P2P hidden copy + peer logits gather | `draft_head` 4.6 → 2.8 ms; `verify_head` 1.8 → 1.4 ms |
| **GDP recurrence rewrite** | `nc_gdp_recurrence_fast`: warp per `(head, 2 dv rows)`, 4 dk/lane, shuffles only | `mix_gdp` 11.5 → ~6.0 ms |
| **MoE planning overlap** | router/down launched before mixer; event sync + host plan after mixer/wide-write | `moe_begin` 2.7 → 1.7 ms |
| **AVX-512 CPU experts** | `nc_cpu_mxfp4_avx512.cpp`, runtime dispatch, 14 threads | `cpu_sync` ~11.3 → 6.2–7.4 ms |
| **MTP depth 2 + static cache** | shorter verify window, `--promote 0`, route profile | 76 → 88.6 → **96.4 tok/s** |
| **256K context** | DSA scratch + KV growth absorbed by trimming a few slots | +0.41 GiB, negligible speed cost |

Rejected after measurement (kept gated/opt-in): lossy S2_K/S3_K/S4_K expert sidecars, GPU DMA
expert cache, split GDP, LRU promotions (`--promote 3`), MTP depth 3. Details in
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

---

## The model

| | Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) |
|---|---|
| Params | 95.2B total / 6.7B active |
| Blocks | 40 fused blocks: 32 GDP + 8 DSA, 28 latent-shortcut MoE + 4 dense; MTP `blk.40` |
| Experts | 512 experts, top-10, latent 768, inter 4096, **MXFP4** |
| Dense | **Q8_0** (token embedding, output, attention/SSM/dense/shared/latent projections) |
| Context | 262,144 live (`--ctx 262144`; model supports up to 1,048,576) |
| GGUF | 51.39 GiB, 2 shards, native MXFP4 routed experts + Q8_0 dense + F32 norms/scales |
| License | Mistral 5 Ecosystem Open-Weight License (model files not included) |

The engine also carries architecture paths for **NemoChonk Flash-422B** (H=5632, latent 1536);
that needs a 4×P100 target and a dedicated model/route profile. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## Repository layout

```text
.
├── build.sh                  # standalone CMake/Ninja build (sm_60)
├── CMakeLists.txt            # scream-nc, nc_unit_test, nc-quant-experts
├── src/                      # engine core, kernels, CPU fallbacks, CLI/bench/serve
├── include/strata/           # DP4A helpers, S_K codec headers
├── bench/                    # standalone kernel microbenchmarks
├── assets/                   # banner, architecture and benchmark SVGs
├── configs/                  # Strata server config, systemd unit, Pi models, route profile
├── scripts/                  # download model, bench, thread sweep, route profile dump
├── patches/                  # phase-1 Strata fork patch + commit lists
├── benchmarks/logs/          # raw measured logs (thread sweep, profiles, stages)
└── docs/
    ├── PERFORMANCE.md        # measurements, profiles, rejected experiments
    ├── ARCHITECTURE.md       # data plane and kernels
    ├── DEPLOYMENT.md         # systemd, server, GPU pinning, tokenizer fix, rollback
    ├── NEMOCHONK.md          # engineering log / milestone history
    ├── PHASE1-STRATA.md      # phase-1 foundation and patch
    ├── PROVENANCE.md         # source attribution
    └── ROADMAP.md            # 3×/4×P100, RAM, Flash-422B, next engine work
```

## Phase 1 foundation

Before Scream-NC, the model was brought up on a Strata fork: GGUF MTP loader, `--serve`
protocol, Tekken tokenizer auto-generation, native Q8_0 dense on P100, ROUTE profile, offline
S_K sidecar converter, tool-call parser and the Mistral v15 alternation-validator fix for Pi
histories. The eleven phase-1 commits are preserved as a single format-patch:
[`patches/strata-phase1.patch`](patches/strata-phase1.patch). Notes: [`docs/PHASE1-STRATA.md`](docs/PHASE1-STRATA.md).

## Credits & license

Scream-NC is MIT-licensed — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md). It adapts
patterns and conventions from [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100)
(MIT) and derives its NemoChonk core from the Strata fork lineage (`Niko1221/Strata`,
`RubenTorney/Strata`, MIT), which itself builds on sFNX (MIT). Model weights are not
redistributed; download them from Hugging Face under their own license.
