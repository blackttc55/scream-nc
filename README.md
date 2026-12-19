<div align="center">

<img src="assets/banner.svg" alt="Scream-NC — P100-native fast engine for Mistral 5 Nano" width="100%">

**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) running at ~109 tok/s on 2× Tesla P100 — a 2.19× decode speedup over Strata phase-1.**

[![License: MIT](https://img.shields.io/badge/license-MIT-22d3ee.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__60%20(Pascal)-76b900?logo=nvidia&logoColor=white)](#requirements)
[![GPUs](https://img.shields.io/badge/GPUs-2%C3%97%20Tesla%20P100%2016GB-a78bfa)](#architecture)
[![Context](https://img.shields.io/badge/context-256K-34d399)](#the-model)
[![Decode](https://img.shields.io/badge/decode-108.9%20tok%2Fs%20bench-f472b6)](#benchmarks)
[![Prefill](https://img.shields.io/badge/prefill-276.6%20tok%2Fs-fbbf24)](#benchmarks)
[![Tests](https://img.shields.io/badge/nc__unit__test-ALL%20PASS-10b981)](#benchmarks)

[**Benchmarks**](#benchmarks) · [**Architecture**](#architecture) · [**Quick start**](#quick-start) · [**What made it fast**](#what-made-it-fast) · [**The model**](#the-model) · [**Docs**](docs/)

</div>

---

## Why Scream-NC?

Mistral 5 Nano is a **95.2B-parameter MoE with only 6.7B active parameters** — but a naive P100 bring-up only managed ~49.8 tok/s. Scream-NC keeps the exact GGUF math, tokenizer and Strata serve protocol from phase 1, then replaces the execution backend with a **Pascal-native, peer-parallel design** built specifically for two P100s.

- **Both P100s run every MoE layer** — peer expert-parallel + split `lm_head` over P2P.
- **P100-native MXFP4 kernels** — E2M1 `half2` LUT, shared half activations, 512-thread W1, sorted dispatch.
- **Q8_0 dense with Q8_1 activation quant + software DP4A** on `sm_60`.
- **GDP recurrence rewrite**, MoE launch/plan overlap, MTP depth 2, exact-verified n-gram lookup drafting.
- **Balanced expert placement** — hot experts on the peer card overlap the main card's mixer path.
- **AVX-512 CPU expert fallback** — sequential-row MXFP4 GEMV, 15 threads, contiguous host arena.
- **256K context** — costs ~1.66 GiB over 128K on the main card.

### At a glance

| | Strata phase-1 baseline | **Scream-NC** | Improvement |
|---|---:|---:|---:|
| Decode · tg64 bench | 49.8 tok/s | **108.9 tok/s** | **2.19×** |
| Prefill · pp128 | 190 tok/s | **276.6 tok/s** | **1.46×** |
| Decode call profile | 41.7 ms | **~17.3 ms** | **2.4× faster** |
| Live smoke (`17×23 → 391`) | ~44–49 tok/s | **~130 tok/s** | **~2.8×** |
| Context window | 32K | **256K (262,144)** | **8×** |
| VRAM experts in use | layer split, 1 card active | **7,047 / 14,848 slots (47.5%)** | both cards active |

> Same model. Same 2× Tesla P100. No model quantization change beyond native **MXFP4 experts + Q8_0 dense**.

---

## Benchmarks

<p align="center">
  <img src="assets/benchmark.svg" alt="Scream-NC benchmark charts" width="100%">
</p>

**Reference box:** i9-9820X (10C/20T, AVX-512F/BW/DQ/VL), ~110 GiB DDR4-2400, **2× Tesla P100-PCIE-16GB** (`sm_60`, main = watercooled `65:00` x16, peer = air `18:00` x8), CUDA 12.9.2, g++-14.  
**Model:** `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (51.4 GiB, 95.2B total / 6.7B active).  
**Config:** `pp128 / tg64`, MTP depth 2, 262,144 ctx, `--promote 0`, 15 CPU threads, 0.35 GiB VRAM reserve, balanced peer expert placement.

### The final squeeze: 96.4 → 108.9 tok/s

| Change | What happened |
|---|---|
| **Balanced expert placement** (`NC_EXPERT_BALANCE=0.05`) | Route-profile slots are assigned greedily by expected route mass: main keeps `79/512` slots for the mixer/dense path while peer takes the `164/512` hot tier and runs experts concurrently with main. Total slots rise 234 → 243. |
| **Sequential-row AVX-512 CPU GEMV** | `nc_cpu_mxfp4_avx512.cpp` walks contiguous packed rows (384 B W1 / 2 KiB W2) instead of four interleaved strided rows. |
| **15 CPU threads + 0.35 GiB VRAM reserve** | 75% SMT optimum (leaves a core for the desktop), releasing 4 extra expert slots per card: `79 main + 164 peer` slots/MoE. |

Two clean repeats: **108.25 / 108.93 tok/s** decode, **274.0 / 276.6 tok/s** prefill. Live smoke: **~130 tok/s**.  
Historical thread sweep and profiles: [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

### Latest verification — 2026-12-19

The latest engine commit (`7c855c5`, ported from upstream Strata `7f95918`) adds a **GDP verify-history reset guard**:

- `reset_state()` clears the 4-slot GDP `q/k/v_conv_hist` and `ssm_hist` buffers.
- `step_mtp_greedy()` falls back to plain decode if any GDP layer lacks `ssm_hist`, instead of rolling back from stale history.

Verified with `nc_unit_test` (**ALL PASS**), clean repeats at **107.94–111.91 tok/s** decode / **276.6–277.4 pp**, and live smoke `17×23 → 391` at ~130 tok/s.  
Engineering log: [`docs/NEMOCHONK.md`](docs/NEMOCHONK.md).

---

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Scream-NC architecture" width="100%">
</p>

- **Main GPU (CUDA 0, watercooled P100 x16):** dense/router/GDP/DSA/wide-residual, 256K KV + indexer scratch, `lm_head` first half, and a focused expert pool (`79/512` slots/MoE).
- **Peer GPU (CUDA 1, air P100 x8):** hot expert tier (`164/512` slots/MoE), `lm_head` second half, direct-signal P2P synchronization. Peer experts overlap main's mixer path.
- **Host CPU + RAM:** remaining experts in a ~24.28 GiB arena, executed on sequential-row AVX-512 MXFP4 kernels across 15 threads.
- **Speculative decode:** GGUF MTP head (`blk.40`), depth 2, ~64–70% acceptance (~2.4 tok/step), plus exact-verified prompt n-gram lookup drafting (default `NC_LOOKUP_N=6`, opt-out `NC_LOOKUP=0`).

**VRAM at 256K context:** `~15.9 GiB` used per P100 with a `0.35 GiB` reserve; `7,047 / 14,848` total VRAM expert slots (`47.5%`, main 79 / peer 164 slots per MoE).  
Full design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quick start

### Requirements

- **2× Tesla P100-PCIE-16GB** (`sm_60`) with P2P enabled.
- CUDA **12.9.x**, `g++-14`, CMake ≥ 3.24, Ninja.
- ~110 GiB host RAM recommended for the 2-card expert-spill layout (64 GiB works with a 3rd P100 or a smaller layout).
- Model weights are **not included** — download them under the Mistral 5 Ecosystem Open-Weight License:

```bash
MODEL_DIR=$HOME/data/nano bash scripts/download-model.sh
```

The script fetches both `MXFP4_MOE` shards from `foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF` and verifies `SHA256SUMS.txt`.

### Build

```bash
git clone https://github.com/blackttc55/scream-nc.git
cd scream-nc
bash build.sh
# -> build/scream-nc, build/nc_unit_test, build/nc-quant-experts (sm_60)
```

`build.sh` looks for CUDA 12.9.2 at `~/Projects/Strata-build/cuda-12.9.2-glibc244`. Override with `CUDA=/opt/cuda`, `CUDACXX=/path/nvcc`, `CXX=g++-14`, `BUILD=...`, `JOBS=...`.

### Smoke test

```bash
bash scripts/run-cli.sh
# -> 391  ("What is 17*23?")
```

### Benchmark

```bash
bash scripts/run-bench.sh
# pp128 / tg64, MTP depth 2, 262144 ctx, 15 threads -> ~109 tok/s tg / ~276 pp

# reproduce the pre-balance thread sweep:
THREADS_LIST="8 10 12 14 16 18" bash scripts/bench-threads.sh
```

### OpenAI-compatible server

Scream-NC speaks the **Strata line protocol** (`--serve`). To expose `/v1`, use the Strata server fork from phase 1 — patched in [`patches/strata-phase1.patch`](patches/strata-phase1.patch):

1. Copy [`configs/strata-nemochonk-fast.example.json`](configs/strata-nemochonk-fast.example.json) to `~/.local/share/strata-nemochonk/strata-nemochonk-fast.json` and edit paths/model/tokenizer/route profile.
2. Install [`configs/strata-nemochonk-fast.service`](configs/strata-nemochonk-fast.service) as a user systemd unit.
3. Optional Pi/OpenAI client entry: [`configs/pi-models.example.json`](configs/pi-models.example.json).

GPU pinning on the reference box (`nvidia-smi 0 = 1070`, `1 = P100 18:00`, `2 = P100 65:00`):

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=2,1      # watercooled 65:00 -> CUDA0/main, air 18:00 -> CUDA1/peer
--gpu-ids 0 --peer-device 1
```

Full deployment notes — reasoning levels, tokenizer/alternation fix, rollback and flags: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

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
| **AVX-512 CPU experts** | `nc_cpu_mxfp4_avx512.cpp`, runtime dispatch, sequential-row GEMV, 15 threads | `cpu_sync` ~11.3 → 6.7 ms |
| **MTP depth 2 + static cache** | shorter verify window, `--promote 0`, route profile | 76 → 88.6 tok/s |
| **Prompt n-gram lookup** | exact-verified drafts from prompt/context history combine with MTP; copy-heavy prompt test 78 → 86.3 tok/s | **+10.7%**; opt-out `NC_LOOKUP=0`; `NC_LOOKUP_N=6` |
| **Balanced peer experts** | main 79 / peer 164 slots; hot experts on peer overlap mixer; `NC_EXPERT_BALANCE=0.05` | **96.4 → 108.9 tok/s**; prefill 240 → 276 |
| **Sequential AVX-512 CPU rows** | contiguous packed-row reads in CPU MXFP4 GEMV | +~3%; CPU miss path faster |
| **256K context** | 8 trunk + MTP DSA caches + indexer scratch (~13.25 KiB/token) | ~1.66 GiB vs 128K, small speed cost |

**Rejected after measurement** (kept gated/opt-in): lossy S2_K/S3_K/S4_K expert sidecars, GPU DMA expert cache, split GDP, LRU promotions (`--promote 3`), MTP depth 3. Details in [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

---

## The model

| | Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) |
|---|---|
| Params | **95.2B total / 6.7B active** |
| Blocks | 40 fused blocks: 32 GDP + 8 DSA, 28 latent-shortcut MoE + 4 dense; MTP `blk.40` |
| Experts | 512 experts, top-10, latent 768, inter 4096, **MXFP4** |
| Dense | **Q8_0** (token embedding, output, attention/SSM/dense/shared/latent projections) |
| Context | **262,144 live** (`--ctx 262144`; model supports up to 1,048,576) |
| GGUF | 51.39 GiB, 2 shards, native MXFP4 routed experts + Q8_0 dense + F32 norms/scales |
| License | Mistral 5 Ecosystem Open-Weight License (model files not included) |

The engine also carries architecture paths for **NemoChonk Flash-422B** (H=5632, latent 1536); that needs a 4×P100 target and a dedicated model/route profile. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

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
├── scripts/                  # download model, bench, thread sweep, route dump + merge, CLI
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

---

## Phase 1 foundation

Before Scream-NC, the model was brought up on a Strata fork: GGUF MTP loader, `--serve` protocol, Tekken tokenizer auto-generation, native Q8_0 dense on P100, route profile, offline S_K sidecar converter, tool-call parser and the Mistral v15 alternation-validator fix for Pi histories. The eleven phase-1 commits are preserved as a single format-patch: [`patches/strata-phase1.patch`](patches/strata-phase1.patch). Notes: [`docs/PHASE1-STRATA.md`](docs/PHASE1-STRATA.md).

---

## Credits & license

Scream-NC is **MIT-licensed** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).

It adapts patterns and conventions from [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100) (MIT) and derives its NemoChonk core from the Strata fork lineage (`Niko1221/Strata`, `RubenTorney/Strata`, MIT), which itself builds on sFNX (MIT). Model weights are **not redistributed**; download them from Hugging Face under their own license.

<div align="center">

**Scream-NC · built for the P100 holdouts.**

</div>
