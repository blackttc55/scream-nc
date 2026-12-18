# Performance notebook

All numbers below are measured on the reference box unless marked as an estimate.

## Reference box

| Component | Specification |
|---|---|
| CPU | Intel i9-9820X (Skylake-X), 10C/20T, AVX-512F/BW/DQ/VL (no VNNI/VBMI) |
| System RAM | ~110 GiB visible DDR4-2400 (mixed 8-DIMM; measured triad ~43.8 GB/s, ~88 ns) |
| GPU 0 / main | Tesla P100-PCIE-16GB, sm_60, bus `65:00.0` x16 (watercooled), 1328/715 MHz, 250 W |
| GPU 1 / peer | Tesla P100-PCIE-16GB, sm_60, bus `18:00.0` x8 (air), 1328/715 MHz, 250 W |
| P2P | P100 ↔ P100 peer access available |
| Software | CUDA 12.9.2, g++-14, NVIDIA 580.196.07, CMake/Ninja, sm_60 only |
| Model | Mistral 5 Nano `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (95.2B total / 6.7B active), 51.4 GiB GGUF pair |

GPU pinning used in the live service:

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=2,1      # nvidia-smi GPU2 (65:00 watercooled) → CUDA0, GPU1 (18:00 air) → CUDA1
--gpu-ids 0 --peer-device 1
```

`nvidia-smi` order is `0 = GTX 1070 17:00`, `1 = P100 18:00`, `2 = P100 65:00`.
Default CUDA order without the environment override is `0 = 18:00`, `1 = 65:00`, `2 = 1070`.

## Headline results (pp128 / tg64, MTP depth 2, 262,144 ctx)

| Stage | Decode tg64 (tok/s) | Prefill pp128 (tok/s) | Notes |
|---|---:|---:|---|
| Phase-1 Strata baseline | 49.8 | 190.0 | 41.7 ms/call; `moe_finish` 23.0 ms, `mix_gdp` 11.5 ms |
| Scream-NC: peer expert-parallel + fast kernels | 72.7 | 236.0 | P100 MXFP4 LUT kernels + Q8_0/DP4A dense |
| + MTP depth 2 | 88.6 | 226.3 | shorter verify window than depth 3 |
| **Final: overlap + W1-512 + 14 CPU threads** | **96.4** | **240.5** | live shaped config; live short chat smoke ~100 tok/s |

Live validation: OpenAI/Strata smoke `17*23 → 391`, streaming ~92 tok/s, tool call (`get_weather {"city":"Paris"}`) verified. The table's `VRAM Hit%` column in engine output reports **main-card hits only** (`vram_expert_hits / lookups`); peer hits are tracked separately.

## CPU thread sweep

Same config each run (2×P100 peer, 262,144 ctx, MTP depth 2, pp128/tg64, service stopped). 20 threads was deliberately not tested — leave a core free for the desktop.

| CPU threads | tg64 tok/s | pp128 tok/s | VRAM experts |
|---:|---:|---:|---:|
| 8 | 89.98 | 211.17 | 45.7% |
| 10 | 92.83 | 226.26 | 45.7% |
| 12 | 95.17 | 237.30 | 45.7% |
| **14** | **96.40** | **240.54** | 45.7% |
| 16 | 85.15 | 239.98 | 45.7% |
| 18 | 80.89 | 243.23 | 45.7% |

14 threads is the best decode setting on this 10C/20T chip (80% SMT = 16 threads was previously the default; 18 regressed further). Raw logs: [`benchmarks/logs/`](../benchmarks/logs/).

## Decode profile

Representative per-call profile (`NC_PROFILE=1`, 2×P100 peer, final kernels, MTP2):

| Phase | ms/call |
|---|---:|
| total | ~20 ms (verify-heavy; step ~25.5 ms incl. MTP overhead) |
| `moe_finish` | 8.6–9.1 |
| `mix_gdp` | 5.98–6.0 |
| `mix_dsa` | 1.33 |
| `moe_begin` | 1.70 |
| `dense` | 0.75 |
| `wide_read` | ~0.9 |
| `wide_write` | ~0.4 |
| `cpu_sync` (inside `moe_finish`) | 6.2–7.4 |

MTP step profile (depth 2): ~25.5 ms/step — `verify_fwd` 20.7–21.6, `draft_mtp` 1.2–1.3, `draft_head` 1.9, `verify_head` 1.2; acceptance ~64–70%, 2.3–2.4 tok/step.

## VRAM / RAM layout (262,144 context)

| GPU | Role | Dense | KV + scratch | Expert slots | Experts GiB |
|---|---|---:|---:|---:|---:|
| GPU2 watercooled | main / CUDA0 | 6.85 GiB | 0.76 GiB | 75 / 512 (14.6%) | 6.77 |
| GPU1 air | peer / CUDA1 | — (lm_head half) | — | 159 / 512 (31.1%) | 14.35 |
| **Total** | | | | **234 / 512 per MoE** | **21.12** |

- VRAM experts: **6786 / 14848 (45.7%)**; host expert arena **25.10 GiB**.
- Route profile top-234 per-layer slots cover ~86% of the profile's route mass (rank-0..74 ~51%, rank75..233 ~35%). Benchmark prompt hit rates differ from the profile; the main-card-only metric was 49.1% at 14 threads.
- 128K → 256K context costs only **~0.41 GiB** on main (DSA indexer scores `512 × ctx` fp32: +256 MiB; KV/indexer cache: +~160 MiB), absorbed by trimming a few main expert slots. Live used: GPU2 15,548 MiB / 722 free; GPU1 15,498 MiB / 772 free.

## What moved the needle

| Change | Effect |
|---|---|
| **Fast P100 MXFP4 expert kernels** (`nc_fast_kernels.cu`) — 256-entry E2M1 `half2` LUT, shared half activations, templated group count 1..4, sorted group dispatch | ~2.4× faster than old grouped kernels |
| **Peer expert-parallel both P100s** — main dense/KV/head + peer expert tier; both cards run expert halves each layer over P2P | eliminated idle card per layer; enabled 72.7 tok/s stage |
| **Split `lm_head`** across both P100s via P2P + peer logits gather | `draft_head` 4.6 → 2.8 ms; `verify_head` 1.8 → 1.4 ms |
| **Q8_0 dense fast path** — Q8_1 activation quant + software DP4A (sm_60 vmad), 4 rows/warp | ~1.8–2.2× at M=4; `gdp_fused` 0.27 → 0.146 ms, `dense_w2` 0.229 → 0.103 ms |
| **GDP recurrence rewrite** (`nc_gdp_recurrence_fast`) — warp per `(head, 2 dv rows)`, 4 dk/lane, warp shuffles only | `mix_gdp` 11.5 → ~6.0 ms |
| **MoE launch/plan overlap** — router/down launch before mixer; event sync + host plan after mixer/wide_write | `moe_begin` 2.7 → 1.7 ms |
| **AVX-512 CPU MXFP4 kernels** (`nc_cpu_mxfp4_avx512.cpp`) runtime dispatch + 14 threads | `cpu_sync` ~11.3 → 6.2–7.4 ms |
| **MTP depth 3 → 2** | shorter verify window; bench 76 → 88.6 tok/s |
| **`--promote 0` + route profile** | static route-profile cache beat LRU promotion; hit rate ~44% → ~84–88% (profile-weighted) |
| **256K context** | only ~0.41 GiB extra, negligible speed cost |

## Tried and rejected (kept opt-in or removed)

- **S2_K / S3_K / S4_K expert sidecars** (`nc-quant-experts`, `NC_EXPERT_S2K`): S2 fits 99.7% experts in VRAM and ran ~42.5 tok/s MTP0, but row cos ~0.87–0.92 → gibberish. S3 (cos ~0.97) still garbled; S4 (cos ~0.9926) had no VRAM win. Default remains exact MXFP4.
- **GPU DMA expert cache** (`NC_GPU_EXPERT_CACHE=1`): serialized host→VRAM copies on the compute stream → 35.6 ms copy time, 30.3 tok/s (regressed from 49.8). Gated off.
- **Split GDP projection** (`NC_SPLIT_GDP=1`): P2P copy/sync + lost expert slots regressed bench 82 vs 90 tok/s. Gated off.
- **`--promote 3`** dynamic LRU promotions: slower due to PCIe copies; `--promote 0` wins.
- **MTP depth 3**: slower than depth 2 on the fast engine (76 vs 88.6 bench tok/s).
- **16 / 18 CPU threads**: slower decode than 14 (see sweep).

## Reproducing

```bash
bash build.sh
MODEL_DIR=$HOME/data/nano bash scripts/run-bench.sh
THREADS_LIST="8 10 12 14 16 18" bash scripts/bench-threads.sh
```

Use `NC_PROFILE=1` for phase timers and `NC_ROUTE_FILE=configs/route-profile.txt` for route-profile placement.
