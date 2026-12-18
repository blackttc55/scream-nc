# Performance notebook

All numbers below are measured on the reference box unless marked as an estimate. Final engine/config updated 2026-12-18: balanced peer placement + sequential CPU rows + 15 threads + 0.35 GiB reserve.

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
| Final: overlap + W1-512 + 14 CPU threads | 96.4 | 240.5 | first live fast config |
| **Final squeeze: balanced peer + sequential CPU rows + 15 threads + 0.35 GiB reserve** | **108.9** | **276.6** | **live now**; two repeats 108.25 / 108.93; live smoke ~130 tok/s |

Final live validation: OpenAI/Strata smoke `17*23 → 391` at ~130 tok/s; unit tests all pass; streaming/tool calls verified. The table's `VRAM Hit%` column in engine output reports **main-card hits only** (`vram_expert_hits / lookups`); peer hits are tracked separately.

## CPU thread sweep

Historical sweep **before** the final squeeze (2×P100 peer, 262,144 ctx, MTP depth 2, pp128/tg64, service stopped). 20 threads was deliberately not tested — leave a core free for the desktop. After the sequential-row CPU kernel and balanced placement, 15 threads is the live optimum (`nc_cpu_mxfp4` auto default = 75% SMT = 15).

| CPU threads | tg64 tok/s | pp128 tok/s | VRAM experts |
|---:|---:|---:|---:|
| 8 | 89.98 | 211.17 | 45.7% |
| 10 | 92.83 | 226.26 | 45.7% |
| 12 | 95.17 | 237.30 | 45.7% |
| **14** | **96.40** | **240.54** | 45.7% |
| 16 | 85.15 | 239.98 | 45.7% |
| 18 | 80.89 | 243.23 | 45.7% |

14 threads was best on the old kernel; the final sequential-row kernel + balanced placement prefers **15 threads** (75% SMT). Raw logs: [`benchmarks/logs/`](../benchmarks/logs/).

## Decode profile

Final per-call profile (`NC_PROFILE=1`, 2×P100 peer, balanced placement, seq CPU rows, 15 threads, MTP2, 0.35 GiB reserve):

| Phase | ms/call |
|---|---:|
| total | **17.3 ms** (step ~22.9 ms incl. MTP overhead) |
| `moe_finish` | 6.15–6.3 |
| `mix_gdp` | 6.00 |
| `mix_dsa` | 1.32 |
| `moe_begin` | 1.69 |
| `dense` | 0.75 |
| `wide_read` | 0.98 |
| `wide_write` | 0.43 |
| `cpu_sync` (inside `moe_finish`) | 6.68–6.9 (overlaps main mixer; peer experts run concurrently with mixer) |

MTP step profile (depth 2): ~22.9 ms/step — `verify_fwd` 18.16, `draft_mtp` 1.17, `draft_head` 1.82, `verify_head` 1.11; acceptance ~70%, 2.41 tok/step.

**Balanced peer placement** (`NC_EXPERT_BALANCE` default 0.05): route-profile-selected slots are greedily assigned to whichever card has lower expected route mass (`main_mass <= 0.05 * peer_mass`) until the 79 main / 164 peer capacities fill. This puts the hot tier on the peer card; peer expert work is launched during main's mixer path and overlaps it, while main handles dense/GDP/DSA without serializing hot expert work. `NC_EXPERT_BALANCE=0` restores the old sequential placement. Measured effect: decode 96.4 → 108.9 tok/s, prefill 240.5 → 276.6 tok/s, main-card hit rate ~50% → ~15% (total VRAM route coverage unchanged, slots 234→243).

## VRAM / RAM layout (262,144 context)

| GPU | Role | Dense | KV + scratch | Expert slots | Experts GiB |
|---|---|---:|---:|---:|---:|
| GPU2 watercooled | main / CUDA0 | 6.85 GiB | 0.76 GiB | 79 / 512 (15.4%) | 7.13 |
| GPU1 air | peer / CUDA1 | — (lm_head half) | — | 164 / 512 (32.0%) | 14.80 |
| **Total** | | | | **243 / 512 per MoE** | **21.93** |

- VRAM experts: **7047 / 14848 (47.5%)**; host expert arena **24.28 GiB**.
- Route profile top-243 slots cover ~87% of the profile's route mass. Balanced placement shifts hot experts to peer; main-card hit rate drops to ~15%, peer carries the hot tier and runs it concurrently with main mixer/dense work.
- Context memory: each token costs ~13.25 KiB across 8 trunk DSA caches + MTP cache + indexer-score scratch (9×1280 B/token caches + 2 KiB/token fp32 indexer scores). 128K → 256K costs **~1.66 GiB** on main; 32K → 256K ~2.9 GiB. Live used with 0.35 GiB reserve: GPU2 15,894 MiB / 376 free; GPU1 15,960 MiB / 310 free.

## What moved the needle

| Change | Effect |
|---|---|
| **Fast P100 MXFP4 expert kernels** (`nc_fast_kernels.cu`) — 256-entry E2M1 `half2` LUT, shared half activations, templated group count 1..4, sorted group dispatch | ~2.4× faster than old grouped kernels |
| **Peer expert-parallel both P100s** — main dense/KV/head + peer expert tier; both cards run expert halves each layer over P2P | eliminated idle card per layer; enabled 72.7 tok/s stage |
| **Split `lm_head`** across both P100s via P2P + peer logits gather | `draft_head` 4.6 → 2.8 ms; `verify_head` 1.8 → 1.4 ms |
| **Q8_0 dense fast path** — Q8_1 activation quant + software DP4A (sm_60 vmad), 4 rows/warp | ~1.8–2.2× at M=4; `gdp_fused` 0.27 → 0.146 ms, `dense_w2` 0.229 → 0.103 ms |
| **GDP recurrence rewrite** (`nc_gdp_recurrence_fast`) — warp per `(head, 2 dv rows)`, 4 dk/lane, warp shuffles only | `mix_gdp` 11.5 → ~6.0 ms |
| **MoE launch/plan overlap** — router/down launch before mixer; event sync + host plan after mixer/wide_write | `moe_begin` 2.7 → 1.7 ms |
| **AVX-512 CPU MXFP4 kernels** (`nc_cpu_mxfp4_avx512.cpp`) runtime dispatch, sequential-row reads, 15 threads | `cpu_sync` ~11.3 → 6.7 ms |
| **MTP depth 3 → 2** | shorter verify window; bench 76 → 88.6 tok/s |
| **`--promote 0` + route profile** | static route-profile cache beat LRU promotion; hit rate ~44% → ~84–88% (profile-weighted) |
| **256K context** | only ~1.66 GiB extra vs 128K (DSA caches + scratch) |

## Prompt n-gram lookup drafter (2026-12-18)

`step_mtp_greedy` now maintains committed-token history and an N-gram lookup map
(default `NC_LOOKUP_N=6`; disable with `NC_LOOKUP=0`). A match is trusted only when it
supplies **at least 2 continuation tokens**; with 3+ matches the draft window expands to
depth 3. MTP hidden/cache steps still advance for the chosen draft tokens, while the
output-head argmax is skipped for lookup-supplied positions. Verification remains exact
trunk greedy, so outputs are unchanged.

- Copy-heavy prompt test: **86.3 vs 78.0 tok/s** (+10.7%), acceptance 2.73 vs 2.44 tok/step.
- Math smoke unchanged: `391`, 15/16 accepted, ~123 tok/s.
- Generic benchmark prompt: roughly neutral to slightly positive (draft_head work skipped on matches).
- Route-profile learning helper: [`scripts/merge-route-profiles.py`](../scripts/merge-route-profiles.py)
  merges `NC_ROUTE_DUMP` captures into a profile (normalized per layer, default 35% new weight).

## Tried and rejected (kept opt-in or removed)

- **S2_K / S3_K / S4_K expert sidecars** (`nc-quant-experts`, `NC_EXPERT_S2K`): S2 fits 99.7% experts in VRAM and ran ~42.5 tok/s MTP0, but row cos ~0.87–0.92 → gibberish. S3 (cos ~0.97) still garbled; S4 (cos ~0.9926) had no VRAM win. Default remains exact MXFP4.
- **GPU DMA expert cache** (`NC_GPU_EXPERT_CACHE=1`): serialized host→VRAM copies on the compute stream → 35.6 ms copy time, 30.3 tok/s (regressed from 49.8). Gated off.
- **Split GDP projection** (`NC_SPLIT_GDP=1`): current retest gave no net gain (243→232 expert slots from peer weights, per-layer event/P2P sync; 98.5 vs 99.6 tok/s). Gated off.
- **`--promote 3`** dynamic LRU promotions: slower due to PCIe copies; `--promote 0` wins.
- **MTP depth 3**: slower than depth 2 on the fast engine (86.9 vs 103+ bench tok/s at 2.64 vs 2.41 tok/step).
- **16 / 18 CPU threads**: slower decode than 14 (see sweep).

## Reproducing

```bash
bash build.sh
MODEL_DIR=$HOME/data/nano bash scripts/run-bench.sh
THREADS_LIST="8 10 12 14 16 18" bash scripts/bench-threads.sh
```

Use `NC_PROFILE=1` for phase timers and `NC_ROUTE_FILE=configs/route-profile.txt` for route-profile placement.
