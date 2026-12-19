# NemoChonk on Scream-NC — engineering log

_Consolidated from the working notes of the Mistral 5 Nano bring-up (2026-12-17/18)._

## Starting point: Strata baseline

Phase 1 (`~/Projects/Strata-nemochonk`, Strata fork commit `52f472939`) got the model correct
on 2×P100 with a **layer split** (21/19 blocks) and generic execution:

| metric | Strata baseline |
|---|---:|
| decode | ~44–49 tok/s (41.7 ms/call) |
| bench pp128 / tg64 | 190 / 49.8 tok/s |
| decode profile | `moe_finish` 23.0 ms, `mix_gdp` 11.5 ms, `moe_begin` 2.3 ms, `mix_dsa` 1.8 ms, `dense` 1.7 ms |
| VRAM experts | 7626/14848 (51.4%), 87% hit on the bench prompt (main/hits metric) |
| GPU use | one card active per layer in layer split |
| prompt path | generic Q8→FP16 scratch/cuBLAS |

The Strata server fork also supplied GGUF MTP loading, the full `--serve` protocol, tokenizer
auto-generation and the tokenizer alternation fix — all preserved in `patches/strata-phase1.patch`.

## Strategy

Create `engine-nemochonk` (now **Scream-NC**): a lean P100-native engine, separate from the
Qwen4 Scream engines, that reuses the Strata NemoChonk math/loader/tokenizer/serve core as a
correctness oracle and replaces the execution backend with the Scream-P100 architecture:

1. **Both P100s on every layer** — expert-parallel intra-layer split with peer pool + output
   head split across P2P.
2. **P100-native kernels** — MXFP4 LUT kernels, Q8_1+DP4A dense path, GDP recurrence rewrite.
3. **MTP window + exact verification** — from GGUF `blk.40`, depth tuned to 2.
4. **Expert cache tuning** — static route-profile placement (`--promote 0`), CPU AVX-512 pool.
5. **Live switchable** — same Strata line protocol, config/service, rollback kept.

## Milestones

| Phase | Work | Result |
|---|---|---|
| **M0** | scaffold `engine-nemochonk`, baseline profile + parity oracle | baseline: 49.8 tok/s, 190 pp, 41.7 ms/call |
| **M1 prototype** | pinned host expert arena + DMA swaps (`NC_GPU_EXPERT_CACHE=1`) | **regressed** 30.3 tok/s: 35.6 ms serialized copy wait; gated off |
| **M1b/M2** | peer expert-parallel + fast P100 MXFP4/Q8 kernels + AVX-512 CPU + GDP rewrite + split head | 72.7 tok/s / 236 pp; profile ~25 ms/call |
| **M2 tuning** | MoE launch/plan overlap, W1 512-thread kernel, MTP depth 2 | 88.6 tok/s |
| **M3** | CPU thread sweep, 256K context, watercooled main pin | 96.4 tok/s bench / 240.5 pp, ~100 live chat |
| **M4 final squeeze** | balanced peer expert placement, sequential-row AVX-512 CPU GEMV, 15 threads, 0.35 GiB reserve | **108.9 tok/s bench / 276.6 pp**, ~130 live smoke |
| **M4** | live switch `strata-nemochonk-fast.service`, tool/stream/STOP tests, rollback | live on `:8082` |

## Final live configuration

```text
service: strata-nemochonk-fast.service (user, enabled) on 127.0.0.1:8082
engine:  ~/Projects/Scream-NC/build/scream-nc
model:   ~/data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf
args:    --gpu-ids 0 --peer-device 1 --ctx 262144 --promote 0
         --mtp 1 --mtp-depth 2 --chunk 512 --vram-reserve-gb 0.35 --cpu-threads 15
         (NC_EXPERT_BALANCE default 0.05 balanced peer placement)
env:     NC_ROUTE_FILE=.../route-profile.txt, STRATA_PEER_DIRECT_SIGNAL=1,
         CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=2,1
```

`CUDA_VISIBLE_DEVICES=2,1` makes nvidia-smi GPU2 (bus `65:00.0`, watercooled x16 P100) CUDA0
main, and GPU1 (bus `18:00.0`, air x8 P100) CUDA1 peer.

## Bugs / traps fixed

- **GGUF MTP block parsing** — parser stops before `blk.40`; MTP head loaded from
  `blk.40.nextn.*`; GDP rollback history allocated in GGUF path.
- **Serve protocol** — `--serve` kept in `engine_args`; async stdin/STOP cancel; tool-call
  parser flush fix; `STOP` returns `DONE cancel`.
- **Tokenizer** — server auto-generates Tekken v15 from GGUF metadata; no tokenizer files
  committed.
- **Strict Mistral-v15 alternation 400** — Pi compaction/tool-result histories failed the
  template validator; relaxed only the validator in `terminal/serve/frontend.py` (phase-1
  commit `9b6118c9b`) and live template, preserving render order.
- **P100 Q8_0 dense** — repacked `[scales fp16 padded][int8 qs]` layout, Q8_1 activation
  quant + `STRATA_DP4A` inline vmad; dequant-to-FP16 path removed on sm_60 (opt-outs retained).
- **GPU ordering** — `--gpus N` overrides `--gpu-ids`; removed `--gpus` in peer config and
  set explicit `--gpu-ids 0 --peer-device 1` with the visibility env.
- **Context** — 32K → 128K → 256K; 128→256K costs ~1.66 GiB on main (9 DSA caches + indexer scratch, ~13.25 KiB/token); Pi `contextWindow`
  kept in sync.
- **Thread default** — auto 75% SMT (15 threads) is the final optimum on the sequential-row CPU
  kernel; 16/18 regressed. 20 was not tested on purpose (leave a core free for desktop).
- **Expert placement balance** — sequential route-profile placement put all hottest slots on main
  (already busy with dense/GDP/KV), leaving peer underused. Greedy `NC_EXPERT_BALANCE` (default
  0.05) moves hot experts to peer; main 79 / peer 164 slots with 0.35 GiB reserve. Combined with
  sequential-row AVX-512 CPU GEMV: 96.4 → 108.9 tok/s, prefill 240.5 → 276.6.
- **Context cost correction** — 256K costs ~1.66 GiB over 128K (8 trunk + MTP DSA caches +
  indexer scratch; ~13.25 KiB/token total), not 0.41 GiB; 32K → 256K is ~2.9 GiB.
- **MTP reset rollback guard** (`7c855c5`, ported from upstream Strata `7f95918`) — `reset_state()`
  now clears the 4-slot GDP `q/k/v_conv_hist` and `ssm_hist` buffers, and `step_mtp_greedy()` falls
  back to plain decode if any GDP layer lacks `ssm_hist`. Prevents a rejected draft from rolling back
  using history left over from a previous request. Verified: `nc_unit_test` ALL PASS; bench unchanged
  at ~108–112 tok/s decode / 276–277 pp; live smoke `17*23 → 391`.

## Rejected experiments (do not re-derive)

- S2_K/S3_K/S4_K expert sidecars: S2 ~42.5 tok/s MTP0 but gibberish (cos ~0.87–0.92); S3
  still garbles (~0.97); S4 cos ~0.9926 but blob 3.22 MB/expert ≈ MXFP4 3.34 MB → no VRAM win.
- GPU DMA expert cache (`NC_GPU_EXPERT_CACHE=1`): 30.3 tok/s vs 49.8; copies serialize with
  compute; gated.
- Split GDP (`NC_SPLIT_GDP=1`): bench 82 vs 90 tok/s; P2P copy/sync + slot loss; gated.
- `--promote 3`: LRU PCIe promotions slower than `--promote 0`.
- MTP depth 3: 76 vs 88.6 tok/s (depth 2).

## Prompt lookup + profile learning

- Prompt n-gram lookup drafter added to `step_mtp_greedy` (default `NC_LOOKUP_N=6`, opt-out
  `NC_LOOKUP=0`): ≥2-token matches trusted, ≥3 expands to depth 3; copy-heavy prompt test
  +10.7% decode (86.3 vs 78.0 tok/s) with unchanged math smoke/acceptance.
- Added `scripts/merge-route-profiles.py` to merge `NC_ROUTE_DUMP` captures into a workload-
  matched route profile (normalized per-layer blending, default 35% new weight).

## Roadmap

See [`ROADMAP.md`](ROADMAP.md): 3×P100 multi-peer (~110–120 tok/s estimate), 4×P100 for
full VRAM residency / Flash-422B, 4×16 GB 3466–3600 RAM upgrade, prompt lookup drafting,
abliterated Nano variants. Details of performance numbers in [`PERFORMANCE.md`](PERFORMANCE.md).
