# Roadmap / scaling notes

## Current status

Live reference deployment runs Nano on **2×P100**: **~109 tok/s bench** (`pp128/tg64`, 15 CPU
threads, 256K context, balanced peer placement), ~130 tok/s live smoke, ~277 tok/s prefill,
47.5% of experts in VRAM (79 main + 164 peer slots/MoE), ~24 GiB host expert arena, ~17.3 ms
decode call (~22.9 ms MTP step) with ~6.7 ms remaining CPU-expert miss wait. The final squeeze
(balanced peer experts + sequential-row AVX-512 CPU GEMV + 15 threads + 0.35 GiB reserve)
added ~12.6% decode / ~15% prefill over the 96.4 tok/s version.

## Next GPU: 3×P100 (48 GB VRAM) for Nano

**Verdict: worth doing; 3 cards is enough for Nano. Flash needs 4.**

- Engine currently supports **main + one peer** (`--peer-device`); 3 cards need a multi-peer
  extension (`peer_devices` vector or a two-peer expert tier) or a 3-way layer split.
- Slot math per MoE layer: main 79 + peer 164 = **243/512** today. A third 16 GB P100 with
  ~0.35 GB reserve adds ~**164** slots → **~407/512 (80%)**. Host expert arena would drop from
  ~24 GiB to **~11 GiB**.
- Route-profile weighted coverage: top-234 covers ~86% of profile mass; top-393 covers ~98%.
  Estimated CPU miss reduction ~3× → `cpu_sync` ~6.2 → ~2–2.5 ms; step ~25 → ~21 ms.
- The final balanced config leaves ~6.7 ms CPU wait in a ~22.9 ms step. A third card would cut
  route misses sharply: **~130–145 tok/s decode** is plausible (removing ~6 ms wait → ~17 ms
  step), with prefill improving too. 150 is no longer crazy but still needs a good route profile
  (near-zero misses) or faster RAM to clear.
- 4×P100 (100% residency) would remove the remaining CPU wait completely; GPU expert work and
  `mix_gdp` (~6 ms) become the limits — expect ~135–150+ depending on kernels.

## 4×P100 (64 GB VRAM) for Nano / Flash-422B

- 64 GB VRAM can hold essentially the whole 51.4 GiB Nano model + 256K context/scratch with
  room for reserves: 100% expert residency, CPU miss wait → 0.
- Estimate for Nano on 4 cards: **~135–150 tok/s** with the balanced peer path; deeper Q8/GDP
  kernel work could push further.
- **Flash-422B:** much larger model (~422B class, H=5632, latent 1536). 4×P100 = 64 GB is the
  realistic target; even then expect host spill depending on the final quant and RAM. 3×P100
  (48 GB) is not enough for Flash.

## Host RAM / memory bandwidth

Current: 8 mixed DIMMs (6×16 + 2×8 GB) at DDR4-2400, 14 ranks, triad **~43.8 GB/s**, ~88 ns.

- **64 GB (4×16 GB, one DIMM per channel) is enough for Nano + 3×P100** (~11 GiB host arena
  plus engine/OS).
- Going to 4×16 GB at 3200–3600 MT/s should reach **~60–70 GB/s**; expected Nano decode
  **+8–15%** (CPU miss path is memory-bandwidth heavy: ~3.34 MiB per missed expert).
- 4000 MT/s is plausible with **2 sticks**, but 2 sticks use only 2 channels (~64 GB/s raw vs
  115 GB/s raw for 4 channels at 3600), so 4×16 @ 3466–3600 likely wins total bandwidth.
  4×16 dual-rank at 4000 is unlikely on the 9820X IMC (rated 2666).
- Prefill benefits more from RAM bandwidth; `109 → 64 GB` capacity alone won't speed it up.

## Engine work worth trying next

- **Multi-peer / 3–4 GPU expert-parallel** (biggest speed lever for Nano; prerequisite for Flash).
- ~~Prompt n-gram lookup drafting~~ — implemented 2026-12-18 (`NC_LOOKUP`, 6-gram, depth-3 when match≥3; copy-heavy +10.7%).
- **Graph capture** for decode windows / reduce launch overhead.
- **Prefill cold-expert staging** (currently CPU-miss-bound on long prompts).
- Revisit **split GDP** if P2P scheduling improves; currently gated off (regressed).
- **Abliterated Nano** (not downloaded/tested): `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-
  Uncensored-GGUF` (MXFP4_MOE 53.38 GB, best drop-in); `OpenUncensored/NemoChonk-Nano-95B-A7B-
  Uncensored` safetensors directional ablation (dense residual blocks 8–35 only).
- **S_K sidecar** remains a research dead end for exact quality (S2/S3 too lossy, S4 no VRAM
  win); keep default exact MXFP4.
- **Flash-422B architecture bring-up**: loader math exists in `nc_engine.cu`; needs a model
  quant, 4-GPU placement and new route profile.

## Known limitations

- `--serve` requires the Strata server fork from phase 1 for the full OpenAI API; direct CLI
  works standalone.
- sm_60-only kernels; no tensor cores/BF16 on P100; Q8_0 dense and MXFP4 experts are the
  intended data formats.
- Single conversation/one request at a time in the fast path.
