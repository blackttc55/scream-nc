# Roadmap / scaling notes

## Current status

Live reference deployment runs Nano on **2×P100**: ~96 tok/s bench (`pp128/tg64`, 14 CPU
threads, 256K context), ~100 tok/s short-chat smoke, ~240 tok/s prefill, 45.7% of experts in
VRAM, ~25 GiB host expert arena, 11.5 ms of the ~20 ms decode call is the remaining CPU-expert
miss wait (`cpu_sync` inside `moe_finish`).

## Next GPU: 3×P100 (48 GB VRAM) for Nano

**Verdict: worth doing; 3 cards is enough for Nano. Flash needs 4.**

- Engine currently supports **main + one peer** (`--peer-device`); 3 cards need a multi-peer
  extension (`peer_devices` vector or a two-peer expert tier) or a 3-way layer split.
- Slot math per MoE layer: main 75 + peer 159 = **234/512** today. A third 16 GB P100 with
  0.75 GB reserve adds ~**159** slots → **~393/512 (77%)**. Host expert arena would drop from
  ~25 GiB to **~11–12 GiB**.
- Route-profile weighted coverage: top-234 covers ~86% of profile mass; top-393 covers ~98%.
  Estimated CPU miss reduction ~3× → `cpu_sync` ~6.2 → ~2–2.5 ms; step ~25 → ~21 ms.
- **Expected 3×P100**: **~110–120 tok/s decode** (~115–125 with faster RAM); prefill improves
  less because it is also GPU/dense-bound.
- 150 tok/s is **unlikely with just a 3rd card**: at 2.41 tok/step, 150 tok/s needs ~16 ms/step;
  removing all 6.2 ms CPU wait from the 25 ms step only reaches ~19 ms (~125 tok/s). Reaching
  150 requires cutting non-MoE work too (`mix_gdp` ~6 ms, MTP overhead, etc.).

## 4×P100 (64 GB VRAM) for Nano / Flash-422B

- 64 GB VRAM can hold essentially the whole 51.4 GiB Nano model + 256K context/scratch with
  room for reserves: 100% expert residency, CPU miss wait → 0.
- Estimate for Nano on 4 cards: **~120–130 tok/s** before deeper kernel optimization (removing
  max ~6 ms CPU wait from a 25 ms step gives ~19 ms; moving the last 18% of expert compute to
  GPU adds some back).
- **Flash-422B:** much larger model (~422B class, H=5632, latent 1536). 4×P100 = 64 GB is the
  realistic target; even then expect host spill depending on the final quant and RAM. 3×P100
  (48 GB) is not enough for Flash.

## Host RAM / memory bandwidth

Current: 8 mixed DIMMs (6×16 + 2×8 GB) at DDR4-2400, 14 ranks, triad **~43.8 GB/s**, ~88 ns.

- **64 GB (4×16 GB, one DIMM per channel) is enough for Nano + 3×P100** (~12 GiB host arena
  plus engine/OS).
- Going to 4×16 GB at 3200–3600 MT/s should reach **~60–70 GB/s**; expected Nano decode
  **+8–15%** (CPU miss path is memory-bandwidth heavy: ~3.34 MiB per missed expert).
- 4000 MT/s is plausible with **2 sticks**, but 2 sticks use only 2 channels (~64 GB/s raw vs
  115 GB/s raw for 4 channels at 3600), so 4×16 @ 3466–3600 likely wins total bandwidth.
  4×16 dual-rank at 4000 is unlikely on the 9820X IMC (rated 2666).
- Prefill benefits more from RAM bandwidth; `109 → 64 GB` capacity alone won't speed it up.

## Engine work worth trying next

- **Multi-peer / 3–4 GPU expert-parallel** (biggest speed lever for Nano; prerequisite for Flash).
- **Prompt n-gram lookup drafting** (edit-heavy workloads; Scream q4e got large gains).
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
