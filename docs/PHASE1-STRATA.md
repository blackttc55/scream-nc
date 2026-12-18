# Phase 1 — getting NemoChonk running on Strata (the foundation)

Before Scream-NC existed, the model was first brought up on a Strata fork. That work produced
the correctness oracle, the GGUF reader fixes, the tokenizer/serve protocol, and the server
side that Scream-NC still reuses today. The phase-1 patch is preserved as
[`patches/strata-phase1.patch`](../patches/strata-phase1.patch) and the commit list in
[`patches/strata-phase1-commits.txt`](../patches/strata-phase1-commits.txt).

Base fork: `RubenTorney/Strata`, branch `feat/nemochonk-nano-95b` (upstream helper/PR commits
include `16e539e94`, `59d5536de`, `999128b46` and the helper split). The 11 local commits in
the patch are:

1. `8bd7292a6` — P100 sm_60 + Strata server bring-up: NemoChonk Nano GGUF protocol/tokenizer/serve wiring.
2. `22c66fc18` — helper task list work split.
3. `9ba3da915` — P100: `NC_PROFILE` phase timers, FP16 dense weight cache + small scratch, expert route profile (`NC_ROUTE_FILE` / `NC_ROUTE_DUMP`), chunk/reserve tuning.
4. `e744eca65` — serve: asynchronous stdin reader + STOP cancel (`READY stop`, `DONE cancel`).
5. `b47f5b524` — nemochonk: load the MTP draft head from GGUF (`blk.N` nextn block).
6. `c1f22f084` — nemochonk: MTP on GGUF works on P100 (allocate GDP rollback history in GGUF path; merged helper commit `0961de026`).
7. `19c4f0357` — nemochonk serve: fix tool_call event loss in `NemochonkOutputParser` (feed empty flush) + tests.
8. `8f9046d36` — nemochonk serve: `engine_args` keeps `--serve` (duplicate definition fix).
9. `b6fa17501` — nemochonk: auto-generate tokenizer from GGUF in server (`_ensure_shape_tokenizer`), `export_to` refactor, family tokenizer path, tests.
10. `52f472939` — P100 native Q8_0 dense + offline S_K expert sidecar (S2/S3/S4).
11. `9b6118c9b` — serve(frontend): relax Mistral-v15 alternation validator for NemoChonk tool/compaction histories.

## What phase 1 achieved

- **GGUF support:** 2-shard MXFP4_MOE GGUF parser, MTP block parsing (`blk.40`), GGUF tokenizer.
- **Serve wiring:** full Strata line protocol, async stdin/STOP cancel, tool-call parser fix,
  reasoning-effort mapping, auto-generated Tekken v15 tokenizer directory.
- **P100 execution:** `NC_PROFILE` timers, FP16 dense cache, expert route profile, ncQ8_0 dense
  repacked layout + kernels (`nc_q8w_linear`, fused GDP U-H-D unpermute), MTP depth support.
- **Baseline performance:** ~44–49 tok/s decode (41.7 ms/call), 190 tok/s prefill (pp128),
  51.4% experts in VRAM (7626/14848) on the 2-card layer split. See `docs/PERFORMANCE.md`
  for the exact baseline profile (`moe_finish` 23–28 ms was the dominant cost).
- **S_K expert sidecar converter** (`nc_quant_experts.cpp`, `build-nc/nc-quant-experts
  --bits 2|3|4`): S2_K fits 99.7% experts in VRAM and runs fast, but quality is unusable
  (row cos ~0.87–0.92, gibberish); S3 still garbles; S4 has no VRAM win. The converter and
  opt-in loader/kernels are included in Scream-NC as research code; default remains exact MXFP4.

## Apply the patch

The patch is a `git format-patch` stream against `origin/feat/nemochonk-nano-95b` in the
Strata fork:

```bash
git clone https://github.com/RubenTorney/Strata.git Strata-nemochonk
cd Strata-nemochonk
git checkout -b feat/nemochonk-nano-95b origin/feat/nemochonk-nano-95b
git am /path/to/Scream-NC/patches/strata-phase1.patch
```

The patch touches `engine/src/nemochonk/` and `terminal/serve/` (server/frontend/tokenizer),
and includes tests for tokenizer generation, output parser and serve args.

## Why phase 2 moved to Scream-NC

The Strata baseline split work *between* cards by layer and spent most decode time waiting on
CPU expert misses and generic dense kernels. Scream-NC keeps phase 1's model math/loader as
the correctness oracle but replaces the execution backend with the Scream-style P100 engine:
both cards active on every layer, route-profile expert pools, P100 MXFP4/Q8 kernels, peer
P2P and split output head. See [`docs/NEMOCHONK.md`](NEMOCHONK.md) and
[`docs/ARCHITECTURE.md`](ARCHITECTURE.md).
