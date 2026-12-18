# Provenance

## Sources

| Component | Origin | Notes |
|---|---|---|
| `src/nc_engine.cu`, `src/nc_engine.hpp`, `src/nc_config.hpp` | Strata NemoChonk fork (phase 1) | model architecture, GGUF loader path, dense/GDP/DSA/MoE math, peer expert tier, split output head added for Scream-NC |
| `src/nc_gguf.hpp`, `src/nc_safetensors.hpp`, `image/vae/safetensors_lite.hpp` | Strata / safetensors-lite | GGUF + safetensors readers |
| `src/nc_tekken.hpp` | Strata NemoChonk fork | Tekken v15 tokenizer |
| `src/nc_kernels.cu`, `src/nc_kernels.cuh` | Strata NemoChonk fork | baseline kernels; `nc_gdp_recurrence_fast` and Q8_0/DP4A/GDP fast paths extended for Scream-NC |
| `src/nc_fast_kernels.cu` | Scream-NC (new) | P100 MXFP4 LUT decode kernels, W1 512-thread kernel, Q8_1 + software DP4A dense kernels, split-head helpers |
| `src/nc_cpu_mxfp4*` | Strata NemoChonk fork + Scream-NC | runtime-dispatched MXFP4 CPU engine; AVX-512 path added |
| `src/sk_codecs.cpp`, `include/strata/quant/sk_codecs.hpp` | Strata | S_K codec research path (opt-in, lossy) |
| `src/nc_quant_experts.cpp` | Scream-NC / phase 1 fork (new) | offline MXFP4 → S2/S3/S4_K sidecar converter |
| `src/nc_main.cpp`, `bench/`, `build.sh`, `CMakeLists.txt` | adapted from Strata NemoChonk fork / Scream-P100 conventions | CLI, benchmark runner, Strata `--serve` protocol, standalone CMake build |
| `docs/`, `configs/`, `scripts/`, `assets/`, `benchmarks/` | Scream-NC (new) | documentation, configs, helpers, benchmark records, diagrams |
| `patches/strata-phase1.patch` | Scream-NC (new) | `git format-patch` of the phase-1 Strata fork commits (base branch `feat/nemochonk-nano-95b`) |
| `configs/route-profile.txt` | derived local data | expert routing frequency counts (28×512) from local Nano inference; no weights |
| `benchmarks/logs/*.log` | measured local runs | raw benchmark/profile logs from the reference 2×P100 box |
| `src/nc_unit_test.cpp` | Strata NemoChonk fork + Scream-NC | unit tests for kernels/Q8/S_K paths |

## Upstream attribution

- **Scream-P100** — `Megla123/Scream-P100` (MIT; engine/STRATA/sFNX provenance in its
  `NOTICE.md` and `LICENSE`). Scream-NC adapts the Scream-P100 playbook: dual-card expert-
  parallel execution, P100-native kernels, fast decode windows and tuning methodology.
- **Strata** — `Niko1221/Strata` / `RubenTorney/Strata` (MIT). The NemoChonk core and server
  fork come from this lineage. Phase-1 patch carries the fork changes.
- **sFNX** — `johnfink8/sfnx` (MIT), via Strata's split lineage; no sFNX data files are
  redistributed here.
- **llama.cpp / ggml** — `ggml-org/llama.cpp` authors (MIT); GGUF format compatibility only,
  no vendored code. Upstream PRs #35025/#35028 describe NemoChonk support.

## What is not in this repository

- Model weights (`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` GGUF pair) — download from
  `foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF` under the Mistral 5 Ecosystem
  Open-Weight License.
- The Mistral tokenizer files / chat template (the Strata server auto-generates the tokenizer
  from GGUF metadata; the template alternation patch is in `patches/strata-phase1.patch`).
- Hugging Face logits or private credentials.

## License

MIT — see [`LICENSE`](../LICENSE). Upstream MIT copyright notices are preserved there and
summarized in [`NOTICE.md`](../NOTICE.md).
