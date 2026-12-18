# Provenance and attribution

Scream-NC is a standalone, P100-focused engine for **Mistral 5 Nano**
(`NemoChonk-Nano-95B-A7B-Preview`). It adapts the execution playbook and
P100 engineering ideas from **Scream-P100** and is derived from the
NemoChonk core built in the **Strata** fork.

| Part | Origin | License |
|---|---|---|
| Scream-NC engine (`src/nc_fast_kernels.cu`, peer expert mode, fast MXFP4/Q8 kernels, overlap, profiling) | New work for this project, adapting patterns from Scream-P100 (`Megla123/Scream-P100`) and its Strata/sFNX lineage | MIT |
| NemoChonk model math/loader/tokenizer/MTP/serve core (`src/nc_engine.cu`, `nc_gguf.hpp`, `nc_tekken.hpp`, `nc_kernels.cu`, `nc_cpu_mxfp4*`, `include/strata/*`, `image/vae/*`) | Adapted from the Strata fork `Strata-nemochonk` (upstream `RubenTorney/Strata`, `Niko1221/Strata`); see `patches/strata-phase1.patch` | MIT |
| Strata's split engine lineage | Derived in part from Strata's `src/split/` and sFNX by John Fink (`johnfink8/sfnx`) | MIT |
| P100 execution ideas and Scream-P100 conventions | `Megla123/Scream-P100` (MIT; see its `NOTICE.md` for full upstream provenance) | MIT |
| MXFP4 / GGUF format knowledge | ggml / llama.cpp authors (format compatibility; no llama.cpp code vendored here) | MIT |

**Not included:** model weights or the Mistral tokenizer files. Download the
GGUF from its Hugging Face repository under the Mistral 5 Ecosystem
Open-Weight License; this repository ships only code, configuration,
benchmark records and a route-profile snapshot derived from local inference.
