# Architecture

![Scream-NC data plane](../assets/architecture.svg)

Scream-NC is a single-process CUDA engine for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B`,
95.2B total / 6.7B active) on **two Tesla P100-PCIE-16GB** cards.

## Model shape handled

- 72 sublayers fused into 40 blocks: **32 GDP (Gated Delta Product)** + **8 DSA (sparse MQA)**
  + **28 latent-shortcut MoE** + **4 dense**; MTP block `blk.40` (`nextn`).
- Hidden `H=3072`, expert latent `L=768`, expert inter `I=4096`, `512` experts, top-10.
- DSA: 16 q heads, 1 kv head, head_dim 256, NoPE, top-k 2048, indexer 4×128.
- Vocabulary 262,144 (Tekken v15), MTP depth 3 available.
- GGUF contents: **MXFP4 routed experts** (46.2 GiB native), **Q8_0 dense** (5.0 GiB),
  F32 norms/scales/router biases, full-context DSA + embedded MTP head.
- Engine also carries math/loader paths for the larger NemoChonk Flash-422B family (H=5632,
  latent 1536), but the fast 2-card kernels and validation here target Nano.

## Dual-GPU split (reference deployment)

The engine uses an **asymmetric peer** layout instead of splitting blocks across GPUs. Route-profile-selected experts are greedily balanced so the peer card carries the hot tier while main handles dense/mixer work; expert work launched in `begin_moe_plan` overlaps main’s mixer path.

- **Main (CUDA 0, nvidia-smi GPU2 — watercooled x16 P100):**
  - dense/Q8_0 projections, router, GDP recurrence, DSA, wide residual, norms
  - KV cache + DSA indexer cache + indexer score scratch for the full context (256K)
  - expert pool (`79/512` slots per MoE at 256K) — balanced placement usually fills this with lower-frequency selected slots
  - half of `lm_head` (rows `[0, N0)`)
- **Peer (CUDA 1, nvidia-smi GPU1 — air x8 P100):**
  - hot expert pool (`164/512` slots per MoE at 256K) — takes the hot route-profile tier by default (`NC_EXPERT_BALANCE=0.05`)
  - second half of `lm_head` (rows `[N0, vocab)`)
  - MTP draft head can live on peer/main depending on placement path
- **Host CPU (AVX-512):** remaining experts not resident in either VRAM pool.

Both GPUs are active on **every MoE layer**: expert tasks routed to main VRAM and peer VRAM
run concurrently, then their latent contributions are summed. This avoids the classic
layer-split problem where one card sits idle on most layers.

## Expert placement and route profile

- Expert slot size is uniform: `3.344 MiB` per MXFP4 expert (W1 gate/up + W2 down, packed + scales).
- With `--promote 0` (static cache) the engine preloads the hottest experts per MoE layer
  selected from `NC_ROUTE_FILE` (28 rows × 512 counts, `NC_ROUTE_DUMP` exports it at unload).
- At 262,144 ctx the two cards hold 243/512 slots per MoE (79 main + 164 peer with 0.35 GiB reserve); remaining experts are kept in the host arena (~24 GiB) and computed on the CPU with runtime-dispatched AVX-512 MXFP4 kernels. AVX-512 GEMV walks packed rows sequentially (contiguous streams) for better memory throughput.
- `--peer-device 1` enables the peer pool; `STRATA_PEER_DIRECT_SIGNAL=1` uses direct device
  signaling through mapped memory.

## Fast decode path

### P100 MXFP4 expert kernels (`nc_fast_kernels.cu`)

- Decode window `M = 1..4` grouped kernels with sorted group dispatch.
- Weights decoded through a **256-entry E2M1 `half2` LUT** (MXFP4 → half2), activations in
  shared half/float buffers, one warp per row group.
- W1 kernel uses 512 threads / 64 rows and fuses gate/up clamp-ReLU²; W2 down projects back
  into the 768-d latent.
- ~2.4× faster than the baseline generic grouped MXFP4 kernel.

### P100 Q8_0 dense path

- Dense GGUF Q8_0 rows are repacked `[scales fp16 padded][int8 qs]` and kept native on P100.
- Activations quantized to **Q8_1** per 32-element group; dot products use **software DP4A**
  (`STRATA_DP4A` inline `sm_60` vmad emulation), 4 rows per warp.
- Supports output stride `ldc` for the split `lm_head` (each card writes its row half).
- ~1.8–2.2× faster than dequant-to-FP16 path at small M; opt-outs: `NC_P100_NO_Q8=1`,
  `NC_P100_FP16_DENSE=1`, `NC_P100_BF16=1`.

### GDP recurrence rewrite

`nc_gdp_recurrence_fast`: one warp per `(head, 2 dv rows)`, 4 dk/lane, warp shuffles only.
Cut `mix_gdp` from 11.5 ms to ~6.0 ms.

### Split output head over P2P

`load_output_split_gguf` loads `lm_head` rows half on main, half on peer. During decode,
hidden vectors are exchanged and each card computes its logits half concurrently; peer logits
are gathered for the final argmax/sampling. Fallback: `NC_NO_SPLIT_OUTPUT=1`.

### MoE overlap

`begin_moe_launch` launches router/down projections before the mixer; `begin_moe_plan` waits
on the event after mixer/wide-write is enqueued, then builds the host plan and launches peer/
CPU work while the GPU mixer runs. `moe_begin` 2.7 → 1.7 ms.

### MTP speculative decode

- MTP block loaded from GGUF `blk.40.nextn.*` / MTP head.
- Default live depth **2**; depth 3 is slower on the fast engine. Verify window runs in one
  batched forward pass; acceptance ~64–70%, ~2.3–2.4 tok/step.
- `--mtp 0|1`, `--mtp-depth 1..3`.

### CPU AVX-512 expert fallback

- `nc_cpu_mxfp4_avx512.cpp` compiled with `-mavx512f -mavx512bw -mavx512vl -mavx512dq`;
  runtime-dispatched from `nc_cpu_mxfp4.cpp` (AVX2+FMA / AVX-512 / scalar).
- CPU pool threads configurable; measured optimum on i9-9820X = **15** (75% SMT; see performance doc).
- CPU worker pool overlaps with GPU work: `CpuMxfp4Pool` uses an epoch barrier and TLS output
  buffers per token.

## Engine line protocol (`--serve`)

The engine is driven by the Strata server fork over stdin/stdout:

```text
READY <ctx> stop
PP <n> <ms> <tok/s>
T <id>
DONE <reason> ...
STOP
```

Protocol additions from phase 1: asynchronous stdin reader, `STOP` cancellation (`READY stop`,
`DONE cancel`), tool-call-safe flush.

## Files / build

- `CMakeLists.txt` builds `scream-nc`, `nc_unit_test`, `nc-quant-experts` for `sm_60`
  (no Strata/GGML link dependency; CUDA runtime + cuBLAS + pthreads only).
- `build.sh` picks local CUDA 12.9.2 + g++-14 if present.
- `src/nc_kernels.cu` + `src/nc_fast_kernels.cu` hold all GPU kernels; `src/nc_engine.cu` is
  the 3.5k-line execution/placement/peer/serve core; `src/nc_main.cpp` CLI/bench/serve loop.
