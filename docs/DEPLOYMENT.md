# Deployment notes — live 2×P100 service

Reference deployment: `strata-nemochonk-fast.service` (user systemd) on `127.0.0.1:8082`,
OpenAI-compatible through the Strata server fork, Pi model id `qwen4-abl-q8`.

## Prerequisites

- 2× Tesla P100-PCIE-16GB (`sm_60`), P2P working between them (test `cudaDeviceCanAccessPeer`).
- CUDA 12.9.x, `g++-14`, CMake ≥ 3.24, Ninja; sm_60 build only.
- ~110 GiB host RAM recommended for the 2-card expert-spill layout (~24 GiB host arena);
  64 GiB is sufficient if adding a 3rd P100 or running only this model.
- Model files (not included): download with `scripts/download-model.sh` into
  `~/data/nano/`. License: Mistral 5 Ecosystem Open-Weight License.
- A Strata server checkout with the NemoChonk family/dialect/serve support from phase 1
  (see `docs/PHASE1-STRATA.md` and `patches/strata-phase1.patch`). The engine itself speaks the
  Strata line protocol (`READY/PP/T/T/DONE/STOP`), so it can also be driven directly.

## 1. Build

```bash
cd ~/Projects/Scream-NC
bash build.sh
# -> build/scream-nc, build/nc_unit_test, build/nc-quant-experts
# optional: CUDACXX=/path/to/nvcc CXX=g++-14 BUILD=/path bash build.sh
```

`build.sh` defaults to `~/Projects/Strata-build/cuda-12.9.2-glibc244` if present; override with
`CUDA=/opt/cuda` or `CUDACXX=`. `ARCH=60` is the default target.

## 2. Model + route profile

```bash
MODEL_DIR=$HOME/data/nano bash scripts/download-model.sh
# verifies both MXFP4_MOE shards against SHA256SUMS.txt
```

Model path used by the engine:
`~/data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf` (shard 2 is loaded
automatically by the GGUF directory reader).

Reference route profile: `configs/route-profile.txt` (28 MoE layers × 512 experts, rank counts).
Optional: regenerate from a workload with `NC_ROUTE_DUMP=file` via
`scripts/dump-route-profile.sh`. Set `NC_ROUTE_FILE=/path/to/route-profile.txt`.

## 3. Direct engine smoke test

```bash
bash scripts/run-cli.sh
# runs: build/scream-nc --model ... --chat "What is 17*23? ..." --reasoning low --gen 32 --temp 0
# expected output: 391
```

Config flags that produced the published numbers:

```text
--model  .../NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf
--gpu-ids 0 --peer-device 1
--ctx 262144 --promote 0 --mtp 1 --mtp-depth 2
--chunk 512 --vram-reserve-gb 0.35 --cpu-threads 15
```

Environment:

```text
NC_ROUTE_FILE=~/.local/share/strata-nemochonk/route-profile.txt
STRATA_PEER_DIRECT_SIGNAL=1
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=2,1
```

### GPU pinning

On the reference box:

```text
nvidia-smi 0 = GTX 1070 17:00  (desktop / brainwallet)
nvidia-smi 1 = P100 18:00 x8   (air)  → CUDA 1 / peer
nvidia-smi 2 = P100 65:00 x16  (watercooled) → CUDA 0 / main
```

`CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=2,1` makes the watercooled x16 card
CUDA 0 (main), and the air x8 card CUDA 1 (peer). `--peer-device` uses CUDA ordinals, so
`--gpu-ids 0 --peer-device 1` is deliberate. If your cards enumerate differently, adjust
`CUDA_VISIBLE_DEVICES` or the `--gpu-ids`/`--peer-device` pair. Do not pass `--gpus` together
with an explicit `--gpu-ids`: `--gpus N` overrides the list with `0..N-1`.

### Watercooled main benefit

The main card holds dense weights + KV/indexer scratch + output half; the peer card has no
KV/dense and can hold more expert slots (159 vs 75). Pinning the watercooled card as main
also matches the intended thermal role and makes the Strata server monitor show
`GPU 2 (main), GPU 1 (peer tier)`.

## 4. Strata server + systemd (OpenAI API)

Files:

- `configs/strata-nemochonk-fast.example.json` — server config; replace `YOUR` paths and
  point `exe` at `build/scream-nc`, `cwd` at the repo, `model` at shard 1, and `tokenizer`
  at `~/.local/share/strata-nemochonk/tokenizer`.
- `configs/strata-nemochonk-fast.service` — user unit template. It runs the Strata server fork
  (`terminal/serve/server.py --engine strata --config ... --host 127.0.0.1 --port 8082`).
  The Strata server is also what exposes the OpenAI HTTP API and feeds the tokenizer/template.
- `configs/pi-models.example.json` — example Pi provider entry (id kept as `qwen4-abl-q8`
  for client compatibility; display name can be anything).

Install (adjust paths first):

```bash
mkdir -p ~/.local/share/strata-nemochonk
cp configs/strata-nemochonk-fast.example.json ~/.local/share/strata-nemochonk/strata-nemochonk-fast.json
# edit config paths and tokenizer/route locations
cp configs/strata-nemochonk-fast.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now strata-nemochonk-fast
journalctl --user -u strata-nemochonk-fast -f
```

Expected ready line:

```text
[strata] Monitor: watching GPU 2 (main), GPU 1 (peer tier) (as nvidia-smi numbers them)
ready: http://127.0.0.1:8082/v1  (context 262144 tokens)
```

Smoke:

```bash
curl -s http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-abl-q8","messages":[{"role":"user","content":"What is 17*23? Reply with the number only."}],"max_tokens":32,"temperature":0,"reasoning_effort":"low"}'
# -> choices[0].message.content "391"
```

### Tokenizer and chat-template fix

- The Strata server fork auto-generates the Tekken v15 tokenizer directory from GGUF metadata
  (`_ensure_shape_tokenizer`, phase-1 commit `b6fa17501`), so no tokenizer files need be
  committed here.
- Mistral's v15 template enforces strict user/assistant alternation and rejects Pi
  compaction/tool-result histories with HTTP 400. Phase-1 commit `9b6118c9b` relaxes **only**
  that validator in `terminal/serve/frontend.py` for NemoChonk, plus removes the check from
  the live tokenizer template while preserving rendering order. The rest of the template and
  `[MODEL_SETTINGS]` are unchanged.
- Reasoning effort: template accepts `low | high | max`; live default is `high`. The server
  maps `none/off/minimal/disabled/false/no_think → low`, `medium/high → high`,
  `xhigh/max/maximum → max`. There is no true thinking-off mode for NemoChonk.

## 5. Context / RAM / rollback

- Current live context: **262,144 tokens** (`--ctx 262144`). Doubling from 128K costs ~1.66 GiB
  on main (8 trunk + MTP DSA caches, ~11.25 KiB/token, plus 2 KiB/token fp32 indexer scratch).
  The Pi `models.json` `contextWindow` must match (262144).
- Route-profile learning: set `NC_ROUTE_DUMP=/path/dump.txt` when stopping/restarting the engine to
  capture expert hit counts, then merge with
  `python3 scripts/merge-route-profiles.py configs/route-profile.next.txt configs/route-profile.txt dump.txt`
  and point `NC_ROUTE_FILE` at the merged file.
- Expert placement: `NC_EXPERT_BALANCE` default **0.05** balances hot experts onto peer; set
  `NC_EXPERT_BALANCE=0` to restore old sequential placement. `--vram-reserve-gb 0.35` gives
  79 main / 164 peer slots per MoE (243 total) and leaves ~300–400 MiB free per card.
- CPU threads: 15 measured optimum on i9-9820X (75% SMT; leaves a core free for desktop).
- Rollback to the phase-1 Strata engine (if you built it):

```bash
systemctl --user disable --now strata-nemochonk-fast
systemctl --user enable --now strata-nemochonk
```

The phase-1 config `strata-nemochonk.json` points at
`Strata-nemochonk/build-nc/strata-nemochonk` (~40–50 tok/s, native Q8_0 dense). Keep whichever
fallback service you trust enabled only one at a time (`Conflicts=` in the unit template).
- Live engine env switches worth knowing: `NC_PROFILE=1` (phase timers), `NC_EXPERT_BALANCE` (slot placement bias, default 0.05; 0 disables), `NC_LOOKUP` (prompt n-gram drafter, default on; 0 disables), `NC_LOOKUP_N` (ngram length, default 6),
  `NC_ROUTE_FILE`, `NC_NO_SPLIT_OUTPUT=1`, `NC_P100_NO_Q8=1`, `NC_P100_FP16_DENSE=1`,
  `NC_P100_BF16=1`, `NC_SPLIT_GDP=1` (gated experiment), `NC_GPU_EXPERT_CACHE=1` (gated),
  `NC_EXPERT_S2K` (lossy sidecar opt-in).
