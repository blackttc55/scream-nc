#!/usr/bin/env bash
# Build a route-profile file from a workload (runs a short generation, dumps expert-hit counts at unload).
# Usage: bash scripts/dump-route-profile.sh [prompt-file] [out-profile]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$HOME/data/nano}
MODEL=${MODEL:-$MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf}
BIN=${BIN:-$HERE/build/scream-nc}
PROMPT_FILE=${1:-}
OUT=${2:-$HERE/configs/route-profile.generated.txt}

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,1}
export STRATA_PEER_DIRECT_SIGNAL=${STRATA_PEER_DIRECT_SIGNAL:-1}
export NC_ROUTE_DUMP="$OUT"

if [ -n "$PROMPT_FILE" ]; then
  PROMPT=$(cat "$PROMPT_FILE")
  "$BIN" --model "$MODEL" --prompt "$PROMPT" --gen 256 --temp 0 \
    --gpu-ids 0 --peer-device 1 --ctx 8192 --promote 0 --mtp 0 --chunk 512 \
    --vram-reserve-gb 0.75 --cpu-threads 14
else
  "$BIN" --model "$MODEL" --chat "Explain how Gated Delta Product recurrence and sparse attention can be combined in a Mixture-of-Experts language model, with a short example." \
    --gen 256 --temp 0 --gpu-ids 0 --peer-device 1 --ctx 8192 --promote 0 --mtp 0 --chunk 512 \
    --vram-reserve-gb 0.75 --cpu-threads 14
fi

echo "wrote route profile: $OUT"
