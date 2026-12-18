#!/usr/bin/env bash
# Quick direct engine smoke test / chat without the Strata HTTP server.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$HOME/data/nano}
MODEL=${MODEL:-$MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf}
BIN=${BIN:-$HERE/build/scream-nc}

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,1}
export STRATA_PEER_DIRECT_SIGNAL=${STRATA_PEER_DIRECT_SIGNAL:-1}
ROUTE=${NC_ROUTE_FILE:-$HERE/configs/route-profile.txt}
if [ -f "$ROUTE" ]; then export NC_ROUTE_FILE="$ROUTE"; fi

PROMPT=${1:-"What is 17*23? Reply with the number only."}
exec "$BIN" \
  --model "$MODEL" --chat "$PROMPT" --reasoning low --gen 32 --temp 0 \
  --gpu-ids 0 --peer-device 1 --ctx 262144 --promote 0 --mtp 1 --mtp-depth 2 \
  --chunk 512 --vram-reserve-gb 0.75 --cpu-threads 14
