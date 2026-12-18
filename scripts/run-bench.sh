#!/usr/bin/env bash
# Run the canonical 2xP100 Scream-NC benchmark (pp128 / tg64, MTP depth 2, 256K context).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$HOME/data/nano}
MODEL=${MODEL:-$MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf}
THREADS=${THREADS:-14}
ROUTE=${NC_ROUTE_FILE:-$HERE/configs/route-profile.txt}
CTX=${CTX:-262144}
BIN=${BIN:-$HERE/build/scream-nc}

[ -x "$BIN" ] || { echo "missing $BIN - run bash build.sh first" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL - run scripts/download-model.sh" >&2; exit 1; }

# Pin the watercooled P100 (nvidia-smi GPU 2, bus 65:00) as CUDA 0 and the air P100 (GPU 1, bus 18:00) as CUDA 1.
# Adjust CUDA_VISIBLE_DEVICES if your cards enumerate differently, or unset it to use default CUDA order.
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,1}
export STRATA_PEER_DIRECT_SIGNAL=${STRATA_PEER_DIRECT_SIGNAL:-1}
if [ -f "$ROUTE" ]; then export NC_ROUTE_FILE="$ROUTE"; fi

echo "model=$MODEL"
echo "threads=$THREADS ctx=$CTX route=${NC_ROUTE_FILE:-none}"
exec "$BIN" \
  --model "$MODEL" \
  --bench --pp 128 --tg 64 --repeats 1 \
  --gpu-ids 0 --peer-device 1 \
  --ctx "$CTX" --promote 0 --mtp 1 --mtp-depth 2 \
  --chunk 512 --vram-reserve-gb 0.75 \
  --cpu-threads "$THREADS"
