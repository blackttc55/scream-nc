#!/usr/bin/env bash
# Sweep CPU expert thread counts on the live-shaped benchmark and print decode/prefill results.
# Measured on i9-9820X (10C/20T): 15 threads is the final optimum (75% SMT); 20 was intentionally
# not tested to leave a core free for the desktop.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$HOME/data/nano}
MODEL=${MODEL:-$MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf}
BIN=${BIN:-$HERE/build/scream-nc}
THREADS_LIST=${THREADS_LIST:-"8 10 12 14 16 18"}
CTX=${CTX:-262144}
OUT=${OUT:-$HERE/benchmarks/thread-sweep}
ROUTE=${NC_ROUTE_FILE:-$HERE/configs/route-profile.txt}

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,1}
export STRATA_PEER_DIRECT_SIGNAL=${STRATA_PEER_DIRECT_SIGNAL:-1}
if [ -f "$ROUTE" ]; then export NC_ROUTE_FILE="$ROUTE"; fi

mkdir -p "$OUT"
printf '| threads | tg tok/s | pp tok/s | log |\n|---:|---:|---:|---|\n'
for t in $THREADS_LIST; do
  log="$OUT/nc-thread-$t.log"
  "$BIN" --model "$MODEL" --bench --pp 128 --tg 64 --repeats 1 \
    --gpu-ids 0 --peer-device 1 --ctx "$CTX" --promote 0 --mtp 1 --mtp-depth 2 \
    --chunk 512 --vram-reserve-gb 0.35 --cpu-threads "$t" >"$log" 2>&1
  line=$(grep -E '^\| MTP \|' "$log" | tail -1 || true)
  tg=$(echo "$line" | awk -F'|' '{gsub(/ /,"",$7); print $7}')
  pp=$(echo "$line" | awk -F'|' '{gsub(/ /,"",$6); print $6}')
  printf '| %s | %s | %s | %s |\n' "$t" "${tg:-?}" "${pp:-?}" "$log"
done
