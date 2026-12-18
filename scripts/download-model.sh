#!/usr/bin/env bash
# Download the MXFP4_MOE GGUF pair for Mistral 5 Nano (NemoChonk-95B-A7B) and verify SHA-256.
# Model is NOT redistributed by this repo; it is licensed under the Mistral 5 Ecosystem Open-Weight License.
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-$HOME/data/nano}
REPO_URL="https://huggingface.co/foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF/resolve/main"
SHARD1="NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf"
SHARD2="NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00002-of-00002.gguf"

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

fetch() {
  local file=$1
  if [ -s "$file" ]; then
    echo "already present: $file"
    return
  fi
  echo "downloading $file ..."
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x16 -s16 -c -o "$file" "$REPO_URL/$file"
  elif command -v hf >/dev/null 2>&1; then
    hf download foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF "$file" --local-dir "$MODEL_DIR"
  else
    curl -fL -C - -o "$file" "$REPO_URL/$file"
  fi
}

fetch "$SHARD1"
fetch "$SHARD2"

if curl -fsSL -o SHA256SUMS.txt "$REPO_URL/SHA256SUMS.txt"; then
  echo "verifying SHA-256 ..."
  sed '1s/^\xEF\xBB\xBF//' SHA256SUMS.txt | grep -E 'MXFP4_MOE-0000[12]-of-00002\.gguf' | sha256sum -c -
else
  echo "warning: could not fetch SHA256SUMS.txt; verify manually." >&2
fi

echo
echo "Next:"
echo "  MODEL_DIR=$MODEL_DIR bash scripts/run-bench.sh"
