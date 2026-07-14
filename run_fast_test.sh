#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
MATRIX_SIZES="${MATRIX_SIZES:-8192 12288 16384}"
WARMUP="${WARMUP:-10}"
ITERATIONS="${ITERATIONS:-30}"
ROUNDS="${ROUNDS:-5}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-1}"
MEMORY_TEST_GIB="${MEMORY_TEST_GIB:-12}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-rtx_pro_6000}"

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Error: Python executable not found: $PYTHON_BIN" >&2
  exit 127
}
command -v nvidia-smi >/dev/null 2>&1 || {
  echo "Error: nvidia-smi is not available." >&2
  exit 127
}

IFS=' ' read -r -a MATRIX_SIZE_ARGS <<< "$MATRIX_SIZES"

echo "[GPU compute] device=$GPU_ID sizes=$MATRIX_SIZES output=$OUTPUT_PREFIX"
"$PYTHON_BIN" fast_test.py \
  --device "$GPU_ID" \
  --matrix-sizes "${MATRIX_SIZE_ARGS[@]}" \
  --warmup "$WARMUP" \
  --iterations "$ITERATIONS" \
  --rounds "$ROUNDS" \
  --cooldown-seconds "$COOLDOWN_SECONDS" \
  --memory-test-gib "$MEMORY_TEST_GIB" \
  --output-prefix "$OUTPUT_PREFIX" \
  "$@"
