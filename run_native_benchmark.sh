#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/assets/models/Qwen--Qwen2.5-7B-Instruct}"
GPU_ID="${GPU_ID:-0}"
DTYPE="${DTYPE:-bfloat16}"
ROUNDS="${ROUNDS:-3}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-1}"
TELEMETRY_INTERVAL="${TELEMETRY_INTERVAL:-0.2}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-qwen25_native_benchmark}"

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Error: Python executable not found: $PYTHON_BIN" >&2
  exit 127
}
command -v nvidia-smi >/dev/null 2>&1 || {
  echo "Error: nvidia-smi is not available." >&2
  exit 127
}
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "Error: model config not found: $MODEL_PATH/config.json" >&2
  echo "Set MODEL_PATH to the local Qwen2.5-7B-Instruct directory." >&2
  exit 2
fi

echo "[Native Transformers] device=$GPU_ID model=$MODEL_PATH output=$OUTPUT_PREFIX"
"$PYTHON_BIN" qwen25_native_transformers_benchmark.py \
  --model-path "$MODEL_PATH" \
  --device "$GPU_ID" \
  --dtype "$DTYPE" \
  --rounds "$ROUNDS" \
  --warmup-rounds "$WARMUP_ROUNDS" \
  --telemetry-interval "$TELEMETRY_INTERVAL" \
  --output-prefix "$OUTPUT_PREFIX" \
  "$@"
