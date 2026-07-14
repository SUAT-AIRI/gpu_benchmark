#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/assets/models/Qwen--Qwen2.5-7B-Instruct}"
GPU_ID="${GPU_ID:-0}"
DTYPE="${DTYPE:-bfloat16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
ROUNDS="${ROUNDS:-3}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-1}"
TELEMETRY_INTERVAL="${TELEMETRY_INTERVAL:-0.2}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-vllm_qwen25_pro6000}"
SERVER_LOG="${SERVER_LOG:-vllm_pro6000_server.log}"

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

echo "[vLLM] device=$GPU_ID model=$MODEL_PATH output=$OUTPUT_PREFIX"
"$PYTHON_BIN" vllm_qwen25_serving_benchmark.py \
  --model-path "$MODEL_PATH" \
  --device "$GPU_ID" \
  --dtype "$DTYPE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --rounds "$ROUNDS" \
  --warmup-rounds "$WARMUP_ROUNDS" \
  --telemetry-interval "$TELEMETRY_INTERVAL" \
  --output-prefix "$OUTPUT_PREFIX" \
  --server-log "$SERVER_LOG" \
  "$@"
