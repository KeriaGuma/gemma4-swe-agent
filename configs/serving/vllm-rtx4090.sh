#!/usr/bin/env bash
# Reference single-GPU vLLM serving launch template for Gemma-4-31B-IT (4-bit QAT W4A16).
# Fits natively on RTX 4090 (48GB) or RTX 5090 (32GB, 1-stream merged mode).
#
# Usage:
#   MODEL_DIR=/path/to/gemma-4-31b-it-qat-w4a16-ct \
#   ADAPTER_DIR=/path/to/stage2-v4-r20-aliased \
#   bash configs/serving/vllm-rtx4090.sh

set -euo pipefail

MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to local Gemma-4-31B-IT W4A16 checkpoint}"
ADAPTER_DIR="${ADAPTER_DIR:-}"
ADAPTER_NAME="${ADAPTER_NAME:-stage2_v4_r20}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

ARGS=(
  --model "${MODEL_DIR}"
  --served-model-name "base-qat"
  --host "${HOST}"
  --port "${PORT}"
  --dtype bfloat16
  --tensor-parallel-size 1
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --enable-auto-tool-choice
  --tool-call-parser gemma4
  --reasoning-parser gemma4
  --hf-overrides '{"architectures":["Gemma4ForCausalLM"]}'
)

if [[ -n "${ADAPTER_DIR}" ]]; then
  ARGS+=(
    --enable-lora
    --max-lora-rank 24
    --lora-modules "${ADAPTER_NAME}=${ADAPTER_DIR}"
  )
fi

echo "Launching vLLM on http://${HOST}:${PORT} (max_model_len=${MAX_MODEL_LEN}, max_num_seqs=${MAX_NUM_SEQS})"
echo "After startup, verify LoRA activation before any rollout:"
echo "  gemma4-swe probe-vllm --base-url http://${HOST}:${PORT} --base-model base-qat --adapter-model ${ADAPTER_NAME}"

exec vllm serve "${ARGS[@]}"
