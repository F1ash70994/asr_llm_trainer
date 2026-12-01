#!/usr/bin/env bash
# Single-node single/multi-GPU distributed evaluation launcher.
#
# Usage:
#   CKPT=checkpoints/stage1_align/best EVAL_DATA=data/aishell_test.jsonl METRIC=cer \
#     OUTPUT_DIR=outputs/eval_aishell bash scripts/launch_eval.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi --list-gpus | wc -l | tr -d ' ')"
  else
    NPROC_PER_NODE=1
  fi
fi

MASTER_PORT="${MASTER_PORT:-29501}"
MODEL_CFG="${MODEL_CFG:-configs/model/conformer_qwen3_1.7b.yaml}"
CKPT="${CKPT:-checkpoints/stage1_align/best}"
EVAL_DATA="${EVAL_DATA:-data/eval.jsonl}"
METRIC="${METRIC:-wer}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/eval}"
BATCH_SIZE="${BATCH_SIZE:-16}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[launch_eval] GPUs=${NPROC_PER_NODE} | ckpt=${CKPT} | data=${EVAL_DATA} | metric=${METRIC}"

if [[ "${NPROC_PER_NODE}" -le 1 ]]; then
  python3 scripts/eval.py \
    --model_cfg "${MODEL_CFG}" \
    --ckpt "${CKPT}" \
    --eval_data "${EVAL_DATA}" \
    --metric "${METRIC}" \
    --batch_size "${BATCH_SIZE}" \
    --output_dir "${OUTPUT_DIR}" \
    "$@"
else
  torchrun \
    --standalone \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    scripts/eval.py \
    --model_cfg "${MODEL_CFG}" \
    --ckpt "${CKPT}" \
    --eval_data "${EVAL_DATA}" \
    --metric "${METRIC}" \
    --batch_size "${BATCH_SIZE}" \
    --output_dir "${OUTPUT_DIR}" \
    "$@"
fi
