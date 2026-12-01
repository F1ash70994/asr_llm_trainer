#!/usr/bin/env bash
# Single-node single/multi-GPU training launcher tuned for NVIDIA H200 (1x -> 8x GPUs).
#
# Usage:
#   # Auto-detect all visible GPUs (works out-of-the-box for 1x H200 or 8x H200):
#   bash scripts/launch_train.sh
#
#   # Override GPU count, configs, or extra args:
#   NPROC_PER_NODE=1 MODEL_CFG=configs/model/conformer_qwen3_1.7b.yaml \
#     TRAIN_CFG=configs/train/stage1_align.yaml bash scripts/launch_train.sh \
#     --override train.max_epochs=5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Auto-detect GPU count if NPROC_PER_NODE is not explicitly set
if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi --list-gpus | wc -l | tr -d ' ')"
  else
    NPROC_PER_NODE=1
  fi
fi

MASTER_PORT="${MASTER_PORT:-29500}"
BASE_CFG="${BASE_CFG:-configs/base.yaml}"
MODEL_CFG="${MODEL_CFG:-configs/model/conformer_qwen3_1.7b.yaml}"
DATA_CFG="${DATA_CFG:-configs/data/asr_librispeech.yaml}"
TRAIN_CFG="${TRAIN_CFG:-configs/train/stage1_align.yaml}"
PARALLEL_CFG="${PARALLEL_CFG:-configs/parallel/ddp.yaml}"

# Linux / H200 performance environment defaults
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

echo "[launch_train] GPUs=${NPROC_PER_NODE} | model=${MODEL_CFG} | data=${DATA_CFG} | train=${TRAIN_CFG} | parallel=${PARALLEL_CFG}"

if [[ "${NPROC_PER_NODE}" -le 1 ]]; then
  python3 scripts/train.py \
    --base_cfg "${BASE_CFG}" \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg "${DATA_CFG}" \
    --train_cfg "${TRAIN_CFG}" \
    --parallel_cfg "${PARALLEL_CFG}" \
    "$@"
else
  torchrun \
    --standalone \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    scripts/train.py \
    --base_cfg "${BASE_CFG}" \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg "${DATA_CFG}" \
    --train_cfg "${TRAIN_CFG}" \
    --parallel_cfg "${PARALLEL_CFG}" \
    "$@"
fi
