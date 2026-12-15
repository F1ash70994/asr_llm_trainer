#!/usr/bin/env bash
# End-to-End 4-Stage Xiaomi-CocktailASR-1 Training & Evaluation Pipeline (Feature-Level Segment Embedding)
# Hardware target: Dual H200 (2 x 141 GB VRAM) with Whisper-Large-v3 (seg_id=0/1) + FrameStackMLP + Qwen3-8B
#
# Usage:
#   # Root path is configured centrally in configs/paths.yaml (default: /mnt/yanshuchang/lizhou)
#   # Override on the fly via ASR_LLM_ROOT_DIR=/new/root if needed.
#
#   # Run all 4 stages (auto-detects local models/datasets under ${MODELS_ROOT} & ${DATA_ROOT}):
#   NPROC=2 bash scripts/run_ts_4stage.sh
#
#   # Run specific stages only (e.g. Stage 1 & Stage 2 first):
#   NPROC=2 START_STAGE=1 END_STAGE=2 bash scripts/run_ts_4stage.sh
#
#   # Explicitly point to custom model directories if desired:
#   WHISPER_PATH=/mnt/yanshuchang/lizhou/models/whisper-large-v3 QWEN_PATH=/mnt/yanshuchang/lizhou/models/Qwen3-8B NPROC=2 bash scripts/run_ts_4stage.sh

set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

NPROC="${NPROC:-2}"
EXP_NAME="${EXP_NAME:-ts_asr}"
OUT_ROOT="${OUT_ROOT:-outputs/ts_asr}"
START_STAGE="${START_STAGE:-1}"
END_STAGE="${END_STAGE:-4}"
PARALLEL_CFG="${PARALLEL_CFG:-configs/parallel/ddp.yaml}"
MODEL_CFG="${MODEL_CFG:-configs/model/whisper_qwen3_8b_ts.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Resolve centralized data/model roots from configs/paths.yaml (or ASR_LLM_ROOT_DIR)
DATA_ROOT="${DATA_ROOT:-$(${PYTHON_BIN} -c 'from src.core.paths import get_data_root; print(get_data_root())')}"
MODELS_ROOT="${MODELS_ROOT:-$(${PYTHON_BIN} -c 'from src.core.paths import get_models_root; print(get_models_root())')}"

mkdir -p "logs/${EXP_NAME}" "runs/${EXP_NAME}"

if [[ -z "${WHISPER_PATH:-}" ]]; then
  if [[ -d "${MODELS_ROOT}/whisper-large-v3" ]]; then
    WHISPER_PATH="${MODELS_ROOT}/whisper-large-v3"
  else
    WHISPER_PATH="openai/whisper-large-v3"
  fi
fi
if [[ -z "${QWEN_PATH:-}" ]]; then
  if [[ -d "${MODELS_ROOT}/Qwen3-8B" ]]; then
    QWEN_PATH="${MODELS_ROOT}/Qwen3-8B"
  else
    QWEN_PATH="Qwen/Qwen3-8B"
  fi
fi
COT_SAMPLES="${COT_SAMPLES:-10000}"

MODEL_OVERRIDES=(
  "model.encoder.pretrained_path=${WHISPER_PATH}"
  "model.llm.pretrained_path=${QWEN_PATH}"
)

if [[ "${NPROC}" -gt 1 ]]; then
  LAUNCH="torchrun --nproc_per_node=${NPROC}"
else
  LAUNCH="${PYTHON_BIN}"
fi

eval_checkpoint() {
  local ckpt_dir="$1"
  local tag="$2"
  echo ">>> Evaluating ${tag} (${ckpt_dir}) on ZH & EN stress-test suites (concat_mode=segment)..."
  if [[ -f data/ts_eval_aishell/all_eval.jsonl ]]; then
    ${LAUNCH} scripts/eval.py \
      --model_cfg "${MODEL_CFG}" \
      --ckpt "${ckpt_dir}" \
      --data_cfg configs/eval/ts_asr_zh.yaml \
      --override "${MODEL_OVERRIDES[@]}" data.eval.concat_mode=segment data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl \
      --batch_size 16 \
      --output_dir "${OUT_ROOT}/${tag}_zh"
  fi
  if [[ -f data/ts_eval_librispeech/all_eval.jsonl ]]; then
    ${LAUNCH} scripts/eval.py \
      --model_cfg "${MODEL_CFG}" \
      --ckpt "${ckpt_dir}" \
      --data_cfg configs/eval/ts_asr_en.yaml \
      --override "${MODEL_OVERRIDES[@]}" data.eval.concat_mode=segment data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl \
      --batch_size 16 \
      --output_dir "${OUT_ROOT}/${tag}_en"
  fi
}

# ==============================================================================
# Stage 1: Single-Speaker ASR Base Model Alignment (Adaptor only, seg_emb frozen at 0)
# ==============================================================================
if [[ "${START_STAGE}" -le 1 && "${END_STAGE}" -ge 1 ]]; then
  echo "==================== STAGE 1: ASR Base Model Alignment ===================="
  ${LAUNCH} scripts/train.py \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg configs/data/ts_stage1_pilot.yaml \
    --train_cfg configs/train/ts_stage1_align.yaml \
    --parallel_cfg "${PARALLEL_CFG}" \
    --override "${MODEL_OVERRIDES[@]}" "logging.tensorboard_dir=runs/${EXP_NAME}/stage1_align"
fi

# ==============================================================================
# Stage 2: TS-ASR Base Training (Unfreeze Whisper + BERT Segment Embedding + Adaptor + LLM LoRA)
# ==============================================================================
if [[ "${START_STAGE}" -le 2 && "${END_STAGE}" -ge 2 ]]; then
  echo "==================== STAGE 2: TS-ASR Base Model Training ===================="
  STAGE1_CKPT="checkpoints/ts_stage1_align/best"
  [[ -d "${STAGE1_CKPT}" ]] || STAGE1_CKPT="checkpoints/ts_stage1_align/final"
  ${LAUNCH} scripts/train.py \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg configs/data/ts_stage2_pilot.yaml \
    --train_cfg configs/train/ts_stage2_ts_asr.yaml \
    --parallel_cfg "${PARALLEL_CFG}" \
    --init_from "${STAGE1_CKPT}" \
    --override "${MODEL_OVERRIDES[@]}" "logging.tensorboard_dir=runs/${EXP_NAME}/stage2_ts_asr"

  STAGE2_CKPT="checkpoints/ts_stage2_ts_asr/best"
  [[ -d "${STAGE2_CKPT}" ]] || STAGE2_CKPT="checkpoints/ts_stage2_ts_asr/final"
  eval_checkpoint "${STAGE2_CKPT}" "stage2_seg_emb"
fi

# ==============================================================================
# Stage 3: TS-ASR + CoT 1:1 Joint Training (CAM++ similarity levels 1..5)
# ==============================================================================
if [[ "${START_STAGE}" -le 3 && "${END_STAGE}" -ge 3 ]]; then
  echo "==================== STAGE 3: TS-ASR + CoT Training ===================="
  if [[ ! -f data/ts_cot_pilot/stage3_cot_train.jsonl ]]; then
    echo ">>> Generating Stage-3 CoT + Standard 1:1 dataset (${COT_SAMPLES} samples)..."
    ${PYTHON_BIN} scripts/generate_cot_data.py \
      --hf_dataset "${DATA_ROOT}/AISHELL-1" --hf_split train \
      --output_dir data/ts_cot_pilot \
      --num_samples "${COT_SAMPLES}" \
      --mix_standard_ratio 0.5 \
      --speaker_encoder auto
  fi

  STAGE2_CKPT="checkpoints/ts_stage2_ts_asr/best"
  [[ -d "${STAGE2_CKPT}" ]] || STAGE2_CKPT="checkpoints/ts_stage2_ts_asr/final"
  ${LAUNCH} scripts/train.py \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg configs/data/ts_stage3_cot_pilot.yaml \
    --train_cfg configs/train/ts_stage3_cot.yaml \
    --parallel_cfg "${PARALLEL_CFG}" \
    --init_from "${STAGE2_CKPT}" \
    --override "${MODEL_OVERRIDES[@]}" "logging.tensorboard_dir=runs/${EXP_NAME}/stage3_cot"

  STAGE3_CKPT="checkpoints/ts_stage3_cot/best"
  [[ -d "${STAGE3_CKPT}" ]] || STAGE3_CKPT="checkpoints/ts_stage3_cot/final"
  eval_checkpoint "${STAGE3_CKPT}" "stage3_cot"
fi

# ==============================================================================
# Stage 4: Controlled-Ratio SFT (4a) + GRPO Reinforcement Learning (4b)
# ==============================================================================
if [[ "${START_STAGE}" -le 4 && "${END_STAGE}" -ge 4 ]]; then
  echo "==================== STAGE 4a: Controlled-Ratio SFT ===================="
  STAGE3_CKPT="checkpoints/ts_stage3_cot/best"
  [[ -d "${STAGE3_CKPT}" ]] || STAGE3_CKPT="checkpoints/ts_stage3_cot/final"
  [[ -d "${STAGE3_CKPT}" ]] || STAGE3_CKPT="checkpoints/ts_stage2_ts_asr/best"
  ${LAUNCH} scripts/train.py \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg configs/data/ts_stage4_pilot.yaml \
    --train_cfg configs/train/ts_stage4_sft.yaml \
    --parallel_cfg "${PARALLEL_CFG}" \
    --init_from "${STAGE3_CKPT}" \
    --override "${MODEL_OVERRIDES[@]}" "logging.tensorboard_dir=runs/${EXP_NAME}/stage4_sft"

  STAGE4A_CKPT="checkpoints/ts_stage4_sft/best"
  [[ -d "${STAGE4A_CKPT}" ]] || STAGE4A_CKPT="checkpoints/ts_stage4_sft/final"
  eval_checkpoint "${STAGE4A_CKPT}" "stage4a_sft"

  echo "==================== STAGE 4b: GRPO RL Fine-Tuning ===================="
  ${PYTHON_BIN} scripts/train_grpo.py \
    --model_cfg "${MODEL_CFG}" \
    --data_cfg configs/data/ts_stage4_pilot.yaml \
    --train_cfg configs/train/ts_stage4_grpo.yaml \
    --init_from "${STAGE4A_CKPT}" \
    --override "${MODEL_OVERRIDES[@]}" "logging.tensorboard_dir=runs/${EXP_NAME}/stage4_grpo"

  eval_checkpoint "checkpoints/ts_stage4_grpo/final" "stage4b_grpo"
fi

if [[ -d "${OUT_ROOT}" ]]; then
  ${PYTHON_BIN} scripts/summarize_ts_eval.py --eval_root "${OUT_ROOT}"
fi
