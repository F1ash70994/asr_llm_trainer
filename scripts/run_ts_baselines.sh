#!/usr/bin/env bash
# End-to-end TS-ASR Baseline Evaluation Pipeline:
#   Paths:     Resolved centrally from configs/paths.yaml (default root: /mnt/yanshuchang/lizhou)
#   Datasets:  Local ${DATA_ROOT}/AISHELL-1 (zh) + ${DATA_ROOT}/librispeech_asr (en)
#              (automatically falls back to HuggingFace Hub IDs if local paths do not exist)
#              each with single_speaker + negative + 2/3spk @ +5, 0, -5, -10 dB
#   Baselines: ${MODELS_ROOT}/Xiaomi-CocktailASR-1 + ${MODELS_ROOT}/Qwen3-ASR-1.7B (fallback: HF Hub)
#
# Usage on GPU server:
#   NPROC=1 NUM_SAMPLES=100 bash scripts/run_ts_baselines.sh
#   NPROC=4 NUM_SAMPLES=200 bash scripts/run_ts_baselines.sh

set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

NPROC="${NPROC:-1}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
OUT_ROOT="${OUT_ROOT:-outputs/ts_asr/ts_baselines}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Resolve centralized data/model roots from configs/paths.yaml (or ASR_LLM_ROOT_DIR)
DATA_ROOT="${DATA_ROOT:-$(${PYTHON_BIN} -c 'from src.core.paths import get_data_root; print(get_data_root())')}"
MODELS_ROOT="${MODELS_ROOT:-$(${PYTHON_BIN} -c 'from src.core.paths import get_models_root; print(get_models_root())')}"

AISHELL_PATH="${AISHELL_PATH:-${DATA_ROOT}/AISHELL-1}"
LIBRI_PATH="${LIBRI_PATH:-${DATA_ROOT}/librispeech_asr}"
if [[ -z "${COCKTAIL_MODEL:-}" ]]; then
  if [[ -d "${MODELS_ROOT}/Xiaomi-CocktailASR-1" ]]; then
    COCKTAIL_MODEL="${MODELS_ROOT}/Xiaomi-CocktailASR-1"
  else
    COCKTAIL_MODEL="Ease3/Xiaomi-CocktailASR-1"
  fi
fi
if [[ -z "${QWEN_ASR_MODEL:-}" ]]; then
  if [[ -d "${MODELS_ROOT}/Qwen3-ASR-1.7B" ]]; then
    QWEN_ASR_MODEL="${MODELS_ROOT}/Qwen3-ASR-1.7B"
  else
    QWEN_ASR_MODEL="Qwen/Qwen3-ASR-1.7B"
  fi
fi

if [[ ! -e "${AISHELL_PATH}" ]]; then
  AISHELL_PATH="TwinkStart/AISHELL-1"
fi
if [[ ! -e "${LIBRI_PATH}" ]]; then
  LIBRI_PATH="openslr/librispeech_asr"
fi

if [[ "${NPROC}" -gt 1 ]]; then
  LAUNCH="torchrun --nproc_per_node=${NPROC}"
  COCKTAIL_DEVICE_MAP="${COCKTAIL_DEVICE_MAP:-}"
else
  LAUNCH="${PYTHON_BIN}"
  # Default to HF device_map="auto" on NPROC=1 so 8.8B CocktailASR-1 shards cleanly across 2x20GB GPUs
  COCKTAIL_DEVICE_MAP="${COCKTAIL_DEVICE_MAP:-auto}"
fi

COCKTAIL_EXTRA_ARGS=()
if [[ -n "${COCKTAIL_DEVICE_MAP}" ]]; then
  COCKTAIL_EXTRA_ARGS+=(--baseline_device_map "${COCKTAIL_DEVICE_MAP}")
fi

echo "=== [0/3] Pre-downloading Baseline Models (HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER}) ==="
${PYTHON_BIN} -c "
from huggingface_hub import snapshot_download
for repo in ('${COCKTAIL_MODEL}', '${QWEN_ASR_MODEL}'):
    import os
    if not os.path.isdir(repo):
        print(f'Downloading {repo} ...', flush=True)
        snapshot_download(repo_id=repo)
"

echo "=== [1/3] Preparing TS-ASR Evaluation Suites (N=${NUM_SAMPLES} per scenario) ==="
echo "  AISHELL-1 source:   ${AISHELL_PATH}"
echo "  LibriSpeech source: ${LIBRI_PATH}"

if [[ ! -f data/ts_eval_aishell/all_eval.jsonl ]]; then
  ${PYTHON_BIN} scripts/prepare_ts_eval.py \
    --hf_dataset "${AISHELL_PATH}" --hf_split test \
    --output_dir data/ts_eval_aishell \
    --num_samples_per_scenario "${NUM_SAMPLES}" \
    --snr_list 5 0 -5 -10 \
    --num_speakers_list 2 3
fi

if [[ ! -f data/ts_eval_librispeech/all_eval.jsonl ]]; then
  ${PYTHON_BIN} scripts/prepare_ts_eval.py \
    --hf_dataset "${LIBRI_PATH}" --hf_subset clean --hf_split test \
    --output_dir data/ts_eval_librispeech \
    --num_samples_per_scenario "${NUM_SAMPLES}" \
    --snr_list 5 0 -5 -10 \
    --num_speakers_list 2 3
fi

echo "=== [2/3] Evaluating Baselines on AISHELL-1 (ZH) ==="
${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 --baseline_model_id "${COCKTAIL_MODEL}" ${COCKTAIL_EXTRA_ARGS[@]+"${COCKTAIL_EXTRA_ARGS[@]}"} \
  --data_cfg configs/eval/ts_asr_zh.yaml \
  --override data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/zh_cocktailasr1_std"

${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 --baseline_model_id "${COCKTAIL_MODEL}" ${COCKTAIL_EXTRA_ARGS[@]+"${COCKTAIL_EXTRA_ARGS[@]}"} --baseline_cot \
  --data_cfg configs/eval/ts_asr_zh.yaml \
  --override data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/zh_cocktailasr1_cot"

${LAUNCH} scripts/eval.py \
  --baseline qwen3_asr --baseline_model_id "${QWEN_ASR_MODEL}" --baseline_language Chinese \
  --data_cfg configs/eval/ts_asr_zh.yaml \
  --override data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl data.eval.concat_mode=mix_only \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/zh_qwen3_asr_1.7b"

echo "=== [3/3] Evaluating Baselines on LibriSpeech test-clean (EN) ==="
${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 --baseline_model_id "${COCKTAIL_MODEL}" ${COCKTAIL_EXTRA_ARGS[@]+"${COCKTAIL_EXTRA_ARGS[@]}"} \
  --data_cfg configs/eval/ts_asr_en.yaml \
  --override data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/en_cocktailasr1_std"

${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 --baseline_model_id "${COCKTAIL_MODEL}" ${COCKTAIL_EXTRA_ARGS[@]+"${COCKTAIL_EXTRA_ARGS[@]}"} --baseline_cot \
  --data_cfg configs/eval/ts_asr_en.yaml \
  --override data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/en_cocktailasr1_cot"

${LAUNCH} scripts/eval.py \
  --baseline qwen3_asr --baseline_model_id "${QWEN_ASR_MODEL}" --baseline_language English \
  --data_cfg configs/eval/ts_asr_en.yaml \
  --override data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl data.eval.concat_mode=mix_only \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/en_qwen3_asr_1.7b"

${PYTHON_BIN} scripts/summarize_ts_eval.py --eval_root "${OUT_ROOT}"
