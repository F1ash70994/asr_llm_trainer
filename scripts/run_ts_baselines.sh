#!/usr/bin/env bash
# End-to-end TS-ASR Baseline Evaluation Pipeline:
#   Datasets:  AISHELL-1 (zh) + LibriSpeech test-clean (en)
#              each with single_speaker + negative + 2/3spk @ +5, 0, -5, -10 dB
#   Baselines: Ease3/Xiaomi-CocktailASR-1 (standard & CoT) + Qwen/Qwen3-ASR-1.7B
#
# Usage on a GPU server (single GPU or multi-GPU via NPROC):
#   NPROC=1 NUM_SAMPLES=100 bash scripts/run_ts_baselines.sh
#   NPROC=4 NUM_SAMPLES=200 bash scripts/run_ts_baselines.sh

set -euo pipefail

NPROC="${NPROC:-1}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
OUT_ROOT="${OUT_ROOT:-outputs/ts_baselines}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${NPROC}" -gt 1 ]]; then
  LAUNCH="torchrun --nproc_per_node=${NPROC}"
else
  LAUNCH="${PYTHON_BIN}"
fi

echo "=== [1/3] Preparing TS-ASR Evaluation Suites (N=${NUM_SAMPLES} per scenario) ==="
if [[ ! -f data/ts_eval_aishell/all_eval.jsonl ]]; then
  ${PYTHON_BIN} scripts/prepare_ts_eval.py \
    --hf_dataset TwinkStart/AISHELL-1 --hf_split test \
    --output_dir data/ts_eval_aishell \
    --num_samples_per_scenario "${NUM_SAMPLES}" \
    --snr_list 5 0 -5 -10 \
    --num_speakers_list 2 3
fi

if [[ ! -f data/ts_eval_librispeech/all_eval.jsonl ]]; then
  ${PYTHON_BIN} scripts/prepare_ts_eval.py \
    --hf_dataset openslr/librispeech_asr --hf_subset clean --hf_split test \
    --output_dir data/ts_eval_librispeech \
    --num_samples_per_scenario "${NUM_SAMPLES}" \
    --snr_list 5 0 -5 -10 \
    --num_speakers_list 2 3
fi

echo "=== [2/3] Evaluating Baselines on AISHELL-1 (ZH) ==="
${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 \
  --data_cfg configs/eval/ts_asr_zh.yaml \
  --override data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/zh_cocktailasr1_std"

${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 --baseline_cot \
  --data_cfg configs/eval/ts_asr_zh.yaml \
  --override data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/zh_cocktailasr1_cot"

${LAUNCH} scripts/eval.py \
  --baseline qwen3_asr --baseline_language Chinese \
  --data_cfg configs/eval/ts_asr_zh.yaml \
  --override data.eval.manifest_path=data/ts_eval_aishell/all_eval.jsonl data.eval.concat_mode=mix_only \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/zh_qwen3_asr_1.7b"

echo "=== [3/3] Evaluating Baselines on LibriSpeech test-clean (EN) ==="
${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 \
  --data_cfg configs/eval/ts_asr_en.yaml \
  --override data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/en_cocktailasr1_std"

${LAUNCH} scripts/eval.py \
  --baseline cocktailasr1 --baseline_cot \
  --data_cfg configs/eval/ts_asr_en.yaml \
  --override data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/en_cocktailasr1_cot"

${LAUNCH} scripts/eval.py \
  --baseline qwen3_asr --baseline_language English \
  --data_cfg configs/eval/ts_asr_en.yaml \
  --override data.eval.manifest_path=data/ts_eval_librispeech/all_eval.jsonl data.eval.concat_mode=mix_only \
  --batch_size "${BATCH_SIZE}" \
  --output_dir "${OUT_ROOT}/en_qwen3_asr_1.7b"

${PYTHON_BIN} scripts/summarize_ts_eval.py --eval_root "${OUT_ROOT}"
