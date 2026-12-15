#!/usr/bin/env python3
"""Multi-GPU distributed benchmark evaluation entrypoint supporting JSONL, HuggingFace, Kaldi, CSV, and Mixture.

Examples:
    # Evaluate local JSONL manifest (Chinese CER)
    torchrun --nproc_per_node=8 scripts/eval.py \\
      --model_cfg configs/model/canary_qwen_2.5b.yaml \\
      --eval_data data/aishell_test.jsonl \\
      --metric cer \\
      --output_dir outputs/eval_aishell/

    # Evaluate HuggingFace Hub dataset directly (English LibriSpeech WER, zero conversion)
    python scripts/eval.py \\
      --model_cfg configs/model/canary_qwen_2.5b.yaml \\
      --eval_data openslr/librispeech_asr --eval_format huggingface \\
      --eval_subset clean --eval_split test \\
      --metric wer \\
      --output_dir outputs/eval_libri_clean/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.paths import configure_isolated_cache_env, get_root_dir

if get_root_dir().is_dir():
    configure_isolated_cache_env(create_dirs=False)

from src.core.config import load_config
from src.core.dist_utils import (
    cleanup_distributed,
    configure_cuda_backend,
    init_distributed,
    is_main_process,
)
from src.core.logger import TensorBoardLogger, setup_logging
from src.data import build_dataset, infer_dataset_spec
from src.evaluation.evaluator import DistributedEvaluator
from src.inference.external_baselines import build_external_baseline_predictor
from src.inference.predictor import AudioLLMPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed Audio-LLM evaluation.")
    parser.add_argument("--base_cfg", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--model_cfg",
        type=str,
        default=None,
        help="Model architecture YAML (required unless --baseline is specified).",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Optional external baseline predictor: cocktailasr1 | cocktailasr1_batch | whisper | qwen3_asr.",
    )
    parser.add_argument(
        "--baseline_model_id",
        type=str,
        default=None,
        help="Optional HuggingFace repo ID or local path for --baseline.",
    )
    parser.add_argument(
        "--baseline_dtype",
        type=str,
        default="bfloat16",
        help="Precision for --baseline (bfloat16 | float16 | float32).",
    )
    parser.add_argument(
        "--baseline_cot",
        action="store_true",
        help="Enable CoT reasoning mode for external baselines that support it (e.g. cocktailasr1).",
    )
    parser.add_argument(
        "--baseline_language",
        type=str,
        default=None,
        help="Optional language hint for --baseline (e.g. 'en', 'zh', 'Chinese', 'English').",
    )
    parser.add_argument(
        "--baseline_device_map",
        type=str,
        default=None,
        help="Optional HF device_map for large external baselines when NPROC=1 (e.g. 'auto' to shard across 2x20GB GPUs).",
    )
    parser.add_argument(
        "--data_cfg",
        type=str,
        default=None,
        help="Optional data YAML (reads data.eval or data.val when --eval_data is omitted).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Optional incremental checkpoint directory (omit when evaluating a pretrained baseline).",
    )
    parser.add_argument(
        "--eval_data",
        type=str,
        default=None,
        help="Path to JSONL/CSV/TSV/Parquet/Kaldi dir, or HuggingFace dataset repo ID.",
    )
    parser.add_argument(
        "--eval_format",
        type=str,
        default=None,
        help="Explicit dataset format: jsonl | huggingface | kaldi | csv | tsv (auto-detected if omitted).",
    )
    parser.add_argument("--eval_subset", type=str, default=None, help="HF dataset config/subset name.")
    parser.add_argument("--eval_split", type=str, default="test", help="HF dataset split name.")
    parser.add_argument(
        "--field_map",
        nargs="*",
        default=[],
        help="Optional field mappings, e.g. --field_map audio=audio target=sentence",
    )
    parser.add_argument("--audio_root", type=str, default="", help="Optional root for relative audio paths.")
    parser.add_argument("--default_prompt", type=str, default=None, help="Fallback prompt if missing in dataset.")
    parser.add_argument(
        "--metric",
        type=str,
        default=None,
        help="Registered metric name: wer | cer | bleu | acc (defaults to evaluation.metric in config).",
    )
    parser.add_argument(
        "--text_normalizer",
        type=str,
        default=None,
        help=(
            "Text normalizer for metric computation: default | whisper_en | whisper_zh | auto | none "
            "(defaults to evaluation.text_normalizer in config; falls back to 'default' if unspecified)."
        ),
    )
    parser.add_argument("--output_dir", type=str, default="outputs/eval", help="Output folder for results & badcases.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=None,
        help="Optional repetition penalty > 1.0 (e.g. 1.05~1.15); defaults to evaluation.repetition_penalty.",
    )
    parser.add_argument(
        "--no_repeat_ngram_size",
        type=int,
        default=None,
        help="Optional n-gram size to block repetition loops (e.g. 4 or 6); defaults to evaluation.no_repeat_ngram_size.",
    )
    parser.add_argument("--num_badcases", type=int, default=100)
    parser.add_argument(
        "--enable_thinking",
        type=str,
        choices=["true", "false"],
        default=None,
    )
    parser.add_argument("--tb_dir", type=str, default=None, help="Optional TensorBoard dir to log val/ metrics.")
    parser.add_argument("--step", type=int, default=0, help="Global step index for TensorBoard logging.")
    parser.add_argument("--override", nargs="*", default=[])
    return parser.parse_args()


def _parse_field_map(pairs: list[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --field_map entry '{item}'. Expected 'canonical=column'.")
        k, v = item.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def main() -> None:
    args = parse_args()
    # Long CoT generation can leave ranks finishing far apart; give the final all_gather ample headroom.
    init_distributed(backend="auto", timeout_minutes=240)

    try:
        setup_logging()
        configure_cuda_backend(tf32=True, cudnn_benchmark=False)

        if not args.baseline and not args.model_cfg:
            raise ValueError("Provide either --model_cfg (for AudioLLM) or --baseline (for external baseline).")

        cfg = load_config(
            base_cfg=args.base_cfg if Path(args.base_cfg).is_file() else None,
            model_cfg=args.model_cfg,
            data_cfg=args.data_cfg,
            overrides=args.override,
        )
        thinking_override: Optional[bool] = (
            None if args.enable_thinking is None else (args.enable_thinking == "true")
        )

        if args.baseline:
            predictor = build_external_baseline_predictor(
                args.baseline,
                model_id=args.baseline_model_id,
                dtype=args.baseline_dtype,
                cot=args.baseline_cot,
                language=args.baseline_language,
                device_map=args.baseline_device_map,
            )
        else:
            predictor = AudioLLMPredictor.from_checkpoint(
                cfg=cfg,
                ckpt_dir=args.ckpt,
                enable_thinking=thinking_override,
            )

        fallback_prompt = args.default_prompt or cfg.get("prompt", {}).get(
            "default_user_prompt", "Transcribe the audio accurately."
        )
        field_map = _parse_field_map(args.field_map)

        ds_spec_metric: Optional[str] = None
        ds_spec_normalizer: Optional[str] = None
        if args.eval_data is not None:
            ds_spec = infer_dataset_spec(
                args.eval_data,
                dataset_format=args.eval_format,
                subset=args.eval_subset,
                split=args.eval_split,
                audio_root=args.audio_root,
                default_prompt=fallback_prompt,
                field_map=field_map or None,
            )
        else:
            data_section = cfg.get("data", {})
            raw_ds_spec = data_section.get("eval") or data_section.get("val")
            if raw_ds_spec is None:
                raise ValueError(
                    "Provide --eval_data or pass --data_cfg containing a data.eval / data.val section."
                )
            ds_spec = dict(raw_ds_spec)
            ds_spec_metric = ds_spec.pop("metric", None)
            ds_spec_normalizer = ds_spec.pop("text_normalizer", None)

        eval_cfg = cfg.get("evaluation", {})
        metric_name = str(args.metric or ds_spec_metric or eval_cfg.get("metric", "wer"))
        text_normalizer = str(
            args.text_normalizer
            or ds_spec_normalizer
            or eval_cfg.get("text_normalizer", "default")
        )

        if args.baseline and str(ds_spec.get("name", "")).lower() in {
            "ts_asr",
            "cocktail_ts_asr",
            "ts_asr_offline",
        }:
            ds_spec.setdefault("skip_feature_extraction", True)

        dataset = build_dataset(
            ds_spec,
            processor=predictor.processor,
            is_training=False,
            default_prompt=fallback_prompt,
        )

        repetition_penalty = float(
            args.repetition_penalty
            if args.repetition_penalty is not None
            else eval_cfg.get("repetition_penalty", 1.0)
        )
        no_repeat_ngram_size = int(
            args.no_repeat_ngram_size
            if args.no_repeat_ngram_size is not None
            else eval_cfg.get("no_repeat_ngram_size", 0)
        )
        generation_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "num_beams": args.num_beams,
            "do_sample": args.do_sample,
            "repetition_penalty": repetition_penalty,
        }
        if no_repeat_ngram_size > 0:
            generation_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

        tb_logger = TensorBoardLogger(log_dir=args.tb_dir) if args.tb_dir else None
        evaluator = DistributedEvaluator(
            predictor=predictor,
            dataset=dataset,
            metric_name=metric_name,
            text_normalizer=text_normalizer,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            generation_kwargs=generation_kwargs,
            num_badcases=args.num_badcases,
            tb_logger=tb_logger,
            global_step=args.step,
        )

        summary = evaluator.evaluate()
        if tb_logger is not None:
            tb_logger.close()

        if is_main_process():
            print("=" * 72)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            print("=" * 72)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
