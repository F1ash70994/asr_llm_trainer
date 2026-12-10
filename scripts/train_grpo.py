#!/usr/bin/env python3
"""Stage-4b GRPO Reinforcement Learning entrypoint for Target-Speaker ASR AudioLLM.

Example:
    python scripts/train_grpo.py \\
      --model_cfg configs/model/whisper_qwen3_8b_ts.yaml \\
      --data_cfg configs/data/ts_stage4_pilot.yaml \\
      --train_cfg configs/train/ts_stage4_grpo.yaml \\
      --init_from checkpoints/ts_stage4_sft/best
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader

from src.core.config import load_config
from src.core.dist_utils import configure_cuda_backend, get_device, set_seed
from src.core.logger import TensorBoardLogger, setup_logging
from src.data import AudioProcessor, build_dataset
from src.data.datasets.base import AudioSample
from src.inference.prompt_builder import PromptBuilder
from src.models.audio_llm import AudioLLM
from src.trainer.grpo_engine import GRPOTrainerEngine


def _identity_collate(samples: List[AudioSample]) -> List[AudioSample]:
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-4 GRPO RL fine-tuning for TS-ASR AudioLLM.")
    parser.add_argument("--base_cfg", type=str, default="configs/base.yaml")
    parser.add_argument("--model_cfg", type=str, required=True)
    parser.add_argument("--data_cfg", type=str, required=True)
    parser.add_argument("--train_cfg", type=str, required=True)
    parser.add_argument("--init_from", type=str, default=None, help="Checkpoint dir from Stage 3/4a.")
    parser.add_argument("--override", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = list(args.override or [])
    if args.init_from:
        overrides.append(f"train.init_from_checkpoint={args.init_from}")

    cfg = load_config(
        base_cfg=args.base_cfg if Path(args.base_cfg).is_file() else None,
        model_cfg=args.model_cfg,
        data_cfg=args.data_cfg,
        train_cfg=args.train_cfg,
        overrides=overrides,
    )

    output_dir = Path(cfg.get("train", {}).get("output_dir", "checkpoints/ts_stage4_grpo"))
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=output_dir / "train_grpo.log")
    set_seed(int(cfg.get("seed", 42)))
    configure_cuda_backend(tf32=True, cudnn_benchmark=False)
    cfg.save_yaml(output_dir / "resolved_config.yaml")

    model = AudioLLM.from_config(cfg)
    processor = AudioProcessor.from_config(cfg.get("audio", {}))
    prompt_cfg = cfg.get("prompt", {})
    llm_cfg = cfg.get("model", {}).get("llm", {})
    prompt_builder = PromptBuilder(
        tokenizer=model.llm.tokenizer,
        template_type=str(prompt_cfg.get("template_type", "qwen3")),
        system_prompt=prompt_cfg.get("system_prompt"),
        audio_placeholder=str(prompt_cfg.get("audio_placeholder", "<audio>")),
        enable_thinking=bool(prompt_cfg.get("enable_thinking", llm_cfg.get("enable_thinking", False))),
        default_audio_position=str(prompt_cfg.get("default_audio_position", "prefix")),
    )

    train_ds = build_dataset(
        cfg["data"]["train"],
        processor=processor,
        is_training=True,
        default_prompt=prompt_cfg.get("default_user_prompt"),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=int(cfg.get("dataloader", {}).get("num_workers", 2)),
        collate_fn=_identity_collate,
    )

    tb_logger = TensorBoardLogger(log_dir=cfg.get("logging", {}).get("tensorboard_dir"))
    engine = GRPOTrainerEngine(
        model=model,
        prompt_builder=prompt_builder,
        train_loader=train_loader,
        cfg=cfg,
        device=get_device(),
        tb_logger=tb_logger,
    )
    engine.train()


if __name__ == "__main__":
    main()
