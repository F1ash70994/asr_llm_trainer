#!/usr/bin/env python3
"""Main training entrypoint launched directly (1 GPU) or via torchrun (1~N GPUs).

Example:
    torchrun --nproc_per_node=8 scripts/train.py \\
      --model_cfg configs/model/conformer_qwen3_1.7b.yaml \\
      --data_cfg configs/data/asr_librispeech.yaml \\
      --train_cfg configs/train/stage1_align.yaml \\
      --parallel_cfg configs/parallel/ddp.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.paths import configure_isolated_cache_env, get_root_dir

if get_root_dir().is_dir():
    configure_isolated_cache_env(create_dirs=False)

from torch.utils.data import DataLoader

from src.core.config import load_config
from src.core.dist_utils import (
    cleanup_distributed,
    configure_cuda_backend,
    get_device,
    get_world_size,
    init_distributed,
    is_main_process,
    set_seed,
)
from src.core.logger import TensorBoardLogger, setup_logging
from src.data import (
    AudioLLMCollator,
    AudioProcessor,
    build_dataloader,
    build_dataset,
    compute_total_optimizer_steps,
)
from src.inference.prompt_builder import PromptBuilder
from src.models.audio_llm import AudioLLM
from src.trainer.checkpoint import CheckpointManager
from src.trainer.engine import TrainerEngine
from src.trainer.parallel_wrapper import ParallelEngine

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an Audio-LLM (Encoder + Adaptor + LLM).")
    parser.add_argument(
        "--base_cfg",
        type=str,
        default="configs/base.yaml",
        help="Global base YAML config.",
    )
    parser.add_argument("--model_cfg", type=str, required=True, help="Model architecture YAML.")
    parser.add_argument("--data_cfg", type=str, required=True, help="Dataset and sampler YAML.")
    parser.add_argument("--train_cfg", type=str, required=True, help="Training stage & freeze YAML.")
    parser.add_argument(
        "--parallel_cfg",
        type=str,
        default="configs/parallel/ddp.yaml",
        help="Parallel backend YAML (ddp / deepspeed_zero2 / fsdp).",
    )
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help="Optional incremental checkpoint directory to initialize weights from (e.g. Stage 1 -> Stage 2).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint directory to resume full training state.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Dot-notation config overrides, e.g. train.lr_adaptor=1e-4 freeze.encoder_unfreeze_last_n=4",
    )
    return parser.parse_args()


def _val_split_available(val_cfg: dict) -> bool:
    ds_name = str(val_cfg.get("name", "jsonl")).lower()
    if ds_name in {"huggingface", "hf", "mixture", "mix"}:
        return True
    candidate = val_cfg.get("manifest_path") or val_cfg.get("data_dir") or val_cfg.get("shards")
    if isinstance(candidate, list):
        return len(candidate) > 0
    return bool(candidate and Path(str(candidate)).exists())


def main() -> None:
    args = parse_args()

    cli_overrides = list(args.override or [])
    if args.init_from:
        cli_overrides.append(f"train.init_from_checkpoint={args.init_from}")
    if args.resume:
        cli_overrides.append(f"train.resume_from_checkpoint={args.resume}")

    cfg = load_config(
        base_cfg=args.base_cfg if Path(args.base_cfg).is_file() else None,
        model_cfg=args.model_cfg,
        data_cfg=args.data_cfg,
        train_cfg=args.train_cfg,
        parallel_cfg=args.parallel_cfg,
        overrides=cli_overrides,
    )

    dist_backend = cfg.get("parallel", {}).get("dist_backend", "auto")
    timeout_min = int(cfg.get("system", {}).get("dist_timeout_minutes", 30))
    init_distributed(backend=dist_backend, timeout_minutes=timeout_min)

    try:
        output_dir = Path(cfg.get("train", {}).get("output_dir", "checkpoints/default_run"))
        setup_logging(log_file=output_dir / "train.log")
        set_seed(int(cfg.get("seed", 42)), rank_offset=True)
        configure_cuda_backend(
            tf32=bool(cfg.get("system", {}).get("tf32", True)),
            cudnn_benchmark=bool(cfg.get("system", {}).get("cudnn_benchmark", False)),
            disable_cudnn_sdp=bool(cfg.get("system", {}).get("disable_cudnn_sdp", False)),
            memory_fraction=float(cfg.get("system", {}).get("cuda_memory_fraction", 0.90)),
        )

        if is_main_process():
            output_dir.mkdir(parents=True, exist_ok=True)
            cfg.save_yaml(output_dir / "resolved_config.yaml")
            logger.info(
                "Initialized training on %d process(es) | device=%s | backend=%s",
                get_world_size(),
                get_device(),
                cfg.get("parallel", {}).get("backend", "ddp"),
            )

        model = AudioLLM.from_config(cfg)

        processor = AudioProcessor.from_config(cfg.get("audio", {}))
        prompt_cfg = cfg.get("prompt", {})
        llm_cfg = cfg.get("model", {}).get("llm", {})
        prompt_builder = PromptBuilder(
            tokenizer=model.llm.tokenizer,
            template_type=str(prompt_cfg.get("template_type", "qwen3")),
            system_prompt=prompt_cfg.get("system_prompt"),
            audio_placeholder=str(prompt_cfg.get("audio_placeholder", "<audio>")),
            enable_thinking=bool(
                prompt_cfg.get("enable_thinking", llm_cfg.get("enable_thinking", False))
            ),
            default_audio_position=str(prompt_cfg.get("default_audio_position", "prefix")),
        )
        data_cfg = cfg.get("data", {})
        raw_max_text_len = data_cfg.get("max_text_length", prompt_cfg.get("max_text_length"))
        collator = AudioLLMCollator(
            prompt_builder=prompt_builder,
            pad_token_id=model.llm.pad_token_id,
            mode="train",
            max_text_length=int(raw_max_text_len) if raw_max_text_len else None,
        )

        default_user_prompt = prompt_cfg.get("default_user_prompt")
        train_ds = build_dataset(
            data_cfg["train"],
            processor=processor,
            is_training=True,
            default_prompt=default_user_prompt,
        )
        train_loader, num_train_batches = build_dataloader(
            train_ds,
            cfg=cfg,
            collator=collator,
            is_training=True,
        )

        val_loader: Optional[DataLoader] = None
        if data_cfg.get("val") is not None:
            if _val_split_available(data_cfg["val"]):
                val_ds = build_dataset(
                    data_cfg["val"],
                    processor=processor,
                    is_training=False,
                    default_prompt=default_user_prompt,
                )
                val_loader, _ = build_dataloader(
                    val_ds,
                    cfg=cfg,
                    collator=collator,
                    is_training=False,
                )
            else:
                logger.warning("Validation dataset path not found; skipping validation.")

        total_steps = compute_total_optimizer_steps(
            num_train_batches,
            max_epochs=int(cfg.train.get("max_epochs", 3)),
            grad_accum_steps=int(cfg.train.get("grad_accum_steps", 1)),
            max_steps=int(cfg.train.get("max_steps", -1)),
        )

        parallel_engine = ParallelEngine(model, cfg, total_steps=total_steps)
        tb_logger = TensorBoardLogger(log_dir=cfg.get("logging", {}).get("tensorboard_dir"))
        ckpt_manager = CheckpointManager(
            output_dir=output_dir,
            save_total_limit=int(cfg.train.get("save_total_limit", 3)),
            save_optimizer_state=bool(cfg.train.get("save_optimizer_state", True)),
            save_dtype=cfg.train.get("save_dtype"),
        )

        trainer = TrainerEngine(
            parallel_engine=parallel_engine,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            tb_logger=tb_logger,
            ckpt_manager=ckpt_manager,
        )
        trainer.train()
    except BaseException as exc:
        logger.exception("Training aborted with %s: %s", type(exc).__name__, exc)
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:
                pass
        raise
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
