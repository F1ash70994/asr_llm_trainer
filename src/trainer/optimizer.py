"""Differential-LR optimizer builder (encoder / adaptor / llm) and LR schedulers."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Mapping, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

logger = logging.getLogger(__name__)

_NO_DECAY_KEYWORDS = ("bias", "norm", "layernorm", "layer_norm", "rmsnorm", "batch_norm", "bn")


def _classify_module(param_name: str) -> str:
    clean = param_name
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while clean.startswith(prefix):
            clean = clean[len(prefix) :]
    if clean.startswith("encoder."):
        return "encoder"
    if clean.startswith("adaptor."):
        return "adaptor"
    if clean.startswith("llm."):
        return "llm"
    return "other"


def _is_no_decay(param_name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    lower = param_name.lower()
    return any(kw in lower for kw in _NO_DECAY_KEYWORDS)


def build_optimizer(
    model: nn.Module,
    train_cfg: Mapping[str, Any],
    *,
    allow_fused: bool = True,
) -> Optimizer:
    """Build AdamW strictly over trainable parameters with per-module differential learning rates."""
    base_lr = float(train_cfg.get("lr", 1e-4))
    module_lrs = {
        "encoder": float(train_cfg["lr_encoder"]) if train_cfg.get("lr_encoder") is not None else base_lr,
        "adaptor": float(train_cfg["lr_adaptor"]) if train_cfg.get("lr_adaptor") is not None else base_lr,
        "llm": float(train_cfg["lr_llm"]) if train_cfg.get("lr_llm") is not None else base_lr,
        "other": base_lr,
    }
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    betas_raw = train_cfg.get("betas", [0.9, 0.999])
    betas: Tuple[float, float] = (float(betas_raw[0]), float(betas_raw[1]))
    eps = float(train_cfg.get("eps", 1e-8))

    buckets: Dict[Tuple[str, bool], List[torch.nn.Parameter]] = {}
    all_cuda = True
    total_trainable_tensors = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        total_trainable_tensors += 1
        if not param.is_cuda:
            all_cuda = False
        mod = _classify_module(name)
        no_decay = _is_no_decay(name, param)
        buckets.setdefault((mod, no_decay), []).append(param)

    if total_trainable_tensors == 0:
        raise ValueError(
            "Model has 0 trainable parameters (`requires_grad=True`). "
            "Check your `freeze` configuration before starting training."
        )

    param_groups: List[Dict[str, Any]] = []
    for (mod, no_decay), params in sorted(buckets.items()):
        param_groups.append(
            {
                "params": params,
                "lr": module_lrs[mod],
                "weight_decay": 0.0 if no_decay else weight_decay,
                "module_name": mod,
            }
        )

    use_fused = bool(allow_fused and all_cuda and torch.cuda.is_available())
    try:
        optimizer = AdamW(param_groups, betas=betas, eps=eps, fused=use_fused)
    except (TypeError, RuntimeError):
        optimizer = AdamW(param_groups, betas=betas, eps=eps)

    lr_summary = {
        g["module_name"]: g["lr"] for g in param_groups
    }
    logger.info(
        "Built AdamW optimizer (fused=%s) across %d trainable tensors with module LRs: %s",
        use_fused,
        total_trainable_tensors,
        lr_summary,
    )
    return optimizer


def build_scheduler(
    optimizer: Optimizer,
    train_cfg: Mapping[str, Any],
    total_steps: int,
) -> LRScheduler:
    """Build warmup + cosine / linear / constant learning rate scheduler."""
    total_steps = max(1, int(total_steps))
    sched_type = str(train_cfg.get("scheduler", "cosine")).lower()
    warmup_steps = int(train_cfg.get("warmup_steps", 0))
    if warmup_steps <= 0:
        warmup_ratio = float(train_cfg.get("warmup_ratio", 0.03))
        warmup_steps = int(round(total_steps * warmup_ratio))
    warmup_steps = min(max(0, warmup_steps), max(total_steps - 1, 0))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))

        if sched_type == "constant_with_warmup":
            return 1.0

        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)

        if sched_type == "linear":
            return max(min_lr_ratio, 1.0 - (1.0 - min_lr_ratio) * progress)

        if sched_type == "cosine":
            cosine_val = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_val

        raise ValueError(
            f"Unsupported scheduler '{sched_type}'. Expected 'cosine', 'linear', or 'constant_with_warmup'."
        )

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def get_module_learning_rates(optimizer: Optimizer) -> Dict[str, float]:
    """Extract current learning rate per module (``adaptor``, ``llm``, ``encoder``) for TensorBoard."""
    lrs: Dict[str, float] = {}
    for group in optimizer.param_groups:
        mod = str(group.get("module_name", "main"))
        lrs[mod] = float(group["lr"])
    return lrs
