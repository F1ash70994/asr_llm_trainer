"""Distributed MetricTracker and Rank-0 TensorBoardLogger with zero-comm micro-step accumulation."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from src.core.dist_utils import (
    all_reduce_tensor,
    get_device,
    get_rank,
    get_world_size,
    is_main_process,
)

logger = logging.getLogger(__name__)


def setup_logging(
    rank: Optional[int] = None,
    level: int = logging.INFO,
    log_file: Optional[Union[str, Path]] = None,
) -> None:
    """Configure structured root logging with rank prefix (INFO on rank 0, WARNING elsewhere)."""
    cur_rank = get_rank() if rank is None else rank
    effective_level = level if cur_rank == 0 else logging.WARNING

    fmt = f"[%(asctime)s][Rank {cur_rank}][%(levelname)s][%(name)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None and cur_rank == 0:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=effective_level,
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )


class MetricTracker:
    """Two-tier distributed metric accumulator.

    During gradient accumulation micro-steps, each rank accumulates detached scalar statistics
    purely locally with zero inter-GPU communication. At logging boundaries
    (``global_step % log_interval == 0``), a single batched all-reduce computes the exact
    global loss, throughput, and memory statistics.
    """

    def __init__(self, ema_decay: float = 0.95) -> None:
        self.ema_decay = float(ema_decay)
        self._ema_loss: Optional[float] = None
        self.reset_window()

    def reset_window(self) -> None:
        self._loss_sum: float = 0.0
        self._loss_weight_sum: float = 0.0
        self._tokens_sum: float = 0.0
        self._audio_seconds_sum: float = 0.0
        self._samples_sum: float = 0.0
        self._micro_steps: int = 0
        self._window_start_time: float = time.perf_counter()

    def update(
        self,
        loss: Union[float, torch.Tensor],
        *,
        num_tokens: int = 0,
        audio_seconds: float = 0.0,
        num_samples: int = 0,
        weight: float = 1.0,
    ) -> None:
        """Record one local micro-step with zero distributed communication."""
        if isinstance(loss, torch.Tensor):
            loss_val = float(loss.detach().item())
        else:
            loss_val = float(loss)

        w = float(weight)
        self._loss_sum += loss_val * w
        self._loss_weight_sum += w
        self._tokens_sum += float(num_tokens)
        self._audio_seconds_sum += float(audio_seconds)
        self._samples_sum += float(num_samples)
        self._micro_steps += 1

    def sync_and_compute(
        self,
        device: Optional[torch.device] = None,
        *,
        reset: bool = True,
    ) -> Dict[str, float]:
        """Perform a single batched all-reduce across ranks and compute standardized metrics."""
        elapsed = max(time.perf_counter() - self._window_start_time, 1e-6)
        target_device = device or get_device()

        # Pack [loss_sum, loss_weight_sum, tokens_sum, audio_seconds_sum, samples_sum]
        # into ONE tiny tensor so distributed sync incurs only a single collective call.
        stats = torch.tensor(
            [
                self._loss_sum,
                self._loss_weight_sum,
                self._tokens_sum,
                self._audio_seconds_sum,
                self._samples_sum,
            ],
            dtype=torch.float64,
            device=target_device,
        )
        all_reduce_tensor(stats, op="sum")

        total_loss_sum = float(stats[0].item())
        total_weight = max(float(stats[1].item()), 1e-12)
        total_tokens = float(stats[2].item())
        total_audio_sec = float(stats[3].item())
        total_samples = float(stats[4].item())

        global_loss = total_loss_sum / total_weight
        if self._ema_loss is None:
            self._ema_loss = global_loss
        else:
            self._ema_loss = self.ema_decay * self._ema_loss + (1.0 - self.ema_decay) * global_loss

        gpu_mem_gb = 0.0
        gpu_reserved_gb = 0.0
        if torch.cuda.is_available():
            gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024.0**3)
            gpu_reserved_gb = torch.cuda.memory_reserved() / (1024.0**3)
            torch.cuda.reset_peak_memory_stats()
            if get_world_size() > 1:
                mem_stats = torch.tensor(
                    [gpu_mem_gb, gpu_reserved_gb],
                    dtype=torch.float64,
                    device=target_device,
                )
                all_reduce_tensor(mem_stats, op="max")
                gpu_mem_gb = float(mem_stats[0].item())
                gpu_reserved_gb = float(mem_stats[1].item())

        metrics = {
            "loss_step": global_loss,
            "loss_ema": self._ema_loss,
            "audio_hours_per_sec": (total_audio_sec / 3600.0) / elapsed,
            "tokens_per_sec": total_tokens / elapsed,
            "samples_per_sec": total_samples / elapsed,
            "gpu_mem_gb": gpu_mem_gb,
            "gpu_reserved_gb": gpu_reserved_gb,
            "world_size": float(get_world_size()),
        }

        if reset:
            self.reset_window()
        return metrics


class TensorBoardLogger:
    """Rank-0-only TensorBoard writer with standardized Audio-LLM metric tags.

    Non-zero ranks act as zero-overhead no-ops to prevent concurrent write corruption.
    """

    def __init__(
        self,
        log_dir: Optional[Union[str, Path]] = None,
        enabled: bool = True,
    ) -> None:
        self._writer: Any = None
        self._enabled = bool(enabled and log_dir is not None and is_main_process())

        if self._enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter

                target_dir = Path(log_dir)  # type: ignore[arg-type]
                target_dir.mkdir(parents=True, exist_ok=True)
                self._writer = SummaryWriter(log_dir=str(target_dir))
                logger.info("TensorBoard logging initialized at: %s", target_dir)
            except ImportError:
                logger.warning(
                    "tensorboard is not installed; TensorBoardLogger will run as a no-op."
                )
                self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled and self._writer is not None

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.enabled:
            self._writer.add_scalar(tag, float(value), step)

    def log_scalars(self, prefix: str, values: Mapping[str, float], step: int) -> None:
        if not self.enabled:
            return
        for key, val in values.items():
            tag = f"{prefix}/{key}" if prefix and "/" not in key else key
            self._writer.add_scalar(tag, float(val), step)

    def log_train_step(
        self,
        step: int,
        *,
        loss_step: float,
        loss_ema: float,
        grad_norm: Optional[float] = None,
        lrs: Optional[Mapping[str, float]] = None,
        perf: Optional[Mapping[str, float]] = None,
    ) -> None:
        """Write standardized training & performance tags defined in Section 4.5."""
        if not self.enabled:
            return
        self._writer.add_scalar("train/loss_step", float(loss_step), step)
        self._writer.add_scalar("train/loss_ema", float(loss_ema), step)
        if grad_norm is not None:
            self._writer.add_scalar("train/grad_norm", float(grad_norm), step)
        if lrs:
            for module_name, lr_val in lrs.items():
                self._writer.add_scalar(f"train/lr_{module_name}", float(lr_val), step)
        if perf:
            for key in ("audio_hours_per_sec", "tokens_per_sec", "gpu_mem_gb", "gpu_reserved_gb"):
                if key in perf:
                    self._writer.add_scalar(f"perf/{key}", float(perf[key]), step)

    def log_val_metrics(self, step: int, metrics: Mapping[str, float]) -> None:
        """Write standardized validation/evaluation tags under ``val/``."""
        if not self.enabled:
            return
        for key, val in metrics.items():
            tag = key if key.startswith("val/") else f"val/{key}"
            self._writer.add_scalar(tag, float(val), step)

    def log_text(self, tag: str, text: str, step: int) -> None:
        if self.enabled:
            self._writer.add_text(tag, text, step)

    def flush(self) -> None:
        if self.enabled:
            self._writer.flush()

    def close(self) -> None:
        if self.enabled:
            self._writer.flush()
            self._writer.close()
            self._writer = None
            self._enabled = False
