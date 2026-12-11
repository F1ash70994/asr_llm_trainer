"""Core Audio-LLM training engine with gradient accumulation, mixed precision, validation, and TB logging."""

from __future__ import annotations

import itertools
import logging
import math
from typing import Any, Dict, Mapping, Optional

import torch
from torch.utils.data import DataLoader

from src.core.dist_utils import all_reduce_tensor, get_world_size, is_main_process
from src.core.logger import MetricTracker, TensorBoardLogger
from src.trainer.checkpoint import CheckpointManager, load_incremental_weights
from src.trainer.memory_guard import maybe_empty_cuda_cache, split_batch_by_token_budget
from src.trainer.parallel_wrapper import ParallelEngine

logger = logging.getLogger(__name__)


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=(device.type == "cuda"))
        else:
            moved[k] = v
    return moved


class TrainerEngine:
    """High-throughput training loop coordinating ParallelEngine, MetricTracker, TensorBoard, and Checkpoints."""

    def __init__(
        self,
        *,
        parallel_engine: ParallelEngine,
        train_loader: DataLoader,
        cfg: Mapping[str, Any],
        val_loader: Optional[DataLoader] = None,
        tb_logger: Optional[TensorBoardLogger] = None,
        ckpt_manager: Optional[CheckpointManager] = None,
    ) -> None:
        self.parallel = parallel_engine
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.train_cfg = cfg.get("train", {})
        self.log_cfg = cfg.get("logging", {})

        self.max_epochs = int(self.train_cfg.get("max_epochs", 3))
        self.max_steps = int(self.train_cfg.get("max_steps", -1))
        self.grad_accum_steps = max(1, int(self.train_cfg.get("grad_accum_steps", 1)))
        self.max_grad_norm = float(self.train_cfg.get("max_grad_norm", 1.0))
        self.log_interval = max(1, int(self.log_cfg.get("log_interval", 10)))
        self.eval_interval_steps = int(self.train_cfg.get("eval_interval_steps", 500))
        self.save_interval_steps = int(self.train_cfg.get("save_interval_steps", 1000))
        raw_max_tok = self.train_cfg.get("max_tokens_per_micro_batch")
        self.max_tokens_per_micro_batch: Optional[int] = (
            int(raw_max_tok) if raw_max_tok is not None and int(raw_max_tok) > 0 else None
        )
        self._audio_downsample_factor = self._infer_audio_downsample_factor()
        self._split_log_count: int = 0

        self.tb_logger = tb_logger or TensorBoardLogger(
            log_dir=self.log_cfg.get("tensorboard_dir"),
            enabled=self.log_cfg.get("tensorboard_dir") is not None,
        )
        self.ckpt_manager = ckpt_manager or CheckpointManager(
            output_dir=self.train_cfg.get("output_dir", "checkpoints/default_run"),
            save_total_limit=int(self.train_cfg.get("save_total_limit", 3)),
            save_optimizer_state=bool(self.train_cfg.get("save_optimizer_state", True)),
            save_dtype=self.train_cfg.get("save_dtype"),
        )
        self.metric_tracker = MetricTracker(ema_decay=float(self.log_cfg.get("ema_decay", 0.95)))

        self.global_step: int = 0
        self.start_epoch: int = 0
        self.best_val_loss: Optional[float] = None
        self._resume_skip_batches: int = 0

        # Optional full crash resume takes precedence over Stage-N -> Stage-(N+1) weight transfer
        resume_ckpt = self.train_cfg.get("resume_from_checkpoint")
        init_ckpt = self.train_cfg.get("init_from_checkpoint")
        if resume_ckpt:
            load_incremental_weights(self.parallel.raw_model, resume_ckpt)
            restored = CheckpointManager.load_trainer_state(resume_ckpt, self.parallel)
            self.global_step = int(restored.get("global_step", 0))
            self.start_epoch = int(restored.get("epoch", 0))
            self.best_val_loss = restored.get("best_val_loss")
            saved_batches = restored.get("batches_in_epoch")
            if saved_batches is not None:
                self._resume_skip_batches = max(0, int(saved_batches))
            elif self.global_step > 0:
                # Backward-compatible inference for checkpoints saved before batches_in_epoch existed
                try:
                    batches_per_epoch = len(self.train_loader)
                except TypeError:
                    batches_per_epoch = 0
                if batches_per_epoch > 0:
                    steps_per_epoch = max(1, math.ceil(batches_per_epoch / self.grad_accum_steps))
                    steps_done = max(0, self.global_step - self.start_epoch * steps_per_epoch)
                    self._resume_skip_batches = min(
                        batches_per_epoch, steps_done * self.grad_accum_steps
                    )
        elif init_ckpt:
            load_incremental_weights(self.parallel.raw_model, init_ckpt)

        if bool(self.train_cfg.get("torch_compile", False)) and not self.parallel.is_deepspeed:
            try:
                self.parallel.model = torch.compile(self.parallel.model, dynamic=True)
                logger.info("Enabled torch.compile(dynamic=True).")
            except Exception as exc:
                logger.warning("torch.compile failed (%s); continuing in eager mode.", exc)

    def _infer_audio_downsample_factor(self) -> int:
        """Infer total input-step-to-LLM-token downsampling ratio from encoder + adaptor."""
        raw = self.parallel.raw_model
        enc_rate = float(getattr(raw.encoder, "frame_rate", 50.0) or 50.0)
        input_type = str(getattr(raw.encoder, "input_type", "whisper_mel")).lower()
        input_rate = 16000.0 if input_type == "waveform" else 100.0
        adaptor_ds = int(getattr(raw.adaptor, "downsample_rate", 4) or 4)
        return max(1, int(round((input_rate / max(enc_rate, 1.0)) * adaptor_ds)))

    def _set_epoch(self, epoch: int) -> None:
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)
        sampler = getattr(self.train_loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        dataset = getattr(self.train_loader, "dataset", None)
        if dataset is not None and hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)

    @torch.no_grad()
    def validate(self) -> Optional[float]:
        """Compute exact global token-weighted validation loss across all ranks."""
        if self.val_loader is None:
            return None

        self.parallel.model.eval()
        loss_weighted_sum = 0.0
        total_loss_tokens = 0.0

        for raw_batch in self.val_loader:
            batch = _move_batch_to_device(raw_batch, self.parallel.device)
            with self.parallel.autocast_context():
                outputs = self.parallel.model(
                    audio_inputs=batch["audio_inputs"],
                    audio_lens=batch["audio_lens"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    audio_segment_ids=batch.get("audio_segment_ids"),
                )
            if outputs.loss is not None and torch.isfinite(outputs.loss):
                n_tok = max(outputs.num_loss_tokens, 1)
                loss_weighted_sum += float(outputs.loss.detach().item()) * n_tok
                total_loss_tokens += float(n_tok)
            del outputs, batch

        stats = torch.tensor(
            [loss_weighted_sum, total_loss_tokens],
            dtype=torch.float64,
            device=self.parallel.device,
        )
        all_reduce_tensor(stats, op="sum")
        val_loss = float(stats[0].item()) / max(float(stats[1].item()), 1.0)

        self.tb_logger.log_val_metrics(self.global_step, {"loss": val_loss})
        if is_main_process():
            logger.info("[Validation][Step %d] val/loss = %.4f", self.global_step, val_loss)

        # Restore train() respecting AudioLLM's frozen-submodule eval lock
        self.parallel.model.train()
        return val_loss

    def train(self) -> Dict[str, Any]:
        """Execute the full training schedule and return final training summary."""
        if is_main_process():
            logger.info("\n%s", self.parallel.raw_model.format_param_summary())
            logger.info(
                "Starting training: max_epochs=%d, max_steps=%d, grad_accum=%d, log_interval=%d",
                self.max_epochs,
                self.max_steps,
                self.grad_accum_steps,
                self.log_interval,
            )

        self.parallel.model.train()
        self.parallel.zero_grad()
        self.metric_tracker.reset_window()

        micro_step = 0
        stop_training = False
        last_metrics: Dict[str, float] = {}

        try:
            for epoch in range(self.start_epoch, self.max_epochs):
                if self.max_steps > 0 and self.global_step >= self.max_steps:
                    break
                self._set_epoch(epoch)
                skip_this_epoch = 0
                loader_iter: Any = self.train_loader
                if epoch == self.start_epoch and self._resume_skip_batches > 0:
                    skip_this_epoch = self._resume_skip_batches
                    self._resume_skip_batches = 0
                    batch_sampler = getattr(self.train_loader, "batch_sampler", None)
                    if batch_sampler is not None and hasattr(batch_sampler, "set_skip_batches"):
                        batch_sampler.set_skip_batches(skip_this_epoch)
                        if is_main_process():
                            logger.info(
                                "Resuming Epoch %d from global_step=%d: skipped %d batches at index level.",
                                epoch + 1,
                                self.global_step,
                                skip_this_epoch,
                            )
                    else:
                        loader_iter = itertools.islice(self.train_loader, skip_this_epoch, None)
                        if is_main_process():
                            logger.info(
                                "Resuming Epoch %d from global_step=%d: fast-forwarding %d batches.",
                                epoch + 1,
                                self.global_step,
                                skip_this_epoch,
                            )

                if is_main_process():
                    logger.info("========== Epoch %d / %d ==========", epoch + 1, self.max_epochs)

                batches_in_epoch = skip_this_epoch
                accum_has_nonfinite = False
                for raw_batch in loader_iter:
                    batches_in_epoch += 1
                    micro_step += 1
                    is_accum_boundary = (micro_step % self.grad_accum_steps) == 0

                    batch = _move_batch_to_device(raw_batch, self.parallel.device)
                    sub_batches = split_batch_by_token_budget(
                        batch,
                        max_tokens_per_micro_batch=self.max_tokens_per_micro_batch,
                        audio_downsample_factor=self._audio_downsample_factor,
                    )
                    if len(sub_batches) > 1 and self._split_log_count < 20:
                        self._split_log_count += 1
                        logger.warning(
                            "Auto-split oversized micro-batch (B=%d -> %d sub-batches) at step=%d "
                            "to stay within max_tokens_per_micro_batch=%s.",
                            int(batch["input_ids"].shape[0]),
                            len(sub_batches),
                            self.global_step,
                            self.max_tokens_per_micro_batch,
                        )

                    local_finite = True
                    all_ranks_finite = True
                    micro_loss_val = 0.0
                    micro_tokens = 0
                    micro_audio_sec = 0.0
                    micro_samples = 0

                    for sub_idx, (sub_batch, loss_weight) in enumerate(sub_batches):
                        is_last_sub = sub_idx == len(sub_batches) - 1
                        # Only sync DDP gradients on the final sub-batch of an accumulation boundary
                        should_sync_now = is_accum_boundary and is_last_sub
                        with self.parallel.sync_context(should_sync=should_sync_now):
                            with self.parallel.autocast_context():
                                outputs = self.parallel.model(
                                    audio_inputs=sub_batch["audio_inputs"],
                                    audio_lens=sub_batch["audio_lens"],
                                    input_ids=sub_batch["input_ids"],
                                    attention_mask=sub_batch["attention_mask"],
                                    labels=sub_batch["labels"],
                                    audio_segment_ids=sub_batch.get("audio_segment_ids"),
                                )
                                loss = outputs.loss

                            sub_finite = (
                                loss is not None
                                and bool(torch.isfinite(loss).all().item())
                            )

                            if not is_last_sub:
                                if sub_finite:
                                    micro_loss_val += float(loss.detach().item()) * loss_weight
                                    if loss_weight > 0.0:
                                        self.parallel.backward(loss * loss_weight)
                                else:
                                    local_finite = False
                                micro_audio_sec += (
                                    float(sub_batch["durations"].sum().item())
                                    if "durations" in sub_batch
                                    else 0.0
                                )
                                micro_tokens += int(
                                    sub_batch["input_ids"].shape[0] * outputs.merged_seq_len
                                )
                                micro_samples += int(sub_batch["input_ids"].shape[0])
                                del outputs, loss
                                continue

                            # Final sub-batch: single collective finite-loss check across all ranks
                            local_finite = local_finite and sub_finite
                            if get_world_size() > 1:
                                finite_flag = torch.tensor(
                                    [1.0 if local_finite else 0.0],
                                    dtype=torch.float32,
                                    device=self.parallel.device,
                                )
                                all_reduce_tensor(finite_flag, op="min")
                                all_ranks_finite = float(finite_flag.item()) > 0.5
                            else:
                                all_ranks_finite = local_finite

                            if not all_ranks_finite:
                                # Release autograd graph immediately so it cannot coexist with the next forward
                                del outputs, loss
                                accum_has_nonfinite = True
                                if not local_finite:
                                    logger.warning(
                                        "Non-finite loss on this rank at micro_step=%d (step=%d); "
                                        "all ranks skipping backward cleanly.",
                                        micro_step,
                                        self.global_step,
                                    )
                                elif is_main_process():
                                    logger.warning(
                                        "Non-finite loss detected on peer rank at micro_step=%d (step=%d); "
                                        "skipping backward cleanly.",
                                        micro_step,
                                        self.global_step,
                                    )
                                if is_accum_boundary:
                                    self.parallel.zero_grad()
                                    accum_has_nonfinite = False
                                break

                            micro_loss_val += float(loss.detach().item()) * loss_weight
                            micro_audio_sec += (
                                float(sub_batch["durations"].sum().item())
                                if "durations" in sub_batch
                                else 0.0
                            )
                            micro_tokens += int(
                                sub_batch["input_ids"].shape[0] * outputs.merged_seq_len
                            )
                            micro_samples += int(sub_batch["input_ids"].shape[0])

                            bw_loss = loss * loss_weight if len(sub_batches) > 1 else loss
                            self.parallel.backward(bw_loss)
                            del outputs, loss, bw_loss

                    del sub_batches, batch

                    if not all_ranks_finite:
                        continue

                    # Local micro-step accumulation (ZERO inter-GPU communication)
                    self.metric_tracker.update(
                        micro_loss_val,
                        num_tokens=micro_tokens,
                        audio_seconds=micro_audio_sec,
                        num_samples=micro_samples,
                    )

                    if not is_accum_boundary:
                        continue

                    if accum_has_nonfinite:
                        if is_main_process():
                            logger.warning(
                                "Skipping optimizer step at global_step=%d due to non-finite micro-step.",
                                self.global_step,
                            )
                        self.parallel.zero_grad()
                        accum_has_nonfinite = False
                        continue

                    grad_norm = self.parallel.clip_and_step(self.max_grad_norm)
                    self.global_step += 1

                    # Global metric sync & TensorBoard logging ONLY on log_interval boundaries
                    if self.global_step % self.log_interval == 0:
                        last_metrics = self.metric_tracker.sync_and_compute(
                            device=self.parallel.device, reset=True
                        )
                        lrs = self.parallel.get_learning_rates()
                        self.tb_logger.log_train_step(
                            self.global_step,
                            loss_step=last_metrics["loss_step"],
                            loss_ema=last_metrics["loss_ema"],
                            grad_norm=grad_norm,
                            lrs=lrs,
                            perf=last_metrics,
                        )
                        if is_main_process():
                            lr_str = ", ".join(f"{k}={v:.2e}" for k, v in sorted(lrs.items()))
                            logger.info(
                                "Step %6d | loss=%.4f (ema=%.4f) | gnorm=%.3f | %s | "
                                "tok/s=%.0f | aud_h/s=%.4f | mem=%.2fGB res=%.2fGB",
                                self.global_step,
                                last_metrics["loss_step"],
                                last_metrics["loss_ema"],
                                grad_norm,
                                lr_str,
                                last_metrics["tokens_per_sec"],
                                last_metrics["audio_hours_per_sec"],
                                last_metrics["gpu_mem_gb"],
                                last_metrics.get("gpu_reserved_gb", 0.0),
                            )

                        # Release idle cached segments back to CUDA driver per rank after outlier peaks
                        maybe_empty_cuda_cache(reserved_threshold_gb=110.0, idle_gap_gb=20.0)

                    # Periodic validation
                    val_loss: Optional[float] = None
                    is_best = False
                    if (
                        self.val_loader is not None
                        and self.eval_interval_steps > 0
                        and self.global_step % self.eval_interval_steps == 0
                    ):
                        val_loss = self.validate()
                        if val_loss is not None and (
                            self.best_val_loss is None or val_loss < self.best_val_loss
                        ):
                            self.best_val_loss = val_loss
                            is_best = True

                    # Periodic incremental checkpointing
                    if (
                        self.save_interval_steps > 0
                        and self.global_step % self.save_interval_steps == 0
                    ) or is_best:
                        self.ckpt_manager.save(
                            self.parallel,
                            cfg=self.cfg,
                            global_step=self.global_step,
                            epoch=epoch,
                            batches_in_epoch=batches_in_epoch,
                            best_val_loss=self.best_val_loss,
                            is_best=is_best,
                        )

                    if self.max_steps > 0 and self.global_step >= self.max_steps:
                        stop_training = True
                        break

                if stop_training:
                    break

                # Flush any leftover accumulated gradients at epoch end
                if (micro_step % self.grad_accum_steps) != 0 and micro_step > 0:
                    grad_norm = self.parallel.clip_and_step(self.max_grad_norm)
                    self.global_step += 1
                    micro_step = 0
                    if self.global_step % self.log_interval == 0:
                        last_metrics = self.metric_tracker.sync_and_compute(
                            device=self.parallel.device, reset=True
                        )
                        self.tb_logger.log_train_step(
                            self.global_step,
                            loss_step=last_metrics["loss_step"],
                            loss_ema=last_metrics["loss_ema"],
                            grad_norm=grad_norm,
                            lrs=self.parallel.get_learning_rates(),
                            perf=last_metrics,
                        )
                    if self.max_steps > 0 and self.global_step >= self.max_steps:
                        stop_training = True

                # End-of-epoch validation
                if self.val_loader is not None:
                    val_loss = self.validate()
                    is_best = val_loss is not None and (
                        self.best_val_loss is None or val_loss < self.best_val_loss
                    )
                    if is_best:
                        self.best_val_loss = val_loss
                        self.ckpt_manager.save(
                            self.parallel,
                            cfg=self.cfg,
                            global_step=self.global_step,
                            epoch=epoch + 1,
                            batches_in_epoch=0,
                            best_val_loss=self.best_val_loss,
                            is_best=True,
                        )

                if stop_training:
                    break

            # Save final incremental checkpoint
            self.ckpt_manager.save(
                self.parallel,
                cfg=self.cfg,
                global_step=self.global_step,
                epoch=self.max_epochs,
                batches_in_epoch=0,
                best_val_loss=self.best_val_loss,
                tag="final",
            )
        finally:
            # Explicitly shut down persistent DataLoader worker processes so no orphan
            # workers linger or hold open TensorBoard/log file descriptors on NFS.
            for loader in (self.train_loader, self.val_loader):
                if loader is None:
                    continue
                iterator = getattr(loader, "_iterator", None)
                if iterator is not None and hasattr(iterator, "_shutdown_workers"):
                    try:
                        iterator._shutdown_workers()
                    except Exception:
                        pass
            self.tb_logger.close()

        return {
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "last_metrics": last_metrics,
        }
