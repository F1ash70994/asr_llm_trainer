"""Unified single-GPU / PyTorch DDP / DeepSpeed ZeRO-2 / PyTorch FSDP parallel wrapper."""

from __future__ import annotations

import contextlib
import functools
import logging
from typing import Any, Dict, Iterator, Mapping, Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.core.dist_utils import get_device, get_local_rank, get_world_size, is_dist_initialized
from src.core.utils import resolve_torch_dtype
from src.models.audio_llm import AudioLLM
from src.trainer.memory_guard import patch_peft_lora_amp_forward
from src.trainer.optimizer import build_optimizer, build_scheduler, get_module_learning_rates

logger = logging.getLogger(__name__)


def _resolve_precision_dtype(precision: str, device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        # On CPU dev/test environments keep fp32 unless explicitly running on CUDA
        return None
    dtype = resolve_torch_dtype(precision, strict=True)
    return None if dtype == torch.float32 else dtype


class ParallelEngine:
    """Unified execution backend abstracting single-GPU, DDP, DeepSpeed ZeRO-2, and FSDP.

    On a 1x H200 server, ``ddp.yaml`` automatically runs in zero-overhead unwrapped mode,
    and scales seamlessly to 2/4/8x H200s under ``torchrun --nproc_per_node=N`` with no code changes.
    """

    def __init__(
        self,
        model: AudioLLM,
        cfg: Mapping[str, Any],
        *,
        total_steps: int,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        self.train_cfg = cfg.get("train", {})
        self.parallel_cfg = cfg.get("parallel", {})
        self.device = device or get_device()
        self.world_size = get_world_size()
        self.backend = str(self.parallel_cfg.get("backend", "ddp")).lower()
        self.precision = str(self.train_cfg.get("precision", "bf16")).lower()
        self.amp_dtype = _resolve_precision_dtype(self.precision, self.device)
        self.grad_accum_steps = max(1, int(self.train_cfg.get("grad_accum_steps", 1)))

        self._raw_model: AudioLLM = model
        self.model: nn.Module = model
        self.optimizer: Optimizer
        self.scheduler: LRScheduler
        self.ds_engine: Any = None
        self.scaler: Optional[torch.amp.GradScaler] = None

        if bool(self.train_cfg.get("gradient_checkpointing", False)):
            self._raw_model.llm.enable_gradient_checkpointing()
            logger.info("Enabled LLM gradient checkpointing.")
        if bool(self.train_cfg.get("encoder_gradient_checkpointing", False)):
            if hasattr(self._raw_model.encoder, "enable_gradient_checkpointing"):
                self._raw_model.encoder.enable_gradient_checkpointing()
                logger.info("Enabled Encoder gradient checkpointing.")

        if self.backend == "deepspeed":
            self._setup_deepspeed(total_steps)
        elif self.backend == "fsdp":
            self._setup_fsdp(total_steps)
        elif self.backend in {"ddp", "none", "single"}:
            self._setup_ddp_or_single(total_steps)
        else:
            raise ValueError(f"Unsupported parallel backend: '{self.backend}'.")

    @property
    def raw_model(self) -> AudioLLM:
        return self._raw_model

    @property
    def is_fsdp(self) -> bool:
        return self.backend == "fsdp" and is_dist_initialized() and self.world_size > 1

    @property
    def is_deepspeed(self) -> bool:
        return self.ds_engine is not None

    @staticmethod
    def _upcast_trainable_params_to_fp32(model: AudioLLM) -> int:
        """Promote trainable bf16/fp16 parameters to fp32 master weights for AMP AdamW updates.

        PyTorch AdamW updates parameters in their own dtype. When pretrained weights are loaded
        in bfloat16 (only 7 mantissa bits), small learning rates (< ~5e-5) round to zero in bf16
        and stall convergence. Keeping trainable params in fp32 while running forward/backward
        under ``torch.amp.autocast(dtype=bfloat16)`` preserves TensorCore speed with exact updates.
        """
        upcast_count = 0
        for param in model.parameters():
            if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
                param.data = param.data.float()
                upcast_count += 1
        for mod in model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if any(p.requires_grad for p in mod.parameters(recurse=False)):
                    mod.float()
        return upcast_count

    def _setup_ddp_or_single(self, total_steps: int) -> None:
        self._raw_model.to(self.device)
        if (
            self.device.type == "cuda"
            and self.precision in {"bf16", "fp16"}
            and bool(self.train_cfg.get("fp32_master_weights", True))
        ):
            n_upcast = self._upcast_trainable_params_to_fp32(self._raw_model)
            if n_upcast > 0:
                logger.info(
                    "Upcast %d trainable parameter tensors to float32 master weights for %s AMP training.",
                    n_upcast,
                    self.precision,
                )
            n_lora_patched = patch_peft_lora_amp_forward(self._raw_model)
            if n_lora_patched > 0:
                logger.info(
                    "Patched %d PEFT LoRA layers for AMP-native forward (eliminates redundant FP32 activation copies under %s).",
                    n_lora_patched,
                    self.precision,
                )
        self.optimizer = build_optimizer(self._raw_model, self.train_cfg)
        self.scheduler = build_scheduler(self.optimizer, self.train_cfg, total_steps)

        if self.device.type == "cuda" and self.precision == "fp16":
            self.scaler = torch.amp.GradScaler("cuda")

        if self.backend == "ddp" and is_dist_initialized() and self.world_size > 1:
            ddp_kwargs: Dict[str, Any] = {
                "find_unused_parameters": bool(
                    self.parallel_cfg.get("find_unused_parameters", False)
                ),
                "gradient_as_bucket_view": bool(
                    self.parallel_cfg.get("gradient_as_bucket_view", True)
                ),
                "bucket_cap_mb": int(self.parallel_cfg.get("bucket_cap_mb", 25)),
                "static_graph": bool(self.parallel_cfg.get("static_graph", False)),
            }
            if self.device.type == "cuda":
                ddp_kwargs["device_ids"] = [get_local_rank()]
                ddp_kwargs["output_device"] = get_local_rank()
            self.model = DDP(self._raw_model, **ddp_kwargs)
            logger.info(
                "Initialized PyTorch DDP across %d GPUs (find_unused_parameters=%s).",
                self.world_size,
                ddp_kwargs["find_unused_parameters"],
            )
        else:
            self.model = self._raw_model
            logger.info(
                "Running in unwrapped single-device mode on %s (precision=%s).",
                self.device,
                self.precision,
            )

    def _setup_deepspeed(self, total_steps: int) -> None:
        try:
            import deepspeed
        except ImportError as exc:
            raise ImportError(
                "parallel.backend='deepspeed' requires `deepspeed`. Install it on your Linux GPU server."
            ) from exc

        self._raw_model.to(self.device)
        optimizer = build_optimizer(self._raw_model, self.train_cfg, allow_fused=False)
        scheduler = build_scheduler(optimizer, self.train_cfg, total_steps)

        ds_cfg = dict(self.parallel_cfg.get("deepspeed_config", {}))
        ds_cfg["train_micro_batch_size_per_gpu"] = 1
        ds_cfg["gradient_accumulation_steps"] = self.grad_accum_steps
        ds_cfg["gradient_clipping"] = float(self.train_cfg.get("max_grad_norm", 1.0))

        # Align precision flags with train.precision
        if self.precision == "bf16":
            ds_cfg["bf16"] = {"enabled": True}
            ds_cfg["fp16"] = {"enabled": False}
        elif self.precision == "fp16":
            ds_cfg["bf16"] = {"enabled": False}
            ds_cfg["fp16"] = {"enabled": True}

        engine, opt, _, sched = deepspeed.initialize(
            model=self._raw_model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            config=ds_cfg,
        )
        self.ds_engine = engine
        self.model = engine
        self.optimizer = opt
        self.scheduler = sched
        logger.info(
            "Initialized DeepSpeed ZeRO-%s engine across %d GPUs.",
            ds_cfg.get("zero_optimization", {}).get("stage", 2),
            self.world_size,
        )

    def _setup_fsdp(self, total_steps: int) -> None:
        if not is_dist_initialized() or self.world_size == 1:
            logger.warning(
                "FSDP requested with world_size=1; falling back to single-device mode."
            )
            self._setup_ddp_or_single(total_steps)
            return

        from torch.distributed.fsdp import (
            BackwardPrefetch,
            CPUOffload,
            FullyShardedDataParallel as FSDP,
            MixedPrecision,
            ShardingStrategy,
        )
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        sharding_map = {
            "FULL_SHARD": ShardingStrategy.FULL_SHARD,
            "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
            "NO_SHARD": ShardingStrategy.NO_SHARD,
            "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
        }
        sharding_name = str(self.parallel_cfg.get("sharding_strategy", "FULL_SHARD")).upper()
        sharding_strategy = sharding_map[sharding_name]

        mp_name = str(self.parallel_cfg.get("mixed_precision", self.precision)).lower()
        mp_policy = None
        if mp_name == "bf16":
            mp_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
        elif mp_name == "fp16":
            mp_policy = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )

        prefetch_name = str(self.parallel_cfg.get("backward_prefetch", "BACKWARD_PRE")).upper()
        prefetch_map = {
            "BACKWARD_PRE": BackwardPrefetch.BACKWARD_PRE,
            "BACKWARD_POST": BackwardPrefetch.BACKWARD_POST,
            "NONE": None,
        }
        backward_prefetch = prefetch_map.get(prefetch_name, BackwardPrefetch.BACKWARD_PRE)

        # Auto-wrap LLM DecoderLayers while keeping the audio encoder unsharded (Section 4.4)
        layer_cls = self._raw_model.llm.get_transformer_layer_cls()
        wrap_classes = {layer_cls} if layer_cls is not None else set()
        auto_wrap_policy = (
            functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=wrap_classes)
            if wrap_classes
            else None
        )

        ignored_modules = (
            [self._raw_model.encoder]
            if not bool(self.parallel_cfg.get("wrap_encoder", False))
            else None
        )
        if ignored_modules:
            self._raw_model.encoder.to(self.device)

        fsdp_model = FSDP(
            self._raw_model,
            sharding_strategy=sharding_strategy,
            mixed_precision=mp_policy,
            auto_wrap_policy=auto_wrap_policy,
            backward_prefetch=backward_prefetch,
            forward_prefetch=bool(self.parallel_cfg.get("forward_prefetch", True)),
            limit_all_gathers=bool(self.parallel_cfg.get("limit_all_gathers", True)),
            cpu_offload=CPUOffload(offload_params=bool(self.parallel_cfg.get("cpu_offload", False))),
            use_orig_params=bool(self.parallel_cfg.get("use_orig_params", True)),
            device_id=self.device if self.device.type == "cuda" else None,
            ignored_modules=ignored_modules,
        )

        if bool(self.parallel_cfg.get("activation_checkpointing", False)) and layer_cls is not None:
            from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                CheckpointImpl,
                apply_activation_checkpointing,
                checkpoint_wrapper,
            )

            non_reentrant = functools.partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            )
            apply_activation_checkpointing(
                fsdp_model,
                checkpoint_wrapper_fn=non_reentrant,
                check_fn=lambda submodule: isinstance(submodule, layer_cls),
            )

        self.model = fsdp_model
        # Build optimizer AFTER FSDP wrapping so parameters reference FSDP-managed shards
        self.optimizer = build_optimizer(self.model, self.train_cfg)
        self.scheduler = build_scheduler(self.optimizer, self.train_cfg, total_steps)
        logger.info(
            "Initialized PyTorch FSDP (%s, mp=%s, wrapped_cls=%s) across %d GPUs.",
            sharding_name,
            mp_name,
            layer_cls.__name__ if layer_cls else "root-only",
            self.world_size,
        )

    @contextlib.contextmanager
    def autocast_context(self) -> Iterator[None]:
        if self.is_deepspeed or self.amp_dtype is None or self.device.type != "cuda":
            yield
            return
        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
            yield

    @contextlib.contextmanager
    def sync_context(self, should_sync: bool) -> Iterator[None]:
        """Suppress gradient all-reduce on DDP/FSDP during intermediate accumulation micro-steps."""
        if not should_sync and not self.is_deepspeed and hasattr(self.model, "no_sync"):
            with self.model.no_sync():
                yield
            return
        yield

    def backward(self, loss: torch.Tensor) -> None:
        if self.is_deepspeed:
            self.ds_engine.backward(loss)
            return
        scaled_loss = loss / float(self.grad_accum_steps)
        if self.scaler is not None:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

    def clip_and_step(self, max_grad_norm: float) -> float:
        """Clip gradients, execute optimizer + scheduler step, and return pre-clip global grad norm."""
        if self.is_deepspeed:
            grad_norm = float(self.ds_engine.get_global_grad_norm() or 0.0)
            self.ds_engine.step()
            return grad_norm

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if max_grad_norm > 0 and trainable_params:
            if self.is_fsdp and hasattr(self.model, "clip_grad_norm_"):
                grad_norm_tensor = self.model.clip_grad_norm_(max_grad_norm)
            else:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            grad_norm = float(grad_norm_tensor.item() if isinstance(grad_norm_tensor, torch.Tensor) else grad_norm_tensor)
        elif trainable_params:
            total_sq = sum(float(p.grad.detach().float().norm(2).item() ** 2) for p in trainable_params)
            grad_norm = total_sq**0.5
        else:
            grad_norm = 0.0

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    def zero_grad(self) -> None:
        if self.is_deepspeed:
            self.ds_engine.zero_grad()
        else:
            self.optimizer.zero_grad(set_to_none=True)

    def get_learning_rates(self) -> Dict[str, float]:
        return get_module_learning_rates(self.optimizer)
