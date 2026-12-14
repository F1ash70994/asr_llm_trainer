"""Distributed runtime utilities supporting single-GPU, multi-GPU (torchrun), and CPU dev environments."""

from __future__ import annotations

import contextlib
import datetime
import logging
import os
import random
from typing import Any, Iterator, List, Optional

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if is_dist_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def get_world_size() -> int:
    if is_dist_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    return get_rank() == 0


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Resolve the active torch.device for the current process."""
    if preferred is not None and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        local_rank = get_local_rank()
        num_gpus = torch.cuda.device_count()
        gpu_id = local_rank % num_gpus if num_gpus > 0 else 0
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def init_distributed(
    backend: Optional[str] = None,
    timeout_minutes: int = 30,
) -> bool:
    """Initialize torch.distributed when launched via torchrun (or WORLD_SIZE > 1).

    In single-process environments without torchrun env vars, operates cleanly as a no-op
    so local development and single-H200 runs work seamlessly with or without torchrun.

    Returns:
        True if a distributed process group is active after this call, False otherwise.
    """
    if is_dist_initialized():
        return True

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    has_torchrun_env = "RANK" in os.environ and "LOCAL_RANK" in os.environ

    if world_size == 1 and not has_torchrun_env:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        return False

    if not dist.is_available():
        logger.warning("torch.distributed is not available; continuing in single-process mode.")
        return False

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    multi_proc_per_gpu = num_gpus > 0 and local_world_size > num_gpus

    resolved_backend = backend
    if resolved_backend is None or resolved_backend == "auto":
        if torch.cuda.is_available() and not multi_proc_per_gpu:
            resolved_backend = "nccl"
        else:
            resolved_backend = "gloo"

    gpu_id = 0
    if torch.cuda.is_available():
        local_rank = get_local_rank()
        gpu_id = local_rank % num_gpus if num_gpus > 0 else 0
        torch.cuda.set_device(gpu_id)
        if multi_proc_per_gpu and local_rank == 0:
            # Intended for inference/eval only; DDP training with >1 rank per GPU will likely OOM.
            logger.warning(
                "Detected %d local processes on %d GPU(s); sharing GPUs round-robin with backend='%s'.",
                local_world_size,
                num_gpus,
                resolved_backend,
            )

    pg_kwargs: dict[str, Any] = {
        "backend": resolved_backend,
        "timeout": datetime.timedelta(minutes=timeout_minutes),
    }
    if torch.cuda.is_available() and resolved_backend == "nccl":
        pg_kwargs["device_id"] = torch.device(f"cuda:{gpu_id}")
    try:
        dist.init_process_group(**pg_kwargs)
    except TypeError:
        pg_kwargs.pop("device_id", None)
        dist.init_process_group(**pg_kwargs)
    return True


def cleanup_distributed(*, sync: bool = False) -> None:
    """Gracefully destroy the default distributed process group if initialized.

    Avoids an unconditional ``dist.barrier()`` during exception unwinding so a failing
    rank prints its traceback immediately instead of deadlocking peer ranks.
    """
    if is_dist_initialized():
        if sync:
            dist.barrier()
        dist.destroy_process_group()


def barrier() -> None:
    if is_dist_initialized():
        dist.barrier()


def all_reduce_tensor(
    tensor: torch.Tensor,
    op: str = "avg",
) -> torch.Tensor:
    """All-reduce a tensor across ranks in-place and return it."""
    if not is_dist_initialized() or get_world_size() == 1:
        return tensor

    op_lower = op.lower()
    if op_lower == "sum":
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    elif op_lower == "avg":
        if hasattr(dist.ReduceOp, "AVG") and dist.get_backend() == "nccl":
            dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
        else:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor.div_(get_world_size())
    elif op_lower == "max":
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    elif op_lower == "min":
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    else:
        raise ValueError(f"Unsupported all_reduce op: '{op}'. Expected 'avg', 'sum', 'min', or 'max'.")
    return tensor


def all_reduce_scalar(
    value: float,
    device: Optional[torch.device] = None,
    op: str = "avg",
) -> float:
    """All-reduce a Python float scalar across all ranks."""
    if not is_dist_initialized() or get_world_size() == 1:
        return float(value)
    target_device = device or get_device()
    tensor = torch.tensor(float(value), dtype=torch.float64, device=target_device)
    all_reduce_tensor(tensor, op=op)
    return float(tensor.item())


def all_gather_object(obj: Any) -> List[Any]:
    """Gather arbitrary picklable Python objects from all ranks."""
    if not is_dist_initialized() or get_world_size() == 1:
        return [obj]
    gathered: List[Any] = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """Broadcast a picklable Python object from ``src`` rank to all ranks."""
    if not is_dist_initialized() or get_world_size() == 1:
        return obj
    obj_list = [obj if get_rank() == src else None]
    dist.broadcast_object_list(obj_list, src=src)
    return obj_list[0]


@contextlib.contextmanager
def main_process_first() -> Iterator[None]:
    """Context manager ensuring rank 0 runs the block before other ranks (e.g., cache downloads)."""
    if not is_main_process():
        barrier()
    try:
        yield
    finally:
        if is_main_process():
            barrier()


def set_seed(seed: int, rank_offset: bool = True) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    effective_seed = int(seed) + (get_rank() if rank_offset else 0)
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective_seed)


def configure_cuda_backend(
    tf32: bool = True,
    cudnn_benchmark: bool = False,
    *,
    disable_cudnn_sdp: bool = False,
    memory_fraction: Optional[float] = None,
) -> None:
    """Configure CUDA matmul/cuDNN settings optimized for Hopper (H200) variable-length audio.

    Notes:
        - ``cudnn_benchmark`` defaults to False because variable-length audio batches change
          input shapes frequently, which would trigger expensive cuDNN re-benchmarking.
        - ``disable_cudnn_sdp`` defaults to False to retain Hopper cuDNN SDPA throughput while
          relying on ``memory_fraction`` (e.g. ``0.90``) to reserve headroom outside PyTorch's
          caching allocator for CUDA driver / cuDNN / NCCL / cuBLAS workspaces.
    """
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark
        if disable_cudnn_sdp and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if memory_fraction is not None and 0.0 < float(memory_fraction) < 1.0:
            try:
                torch.cuda.set_per_process_memory_fraction(
                    float(memory_fraction), device=torch.cuda.current_device()
                )
            except Exception:
                pass
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high" if tf32 else "highest")
