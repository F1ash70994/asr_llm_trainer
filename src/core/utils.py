"""Shared lightweight core utilities (dtype resolution, etc.) used across encoders, LLMs, and trainers."""

from __future__ import annotations

from typing import Optional

import torch

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(
    dtype_str: Optional[str],
    *,
    default: Optional[torch.dtype] = None,
    strict: bool = False,
) -> Optional[torch.dtype]:
    """Parse string precision/dtype aliases (``bf16``/``bfloat16``/``fp16``/``fp32``) into ``torch.dtype``."""
    if dtype_str is None:
        return default
    key = str(dtype_str).strip().lower()
    if not key or key == "auto":
        return default
    if key in _DTYPE_MAP:
        return _DTYPE_MAP[key]
    if strict:
        raise ValueError(f"Unsupported torch_dtype '{dtype_str}'. Expected one of {sorted(_DTYPE_MAP.keys())}.")
    return default
