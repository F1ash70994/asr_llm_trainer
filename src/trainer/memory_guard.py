"""Modular GPU memory-safety utilities for Audio-LLM training.

Provides three composable defenses against VRAM bloat and OOM spikes:
    1. ``patch_peft_lora_amp_forward``: Eliminates redundant FP32 activation casts and FP32
       dropout copies inside PEFT ``lora.Linear`` layers when ``fp32_master_weights=True`` is
       combined with CUDA ``autocast(bf16/fp16)``, cutting LLM LoRA activation VRAM by ~45-50%
       while keeping master weights, gradients, and AdamW states in exact FP32.
    2. ``split_batch_by_token_budget``: Dynamically splits outlier batches whose padded
       ``B * (audio_tokens + text_tokens)`` exceeds ``max_tokens_per_micro_batch`` into
       length-sorted, re-trimmed sub-batches with exact token-weighted loss factors.
    3. ``maybe_empty_cuda_cache``: Per-rank local reserved-vs-allocated cache reclamation.
"""

from __future__ import annotations

import logging
import math
import types
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from src.core.constants import IGNORE_INDEX

logger = logging.getLogger(__name__)


def _is_peft_lora_linear(module: nn.Module) -> bool:
    """Detect PEFT LoRA Linear modules without hardcoding version-specific class paths."""
    return (
        hasattr(module, "base_layer")
        and hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
        and hasattr(module, "lora_dropout")
        and hasattr(module, "scaling")
        and hasattr(module, "active_adapters")
        and isinstance(getattr(module, "lora_A", None), nn.ModuleDict)
        and isinstance(getattr(module, "lora_B", None), nn.ModuleDict)
    )


def patch_peft_lora_amp_forward(model: nn.Module) -> int:
    """Patch PEFT LoRA Linear layers to avoid FP32 activation upcasting under CUDA AMP autocast.

    Background:
        When ``fp32_master_weights=True``, ``lora_A.weight`` and ``lora_B.weight`` are FP32 while
        the frozen base LLM is BF16. Standard PEFT ``Linear.forward`` executes
        ``x = x.to(lora_A.weight.dtype)`` followed by ``lora_B(lora_A(dropout(x))) * scaling``.
        Under ``torch.amp.autocast("cuda", dtype=torch.bfloat16)``, this allocates a full FP32 copy
        of ``x``, another FP32 copy inside ``dropout(x)``, and then ``F.linear`` inside ``lora_A``
        immediately casts it *back* to BF16 — tripling activation memory on every LoRA layer
        (especially ``down_proj`` at 3x intermediate width) for zero numerical benefit.

        This patch keeps ``x`` and ``dropout(x)`` in the active CUDA autocast dtype while letting
        PyTorch AMP autocast cast only the tiny low-rank ``lora_A`` / ``lora_B`` weights during
        matmul. Live parameters, gradients, and AdamW states remain exact FP32. When CUDA autocast
        is not active (or for merged/disabled/DoRA/mixed-adapter calls), execution delegates to the
        original PEFT ``forward`` unchanged.

    Returns:
        Number of PEFT LoRA Linear modules patched.
    """
    patched = 0
    for module in model.modules():
        if not _is_peft_lora_linear(module):
            continue
        if getattr(module, "_amp_lora_patched", False):
            continue

        orig_forward = module.forward

        def _amp_safe_forward(
            self: Any,
            x: torch.Tensor,
            *args: Any,
            _orig_forward: Any = orig_forward,
            **kwargs: Any,
        ) -> torch.Tensor:
            if (
                not x.is_cuda
                or not torch.is_autocast_enabled("cuda")
                or getattr(self, "disable_adapters", False)
                or getattr(self, "merged", False)
                or kwargs.get("adapter_names") is not None
            ):
                return _orig_forward(x, *args, **kwargs)

            active_adapters = getattr(self, "active_adapters", ())
            use_dora_map = getattr(self, "use_dora", {})
            if any(bool(use_dora_map.get(a, False)) for a in active_adapters):
                return _orig_forward(x, *args, **kwargs)

            if hasattr(self, "_check_forward_args"):
                self._check_forward_args(x, *args, **kwargs)

            result = self.base_layer(x, *args, **kwargs)
            torch_result_dtype = result.dtype
            amp_dtype = torch.get_autocast_dtype("cuda")
            x_amp = x if x.dtype == amp_dtype else x.to(dtype=amp_dtype)

            for active_adapter in active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                delta = lora_B(lora_A(dropout(x_amp))) * scaling
                if delta.dtype != torch_result_dtype:
                    delta = delta.to(dtype=torch_result_dtype)
                result = result + delta

            return result

        module.forward = types.MethodType(_amp_safe_forward, module)
        module._amp_lora_patched = True
        patched += 1

    return patched


def estimate_sample_merged_lengths(
    batch: Mapping[str, Any],
    *,
    audio_downsample_factor: int = 8,
) -> List[int]:
    """Estimate post-merge LLM sequence length ``audio_tokens + text_tokens`` for each sample."""
    input_ids: torch.Tensor = batch["input_ids"]
    attention_mask: torch.Tensor = batch["attention_mask"]
    audio_lens: Optional[torch.Tensor] = batch.get("audio_lens")
    bsz = int(input_ids.shape[0])
    factor = max(1, int(audio_downsample_factor))

    text_lens = attention_mask.sum(dim=1).tolist()
    if audio_lens is not None:
        aud_lens_raw = audio_lens.tolist()
    else:
        aud_lens_raw = [0] * bsz

    est_lens: List[int] = []
    for i in range(bsz):
        a_in = max(0, int(aud_lens_raw[i]))
        a_tok = math.ceil(a_in / factor) if a_in > 0 else 0
        t_tok = max(1, int(text_lens[i]))
        est_lens.append(a_tok + t_tok)
    return est_lens


def estimate_batch_merged_tokens(
    batch: Mapping[str, Any],
    *,
    audio_downsample_factor: int = 8,
) -> int:
    """Return estimated padded token count ``B * max(sample_merged_len)`` for a collated batch."""
    est_lens = estimate_sample_merged_lengths(batch, audio_downsample_factor=audio_downsample_factor)
    if not est_lens:
        return 0
    return len(est_lens) * max(est_lens)


def _slice_and_trim_batch(
    batch: Mapping[str, Any],
    indices: Sequence[int],
) -> Dict[str, Any]:
    """Extract a sub-batch for ``indices`` and trim padded audio/text dimensions to local maxima."""
    idx_list = list(indices)
    bsz = int(batch["input_ids"].shape[0])
    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=batch["input_ids"].device)

    sub: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == bsz:
            sub[k] = v.index_select(0, idx_tensor)
        elif isinstance(v, list) and len(v) == bsz:
            sub[k] = [v[i] for i in idx_list]
        else:
            sub[k] = v

    # Trim audio tensors to the sub-batch's actual max audio length
    if "audio_inputs" in sub and "audio_lens" in sub:
        max_aud = max(1, int(sub["audio_lens"].max().item()))
        if sub["audio_inputs"].shape[1] > max_aud:
            sub["audio_inputs"] = sub["audio_inputs"][:, :max_aud].contiguous()
        if "audio_segment_ids" in sub and sub["audio_segment_ids"] is not None:
            if sub["audio_segment_ids"].shape[1] > max_aud:
                sub["audio_segment_ids"] = sub["audio_segment_ids"][:, :max_aud].contiguous()

    # Trim text tensors to the sub-batch's actual max text length
    if "attention_mask" in sub:
        max_txt = max(1, int(sub["attention_mask"].sum(dim=1).max().item()))
        for txt_key in ("input_ids", "attention_mask", "labels"):
            if txt_key in sub and isinstance(sub[txt_key], torch.Tensor):
                if sub[txt_key].shape[1] > max_txt:
                    sub[txt_key] = sub[txt_key][:, :max_txt].contiguous()

    return sub


def split_batch_by_token_budget(
    batch: Mapping[str, Any],
    *,
    max_tokens_per_micro_batch: Optional[int],
    audio_downsample_factor: int = 8,
) -> List[Tuple[Dict[str, Any], float]]:
    """Split an oversized batch into token-bounded, trimmed sub-batches with exact loss weights.

    Each returned item is ``(sub_batch, loss_weight)`` where ``sum(loss_weight) == 1.0``.
    Weights match exact supervised-token proportions ``sub_valid_tokens / total_valid_tokens``
    so summing weighted sub-batch gradients is mathematically identical to full-batch
    ``F.cross_entropy(..., reduction="mean")``.
    """
    if not max_tokens_per_micro_batch or max_tokens_per_micro_batch <= 0:
        return [(dict(batch), 1.0)]

    bsz = int(batch["input_ids"].shape[0])
    if bsz <= 1:
        return [(dict(batch), 1.0)]

    est_lens = estimate_sample_merged_lengths(batch, audio_downsample_factor=audio_downsample_factor)
    if bsz * max(est_lens) <= int(max_tokens_per_micro_batch):
        return [(dict(batch), 1.0)]

    # Sort samples by estimated merged length so each sub-batch has minimal internal padding
    sorted_indices = sorted(range(bsz), key=lambda i: est_lens[i])
    groups: List[List[int]] = []
    cur_group: List[int] = []
    cur_max_len = 0

    budget = int(max_tokens_per_micro_batch)
    for idx in sorted_indices:
        s_len = est_lens[idx]
        prospective_max = max(cur_max_len, s_len)
        if cur_group and (len(cur_group) + 1) * prospective_max > budget:
            groups.append(cur_group)
            cur_group = [idx]
            cur_max_len = s_len
        else:
            cur_group.append(idx)
            cur_max_len = prospective_max
    if cur_group:
        groups.append(cur_group)

    if len(groups) <= 1:
        return [(dict(batch), 1.0)]

    # Compute exact per-sample supervised token counts from shift_labels (labels[:, 1:] != -100)
    labels: Optional[torch.Tensor] = batch.get("labels")
    per_sample_valid: Optional[List[int]] = None
    total_valid = 0
    if isinstance(labels, torch.Tensor) and labels.shape[1] > 1:
        counts = (labels[:, 1:] != IGNORE_INDEX).sum(dim=1).tolist()
        per_sample_valid = [int(c) for c in counts]
        total_valid = sum(per_sample_valid)

    results: List[Tuple[Dict[str, Any], float]] = []
    for grp in groups:
        sub_batch = _slice_and_trim_batch(batch, grp)
        if per_sample_valid is not None and total_valid > 0:
            weight = float(sum(per_sample_valid[i] for i in grp)) / float(total_valid)
        else:
            weight = float(len(grp)) / float(bsz)
        results.append((sub_batch, weight))

    return results


def maybe_empty_cuda_cache(
    *,
    reserved_threshold_gb: float = 110.0,
    idle_gap_gb: float = 20.0,
) -> bool:
    """Release idle PyTorch CUDA caching-allocator segments on the current rank if above thresholds."""
    if not torch.cuda.is_available():
        return False
    res_gb = torch.cuda.memory_reserved() / (1024.0**3)
    alloc_gb = torch.cuda.memory_allocated() / (1024.0**3)
    if res_gb > reserved_threshold_gb and (res_gb - alloc_gb) > idle_gap_gb:
        torch.cuda.empty_cache()
        return True
    return False
