"""Qwen3 series LLM wrapper (1.7B / 4B / 8B / 14B) with FlashAttn2 and thinking-mode control."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from src.core.registry import LLM_REGISTRY
from src.models.llms.hf_causal_lm import HFCausalLM

logger = logging.getLogger(__name__)


@LLM_REGISTRY.register("qwen3")
class Qwen3LLM(HFCausalLM):
    """Specialized LLM wrapper for Qwen3-1.7B/4B/8B backbones.

    Highlights:
        - Exposes ``enable_thinking`` flag synchronized with ``PromptBuilder`` (False by default
          for ASR transcription to avoid unnecessary ``<think>`` latency; True for Audio QA).
        - Collects both ``<|im_end|>`` and ``<|endoftext|>`` as stop token IDs during generation.
        - Supports offline ``Qwen3Config`` initialization (with fallback to ``qwen2`` on older
          transformers versions during unit tests) when ``model_config`` is passed.
    """

    def __init__(
        self,
        *,
        pretrained_path: Optional[str] = "Qwen/Qwen3-1.7B",
        tokenizer_path: Optional[str] = None,
        model_config: Optional[Dict[str, Any]] = None,
        tokenizer: Any = None,
        attn_implementation: Optional[str] = "flash_attention_2",
        torch_dtype: Optional[str] = "bfloat16",
        enable_thinking: bool = False,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        self.enable_thinking = bool(enable_thinking)

        # Pick native qwen3 config type when transformers supports it (transformers>=4.51)
        resolved_model_type = "qwen3"
        if model_config is not None:
            from transformers import AutoConfig

            try:
                AutoConfig.for_model("qwen3")
            except (KeyError, ValueError):
                logger.info("transformers version predates Qwen3Config; falling back to qwen2 config for local test.")
                resolved_model_type = "qwen2"

        super().__init__(
            pretrained_path=pretrained_path,
            tokenizer_path=tokenizer_path,
            model_config=model_config,
            model_type=resolved_model_type,
            tokenizer=tokenizer,
            attn_implementation=attn_implementation,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )

    def get_stop_token_ids(self) -> Optional[List[int]]:
        """Return Qwen3 end-of-turn stop token IDs (``<|im_end|>`` and ``<|endoftext|>``)."""
        if self.tokenizer is None:
            return None
        stop_ids: List[int] = []
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            for tok in ("<|im_end|>", "<|endoftext|>"):
                tid = self.tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in stop_ids:
                    stop_ids.append(tid)
        eos_id = self.eos_token_id
        if eos_id is not None and eos_id not in stop_ids:
            stop_ids.append(eos_id)
        return stop_ids or None

    def generate(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        **generation_kwargs: Any,
    ) -> torch.Tensor:
        gen_kwargs = dict(generation_kwargs)
        if "eos_token_id" not in gen_kwargs:
            stop_ids = self.get_stop_token_ids()
            if stop_ids is not None:
                gen_kwargs["eos_token_id"] = stop_ids if len(stop_ids) > 1 else stop_ids[0]
        return super().generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
