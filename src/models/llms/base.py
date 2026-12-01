"""Base abstract contract for LLM backbones (Qwen3, Qwen2.5, Llama3, etc.)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Optional, Type

import torch
import torch.nn as nn


class BaseLLM(nn.Module, ABC):
    """Unified wrapper around causal language models exposing embeddings, forward, generate, and LoRA."""

    model: nn.Module
    tokenizer: Any

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Hidden dimension of the LLM input embedding space."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Vocabulary size of the LLM."""

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def pad_token_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is not None:
            return int(pad_id)
        eos_id = self.eos_token_id
        return int(eos_id) if eos_id is not None else 0

    @property
    def eos_token_id(self) -> Optional[int]:
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_id, (list, tuple)):
            return int(eos_id[0]) if eos_id else None
        return int(eos_id) if eos_id is not None else None

    @property
    def is_lora_enabled(self) -> bool:
        return hasattr(self.model, "peft_config")

    @abstractmethod
    def get_input_embeddings(self) -> nn.Module:
        """Return the LLM token embedding layer."""

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings for ``token_ids``."""
        return self.get_input_embeddings()(token_ids)

    @abstractmethod
    def apply_lora(self, lora_cfg: Mapping[str, Any]) -> None:
        """Inject trainable LoRA adapters into the LLM backbone."""

    @abstractmethod
    def enable_gradient_checkpointing(self) -> None:
        """Enable activation checkpointing on the underlying LLM."""

    def get_transformer_layer_cls(self) -> Optional[Type[nn.Module]]:
        """Return the Transformer decoder block class for FSDP auto-wrapping."""
        return None

    @abstractmethod
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        """Run autoregressive causal LM forward pass on merged multimodal embeddings."""

    @abstractmethod
    def generate(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        **generation_kwargs: Any,
    ) -> torch.Tensor:
        """Generate continuation token IDs from left-padded multimodal embeddings."""
