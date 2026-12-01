"""Base abstract contract for Audio-to-LLM modality Adaptors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import torch
import torch.nn as nn


class BaseAdaptor(nn.Module, ABC):
    """Compresses acoustic encoder frames in time and projects into the LLM embedding space."""

    @property
    @abstractmethod
    def in_dim(self) -> int:
        """Expected input feature dimension (must equal ``encoder.output_dim``)."""

    @property
    @abstractmethod
    def out_dim(self) -> int:
        """Output embedding dimension (must equal ``llm.hidden_size``)."""

    @property
    def downsample_rate(self) -> int:
        """Nominal temporal downsampling factor (1 for fixed-query compressions like Q-Former)."""
        return 1

    @abstractmethod
    def forward(
        self,
        feats: torch.Tensor,
        feat_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project and compress acoustic features.

        Args:
            feats: ``[B, T_enc, D_enc]`` acoustic encoder outputs.
            feat_lens: ``[B]`` valid frame lengths.

        Returns:
            embeds: ``[B, T_out, D_llm]`` LLM-aligned audio embeddings.
            embed_lens: ``[B]`` valid output token lengths.
        """
