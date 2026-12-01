"""1D Convolutional Subsampling + Linear Adaptor (high-throughput default for Conformer & Whisper)."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from src.core.registry import ADAPTOR_REGISTRY
from src.models.adaptors.base import BaseAdaptor
from src.models.encoders.base import make_pad_mask


@ADAPTOR_REGISTRY.register("conv_subsampler")
class ConvSubsamplerAdaptor(BaseAdaptor):
    """Strided Conv1d temporal compressor + LayerNorm + Linear projection to LLM hidden size.

    Supports ``downsample_rate`` in ``{1, 2, 4, 8}``. Each stride-2 Conv1d(k=3, s=2, p=1)
    stage applies exact frame masking before convolution so padded tail values never leak
    into valid boundary frames, preserving ``out_len = (in_len + 1) // 2``.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        downsample_rate: int = 2,
        hidden_dim: Optional[int] = None,
        kernel_size: int = 3,
        dropout: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if downsample_rate not in {1, 2, 4, 8}:
            raise ValueError(
                f"ConvSubsamplerAdaptor supports downsample_rate in {{1, 2, 4, 8}}, got {downsample_rate}."
            )
        self._in_dim = int(in_dim)
        self._out_dim = int(out_dim)
        self._downsample_rate = int(downsample_rate)
        mid_dim = int(hidden_dim) if hidden_dim is not None else max(self._in_dim * 2, self._out_dim // 2)
        num_stages = int(math.log2(self._downsample_rate))

        self.conv_layers = nn.ModuleList()
        cur_dim = self._in_dim
        padding = kernel_size // 2
        for _ in range(num_stages):
            self.conv_layers.append(
                nn.Conv1d(cur_dim, mid_dim, kernel_size=kernel_size, stride=2, padding=padding)
            )
            cur_dim = mid_dim

        self.act = nn.GELU()
        self.norm = nn.LayerNorm(cur_dim)
        self.proj = nn.Sequential(
            nn.Linear(cur_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, self._out_dim),
        )

    @property
    def in_dim(self) -> int:
        return self._in_dim

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def downsample_rate(self) -> int:
        return self._downsample_rate

    def forward(
        self,
        feats: torch.Tensor,
        feat_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # feats: [B, T, D_in]
        x = feats
        cur_lens = feat_lens.long().clamp(min=1, max=x.shape[1])

        if self.conv_layers:
            for conv in self.conv_layers:
                pad_mask = make_pad_mask(cur_lens, max_len=x.shape[1])
                x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
                x = self.act(conv(x.transpose(1, 2)).transpose(1, 2))
                cur_lens = ((cur_lens + 1) // 2).clamp(min=1, max=x.shape[1])

        x = self.proj(self.norm(x))
        final_pad_mask = make_pad_mask(cur_lens, max_len=x.shape[1])
        x = x.masked_fill(final_pad_mask.unsqueeze(-1), 0.0)
        return x, cur_lens
