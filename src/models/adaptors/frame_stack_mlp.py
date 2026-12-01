"""Frame-Stacking + MLP/SwiGLU Adaptor (zero conv boundary artifacts, ultra-fast alignment)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import ADAPTOR_REGISTRY
from src.models.adaptors.base import BaseAdaptor
from src.models.encoders.base import make_pad_mask


class SwiGLUProjection(nn.Module):
    """Two-layer gated SwiGLU projection block."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(in_features, hidden_features)
        self.up_proj = nn.Linear(in_features, hidden_features)
        self.down_proj = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.dropout(F.silu(self.gate_proj(x)) * self.up_proj(x)))


@ADAPTOR_REGISTRY.register("frame_stack_mlp")
class FrameStackMLPAdaptor(BaseAdaptor):
    """Concatenates ``k`` consecutive frames along channels ``[B, ceil(T/k), k*D]`` + 2-layer MLP/SwiGLU."""

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        downsample_rate: int = 4,
        hidden_dim: Optional[int] = None,
        activation: str = "swiglu",
        dropout: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if downsample_rate < 1:
            raise ValueError(f"downsample_rate must be >= 1, got {downsample_rate}.")
        self._in_dim = int(in_dim)
        self._out_dim = int(out_dim)
        self._downsample_rate = int(downsample_rate)

        stacked_dim = self._in_dim * self._downsample_rate
        mid_dim = int(hidden_dim) if hidden_dim is not None else self._out_dim
        self.norm = nn.LayerNorm(stacked_dim)

        act_name = activation.lower()
        if act_name == "swiglu":
            self.mlp: nn.Module = SwiGLUProjection(stacked_dim, mid_dim, self._out_dim, dropout=dropout)
        elif act_name in {"gelu", "relu", "silu"}:
            act_layer = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[act_name]()
            self.mlp = nn.Sequential(
                nn.Linear(stacked_dim, mid_dim),
                act_layer,
                nn.Dropout(dropout),
                nn.Linear(mid_dim, self._out_dim),
            )
        else:
            raise ValueError(f"Unsupported activation '{activation}'. Expected 'swiglu', 'gelu', 'silu', or 'relu'.")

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
        b, t, d = feats.shape
        k = self._downsample_rate

        cur_lens = feat_lens.long().clamp(min=1, max=t)
        pad_mask = make_pad_mask(cur_lens, max_len=t)
        x = feats.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        rem = (-t) % k
        if rem > 0:
            x = F.pad(x, (0, 0, 0, rem), value=0.0)
        t_out = x.shape[1] // k
        x = x.view(b, t_out, k * d)

        embeds = self.mlp(self.norm(x))
        embed_lens = ((cur_lens + k - 1) // k).clamp(min=1, max=t_out)
        out_pad_mask = make_pad_mask(embed_lens, max_len=t_out)
        embeds = embeds.masked_fill(out_pad_mask.unsqueeze(-1), 0.0)
        return embeds, embed_lens
