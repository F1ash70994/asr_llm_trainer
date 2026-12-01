"""BEATs general audio event encoder (128-dim Fbank patch Transformer, 50Hz / 768d)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import ENCODER_REGISTRY
from src.models.encoders.base import BaseAudioEncoder, make_pad_mask

logger = logging.getLogger(__name__)


class BEATsTransformerLayer(nn.Module):
    """Pre-norm Transformer encoder layer with SDPA self-attention for BEATs audio patches."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = float(dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        attn_mask = None
        if pad_mask is not None:
            attn_mask = (~pad_mask).unsqueeze(1).unsqueeze(2).expand(b, 1, t, t)

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop1(self.proj(attn))

        h2 = self.norm2(x)
        x = x + self.drop2(self.fc2(F.gelu(self.fc1(h2))))
        return x


@ENCODER_REGISTRY.register("beats")
class BEATsAudioEncoder(BaseAudioEncoder):
    """BEATs-style 128-dim Fbank patch encoder outputting 50Hz / 768-dim acoustic event embeddings.

    Patchifies 100Hz 128-dim Fbank along ``(time_stride=2, freq_patch=16)`` and pools across
    frequency patches per frame to emit frame-aligned ``[B, T_enc, output_dim]`` features at 50Hz.
    """

    def __init__(
        self,
        *,
        pretrained_path: Optional[str] = None,
        input_feat_dim: int = 128,
        output_dim: int = 768,
        time_patch_size: int = 2,
        freq_patch_size: int = 16,
        num_layers: int = 12,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        input_frame_rate: float = 100.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._output_dim = int(output_dim)
        self._time_patch_size = int(time_patch_size)
        self._freq_patch_size = int(freq_patch_size)
        self._frame_rate = float(input_frame_rate) / float(self._time_patch_size)

        self.patch_embed = nn.Conv2d(
            1,
            self._output_dim,
            kernel_size=(self._time_patch_size, self._freq_patch_size),
            stride=(self._time_patch_size, self._freq_patch_size),
            bias=False,
        )
        num_freq_patches = max(1, int(input_feat_dim) // self._freq_patch_size)
        self.freq_pool_proj = nn.Linear(self._output_dim * num_freq_patches, self._output_dim)
        self.input_norm = nn.LayerNorm(self._output_dim)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                BEATsTransformerLayer(
                    d_model=self._output_dim,
                    num_heads=int(num_heads),
                    ffn_dim=int(ffn_dim),
                    dropout=float(dropout),
                )
                for _ in range(int(num_layers))
            ]
        )
        self.final_norm = nn.LayerNorm(self._output_dim)

        if pretrained_path and Path(pretrained_path).is_file():
            self._load_checkpoint(pretrained_path)

    def _load_checkpoint(self, path: str) -> None:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        state = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
        missing, unexpected = self.load_state_dict(state, strict=False)
        logger.info(
            "Loaded BEATs weights from %s (missing=%d, unexpected=%d)",
            path,
            len(missing),
            len(unexpected),
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def frame_rate(self) -> float:
        return self._frame_rate

    @property
    def input_type(self) -> str:
        return "fbank"

    def get_encoder_layers(self) -> Optional[nn.ModuleList]:
        return self.layers

    def get_final_norm(self) -> Optional[nn.Module]:
        return self.final_norm

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio_inputs: [B, T, F]
        b, t, f_dim = audio_inputs.shape
        rem_t = (-t) % self._time_patch_size
        rem_f = (-f_dim) % self._freq_patch_size
        if rem_t > 0 or rem_f > 0:
            audio_inputs = F.pad(audio_inputs, (0, rem_f, 0, rem_t), value=0.0)

        # [B, 1, T, F] -> [B, D, T_p, F_p]
        patched = self.patch_embed(audio_inputs.unsqueeze(1))
        _, d, t_p, f_p = patched.shape
        # Flatten frequency patches per time frame -> [B, T_p, D * F_p] -> [B, T_p, D]
        x = patched.permute(0, 2, 3, 1).contiguous().view(b, t_p, f_p * d)
        x = self.dropout(self.input_norm(self.freq_pool_proj(x)))

        feat_lens = ((audio_lens + self._time_patch_size - 1) // self._time_patch_size).clamp(
            min=1, max=t_p
        )
        pad_mask = make_pad_mask(feat_lens, max_len=t_p)

        for layer in self.layers:
            x = layer(x, pad_mask=pad_mask)
        x = self.final_norm(x)
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x, feat_lens
