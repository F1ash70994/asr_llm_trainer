"""Q-Former cross-attention compressor (global fixed-length or SALMONN-style windowed compression)."""

from __future__ import annotations

from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import ADAPTOR_REGISTRY
from src.models.adaptors.base import BaseAdaptor
from src.models.encoders.base import make_pad_mask


class QFormerLayer(nn.Module):
    """Single Q-Former layer: query self-attention -> cross-attention to audio -> FFN."""

    def __init__(self, hidden_dim: int, num_heads: int, ffn_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        audio_kv: torch.Tensor,
        audio_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        q_norm = self.self_norm(queries)
        sa_out, _ = self.self_attn(q_norm, q_norm, q_norm, need_weights=False)
        queries = queries + self.drop(sa_out)

        q_cross = self.cross_norm(queries)
        ca_out, _ = self.cross_attn(
            q_cross,
            audio_kv,
            audio_kv,
            key_padding_mask=audio_key_padding_mask,
            need_weights=False,
        )
        queries = queries + self.drop(ca_out)
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


@ADAPTOR_REGISTRY.register("qformer")
class QFormerAdaptor(BaseAdaptor):
    """Compresses variable-length acoustic sequences into fixed or windowed learnable query tokens.

    - Global mode (``window_frames <= 0``): outputs exactly ``num_queries`` tokens per clip,
      keeping LLM memory constant even for long (>30s) audio clips.
    - Windowed mode (``window_frames > 0``): splits encoder frames into contiguous windows of
      ``window_frames`` and extracts ``num_queries`` tokens per window (SALMONN-style).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 768,
        num_queries: int = 64,
        num_layers: int = 2,
        num_heads: int = 12,
        window_frames: int = 0,
        dropout: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._in_dim = int(in_dim)
        self._out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.window_frames = int(window_frames)

        self.in_proj = (
            nn.Linear(self._in_dim, self.hidden_dim)
            if self._in_dim != self.hidden_dim
            else nn.Identity()
        )
        self.audio_norm = nn.LayerNorm(self.hidden_dim)
        self.query_tokens = nn.Parameter(torch.randn(1, self.num_queries, self.hidden_dim) * 0.02)
        self.layers = nn.ModuleList(
            [
                QFormerLayer(self.hidden_dim, int(num_heads), dropout=float(dropout))
                for _ in range(int(num_layers))
            ]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self._out_dim)

    @property
    def in_dim(self) -> int:
        return self._in_dim

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def downsample_rate(self) -> int:
        if self.window_frames > 0:
            return max(1, self.window_frames // max(self.num_queries, 1))
        return 1

    def _run_qformer(
        self,
        audio_kv: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        b = audio_kv.shape[0]
        # Guard against all-True padding masks (e.g., empty trailing windows) to avoid NaN in softmax
        all_masked = key_padding_mask.all(dim=1)
        safe_mask = key_padding_mask.clone()
        if all_masked.any():
            safe_mask[all_masked, 0] = False

        queries = self.query_tokens.expand(b, -1, -1)
        for layer in self.layers:
            queries = layer(queries, audio_kv, safe_mask)
        out = self.out_proj(self.out_norm(queries))
        if all_masked.any():
            out = out.masked_fill(all_masked.view(b, 1, 1), 0.0)
        return out

    def forward(
        self,
        feats: torch.Tensor,
        feat_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = feats.shape
        cur_lens = feat_lens.long().clamp(min=1, max=t)
        audio_kv = self.audio_norm(self.in_proj(feats))

        if self.window_frames <= 0:
            key_pad_mask = make_pad_mask(cur_lens, max_len=t)
            embeds = self._run_qformer(audio_kv, key_pad_mask)
            embed_lens = torch.full((b,), self.num_queries, dtype=torch.long, device=feats.device)
            return embeds, embed_lens

        # Windowed Q-Former: reshape [B, num_win * W, H] -> [B * num_win, W, H]
        w = self.window_frames
        rem = (-t) % w
        if rem > 0:
            audio_kv = F.pad(audio_kv, (0, 0, 0, rem), value=0.0)
        num_windows = audio_kv.shape[1] // w

        full_pad_mask = make_pad_mask(cur_lens, max_len=num_windows * w)
        win_kv = audio_kv.view(b * num_windows, w, self.hidden_dim)
        win_mask = full_pad_mask.view(b * num_windows, w)

        win_embeds = self._run_qformer(win_kv, win_mask)  # [B * num_win, Q, D_out]
        embeds = win_embeds.view(b, num_windows * self.num_queries, self._out_dim)

        num_valid_windows = ((cur_lens + w - 1) // w).clamp(min=1, max=num_windows)
        embed_lens = num_valid_windows * self.num_queries
        out_pad_mask = make_pad_mask(embed_lens, max_len=embeds.shape[1])
        embeds = embeds.masked_fill(out_pad_mask.unsqueeze(-1), 0.0)
        return embeds, embed_lens
