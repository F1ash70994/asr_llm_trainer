"""Conformer / FastConformer audio encoder supporting Builtin PyTorch, NeMo, FunASR, and Wenet."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import ENCODER_REGISTRY
from src.models.encoders.base import BaseAudioEncoder, make_pad_mask

logger = logging.getLogger(__name__)


class Conv2dSubsampling(nn.Module):
    """2D convolutional subsampling (4x or 8x) matching FastConformer / Wenet frame lengths."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        subsampling_factor: int = 4,
        conv_channels: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if subsampling_factor not in {4, 8}:
            raise ValueError(f"Conv2dSubsampling supports factor 4 or 8, got {subsampling_factor}.")
        self.subsampling_factor = subsampling_factor
        self.num_stages = int(math.log2(subsampling_factor))

        layers: list[nn.Module] = []
        in_ch = 1
        cur_freq = in_dim
        for _ in range(self.num_stages):
            layers.append(nn.Conv2d(in_ch, conv_channels, kernel_size=3, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(conv_channels))
            layers.append(nn.SiLU(inplace=True))
            in_ch = conv_channels
            cur_freq = (cur_freq + 1) // 2

        self.conv = nn.Sequential(*layers)
        self.out_proj = nn.Linear(conv_channels * cur_freq, out_dim)
        self.dropout = nn.Dropout(dropout)

    def compute_output_lens(self, lengths: torch.Tensor) -> torch.Tensor:
        out = lengths
        for _ in range(self.num_stages):
            out = (out + 1) // 2
        return out.clamp(min=1)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, F] -> [B, 1, T, F]
        out = self.conv(x.unsqueeze(1))
        b, c, t_out, f_out = out.shape
        out = out.transpose(1, 2).contiguous().view(b, t_out, c * f_out)
        out = self.dropout(self.out_proj(out))
        out_lens = self.compute_output_lens(lengths).clamp(max=t_out)
        return out, out_lens


class FeedForwardModule(nn.Module):
    """Macaron-style Conformer feed-forward sub-block."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.act = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.dropout1(self.act(self.linear1(h)))
        return self.dropout2(self.linear2(h))


class MultiHeadSelfAttentionModule(nn.Module):
    """Multi-head self-attention leveraging PyTorch SDPA (FlashAttention kernel on H200)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = float(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm(x)
        qkv = self.qkv_proj(h).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask: Optional[torch.Tensor] = None
        if pad_mask is not None:
            # SDPA boolean mask: True means attend, False means mask out
            valid_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            attn_mask = valid_mask.expand(b, 1, t, t)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        return self.out_dropout(self.out_proj(attn_out))


class ConformerConvModule(nn.Module):
    """Depthwise-separable Conformer convolution module with BatchNorm1d and exact length masking."""

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"Conformer conv kernel_size must be odd, got {kernel_size}.")
        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)  # [B, D, T]
        h = F.glu(self.pointwise1(h), dim=1)
        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(1), 0.0)
        h = self.depthwise(h)
        h = self.act(self.batch_norm(h))
        h = self.dropout(self.pointwise2(h)).transpose(1, 2)
        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return h


class ConformerBlock(nn.Module):
    """Standard Conformer layer: 0.5 FFN -> MHSA -> Conv -> 0.5 FFN -> LayerNorm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.mhsa = MultiHeadSelfAttentionModule(d_model, num_heads, dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa(x, pad_mask=pad_mask)
        x = x + self.conv(x, pad_mask=pad_mask)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


@ENCODER_REGISTRY.register("conformer", aliases=["fastconformer"])
class ConformerEncoder(BaseAudioEncoder):
    """Conformer / FastConformer encoder supporting native PyTorch and NeMo/FunASR/Wenet weights."""

    def __init__(
        self,
        *,
        pretrained_path: Optional[str] = None,
        backend: str = "builtin",
        input_feat_dim: int = 80,
        output_dim: int = 512,
        subsampling_factor: int = 4,
        num_layers: int = 12,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        input_frame_rate: float = 100.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._output_dim = int(output_dim)
        self._subsampling_factor = int(subsampling_factor)
        self._frame_rate = float(input_frame_rate) / float(self._subsampling_factor)
        self.backend = backend.lower()
        self.pretrained_path = pretrained_path
        self.external_encoder: Optional[nn.Module] = None

        if self.backend == "builtin":
            self.subsampling = Conv2dSubsampling(
                in_dim=int(input_feat_dim),
                out_dim=self._output_dim,
                subsampling_factor=self._subsampling_factor,
                dropout=dropout,
            )
            self.layers = nn.ModuleList(
                [
                    ConformerBlock(
                        d_model=self._output_dim,
                        num_heads=int(num_heads),
                        ffn_dim=int(ffn_dim),
                        conv_kernel_size=int(conv_kernel_size),
                        dropout=float(dropout),
                    )
                    for _ in range(int(num_layers))
                ]
            )
            self.final_norm = nn.LayerNorm(self._output_dim)
            if pretrained_path and Path(pretrained_path).is_file():
                self._load_builtin_checkpoint(pretrained_path)
        elif self.backend == "nemo":
            self._init_nemo_backend(pretrained_path)
        elif self.backend == "funasr":
            self._init_funasr_backend(pretrained_path)
        elif self.backend == "wenet":
            self._init_wenet_backend(pretrained_path)
        else:
            raise ValueError(
                f"Unsupported Conformer backend '{backend}'. "
                "Expected 'builtin', 'nemo', 'funasr', or 'wenet'."
            )

    def _load_builtin_checkpoint(self, path: str) -> None:
        ckpt_path = Path(path)
        if ckpt_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(ckpt_path), device="cpu")
        else:
            raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            state = raw.get("state_dict", raw.get("encoder", raw)) if isinstance(raw, dict) else raw
        missing, unexpected = self.load_state_dict(state, strict=False)
        logger.info(
            "Loaded builtin Conformer checkpoint from %s (missing=%d, unexpected=%d)",
            ckpt_path,
            len(missing),
            len(unexpected),
        )

    def _init_nemo_backend(self, pretrained_path: Optional[str]) -> None:
        if not pretrained_path:
            raise ValueError("Conformer backend='nemo' requires 'pretrained_path'.")
        try:
            import nemo.collections.asr as nemo_asr
        except ImportError as exc:
            raise ImportError(
                "backend='nemo' requires `nemo_toolkit[asr]`. Install it on your Linux training server."
            ) from exc

        if Path(pretrained_path).is_file() and pretrained_path.endswith(".nemo"):
            asr_model = nemo_asr.models.ASRModel.restore_from(pretrained_path, map_location="cpu")
        else:
            asr_model = nemo_asr.models.ASRModel.from_pretrained(pretrained_path, map_location="cpu")
        self.external_encoder = asr_model.encoder
        if hasattr(self.external_encoder, "d_model"):
            self._output_dim = int(self.external_encoder.d_model)

    def _init_funasr_backend(self, pretrained_path: Optional[str]) -> None:
        if not pretrained_path:
            raise ValueError("Conformer backend='funasr' requires 'pretrained_path'.")
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ImportError(
                "backend='funasr' requires `funasr`. Install it on your Linux training server."
            ) from exc

        model_wrapper = AutoModel(model=pretrained_path, disable_update=True)
        self.external_encoder = model_wrapper.model.encoder

    def _init_wenet_backend(self, pretrained_path: Optional[str]) -> None:
        if not pretrained_path:
            raise ValueError("Conformer backend='wenet' requires 'pretrained_path'.")
        ckpt_path = Path(pretrained_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Wenet encoder checkpoint not found: {ckpt_path}")
        self.external_encoder = torch.jit.load(str(ckpt_path), map_location="cpu")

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
        if self.backend == "builtin":
            return self.layers
        if self.external_encoder is not None:
            for attr in ("layers", "encoders", "blocks"):
                candidate = getattr(self.external_encoder, attr, None)
                if isinstance(candidate, nn.ModuleList):
                    return candidate
        return None

    def get_final_norm(self) -> Optional[nn.Module]:
        if self.backend == "builtin":
            return self.final_norm
        if self.external_encoder is not None:
            for attr in ("final_norm", "after_norm", "norm"):
                candidate = getattr(self.external_encoder, attr, None)
                if isinstance(candidate, nn.Module):
                    return candidate
        return None

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.backend == "builtin":
            x, feat_lens = self.subsampling(audio_inputs, audio_lens)
            pad_mask = make_pad_mask(feat_lens, max_len=x.shape[1])
            for layer in self.layers:
                x = layer(x, pad_mask=pad_mask)
            x = self.final_norm(x)
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
            return x, feat_lens

        assert self.external_encoder is not None
        if self.backend == "nemo":
            # NeMo ConformerEncoder expects audio_signal: [B, D, T], length: [B]
            encoded, encoded_len = self.external_encoder(
                audio_signal=audio_inputs.transpose(1, 2),
                length=audio_lens,
            )
            return encoded.transpose(1, 2).contiguous(), encoded_len.long()

        if self.backend == "funasr":
            encoded, encoded_len, _ = self.external_encoder(audio_inputs, audio_lens)
            return encoded, encoded_len.long()

        # Wenet TorchScript encoder returns (xs, masks)
        encoded, masks = self.external_encoder(audio_inputs, audio_lens)
        feat_lens = masks.squeeze(1).sum(dim=-1).long()
        return encoded, feat_lens
