"""Base abstract contract for all Audio Encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn as nn


def make_pad_mask(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    """Create a boolean padding mask of shape ``[B, T]`` where ``True`` marks padded positions."""
    batch_max = int(lengths.max().item()) if max_len is None else int(max_len)
    seq_range = torch.arange(batch_max, device=lengths.device).unsqueeze(0)
    return seq_range >= lengths.unsqueeze(1)


class BaseAudioEncoder(nn.Module, ABC):
    """Unified acoustic encoder interface decoupling input modality and downsampling from Adaptor/LLM."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Feature dimension of encoder output representations (``D_enc``)."""

    @property
    @abstractmethod
    def frame_rate(self) -> float:
        """Output frame rate in Hz (e.g., 25.0 for 4x Conformer, 50.0 for Whisper/WavLM)."""

    @property
    def input_type(self) -> str:
        """Expected input modality: ``'fbank'``, ``'whisper_mel'``, or ``'waveform'``."""
        return "fbank"

    def get_encoder_layers(self) -> Optional[nn.ModuleList]:
        """Return ordered encoder blocks to support ``freeze.encoder_unfreeze_last_n``."""
        return None

    def get_final_norm(self) -> Optional[nn.Module]:
        """Return final normalization module (unfrozen alongside top blocks when partially unfrozen)."""
        return None

    def get_extra_trainable_modules(self) -> Tuple[nn.Module, ...]:
        """Return auxiliary trainable modules (e.g., segment embeddings) unfrozen alongside top layers."""
        return ()

    @property
    def supports_segment_embedding(self) -> bool:
        """Whether this encoder accepts frame-level ``audio_segment_ids`` (0=ref, 1=mix)."""
        return False

    @abstractmethod
    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode acoustic inputs into frame-level representations.

        Args:
            audio_inputs: ``[B, T_in, D_in]`` (Fbank/Mel) or ``[B, T_wav]`` (raw waveform).
            audio_lens: ``[B]`` valid input length per utterance.

        Returns:
            feats: ``[B, T_enc, D_enc]`` encoded acoustic features.
            feat_lens: ``[B]`` valid output frame count per utterance after subsampling.
        """
