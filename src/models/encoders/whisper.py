"""HuggingFace Whisper Encoder wrapper with exact valid-frame slicing."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import ENCODER_REGISTRY
from src.models.encoders.base import BaseAudioEncoder

logger = logging.getLogger(__name__)


def _resolve_dtype(dtype_str: Optional[str]) -> Optional[torch.dtype]:
    if dtype_str is None:
        return None
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(str(dtype_str).lower())


@ENCODER_REGISTRY.register("whisper")
class WhisperAudioEncoder(BaseAudioEncoder):
    """Wraps HuggingFace ``WhisperModel.encoder`` under the unified ``BaseAudioEncoder`` contract.

    Expects Log-Mel spectrogram inputs of shape ``[B, T_in, n_mels]`` (100Hz) and outputs
    50Hz acoustic representations ``[B, T_enc, d_model]`` sliced to the batch's actual valid
    frame length so zero 30s padding frames are wasted in Adaptor/LLM.
    """

    def __init__(
        self,
        *,
        pretrained_path: Optional[str] = "openai/whisper-large-v3",
        model_config: Optional[Dict[str, Any]] = None,
        pad_to_30s: bool = True,
        torch_dtype: Optional[str] = None,
        input_feat_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        from transformers import WhisperConfig, WhisperModel
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        self.pad_to_30s = bool(pad_to_30s)
        dtype = _resolve_dtype(torch_dtype)

        if model_config is not None:
            cfg = WhisperConfig(**model_config)
            self.encoder = WhisperEncoder(cfg)
        else:
            if not pretrained_path:
                raise ValueError("WhisperAudioEncoder requires 'pretrained_path' or 'model_config'.")
            load_kwargs: Dict[str, Any] = {}
            if dtype is not None:
                load_kwargs["torch_dtype"] = dtype
            whisper = WhisperModel.from_pretrained(pretrained_path, **load_kwargs)
            self.encoder = whisper.encoder

        if dtype is not None and model_config is not None:
            self.encoder = self.encoder.to(dtype=dtype)

        self._output_dim = int(self.encoder.config.d_model)
        self._num_mel_bins = int(self.encoder.config.num_mel_bins)
        self._max_source_positions = int(self.encoder.config.max_source_positions)

        if output_dim is not None and int(output_dim) != self._output_dim:
            logger.warning(
                "Whisper config output_dim=%d differs from model d_model=%d; using %d.",
                output_dim,
                self._output_dim,
                self._output_dim,
            )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def frame_rate(self) -> float:
        return 50.0

    @property
    def input_type(self) -> str:
        return "whisper_mel"

    def get_encoder_layers(self) -> Optional[nn.ModuleList]:
        return self.encoder.layers

    def get_final_norm(self) -> Optional[nn.Module]:
        return getattr(self.encoder, "layer_norm", None)

    def _forward_dynamic_length(self, mel: torch.Tensor) -> torch.Tensor:
        """Run Whisper encoder without forcing 30s padding by slicing learned positional embeddings."""
        enc = self.encoder
        inputs_embeds = F.gelu(enc.conv1(mel))
        inputs_embeds = F.gelu(enc.conv2(inputs_embeds))
        inputs_embeds = inputs_embeds.permute(0, 2, 1)  # [B, T_enc, D]

        seq_len = inputs_embeds.shape[1]
        if seq_len > self._max_source_positions:
            inputs_embeds = inputs_embeds[:, : self._max_source_positions, :]
            seq_len = self._max_source_positions

        embed_pos = enc.embed_positions.weight[:seq_len]
        hidden_states = F.dropout(inputs_embeds + embed_pos, p=enc.dropout, training=self.training)

        for encoder_layer in enc.layers:
            layer_outputs = encoder_layer(hidden_states, attention_mask=None, layer_head_mask=None)
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        return enc.layer_norm(hidden_states)

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio_inputs: [B, T_in, n_mels] -> Whisper expects [B, n_mels, T_in]
        target_dtype = self.encoder.conv1.weight.dtype
        mel = audio_inputs.transpose(1, 2).to(dtype=target_dtype)
        max_input_frames = self._max_source_positions * 2

        clamped_lens = audio_lens.clamp(min=1, max=max_input_frames)
        # Conv2 uses kernel=3, stride=2, padding=1 -> out_len = (in_len + 1) // 2
        feat_lens = ((clamped_lens + 1) // 2).clamp(min=1, max=self._max_source_positions)

        if self.pad_to_30s:
            cur_t = mel.shape[-1]
            if cur_t < max_input_frames:
                mel = F.pad(mel, (0, max_input_frames - cur_t), value=0.0)
            elif cur_t > max_input_frames:
                mel = mel[:, :, :max_input_frames]
            enc_out = self.encoder(input_features=mel).last_hidden_state
            # Slice away 30s tail padding immediately so Adaptor/LLM only see real batch frames
            max_valid = int(feat_lens.max().item())
            feats = enc_out[:, :max_valid, :].contiguous()
        else:
            if mel.shape[-1] > max_input_frames:
                mel = mel[:, :, :max_input_frames]
            feats = self._forward_dynamic_length(mel)
            feat_lens = feat_lens.clamp(max=feats.shape[1])

        return feats, feat_lens
