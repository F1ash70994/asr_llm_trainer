"""HuggingFace WavLM / HuBERT raw-waveform audio encoder with optional learnable layer aggregation."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.registry import ENCODER_REGISTRY
from src.models.encoders.base import BaseAudioEncoder, make_pad_mask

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


@ENCODER_REGISTRY.register("wavlm", aliases=["hubert"])
class WavLMHubertEncoder(BaseAudioEncoder):
    """Wraps HuggingFace ``WavLMModel`` or ``HubertModel`` taking 16kHz raw waveforms ``[B, T_wav]``."""

    def __init__(
        self,
        *,
        pretrained_path: Optional[str] = "microsoft/wavlm-large",
        model_type: str = "wavlm",
        model_config: Optional[Dict[str, Any]] = None,
        use_weighted_layer_sum: bool = False,
        torch_dtype: Optional[str] = None,
        output_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, HubertConfig, HubertModel, WavLMConfig, WavLMModel

        self.use_weighted_layer_sum = bool(use_weighted_layer_sum)
        dtype = _resolve_dtype(torch_dtype)

        if model_config is not None:
            if model_type.lower() == "hubert":
                self.model = HubertModel(HubertConfig(**model_config))
            else:
                self.model = WavLMModel(WavLMConfig(**model_config))
            if dtype is not None:
                self.model = self.model.to(dtype=dtype)
        else:
            if not pretrained_path:
                raise ValueError("WavLMHubertEncoder requires 'pretrained_path' or 'model_config'.")
            load_kwargs: Dict[str, Any] = {}
            if dtype is not None:
                load_kwargs["torch_dtype"] = dtype
            self.model = AutoModel.from_pretrained(pretrained_path, **load_kwargs)

        self._output_dim = int(self.model.config.hidden_size)
        num_layers = int(self.model.config.num_hidden_layers) + 1
        if self.use_weighted_layer_sum:
            self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        else:
            self.layer_weights = None

        if output_dim is not None and int(output_dim) != self._output_dim:
            logger.warning(
                "WavLM/HuBERT config output_dim=%d differs from hidden_size=%d; using %d.",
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
        return "waveform"

    def get_encoder_layers(self) -> Optional[nn.ModuleList]:
        return self.model.encoder.layers

    def get_final_norm(self) -> Optional[nn.Module]:
        return getattr(self.model.encoder, "layer_norm", None)

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio_inputs: [B, T_wav]
        if audio_inputs.dim() == 3 and audio_inputs.shape[-1] == 1:
            audio_inputs = audio_inputs.squeeze(-1)

        param_dtype = next(self.model.parameters()).dtype
        waveforms = audio_inputs.to(dtype=param_dtype)

        pad_mask = make_pad_mask(audio_lens, max_len=waveforms.shape[1])
        attention_mask = (~pad_mask).long()

        outputs = self.model(
            input_values=waveforms,
            attention_mask=attention_mask,
            output_hidden_states=self.use_weighted_layer_sum,
            return_dict=True,
        )

        if self.use_weighted_layer_sum and self.layer_weights is not None:
            stacked = torch.stack(outputs.hidden_states, dim=0)  # [L, B, T, D]
            weights = F.softmax(self.layer_weights, dim=0).to(dtype=stacked.dtype)
            feats = (stacked * weights.view(-1, 1, 1, 1)).sum(dim=0)
        else:
            feats = outputs.last_hidden_state

        feat_lens = self.model._get_feat_extract_output_lengths(audio_lens).long()
        feat_lens = feat_lens.clamp(min=1, max=feats.shape[1])
        return feats, feat_lens
