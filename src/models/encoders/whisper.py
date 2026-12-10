"""HuggingFace Whisper Encoder wrapper with exact valid-frame slicing."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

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
        use_segment_embedding: bool = False,
        num_segments: int = 2,
        drop_ref_output: bool = False,
        torch_dtype: Optional[str] = None,
        input_feat_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        from transformers import WhisperConfig, WhisperModel
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        self.pad_to_30s = bool(pad_to_30s)
        self.use_segment_embedding = bool(use_segment_embedding)
        self.drop_ref_output = bool(drop_ref_output)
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

        # BERT-style learnable segment embedding (0 = ref enrollment frames, 1 = target/mix frames).
        # Zero-initialized so Stage-1 single-speaker ASR representations are completely unperturbed.
        self.segment_embedding: Optional[nn.Embedding] = None
        if self.use_segment_embedding:
            self.segment_embedding = nn.Embedding(int(num_segments), self._output_dim)
            nn.init.zeros_(self.segment_embedding.weight)
            if dtype is not None:
                self.segment_embedding = self.segment_embedding.to(dtype=dtype)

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

    def get_extra_trainable_modules(self) -> Tuple[nn.Module, ...]:
        if self.segment_embedding is not None:
            return (self.segment_embedding,)
        return ()

    @property
    def supports_segment_embedding(self) -> bool:
        return self.segment_embedding is not None

    def _run_conv_frontend(self, mel: torch.Tensor) -> torch.Tensor:
        """Run Whisper 2-layer convolutional stem ``[B, n_mels, T_in] -> [B, T_enc, D]``."""
        enc = self.encoder
        h = F.gelu(enc.conv1(mel))
        h = F.gelu(enc.conv2(h))
        return h.permute(0, 2, 1)

    def _run_transformer_blocks(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Add Whisper positional embeddings, pass through all Transformer layers, and apply final LayerNorm."""
        enc = self.encoder
        seq_len = hidden_states.shape[1]
        if seq_len > self._max_source_positions:
            hidden_states = hidden_states[:, : self._max_source_positions, :]
            seq_len = self._max_source_positions

        embed_pos = enc.embed_positions.weight[:seq_len].to(dtype=hidden_states.dtype)
        hidden_states = F.dropout(hidden_states + embed_pos, p=enc.dropout, training=self.training)

        use_grad_ckpt = bool(getattr(enc, "gradient_checkpointing", False)) and self.training
        for encoder_layer in enc.layers:
            if use_grad_ckpt:
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    encoder_layer,
                    hidden_states,
                    None,
                    None,
                    use_reentrant=False,
                )
            else:
                layer_outputs = encoder_layer(hidden_states, attention_mask=None, layer_head_mask=None)
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        return enc.layer_norm(hidden_states)

    def _forward_separate_conv_segments(
        self,
        mel: torch.Tensor,
        audio_lens: torch.Tensor,
        audio_segment_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Steps 1-5: Separate Conv1/Conv2 for ref & mix -> Segment Embeddings -> Time Concat -> Transformer.

        Guarantees 100% clean convolutional boundaries (zero kernel bleed across ref/mix junction and
        zero odd-frame stride misalignment). Optionally drops ref frames at output if ``drop_ref_output=True``.
        """
        assert self.segment_embedding is not None
        bsz, n_mels, cur_t = mel.shape
        device = mel.device
        dtype = mel.dtype
        max_input_frames = self._max_source_positions * 2

        ref_lens_in: List[int] = []
        mix_lens_in: List[int] = []
        for i in range(bsz):
            valid_i = min(int(audio_lens[i].item()), cur_t, max_input_frames)
            seg_i = audio_segment_ids[i, :valid_i]
            r_len = int((seg_i == 0).sum().item())
            m_len = max(0, valid_i - r_len)
            ref_lens_in.append(r_len)
            mix_lens_in.append(m_len)

        # Fast path when no sample in batch contains reference frames (e.g. pure single-speaker batch)
        if max(ref_lens_in) == 0:
            if self.pad_to_30s:
                mel_in = (
                    F.pad(mel, (0, max_input_frames - cur_t), value=0.0)
                    if cur_t < max_input_frames
                    else mel[:, :, :max_input_frames]
                )
            else:
                mel_in = mel[:, :, :max_input_frames]
            h_mix = self._run_conv_frontend(mel_in)
            e1 = self.segment_embedding.weight[1].to(dtype=h_mix.dtype)
            enc_out = self._run_transformer_blocks(h_mix + e1)
            clamped = audio_lens.clamp(min=1, max=max_input_frames)
            feat_lens = ((clamped + 1) // 2).clamp(min=1, max=enc_out.shape[1])
            max_valid = int(feat_lens.max().item())
            return enc_out[:, :max_valid, :].contiguous(), feat_lens

        # Step 1a: Batched Conv1+Conv2 strictly over ref slices -> h_ref + e_0
        ref_indices = [i for i, rl in enumerate(ref_lens_in) if rl > 0]
        max_ref_in = max(ref_lens_in[i] for i in ref_indices)
        ref_mel_batch = torch.zeros((len(ref_indices), n_mels, max_ref_in), dtype=dtype, device=device)
        for k, i in enumerate(ref_indices):
            rl = ref_lens_in[i]
            ref_mel_batch[k, :, :rl] = mel[i, :, :rl]
        h_ref_batch = self._run_conv_frontend(ref_mel_batch)  # [B_ref, T_ref_50hz, D]
        e0 = self.segment_embedding.weight[0].to(dtype=h_ref_batch.dtype)
        h_ref_batch = h_ref_batch + e0
        ref_pos_map = {i: k for k, i in enumerate(ref_indices)}

        # Step 1b: Batched Conv1+Conv2 strictly over mix slices -> h_mix + e_1
        mix_indices = [i for i, ml in enumerate(mix_lens_in) if ml > 0]
        h_mix_batch: Optional[torch.Tensor] = None
        mix_pos_map: Dict[int, int] = {}
        if mix_indices:
            max_mix_in = max(mix_lens_in[i] for i in mix_indices)
            mix_mel_batch = torch.zeros((len(mix_indices), n_mels, max_mix_in), dtype=dtype, device=device)
            for k, i in enumerate(mix_indices):
                rl = ref_lens_in[i]
                ml = mix_lens_in[i]
                mix_mel_batch[k, :, :ml] = mel[i, :, rl : rl + ml]
            h_mix_batch = self._run_conv_frontend(mix_mel_batch)  # [B_mix, T_mix_50hz, D]
            e1 = self.segment_embedding.weight[1].to(dtype=h_mix_batch.dtype)
            h_mix_batch = h_mix_batch + e1
            mix_pos_map = {i: k for k, i in enumerate(mix_indices)}

        # Step 2 & 3: Concatenate [h_ref, h_mix] cleanly along dim=1 (no <sep>, no silence)
        concat_list: List[torch.Tensor] = []
        t_ref_50hz: List[int] = []
        t_mix_50hz: List[int] = []
        total_50hz: List[int] = []

        for i in range(bsz):
            parts: List[torch.Tensor] = []
            tr = 0
            if i in ref_pos_map:
                tr = min((ref_lens_in[i] + 1) // 2, h_ref_batch.shape[1], self._max_source_positions)
                parts.append(h_ref_batch[ref_pos_map[i], :tr, :])

            tm = 0
            if i in mix_pos_map and h_mix_batch is not None:
                rem = max(0, self._max_source_positions - tr)
                tm = min((mix_lens_in[i] + 1) // 2, h_mix_batch.shape[1], rem)
                if tm > 0:
                    parts.append(h_mix_batch[mix_pos_map[i], :tm, :])

            if not parts:
                parts.append(torch.zeros((1, self._output_dim), dtype=h_ref_batch.dtype, device=device))
                tm = 1

            cat_i = torch.cat(parts, dim=0)
            concat_list.append(cat_i)
            t_ref_50hz.append(tr)
            t_mix_50hz.append(tm)
            total_50hz.append(int(cat_i.shape[0]))

        target_seq_len = self._max_source_positions if self.pad_to_30s else max(total_50hz)
        hidden_states = torch.zeros(
            (bsz, target_seq_len, self._output_dim), dtype=h_ref_batch.dtype, device=device
        )
        for i, cat_i in enumerate(concat_list):
            hidden_states[i, : cat_i.shape[0], :] = cat_i

        # Step 4: Positional encoding + full Transformer Encoder stack + LayerNorm
        enc_out = self._run_transformer_blocks(hidden_states)

        # Step 5 (Optional, off by default): Drop ref output frames and forward only purified mix frames
        if self.drop_ref_output:
            out_lens = [tm if tm > 0 else total_50hz[i] for i, tm in enumerate(t_mix_50hz)]
            max_mix_out = max(out_lens)
            feats = torch.zeros((bsz, max_mix_out, self._output_dim), dtype=enc_out.dtype, device=device)
            for i in range(bsz):
                if t_mix_50hz[i] > 0:
                    tr = t_ref_50hz[i]
                    tm = t_mix_50hz[i]
                    feats[i, :tm, :] = enc_out[i, tr : tr + tm, :]
                else:
                    feats[i, : total_50hz[i], :] = enc_out[i, : total_50hz[i], :]
            feat_lens = torch.tensor(out_lens, dtype=torch.long, device=device).clamp(min=1)
            return feats.contiguous(), feat_lens

        feat_lens = torch.tensor(total_50hz, dtype=torch.long, device=device).clamp(min=1)
        max_valid = int(feat_lens.max().item())
        return enc_out[:, :max_valid, :].contiguous(), feat_lens

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
        audio_segment_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio_inputs: [B, T_in, n_mels] -> Whisper expects [B, n_mels, T_in]
        target_dtype = self.encoder.conv1.weight.dtype
        mel = audio_inputs.transpose(1, 2).to(dtype=target_dtype)
        max_input_frames = self._max_source_positions * 2

        if self.segment_embedding is not None and audio_segment_ids is not None:
            return self._forward_separate_conv_segments(mel, audio_lens, audio_segment_ids)

        clamped_lens = audio_lens.clamp(min=1, max=max_input_frames)
        # Conv2 uses kernel=3, stride=2, padding=1 -> out_len = (in_len + 1) // 2
        feat_lens = ((clamped_lens + 1) // 2).clamp(min=1, max=self._max_source_positions)

        if self.pad_to_30s:
            cur_t = mel.shape[-1]
            if cur_t < max_input_frames:
                mel = F.pad(mel, (0, max_input_frames - cur_t), value=0.0)
            elif cur_t > max_input_frames:
                mel = mel[:, :, :max_input_frames]
            if self.segment_embedding is not None:
                h = self._run_conv_frontend(mel)
                e1 = self.segment_embedding.weight[1].to(dtype=h.dtype)
                enc_out = self._run_transformer_blocks(h + e1)
            else:
                enc_out = self.encoder(input_features=mel).last_hidden_state
            # Slice away 30s tail padding immediately so Adaptor/LLM only see real batch frames
            max_valid = int(feat_lens.max().item())
            feats = enc_out[:, :max_valid, :].contiguous()
        else:
            if mel.shape[-1] > max_input_frames:
                mel = mel[:, :, :max_input_frames]
            h = self._run_conv_frontend(mel)
            if self.segment_embedding is not None:
                e1 = self.segment_embedding.weight[1].to(dtype=h.dtype)
                h = h + e1
            feats = self._run_transformer_blocks(h)
            feat_lens = feat_lens.clamp(max=feats.shape[1])

        return feats, feat_lens
