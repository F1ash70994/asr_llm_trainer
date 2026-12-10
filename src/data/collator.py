"""Dynamic padding collator with <audio> placeholder alignment and strict -100 label masking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from src.data.datasets.base import AudioSample
from src.inference.prompt_builder import IGNORE_INDEX, PromptBuilder


def identity_collate(samples: List[AudioSample]) -> List[AudioSample]:
    """Pass-through collate returning raw ``AudioSample`` objects (for evaluation and GRPO rollouts)."""
    return samples


class AudioLLMCollator:
    """Collates variable-length ``AudioSample`` lists into padded training or inference batches.

    Guarantees:
        - Dynamic padding of audio features (``[B, max_T_in, D]`` for Fbank/Mel or ``[B, max_T_wav]``
          for raw waveforms) accompanied by exact ``audio_lens`` (``[B]``).
        - Uses ``PromptBuilder`` (shared with ``AudioLLMPredictor``) so training and inference
          templates, special tokens, and Qwen3 ``enable_thinking`` prefixes are 100% identical.
        - Masks System prompt, User prompt, ``<audio>`` placeholder, Assistant prefix, and padding
          tokens with ``-100`` in ``labels``.
    """

    def __init__(
        self,
        prompt_builder: PromptBuilder,
        *,
        pad_token_id: int = 0,
        mode: str = "train",
        max_text_length: Optional[int] = None,
    ) -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(f"AudioLLMCollator mode must be 'train' or 'eval', got '{mode}'.")
        self.prompt_builder = prompt_builder
        self.pad_token_id = int(pad_token_id)
        self.mode = mode
        self.max_text_length = int(max_text_length) if max_text_length is not None else None

    @staticmethod
    def _collate_audio(
        samples: Sequence[AudioSample],
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        first_feat = samples[0].audio_features
        audio_lens = torch.tensor(
            [int(s.audio_features.shape[0]) if s.include_audio else 0 for s in samples],
            dtype=torch.long,
        )
        max_len = max(int(s.audio_features.shape[0]) for s in samples)

        if first_feat.dim() == 1:
            # Raw waveform [B, max_T_wav]
            padded = torch.zeros((len(samples), max_len), dtype=first_feat.dtype)
            for i, s in enumerate(samples):
                t = s.audio_features.shape[0]
                if t > 0:
                    padded[i, :t] = s.audio_features
        elif first_feat.dim() == 2:
            # Spectrogram / Fbank [B, max_T_in, D]
            feat_dim = first_feat.shape[1]
            padded = torch.zeros((len(samples), max_len, feat_dim), dtype=first_feat.dtype)
            for i, s in enumerate(samples):
                t = s.audio_features.shape[0]
                if t > 0:
                    padded[i, :t, :] = s.audio_features
        else:
            raise ValueError(
                f"Expected 1D waveform or 2D spectrogram audio features, got shape {first_feat.shape}"
            )

        has_seg_ids = any(s.audio_segment_ids is not None for s in samples)
        padded_seg_ids: Optional[torch.Tensor] = None
        if has_seg_ids:
            # Default fill = 1 (target/mix frames); ref frames carry 0.
            padded_seg_ids = torch.ones((len(samples), max_len), dtype=torch.long)
            for i, s in enumerate(samples):
                if s.audio_segment_ids is not None:
                    seg_t = min(int(s.audio_segment_ids.shape[0]), max_len)
                    if seg_t > 0:
                        padded_seg_ids[i, :seg_t] = s.audio_segment_ids[:seg_t].long()

        return padded, audio_lens, padded_seg_ids

    def __call__(self, samples: Sequence[AudioSample]) -> Dict[str, Any]:
        if not samples:
            raise ValueError("Cannot collate an empty batch.")

        audio_inputs, audio_lens, audio_segment_ids = self._collate_audio(samples)
        durations = torch.tensor([float(s.duration) for s in samples], dtype=torch.float32)

        input_id_seqs: List[List[int]] = []
        label_seqs: List[List[int]] = []

        for s in samples:
            if self.mode == "train":
                built = self.prompt_builder.build_training_example(
                    prompt=s.prompt,
                    target=s.target,
                    system_prompt=s.system_prompt,
                    include_audio=s.include_audio,
                )
                ids = built["input_ids"]
                labs = built["labels"]
                if self.max_text_length is not None and len(ids) > self.max_text_length:
                    ids = ids[: self.max_text_length]
                    labs = labs[: self.max_text_length]
                input_id_seqs.append(ids)
                label_seqs.append(labs)
            else:
                ids = self.prompt_builder.build_inference_prompt(
                    prompt=s.prompt,
                    system_prompt=s.system_prompt,
                    include_audio=s.include_audio,
                )
                if self.max_text_length is not None and len(ids) > self.max_text_length:
                    ids = ids[: self.max_text_length]
                input_id_seqs.append(ids)

        batch_size = len(samples)
        max_text_len = max(len(seq) for seq in input_id_seqs)

        input_ids = torch.full((batch_size, max_text_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_text_len), dtype=torch.long)

        for i, seq in enumerate(input_id_seqs):
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :seq_len] = 1

        batch: Dict[str, Any] = {
            "ids": [s.id for s in samples],
            "audio_inputs": audio_inputs,
            "audio_lens": audio_lens,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "durations": durations,
            "prompts": [s.prompt for s in samples],
            "targets": [s.target for s in samples],
            "audio_paths": [s.audio_path for s in samples],
        }
        if audio_segment_ids is not None:
            batch["audio_segment_ids"] = audio_segment_ids

        if self.mode == "train":
            labels = torch.full((batch_size, max_text_len), IGNORE_INDEX, dtype=torch.long)
            for i, lab in enumerate(label_seqs):
                labels[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
            batch["labels"] = labels

        return batch
