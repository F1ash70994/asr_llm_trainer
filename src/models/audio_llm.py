"""Top-level AudioLLM assembling Audio Encoder + Adaptor + LLM with 3-layer freeze protection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from src.core.constants import AUDIO_TOKEN_INDEX, IGNORE_INDEX
from src.core.registry import ADAPTOR_REGISTRY, ENCODER_REGISTRY, LLM_REGISTRY
from src.models.adaptors.base import BaseAdaptor
from src.models.encoders.base import BaseAudioEncoder
from src.models.llms.base import BaseLLM

logger = logging.getLogger(__name__)


@dataclass
class AudioLLMOutput:
    """Structured forward output of AudioLLM."""

    loss: Optional[torch.Tensor]
    logits: torch.Tensor
    num_audio_tokens: int
    num_loss_tokens: int
    merged_seq_len: int


class AudioLLM(nn.Module):
    """End-to-end Audio Encoder + Adaptor + LLM architecture.

    Implements the three-layer freeze protection policy (Design Doc Section 4.3):
        1. Recursive ``requires_grad`` configuration with ``encoder_unfreeze_last_n`` partial
           unfreezing and PEFT LoRA injection.
        2. Overridden ``train(mode)`` locking completely frozen submodules (and frozen lower
           encoder blocks under partial unfreezing) strictly in ``.eval()`` so BatchNorm running
           statistics and Dropout never drift.
        3. ``torch.no_grad()`` forward graph isolation when the encoder is completely frozen,
           eliminating encoder activation memory overhead during backward passes.
    """

    def __init__(
        self,
        encoder: BaseAudioEncoder,
        adaptor: BaseAdaptor,
        llm: BaseLLM,
        *,
        freeze_cfg: Optional[Mapping[str, Any]] = None,
        lora_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.adaptor = adaptor
        self.llm = llm

        self._validate_dimensions()

        self.freeze_cfg: Dict[str, Any] = dict(freeze_cfg or {})
        self.lora_cfg: Dict[str, Any] = dict(lora_cfg or {})

        self._encoder_fully_frozen: bool = False
        self._encoder_unfreeze_last_n: int = 0
        self._adaptor_fully_frozen: bool = False
        self._llm_fully_frozen: bool = False

        if freeze_cfg is not None:
            self.apply_freeze_policy(self.freeze_cfg, self.lora_cfg)

    def _validate_dimensions(self) -> None:
        if self.encoder.output_dim != self.adaptor.in_dim:
            raise ValueError(
                f"Encoder/Adaptor dimension mismatch: encoder.output_dim={self.encoder.output_dim} "
                f"!= adaptor.in_dim={self.adaptor.in_dim}."
            )
        if self.adaptor.out_dim != self.llm.hidden_size:
            raise ValueError(
                f"Adaptor/LLM dimension mismatch: adaptor.out_dim={self.adaptor.out_dim} "
                f"!= llm.hidden_size={self.llm.hidden_size}."
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], *, tokenizer: Any = None) -> "AudioLLM":
        """Build an ``AudioLLM`` from merged YAML configuration (modular registry or bundled SALM)."""
        model_cfg = cfg["model"]
        model_type = str(model_cfg.get("type", "modular")).lower()
        if model_type in {"canary_salm", "nemo_salm", "salm"}:
            from src.models.canary_salm import build_canary_salm_audio_llm

            return build_canary_salm_audio_llm(cfg, tokenizer=tokenizer)

        # Ensure all built-in components are registered before lookup
        import src.models.adaptors  # noqa: F401
        import src.models.encoders  # noqa: F401
        import src.models.llms  # noqa: F401

        encoder = ENCODER_REGISTRY.build(model_cfg["encoder"])
        adaptor = ADAPTOR_REGISTRY.build(model_cfg["adaptor"])

        llm_extra: Dict[str, Any] = {}
        if tokenizer is not None:
            llm_extra["tokenizer"] = tokenizer
        llm = LLM_REGISTRY.build(model_cfg["llm"], **llm_extra)

        return cls(
            encoder=encoder,
            adaptor=adaptor,
            llm=llm,
            freeze_cfg=cfg.get("freeze"),
            lora_cfg=cfg.get("lora"),
        )

    @staticmethod
    def _set_requires_grad(module: nn.Module, flag: bool) -> None:
        for param in module.parameters():
            param.requires_grad = flag

    def apply_freeze_policy(
        self,
        freeze_cfg: Mapping[str, Any],
        lora_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Apply declarative module freeze policy, partial encoder unfreezing, and LLM LoRA."""
        self.freeze_cfg = dict(freeze_cfg)
        if lora_cfg is not None:
            self.lora_cfg = dict(lora_cfg)

        freeze_encoder = bool(self.freeze_cfg.get("encoder", True))
        unfreeze_last_n = int(self.freeze_cfg.get("encoder_unfreeze_last_n", 0))
        freeze_adaptor = bool(self.freeze_cfg.get("adaptor", False))
        freeze_llm = bool(self.freeze_cfg.get("llm", True))
        freeze_llm_lora = bool(self.freeze_cfg.get("llm_lora", True))
        train_lora = not freeze_llm_lora

        # 1. Encoder freeze / partial unfreeze
        if freeze_encoder:
            self._set_requires_grad(self.encoder, False)
            if unfreeze_last_n > 0:
                layers = self.encoder.get_encoder_layers()
                if layers is None or len(layers) == 0:
                    raise ValueError(
                        f"freeze.encoder_unfreeze_last_n={unfreeze_last_n} requested, "
                        f"but encoder {type(self.encoder).__name__} does not expose layer blocks."
                    )
                n_unfreeze = min(unfreeze_last_n, len(layers))
                for layer in layers[-n_unfreeze:]:
                    self._set_requires_grad(layer, True)
                final_norm = self.encoder.get_final_norm()
                if final_norm is not None:
                    self._set_requires_grad(final_norm, True)
                for extra_mod in self.encoder.get_extra_trainable_modules():
                    self._set_requires_grad(extra_mod, True)
                self._encoder_fully_frozen = False
                self._encoder_unfreeze_last_n = n_unfreeze
            else:
                self._encoder_fully_frozen = True
                self._encoder_unfreeze_last_n = 0
        else:
            self._set_requires_grad(self.encoder, True)
            self._encoder_fully_frozen = False
            self._encoder_unfreeze_last_n = 0

        # 2. Adaptor freeze
        self._set_requires_grad(self.adaptor, not freeze_adaptor)
        self._adaptor_fully_frozen = freeze_adaptor

        # 3. LLM freeze & optional LoRA (freeze.llm_lora=False unfreezes/trains LoRA)
        if freeze_llm:
            self._set_requires_grad(self.llm, False)
            if train_lora:
                self.llm.apply_lora(self.lora_cfg)
                self._llm_fully_frozen = False
            else:
                self._llm_fully_frozen = True
        else:
            if train_lora:
                self._set_requires_grad(self.llm, False)
                self.llm.apply_lora(self.lora_cfg)
                self._llm_fully_frozen = False
            else:
                self._set_requires_grad(self.llm, True)
                self._llm_fully_frozen = False

        # Immediately enforce eval mode on frozen submodules
        self.train(self.training)

    def train(self, mode: bool = True) -> "AudioLLM":
        """Override ``train()`` to lock frozen modules (and frozen lower encoder blocks) in eval mode."""
        super().train(mode)
        if not mode:
            return self

        if self._encoder_fully_frozen:
            self.encoder.eval()
        elif self._encoder_unfreeze_last_n > 0:
            # Lock subsampling & lower frozen blocks in eval mode; keep top unfrozen blocks in train mode
            self.encoder.eval()
            layers = self.encoder.get_encoder_layers()
            if layers is not None:
                for layer in layers[-self._encoder_unfreeze_last_n :]:
                    layer.train(True)
            final_norm = self.encoder.get_final_norm()
            if final_norm is not None:
                final_norm.train(True)
            for extra_mod in self.encoder.get_extra_trainable_modules():
                extra_mod.train(True)

        if self._adaptor_fully_frozen:
            self.adaptor.eval()

        if self._llm_fully_frozen:
            # HuggingFace gradient checkpointing only runs when `model.training == True`.
            # When gradient checkpointing is active on a frozen LLM (e.g. Stage 1 Adaptor alignment),
            # keep the container in train() so activation checkpointing executes, while locking all
            # Dropout/BatchNorm submodules strictly in eval().
            llm_inner = getattr(self.llm, "model", None)
            if bool(getattr(llm_inner, "is_gradient_checkpointing", False)):
                self.llm.train(True)
                for submod in self.llm.modules():
                    if isinstance(submod, (nn.Dropout, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                        submod.eval()
            else:
                self.llm.eval()

        return self

    def get_trainable_param_summary(self) -> Dict[str, Dict[str, float]]:
        """Return trainable vs total parameter counts per top-level module."""
        summary: Dict[str, Dict[str, float]] = {}
        total_all = 0
        trainable_all = 0
        for name, mod in (
            ("encoder", self.encoder),
            ("adaptor", self.adaptor),
            ("llm", self.llm),
        ):
            mod_total = sum(p.numel() for p in mod.parameters())
            mod_trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            total_all += mod_total
            trainable_all += mod_trainable
            summary[name] = {
                "trainable": float(mod_trainable),
                "total": float(mod_total),
                "pct": 100.0 * mod_trainable / max(mod_total, 1),
            }
        summary["total"] = {
            "trainable": float(trainable_all),
            "total": float(total_all),
            "pct": 100.0 * trainable_all / max(total_all, 1),
        }
        return summary

    def format_param_summary(self) -> str:
        stats = self.get_trainable_param_summary()
        lines = ["Trainable Parameter Summary:"]
        for name in ("encoder", "adaptor", "llm", "total"):
            s = stats[name]
            lines.append(
                f"  - {name:<8}: {int(s['trainable']):>12,} / {int(s['total']):>12,} ({s['pct']:6.2f}%)"
            )
        return "\n".join(lines)

    def encode_audio(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
        audio_segment_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract acoustic embeddings with ``no_grad()`` graph isolation when encoder is fully frozen."""
        enc_kwargs: Dict[str, Any] = {}
        if audio_segment_ids is not None and getattr(self.encoder, "supports_segment_embedding", False):
            enc_kwargs["audio_segment_ids"] = audio_segment_ids

        if self._encoder_fully_frozen:
            with torch.no_grad():
                enc_feats, feat_lens = self.encoder(audio_inputs, audio_lens, **enc_kwargs)
        else:
            enc_feats, feat_lens = self.encoder(audio_inputs, audio_lens, **enc_kwargs)

        # Match adaptor weight dtype cleanly under mixed precision / bf16
        adaptor_param = next(self.adaptor.parameters(), None)
        if adaptor_param is not None and enc_feats.dtype != adaptor_param.dtype:
            enc_feats = enc_feats.to(dtype=adaptor_param.dtype)

        audio_embeds, embed_lens = self.adaptor(enc_feats, feat_lens)
        return audio_embeds, embed_lens

    def _merge_audio_and_text_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_embeds: torch.Tensor,
        embed_lens: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        padding_side: str = "right",
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Splice variable-length audio embeddings into ``AUDIO_TOKEN_INDEX`` slots.

        - Training uses ``padding_side='right'`` and inserts ``IGNORE_INDEX (-100)`` for every
          inserted audio timestep and padding position.
        - Batched inference uses ``padding_side='left'`` so all prompts align at the rightmost token.
        """
        batch_size = input_ids.shape[0]
        llm_dtype = self.llm.dtype
        device = input_ids.device

        # Embed all text tokens in one vectorized lookup (temporarily replacing -200 sentinel with 0)
        safe_ids = input_ids.masked_fill(input_ids == AUDIO_TOKEN_INDEX, 0)
        text_embeds = self.llm.embed_tokens(safe_ids)
        audio_embeds = audio_embeds.to(dtype=text_embeds.dtype)
        hidden_dim = text_embeds.shape[-1]

        merged_embed_list: List[torch.Tensor] = []
        merged_label_list: List[torch.Tensor] = []

        for i in range(batch_size):
            valid_len = int(attention_mask[i].sum().item())
            cur_ids = input_ids[i, :valid_len]
            cur_text_embeds = text_embeds[i, :valid_len]
            cur_labels = labels[i, :valid_len] if labels is not None else None

            placeholder_pos = (cur_ids == AUDIO_TOKEN_INDEX).nonzero(as_tuple=False).flatten()
            aud_len = int(embed_lens[i].item())

            if placeholder_pos.numel() == 0 or aud_len <= 0:
                merged_embed_list.append(cur_text_embeds)
                if cur_labels is not None:
                    merged_label_list.append(cur_labels)
                continue

            cur_aud = audio_embeds[i, :aud_len]
            num_slots = int(placeholder_pos.numel())

            # Support both single <audio> (standard) and multiple <audio> slots in one sequence
            embed_chunks: List[torch.Tensor] = []
            label_chunks: List[torch.Tensor] = []
            prev_idx = 0

            # If multiple placeholders exist, split audio frames evenly across slots
            aud_splits = torch.tensor_split(cur_aud, num_slots, dim=0) if num_slots > 1 else (cur_aud,)

            for slot_idx, pos_tensor in enumerate(placeholder_pos):
                pos = int(pos_tensor.item())
                if pos > prev_idx:
                    embed_chunks.append(cur_text_embeds[prev_idx:pos])
                    if cur_labels is not None:
                        label_chunks.append(cur_labels[prev_idx:pos])

                aud_chunk = aud_splits[slot_idx]
                embed_chunks.append(aud_chunk)
                if cur_labels is not None:
                    label_chunks.append(
                        torch.full(
                            (aud_chunk.shape[0],),
                            IGNORE_INDEX,
                            dtype=cur_labels.dtype,
                            device=device,
                        )
                    )
                prev_idx = pos + 1

            if prev_idx < valid_len:
                embed_chunks.append(cur_text_embeds[prev_idx:valid_len])
                if cur_labels is not None:
                    label_chunks.append(cur_labels[prev_idx:valid_len])

            merged_embed_list.append(torch.cat(embed_chunks, dim=0))
            if cur_labels is not None:
                merged_label_list.append(torch.cat(label_chunks, dim=0))

        max_len = max(e.shape[0] for e in merged_embed_list)
        merged_embeds = torch.zeros((batch_size, max_len, hidden_dim), dtype=llm_dtype, device=device)
        merged_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        merged_labels: Optional[torch.Tensor] = None
        if labels is not None:
            merged_labels = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=labels.dtype, device=device)

        for i, emb in enumerate(merged_embed_list):
            seq_len = emb.shape[0]
            if padding_side == "left":
                start = max_len - seq_len
                merged_embeds[i, start:max_len] = emb.to(dtype=llm_dtype)
                merged_mask[i, start:max_len] = 1
                if merged_labels is not None:
                    merged_labels[i, start:max_len] = merged_label_list[i]
            elif padding_side == "right":
                merged_embeds[i, :seq_len] = emb.to(dtype=llm_dtype)
                merged_mask[i, :seq_len] = 1
                if merged_labels is not None:
                    merged_labels[i, :seq_len] = merged_label_list[i]
            else:
                raise ValueError(f"Unsupported padding_side '{padding_side}'. Use 'right' or 'left'.")

        return merged_embeds, merged_mask, merged_labels

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        audio_segment_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> AudioLLMOutput:
        audio_embeds, embed_lens = self.encode_audio(
            audio_inputs, audio_lens, audio_segment_ids=audio_segment_ids
        )

        # Preserve zero audio lengths for text-only samples inside mixed batches
        effective_embed_lens = torch.where(
            audio_lens > 0, embed_lens, torch.zeros_like(embed_lens)
        )

        merged_embeds, merged_mask, merged_labels = self._merge_audio_and_text_embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_embeds=audio_embeds,
            embed_lens=effective_embed_lens,
            labels=labels,
            padding_side="right",
        )

        outputs = self.llm(
            inputs_embeds=merged_embeds,
            attention_mask=merged_mask,
            labels=merged_labels,
            **kwargs,
        )

        num_loss_tokens = (
            int((merged_labels != IGNORE_INDEX).sum().item()) if merged_labels is not None else 0
        )
        return AudioLLMOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            num_audio_tokens=int(effective_embed_lens.sum().item()),
            num_loss_tokens=num_loss_tokens,
            merged_seq_len=int(merged_embeds.shape[1]),
        )

    @torch.inference_mode()
    def generate(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_segment_ids: Optional[torch.Tensor] = None,
        **generation_kwargs: Any,
    ) -> torch.Tensor:
        """Left-padded multimodal generation with KV-Cache enabled."""
        audio_embeds, embed_lens = self.encode_audio(
            audio_inputs, audio_lens, audio_segment_ids=audio_segment_ids
        )
        effective_embed_lens = torch.where(
            audio_lens > 0, embed_lens, torch.zeros_like(embed_lens)
        )

        merged_embeds, merged_mask, _ = self._merge_audio_and_text_embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_embeds=audio_embeds,
            embed_lens=effective_embed_lens,
            labels=None,
            padding_side="left",
        )

        return self.llm.generate(
            inputs_embeds=merged_embeds,
            attention_mask=merged_mask,
            **generation_kwargs,
        )
