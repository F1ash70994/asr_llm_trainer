"""NVIDIA Canary-Qwen-2.5B (NeMo SALM) adapter bridging bundled SALM models into AudioLLM.

Decomposes a pretrained ``nemo.collections.speechlm2.models.SALM`` bundle (such as
``nvidia/canary-qwen-2.5b``) cleanly into our unified ``AudioLLM(encoder, adaptor, llm)``
contract so that:
    1. Baseline evaluation (English WER & Chinese CER) runs directly via ``scripts/eval.py``
       with bit-identical NeMo ``AudioToMelSpectrogramPreprocessor`` feature extraction.
    2. Continual fine-tuning (e.g., adding Chinese ASR with English replay) runs directly via
       ``scripts/train.py`` with full 3-layer freeze protection, ``encoder_unfreeze_last_n``
       on Canary's FastConformer layers, preservation of Canary's existing English PEFT LoRA,
       differential learning rates, and lightweight incremental checkpointing.
"""

from __future__ import annotations

import logging
import types
from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from src.models.adaptors.base import BaseAdaptor
from src.models.encoders.base import BaseAudioEncoder
from src.models.llms.hf_causal_lm import resolve_torch_dtype
from src.models.llms.qwen3 import Qwen3LLM

logger = logging.getLogger(__name__)


def _unwrap_nemo_tokenizer(salm_tokenizer: Any) -> Any:
    """Extract the underlying HuggingFace PreTrainedTokenizer from NeMo's tokenizer wrapper."""
    if salm_tokenizer is None:
        return None
    inner = getattr(salm_tokenizer, "tokenizer", None)
    if inner is not None and hasattr(inner, "encode") and hasattr(inner, "decode"):
        return inner
    return salm_tokenizer


def _infer_linear_dims(module: Optional[nn.Module]) -> Tuple[Optional[int], Optional[int]]:
    if module is None:
        return None, None
    if isinstance(module, nn.Linear):
        return int(module.in_features), int(module.out_features)
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    if linears:
        return int(linears[0].in_features), int(linears[-1].out_features)
    return None, None


class CanarySALMEncoder(BaseAudioEncoder):
    """Wraps NeMo SALM's ``perception.preprocessor`` + ``spec_augmentation`` + FastConformer ``encoder``.

    Accepts raw 16kHz waveforms ``[B, T_wav]`` and lengths ``[B]`` so mel feature extraction is
    100% identical to ``nvidia/canary-qwen-2.5b`` pretraining.
    """

    def __init__(
        self,
        *,
        preprocessor: nn.Module,
        encoder: nn.Module,
        spec_augmentation: Optional[nn.Module] = None,
        output_dim: Optional[int] = None,
        frame_rate: float = 12.5,
    ) -> None:
        super().__init__()
        self.preprocessor = preprocessor
        self.spec_augmentation = spec_augmentation
        self.encoder = encoder
        self._frame_rate = float(frame_rate)

        if output_dim is not None:
            self._output_dim = int(output_dim)
        elif hasattr(encoder, "d_model"):
            self._output_dim = int(encoder.d_model)
        elif hasattr(encoder, "_feat_out"):
            self._output_dim = int(encoder._feat_out)
        else:
            raise ValueError(
                "Unable to infer output_dim from NeMo encoder; pass output_dim explicitly."
            )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def frame_rate(self) -> float:
        return self._frame_rate

    @property
    def input_type(self) -> str:
        return "waveform"

    def get_encoder_layers(self) -> Optional[nn.ModuleList]:
        for attr in ("layers", "encoders", "blocks"):
            candidate = getattr(self.encoder, attr, None)
            if isinstance(candidate, nn.ModuleList):
                return candidate
        return None

    def get_final_norm(self) -> Optional[nn.Module]:
        for attr in ("final_norm", "layer_norm", "out_norm"):
            candidate = getattr(self.encoder, attr, None)
            if isinstance(candidate, nn.Module):
                return candidate
        return None

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if audio_inputs.dim() == 3 and audio_inputs.shape[-1] == 1:
            audio_inputs = audio_inputs.squeeze(-1)

        # Always run STFT/log-mel preprocessor in fp32 for exact numerical stability under bf16 autocast
        device_type = audio_inputs.device.type
        if device_type == "cuda":
            with torch.amp.autocast("cuda", enabled=False):
                processed, processed_len = self.preprocessor(
                    input_signal=audio_inputs.float(),
                    length=audio_lens.long(),
                )
        else:
            processed, processed_len = self.preprocessor(
                input_signal=audio_inputs.float(),
                length=audio_lens.long(),
            )

        if self.spec_augmentation is not None and self.training:
            processed = self.spec_augmentation(input_spec=processed, length=processed_len)

        enc_param = next(self.encoder.parameters(), None)
        if enc_param is not None and processed.dtype != enc_param.dtype:
            processed = processed.to(dtype=enc_param.dtype)

        encoded, encoded_len = self.encoder(audio_signal=processed, length=processed_len)
        # NeMo ConformerEncoder outputs [B, D, T]; convert to framework contract [B, T, D]
        if encoded.dim() == 3 and encoded.shape[1] == self._output_dim and encoded.shape[2] != self._output_dim:
            encoded = encoded.transpose(1, 2).contiguous()
        elif encoded.dim() == 3 and encoded.shape[-1] != self._output_dim:
            encoded = encoded.transpose(1, 2).contiguous()

        return encoded, encoded_len.long().clamp(min=1, max=encoded.shape[1])


class CanarySALMAdaptor(BaseAdaptor):
    """Wraps NeMo SALM's ``perception.modality_adapter`` (optional) and ``perception.proj``."""

    def __init__(
        self,
        *,
        proj: Optional[nn.Module],
        modality_adapter: Optional[nn.Module] = None,
        in_dim: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.modality_adapter = modality_adapter
        self.proj = proj if proj is not None else nn.Identity()
        self._in_dim = int(in_dim)
        self._out_dim = int(out_dim)

    @property
    def in_dim(self) -> int:
        return self._in_dim

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def _run_modality_adapter(
        self, feats: torch.Tensor, feat_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.modality_adapter is None or isinstance(self.modality_adapter, nn.Identity):
            return feats, feat_lens

        # NeMo connectors accept (audio_signal=[B, D, T], length=[B]) and return (encoded, encoded_len)
        try:
            out = self.modality_adapter(
                audio_signal=feats.transpose(1, 2),
                length=feat_lens,
            )
            if isinstance(out, tuple) and len(out) >= 2:
                enc, enc_lens = out[0], out[1]
                if enc.dim() == 3 and enc.shape[-1] != self._in_dim and enc.shape[1] == self._in_dim:
                    enc = enc.transpose(1, 2).contiguous()
                elif enc.dim() == 3 and enc.shape[2] == int(enc_lens.max().item()):
                    enc = enc.transpose(1, 2).contiguous()
                return enc, enc_lens.long()
            return out.transpose(1, 2).contiguous(), feat_lens
        except TypeError:
            # Plain nn.Module operating on [B, T, D]
            out = self.modality_adapter(feats)
            if isinstance(out, tuple) and len(out) >= 2:
                return out[0], out[1].long()
            return out, feat_lens

    def forward(
        self,
        feats: torch.Tensor,
        feat_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, out_lens = self._run_modality_adapter(feats, feat_lens)
        proj_param = next(self.proj.parameters(), None)
        if proj_param is not None and x.dtype != proj_param.dtype:
            x = x.to(dtype=proj_param.dtype)
        embeds = self.proj(x)
        return embeds, out_lens.clamp(min=1, max=embeds.shape[1])


def _restore_salm_embed_tokens(
    llm_module: nn.Module,
    embed_tokens: Optional[nn.Module],
) -> Optional[nn.Module]:
    """Re-attach NeMo SALM's relocated ``embed_tokens`` back onto the inner HF CausalLM.

    NeMo's ``SALM.__init__`` extracts ``llm.model.embed_tokens`` onto ``salm.embed_tokens``
    and removes it from the inner ``Qwen3Model``. Restoring it fixes both
    ``get_input_embeddings()`` and autoregressive token lookup during ``llm.generate()``.
    """
    existing: Optional[nn.Module] = None
    try:
        existing = llm_module.get_input_embeddings()
    except NotImplementedError:
        existing = None

    if existing is not None and not isinstance(existing, nn.Identity):
        return existing
    if embed_tokens is None:
        return None

    causal_lm = llm_module
    while hasattr(causal_lm, "get_base_model"):
        next_mod = causal_lm.get_base_model()
        if next_mod is causal_lm:
            break
        causal_lm = next_mod

    prefix = getattr(causal_lm, "base_model_prefix", "model")
    inner_model = getattr(causal_lm, prefix, None)

    if inner_model is not None:
        inner_model.embed_tokens = embed_tokens
    else:
        try:
            llm_module.set_input_embeddings(embed_tokens)
        except Exception:
            causal_lm.embed_tokens = embed_tokens

    try:
        resolved = llm_module.get_input_embeddings()
    except NotImplementedError:
        resolved = None

    if resolved is None or isinstance(resolved, nn.Identity):
        target = inner_model if inner_model is not None else causal_lm

        def _get_input_embeddings(self_mod: nn.Module) -> nn.Module:
            return getattr(self_mod, "embed_tokens")

        def _set_input_embeddings(self_mod: nn.Module, value: nn.Module) -> None:
            self_mod.embed_tokens = value

        target.get_input_embeddings = types.MethodType(_get_input_embeddings, target)  # type: ignore[method-assign]
        target.set_input_embeddings = types.MethodType(_set_input_embeddings, target)  # type: ignore[method-assign]

    logger.info(
        "Restored NeMo SALM relocated embed_tokens onto %s.",
        type(inner_model or causal_lm).__name__,
    )
    return embed_tokens


class CanarySALMLLM(Qwen3LLM):
    """Wraps NeMo SALM's pretrained Qwen3 LLM (preserving pre-attached English PEFT LoRA weights)."""

    def __init__(
        self,
        *,
        llm_module: nn.Module,
        tokenizer: Any,
        embed_tokens: Optional[nn.Module] = None,
        enable_thinking: bool = False,
    ) -> None:
        # Bypass HFCausalLM.from_pretrained by initializing nn.Module directly on existing SALM LLM
        nn.Module.__init__(self)
        self.model = llm_module
        _restore_salm_embed_tokens(self.model, embed_tokens)
        self.tokenizer = _unwrap_nemo_tokenizer(tokenizer)
        self.enable_thinking = bool(enable_thinking)
        self.pretrained_path = "nvidia/canary-qwen-2.5b"

        if self.tokenizer is not None and getattr(self.tokenizer, "pad_token_id", None) is None:
            if getattr(self.tokenizer, "eos_token", None) is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

    def apply_lora(self, lora_cfg: Mapping[str, Any]) -> None:
        """Preserve and unfreeze Canary's existing PEFT LoRA weights, or inject fresh LoRA if merged."""
        if self.is_lora_enabled:
            unfrozen = 0
            for name, param in self.model.named_parameters():
                is_lora = "lora_" in name
                param.requires_grad = is_lora
                if is_lora:
                    unfrozen += 1
            logger.info(
                "Detected existing PEFT LoRA inside Canary-Qwen-2.5B; preserved pretrained English "
                "LoRA weights and enabled gradients on %d LoRA parameter tensors.",
                unfrozen,
            )
            return
        super().apply_lora(lora_cfg)


def build_canary_salm_audio_llm(
    cfg: Mapping[str, Any],
    *,
    salm_model: Any = None,
    tokenizer: Any = None,
) -> Any:
    """Load ``nvidia/canary-qwen-2.5b`` (or injected NeMo SALM) and return a unified ``AudioLLM``."""
    from src.models.audio_llm import AudioLLM

    model_cfg = cfg["model"]
    pretrained_path = str(model_cfg.get("pretrained_path", "nvidia/canary-qwen-2.5b"))
    dtype = resolve_torch_dtype(model_cfg.get("torch_dtype", "bfloat16"))
    enable_thinking = bool(
        model_cfg.get("enable_thinking", cfg.get("prompt", {}).get("enable_thinking", False))
    )

    if salm_model is None:
        try:
            from nemo.collections.speechlm2.models import SALM
        except ImportError as exc:
            raise ImportError(
                "Loading `nvidia/canary-qwen-2.5b` requires NVIDIA NeMo SpeechLM2.\n"
                "Install on your Linux H200 server via:\n"
                "  pip install 'nemo_toolkit[asr,tts] @ git+https://github.com/NVIDIA/NeMo.git'"
            ) from exc

        logger.info("Loading NeMo SALM bundle from %s ...", pretrained_path)
        salm_model = SALM.from_pretrained(pretrained_path)

    perception = salm_model.perception
    preprocessor = perception.preprocessor
    raw_encoder = perception.encoder
    spec_aug = getattr(perception, "spec_augmentation", None)
    modality_adapter = getattr(perception, "modality_adapter", None)
    proj = getattr(perception, "proj", None)
    llm_module = salm_model.llm
    embed_tokens = getattr(salm_model, "embed_tokens", None)
    if embed_tokens is None and hasattr(salm_model, "get_input_embeddings"):
        try:
            embed_tokens = salm_model.get_input_embeddings()
        except Exception:
            embed_tokens = None
    _restore_salm_embed_tokens(llm_module, embed_tokens)
    tok = tokenizer if tokenizer is not None else getattr(salm_model, "tokenizer", None)

    if dtype is not None:
        raw_encoder = raw_encoder.to(dtype=dtype)
        if modality_adapter is not None:
            modality_adapter = modality_adapter.to(dtype=dtype)
        if proj is not None:
            proj = proj.to(dtype=dtype)
        llm_module = llm_module.to(dtype=dtype)

    proj_in, proj_out = _infer_linear_dims(proj)
    enc_out_dim = int(
        model_cfg.get("encoder_output_dim")
        or getattr(raw_encoder, "d_model", None)
        or proj_in
        or 1024
    )
    llm_hidden = int(llm_module.config.hidden_size)
    adaptor_out_dim = int(proj_out or llm_hidden)
    frame_rate = float(model_cfg.get("frame_rate", 12.5))

    encoder = CanarySALMEncoder(
        preprocessor=preprocessor,
        encoder=raw_encoder,
        spec_augmentation=spec_aug,
        output_dim=enc_out_dim,
        frame_rate=frame_rate,
    )
    adaptor = CanarySALMAdaptor(
        proj=proj,
        modality_adapter=modality_adapter,
        in_dim=enc_out_dim,
        out_dim=adaptor_out_dim,
    )
    llm = CanarySALMLLM(
        llm_module=llm_module,
        tokenizer=tok,
        embed_tokens=embed_tokens,
        enable_thinking=enable_thinking,
    )

    return AudioLLM(
        encoder=encoder,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg=cfg.get("freeze"),
        lora_cfg=cfg.get("lora"),
    )
