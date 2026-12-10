"""Generic HuggingFace AutoModelForCausalLM wrapper (Qwen2.5, Llama3, Mistral, etc.)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.constants import IGNORE_INDEX
from src.core.registry import LLM_REGISTRY
from src.core.utils import resolve_torch_dtype as _resolve_torch_dtype
from src.models.llms.base import BaseLLM

logger = logging.getLogger(__name__)


def resolve_torch_dtype(dtype_str: Optional[str]) -> Optional[torch.dtype]:
    return _resolve_torch_dtype(dtype_str, strict=True)


def resolve_attn_implementation(requested: Optional[str]) -> Optional[str]:
    """Validate requested attention backend, gracefully falling back to SDPA when FlashAttn2 is unavailable."""
    if not requested:
        return None
    req = str(requested).lower()
    if req == "flash_attention_2":
        if not torch.cuda.is_available():
            logger.info("CUDA not available; falling back from flash_attention_2 to sdpa.")
            return "sdpa"
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            logger.warning(
                "flash_attn package is not installed; falling back from flash_attention_2 to sdpa. "
                "Install `flash-attn` on Linux CUDA servers for maximum H200 throughput."
            )
            return "sdpa"
    return requested


@LLM_REGISTRY.register("hf_causal_lm")
class HFCausalLM(BaseLLM):
    """HuggingFace ``AutoModelForCausalLM`` wrapper with FlashAttn2/SDPA, LoRA, and FSDP layer discovery."""

    def __init__(
        self,
        *,
        pretrained_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        model_config: Optional[Dict[str, Any]] = None,
        model_type: str = "qwen2",
        tokenizer: Any = None,
        attn_implementation: Optional[str] = "flash_attention_2",
        torch_dtype: Optional[str] = "bfloat16",
        trust_remote_code: bool = True,
        label_only_ce: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.pretrained_path = pretrained_path
        self.label_only_ce = bool(label_only_ce)
        resolved_attn = resolve_attn_implementation(attn_implementation)
        resolved_dtype = resolve_torch_dtype(torch_dtype)

        if model_config is not None:
            cfg = AutoConfig.for_model(model_type, **model_config)
            if resolved_attn is not None and hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = resolved_attn
            self.model = AutoModelForCausalLM.from_config(cfg)
            if resolved_dtype is not None:
                self.model = self.model.to(dtype=resolved_dtype)
            self.tokenizer = tokenizer
        else:
            if not pretrained_path:
                raise ValueError("HFCausalLM requires either 'pretrained_path' or 'model_config'.")
            load_kwargs: Dict[str, Any] = {
                "trust_remote_code": trust_remote_code,
            }
            if resolved_dtype is not None:
                load_kwargs["torch_dtype"] = resolved_dtype
            if resolved_attn is not None:
                load_kwargs["attn_implementation"] = resolved_attn

            self.model = AutoModelForCausalLM.from_pretrained(pretrained_path, **load_kwargs)
            if tokenizer is not None:
                self.tokenizer = tokenizer
            else:
                tok_src = tokenizer_path or pretrained_path
                self.tokenizer = AutoTokenizer.from_pretrained(
                    tok_src,
                    trust_remote_code=trust_remote_code,
                )

        if self.tokenizer is not None and getattr(self.tokenizer, "pad_token_id", None) is None:
            if getattr(self.tokenizer, "eos_token", None) is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        # Disable KV cache during training forward passes for memory savings & grad checkpointing
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def vocab_size(self) -> int:
        return int(self.model.config.vocab_size)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def apply_lora(self, lora_cfg: Mapping[str, Any]) -> None:
        if self.is_lora_enabled:
            logger.info("LoRA adapters are already applied to LLM; skipping duplicate injection.")
            return
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "LoRA fine-tuning requires `peft`. Install it via `pip install peft`."
            ) from exc

        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
            lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
            target_modules=list(
                lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
            ),
            bias=str(lora_cfg.get("bias", "none")),
        )
        self.model = get_peft_model(self.model, peft_cfg)
        logger.info(
            "Injected PEFT LoRA (r=%d, alpha=%d, targets=%s).",
            peft_cfg.r,
            peft_cfg.lora_alpha,
            peft_cfg.target_modules,
        )

    def load_lora_weights(self, lora_dir: str) -> None:
        """Hot-load saved PEFT LoRA adapter weights from ``lora_dir``."""
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                "Loading LoRA adapters requires `peft`. Install it via `pip install peft`."
            ) from exc

        if self.is_lora_enabled:
            # Load adapter weights directly into existing PeftModel
            from peft import set_peft_model_state_dict
            from peft.utils import load_peft_weights

            state = load_peft_weights(lora_dir)
            set_peft_model_state_dict(self.model, state)
        else:
            self.model = PeftModel.from_pretrained(self.model, lora_dir)
        logger.info("Loaded LoRA adapter weights from %s", lora_dir)

    def enable_gradient_checkpointing(self) -> None:
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

    def get_transformer_layer_cls(self) -> Optional[Type[nn.Module]]:
        """Inspect model hierarchy to discover the DecoderLayer class for FSDP wrapping."""
        base = self.model
        if hasattr(base, "get_base_model"):
            base = base.get_base_model()
        inner = getattr(base, "model", base)
        layers = getattr(inner, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return type(layers[0])
        return None

    def _unwrap_causal_lm(self) -> Optional[Tuple[nn.Module, nn.Module]]:
        """Return ``(transformer_backbone, lm_head)`` for Qwen/Llama/Mistral CausalLM (including PEFT LoRA)."""
        causal_lm = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        backbone = getattr(causal_lm, "model", None)
        lm_head = causal_lm.get_output_embeddings() if hasattr(causal_lm, "get_output_embeddings") else getattr(causal_lm, "lm_head", None)
        if backbone is not None and lm_head is not None:
            return backbone, lm_head
        return None

    def _forward_label_only_ce(
        self,
        *,
        backbone: nn.Module,
        lm_head: nn.Module,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        """Compute exact CausalLM CrossEntropy strictly on supervised (``label != -100``) positions.

        In Audio-LLM training, 80-90% of sequence positions are audio frames and prompt tokens masked
        with ``IGNORE_INDEX (-100)``. Skipping ``lm_head`` projection on masked positions yields
        mathematically identical loss & gradients while cutting 151k-vocab logits VRAM by ~85%.
        """
        from transformers.modeling_outputs import CausalLMOutputWithPast

        backbone_out = backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=kwargs.pop("use_cache", False),
            return_dict=True,
            **kwargs,
        )
        hidden_states = backbone_out.last_hidden_state  # [B, L, H]

        shift_hidden = hidden_states[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != IGNORE_INDEX

        if bool(valid_mask.any().item()):
            valid_hidden = shift_hidden[valid_mask]  # [N_valid, H]
            valid_targets = shift_labels[valid_mask].long()  # [N_valid]
            valid_logits = lm_head(valid_hidden)  # [N_valid, V]
            loss = F.cross_entropy(valid_logits.float(), valid_targets, reduction="mean")
        else:
            valid_logits = lm_head(shift_hidden[:, :0, :])
            loss = hidden_states.sum() * 0.0

        return CausalLMOutputWithPast(loss=loss, logits=valid_logits)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        return_full_logits = bool(kwargs.pop("return_full_logits", False))
        if labels is not None and getattr(self, "label_only_ce", True) and not return_full_logits:
            unwrapped = self._unwrap_causal_lm()
            if unwrapped is not None:
                backbone, lm_head = unwrapped
                return self._forward_label_only_ce(
                    backbone=backbone,
                    lm_head=lm_head,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    labels=labels,
                    **kwargs,
                )

        return self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=kwargs.pop("use_cache", False),
            return_dict=True,
            **kwargs,
        )

    def generate(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        **generation_kwargs: Any,
    ) -> torch.Tensor:
        gen_kwargs = dict(generation_kwargs)
        gen_kwargs.setdefault("use_cache", True)
        if "pad_token_id" not in gen_kwargs:
            gen_kwargs["pad_token_id"] = self.pad_token_id
        if "eos_token_id" not in gen_kwargs and self.eos_token_id is not None:
            gen_kwargs["eos_token_id"] = self.eos_token_id

        return self.model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
