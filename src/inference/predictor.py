"""Unified AudioLLMPredictor shared by single-audio CLI demo and multi-GPU distributed evaluation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from src.core.config import ConfigDict
from src.core.dist_utils import get_device
from src.data.collator import AudioLLMCollator
from src.data.datasets.base import AudioSample
from src.data.processor import AudioProcessor
from src.inference.prompt_builder import PromptBuilder, strip_thinking
from src.models.audio_llm import AudioLLM
from src.trainer.checkpoint import load_incremental_weights

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured output of AudioLLMPredictor for a single utterance."""

    id: str
    text: str
    raw_text: str
    audio_duration_sec: float
    infer_time_sec: float
    rtf: float
    prompt: str = ""
    audio_path: Optional[str] = None


class AudioLLMPredictor:
    """High-efficiency inference engine supporting incremental hot-loading, Left-Padding, and KV-Cache."""

    def __init__(
        self,
        model: AudioLLM,
        processor: AudioProcessor,
        prompt_builder: PromptBuilder,
        *,
        device: Optional[torch.device] = None,
        strip_think_tags: bool = True,
    ) -> None:
        self.device = device or get_device()
        if self.device.type == "cpu":
            logger.warning(
                "AudioLLMPredictor is running on CPU (torch.cuda.is_available()=%s). "
                "Evaluation will be extremely slow; check your PyTorch CUDA installation and CUDA_VISIBLE_DEVICES.",
                torch.cuda.is_available(),
            )
        else:
            logger.info("AudioLLMPredictor loaded on device=%s.", self.device)
        self.model = model.to(self.device).eval()
        self.processor = processor
        self.prompt_builder = prompt_builder
        self.strip_think_tags = bool(strip_think_tags)
        self.collator = AudioLLMCollator(
            prompt_builder=self.prompt_builder,
            pad_token_id=self.model.llm.pad_token_id,
            mode="eval",
        )

    @classmethod
    def from_checkpoint(
        cls,
        cfg: Mapping[str, Any],
        ckpt_dir: Optional[Union[str, Path]] = None,
        *,
        device: Optional[Union[str, torch.device]] = None,
        tokenizer: Any = None,
        enable_thinking: Optional[bool] = None,
    ) -> "AudioLLMPredictor":
        """Load base AudioLLM (in bf16/configured dtype) and hot-load incremental checkpoint weights."""
        resolved_cfg = ConfigDict(cfg).clone()

        # Defer LoRA creation to load_incremental_weights so Stage-1 (adaptor-only) checkpoints
        # never receive spurious random LoRA layers, while Stage-2 checkpoints load lora_adapter/.
        resolved_cfg["freeze"] = {
            "encoder": True,
            "encoder_unfreeze_last_n": 0,
            "adaptor": True,
            "llm": True,
            "llm_lora": True,
        }

        if enable_thinking is not None:
            resolved_cfg.setdefault("prompt", {})["enable_thinking"] = bool(enable_thinking)
            resolved_cfg.setdefault("model", {}).setdefault("llm", {})["enable_thinking"] = bool(
                enable_thinking
            )

        model = AudioLLM.from_config(resolved_cfg, tokenizer=tokenizer)
        if ckpt_dir is not None:
            load_incremental_weights(model, ckpt_dir)

        processor = AudioProcessor.from_config(resolved_cfg.get("audio", {}))
        prompt_cfg = resolved_cfg.get("prompt", {})
        llm_cfg = resolved_cfg.get("model", {}).get("llm", {})
        thinking_flag = (
            bool(enable_thinking)
            if enable_thinking is not None
            else bool(prompt_cfg.get("enable_thinking", llm_cfg.get("enable_thinking", False)))
        )

        prompt_builder = PromptBuilder(
            tokenizer=model.llm.tokenizer,
            template_type=str(prompt_cfg.get("template_type", "qwen3")),
            system_prompt=prompt_cfg.get("system_prompt"),
            audio_placeholder=str(prompt_cfg.get("audio_placeholder", "<audio>")),
            enable_thinking=thinking_flag,
            default_audio_position=str(prompt_cfg.get("default_audio_position", "prefix")),
        )

        resolved_device = (
            torch.device(device)
            if isinstance(device, str) and device != "auto"
            else (device if isinstance(device, torch.device) else get_device())
        )
        return cls(
            model=model,
            processor=processor,
            prompt_builder=prompt_builder,
            device=resolved_device,
        )

    def _decode_generated_ids(self, token_ids: torch.Tensor) -> Tuple[str, str]:
        tokenizer = self.model.llm.tokenizer
        raw_text = tokenizer.decode(token_ids.tolist(), skip_special_tokens=True).strip()
        cleaned = strip_thinking(raw_text) if self.strip_think_tags else raw_text
        return cleaned, raw_text

    @torch.inference_mode()
    def predict_batch(
        self,
        samples: Sequence[AudioSample],
        *,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        **extra_gen_kwargs: Any,
    ) -> List[PredictionResult]:
        """Run left-padded batched generation with KV-Cache and return per-sample results + RTF."""
        if not samples:
            return []

        batch = self.collator(samples)
        audio_inputs = batch["audio_inputs"].to(self.device)
        audio_lens = batch["audio_lens"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        audio_segment_ids = (
            batch["audio_segment_ids"].to(self.device)
            if "audio_segment_ids" in batch and batch["audio_segment_ids"] is not None
            else None
        )

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "num_beams": int(num_beams),
            "do_sample": bool(do_sample),
            "use_cache": True,
            "repetition_penalty": float(repetition_penalty),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        gen_kwargs.update(extra_gen_kwargs)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()

        generated_ids = self.model.generate(
            audio_inputs=audio_inputs,
            audio_lens=audio_lens,
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_segment_ids=audio_segment_ids,
            **gen_kwargs,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        batch_elapsed = time.perf_counter() - start
        per_sample_time = batch_elapsed / len(samples)

        results: List[PredictionResult] = []
        for idx, sample in enumerate(samples):
            cleaned, raw_text = self._decode_generated_ids(generated_ids[idx])
            dur = float(sample.duration)
            rtf = per_sample_time / max(dur, 1e-6) if dur > 0 else 0.0
            results.append(
                PredictionResult(
                    id=sample.id,
                    text=cleaned,
                    raw_text=raw_text,
                    audio_duration_sec=dur,
                    infer_time_sec=per_sample_time,
                    rtf=rtf,
                    prompt=sample.prompt,
                    audio_path=sample.audio_path,
                )
            )
        return results

    @torch.inference_mode()
    def predict_single(
        self,
        audio_source: Union[str, Path, bytes],
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        **extra_gen_kwargs: Any,
    ) -> PredictionResult:
        """Transcribe or answer questions about a single audio file (supports multi-turn history)."""
        feats, duration = self.processor.process(audio_source, is_training=False)
        audio_inputs = feats.unsqueeze(0).to(self.device)
        audio_lens = torch.tensor([int(feats.shape[0])], dtype=torch.long, device=self.device)

        prompt_ids = self.prompt_builder.build_inference_prompt(
            prompt=prompt,
            system_prompt=system_prompt,
            history=history,
            include_audio=True,
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "num_beams": int(num_beams),
            "do_sample": bool(do_sample),
            "use_cache": True,
            "repetition_penalty": float(repetition_penalty),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        gen_kwargs.update(extra_gen_kwargs)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()

        generated_ids = self.model.generate(
            audio_inputs=audio_inputs,
            audio_lens=audio_lens,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start

        cleaned, raw_text = self._decode_generated_ids(generated_ids[0])
        rtf = elapsed / max(duration, 1e-6) if duration > 0 else 0.0
        audio_path = str(audio_source) if isinstance(audio_source, (str, Path)) else None
        return PredictionResult(
            id=Path(audio_path).stem if audio_path else "single_audio",
            text=cleaned,
            raw_text=raw_text,
            audio_duration_sec=duration,
            infer_time_sec=elapsed,
            rtf=rtf,
            prompt=prompt,
            audio_path=audio_path,
        )
