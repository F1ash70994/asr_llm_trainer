"""Modular external baseline predictors compatible with DistributedEvaluator.

Allows evaluating external SOTA / baseline models (e.g. Xiaomi-CocktailASR-1, HuggingFace Whisper,
Qwen3-ASR) through the exact same ``scripts/eval.py`` and ``DistributedEvaluator`` pipeline
(multi-GPU sharding, RTF measurement, TS-WER/CER + RR + FRR + subgroup metrics, badcase dumps)
without modifying any internal ``AudioLLM`` training code.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.core.dist_utils import get_device
from src.data.datasets.base import AudioSample
from src.data.processor import AudioProcessor
from src.inference.predictor import PredictionResult
from src.inference.prompt_builder import strip_thinking

logger = logging.getLogger(__name__)


class BaseExternalPredictor:
    """Base adapter implementing the ``AudioLLMPredictor`` duck-typed evaluation interface."""

    requires_audio_features: bool = False

    def __init__(
        self,
        *,
        model_id: str,
        device: Optional[torch.device] = None,
        dtype: str = "bfloat16",
        sample_rate: int = 16000,
    ) -> None:
        self.model_id = model_id
        self.device = device or get_device()
        self.dtype = self._resolve_dtype(dtype, self.device)
        self.processor = AudioProcessor(sample_rate=sample_rate, feature_type="waveform")

    @staticmethod
    def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
        if device.type == "cpu":
            return torch.float32
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        return mapping.get(dtype_str.lower(), torch.bfloat16)

    def predict_batch(
        self,
        samples: Sequence[AudioSample],
        **gen_kwargs: Any,
    ) -> List[PredictionResult]:
        raise NotImplementedError


class CocktailASR1Predictor(BaseExternalPredictor):
    """Wrapper for ``Ease3/Xiaomi-CocktailASR-1`` (supports standard & CoT modes)."""

    def __init__(
        self,
        *,
        model_id: str = "Ease3/Xiaomi-CocktailASR-1",
        device: Optional[torch.device] = None,
        dtype: str = "bfloat16",
        cot: bool = False,
        device_map: Optional[str] = None,
        **_: Any,
    ) -> None:
        super().__init__(model_id=model_id, device=device, dtype=dtype)
        self.cot = bool(cot)
        self.device_map = device_map
        from transformers import AutoModel

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": self.dtype,
        }
        if self.device_map and self.device.type == "cuda":
            load_kwargs["device_map"] = self.device_map
            logger.info(
                "Loading Xiaomi-CocktailASR-1 from '%s' (dtype=%s, cot=%s, device_map=%s)...",
                model_id,
                self.dtype,
                self.cot,
                self.device_map,
            )
            self.model = AutoModel.from_pretrained(model_id, **load_kwargs).eval()
        else:
            logger.info(
                "Loading Xiaomi-CocktailASR-1 from '%s' (dtype=%s, cot=%s, device=%s)...",
                model_id,
                self.dtype,
                self.cot,
                self.device,
            )
            self.model = AutoModel.from_pretrained(model_id, **load_kwargs).to(self.device).eval()

    @torch.inference_mode()
    def predict_batch(
        self,
        samples: Sequence[AudioSample],
        **gen_kwargs: Any,
    ) -> List[PredictionResult]:
        results: List[PredictionResult] = []
        use_cot = bool(gen_kwargs.get("cot", self.cot))

        for sample in samples:
            meta = sample.metadata or {}
            mix_path = meta.get("mix_audio_path") or sample.audio_path
            ref_path = meta.get("ref_audio_path")
            if not mix_path:
                raise ValueError(f"Sample '{sample.id}' is missing mix_audio_path / audio_path.")

            if self.device.type == "cuda":
                torch.cuda.synchronize() if self.device_map else torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            if ref_path:
                raw_out = self.model(str(mix_path), str(ref_path), cot=use_cot)
            else:
                raw_out = self.model(str(mix_path), cot=use_cot)

            if self.device.type == "cuda":
                torch.cuda.synchronize() if self.device_map else torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - t0

            raw_text = str(raw_out or "").strip()
            cleaned = strip_thinking(raw_text)
            dur = float(sample.duration)
            results.append(
                PredictionResult(
                    id=sample.id,
                    text=cleaned,
                    raw_text=raw_text,
                    audio_duration_sec=dur,
                    infer_time_sec=elapsed,
                    rtf=elapsed / max(dur, 1e-6) if dur > 0 else 0.0,
                    prompt=sample.prompt,
                    audio_path=str(mix_path),
                )
            )
        return results


class HFWhisperBaselinePredictor(BaseExternalPredictor):
    """Wrapper for HuggingFace ``openai/whisper-*`` models as standard single-speaker ASR baselines."""

    def __init__(
        self,
        *,
        model_id: str = "openai/whisper-large-v3-turbo",
        device: Optional[torch.device] = None,
        dtype: str = "bfloat16",
        language: Optional[str] = None,
        **_: Any,
    ) -> None:
        super().__init__(model_id=model_id, device=device, dtype=dtype)
        self.language = language
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        logger.info("Loading HF Whisper baseline '%s' (dtype=%s, language=%s)...", model_id, self.dtype, language)
        self.hf_processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
        ).to(self.device).eval()

    @torch.inference_mode()
    def predict_batch(
        self,
        samples: Sequence[AudioSample],
        **gen_kwargs: Any,
    ) -> List[PredictionResult]:
        if not samples:
            return []

        wavs: List[Any] = []
        durs: List[float] = []
        paths: List[Optional[str]] = []
        for s in samples:
            mix_path = (s.metadata or {}).get("mix_audio_path") or s.audio_path
            if not mix_path:
                raise ValueError(f"Sample '{s.id}' is missing mix_audio_path / audio_path.")
            wav, dur = self.processor.load_audio(mix_path)
            wavs.append(wav.numpy())
            durs.append(dur if s.duration <= 0 else float(s.duration))
            paths.append(str(mix_path))

        inputs = self.hf_processor(
            wavs,
            sampling_rate=self.processor.sample_rate,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(device=self.device, dtype=self.dtype)

        whisper_gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(gen_kwargs.get("max_new_tokens", 256)),
            "num_beams": int(gen_kwargs.get("num_beams", 1)),
            "task": "transcribe",
        }
        if self.language:
            whisper_gen_kwargs["language"] = self.language

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        pred_ids = self.model.generate(input_features, **whisper_gen_kwargs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        per_sample = elapsed / len(samples)

        decoded = self.hf_processor.batch_decode(pred_ids, skip_special_tokens=True)
        results: List[PredictionResult] = []
        for s, text, dur, path in zip(samples, decoded, durs, paths):
            cleaned = str(text or "").strip()
            results.append(
                PredictionResult(
                    id=s.id,
                    text=cleaned,
                    raw_text=cleaned,
                    audio_duration_sec=dur,
                    infer_time_sec=per_sample,
                    rtf=per_sample / max(dur, 1e-6) if dur > 0 else 0.0,
                    prompt=s.prompt,
                    audio_path=path,
                )
            )
        return results


class QwenASRBaselinePredictor(BaseExternalPredictor):
    """Wrapper for ``Qwen/Qwen3-ASR-1.7B`` (via ``qwen_asr`` package if installed)."""

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen3-ASR-1.7B",
        device: Optional[torch.device] = None,
        dtype: str = "bfloat16",
        language: Optional[str] = None,
        **_: Any,
    ) -> None:
        super().__init__(model_id=model_id, device=device, dtype=dtype)
        self.language = language
        try:
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise ImportError(
                "QwenASRBaselinePredictor requires the `qwen-asr` package (`pip install qwen-asr`)."
            ) from exc

        logger.info("Loading Qwen3-ASR baseline '%s' (dtype=%s)...", model_id, self.dtype)
        self.model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=self.dtype,
            device_map=str(self.device),
            max_inference_batch_size=32,
            max_new_tokens=256,
        )

    @torch.inference_mode()
    def predict_batch(
        self,
        samples: Sequence[AudioSample],
        **gen_kwargs: Any,
    ) -> List[PredictionResult]:
        if not samples:
            return []
        paths = [
            str((s.metadata or {}).get("mix_audio_path") or s.audio_path)
            for s in samples
        ]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        transcribe_kwargs: Dict[str, Any] = {"audio": paths}
        if self.language:
            transcribe_kwargs["language"] = self.language
        outs = self.model.transcribe(**transcribe_kwargs)
        if not isinstance(outs, (list, tuple)):
            outs = [outs]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        per_sample = elapsed / len(samples)

        results: List[PredictionResult] = []
        for s, out, path in zip(samples, outs, paths):
            raw_text = str(getattr(out, "text", out) or "").strip()
            dur = float(s.duration)
            results.append(
                PredictionResult(
                    id=s.id,
                    text=raw_text,
                    raw_text=raw_text,
                    audio_duration_sec=dur,
                    infer_time_sec=per_sample,
                    rtf=per_sample / max(dur, 1e-6) if dur > 0 else 0.0,
                    prompt=s.prompt,
                    audio_path=path,
                )
            )
        return results


EXTERNAL_BASELINES = {
    "cocktailasr1": CocktailASR1Predictor,
    "cocktail_asr_1": CocktailASR1Predictor,
    "hf_whisper": HFWhisperBaselinePredictor,
    "whisper": HFWhisperBaselinePredictor,
    "qwen3_asr": QwenASRBaselinePredictor,
    "qwen_asr": QwenASRBaselinePredictor,
}


def build_external_baseline_predictor(
    baseline_type: str,
    *,
    model_id: Optional[str] = None,
    device: Optional[torch.device] = None,
    dtype: str = "bfloat16",
    cot: bool = False,
    language: Optional[str] = None,
    device_map: Optional[str] = None,
) -> BaseExternalPredictor:
    """Instantiate a registered external baseline predictor."""
    key = baseline_type.strip().lower()
    if key not in EXTERNAL_BASELINES:
        raise ValueError(
            f"Unsupported --baseline '{baseline_type}'. Available: {sorted(EXTERNAL_BASELINES.keys())}"
        )
    cls = EXTERNAL_BASELINES[key]
    kwargs: Dict[str, Any] = {
        "device": device,
        "dtype": dtype,
        "cot": cot,
        "language": language,
        "device_map": device_map,
    }
    if model_id:
        kwargs["model_id"] = model_id
    return cls(**kwargs)
