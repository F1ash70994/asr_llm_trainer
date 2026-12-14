"""Modular external baseline predictors compatible with DistributedEvaluator.

Allows evaluating external SOTA / baseline models (e.g. Xiaomi-CocktailASR-1, HuggingFace Whisper,
Qwen3-ASR) through the exact same ``scripts/eval.py`` and ``DistributedEvaluator`` pipeline
(multi-GPU sharding, RTF measurement, TS-WER/CER + RR + FRR + subgroup metrics, badcase dumps)
without modifying any internal ``AudioLLM`` training code.
"""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.core.dist_utils import get_device
from src.core.utils import resolve_torch_dtype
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
        resolved = resolve_torch_dtype(dtype_str, default=torch.bfloat16)
        assert resolved is not None
        return resolved

    def _materialize_audio_path(
        self,
        path: str,
        *,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        channel: Optional[int] = None,
        tmp_dir: Path,
        tag: str,
    ) -> str:
        """Return ``path`` directly if unsliced, or slice ``[start_sec, end_sec]`` into a temp WAV."""
        if start_sec is None and end_sec is None and channel is None:
            return str(path)
        import soundfile as sf

        wav, _ = self.processor.load_audio(
            str(path),
            start_sec=start_sec,
            end_sec=end_sec,
            channel=channel,
        )
        out_path = tmp_dir / f"{tag}.wav"
        sf.write(str(out_path), wav.numpy(), self.processor.sample_rate, subtype="PCM_16")
        return str(out_path)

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

        with tempfile.TemporaryDirectory(prefix="cocktail_eval_") as tmp_root:
            tmp_dir = Path(tmp_root)
            for idx, sample in enumerate(samples):
                meta = sample.metadata or {}
                mix_path = meta.get("mix_audio_path") or sample.audio_path
                ref_path = meta.get("ref_audio_path")
                if not mix_path:
                    raise ValueError(f"Sample '{sample.id}' is missing mix_audio_path / audio_path.")

                eff_mix_path = self._materialize_audio_path(
                    str(mix_path),
                    start_sec=meta.get("start"),
                    end_sec=meta.get("end"),
                    channel=meta.get("channel"),
                    tmp_dir=tmp_dir,
                    tag=f"mix_{idx}",
                )
                eff_ref_path = (
                    self._materialize_audio_path(
                        str(ref_path),
                        start_sec=meta.get("ref_start"),
                        end_sec=meta.get("ref_end"),
                        channel=meta.get("ref_channel"),
                        tmp_dir=tmp_dir,
                        tag=f"ref_{idx}",
                    )
                    if ref_path
                    else None
                )

                if self.device.type == "cuda":
                    torch.cuda.synchronize() if self.device_map else torch.cuda.synchronize(self.device)
                t0 = time.perf_counter()

                if eff_ref_path:
                    raw_out = self.model(eff_mix_path, eff_ref_path, cot=use_cot)
                else:
                    raw_out = self.model(eff_mix_path, cot=use_cot)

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


class CocktailASR1BatchPredictor(CocktailASR1Predictor):
    """Batched-generation wrapper for Xiaomi-CocktailASR-1 that mirrors ``MicAsrModel.transcribe_prepared``.

    Design (driven by the official ``modeling_mic_asr.py``):
        1. Waveform layout: per-sample ``model._feature_extractor.prepare_audio(target, ref)`` in the
           exact same order as the serial path, so the global ``random`` state used for ref cropping
           is consumed identically.
        2. Data2Vec2 encoder + adapter: run **per sample**, because ``AltAttention`` ignores
           ``padding_mask`` (padded frames would leak into attention and change the embeddings).
        3. Qwen3 generation: **batched**, left-padded. Padding uses ``audio_token_index`` (already
           present in every row) instead of ``pad_token_id`` (151643 == ``<|endoftext|>`` == EOS), so
           ``repetition_penalty`` penalizes exactly the same token set as the serial path. Padded
           positions receive dummy zero embeddings and ``attention_mask = 0``.
    """

    def _encode_prepared(self, waveform: Any) -> torch.Tensor:
        """Replicates the encoder part of ``transcribe_prepared`` for one waveform -> ``[T_audio, D]``."""
        m = self.model
        enc_param = next(m.audio_encoder.parameters())
        device = enc_param.device
        dtype = enc_param.dtype
        if not torch.is_tensor(waveform):
            waveform = m._feature_extractor._load(waveform)
        audio = waveform.to(device=device, dtype=dtype).unsqueeze(0)
        audio_lengths = torch.tensor([audio.shape[1]], dtype=torch.int32, device=device)
        seq_range = torch.arange(0, audio.shape[1], dtype=torch.int32, device=device)
        d2v2_mask = (seq_range.unsqueeze(0) >= audio_lengths.unsqueeze(-1)).long()
        audio_embeds, x_lens = m.audio_encoder(audio, d2v2_mask)
        seq_len = int(x_lens[0].item()) if x_lens is not None else int(audio_embeds.shape[1])
        return audio_embeds[0, :seq_len, :]

    def _generate_batch(
        self,
        embeds_list: List[torch.Tensor],
        prompt_ids: List[int],
        max_new_tokens: int,
    ) -> List[str]:
        m = self.model
        cfg = m.config
        embed_weight = getattr(m.model.embed_tokens, "weight", None)
        device = embed_weight.device if embed_weight is not None else m.device
        audio_tok = int(cfg.audio_token_index)
        n_prompt = len(prompt_ids)
        lens = [int(e.shape[0]) + n_prompt for e in embeds_list]
        max_len = max(lens)
        bsz = len(embeds_list)

        input_ids = torch.full((bsz, max_len), audio_tok, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        flat_chunks: List[torch.Tensor] = []
        for i, emb in enumerate(embeds_list):
            emb_dev = emb.to(device=device)
            n_pad = max_len - lens[i]
            n_aud = int(emb_dev.shape[0])
            input_ids[i, n_pad + n_aud :] = prompt_t
            attention_mask[i, n_pad:] = 1
            if n_pad > 0:
                flat_chunks.append(emb_dev.new_zeros((n_pad, emb_dev.shape[-1])))
            flat_chunks.append(emb_dev)
        # Row-major order matches masked_scatter fill order: [pad dummies..., audio frames...] per row.
        audio_flat = torch.cat(flat_chunks, dim=0)

        def embed_hook(module, args_tuple, output, _embeds=audio_flat, _token_id=audio_tok):
            ids = args_tuple[0] if args_tuple else None
            if ids is not None and ids.shape[-1] > 1:
                audio_mask = ids == _token_id
                if audio_mask.any():
                    output = output.masked_scatter(
                        audio_mask.unsqueeze(-1).expand_as(output),
                        _embeds.to(device=output.device, dtype=output.dtype),
                    )
            return output

        handle = m.model.embed_tokens.register_forward_hook(embed_hook)
        try:
            outputs = m.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=cfg.eos_token_ids,
                pad_token_id=cfg.pad_token_id,
                repetition_penalty=cfg.repetition_penalty,
            )
        finally:
            handle.remove()

        gen = outputs[:, max_len:]
        return [m.tokenizer.decode(row, skip_special_tokens=True).strip() for row in gen]

    def _generate_with_oom_fallback(
        self,
        embeds_list: List[torch.Tensor],
        prompt_ids: List[int],
        max_new_tokens: int,
    ) -> List[str]:
        try:
            return self._generate_batch(embeds_list, prompt_ids, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            if len(embeds_list) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(embeds_list) // 2
            logger.warning("CocktailASR-1 batch OOM at bsz=%d; splitting into halves.", len(embeds_list))
            return self._generate_with_oom_fallback(
                embeds_list[:mid], prompt_ids, max_new_tokens
            ) + self._generate_with_oom_fallback(embeds_list[mid:], prompt_ids, max_new_tokens)

    @torch.inference_mode()
    def predict_batch(
        self,
        samples: Sequence[AudioSample],
        **gen_kwargs: Any,
    ) -> List[PredictionResult]:
        if not samples:
            return []
        m = self.model
        cfg = m.config
        use_cot = bool(gen_kwargs.get("cot", self.cot))
        # Keep official defaults (256 std / 512 CoT); eval.py's --max_new_tokens would truncate CoT.
        max_new_tokens = int(cfg.max_new_tokens_cot if use_cot else cfg.max_new_tokens)
        prompt = cfg.prompt_cot if use_cot else cfg.prompt_standard
        prompt_ids = m.tokenizer.encode(cfg.prompt_prefix + prompt, add_special_tokens=False)

        mix_paths: List[str] = []
        with tempfile.TemporaryDirectory(prefix="cocktail_batch_") as tmp_root:
            tmp_dir = Path(tmp_root)
            waveforms: List[torch.Tensor] = []
            for idx, sample in enumerate(samples):
                meta = sample.metadata or {}
                mix_path = meta.get("mix_audio_path") or sample.audio_path
                ref_path = meta.get("ref_audio_path")
                if not mix_path:
                    raise ValueError(f"Sample '{sample.id}' is missing mix_audio_path / audio_path.")
                if not ref_path:
                    raise ValueError(f"Sample '{sample.id}' is missing ref_audio_path (required by CocktailASR-1).")
                eff_mix = self._materialize_audio_path(
                    str(mix_path),
                    start_sec=meta.get("start"),
                    end_sec=meta.get("end"),
                    channel=meta.get("channel"),
                    tmp_dir=tmp_dir,
                    tag=f"mix_{idx}",
                )
                eff_ref = self._materialize_audio_path(
                    str(ref_path),
                    start_sec=meta.get("ref_start"),
                    end_sec=meta.get("ref_end"),
                    channel=meta.get("ref_channel"),
                    tmp_dir=tmp_dir,
                    tag=f"ref_{idx}",
                )
                # Same call order as serial path -> identical global `random` consumption.
                waveforms.append(m._feature_extractor.prepare_audio(eff_mix, eff_ref))
                mix_paths.append(str(mix_path))

        if self.device.type == "cuda":
            torch.cuda.synchronize() if self.device_map else torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        embeds_list = [self._encode_prepared(w) for w in waveforms]
        texts = self._generate_with_oom_fallback(embeds_list, prompt_ids, max_new_tokens)
        if self.device.type == "cuda":
            torch.cuda.synchronize() if self.device_map else torch.cuda.synchronize(self.device)
        per_sample = (time.perf_counter() - t0) / len(samples)

        results: List[PredictionResult] = []
        for sample, raw_text, path in zip(samples, texts, mix_paths):
            dur = float(sample.duration)
            results.append(
                PredictionResult(
                    id=sample.id,
                    text=strip_thinking(raw_text),
                    raw_text=raw_text,
                    audio_duration_sec=dur,
                    infer_time_sec=per_sample,
                    rtf=per_sample / max(dur, 1e-6) if dur > 0 else 0.0,
                    prompt=sample.prompt,
                    audio_path=path,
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
            meta = s.metadata or {}
            mix_path = meta.get("mix_audio_path") or s.audio_path
            if not mix_path:
                raise ValueError(f"Sample '{s.id}' is missing mix_audio_path / audio_path.")
            wav, dur = self.processor.load_audio(
                mix_path,
                start_sec=meta.get("start"),
                end_sec=meta.get("end"),
                channel=meta.get("channel"),
            )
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
        raw_paths = [
            str((s.metadata or {}).get("mix_audio_path") or s.audio_path)
            for s in samples
        ]
        with tempfile.TemporaryDirectory(prefix="qwen_asr_eval_") as tmp_root:
            tmp_dir = Path(tmp_root)
            eff_paths = [
                self._materialize_audio_path(
                    raw_p,
                    start_sec=(s.metadata or {}).get("start"),
                    end_sec=(s.metadata or {}).get("end"),
                    channel=(s.metadata or {}).get("channel"),
                    tmp_dir=tmp_dir,
                    tag=f"mix_{idx}",
                )
                for idx, (s, raw_p) in enumerate(zip(samples, raw_paths))
            ]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            transcribe_kwargs: Dict[str, Any] = {"audio": eff_paths}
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
        for s, out, path in zip(samples, outs, raw_paths):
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
    "cocktailasr1_batch": CocktailASR1BatchPredictor,
    "cocktail_asr_1_batch": CocktailASR1BatchPredictor,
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
