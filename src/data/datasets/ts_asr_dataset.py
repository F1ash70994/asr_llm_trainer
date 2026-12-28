"""Target-Speaker ASR (TS-ASR) dataset following Xiaomi-CocktailASR-1 input organization.

Supports:
    - Offline JSONL manifests containing ``mix_audio`` (or ``audio_path``), optional ``ref_audio``,
      and ``target`` (or ``text``; empty string ``""`` for negative samples).
    - Exact Xiaomi-CocktailASR-1 waveform concatenation:
      ``[reference_speech (1~4s)] + [silence (1.0s)] + [mixed_speech]`` -> single audio sequence
      compatible with unmodified ``AudioLLM``, ``AudioLLMCollator``, and ``TrainerEngine``.
    - ``concat_mode="mix_only"`` for apples-to-apples evaluation of standard single-speaker ASR
      baselines (e.g. Qwen3-ASR, Whisper, Canary) on the exact same TS-ASR manifest.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioRecord, AudioSample, RecordAudioDataset
from src.data.processor import AudioProcessor

logger = logging.getLogger(__name__)

COCKTAIL_STANDARD_PROMPT = (
    "Based on the reference speech at the start, only transcribe the target speaker's speech into text."
)
COCKTAIL_COT_PROMPT = (
    "Based on the reference speech at the start, only transcribe the target speaker's speech into text. "
    "Please think step by step and provide a detailed reasoning process in <think> </think>. "
    "Please output the final answer in <answer> </answer>."
)


def crop_reference_waveform(
    ref_wav: torch.Tensor,
    *,
    sample_rate: int = 16000,
    ref_min_sec: float = 1.0,
    ref_max_sec: Optional[float] = 4.0,
    is_training: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, float]:
    """Crop reference waveform to ``[ref_min_sec, ref_max_sec]`` (random in train, prefix in eval)."""
    r = rng if rng is not None else random
    ref_len = int(ref_wav.numel())
    max_samples = int(round(ref_max_sec * sample_rate)) if (ref_max_sec and ref_max_sec > 0) else ref_len
    min_samples = int(round(ref_min_sec * sample_rate)) if ref_min_sec > 0 else 1

    if is_training and ref_len > min_samples:
        target_hi = min(ref_len, max_samples)
        target_lo = min(min_samples, target_hi)
        crop_len = r.randint(target_lo, target_hi)
        start = r.randint(0, ref_len - crop_len) if ref_len > crop_len else 0
        ref_seg = ref_wav[start : start + crop_len]
    else:
        crop_len = min(ref_len, max_samples)
        ref_seg = ref_wav[:crop_len]

    return ref_seg.contiguous(), float(ref_seg.numel()) / float(sample_rate)


def concat_reference_and_mixture(
    ref_wav: Optional[torch.Tensor],
    mix_wav: torch.Tensor,
    *,
    sample_rate: int = 16000,
    silence_sec: float = 1.0,
    ref_min_sec: float = 1.0,
    ref_max_sec: Optional[float] = 4.0,
    is_training: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, float]:
    """Concatenate ``[ref_wav (cropped to 1~4s)] + [silence_sec zeros] + [mix_wav]``.

    Returns:
        ``(combined_waveform, ref_used_seconds)``.
    """
    if ref_wav is None or ref_wav.numel() == 0:
        return mix_wav, 0.0

    ref_seg, ref_used = crop_reference_waveform(
        ref_wav,
        sample_rate=sample_rate,
        ref_min_sec=ref_min_sec,
        ref_max_sec=ref_max_sec,
        is_training=is_training,
        rng=rng,
    )

    sil_samples = max(0, int(round(silence_sec * sample_rate)))
    if sil_samples > 0:
        silence = torch.zeros(sil_samples, dtype=mix_wav.dtype)
        combined = torch.cat([ref_seg, silence, mix_wav], dim=0)
    else:
        combined = torch.cat([ref_seg, mix_wav], dim=0)

    return combined.contiguous(), ref_used


def concat_features_with_segment_ids(
    ref_feats: Optional[torch.Tensor],
    mix_feats: torch.Tensor,
    *,
    max_total_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Feature-level concatenation of ``ref_feats`` (seg_id=0) and ``mix_feats`` (seg_id=1) without silence.

    Args:
        ref_feats: ``[T_ref, D]`` (or ``None`` for single-speaker ASR without enrollment).
        mix_feats: ``[T_mix, D]`` target/mixed audio features.
        max_total_frames: Optional cap on combined frame length (e.g. 3000 frames = 30s for Whisper).

    Returns:
        ``(combined_feats [T_total, D], segment_ids [T_total])`` with ``0`` on ref frames and ``1`` on mix frames.
    """
    if ref_feats is None or ref_feats.shape[0] == 0:
        feats = mix_feats[:max_total_frames] if (max_total_frames and mix_feats.shape[0] > max_total_frames) else mix_feats
        seg_ids = torch.ones((feats.shape[0],), dtype=torch.long)
        return feats.contiguous(), seg_ids

    t_ref = int(ref_feats.shape[0])
    if max_total_frames is not None and t_ref + int(mix_feats.shape[0]) > max_total_frames:
        max_mix = max(1, max_total_frames - t_ref)
        mix_feats = mix_feats[:max_mix]

    t_mix = int(mix_feats.shape[0])
    combined = torch.cat([ref_feats, mix_feats], dim=0).contiguous()
    seg_ids = torch.cat(
        [
            torch.zeros((t_ref,), dtype=torch.long),
            torch.ones((t_mix,), dtype=torch.long),
        ],
        dim=0,
    )
    return combined, seg_ids


@DATASET_REGISTRY.register("ts_asr", aliases=["cocktail_ts_asr", "ts_asr_offline"])
class CocktailTSASRDataset(RecordAudioDataset):
    """Offline JSONL dataset for Target-Speaker ASR evaluation and training.

    Expected JSONL keys (customizable via ``field_map``):
        - ``id``: utterance ID
        - ``mix_audio`` (fallback: ``audio_path`` / ``audio_filepath``): target/mixed audio path
        - ``ref_audio`` (optional): enrollment/reference speaker audio path
        - ``target`` (fallback: ``text``): target speaker transcription (``""`` for negative samples)
        - ``duration`` (optional): duration in seconds
        - ``prompt`` (optional): overrides ``default_prompt``
        - Any extra keys (``snr_db``, ``num_interferers``, ``is_negative``, ``scenario``, ``speaker_id``)
          are preserved in ``sample.metadata`` for subgroup evaluation and external baseline wrappers.
    """

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        manifest_path: Union[str, Path],
        audio_root: Union[str, Path] = "",
        field_map: Optional[Mapping[str, str]] = None,
        default_prompt: str = COCKTAIL_STANDARD_PROMPT,
        default_system_prompt: Optional[str] = None,
        concat_mode: str = "concat",
        silence_sec: float = 1.0,
        ref_min_sec: float = 1.0,
        ref_max_sec: Optional[float] = 4.0,
        skip_feature_extraction: bool = False,
        duration_includes_ref: Optional[bool] = None,
        min_duration: float = 0.0,
        max_duration: Optional[float] = None,
        max_total_duration: Optional[float] = None,
        is_training: bool = False,
    ) -> None:
        super().__init__(
            processor=processor,
            default_prompt=default_prompt,
            default_system_prompt=default_system_prompt,
            min_duration=min_duration,
            max_duration=max_duration,
            is_training=is_training,
        )
        mode = str(concat_mode).lower()
        if mode not in {"concat", "segment", "mix_only"}:
            raise ValueError(
                f"Unsupported concat_mode '{concat_mode}'. Use 'concat', 'segment', or 'mix_only'."
            )
        self.concat_mode = mode
        self.silence_sec = float(silence_sec)
        self.ref_min_sec = float(ref_min_sec)
        self.ref_max_sec = float(ref_max_sec) if ref_max_sec is not None else None
        self.skip_feature_extraction = bool(skip_feature_extraction)
        self.duration_includes_ref: Optional[bool] = (
            bool(duration_includes_ref) if duration_includes_ref is not None else None
        )
        effective_max_total = max_total_duration or max_duration or 30.0
        self.max_total_frames = int(round(float(effective_max_total) * 100.0))
        self.audio_root = Path(audio_root) if audio_root else None
        self.field_map = dict(field_map or {})

        records = self._parse_manifest(Path(manifest_path), fallback_prompt=default_prompt)
        skipped = self._set_records(records)
        if skipped > 0:
            logger.info("Filtered %d TS-ASR records outside duration bounds.", skipped)
        logger.info(
            "Loaded CocktailTSASRDataset (%s, concat_mode=%s) with %d samples.",
            manifest_path,
            self.concat_mode,
            len(self.records),
        )

    _COMBINED_DURATION_SOURCES = frozenset(
        {"ami_sdm", "ami_ihm", "alimeeting", "alimeeting_near", "aishell4", "aishell4_test", "ramc"}
    )

    def get_durations(self) -> List[float]:
        """Return effective combined audio durations (mix + ref [+ silence]) without double-counting ref.

        Handles both manifest conventions seamlessly:
          1. Slice metadata (``start``/``end`` and optional ``ref_start``/``ref_end``): computes exact
             ``mix_dur + ref_dur`` directly.
          2. Combined-duration manifests (``duration_includes_ref=True`` in config or record, Stage-3
             CoT manifests with ``use_cot``, or real-meeting sources from ``prepare_real_ts_data.py``):
             uses ``rec.duration`` directly without adding ``ref_max_sec`` a second time.
          3. Mix-only manifests (e.g. evaluation suites from ``prepare_ts_eval.py``): adds
             ``ref_max_sec`` (+ ``silence_sec`` in ``concat`` mode).
        """
        max_total_sec = float(self.max_total_frames) / 100.0
        ref_extra = float(self.ref_max_sec or 0.0)
        sil_extra = self.silence_sec if self.concat_mode == "concat" else 0.0
        durations: List[float] = []
        for rec in self.records:
            meta = rec.metadata or {}
            base_dur = float(rec.duration) if float(rec.duration) > 0.0 else 10.0
            has_ref = bool(meta.get("ref_audio_path"))
            if self.concat_mode not in {"segment", "concat"} or not has_ref:
                durations.append(min(max_total_sec, base_dur))
                continue

            # 1. Exact slice bounds present (e.g. AliMeeting, AISHELL-4, MagicData-RAMC)
            if meta.get("start") is not None and meta.get("end") is not None:
                mix_dur = max(0.0, float(meta["end"]) - float(meta["start"]))
                if meta.get("ref_start") is not None and meta.get("ref_end") is not None:
                    raw_ref = max(0.0, float(meta["ref_end"]) - float(meta["ref_start"]))
                    ref_dur = min(ref_extra, raw_ref) if ref_extra > 0.0 else raw_ref
                else:
                    ref_dur = ref_extra
                if mix_dur > 0.0:
                    durations.append(min(max_total_sec, mix_dur + ref_dur + sil_extra))
                    continue

            # 2. Explicit or auto-detected combined-duration manifest (already includes ref_dur)
            if self.duration_includes_ref is not None:
                already_combined = self.duration_includes_ref
            elif meta.get("duration_includes_ref") is not None:
                already_combined = bool(meta["duration_includes_ref"])
            else:
                src_tag = str(meta.get("source") or "").lower()
                already_combined = (
                    src_tag in self._COMBINED_DURATION_SOURCES
                    or "use_cot" in meta
                    or meta.get("mix_blob_offset") is not None
                )

            if already_combined:
                est = min(max_total_sec, base_dur + sil_extra)
            else:
                est = min(max_total_sec, base_dur + ref_extra + sil_extra)
            durations.append(est)
        return durations

    def _resolve_path(self, raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        p = Path(str(raw))
        if p.is_absolute() or self.audio_root is None:
            return str(p)
        return str(self.audio_root / p)

    def _parse_manifest(self, path: Path, *, fallback_prompt: str) -> List[AudioRecord]:
        if not path.is_file():
            raise FileNotFoundError(f"TS-ASR manifest not found: {path}")

        id_key = self.field_map.get("id", "id")
        mix_key = self.field_map.get("mix_audio", "mix_audio")
        ref_key = self.field_map.get("ref_audio", "ref_audio")
        dur_key = self.field_map.get("duration", "duration")
        prompt_key = self.field_map.get("prompt", "prompt")
        target_key = self.field_map.get("target", "target")
        sys_key = self.field_map.get("system_prompt", "system_prompt")
        known = {
            id_key,
            mix_key,
            "audio_path",
            "audio_filepath",
            ref_key,
            dur_key,
            prompt_key,
            target_key,
            "text",
            sys_key,
        }

        records: List[AudioRecord] = []
        with path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                raw_mix = item.get(mix_key) or item.get("audio_path") or item.get("audio_filepath")
                raw_ref = item.get(ref_key)
                mix_path = self._resolve_path(raw_mix)
                ref_path = self._resolve_path(raw_ref)

                target_val = item.get(target_key)
                if target_val is None:
                    target_val = item.get("text", "")

                meta = {k: v for k, v in item.items() if k not in known}
                meta["mix_audio_path"] = mix_path
                meta["ref_audio_path"] = ref_path

                records.append(
                    AudioRecord(
                        id=str(item.get(id_key, f"{path.stem}_{line_num}")),
                        audio=mix_path,
                        duration=float(item.get(dur_key, 0.0) or 0.0),
                        prompt=str(item.get(prompt_key) or fallback_prompt),
                        target=str(target_val),
                        system_prompt=item.get(sys_key),
                        audio_path=mix_path,
                        metadata=meta,
                    )
                )
        return records

    def _load_audio_entry(
        self,
        path: Any,
        *,
        sample_rate: Optional[int] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        channel: Optional[int] = None,
        blob_offset: Optional[int] = None,
        blob_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        if blob_offset is not None and blob_size is not None:
            with open(str(path), "rb") as bf:
                bf.seek(int(blob_offset))
                raw_bytes = bf.read(int(blob_size))
            return self.processor.load_audio(
                {"bytes": raw_bytes},
                sample_rate=sample_rate,
                start_sec=start_sec,
                end_sec=end_sec,
                channel=channel,
            )
        return self.processor.load_audio(
            path,
            sample_rate=sample_rate,
            start_sec=start_sec,
            end_sec=end_sec,
            channel=channel,
        )

    def record_to_sample(self, record: AudioRecord) -> AudioSample:
        prompt = record.prompt if record.prompt else self.default_prompt
        sys_prompt = (
            record.system_prompt
            if record.system_prompt is not None
            else self.default_system_prompt
        )
        meta = dict(record.metadata or {})

        # External file-based predictors (e.g. Xiaomi-CocktailASR-1 HF wrapper) read paths directly
        # from sample.metadata, avoiding redundant feature extraction during evaluation.
        if self.skip_feature_extraction:
            dummy_feat = torch.zeros(1, dtype=torch.float32)
            return AudioSample(
                id=record.id,
                audio_features=dummy_feat,
                duration=float(record.duration),
                prompt=prompt,
                target=record.target,
                system_prompt=sys_prompt,
                audio_path=record.audio_path,
                include_audio=True,
                metadata=meta,
            )

        if record.audio is None:
            raise ValueError(f"TS-ASR record '{record.id}' is missing mix_audio.")

        mix_wav, mix_dur = self._load_audio_entry(
            record.audio,
            sample_rate=record.sample_rate,
            start_sec=meta.get("start"),
            end_sec=meta.get("end"),
            channel=meta.get("channel"),
            blob_offset=meta.get("mix_blob_offset"),
            blob_size=meta.get("mix_blob_size"),
        )

        ref_path = meta.get("ref_audio_path")
        audio_segment_ids: Optional[torch.Tensor] = None

        if self.concat_mode == "segment" and ref_path:
            ref_wav, _ = self._load_audio_entry(
                ref_path,
                start_sec=meta.get("ref_start"),
                end_sec=meta.get("ref_end"),
                channel=meta.get("ref_channel"),
                blob_offset=meta.get("ref_blob_offset"),
                blob_size=meta.get("ref_blob_size"),
            )
            ref_seg, ref_used_sec = crop_reference_waveform(
                ref_wav,
                sample_rate=self.processor.sample_rate,
                ref_min_sec=self.ref_min_sec,
                ref_max_sec=self.ref_max_sec,
                is_training=self.is_training,
            )
            # Extract ref and mix features independently (zero silence gap, zero STFT window bleed)
            ref_feats = self.processor.extract_features(ref_seg, is_training=False)
            mix_feats = self.processor.extract_features(mix_wav, is_training=self.is_training)
            feats, audio_segment_ids = concat_features_with_segment_ids(
                ref_feats,
                mix_feats,
                max_total_frames=self.max_total_frames,
            )
            meta["ref_used_sec"] = ref_used_sec
            duration = ref_used_sec + mix_dur
        elif self.concat_mode == "segment":
            mix_feats = self.processor.extract_features(mix_wav, is_training=self.is_training)
            feats, audio_segment_ids = concat_features_with_segment_ids(
                None, mix_feats, max_total_frames=self.max_total_frames
            )
            duration = float(record.duration) if record.duration > 0.0 else mix_dur
        elif self.concat_mode == "concat" and ref_path:
            ref_wav, _ = self._load_audio_entry(
                ref_path,
                start_sec=meta.get("ref_start"),
                end_sec=meta.get("ref_end"),
                channel=meta.get("ref_channel"),
                blob_offset=meta.get("ref_blob_offset"),
                blob_size=meta.get("ref_blob_size"),
            )
            combined_wav, ref_used_sec = concat_reference_and_mixture(
                ref_wav,
                mix_wav,
                sample_rate=self.processor.sample_rate,
                silence_sec=self.silence_sec,
                ref_min_sec=self.ref_min_sec,
                ref_max_sec=self.ref_max_sec,
                is_training=self.is_training,
            )
            meta["ref_used_sec"] = ref_used_sec
            duration = float(combined_wav.numel()) / float(self.processor.sample_rate)
            feats = self.processor.extract_features(combined_wav, is_training=self.is_training)
        else:
            duration = float(record.duration) if record.duration > 0.0 else mix_dur
            feats = self.processor.extract_features(mix_wav, is_training=self.is_training)

        return AudioSample(
            id=record.id,
            audio_features=feats,
            duration=duration,
            prompt=prompt,
            target=record.target,
            system_prompt=sys_prompt,
            audio_path=record.audio_path,
            include_audio=True,
            audio_segment_ids=audio_segment_ids,
            metadata=meta,
        )
