"""HuggingFace datasets / Parquet / Arrow reader with zero-copy memory audio loading and field_map."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioRecord, AudioSample, BaseAudioDataset
from src.data.hf_utils import disable_hf_audio_decoding, load_hf_audio_table, read_hf_column
from src.data.processor import AudioProcessor
from src.data.text_override import TextOverrideEntry, load_text_override_entries

logger = logging.getLogger(__name__)


@DATASET_REGISTRY.register("huggingface", aliases=["hf", "parquet"])
class HuggingFaceAudioDataset(BaseAudioDataset):
    """Loads HuggingFace Hub datasets, ``save_to_disk`` folders, or local Parquet/Arrow files directly.

    Zero disk conversion required: reads in-memory HF Audio dicts (``{"array", "sampling_rate"}``)
    directly through ``AudioProcessor`` and maps arbitrary dataset schemas via ``field_map``, e.g.::

        name: "huggingface"
        path: "openslr/librispeech_asr"
        subset: "clean"
        split: "test"
        field_map:
          id: "id"
          audio: "audio"
          target: "text"
    """

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        path: Optional[str] = None,
        subset: Optional[str] = None,
        split: str = "train",
        data_files: Optional[Union[str, Sequence[str], Mapping[str, Any]]] = None,
        load_from_disk: bool = False,
        hf_dataset: Any = None,
        field_map: Optional[Mapping[str, str]] = None,
        default_prompt: str = "Transcribe the audio accurately.",
        default_system_prompt: Optional[str] = None,
        min_duration: float = 0.0,
        max_duration: Optional[float] = None,
        default_duration: float = 5.0,
        max_samples: Optional[int] = None,
        trust_remote_code: bool = False,
        text_override_path: Optional[str] = None,
        drop_unmatched_text_override: bool = True,
        is_training: bool = True,
    ) -> None:
        super().__init__(
            processor=processor,
            default_prompt=default_prompt,
            default_system_prompt=default_system_prompt,
            min_duration=min_duration,
            max_duration=max_duration,
            is_training=is_training,
        )
        self.field_map = dict(field_map or {})
        self.default_duration = float(default_duration)
        self._text_override: Optional[Dict[str, TextOverrideEntry]] = (
            load_text_override_entries(text_override_path) if text_override_path else None
        )
        self.drop_unmatched_text_override = bool(drop_unmatched_text_override)

        if hf_dataset is not None:
            ds = disable_hf_audio_decoding(hf_dataset)
        else:
            ds = load_hf_audio_table(
                path=path,
                subset=subset,
                split=split,
                data_files=data_files,
                load_from_disk=load_from_disk,
                trust_remote_code=trust_remote_code,
            )

        if max_samples is not None and int(max_samples) > 0:
            limit = min(int(max_samples), len(ds))
            ds = ds.select(range(limit)) if hasattr(ds, "select") else ds[:limit]

        self._dataset = ds
        self._indices, self._durations = self._build_index_and_durations()
        logger.info(
            "Loaded HuggingFaceAudioDataset (%s/%s/%s) with %d samples (total %.2f hours).",
            path or "in-memory",
            subset or "-",
            split,
            len(self._indices),
            sum(self._durations) / 3600.0,
        )

    def _lookup_override(self, utt_id: str) -> Optional[TextOverrideEntry]:
        if self._text_override is None:
            return None
        entry = self._text_override.get(utt_id)
        if entry is None:
            entry = self._text_override.get(Path(utt_id).stem)
        return entry

    def _build_index_and_durations(self) -> tuple[List[int], List[float]]:
        total = len(self._dataset)
        dur_col = self.field_map.get("duration", "duration")
        id_col = self.field_map.get("id", "id")
        column_names = getattr(self._dataset, "column_names", None)

        raw_durations: Optional[Sequence[Any]] = None
        if column_names is not None and dur_col in column_names:
            raw_durations = read_hf_column(self._dataset, dur_col)

        raw_ids: Optional[Sequence[Any]] = None
        if self._text_override is not None and column_names is not None and id_col in column_names:
            raw_ids = read_hf_column(self._dataset, id_col)

        indices: List[int] = []
        durations: List[float] = []
        dropped_unmatched = 0
        for idx in range(total):
            dur = (
                float(raw_durations[idx])
                if raw_durations is not None and raw_durations[idx] is not None
                else 0.0
            )
            if self._text_override is not None:
                raw_id = str(raw_ids[idx]) if raw_ids is not None else f"hf_{idx}"
                ov = self._lookup_override(raw_id)
                if ov is None and self.drop_unmatched_text_override:
                    dropped_unmatched += 1
                    continue
                if ov is not None and dur <= 0.0 and ov.duration is not None:
                    dur = ov.duration
            if not self._within_duration_bounds(dur):
                continue
            indices.append(idx)
            durations.append(dur if dur > 0.0 else self.default_duration)

        if dropped_unmatched > 0:
            logger.info(
                "text_override matched %d / %d samples (dropped %d unmatched).",
                len(indices),
                len(indices) + dropped_unmatched,
                dropped_unmatched,
            )
        return indices, durations

    def __len__(self) -> int:
        return len(self._indices)

    def get_durations(self) -> List[float]:
        return list(self._durations)

    def __getitem__(self, index: int) -> AudioSample:
        raw_idx = self._indices[index]
        row = self._dataset[raw_idx]

        id_col = self.field_map.get("id", "id")
        audio_col = self.field_map.get("audio", "audio")
        target_col = self.field_map.get("target", "text")
        prompt_col = self.field_map.get("prompt", "prompt")
        dur_col = self.field_map.get("duration", "duration")
        sys_col = self.field_map.get("system_prompt", "system_prompt")

        audio_val = row.get(audio_col)
        audio_path = (
            audio_val.get("path")
            if isinstance(audio_val, Mapping)
            else (str(audio_val) if isinstance(audio_val, (str, Path)) else None)
        )

        target_val = row.get(target_col)
        if target_val is None:
            for fallback in ("target", "text", "sentence", "transcription"):
                if fallback in row and row[fallback] is not None:
                    target_val = row[fallback]
                    break
            else:
                target_val = ""

        utt_id_str = str(row.get(id_col, f"hf_{raw_idx}"))
        dur_val = float(row.get(dur_col, 0.0) or 0.0)
        ov = self._lookup_override(utt_id_str)
        if ov is not None:
            target_val = ov.text
            if dur_val <= 0.0 and ov.duration is not None:
                dur_val = ov.duration

        record = AudioRecord(
            id=utt_id_str,
            audio=audio_val,
            duration=dur_val,
            prompt=str(row[prompt_col]) if row.get(prompt_col) else None,
            target=str(target_val),
            system_prompt=row.get(sys_col),
            audio_path=audio_path,
        )
        return self.record_to_sample(record)
