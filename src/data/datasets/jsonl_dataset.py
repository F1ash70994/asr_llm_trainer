"""JSONL manifest dataset reader built on RecordAudioDataset with flexible field_map support."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioRecord, RecordAudioDataset
from src.data.processor import AudioProcessor

logger = logging.getLogger(__name__)


@DATASET_REGISTRY.register("jsonl")
class JsonlAudioDataset(RecordAudioDataset):
    """Reads single or weighted multiple JSONL manifests into canonical ``AudioRecord`` entries.

    Supports custom column names via ``field_map``, e.g.::

        field_map:
          id: "utt_id"
          audio: "audio_filepath"
          duration: "duration"
          target: "text"
          prompt: "instruction"
    """

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        manifest_path: Optional[Union[str, Path]] = None,
        manifests: Optional[Sequence[Mapping[str, Any]]] = None,
        audio_root: Union[str, Path] = "",
        field_map: Optional[Mapping[str, str]] = None,
        default_prompt: str = "Transcribe the audio accurately.",
        default_system_prompt: Optional[str] = None,
        min_duration: float = 0.0,
        max_duration: Optional[float] = None,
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
        self.audio_root = Path(audio_root) if audio_root else None
        self.field_map = dict(field_map or {})

        manifest_specs: List[Mapping[str, Any]] = []
        if manifest_path is not None:
            manifest_specs.append(
                {"path": manifest_path, "weight": 1.0, "default_prompt": default_prompt}
            )
        if manifests:
            manifest_specs.extend(manifests)
        if not manifest_specs:
            raise ValueError("JsonlAudioDataset requires either 'manifest_path' or 'manifests'.")

        all_records: List[AudioRecord] = []
        for spec in manifest_specs:
            spec_records = self._parse_manifest(
                path=Path(spec["path"]),
                fallback_prompt=str(spec.get("default_prompt", default_prompt)),
                local_field_map={**self.field_map, **dict(spec.get("field_map", {}))},
            )
            weight = float(spec.get("weight", 1.0))
            if not spec_records or weight <= 0:
                continue
            int_repeats = int(math.floor(weight))
            frac = weight - int_repeats
            for _ in range(int_repeats):
                all_records.extend(spec_records)
            if frac > 0:
                take = max(1, int(round(len(spec_records) * frac)))
                all_records.extend(spec_records[:take])

        skipped = self._set_records(all_records)
        if skipped > 0:
            logger.info("Filtered %d JSONL records outside duration bounds.", skipped)
        logger.info(
            "Loaded JsonlAudioDataset with %d samples (total %.2f hours).",
            len(self.records),
            sum(self._durations) / 3600.0,
        )

    def _resolve_audio_path(self, raw_path: str) -> str:
        path = Path(raw_path)
        if path.is_absolute() or self.audio_root is None:
            return str(path)
        return str(self.audio_root / path)

    def _parse_manifest(
        self,
        *,
        path: Path,
        fallback_prompt: str,
        local_field_map: Mapping[str, str],
    ) -> List[AudioRecord]:
        if not path.is_file():
            raise FileNotFoundError(f"JSONL manifest not found: {path}")

        id_key = local_field_map.get("id", "id")
        audio_key = local_field_map.get("audio", "audio_path")
        dur_key = local_field_map.get("duration", "duration")
        prompt_key = local_field_map.get("prompt", "prompt")
        target_key = local_field_map.get("target", "target")
        sys_key = local_field_map.get("system_prompt", "system_prompt")
        known_keys = {
            id_key,
            audio_key,
            "audio_filepath",
            "tar_path",
            "tar_offset",
            "tar_size",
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
                raw_audio = item.get(audio_key) or item.get("audio_filepath")
                if raw_audio:
                    resolved_audio: Any = self._resolve_audio_path(str(raw_audio))
                    audio_path_str: Optional[str] = str(resolved_audio)
                elif (
                    item.get("tar_path") is not None
                    and item.get("tar_offset") is not None
                    and item.get("tar_size") is not None
                ):
                    tp = self._resolve_audio_path(str(item["tar_path"]))
                    resolved_audio = {
                        "tar_path": tp,
                        "tar_offset": int(item["tar_offset"]),
                        "tar_size": int(item["tar_size"]),
                    }
                    audio_path_str = tp
                else:
                    resolved_audio = None
                    audio_path_str = None
                target_val = item.get(target_key)
                if target_val is None:
                    target_val = item.get("text", "")

                records.append(
                    AudioRecord(
                        id=str(item.get(id_key, f"{path.stem}_{line_num}")),
                        audio=resolved_audio,
                        duration=float(item.get(dur_key, 0.0) or 0.0),
                        prompt=str(item.get(prompt_key) or fallback_prompt),
                        target=str(target_val),
                        system_prompt=item.get(sys_key),
                        audio_path=audio_path_str,
                        metadata={k: v for k, v in item.items() if k not in known_keys},
                    )
                )
        return records
