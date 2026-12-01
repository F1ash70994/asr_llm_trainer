"""CSV / TSV tabular manifest dataset reader with declarative field_map support."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import List, Mapping, Optional, Union

from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioRecord, RecordAudioDataset
from src.data.processor import AudioProcessor

logger = logging.getLogger(__name__)


@DATASET_REGISTRY.register("csv", aliases=["tsv"])
class CsvAudioDataset(RecordAudioDataset):
    """Loads CSV or TSV manifests (e.g., CommonVoice ``validated.tsv``, custom benchmark CSVs)."""

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        manifest_path: Union[str, Path],
        delimiter: Optional[str] = None,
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
        path = Path(manifest_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV/TSV manifest not found: {path}")

        sep = delimiter or ("\t" if path.suffix.lower() == ".tsv" else ",")
        fmap = dict(field_map or {})
        id_col = fmap.get("id", "id")
        audio_col = fmap.get("audio", "audio_path")
        dur_col = fmap.get("duration", "duration")
        prompt_col = fmap.get("prompt", "prompt")
        target_col = fmap.get("target", "target")
        sys_col = fmap.get("system_prompt", "system_prompt")
        audio_prefix = Path(audio_root) if audio_root else None

        records: List[AudioRecord] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=sep)
            for idx, row in enumerate(reader, start=1):
                raw_audio = row.get(audio_col) or row.get("path") or row.get("audio")
                if not raw_audio:
                    continue
                p = Path(raw_audio)
                resolved = str(audio_prefix / p) if (audio_prefix and not p.is_absolute()) else str(p)
                raw_dur = row.get(dur_col)
                dur = float(raw_dur) if raw_dur not in (None, "") else 0.0
                target_val = row.get(target_col)
                if target_val is None:
                    target_val = row.get("sentence") or row.get("text") or ""

                records.append(
                    AudioRecord(
                        id=str(row.get(id_col) or f"{path.stem}_{idx}"),
                        audio=resolved,
                        duration=dur,
                        prompt=row.get(prompt_col) or None,
                        target=str(target_val),
                        system_prompt=row.get(sys_col) or None,
                        audio_path=resolved,
                    )
                )

        skipped = self._set_records(records)
        if skipped > 0:
            logger.info("Filtered %d CSV/TSV records outside duration bounds.", skipped)
        logger.info("Loaded CsvAudioDataset (%s) with %d samples.", path, len(self.records))
