"""Kaldi-style dataset directory reader (wav.scp + text + optional utt2dur / prompt)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioRecord, RecordAudioDataset
from src.data.processor import AudioProcessor

logger = logging.getLogger(__name__)


def _read_kaldi_kv_file(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            key = parts[0]
            val = parts[1].strip() if len(parts) > 1 else ""
            mapping[key] = val
    return mapping


@DATASET_REGISTRY.register("kaldi")
class KaldiAudioDataset(RecordAudioDataset):
    """Loads standard Kaldi directories containing ``wav.scp`` + optional ``text`` & ``utt2dur``."""

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        data_dir: Union[str, Path],
        wav_scp: str = "wav.scp",
        text_file: str = "text",
        utt2dur_file: str = "utt2dur",
        audio_root: Union[str, Path] = "",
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
        root = Path(data_dir)
        wav_path = root / wav_scp
        if not wav_path.is_file():
            raise FileNotFoundError(f"Kaldi wav.scp not found: {wav_path}")

        wav_map = _read_kaldi_kv_file(wav_path)
        text_path = root / text_file
        text_map = _read_kaldi_kv_file(text_path) if text_path.is_file() else {}
        dur_path = root / utt2dur_file
        dur_map = _read_kaldi_kv_file(dur_path) if dur_path.is_file() else {}
        audio_prefix = Path(audio_root) if audio_root else None

        records: List[AudioRecord] = []
        for utt_id, raw_audio in wav_map.items():
            if raw_audio.endswith("|"):
                logger.warning("Skipping piped wav.scp entry for %s (materialize wav/flac first).", utt_id)
                continue
            p = Path(raw_audio)
            resolved = str(audio_prefix / p) if (audio_prefix and not p.is_absolute()) else str(p)
            dur = float(dur_map[utt_id]) if utt_id in dur_map and dur_map[utt_id] else 0.0
            records.append(
                AudioRecord(
                    id=utt_id,
                    audio=resolved,
                    duration=dur,
                    prompt=None,
                    target=text_map.get(utt_id, ""),
                    audio_path=resolved,
                )
            )

        skipped = self._set_records(records)
        if skipped > 0:
            logger.info("Filtered %d Kaldi records outside duration bounds.", skipped)
        logger.info("Loaded KaldiAudioDataset (%s) with %d samples.", root, len(self.records))
