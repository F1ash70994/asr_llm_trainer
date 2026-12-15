"""Zero-copy text & real-duration override loader (e.g. OpenSLR 145 LibriSpeech-PC).

Provides both restored punctuation/capitalization text AND exact utterance durations so
length-grouped batching (``DistributedLengthGroupedSampler``) never falls back to a fake
``default_duration=5.0`` on HuggingFace corpora lacking a ``duration`` column (like LibriSpeech).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

from src.core.paths import data_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextOverrideEntry:
    text: str
    duration: Optional[float] = None


_ENTRY_CACHE: Dict[str, Dict[str, TextOverrideEntry]] = {}


def load_text_override_entries(path: Union[str, Path]) -> Dict[str, TextOverrideEntry]:
    """Load ``utt_id -> TextOverrideEntry(text, duration)`` from a JSONL/JSON file or directory.

    Results are cached per resolved path within the process so multiple splits sharing the same
    override directory (e.g. LibriSpeech clean + other) only parse disk files once.
    """
    p = Path(path)
    cache_key = str(p.resolve()) if p.exists() else str(p)
    if cache_key in _ENTRY_CACHE:
        return _ENTRY_CACHE[cache_key]

    if not p.exists():
        hint_dir = data_path("librispeech_pc")
        raise FileNotFoundError(
            f"text_override_path not found: {p}\n"
            "If using LibriSpeech-PC (OpenSLR 145), download & extract it first:\n"
            f"  mkdir -p {hint_dir} && cd {hint_dir}\n"
            "  wget --no-config --no-hsts http://openslr.magicdatatech.com/resources/145/manifests.tar.gz && tar -xzf manifests.tar.gz"
        )

    files: List[Path]
    if p.is_dir():
        files = sorted(
            f
            for f in p.rglob("*")
            if f.is_file() and f.suffix.lower() in {".json", ".jsonl"} and not f.name.startswith(".")
        )
        if not files:
            raise FileNotFoundError(f"No .json/.jsonl manifest files found under text_override_path directory: {p}")
    else:
        files = [p]

    mapping: Dict[str, TextOverrideEntry] = {}
    with_dur = 0
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                text = obj.get("text") if obj.get("text") is not None else obj.get("target")
                if text is None:
                    continue
                text_str = str(text).strip()
                if not text_str:
                    continue

                raw_dur = obj.get("duration")
                dur_val: Optional[float] = None
                if raw_dur is not None:
                    try:
                        d = float(raw_dur)
                        if d > 0.0:
                            dur_val = d
                            with_dur += 1
                    except (TypeError, ValueError):
                        pass

                raw_id = obj.get("id")
                if raw_id is not None and str(raw_id).strip():
                    utt_id = str(raw_id).strip()
                else:
                    fp_val = obj.get("audio_filepath") or obj.get("audio_path") or ""
                    utt_id = Path(str(fp_val)).stem
                if utt_id:
                    mapping[utt_id] = TextOverrideEntry(text=text_str, duration=dur_val)

    logger.info(
        "Loaded %d text override entries (%d with real durations) from %s (%d file(s)).",
        len(mapping),
        with_dur,
        p,
        len(files),
    )
    _ENTRY_CACHE[cache_key] = mapping
    return mapping


def load_text_override_map(path: Union[str, Path]) -> Dict[str, str]:
    """Convenience wrapper returning plain ``utt_id -> restored_text`` dictionary."""
    entries = load_text_override_entries(path)
    return {k: v.text for k, v in entries.items()}
