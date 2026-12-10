"""Zero-copy text label override loader (e.g. OpenSLR 145 LibriSpeech-PC restored punctuation & casing)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Union

logger = logging.getLogger(__name__)

_TEXT_OVERRIDE_CACHE: Dict[str, Dict[str, str]] = {}


def load_text_override_map(path: Union[str, Path]) -> Dict[str, str]:
    """Load an ``utt_id -> restored_text`` dictionary from a JSONL/JSON file or directory of manifests.

    Results are cached per resolved path within the process so multiple dataset splits sharing the
    same override directory (e.g. LibriSpeech clean + other) only parse disk files once.
    """
    p = Path(path)
    cache_key = str(p.resolve()) if p.exists() else str(p)
    if cache_key in _TEXT_OVERRIDE_CACHE:
        return _TEXT_OVERRIDE_CACHE[cache_key]
    if not p.exists():
        raise FileNotFoundError(
            f"text_override_path not found: {p}\n"
            "If using LibriSpeech-PC (OpenSLR 145), download & extract it first:\n"
            "  mkdir -p /lizhou/data/librispeech_pc && cd /lizhou/data/librispeech_pc\n"
            "  wget http://openslr.magicdatatech.com/resources/145/manifests.tar.gz && tar -xzf manifests.tar.gz"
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

    mapping: Dict[str, str] = {}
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

                raw_id = obj.get("id")
                if raw_id is not None and str(raw_id).strip():
                    utt_id = str(raw_id).strip()
                else:
                    fp_val = obj.get("audio_filepath") or obj.get("audio_path") or ""
                    utt_id = Path(str(fp_val)).stem
                if utt_id:
                    mapping[utt_id] = text_str

    logger.info("Loaded %d text override entries from %s (%d file(s)).", len(mapping), p, len(files))
    _TEXT_OVERRIDE_CACHE[cache_key] = mapping
    return mapping
