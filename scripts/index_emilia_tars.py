#!/usr/bin/env python3
"""Zero-unpack multiprocessing byte-offset indexer for Emilia WebDataset ``.tar`` archives.

Instead of extracting terabytes of tiny ``.mp3`` files to disk, this script scans ``.tar`` headers
in parallel and writes a lightweight JSONL index containing ``(tar_path, tar_offset, tar_size)``,
``text``, ``duration``, and ``speaker_id``. ``DynamicCocktailTSASRDataset`` then seeks directly
to the exact byte range in O(1) time with zero disk duplication.

Example:
    python scripts/index_emilia_tars.py \
      --emilia_root /mnt/yanshuchang/lizhou/data/Emilia-Dataset \
      --max_zh_tars 30 \
      --max_en_tars 20 \
      --min_dnsmos 3.0 \
      --min_utts_per_speaker 2 \
      --workers 16 \
      --output_dir data/emilia_index
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.paths import data_path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a"}


def _stem_key(member_name: str) -> str:
    """Normalize tar member name to its extensionless stem (e.g. ``a/b/foo.mp3`` -> ``foo``)."""
    name = member_name.strip().lstrip("./")
    p = Path(name)
    return p.stem


def _scan_single_tar(
    tar_path_str: str,
    min_duration: float,
    max_duration: float,
    min_dnsmos: float,
) -> Tuple[str, List[Dict[str, Any]], int]:
    """Scan one uncompressed ``.tar`` archive and pair each ``.json`` metadata with its audio byte span."""
    tar_path = Path(tar_path_str)
    audio_spans: Dict[str, Tuple[int, int]] = {}
    meta_entries: Dict[str, Dict[str, Any]] = {}
    skipped = 0

    try:
        with tarfile.open(tar_path, mode="r:") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                suffix = Path(member.name).suffix.lower()
                key = _stem_key(member.name)
                if suffix in _AUDIO_EXTS:
                    audio_spans[key] = (int(member.offset_data), int(member.size))
                elif suffix == ".json":
                    f_obj = tf.extractfile(member)
                    if f_obj is None:
                        continue
                    try:
                        obj = json.loads(f_obj.read().decode("utf-8", errors="ignore"))
                    except Exception:
                        skipped += 1
                        continue
                    meta_entries[key] = obj
    except Exception as exc:
        logger.warning("Failed scanning tar %s: %s", tar_path, exc)
        return tar_path_str, [], skipped

    records: List[Dict[str, Any]] = []
    for key, meta in meta_entries.items():
        span = audio_spans.get(key)
        if span is None:
            skipped += 1
            continue
        offset, size = span
        if size <= 0:
            skipped += 1
            continue

        text = str(meta.get("text") or "").strip()
        if not text:
            skipped += 1
            continue

        dur = float(meta.get("duration", 0.0) or 0.0)
        if dur < min_duration or dur > max_duration:
            skipped += 1
            continue

        dnsmos = meta.get("dnsmos")
        if min_dnsmos > 0.0 and dnsmos is not None and float(dnsmos) < min_dnsmos:
            skipped += 1
            continue

        spk = str(meta.get("speaker") or meta.get("speaker_id") or "").strip()
        if not spk:
            # Fallback: strip trailing _W000000 utterance suffix from Emilia IDs (ZH_B00000_S00000_W000000)
            utt_id_raw = str(meta.get("id") or key)
            parts = utt_id_raw.rsplit("_W", 1)
            spk = parts[0] if len(parts) == 2 else utt_id_raw

        records.append(
            {
                "id": str(meta.get("id") or key),
                "tar_path": tar_path_str,
                "tar_offset": offset,
                "tar_size": size,
                "text": text,
                "duration": round(dur, 3),
                "speaker_id": spk,
                "language": str(meta.get("language") or ""),
            }
        )
    return tar_path_str, records, skipped


def index_language_split(
    tar_dir: Path,
    *,
    output_path: Path,
    max_tars: Optional[int],
    min_duration: float,
    max_duration: float,
    min_dnsmos: float,
    min_utts_per_speaker: int,
    workers: int,
) -> Dict[str, Any]:
    tar_files = sorted(tar_dir.glob("*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"No .tar archives found under {tar_dir}")
    if max_tars is not None and max_tars > 0:
        tar_files = tar_files[:max_tars]

    logger.info("Indexing %d tar archive(s) under %s using %d worker(s)...", len(tar_files), tar_dir, workers)
    raw_records: List[Dict[str, Any]] = []
    total_skipped = 0

    if workers <= 1 or len(tar_files) == 1:
        for tp in tar_files:
            _, recs, sk = _scan_single_tar(str(tp), min_duration, max_duration, min_dnsmos)
            raw_records.extend(recs)
            total_skipped += sk
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_scan_single_tar, str(tp), min_duration, max_duration, min_dnsmos)
                for tp in tar_files
            ]
            done = 0
            for fut in as_completed(futs):
                _, recs, sk = fut.result()
                raw_records.extend(recs)
                total_skipped += sk
                done += 1
                if done % 10 == 0 or done == len(tar_files):
                    logger.info("  Scanned %d / %d tars (%d raw records so far)...", done, len(tar_files), len(raw_records))

    # Filter speakers with < min_utts_per_speaker utterances (required for distinct ref + target pairs)
    by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in raw_records:
        by_spk[rec["speaker_id"]].append(rec)

    kept_records: List[Dict[str, Any]] = []
    kept_speakers = 0
    dropped_singleton_utts = 0
    for spk in sorted(by_spk.keys()):
        utts = by_spk[spk]
        if len(utts) >= min_utts_per_speaker:
            kept_speakers += 1
            kept_records.extend(utts)
        else:
            dropped_singleton_utts += len(utts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_hours = sum(float(r["duration"]) for r in kept_records) / 3600.0
    summary = {
        "tar_count": len(tar_files),
        "kept_records": len(kept_records),
        "kept_speakers": kept_speakers,
        "total_hours": round(total_hours, 2),
        "dropped_singleton_utts": dropped_singleton_utts,
        "skipped_filtered": total_skipped,
        "output_path": str(output_path),
    }
    logger.info(
        "Wrote %s: %d utterances (%.2f hours, %d speakers >=%d utts; dropped %d singletons, %d filtered).",
        output_path,
        len(kept_records),
        total_hours,
        kept_speakers,
        min_utts_per_speaker,
        dropped_singleton_utts,
        total_skipped,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-unpack tar byte-offset indexer for Emilia-Dataset.")
    parser.add_argument("--emilia_root", type=str, default=data_path("Emilia-Dataset"))
    parser.add_argument(
        "--max_zh_tars",
        type=int,
        default=-1,
        help="Number of ZH tar archives to index (-1 for ALL tars, 0 to skip; ~40-50h/tar).",
    )
    parser.add_argument(
        "--max_en_tars",
        type=int,
        default=-1,
        help="Number of EN tar archives to index (-1 for ALL tars, 0 to skip; ~40h/tar).",
    )
    parser.add_argument("--min_duration", type=float, default=1.0)
    parser.add_argument("--max_duration", type=float, default=25.0)
    parser.add_argument("--min_dnsmos", type=float, default=3.0)
    parser.add_argument("--min_utts_per_speaker", type=int, default=2)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="data/emilia_index")
    return parser.parse_args()


def _resolve_lang_dir(root: Path, lang: str) -> Optional[Path]:
    for cand in (root / lang, root / "Emilia" / lang):
        if cand.is_dir() and any(cand.glob("*.tar")):
            return cand
    return None


def main() -> None:
    args = parse_args()
    root = Path(args.emilia_root)
    out_dir = Path(args.output_dir)

    if args.max_zh_tars != 0:
        zh_dir = _resolve_lang_dir(root, "ZH")
        if zh_dir is not None:
            index_language_split(
                zh_dir,
                output_path=out_dir / "emilia_zh.jsonl",
                max_tars=args.max_zh_tars if args.max_zh_tars > 0 else None,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                min_dnsmos=args.min_dnsmos,
                min_utts_per_speaker=args.min_utts_per_speaker,
                workers=args.workers,
            )
        else:
            logger.warning("Emilia ZH tar directory not found under %s (checked ZH/ and Emilia/ZH/).", root)

    if args.max_en_tars != 0:
        en_dir = _resolve_lang_dir(root, "EN")
        if en_dir is not None:
            index_language_split(
                en_dir,
                output_path=out_dir / "emilia_en.jsonl",
                max_tars=args.max_en_tars if args.max_en_tars > 0 else None,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                min_dnsmos=args.min_dnsmos,
                min_utts_per_speaker=args.min_utts_per_speaker,
                workers=args.workers,
            )
        else:
            logger.warning("Emilia EN tar directory not found under %s (checked EN/ and Emilia/EN/).", root)


if __name__ == "__main__":
    main()
