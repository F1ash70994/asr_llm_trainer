#!/usr/bin/env python3
"""Prepare zero-copy evaluation manifests strictly following Xiaomi-CocktailASR-1 Section 4.1.

Generates lightweight JSONL manifests (0 GB extra WAV disk for AliMeeting & LibriSpeech):
  1. AliMeeting-Far (Ch 0) & AliMeeting-Near from Eval_Ali / Test_Ali (Paper Table 2 & Table 3):
       - Utterance-level official TextGrid segmentation (each target utterance is one eval sample).
       - Leakage-free enrollment ref strictly outside [start, end] from the same speaker.
       - Tags each segment as ``overlap`` vs ``single`` for subgroup diagnostics.
  2. Full LibriSpeech test-clean single-speaker & negative rejection manifests (Paper Table 3 & 4).
  3. Full AISHELL-1 test negative rejection manifest (Paper Table 4).

Example:
    python scripts/prepare_paper_eval.py \
      --alimeeting_root /mnt/yanshuchang/lizhou/data/AliMeeting \
      --alimeeting_split Eval_Ali \
      --librispeech_manifest /mnt/yanshuchang/lizhou/data/librispeech_pc/manifests/test_clean.jsonl \
      --aishell1_manifest /mnt/yanshuchang/lizhou/data/AISHELL-1_full/manifests/test.jsonl \
      --output_dir data/paper_eval
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prepare_real_ts_data import (
    SessionUtterance,
    _extract_alimeeting_session_key,
    _extract_alimeeting_spk_key,
    _intervals_overlap,
    clean_transcript,
    parse_textgrid,
    write_jsonl,
)
from src.data.audio_mixing import infer_speaker_id
from src.data.datasets.ts_asr_dataset import COCKTAIL_STANDARD_PROMPT

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _pick_leakage_free_ref(
    target_utt: SessionUtterance,
    spk_utts: Sequence[SessionUtterance],
    all_session_utts: Sequence[SessionUtterance],
    *,
    rng: random.Random,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
) -> Optional[Tuple[str, float, float, int]]:
    """Pick a same-speaker reference strictly outside target's [start, end]."""
    candidates_clean: List[SessionUtterance] = []
    candidates_any: List[SessionUtterance] = []
    for u in spk_utts:
        if _intervals_overlap(u.start, u.end, target_utt.start, target_utt.end, margin=0.2):
            continue
        if u.duration < min_ref_sec:
            continue
        candidates_any.append(u)
        # Prefer solo utterances without overlapping interferers
        is_solo = not any(
            o.speaker_id != u.speaker_id and _intervals_overlap(u.start, u.end, o.start, o.end)
            for o in all_session_utts
        )
        if is_solo:
            candidates_clean.append(u)

    pool = candidates_clean or candidates_any
    if not pool:
        # Fallback: relax min_ref_sec to 0.8s if speaker only has short turns
        pool = [
            u
            for u in spk_utts
            if not _intervals_overlap(u.start, u.end, target_utt.start, target_utt.end, margin=0.1)
            and u.duration >= 0.8
        ]
    if not pool:
        return None

    ref_u = rng.choice(pool)
    r_start = ref_u.start
    r_end = min(ref_u.end, r_start + max_ref_sec)
    if ref_u.ref_audio_path:
        return ref_u.ref_audio_path, round(r_start, 3), round(r_end, 3), 0
    return ref_u.audio_path, round(r_start, 3), round(r_end, 3), 0


def _extract_meeting_base_key(stem: str) -> str:
    """Extract canonical meeting key ``Rxxxx_Mxxxx`` (stripping optional ``_MSxxx`` array suffix)."""
    import re

    m = re.search(r"(R\d+_M\d+)", stem, flags=re.IGNORECASE)
    return m.group(1).upper() if m else _extract_alimeeting_session_key(stem)


def build_alimeeting_eval_manifests(
    alimeeting_root: Path,
    split_name: str,
    output_dir: Path,
    *,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    max_utt_sec: float = 25.0,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Build paper-faithful AliMeeting-Far (Ch 0) & AliMeeting-Near utterance-level eval JSONLs."""
    split_root = alimeeting_root / split_name
    if not split_root.is_dir():
        raise FileNotFoundError(f"AliMeeting split directory not found: {split_root}")

    # Auto-detect far & near subdirs inside Eval_Ali / Test_Ali
    far_dir = next((p for p in sorted(split_root.iterdir()) if p.is_dir() and "far" in p.name.lower()), None)
    near_dir = next((p for p in sorted(split_root.iterdir()) if p.is_dir() and "near" in p.name.lower()), None)
    if far_dir is None:
        raise FileNotFoundError(f"No '*far*' directory found under {split_root}")
    logger.info("AliMeeting %s: far=%s, near=%s", split_name, far_dir, near_dir)

    # Index far-field WAVs by both exact key (Rxxxx_Mxxxx_MSxxx) and base meeting key (Rxxxx_Mxxxx)
    far_wavs: Dict[str, Path] = {}
    for wp in sorted(far_dir.rglob("*.wav")):
        exact_k = _extract_alimeeting_session_key(wp.stem).upper()
        base_k = _extract_meeting_base_key(wp.stem)
        far_wavs.setdefault(exact_k, wp)
        far_wavs.setdefault(base_k, wp)

    # Index near-field per-speaker headset WAVs by (base_meeting_key, spk_key)
    near_wavs: Dict[Tuple[str, str], Path] = {}
    if near_dir is not None:
        for wp in sorted(near_dir.rglob("*.wav")):
            base_k = _extract_meeting_base_key(wp.stem)
            spk_key = _extract_alimeeting_spk_key(wp.stem)
            if spk_key:
                near_wavs[(base_k, spk_key)] = wp

    tg_files = sorted(far_dir.rglob("*.TextGrid"))
    using_near_tg = False
    if not tg_files and near_dir is not None:
        tg_files = sorted(near_dir.rglob("*.TextGrid"))
        using_near_tg = True
    if not tg_files:
        raise FileNotFoundError(f"No .TextGrid files found under {split_root}")

    sessions: Dict[str, List[SessionUtterance]] = defaultdict(list)
    for tg_path in tg_files:
        exact_k = _extract_alimeeting_session_key(tg_path.stem).upper()
        base_k = _extract_meeting_base_key(tg_path.stem)
        far_wp = far_wavs.get(exact_k) or far_wavs.get(base_k)
        if far_wp is None:
            continue
        file_spk = _extract_alimeeting_spk_key(tg_path.stem) if using_near_tg else None
        for tier_name, xmin, xmax, raw_txt in parse_textgrid(tg_path):
            if xmax <= xmin + 0.1:
                continue
            text = clean_transcript(raw_txt)
            if not text:
                continue
            spk_key = _extract_alimeeting_spk_key(tier_name) or file_spk or tier_name
            near_wp = near_wavs.get((base_k, spk_key))
            sessions[base_k].append(
                SessionUtterance(
                    session_id=base_k,
                    speaker_id=f"{base_k}:{spk_key}",
                    audio_path=str(far_wp),
                    start=xmin,
                    end=xmax,
                    text=text,
                    num_channels=8,
                    ref_audio_path=str(near_wp) if near_wp is not None else None,
                    ref_num_channels=1,
                )
            )

    rng = random.Random(seed)
    far_records: List[Dict[str, Any]] = []
    near_records: List[Dict[str, Any]] = []
    skipped_no_ref = 0
    skipped_too_long = 0

    for s_key in sorted(sessions.keys()):
        all_utts = sorted(sessions[s_key], key=lambda u: (u.start, u.end))
        by_spk: Dict[str, List[SessionUtterance]] = defaultdict(list)
        for u in all_utts:
            by_spk[u.speaker_id].append(u)

        for idx, u in enumerate(all_utts):
            if u.duration > max_utt_sec:
                skipped_too_long += 1
                continue
            ref_info = _pick_leakage_free_ref(
                u,
                by_spk[u.speaker_id],
                all_utts,
                rng=rng,
                min_ref_sec=min_ref_sec,
                max_ref_sec=max_ref_sec,
            )
            if ref_info is None:
                skipped_no_ref += 1
                continue
            ref_path, r_start, r_end, r_ch = ref_info
            has_overlap = any(
                o.speaker_id != u.speaker_id and _intervals_overlap(u.start, u.end, o.start, o.end)
                for o in all_utts
            )
            scenario = "overlap" if has_overlap else "single"
            utt_id = f"ali_{split_name.lower()}_{s_key}_{idx:05d}"

            # Paper Section 4.1.1: AliMeeting-Far uses Channel 0
            far_records.append(
                {
                    "id": f"far_{utt_id}",
                    "mix_audio": u.audio_path,
                    "start": round(u.start, 3),
                    "end": round(u.end, 3),
                    "channel": 0,
                    "ref_audio": ref_path,
                    "ref_start": r_start,
                    "ref_end": r_end,
                    "ref_channel": r_ch,
                    "target": u.text,
                    "duration": round(u.duration, 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": scenario,
                    "is_negative": False,
                    "speaker_id": u.speaker_id,
                }
            )

            # Paper Section 4.1.2: AliMeeting-Near uses near-field headset recording
            if u.ref_audio_path:
                near_records.append(
                    {
                        "id": f"near_{utt_id}",
                        "mix_audio": u.ref_audio_path,
                        "start": round(u.start, 3),
                        "end": round(u.end, 3),
                        "channel": 0,
                        "ref_audio": ref_path,
                        "ref_start": r_start,
                        "ref_end": r_end,
                        "ref_channel": r_ch,
                        "target": u.text,
                        "duration": round(u.duration, 3),
                        "prompt": COCKTAIL_STANDARD_PROMPT,
                        "scenario": "near_single",
                        "is_negative": False,
                        "speaker_id": u.speaker_id,
                    }
                )

    tag = split_name.lower()
    far_path = output_dir / f"alimeeting_{tag}_far_ch0.jsonl"
    near_path = output_dir / f"alimeeting_{tag}_near.jsonl"
    write_jsonl(far_path, far_records)
    write_jsonl(near_path, near_records)
    logger.info(
        "[AliMeeting %s] Wrote far=%d (%s), near=%d (%s) | skipped: no_ref=%d, >%.0fs=%d",
        split_name,
        len(far_records),
        far_path,
        len(near_records),
        near_path,
        skipped_no_ref,
        max_utt_sec,
        skipped_too_long,
    )
    return far_path, near_path


def build_single_and_neg_from_jsonl(
    manifest_path: Path,
    output_dir: Path,
    *,
    prefix: str,
    build_single: bool = True,
    build_neg: bool = True,
    max_neg_samples: int = 0,
    seed: int = 42,
) -> Dict[str, Path]:
    """Build full single-speaker (Table 3) and negative-rejection (Table 4) manifests from a clean test JSONL."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    rows = [json.loads(ln) for ln in manifest_path.open("r", encoding="utf-8") if ln.strip()]

    by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    parsed_rows: List[Tuple[str, Dict[str, Any]]] = []
    for idx, r in enumerate(rows):
        audio = str(r.get("audio_path") or r.get("audio_filepath") or "")
        utt_id = str(r.get("id") or f"{prefix}_{idx:06d}")
        text = str(r.get("text") if r.get("text") is not None else r.get("target", "")).strip()
        if not audio or not text:
            continue
        spk = infer_speaker_id(row=r, utt_id=utt_id, audio_path=audio)
        rec = {
            "id": utt_id,
            "audio_path": audio,
            "text": text,
            "duration": float(r.get("duration", 0.0) or 0.0),
            "speaker_id": spk,
        }
        by_spk[spk].append(rec)
        parsed_rows.append((spk, rec))

    spks = sorted(by_spk.keys())
    rng = random.Random(seed)
    out_paths: Dict[str, Path] = {}

    if build_single:
        single_recs: List[Dict[str, Any]] = []
        for spk, r in parsed_rows:
            peers = [x for x in by_spk[spk] if x["id"] != r["id"]]
            if not peers:
                continue
            ref = rng.choice(peers)
            single_recs.append(
                {
                    "id": r["id"],
                    "ref_audio": ref["audio_path"],
                    "mix_audio": r["audio_path"],
                    "target": r["text"],
                    "duration": round(r["duration"], 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": "single_speaker",
                    "is_negative": False,
                    "speaker_id": spk,
                }
            )
        p = output_dir / f"{prefix}_single_full.jsonl"
        write_jsonl(p, single_recs)
        out_paths["single"] = p

    if build_neg:
        neg_pool = list(parsed_rows)
        if max_neg_samples > 0 and len(neg_pool) > max_neg_samples:
            rng.shuffle(neg_pool)
            neg_pool = neg_pool[:max_neg_samples]
        neg_recs: List[Dict[str, Any]] = []
        for spk, r in neg_pool:
            other_spks = [s for s in spks if s != spk]
            if not other_spks:
                continue
            other_spk = rng.choice(other_spks)
            neg_ref = rng.choice(by_spk[other_spk])
            neg_recs.append(
                {
                    "id": f"neg_{r['id']}",
                    "ref_audio": neg_ref["audio_path"],
                    "mix_audio": r["audio_path"],
                    "target": "",
                    "duration": round(r["duration"], 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": "negative",
                    "is_negative": True,
                    "speaker_id": other_spk,
                }
            )
        p = output_dir / f"{prefix}_neg_full.jsonl"
        write_jsonl(p, neg_recs)
        out_paths["neg"] = p

    return out_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Xiaomi-CocktailASR-1 paper benchmark manifests.")
    parser.add_argument("--alimeeting_root", type=str, default=None, help="AliMeeting root containing Eval_Ali / Test_Ali.")
    parser.add_argument(
        "--alimeeting_splits",
        nargs="+",
        default=["Eval_Ali", "Test_Ali"],
        help="AliMeeting splits to build (e.g. Eval_Ali Test_Ali).",
    )
    parser.add_argument("--librispeech_manifest", type=str, default=None, help="LibriSpeech test_clean JSONL path.")
    parser.add_argument("--aishell1_manifest", type=str, default=None, help="AISHELL-1 test JSONL path.")
    parser.add_argument("--max_aishell_neg", type=int, default=1000, help="Cap AISHELL-1 Neg count (0 = all 7,176).")
    parser.add_argument("--output_dir", type=str, default="data/paper_eval")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.alimeeting_root:
        ali_root = Path(args.alimeeting_root)
        for sp in args.alimeeting_splits:
            if (ali_root / sp).is_dir():
                try:
                    build_alimeeting_eval_manifests(ali_root, sp, out_dir, seed=args.seed)
                except FileNotFoundError as exc:
                    logger.warning("Skipping AliMeeting split %s: %s", sp, exc)
            else:
                logger.warning("Skipping missing AliMeeting split: %s", ali_root / sp)

    if args.librispeech_manifest:
        build_single_and_neg_from_jsonl(
            Path(args.librispeech_manifest),
            out_dir,
            prefix="librispeech",
            build_single=True,
            build_neg=True,
            max_neg_samples=0,
            seed=args.seed,
        )

    if args.aishell1_manifest:
        build_single_and_neg_from_jsonl(
            Path(args.aishell1_manifest),
            out_dir,
            prefix="aishell1",
            build_single=False,
            build_neg=True,
            max_neg_samples=args.max_aishell_neg,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
