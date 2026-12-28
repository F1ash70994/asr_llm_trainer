#!/usr/bin/env python3
"""Prepare zero-copy real multi-speaker TS-ASR manifests (AISHELL-4, MagicData-RAMC, AliMeeting).

Zero extra WAV disk space required: outputs lightweight JSONL records containing ``mix_audio``
with ``(start, end, channel)`` and leakage-free ``ref_audio`` with ``(ref_start, ref_end, ref_channel)``
that ``CocktailTSASRDataset`` slices on-the-fly via ``soundfile``.

Features:
    - Utterance-aligned windowing (5s ~ 22s) so no target utterance is clipped mid-sentence.
    - Leakage-free enrollment: ``ref`` is always a non-overlapping solo utterance (or near-field
      headset track for AliMeeting) strictly outside the ``[start, end]`` mix window.
    - Realistic hard negative samples: same-session silent participants (same room/channel) with
      ``target = ""`` so the model cannot cheat via background noise fingerprinting.
    - Automatic multi-channel rotation (channels 0..7) on 8-mic far-field arrays (AISHELL-4 / AliMeeting).

Example:
    python scripts/prepare_real_ts_data.py \
      --aishell4_manifest /mnt/yanshuchang/lizhou/data/AISHELL-4/manifests/train.jsonl \
      --ramc_manifest /mnt/yanshuchang/lizhou/data/MagicData-RAMC/manifests/train.jsonl \
      --alimeeting_root /mnt/yanshuchang/lizhou/data/AliMeeting \
      --output_dir data/real_ts_train
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets.ts_asr_dataset import COCKTAIL_STANDARD_PROMPT
from src.data.eval_quality import (
    check_audio_slice_audible,
    is_recognizable_ref,
    is_recognizable_target,
)
from src.data.hf_utils import load_hf_audio_table, read_hf_column
from src.data.processor import AudioProcessor

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Common corpus non-speech / noise markup tags to strip before checking non-empty text
_NOISE_TAG_RE = re.compile(
    r"(<[^>]+>|\[[^\]]+\]|\([^)]*\)|\*+|SIL|NOISE|LAUGHTER|MUSIC|APPLAUSE)",
    flags=re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_transcript(text: str) -> str:
    """Strip corpus noise/markup tags and collapse whitespace."""
    cleaned = _NOISE_TAG_RE.sub("", str(text or ""))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    # Collapse spaces between CJK characters
    cleaned = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", cleaned)
    return cleaned


@dataclass
class SessionUtterance:
    session_id: str
    speaker_id: str
    audio_path: str
    start: float
    end: float
    text: str
    num_channels: int = 1
    ref_audio_path: Optional[str] = None
    ref_num_channels: int = 1

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def parse_textgrid(path: Path) -> List[Tuple[str, float, float, str]]:
    """Zero-dependency Praat TextGrid parser returning ``(tier_name, xmin, xmax, text)`` tuples."""
    content = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in content.splitlines()]
    entries: List[Tuple[str, float, float, str]] = []

    current_tier = ""
    xmin: Optional[float] = None
    xmax: Optional[float] = None

    # Long-form TextGrid parsing (standard in AliMeeting / AISHELL-4)
    if any("item [" in ln or "intervals [" in ln for ln in lines[:40]):
        for ln in lines:
            if ln.startswith("name ="):
                m = re.search(r'name\s*=\s*"([^"]*)"', ln)
                if m:
                    current_tier = m.group(1).strip()
            elif ln.startswith("xmin ="):
                try:
                    xmin = float(ln.split("=", 1)[1].strip())
                except ValueError:
                    xmin = None
            elif ln.startswith("xmax ="):
                try:
                    xmax = float(ln.split("=", 1)[1].strip())
                except ValueError:
                    xmax = None
            elif ln.startswith("text ="):
                m = re.search(r'text\s*=\s*"(.*)"', ln)
                txt = m.group(1).strip() if m else ""
                if current_tier and xmin is not None and xmax is not None and xmax > xmin and txt:
                    entries.append((current_tier, xmin, xmax, txt))
                xmin = None
                xmax = None
        return entries

    # Short-form TextGrid fallback
    idx = 0
    n = len(lines)
    while idx < n:
        if lines[idx] == '"IntervalTier"' and idx + 4 < n:
            current_tier = lines[idx + 1].strip('"').strip()
            try:
                num_intervals = int(lines[idx + 4])
            except ValueError:
                idx += 1
                continue
            pos = idx + 5
            for _ in range(num_intervals):
                if pos + 2 >= n:
                    break
                try:
                    s_val = float(lines[pos])
                    e_val = float(lines[pos + 1])
                except ValueError:
                    break
                txt = lines[pos + 2].strip('"').strip()
                if current_tier and e_val > s_val and txt:
                    entries.append((current_tier, s_val, e_val, txt))
                pos += 3
            idx = pos
        else:
            idx += 1
    return entries


def load_jsonl_sessions(
    manifest_path: Path,
    *,
    dataset_tag: str,
    num_channels: int = 1,
) -> Dict[str, List[SessionUtterance]]:
    """Load session-grouped utterances from AISHELL-4 or MagicData-RAMC JSONL manifests."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    sessions: Dict[str, List[SessionUtterance]] = defaultdict(list)
    skipped = 0
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            audio_path = str(obj.get("audio_path") or obj.get("audio_filepath") or "").strip()
            if not audio_path:
                skipped += 1
                continue
            start = float(obj.get("start", 0.0) or 0.0)
            end = float(obj.get("end", start + float(obj.get("duration", 0.0) or 0.0)) or 0.0)
            if end <= start + 0.1:
                skipped += 1
                continue
            text = clean_transcript(obj.get("text") or obj.get("target") or "")
            if not text:
                skipped += 1
                continue
            sess_id = str(obj.get("session_id") or Path(audio_path).stem)
            spk_id = str(obj.get("speaker_id") or "spk0")
            sessions[f"{dataset_tag}:{sess_id}"].append(
                SessionUtterance(
                    session_id=f"{dataset_tag}:{sess_id}",
                    speaker_id=f"{dataset_tag}:{sess_id}:{spk_id}",
                    audio_path=audio_path,
                    start=start,
                    end=end,
                    text=text,
                    num_channels=num_channels,
                )
            )

    total_utts = sum(len(v) for v in sessions.values())
    logger.info(
        "[%s] Loaded %d utterances across %d sessions from %s (skipped %d empty/invalid).",
        dataset_tag,
        total_utts,
        len(sessions),
        manifest_path,
        skipped,
    )
    return sessions


def _extract_alimeeting_session_key(stem: str) -> str:
    """Extract canonical meeting key ``Rxxxx_Mxxxx_MSxxx`` (or ``Rxxxx_Mxxxx``) from AliMeeting file stems."""
    m = re.search(r"(R\d+_M\d+_MS\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"(R\d+_M\d+)", stem, flags=re.IGNORECASE)
    return m2.group(1).upper() if m2 else stem


def _extract_alimeeting_base_key(stem: str) -> str:
    """Extract room+meeting base key ``Rxxxx_Mxxxx`` (stripping optional ``_MSxxx`` array suffix)."""
    m = re.search(r"(R\d+_M\d+)", stem, flags=re.IGNORECASE)
    return m.group(1).upper() if m else _extract_alimeeting_session_key(stem)


def _extract_alimeeting_spk_key(text: str) -> Optional[str]:
    """Extract canonical speaker ID ``SPKxxxx`` from TextGrid tier or near-field filename."""
    m = re.search(r"(SPK\d+)", text, flags=re.IGNORECASE)
    return m.group(1).upper() if m else None


def load_alimeeting_sessions(
    alimeeting_root: Path,
    *,
    far_subdir: str = "Train_Ali_far",
    near_subdir: str = "Train_Ali_near",
    dataset_tag: str = "alimeeting",
    far_num_channels: int = 8,
) -> Dict[str, List[SessionUtterance]]:
    """Load AliMeeting sessions pairing far-field 8-ch audio with near-field headset enrollment."""
    far_dir = alimeeting_root / far_subdir
    near_dir = alimeeting_root / near_subdir
    if not far_dir.is_dir():
        raise FileNotFoundError(f"AliMeeting far-field directory not found: {far_dir}")

    # Index far-field WAVs by both exact key (Rxxxx_Mxxxx_MSxxx) and base meeting key (Rxxxx_Mxxxx)
    far_wavs: Dict[str, Path] = {}
    for wp in sorted(far_dir.rglob("*.wav")):
        exact_k = _extract_alimeeting_session_key(wp.stem)
        base_k = _extract_alimeeting_base_key(wp.stem)
        far_wavs.setdefault(exact_k, wp)
        far_wavs.setdefault(base_k, wp)

    # Index near-field per-speaker headset WAVs by (base_meeting_key, spk_key)
    near_wavs: Dict[Tuple[str, str], Path] = {}
    if near_dir.is_dir():
        for wp in sorted(near_dir.rglob("*.wav")):
            base_k = _extract_alimeeting_base_key(wp.stem)
            spk_key = _extract_alimeeting_spk_key(wp.stem)
            if spk_key:
                near_wavs[(base_k, spk_key)] = wp

    # Prefer far-field TextGrids; if absent, fall back to near-field TextGrids
    tg_files = sorted(far_dir.rglob("*.TextGrid"))
    using_near_tg = False
    if not tg_files and near_dir.is_dir():
        tg_files = sorted(near_dir.rglob("*.TextGrid"))
        using_near_tg = True

    sessions: Dict[str, List[SessionUtterance]] = defaultdict(list)
    matched_near_refs = 0
    total_utts = 0

    for tg_path in tg_files:
        exact_k = _extract_alimeeting_session_key(tg_path.stem)
        base_k = _extract_alimeeting_base_key(tg_path.stem)
        far_wp = far_wavs.get(exact_k) or far_wavs.get(base_k)
        if far_wp is None:
            continue

        file_spk_key = _extract_alimeeting_spk_key(tg_path.stem) if using_near_tg else None
        intervals = parse_textgrid(tg_path)
        for tier_name, xmin, xmax, raw_txt in intervals:
            if xmax <= xmin + 0.1:
                continue
            text = clean_transcript(raw_txt)
            if not text:
                continue
            spk_key = _extract_alimeeting_spk_key(tier_name) or file_spk_key or tier_name
            near_wp = near_wavs.get((base_k, spk_key))
            if near_wp is not None:
                matched_near_refs += 1
            sessions[f"{dataset_tag}:{base_k}"].append(
                SessionUtterance(
                    session_id=f"{dataset_tag}:{base_k}",
                    speaker_id=f"{dataset_tag}:{base_k}:{spk_key}",
                    audio_path=str(far_wp),
                    start=xmin,
                    end=xmax,
                    text=text,
                    num_channels=far_num_channels,
                    ref_audio_path=str(near_wp) if near_wp is not None else None,
                    ref_num_channels=1,
                )
            )
            total_utts += 1

    logger.info(
        "[%s] Loaded %d utterances across %d sessions from %s (near-field headset matched: %d).",
        dataset_tag,
        total_utts,
        len(sessions),
        far_dir,
        matched_near_refs,
    )
    return sessions


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float, margin: float = 0.05) -> bool:
    return min(a_end, b_end) > max(a_start, b_start) + margin


def _find_clean_refs_per_speaker(
    utts: Sequence[SessionUtterance],
    *,
    min_ref_sec: float = 1.5,
) -> Dict[str, List[SessionUtterance]]:
    """Return clean non-overlapping enrollment utterances with recognizable speech text for each speaker."""
    by_spk: Dict[str, List[SessionUtterance]] = defaultdict(list)
    for idx, u in enumerate(utts):
        if u.duration < min_ref_sec:
            continue
        if not is_recognizable_ref(u.text):
            continue
        # Dedicated near-field headset track is already clean single-speaker speech
        if u.ref_audio_path is not None:
            by_spk[u.speaker_id].append(u)
            continue
        # Otherwise require strictly zero overlap with any other speaker in the session
        is_clean = True
        for j, other in enumerate(utts):
            if j == idx or other.speaker_id == u.speaker_id:
                continue
            if _intervals_overlap(u.start, u.end, other.start, other.end):
                is_clean = False
                break
            if other.start > u.end + 0.5:
                break
        if is_clean:
            by_spk[u.speaker_id].append(u)
    return by_spk


def _cluster_into_windows(
    utts: Sequence[SessionUtterance],
    *,
    min_window_sec: float = 4.0,
    target_window_sec: float = 16.0,
    max_window_sec: float = 23.0,
    max_gap_sec: float = 2.0,
) -> List[List[SessionUtterance]]:
    """Group chronologically sorted utterances into utterance-aligned acoustic windows (zero mid-word clipping)."""
    windows: List[List[SessionUtterance]] = []
    cur: List[SessionUtterance] = []
    win_start = 0.0
    win_end = 0.0

    for u in utts:
        if u.duration > max_window_sec:
            continue
        if not cur:
            cur = [u]
            win_start = u.start
            win_end = u.end
            continue

        gap = u.start - win_end
        new_end = max(win_end, u.end)
        new_span = new_end - win_start

        # Always merge overlapping utterances if within hard cap; otherwise respect gap & target span
        overlaps_cur = u.start < win_end
        if new_span <= max_window_sec and (overlaps_cur or (gap <= max_gap_sec and new_span <= target_window_sec)):
            cur.append(u)
            win_end = new_end
        else:
            if (win_end - win_start) >= min_window_sec:
                windows.append(cur)
            cur = [u]
            win_start = u.start
            win_end = u.end

    if cur and (win_end - win_start) >= min_window_sec:
        windows.append(cur)
    return windows


def _join_utterance_texts(texts: Sequence[str]) -> str:
    non_empty = [t.strip() for t in texts if t and t.strip()]
    if not non_empty:
        return ""
    sample = non_empty[0]
    is_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in sample)
    return ("" if is_cjk else " ").join(non_empty)


def build_real_ts_records(
    sessions: Dict[str, List[SessionUtterance]],
    *,
    dataset_tag: str,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    min_window_sec: float = 4.0,
    target_window_sec: float = 16.0,
    max_window_sec: float = 23.0,
    neg_ratio: float = 0.15,
    keep_single_ratio: float = 0.35,
    strict_audio_check: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Generate zero-copy real multi-speaker positive & hard-negative TS-ASR JSONL records."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    stats: Dict[str, int] = defaultdict(int)
    audible_cache: Dict[Tuple[str, float, float, Optional[int], bool], bool] = {}

    def _is_audible(
        path: str,
        s_sec: float,
        e_sec: float,
        ch: Optional[int],
        *,
        is_ref: bool,
    ) -> bool:
        if not strict_audio_check:
            return True
        key = (path, round(s_sec, 3), round(e_sec, 3), ch, is_ref)
        ok = audible_cache.get(key)
        if ok is None:
            ok = check_audio_slice_audible(path, start_sec=s_sec, end_sec=e_sec, channel=ch, is_ref=is_ref)
            audible_cache[key] = ok
        return ok

    # First compute clean refs for every session so cross-session fallback negatives are available
    all_session_refs: Dict[str, Dict[str, List[SessionUtterance]]] = {}
    all_spks_with_refs: List[Tuple[str, str]] = []
    for sess_id, raw_utts in sorted(sessions.items()):
        sorted_utts = sorted(raw_utts, key=lambda x: (x.start, x.end))
        sessions[sess_id] = sorted_utts
        clean_refs = _find_clean_refs_per_speaker(sorted_utts, min_ref_sec=min_ref_sec)
        all_session_refs[sess_id] = clean_refs
        for spk, r_list in clean_refs.items():
            if r_list:
                all_spks_with_refs.append((sess_id, spk))

    for sess_id, sorted_utts in sorted(sessions.items()):
        clean_refs = all_session_refs[sess_id]
        if not clean_refs:
            continue

        windows = _cluster_into_windows(
            sorted_utts,
            min_window_sec=min_window_sec,
            target_window_sec=target_window_sec,
            max_window_sec=max_window_sec,
        )

        for w_idx, win_utts in enumerate(windows):
            win_start = min(u.start for u in win_utts)
            win_end = max(u.end for u in win_utts)
            win_dur = win_end - win_start
            if win_dur <= 0.5 or win_dur > max_window_sec + 1.0:
                continue

            # Check whether real acoustic overlap occurs inside this window
            has_overlap = False
            for i in range(len(win_utts)):
                for j in range(i + 1, len(win_utts)):
                    if win_utts[i].speaker_id != win_utts[j].speaker_id and _intervals_overlap(
                        win_utts[i].start, win_utts[i].end, win_utts[j].start, win_utts[j].end
                    ):
                        has_overlap = True
                        break
                if has_overlap:
                    break

            by_active_spk: Dict[str, List[SessionUtterance]] = defaultdict(list)
            for u in win_utts:
                by_active_spk[u.speaker_id].append(u)

            active_spks = sorted(by_active_spk.keys())
            num_active = len(active_spks)
            if has_overlap:
                scenario = "real_overlap"
            elif num_active >= 2:
                scenario = "real_multi_turn"
            else:
                scenario = "real_single"
                # Downsample pure single-speaker windows to enrich overlap/multi-speaker density
                if rng.random() > keep_single_ratio:
                    stats["skipped_single_downsample"] += 1
                    continue

            mix_audio = win_utts[0].audio_path
            num_ch = win_utts[0].num_channels

            # Emit positive TS-ASR record for each active speaker in the window
            for spk in active_spks:
                # Leakage-free: reference must be strictly outside [win_start, win_end]
                ref_candidates = [
                    r
                    for r in clean_refs.get(spk, [])
                    if r.end <= win_start - 0.1 or r.start >= win_end + 0.1
                ]
                if not ref_candidates:
                    stats["skipped_no_clean_ref"] += 1
                    continue

                target_text = _join_utterance_texts([u.text for u in by_active_spk[spk]])
                if not is_recognizable_target(target_text):
                    stats["skipped_unrecognizable_target"] += 1
                    continue

                mix_ch = rng.randrange(num_ch) if num_ch > 1 else None
                if not _is_audible(mix_audio, win_start, win_end, mix_ch, is_ref=False):
                    stats["skipped_silent_mix"] += 1
                    continue

                # Pick an audible ref candidate
                chosen_ref = None
                shuffled_refs = list(ref_candidates)
                rng.shuffle(shuffled_refs)
                for cand in shuffled_refs:
                    c_audio = cand.ref_audio_path or cand.audio_path
                    c_ch = (
                        (rng.randrange(cand.ref_num_channels) if cand.ref_num_channels > 1 else None)
                        if cand.ref_audio_path
                        else mix_ch
                    )
                    c_end = min(cand.end, cand.start + max_ref_sec)
                    if _is_audible(c_audio, cand.start, c_end, c_ch, is_ref=True):
                        chosen_ref = (cand, c_audio, c_ch, c_end)
                        break
                if chosen_ref is None:
                    stats["skipped_silent_ref"] += 1
                    continue
                ref_u, ref_audio, ref_ch, ref_end = chosen_ref
                ref_dur = min(max_ref_sec, ref_u.duration)
                ref_start = ref_u.start

                rec: Dict[str, Any] = {
                    "id": f"{dataset_tag}_{Path(mix_audio).stem}_w{w_idx:04d}_{spk.split(':')[-1]}",
                    "mix_audio": mix_audio,
                    "start": round(win_start, 3),
                    "end": round(win_end, 3),
                    "ref_audio": ref_audio,
                    "ref_start": round(ref_start, 3),
                    "ref_end": round(ref_end, 3),
                    "ref_text": ref_u.text,
                    "target": target_text,
                    "duration": round(win_dur + ref_dur, 3),
                    "duration_includes_ref": True,
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": scenario,
                    "num_interferers": max(0, num_active - 1),
                    "is_negative": False,
                    "speaker_id": spk,
                    "source": dataset_tag,
                }
                if mix_ch is not None:
                    rec["channel"] = mix_ch
                if ref_ch is not None:
                    rec["ref_channel"] = ref_ch
                records.append(rec)
                stats[scenario] += 1

            # Emit hard negative record (same-session silent participant preferred -> zero channel shortcut)
            if neg_ratio > 0.0 and rng.random() < neg_ratio:
                silent_same_sess = [s for s in clean_refs.keys() if s not in by_active_spk and clean_refs[s]]
                neg_ref_u: Optional[SessionUtterance] = None
                neg_spk = ""
                if silent_same_sess:
                    neg_spk = rng.choice(silent_same_sess)
                    neg_ref_u = rng.choice(clean_refs[neg_spk])
                elif all_spks_with_refs:
                    other_pool = [(s_id, sp) for (s_id, sp) in all_spks_with_refs if s_id != sess_id]
                    if other_pool:
                        other_sess, neg_spk = rng.choice(other_pool)
                        neg_ref_u = rng.choice(all_session_refs[other_sess][neg_spk])

                if neg_ref_u is not None:
                    ref_dur = min(max_ref_sec, neg_ref_u.duration)
                    mix_ch = rng.randrange(num_ch) if num_ch > 1 else None
                    ref_audio = neg_ref_u.ref_audio_path or neg_ref_u.audio_path
                    ref_ch = (
                        (rng.randrange(neg_ref_u.ref_num_channels) if neg_ref_u.ref_num_channels > 1 else None)
                        if neg_ref_u.ref_audio_path
                        else (rng.randrange(neg_ref_u.num_channels) if neg_ref_u.num_channels > 1 else None)
                    )
                    neg_ref_end = min(neg_ref_u.end, neg_ref_u.start + max_ref_sec)
                    if not _is_audible(mix_audio, win_start, win_end, mix_ch, is_ref=False) or not _is_audible(
                        ref_audio, neg_ref_u.start, neg_ref_end, ref_ch, is_ref=True
                    ):
                        stats["skipped_silent_neg"] += 1
                        continue
                    neg_rec: Dict[str, Any] = {
                        "id": f"{dataset_tag}_{Path(mix_audio).stem}_w{w_idx:04d}_neg_{neg_spk.split(':')[-1]}",
                        "mix_audio": mix_audio,
                        "start": round(win_start, 3),
                        "end": round(win_end, 3),
                        "ref_audio": ref_audio,
                        "ref_start": round(neg_ref_u.start, 3),
                        "ref_end": round(neg_ref_end, 3),
                        "ref_text": neg_ref_u.text,
                        "target": "",
                        "duration": round(win_dur + ref_dur, 3),
                        "duration_includes_ref": True,
                        "prompt": COCKTAIL_STANDARD_PROMPT,
                        "scenario": "real_negative",
                        "num_interferers": num_active,
                        "is_negative": True,
                        "speaker_id": neg_spk,
                        "source": dataset_tag,
                    }
                    if mix_ch is not None:
                        neg_rec["channel"] = mix_ch
                    if ref_ch is not None:
                        neg_rec["ref_channel"] = ref_ch
                    records.append(neg_rec)
                    stats["real_negative"] += 1

    return records, dict(stats)


def _normalize_ami_text(text: str) -> str:
    """Convert Kaldi-style ALL-CAPS AMI transcripts into clean sentence case matching LibriSpeech-PC/Emilia."""
    cleaned = clean_transcript(text)
    if not cleaned:
        return ""
    if cleaned.isupper():
        cleaned = cleaned.lower()
        # Restore standard English pronoun "I" and contractions
        cleaned = re.sub(r"\bi('m|'ve|'ll|'d)?\b", lambda m: "I" + (m.group(1) or ""), cleaned)
        cleaned = re.sub(r"\bokay\b", "okay", cleaned)
        cleaned = cleaned[0].upper() + cleaned[1:]
    if cleaned[-1] not in ".?!":
        cleaned = cleaned + "."
    return cleaned


def build_alimeeting_near_records(
    sessions: Dict[str, List[SessionUtterance]],
    *,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    max_utt_sec: float = 24.0,
    max_samples: int = 25000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build clean near-field headset single-speaker pairs from AliMeeting Train_Ali_near."""
    rng = random.Random(seed)
    candidates: List[Dict[str, Any]] = []
    for session_id in sorted(sessions.keys()):
        utts = [u for u in sessions[session_id] if u.ref_audio_path and 0.4 <= u.duration <= max_utt_sec]
        by_spk: Dict[str, List[SessionUtterance]] = defaultdict(list)
        for u in utts:
            by_spk[u.speaker_id].append(u)
        for idx, u in enumerate(utts):
            if not is_recognizable_target(u.text):
                continue
            peers = [
                p
                for p in by_spk[u.speaker_id]
                if not _intervals_overlap(p.start, p.end, u.start, u.end, margin=0.2)
                and p.duration >= min_ref_sec
                and is_recognizable_ref(p.text)
            ]
            if not peers:
                continue
            ref_u = rng.choice(peers)
            r_end = min(ref_u.end, ref_u.start + max_ref_sec)
            candidates.append(
                {
                    "id": f"alimeeting_near_{session_id}_{idx:05d}",
                    "mix_audio": u.ref_audio_path,
                    "start": round(u.start, 3),
                    "end": round(u.end, 3),
                    "channel": 0,
                    "ref_audio": ref_u.ref_audio_path,
                    "ref_start": round(ref_u.start, 3),
                    "ref_end": round(r_end, 3),
                    "ref_channel": 0,
                    "ref_text": ref_u.text,
                    "target": u.text,
                    "duration": round(u.duration + (r_end - ref_u.start), 3),
                    "duration_includes_ref": True,
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": "real_single_near",
                    "num_interferers": 0,
                    "is_negative": False,
                    "speaker_id": u.speaker_id,
                    "source": "alimeeting_near",
                }
            )
    if max_samples > 0 and len(candidates) > max_samples:
        rng.shuffle(candidates)
        candidates = candidates[:max_samples]
    return candidates


def build_ami_train_records(
    *,
    ami_sdm_dir: Optional[Path],
    ami_ihm_dir: Optional[Path],
    wav_out_dir: Path,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    max_utt_sec: float = 24.0,
    neg_ratio: float = 0.03,
    ihm_keep_ratio: float = 0.50,
    sample_rate: int = 16000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build English real far-field SDM + near-field IHM training records from saved HF AMI train splits.

    Fast zero-reencode single-blob design:
      1. Bulk-reads metadata columns in ~50ms via PyArrow ``read_hf_column()`` (no per-row HF slicing).
      2. Performs all SDM/IHM cross-channel pairing purely on metadata (~1s) so unreferenced IHM rows
         are never touched.
      3. Streams ONLY the referenced raw audio bytes sequentially into one binary blob file
         (``ami_train_audio.blob``) and writes ``(mix_blob_offset, mix_blob_size)`` /
         ``(ref_blob_offset, ref_blob_size)`` into the JSONL (~15-30s total, zero tiny-file bloat).
    """
    processor = AudioProcessor(sample_rate=sample_rate, feature_type="waveform")
    datasets_by_tag: Dict[str, Any] = {}

    def _index_split_metadata(split_dir: Path, tag: str) -> Dict[str, List[Dict[str, Any]]]:
        ds = load_hf_audio_table(path=str(split_dir), split="train", load_from_disk=True)
        datasets_by_tag[tag] = ds
        n_rows = len(ds)
        texts = read_hf_column(ds, "text")
        mids = read_hf_column(ds, "meeting_id")
        spks = read_hf_column(ds, "speaker_id")
        begins = read_hf_column(ds, "begin_time")
        ends = read_hf_column(ds, "end_time")

        by_meeting: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        kept = 0
        for idx in range(n_rows):
            text = _normalize_ami_text(str(texts[idx] or ""))
            if not text:
                continue
            spk = str(spks[idx] or "").strip()
            if not spk:
                continue
            b_t = float(begins[idx] or 0.0)
            e_t = float(ends[idx] or 0.0)
            dur = max(0.0, e_t - b_t)
            if dur < 0.3 or dur > max_utt_sec:
                continue
            mid = str(mids[idx] or "ami")
            by_meeting[mid].append(
                {
                    "tag": tag,
                    "idx": idx,
                    "meeting_id": mid,
                    "speaker_id": f"ami:{mid}:{spk}",
                    "start": b_t,
                    "end": e_t,
                    "duration": dur,
                    "text": text,
                }
            )
            kept += 1
        logger.info("[ami_%s] Indexed %d / %d valid utterances across %d meetings.", tag, kept, n_rows, len(by_meeting))
        return by_meeting

    sdm_sessions = _index_split_metadata(ami_sdm_dir, "sdm") if ami_sdm_dir is not None else {}
    ihm_sessions = _index_split_metadata(ami_ihm_dir, "ihm") if ami_ihm_dir is not None else {}

    # Index clean IHM refs by speaker for cross-channel SDM training (recognizable text required)
    ihm_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for utts in ihm_sessions.values():
        for u in utts:
            if u["duration"] >= min_ref_sec and is_recognizable_ref(u["text"]):
                ihm_by_spk[u["speaker_id"]].append(u)

    rng = random.Random(seed)
    pending: List[Tuple[Dict[str, Any], Tuple[str, int], Tuple[str, int]]] = []
    stats: Dict[str, int] = defaultdict(int)

    # 1. AMI-SDM far-field multi-speaker records
    for mid in sorted(sdm_sessions.keys()):
        all_utts = sdm_sessions[mid]
        by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for u in all_utts:
            by_spk[u["speaker_id"]].append(u)
        meeting_spks = sorted(by_spk.keys())

        for u in all_utts:
            sdm_peers = [
                p
                for p in by_spk[u["speaker_id"]]
                if p["idx"] != u["idx"]
                and not _intervals_overlap(p["start"], p["end"], u["start"], u["end"], margin=0.2)
                and p["duration"] >= min_ref_sec
                and is_recognizable_ref(p["text"])
            ]
            ihm_peers = [
                p
                for p in ihm_by_spk.get(u["speaker_id"], [])
                if not _intervals_overlap(p["start"], p["end"], u["start"], u["end"], margin=0.2)
            ]
            # 50% cross-channel clean IHM ref -> far-field SDM mix, 50% same-channel SDM ref
            if ihm_peers and sdm_peers:
                ref_u = rng.choice(ihm_peers) if rng.random() < 0.5 else rng.choice(sdm_peers)
            elif ihm_peers:
                ref_u = rng.choice(ihm_peers)
            elif sdm_peers:
                ref_u = rng.choice(sdm_peers)
            else:
                continue

            has_overlap = any(
                o["speaker_id"] != u["speaker_id"]
                and _intervals_overlap(u["start"], u["end"], o["start"], o["end"])
                for o in all_utts
            )
            scen = "ami_sdm_overlap" if has_overlap else "ami_sdm_single"
            rec = {
                "id": f"ami_sdm_{mid}_{u['idx']:06d}",
                "target": u["text"],
                "duration": round(u["duration"] + min(ref_u["duration"], max_ref_sec), 3),
                "duration_includes_ref": True,
                "prompt": COCKTAIL_STANDARD_PROMPT,
                "scenario": scen,
                "is_negative": False,
                "speaker_id": u["speaker_id"],
                "source": "ami_sdm",
            }
            pending.append((rec, (u["tag"], u["idx"]), (ref_u["tag"], ref_u["idx"])))
            stats[scen] += 1

            # Same-meeting hard negatives (at controlled low neg_ratio)
            if neg_ratio > 0 and rng.random() < neg_ratio:
                active_spks = {u["speaker_id"]} | {
                    o["speaker_id"]
                    for o in all_utts
                    if _intervals_overlap(u["start"], u["end"], o["start"], o["end"])
                }
                silent_spks = [s for s in meeting_spks if s not in active_spks]
                if silent_spks:
                    neg_spk = rng.choice(silent_spks)
                    neg_pool = ihm_by_spk.get(neg_spk) or [
                        p
                        for p in by_spk[neg_spk]
                        if p["duration"] >= min_ref_sec and is_recognizable_ref(p["text"])
                    ]
                    if neg_pool:
                        neg_ref = rng.choice(neg_pool)
                        neg_rec = {
                            "id": f"ami_sdm_neg_{mid}_{u['idx']:06d}",
                            "target": "",
                            "duration": round(u["duration"] + min(neg_ref["duration"], max_ref_sec), 3),
                            "duration_includes_ref": True,
                            "prompt": COCKTAIL_STANDARD_PROMPT,
                            "scenario": "ami_sdm_negative",
                            "is_negative": True,
                            "speaker_id": neg_spk,
                            "source": "ami_sdm",
                        }
                        pending.append((neg_rec, (u["tag"], u["idx"]), (neg_ref["tag"], neg_ref["idx"])))
                        stats["ami_sdm_negative"] += 1

    # 2. AMI-IHM near-field single-speaker positives (subsampled by ihm_keep_ratio)
    for mid in sorted(ihm_sessions.keys()):
        all_utts = ihm_sessions[mid]
        by_spk = defaultdict(list)
        for u in all_utts:
            by_spk[u["speaker_id"]].append(u)
        for u in all_utts:
            if ihm_keep_ratio < 1.0 and rng.random() > ihm_keep_ratio:
                continue
            peers = [
                p
                for p in by_spk[u["speaker_id"]]
                if p["idx"] != u["idx"] and p["duration"] >= min_ref_sec and is_recognizable_ref(p["text"])
            ]
            if not peers:
                continue
            ref_u = rng.choice(peers)
            rec = {
                "id": f"ami_ihm_{mid}_{u['idx']:06d}",
                "target": u["text"],
                "duration": round(u["duration"] + min(ref_u["duration"], max_ref_sec), 3),
                "duration_includes_ref": True,
                "prompt": COCKTAIL_STANDARD_PROMPT,
                "scenario": "ami_ihm_single",
                "is_negative": False,
                "speaker_id": u["speaker_id"],
                "source": "ami_ihm",
            }
            pending.append((rec, (u["tag"], u["idx"]), (ref_u["tag"], ref_u["idx"])))
            stats["ami_ihm_single"] += 1

    # 3. Stream ONLY the referenced unique clips into one sequential binary blob file
    needed_by_tag: Dict[str, List[int]] = defaultdict(list)
    seen_keys: set[Tuple[str, int]] = set()
    for _, mix_key, ref_key in pending:
        for key in (mix_key, ref_key):
            if key not in seen_keys:
                seen_keys.add(key)
                needed_by_tag[key[0]].append(key[1])
    for tag in needed_by_tag:
        needed_by_tag[tag].sort()

    blob_path = wav_out_dir.parent / "ami_train_audio.blob"
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path_str = str(blob_path.resolve())
    total_unique = sum(len(v) for v in needed_by_tag.values())
    logger.info(
        "[ami_train] Packing %d unique referenced audio clips (for %d pairs) -> %s ...",
        total_unique,
        len(pending),
        blob_path,
    )

    clip_offsets: Dict[Tuple[str, int], Tuple[int, int]] = {}
    written = 0
    with blob_path.open("wb", buffering=8 * 1024 * 1024) as bf:
        for tag, indices in sorted(needed_by_tag.items()):
            ds = datasets_by_tag[tag]
            arrow_audio = None
            if getattr(ds, "_indices", None) is None and getattr(ds, "data", None) is not None:
                try:
                    arrow_audio = ds.data.column("audio")
                except Exception:
                    arrow_audio = None
            for idx in indices:
                audio_obj = arrow_audio[idx].as_py() if arrow_audio is not None else ds[idx]["audio"]
                raw_bytes: Optional[bytes] = None
                if isinstance(audio_obj, dict):
                    b = audio_obj.get("bytes")
                    if b:
                        raw_bytes = bytes(b)
                    elif audio_obj.get("path") and Path(str(audio_obj["path"])).is_file():
                        raw_bytes = Path(str(audio_obj["path"])).read_bytes()
                if not raw_bytes:
                    wav_t, _ = processor.load_audio(audio_obj)
                    buf = io.BytesIO()
                    sf.write(buf, wav_t.numpy(), sample_rate, format="WAV")
                    raw_bytes = buf.getvalue()
                off = bf.tell()
                bf.write(raw_bytes)
                clip_offsets[(tag, idx)] = (off, len(raw_bytes))
                written += 1
                if written % 20000 == 0 or written == total_unique:
                    logger.info(
                        "[ami_train] Packed %d / %d clips (%.2f GB)...",
                        written,
                        total_unique,
                        bf.tell() / (1024.0 ** 3),
                    )

    records: List[Dict[str, Any]] = []
    for rec, mix_key, ref_key in pending:
        m_off, m_sz = clip_offsets[mix_key]
        r_off, r_sz = clip_offsets[ref_key]
        rec["mix_audio"] = blob_path_str
        rec["mix_blob_offset"] = m_off
        rec["mix_blob_size"] = m_sz
        rec["ref_audio"] = blob_path_str
        rec["ref_blob_offset"] = r_off
        rec["ref_blob_size"] = r_sz
        records.append(rec)

    logger.info("[ami_train] Breakdown: %s", dict(stats))
    return records


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    total_hours = sum(float(r.get("duration", 0.0)) for r in records) / 3600.0
    logger.info("Wrote %d records (%.2f hours) -> %s", len(records), total_hours, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build zero-copy real multi-speaker TS-ASR JSONL manifests (AISHELL-4, MagicData-RAMC, AliMeeting)."
    )
    parser.add_argument("--aishell4_manifest", type=str, default=None, help="AISHELL-4 train.jsonl path.")
    parser.add_argument("--aishell4_test_manifest", type=str, default=None, help="Optional AISHELL-4 test.jsonl path.")
    parser.add_argument("--ramc_manifest", type=str, default=None, help="MagicData-RAMC train.jsonl path.")
    parser.add_argument("--alimeeting_root", type=str, default=None, help="AliMeeting root directory.")
    parser.add_argument(
        "--include_alimeeting_near",
        action="store_true",
        help="Also generate clean near-field headset single-speaker pairs from AliMeeting Train_Ali_near.",
    )
    parser.add_argument("--max_alimeeting_near", type=int, default=25000, help="Max AliMeeting-Near single pairs.")
    parser.add_argument("--ami_sdm_dir", type=str, default=None, help="Local HF save_to_disk path for AMI SDM train.")
    parser.add_argument("--ami_ihm_dir", type=str, default=None, help="Local HF save_to_disk path for AMI IHM train.")
    parser.add_argument("--ami_ihm_keep_ratio", type=float, default=0.50, help="Subsample ratio for AMI-IHM singles.")
    parser.add_argument("--output_dir", type=str, default="data/real_ts_train", help="Output directory for JSONL manifests.")
    parser.add_argument("--min_ref_sec", type=float, default=1.5)
    parser.add_argument("--max_ref_sec", type=float, default=4.0)
    parser.add_argument("--min_window_sec", type=float, default=4.0)
    parser.add_argument("--target_window_sec", type=float, default=16.0)
    parser.add_argument("--max_window_sec", type=float, default=23.0)
    parser.add_argument("--neg_ratio", type=float, default=0.15)
    parser.add_argument("--keep_single_ratio", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    combined_train: List[Dict[str, Any]] = []

    if args.aishell4_manifest:
        sess = load_jsonl_sessions(Path(args.aishell4_manifest), dataset_tag="aishell4", num_channels=8)
        recs, stats = build_real_ts_records(
            sess,
            dataset_tag="aishell4",
            min_ref_sec=args.min_ref_sec,
            max_ref_sec=args.max_ref_sec,
            min_window_sec=args.min_window_sec,
            target_window_sec=args.target_window_sec,
            max_window_sec=args.max_window_sec,
            neg_ratio=args.neg_ratio,
            keep_single_ratio=args.keep_single_ratio,
            seed=args.seed,
        )
        logger.info("[aishell4] Breakdown: %s", stats)
        write_jsonl(out_dir / "aishell4_train.jsonl", recs)
        combined_train.extend(recs)

    if args.ramc_manifest:
        sess = load_jsonl_sessions(Path(args.ramc_manifest), dataset_tag="ramc", num_channels=1)
        recs, stats = build_real_ts_records(
            sess,
            dataset_tag="ramc",
            min_ref_sec=args.min_ref_sec,
            max_ref_sec=args.max_ref_sec,
            min_window_sec=args.min_window_sec,
            target_window_sec=args.target_window_sec,
            max_window_sec=args.max_window_sec,
            neg_ratio=args.neg_ratio,
            keep_single_ratio=args.keep_single_ratio,
            seed=args.seed + 1,
        )
        logger.info("[ramc] Breakdown: %s", stats)
        write_jsonl(out_dir / "ramc_train.jsonl", recs)
        combined_train.extend(recs)

    if args.alimeeting_root:
        sess = load_alimeeting_sessions(Path(args.alimeeting_root), dataset_tag="alimeeting")
        recs, stats = build_real_ts_records(
            sess,
            dataset_tag="alimeeting",
            min_ref_sec=args.min_ref_sec,
            max_ref_sec=args.max_ref_sec,
            min_window_sec=args.min_window_sec,
            target_window_sec=args.target_window_sec,
            max_window_sec=args.max_window_sec,
            neg_ratio=args.neg_ratio,
            keep_single_ratio=args.keep_single_ratio,
            seed=args.seed + 2,
        )
        logger.info("[alimeeting] Breakdown: %s", stats)
        write_jsonl(out_dir / "alimeeting_train.jsonl", recs)
        combined_train.extend(recs)

        if args.include_alimeeting_near:
            near_recs = build_alimeeting_near_records(
                sess,
                min_ref_sec=args.min_ref_sec,
                max_ref_sec=args.max_ref_sec,
                max_samples=args.max_alimeeting_near,
                seed=args.seed + 3,
            )
            write_jsonl(out_dir / "alimeeting_near_train.jsonl", near_recs)
            combined_train.extend(near_recs)

    if combined_train:
        write_jsonl(out_dir / "all_real_train.jsonl", combined_train)

    if args.ami_sdm_dir or args.ami_ihm_dir:
        ami_recs = build_ami_train_records(
            ami_sdm_dir=Path(args.ami_sdm_dir) if args.ami_sdm_dir else None,
            ami_ihm_dir=Path(args.ami_ihm_dir) if args.ami_ihm_dir else None,
            wav_out_dir=out_dir / "ami_train_wavs",
            min_ref_sec=args.min_ref_sec,
            max_ref_sec=args.max_ref_sec,
            neg_ratio=min(args.neg_ratio, 0.05),
            ihm_keep_ratio=args.ami_ihm_keep_ratio,
            seed=args.seed + 4,
        )
        write_jsonl(out_dir / "ami_train.jsonl", ami_recs)

    if args.aishell4_test_manifest:
        sess = load_jsonl_sessions(Path(args.aishell4_test_manifest), dataset_tag="aishell4_test", num_channels=8)
        recs, stats = build_real_ts_records(
            sess,
            dataset_tag="aishell4_test",
            min_ref_sec=args.min_ref_sec,
            max_ref_sec=args.max_ref_sec,
            min_window_sec=args.min_window_sec,
            target_window_sec=args.target_window_sec,
            max_window_sec=args.max_window_sec,
            neg_ratio=0.15,
            keep_single_ratio=0.30,
            strict_audio_check=True,
            seed=args.seed + 100,
        )
        logger.info("[aishell4_test] Breakdown: %s", stats)
        write_jsonl(out_dir / "aishell4_test.jsonl", recs)


if __name__ == "__main__":
    main()
