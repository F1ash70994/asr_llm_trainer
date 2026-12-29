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

import numpy as np
import soundfile as sf

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prepare_real_ts_data import (
    SessionUtterance,
    _extract_alimeeting_base_key,
    _extract_alimeeting_session_key,
    _extract_alimeeting_spk_key,
    _intervals_overlap,
    clean_transcript,
    parse_textgrid,
    write_jsonl,
)
from src.data.audio_mixing import infer_speaker_id, waveform_rms
from src.data.datasets.ts_asr_dataset import COCKTAIL_STANDARD_PROMPT
from src.data.eval_quality import (
    check_audio_slice_audible,
    is_recognizable_ref,
    is_recognizable_target,
)
from src.data.hf_utils import load_hf_audio_table
from src.data.processor import AudioProcessor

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
    audible_cache: Optional[Dict[Tuple[str, float, float, int], bool]] = None,
) -> Optional[Tuple[str, float, float, int, str]]:
    """Pick a leakage-free same-speaker reference with recognizable speech text AND audible audio."""
    cache = audible_cache if audible_cache is not None else {}

    def _is_valid_ref_audio(u: SessionUtterance) -> bool:
        path = u.ref_audio_path or u.audio_path
        r_start = round(u.start, 3)
        r_end = round(min(u.end, u.start + max_ref_sec), 3)
        key = (path, r_start, r_end, 0)
        ok = cache.get(key)
        if ok is None:
            ok = check_audio_slice_audible(path, start_sec=r_start, end_sec=r_end, channel=0, is_ref=True)
            cache[key] = ok
        return ok

    candidates_clean: List[SessionUtterance] = []
    candidates_any: List[SessionUtterance] = []
    for u in spk_utts:
        if _intervals_overlap(u.start, u.end, target_utt.start, target_utt.end, margin=0.2):
            continue
        if u.duration < min_ref_sec:
            continue
        if not is_recognizable_ref(u.text):
            continue
        candidates_any.append(u)
        # Prefer solo utterances without overlapping interferers
        is_solo = not any(
            o.speaker_id != u.speaker_id and _intervals_overlap(u.start, u.end, o.start, o.end)
            for o in all_session_utts
        )
        if is_solo:
            candidates_clean.append(u)

    fallback_short = [
        u
        for u in spk_utts
        if not _intervals_overlap(u.start, u.end, target_utt.start, target_utt.end, margin=0.1)
        and 1.0 <= u.duration < min_ref_sec
        and is_recognizable_ref(u.text)
    ]

    for pool in (candidates_clean, candidates_any, fallback_short):
        if not pool:
            continue
        shuffled = list(pool)
        rng.shuffle(shuffled)
        for ref_u in shuffled:
            if not _is_valid_ref_audio(ref_u):
                continue
            r_start = round(ref_u.start, 3)
            r_end = round(min(ref_u.end, ref_u.start + max_ref_sec), 3)
            ref_path = ref_u.ref_audio_path or ref_u.audio_path
            return ref_path, r_start, r_end, 0, ref_u.text
    return None


def _extract_meeting_base_key(stem: str) -> str:
    return _extract_alimeeting_base_key(stem)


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
    skipped_bad_text = 0
    skipped_silent_mix = 0
    ref_audible_cache: Dict[Tuple[str, float, float, int], bool] = {}

    processed_utts = 0
    total_utts = sum(len(v) for v in sessions.values())
    for s_key in sorted(sessions.keys()):
        all_utts = sorted(sessions[s_key], key=lambda u: (u.start, u.end))
        by_spk: Dict[str, List[SessionUtterance]] = defaultdict(list)
        for u in all_utts:
            by_spk[u.speaker_id].append(u)

        for idx, u in enumerate(all_utts):
            processed_utts += 1
            if processed_utts % 2000 == 0:
                logger.info(
                    "  [AliMeeting %s] checked %d / %d utts (kept far=%d, skipped bad_text=%d) ...",
                    split_name,
                    processed_utts,
                    total_utts,
                    len(far_records),
                    skipped_bad_text,
                )
            if u.duration > max_utt_sec:
                skipped_too_long += 1
                continue
            if not is_recognizable_target(u.text):
                skipped_bad_text += 1
                continue
            ref_info = _pick_leakage_free_ref(
                u,
                by_spk[u.speaker_id],
                all_utts,
                rng=rng,
                min_ref_sec=min_ref_sec,
                max_ref_sec=max_ref_sec,
                audible_cache=ref_audible_cache,
            )
            if ref_info is None:
                skipped_no_ref += 1
                continue
            ref_path, r_start, r_end, r_ch, ref_text = ref_info
            has_overlap = any(
                o.speaker_id != u.speaker_id and _intervals_overlap(u.start, u.end, o.start, o.end)
                for o in all_utts
            )
            scenario = "overlap" if has_overlap else "single"
            utt_id = f"ali_{split_name.lower()}_{s_key}_{idx:05d}"

            # Paper Section 4.1.1: AliMeeting-Far uses Channel 0
            if check_audio_slice_audible(u.audio_path, start_sec=u.start, end_sec=u.end, channel=0, is_ref=False):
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
                        "ref_text": ref_text,
                        "target": u.text,
                        "duration": round(u.duration, 3),
                        "prompt": COCKTAIL_STANDARD_PROMPT,
                        "scenario": scenario,
                        "is_negative": False,
                        "speaker_id": u.speaker_id,
                    }
                )
            else:
                skipped_silent_mix += 1

            # Paper Section 4.1.2: AliMeeting-Near uses near-field headset recording
            if u.ref_audio_path and check_audio_slice_audible(
                u.ref_audio_path, start_sec=u.start, end_sec=u.end, channel=0, is_ref=False
            ):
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
                        "ref_text": ref_text,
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
        "[AliMeeting %s] Wrote far=%d (%s), near=%d (%s) | skipped: bad_text=%d, silent_mix=%d, no_ref=%d, >%.0fs=%d",
        split_name,
        len(far_records),
        far_path,
        len(near_records),
        near_path,
        skipped_bad_text,
        skipped_silent_mix,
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
    ref_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    parsed_rows: List[Tuple[str, Dict[str, Any]]] = []
    skipped_bad = 0
    for idx, r in enumerate(rows):
        audio = str(r.get("audio_path") or r.get("audio_filepath") or "")
        utt_id = str(r.get("id") or f"{prefix}_{idx:06d}")
        text = str(r.get("text") if r.get("text") is not None else r.get("target", "")).strip()
        if not audio or not is_recognizable_target(text):
            skipped_bad += 1
            continue
        if not check_audio_slice_audible(audio, is_ref=False):
            skipped_bad += 1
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
        if is_recognizable_ref(text) and check_audio_slice_audible(audio, is_ref=True):
            ref_by_spk[spk].append(rec)
        parsed_rows.append((spk, rec))

    if skipped_bad > 0:
        logger.info("[%s] Filtered %d unrecognizable/silent source utterances.", prefix, skipped_bad)

    spks = sorted(s for s, pool in ref_by_spk.items() if pool)
    rng = random.Random(seed)
    out_paths: Dict[str, Path] = {}

    if build_single:
        single_recs: List[Dict[str, Any]] = []
        for spk, r in parsed_rows:
            peers = [x for x in ref_by_spk.get(spk, []) if x["id"] != r["id"]]
            if not peers:
                continue
            ref = rng.choice(peers)
            single_recs.append(
                {
                    "id": r["id"],
                    "ref_audio": ref["audio_path"],
                    "ref_text": ref["text"],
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
            neg_ref = rng.choice(ref_by_spk[other_spk])
            neg_recs.append(
                {
                    "id": f"neg_{r['id']}",
                    "ref_audio": neg_ref["audio_path"],
                    "ref_text": neg_ref["text"],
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


def build_librimix_and_librispeechmix(
    manifest_path: Path,
    output_dir: Path,
    *,
    num_mixtures: int = 500,
    sample_rate: int = 16000,
    max_mix_sec: float = 25.0,
    seed: int = 42,
) -> Dict[str, Path]:
    """Build Paper Table 1 synthetic benchmarks strictly following Section 4.1.1:

    - ``LibriMix 2mix / 3mix``: LibriSpeech test-clean speakers aligned at t=0, random relative SNR
      in [0, 15] dB, every speaker in each mixture alternately evaluated as target (N*2 / N*3 samples).
    - ``LibriSpeechMix 2mix / 3mix``: LibriSpeech test-clean speakers with randomized start-time
      offsets (eliminating order shortcuts), every speaker alternately evaluated as target.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"LibriSpeech manifest not found: {manifest_path}")

    rows = [json.loads(ln) for ln in manifest_path.open("r", encoding="utf-8") if ln.strip()]
    by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        audio = str(r.get("audio_path") or r.get("audio_filepath") or "")
        utt_id = str(r.get("id") or f"ls_{idx:06d}")
        text = str(r.get("text") if r.get("text") is not None else r.get("target", "")).strip()
        dur = float(r.get("duration", 0.0) or 0.0)
        if not audio or not is_recognizable_ref(text) or dur < 1.5 or dur > 15.0:
            continue
        if not check_audio_slice_audible(audio, is_ref=True):
            continue
        spk = infer_speaker_id(row=r, utt_id=utt_id, audio_path=audio)
        by_spk[spk].append({"id": utt_id, "audio_path": audio, "text": text, "duration": dur, "speaker_id": spk})

    eligible_spks = sorted(s for s, lst in by_spk.items() if len(lst) >= 2)
    if len(eligible_spks) < 3:
        raise ValueError(f"Need >=3 speakers with >=2 utterances for 3mix; found {len(eligible_spks)}.")

    processor = AudioProcessor(sample_rate=sample_rate, feature_type="waveform")
    wav_cache: Dict[str, np.ndarray] = {}

    def _get_wav(path_str: str) -> np.ndarray:
        arr = wav_cache.get(path_str)
        if arr is None:
            t, _ = processor.load_audio(path_str)
            arr = t.numpy().astype(np.float64)
            wav_cache[path_str] = arr
        return arr

    out_paths: Dict[str, Path] = {}
    max_samples = int(round(max_mix_sec * sample_rate))

    for bench_kind in ("librimix", "librispeechmix"):
        for n_spk in (2, 3):
            rng = random.Random(seed + (100 if bench_kind == "librispeechmix" else 0) + n_spk)
            tag = f"{bench_kind}_{n_spk}mix"
            wav_dir = output_dir / f"{tag}_wavs"
            wav_dir.mkdir(parents=True, exist_ok=True)
            records: List[Dict[str, Any]] = []

            for m_idx in range(num_mixtures):
                chosen_spks = rng.sample(eligible_spks, n_spk)
                chosen_utts: List[Dict[str, Any]] = []
                ref_utts: List[Dict[str, Any]] = []
                for spk in chosen_spks:
                    u, ref_u = rng.sample(by_spk[spk], 2)
                    chosen_utts.append(u)
                    ref_utts.append(ref_u)

                raw_wavs = [_get_wav(u["audio_path"]) for u in chosen_utts]

                # Paper Section 4.1.1:
                # - LibriMix: SNR in [0, 15] dB, speakers aligned at t=0
                # - LibriSpeechMix: randomized start offsets (0dB nominal or slight natural RMS variance)
                scaled_wavs: List[np.ndarray] = []
                if bench_kind == "librimix":
                    # Pick random loudnesses within a [0, 15] dB span (exact LibriMix protocol)
                    base_rms = 0.05
                    gains_db = [0.0] + [-rng.uniform(0.0, 15.0) for _ in range(n_spk - 1)]
                    rng.shuffle(gains_db)
                    for w, g_db in zip(raw_wavs, gains_db):
                        rms = waveform_rms(w)
                        target_rms = base_rms * (10.0 ** (g_db / 20.0))
                        scaled_wavs.append(w * (target_rms / max(rms, 1e-6)))
                    offsets = [0] * n_spk
                    mix_len = min(max_samples, max(len(w) for w in scaled_wavs))
                else:
                    # LibriSpeechMix: staggered random start offsets (>=0.5s apart, guaranteeing overlap)
                    for w in raw_wavs:
                        rms = waveform_rms(w)
                        g_db = rng.uniform(-2.5, 2.5)
                        scaled_wavs.append(w * (0.05 * (10.0 ** (g_db / 20.0)) / max(rms, 1e-6)))
                    offsets = [0]
                    cur_off = 0
                    for k in range(1, n_spk):
                        prev_len = len(scaled_wavs[k - 1])
                        min_step = min(int(0.5 * sample_rate), max(1, prev_len // 4))
                        max_step = max(min_step, int(0.65 * prev_len))
                        step = rng.randint(min_step, max_step)
                        # Keep total duration within max_mix_sec so Whisper 30s never clips the last speaker
                        max_allowed_off = max(0, max_samples - len(scaled_wavs[k]))
                        cur_off = min(cur_off + step, max_allowed_off)
                        offsets.append(cur_off)
                    mix_len = min(max_samples, max(off + len(w) for off, w in zip(offsets, scaled_wavs)))

                mixed = np.zeros(mix_len, dtype=np.float64)
                for off, w in zip(offsets, scaled_wavs):
                    end = min(mix_len, off + len(w))
                    if end > off:
                        mixed[off:end] += w[: end - off]

                peak = float(np.max(np.abs(mixed))) if mix_len > 0 else 0.0
                if peak > 0.99:
                    mixed = mixed * (0.99 / peak)

                mix_path = wav_dir / f"{tag}_{m_idx:05d}.wav"
                sf.write(str(mix_path), mixed.astype(np.float32), sample_rate)
                mix_dur = round(mix_len / float(sample_rate), 3)

                # Paper Section 4.1.1: EVERY speaker in the mixture is alternately treated as target
                for spk_pos in range(n_spk):
                    tgt = chosen_utts[spk_pos]
                    ref = ref_utts[spk_pos]
                    records.append(
                        {
                            "id": f"{tag}_{m_idx:05d}_spk{spk_pos}",
                            "ref_audio": ref["audio_path"],
                            "ref_text": ref["text"],
                            "mix_audio": str(mix_path),
                            "target": tgt["text"],
                            "duration": mix_dur,
                            "prompt": COCKTAIL_STANDARD_PROMPT,
                            "scenario": f"{tag}_pos{spk_pos}",
                            "num_interferers": n_spk - 1,
                            "is_negative": False,
                            "speaker_id": tgt["speaker_id"],
                        }
                    )

            out_jsonl = output_dir / f"{tag}.jsonl"
            write_jsonl(out_jsonl, records)
            out_paths[tag] = out_jsonl
            logger.info("[%s] Generated %d eval samples (%d mixtures) -> %s", tag, len(records), num_mixtures, out_jsonl)

    return out_paths


def build_ami_eval_manifest(
    ami_path: Path,
    config_tag: str,
    output_dir: Path,
    *,
    sample_rate: int = 16000,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    max_utt_sec: float = 24.0,
    seed: int = 42,
) -> Path:
    """Build Paper Table 2 (AMI-SDM) or Table 3 (AMI-IHM) manifest from local HF save_to_disk folder."""
    ds = load_hf_audio_table(path=str(ami_path), split="test", load_from_disk=True)
    wav_dir = output_dir / f"ami_{config_tag}_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    processor = AudioProcessor(sample_rate=sample_rate, feature_type="waveform")

    logger.info("[AMI-%s] Extracting %d utterances from %s ...", config_tag.upper(), len(ds), ami_path)
    sessions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_rows = len(ds)
    for idx in range(total_rows):
        if idx > 0 and idx % 2000 == 0:
            logger.info("  [AMI-%s] extracted %d / %d ...", config_tag.upper(), idx, total_rows)
        row = ds[idx]
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        meeting_id = str(row.get("meeting_id") or "ami")
        spk_id = str(row.get("speaker_id") or "")
        if not spk_id:
            continue
        b_t = float(row.get("begin_time", 0.0) or 0.0)
        e_t = float(row.get("end_time", 0.0) or 0.0)
        dur = max(0.0, e_t - b_t)
        if dur > max_utt_sec:
            continue

        wav_path = wav_dir / f"ami_{config_tag}_{idx:06d}.wav"
        if not wav_path.is_file():
            audio_obj = row["audio"]
            raw_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
            if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes[:4] == b"RIFF":
                wav_path.write_bytes(raw_bytes)
                if dur <= 0.0:
                    dur = float(sf.info(str(wav_path)).duration)
            else:
                wav_t, real_dur = processor.load_audio(audio_obj)
                sf.write(str(wav_path), wav_t.numpy(), sample_rate)
                dur = real_dur if dur <= 0.0 else dur
        elif dur <= 0.0:
            dur = float(sf.info(str(wav_path)).duration)

        if dur < 0.2 or dur > max_utt_sec:
            continue
        sessions[meeting_id].append(
            {
                "idx": idx,
                "id": f"ami_{config_tag}_{meeting_id}_{idx:06d}",
                "meeting_id": meeting_id,
                "speaker_id": f"{meeting_id}:{spk_id}",
                "audio_path": str(wav_path),
                "start": b_t,
                "end": e_t if e_t > b_t else (b_t + dur),
                "duration": dur,
                "text": text,
            }
        )

    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    skipped_no_ref = 0
    skipped_bad_text = 0
    skipped_silent_mix = 0
    ref_audible_cache: Dict[str, bool] = {}

    def _is_ref_audible(wp: str) -> bool:
        ok = ref_audible_cache.get(wp)
        if ok is None:
            ok = check_audio_slice_audible(wp, is_ref=True)
            ref_audible_cache[wp] = ok
        return ok

    for meeting_id in sorted(sessions.keys()):
        all_utts = sorted(sessions[meeting_id], key=lambda x: (x["start"], x["end"]))

        # O(N log N) sweep-line overlap check (replaces O(N^3) nested scans!)
        overlap_flags: Dict[int, bool] = {u["idx"]: False for u in all_utts}
        active: List[Dict[str, Any]] = []
        for u in all_utts:
            u_start = u["start"]
            active = [a for a in active if a["end"] > u_start + 0.05]
            for a in active:
                if a["speaker_id"] != u["speaker_id"]:
                    overlap_flags[u["idx"]] = True
                    overlap_flags[a["idx"]] = True
            active.append(u)

        solo_long_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        long_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        short_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for u in all_utts:
            if not is_recognizable_ref(u["text"]):
                continue
            spk = u["speaker_id"]
            if u["duration"] >= min_ref_sec:
                long_by_spk[spk].append(u)
                if not overlap_flags[u["idx"]]:
                    solo_long_by_spk[spk].append(u)
            elif u["duration"] >= 1.0:
                short_by_spk[spk].append(u)

        for u in all_utts:
            if not is_recognizable_target(u["text"]):
                skipped_bad_text += 1
                continue
            if not check_audio_slice_audible(u["audio_path"], is_ref=False):
                skipped_silent_mix += 1
                continue
            spk = u["speaker_id"]
            ref_u: Optional[Dict[str, Any]] = None
            for cand_pool in (solo_long_by_spk[spk], long_by_spk[spk], short_by_spk[spk]):
                if not cand_pool:
                    continue
                # Fast random draw first (succeeds in 1-2 tries >99% of the time)
                for _ in range(8):
                    c = rng.choice(cand_pool)
                    if (
                        c["idx"] != u["idx"]
                        and not _intervals_overlap(c["start"], c["end"], u["start"], u["end"], margin=0.2)
                        and _is_ref_audible(c["audio_path"])
                    ):
                        ref_u = c
                        break
                if ref_u is not None:
                    break
                valid = [
                    c
                    for c in cand_pool
                    if c["idx"] != u["idx"]
                    and not _intervals_overlap(c["start"], c["end"], u["start"], u["end"], margin=0.2)
                    and _is_ref_audible(c["audio_path"])
                ]
                if valid:
                    ref_u = rng.choice(valid)
                    break

            if ref_u is None:
                skipped_no_ref += 1
                continue
            has_overlap = overlap_flags[u["idx"]]
            records.append(
                {
                    "id": u["id"],
                    "mix_audio": u["audio_path"],
                    "ref_audio": ref_u["audio_path"],
                    "ref_text": ref_u["text"],
                    "target": u["text"],
                    "duration": round(u["duration"], 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": ("overlap" if has_overlap else "single") if config_tag == "sdm" else "ihm_single",
                    "is_negative": False,
                    "speaker_id": u["speaker_id"],
                }
            )

    out_path = output_dir / f"ami_{config_tag}_test.jsonl"
    write_jsonl(out_path, records)
    logger.info(
        "[AMI-%s] Wrote %d samples (skipped bad_text=%d, silent_mix=%d, no_ref=%d) -> %s",
        config_tag.upper(),
        len(records),
        skipped_bad_text,
        skipped_silent_mix,
        skipped_no_ref,
        out_path,
    )
    return out_path


def build_hf_single_eval_manifest(
    hf_disk_path: Path,
    tag: str,
    output_dir: Path,
    *,
    sample_rate: int = 16000,
    max_utt_sec: float = 24.0,
    workers: int = 16,
    seed: int = 42,
) -> Path:
    """Build single-speaker Table 3 manifest (e.g. CommonVoice zh / WenetSpeech) from a saved HF dataset."""
    from concurrent.futures import ThreadPoolExecutor

    ds = load_hf_audio_table(path=str(hf_disk_path), split="test", load_from_disk=True)
    wav_dir = output_dir / f"{tag}_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    total_rows = len(ds)
    logger.info("[%s] Extracting %d utterances from %s (workers=%d) ...", tag, total_rows, hf_disk_path, workers)

    # Read lightweight metadata columns in bulk (O(1) Arrow read; avoids datasets>=4.0 lazy Column trap)
    from src.data.hf_utils import read_hf_column

    cols = set(getattr(ds, "column_names", []) or [])
    text_col = next((c for c in ("sentence", "text", "raw_text", "transcription") if c in cols), None)
    spk_col = next((c for c in ("client_id", "speaker_id", "speaker") if c in cols), None)
    aid_col = next((c for c in ("aid", "sid", "id") if c in cols), None)
    if text_col is None:
        raise KeyError(f"[{tag}] No text column found in {sorted(cols)}")

    texts = read_hf_column(ds, text_col)
    spks = read_hf_column(ds, spk_col) if spk_col else None
    aids = read_hf_column(ds, aid_col) if aid_col else None

    def _extract_one(idx: int) -> Optional[Dict[str, Any]]:
        text = str(texts[idx] or "").strip()
        if not text:
            return None
        spk = str(spks[idx] or "").strip() if spks is not None else ""
        if not spk or spk.lower() in {"none", "null"}:
            aid = str(aids[idx] or "") if aids is not None else ""
            spk = aid.split("_")[0] if aid else f"spk_{idx}"

        # Check existing cached wav/flac first
        wav_path = wav_dir / f"{tag}_{idx:06d}.wav"
        flac_path = wav_dir / f"{tag}_{idx:06d}.flac"
        if wav_path.is_file():
            out_file = wav_path
            dur = float(sf.info(str(out_file)).duration)
        elif flac_path.is_file():
            out_file = flac_path
            dur = float(sf.info(str(out_file)).duration)
        else:
            audio_obj = ds[idx]["audio"]
            raw_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
            if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes[:4] == b"RIFF":
                out_file = wav_path
                out_file.write_bytes(raw_bytes)
                dur = float(sf.info(str(out_file)).duration)
            elif isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes[:4] == b"fLaC":
                out_file = flac_path
                out_file.write_bytes(raw_bytes)
                dur = float(sf.info(str(out_file)).duration)
            else:
                local_proc = AudioProcessor(sample_rate=sample_rate, feature_type="waveform")
                wav_t, dur = local_proc.load_audio(audio_obj)
                out_file = wav_path
                sf.write(str(out_file), wav_t.numpy(), sample_rate)

        if dur < 0.3 or dur > max_utt_sec:
            return None
        if not is_recognizable_target(text):
            return None
        if not check_audio_slice_audible(out_file, is_ref=False):
            return None
        return {
            "id": f"{tag}_{idx:06d}",
            "audio_path": str(out_file),
            "text": text,
            "duration": dur,
            "speaker_id": spk,
            "ref_ok": is_recognizable_ref(text) and check_audio_slice_audible(out_file, is_ref=True),
        }

    ref_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_rows: List[Dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for item in ex.map(_extract_one, range(total_rows), chunksize=32):
            done += 1
            if done % 1000 == 0 or done == total_rows:
                logger.info("  [%s] extracted %d / %d (kept=%d) ...", tag, done, total_rows, len(all_rows))
            if item is not None:
                if item["ref_ok"]:
                    ref_by_spk[item["speaker_id"]].append(item)
                all_rows.append(item)

    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    skipped = 0
    for item in all_rows:
        pool = [c for c in ref_by_spk[item["speaker_id"]] if c["id"] != item["id"]]
        if not pool:
            skipped += 1
            continue
        ref = rng.choice(pool)
        records.append(
            {
                "id": item["id"],
                "mix_audio": item["audio_path"],
                "ref_audio": ref["audio_path"],
                "ref_text": ref["text"],
                "target": item["text"],
                "duration": round(item["duration"], 3),
                "prompt": COCKTAIL_STANDARD_PROMPT,
                "scenario": "single_speaker",
                "is_negative": False,
                "speaker_id": item["speaker_id"],
            }
        )

    out_path = output_dir / f"{tag}_single.jsonl"
    write_jsonl(out_path, records)
    logger.info("[%s] Wrote %d single-speaker samples (skipped single-utt spks=%d) -> %s", tag, len(records), skipped, out_path)
    return out_path


def build_notsofar_eval_manifest(
    notsofar_dir: Path,
    output_dir: Path,
    *,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    max_utt_sec: float = 25.0,
    neg_ratio: float = 0.10,
    seed: int = 42,
) -> Path:
    """Build Clean v2 far-field TS-ASR eval manifest from Microsoft NOTSOFAR-1 (100% OOD English meetings).

    Recursively locates ``gt_transcription.json`` files under ``notsofar_dir``, pairs each utterance
    on the single-channel far-field microphone (``sc_*/*.wav``, fallback ``mc_*/*.wav`` ch0) with a
    leakage-free clean close-talk reference (``close_talk/*.wav``) strictly outside the utterance window,
    applies ``eval_quality`` text + audio checks, and adds same-meeting real hard negatives.
    """
    gt_files = sorted(notsofar_dir.rglob("gt_transcription.json"))
    if not gt_files:
        raise FileNotFoundError(f"No gt_transcription.json files found under {notsofar_dir}")

    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    stats: Dict[str, int] = defaultdict(int)
    audible_cache: Dict[Tuple[str, float, float, int, bool], bool] = {}

    def _is_audible(path_str: str, s_sec: float, e_sec: float, ch: int, *, is_ref: bool) -> bool:
        key = (path_str, round(s_sec, 3), round(e_sec, 3), ch, is_ref)
        ok = audible_cache.get(key)
        if ok is None:
            ok = check_audio_slice_audible(path_str, start_sec=s_sec, end_sec=e_sec, channel=ch, is_ref=is_ref)
            audible_cache[key] = ok
        return ok

    logger.info("[NOTSOFAR-1] Found %d meeting transcription files under %s", len(gt_files), notsofar_dir)
    for gt_path in gt_files:
        mtg_dir = gt_path.parent
        mtg_id = mtg_dir.name
        # Prefer single-channel far-field recording (sc_*/*.wav); fallback to mc_*/*.wav ch0
        far_candidates = sorted(p for p in mtg_dir.glob("sc_*/*.wav") if p.is_file())
        if not far_candidates:
            far_candidates = sorted(p for p in mtg_dir.glob("mc_*/*.wav") if p.is_file())
        if not far_candidates:
            stats["skipped_no_far_wav"] += 1
            continue
        far_wav = str(far_candidates[0])

        raw_entries = json.loads(gt_path.read_text(encoding="utf-8"))
        all_utts: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_entries):
            spk = str(item.get("speaker_id") or "").strip()
            s_t = float(item.get("start_time", 0.0) or 0.0)
            e_t = float(item.get("end_time", 0.0) or 0.0)
            dur = max(0.0, e_t - s_t)
            if not spk or dur < 0.2:
                continue
            text = clean_transcript(str(item.get("text") or ""))
            if not text:
                continue
            ct_rel = item.get("ct_wav_file_name")
            ct_path: Optional[str] = None
            if ct_rel:
                cand_ct = mtg_dir / str(ct_rel)
                if cand_ct.is_file():
                    ct_path = str(cand_ct)
            all_utts.append(
                {
                    "idx": idx,
                    "speaker_id": f"{mtg_id}:{spk}",
                    "start": s_t,
                    "end": e_t,
                    "duration": dur,
                    "text": text,
                    "ct_path": ct_path,
                }
            )
        if not all_utts:
            continue

        all_utts.sort(key=lambda u: (u["start"], u["end"]))
        overlap_flags: Dict[int, bool] = {u["idx"]: False for u in all_utts}
        active: List[Dict[str, Any]] = []
        for u in all_utts:
            u_start = u["start"]
            active = [a for a in active if a["end"] > u_start + 0.05]
            for a in active:
                if a["speaker_id"] != u["speaker_id"]:
                    overlap_flags[u["idx"]] = True
                    overlap_flags[a["idx"]] = True
            active.append(u)

        ref_pool_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for u in all_utts:
            if u["duration"] >= min_ref_sec and is_recognizable_ref(u["text"]):
                ref_pool_by_spk[u["speaker_id"]].append(u)

        meeting_spks = sorted(ref_pool_by_spk.keys())
        for u in all_utts:
            if u["duration"] > max_utt_sec:
                stats["skipped_too_long"] += 1
                continue
            if not is_recognizable_target(u["text"]):
                stats["skipped_bad_text"] += 1
                continue
            if not _is_audible(far_wav, u["start"], u["end"], 0, is_ref=False):
                stats["skipped_silent_mix"] += 1
                continue

            spk = u["speaker_id"]
            cands = [
                c
                for c in ref_pool_by_spk.get(spk, [])
                if c["idx"] != u["idx"]
                and not _intervals_overlap(c["start"], c["end"], u["start"], u["end"], margin=0.2)
            ]
            # Prefer close-talk solo refs first, then close-talk any, then far-field solo
            cands.sort(key=lambda c: (0 if c["ct_path"] else 1, 0 if not overlap_flags[c["idx"]] else 1))
            chosen_ref = None
            rng.shuffle(cands)
            cands.sort(key=lambda c: (0 if c["ct_path"] else 1, 0 if not overlap_flags[c["idx"]] else 1))
            for c in cands:
                r_path = c["ct_path"] or far_wav
                r_end = min(c["end"], c["start"] + max_ref_sec)
                if _is_audible(r_path, c["start"], r_end, 0, is_ref=True):
                    chosen_ref = (c, r_path, c["start"], r_end)
                    break
            if chosen_ref is None:
                stats["skipped_no_ref"] += 1
                continue

            ref_u, r_path, r_start, r_end = chosen_ref
            scen = "overlap" if overlap_flags[u["idx"]] else "single"
            records.append(
                {
                    "id": f"notsofar_{mtg_id}_{u['idx']:05d}",
                    "mix_audio": far_wav,
                    "start": round(u["start"], 3),
                    "end": round(u["end"], 3),
                    "channel": 0,
                    "ref_audio": r_path,
                    "ref_start": round(r_start, 3),
                    "ref_end": round(r_end, 3),
                    "ref_channel": 0,
                    "ref_text": ref_u["text"],
                    "target": u["text"],
                    "duration": round(u["duration"], 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": scen,
                    "is_negative": False,
                    "speaker_id": spk,
                }
            )
            stats[scen] += 1

            # Same-meeting hard negative (silent participant's close-talk ref vs active far-field window)
            if neg_ratio > 0 and rng.random() < neg_ratio:
                active_spks = {spk} | {
                    o["speaker_id"]
                    for o in all_utts
                    if _intervals_overlap(u["start"], u["end"], o["start"], o["end"])
                }
                silent_spks = [s for s in meeting_spks if s not in active_spks]
                if silent_spks:
                    neg_spk = rng.choice(silent_spks)
                    neg_cands = list(ref_pool_by_spk[neg_spk])
                    rng.shuffle(neg_cands)
                    for nc in neg_cands:
                        nr_path = nc["ct_path"] or far_wav
                        nr_end = min(nc["end"], nc["start"] + max_ref_sec)
                        if _is_audible(nr_path, nc["start"], nr_end, 0, is_ref=True):
                            records.append(
                                {
                                    "id": f"notsofar_neg_{mtg_id}_{u['idx']:05d}",
                                    "mix_audio": far_wav,
                                    "start": round(u["start"], 3),
                                    "end": round(u["end"], 3),
                                    "channel": 0,
                                    "ref_audio": nr_path,
                                    "ref_start": round(nc["start"], 3),
                                    "ref_end": round(nr_end, 3),
                                    "ref_channel": 0,
                                    "ref_text": nc["text"],
                                    "target": "",
                                    "duration": round(u["duration"], 3),
                                    "prompt": COCKTAIL_STANDARD_PROMPT,
                                    "scenario": "real_negative",
                                    "is_negative": True,
                                    "speaker_id": neg_spk,
                                }
                            )
                            stats["real_negative"] += 1
                            break

    out_path = output_dir / "notsofar1_far.jsonl"
    write_jsonl(out_path, records)
    logger.info("[NOTSOFAR-1] Wrote %d records -> %s | stats=%s", len(records), out_path, dict(stats))
    return out_path


def build_aishell5_eval_manifest(
    aishell5_dir: Path,
    splits: Sequence[str],
    output_dir: Path,
    *,
    min_ref_sec: float = 1.5,
    max_ref_sec: float = 4.0,
    max_utt_sec: float = 25.0,
    neg_ratio: float = 0.10,
    seed: int = 42,
) -> Path:
    """Build Clean v2 far-field TS-ASR eval manifest from AISHELL-5 (OpenSLR 159, 100% OOD Chinese in-car meetings).

    Handles AISHELL-5's dual-clock layout safely:
      - Far-field car-door mics (``DX01C01.wav .. DX04C01.wav``) and their ``DX*.TextGrid`` share
        the ``DX`` clock, whereas near-field headsets (``DA*.wav`` / ``DA*.TextGrid``) can differ by
        several seconds in total duration (~2.3s offset observed in Dev/003).
      - Target utterances are always sliced from far-field ``DX*C01.wav`` using ``DX*.TextGrid``
        timestamps (deduplicated across ``DX*.TextGrid`` files per session).
      - Enrollment ``ref_audio`` prefers clean near-field ``DA*.wav`` matched by speaker ID (with
        a generous +-5.0s exclusion margin AND text inequality to prevent cross-clock leakage),
        falling back to non-overlapping solo far-field ``DX`` utterances when ``DA*.wav`` is absent.
    """
    import re as _re

    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    stats: Dict[str, int] = defaultdict(int)
    audible_cache: Dict[Tuple[str, float, float, int, bool], bool] = {}

    def _is_audible(path_str: str, s_sec: float, e_sec: float, ch: int, *, is_ref: bool) -> bool:
        key = (path_str, round(s_sec, 3), round(e_sec, 3), ch, is_ref)
        ok = audible_cache.get(key)
        if ok is None:
            ok = check_audio_slice_audible(path_str, start_sec=s_sec, end_sec=e_sec, channel=ch, is_ref=is_ref)
            audible_cache[key] = ok
        return ok

    # Discover session directories across requested splits
    session_entries: List[Tuple[str, Path]] = []
    for sp in splits:
        sp_dir = aishell5_dir / sp
        if not sp_dir.is_dir():
            logger.warning("[AISHELL-5] Split directory not found, skipping: %s", sp_dir)
            continue
        # Any directory under sp_dir containing at least one DX*.wav or *.TextGrid
        cand_dirs = sorted({p.parent for p in sp_dir.rglob("*.TextGrid")})
        for d in cand_dirs:
            session_entries.append((sp, d))

    if not session_entries:
        raise FileNotFoundError(
            f"No AISHELL-5 session directories with *.TextGrid found under {aishell5_dir} (splits={list(splits)})"
        )

    logger.info("[AISHELL-5] Found %d session directories across splits %s", len(session_entries), list(splits))
    seat_re = _re.compile(r"^D[AX](\d+)", flags=_re.IGNORECASE)

    for sp_name, sess_dir in session_entries:
        sess_tag = f"{sp_name}_{sess_dir.name}"
        all_wavs = sorted(p for p in sess_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        all_tgs = sorted(p for p in sess_dir.iterdir() if p.is_file() and p.suffix.lower() == ".textgrid")

        dx_wavs = [p for p in all_wavs if p.stem.upper().startswith("DX")]
        da_wavs = [p for p in all_wavs if p.stem.upper().startswith("DA")]
        dx_tgs = [p for p in all_tgs if p.stem.upper().startswith("DX")]
        da_tgs = [p for p in all_tgs if p.stem.upper().startswith("DA")]

        if not dx_wavs:
            stats["skipped_no_dx_wav"] += 1
            continue
        if not dx_tgs:
            stats["skipped_no_dx_tg"] += 1
            continue

        # Prefer DX01C01.wav (or first sorted DX*.wav) as canonical far-field mix channel
        far_wav_path = next((p for p in dx_wavs if p.stem.upper().startswith("DX01")), dx_wavs[0])
        far_wav = str(far_wav_path)
        try:
            far_dur = float(sf.info(far_wav).duration)
        except Exception as exc:
            logger.warning("[AISHELL-5] Cannot read %s (%s), skipping session %s", far_wav, exc, sess_tag)
            stats["skipped_corrupt_wav"] += 1
            continue

        # 1) Index near-field DA*.wav + DA*.TextGrid by speaker tier name AND seat number
        da_wav_by_stem = {p.stem.upper(): p for p in da_wavs}
        da_pool_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        da_pool_by_seat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for tg_path in da_tgs:
            da_wp = da_wav_by_stem.get(tg_path.stem.upper())
            if da_wp is None:
                continue
            try:
                da_dur = float(sf.info(str(da_wp)).duration)
            except Exception:
                continue
            m_seat = seat_re.match(tg_path.stem)
            seat_num = m_seat.group(1) if m_seat else ""
            for tier_name, xmin, xmax, raw_txt in parse_textgrid(tg_path):
                s_t = max(0.0, float(xmin))
                e_t = min(da_dur, float(xmax))
                dur = e_t - s_t
                if dur < min_ref_sec:
                    continue
                text = clean_transcript(raw_txt)
                if not text or not is_recognizable_ref(text):
                    continue
                entry = {
                    "audio_path": str(da_wp),
                    "start": s_t,
                    "end": e_t,
                    "duration": dur,
                    "text": text,
                }
                spk_norm = tier_name.strip()
                da_pool_by_spk[spk_norm].append(entry)
                if seat_num:
                    da_pool_by_seat[seat_num].append(entry)

        # 2) Parse all DX*.TextGrid files (deduplicated on the shared DX far-field clock)
        seen_keys: set[Tuple[str, float, float]] = set()
        dx_utts: List[Dict[str, Any]] = []
        for tg_path in dx_tgs:
            m_seat = seat_re.match(tg_path.stem)
            tg_seat = m_seat.group(1) if m_seat else ""
            parsed = parse_textgrid(tg_path)
            unique_tiers = {t[0].strip() for t in parsed if t[0].strip()}
            single_tier_seat = tg_seat if len(unique_tiers) == 1 else ""
            for tier_name, xmin, xmax, raw_txt in parsed:
                spk_norm = tier_name.strip()
                if not spk_norm:
                    continue
                s_t = max(0.0, float(xmin))
                e_t = min(far_dur, float(xmax))
                dur = e_t - s_t
                if dur < 0.2:
                    continue
                text = clean_transcript(raw_txt)
                if not text:
                    continue
                dedup_k = (spk_norm, round(s_t, 2), round(e_t, 2))
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)
                dx_utts.append(
                    {
                        "idx": len(dx_utts),
                        "spk_raw": spk_norm,
                        "speaker_id": f"{sess_tag}:{spk_norm}",
                        "seat": single_tier_seat,
                        "start": s_t,
                        "end": e_t,
                        "duration": dur,
                        "text": text,
                    }
                )

        if not dx_utts:
            continue

        # 3) Sweep-line overlap tagging across all speakers in the car
        dx_utts.sort(key=lambda u: (u["start"], u["end"]))
        overlap_flags: Dict[int, bool] = {u["idx"]: False for u in dx_utts}
        active: List[Dict[str, Any]] = []
        for u in dx_utts:
            u_start = u["start"]
            active = [a for a in active if a["end"] > u_start + 0.05]
            for a in active:
                if a["speaker_id"] != u["speaker_id"]:
                    overlap_flags[u["idx"]] = True
                    overlap_flags[a["idx"]] = True
            active.append(u)

        # Far-field fallback ref pools per speaker (prefer solo >= min_ref_sec)
        dx_solo_ref_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        dx_any_ref_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for u in dx_utts:
            if u["duration"] >= min_ref_sec and is_recognizable_ref(u["text"]):
                dx_any_ref_by_spk[u["speaker_id"]].append(u)
                if not overlap_flags[u["idx"]]:
                    dx_solo_ref_by_spk[u["speaker_id"]].append(u)

        def _pick_aishell5_ref(
            spk_id: str,
            spk_raw: str,
            seat: str,
            target_u: Optional[Dict[str, Any]],
        ) -> Optional[Tuple[str, float, float, str, bool]]:
            """Return (ref_path, ref_start, ref_end, ref_text, used_near_da) or None."""
            da_pool = da_pool_by_spk.get(spk_raw) or (da_pool_by_seat.get(seat) if seat else None) or []
            if da_pool:
                cands = list(da_pool)
                rng.shuffle(cands)
                for c in cands:
                    if target_u is not None:
                        # Generous +-5.0s margin + text inequality prevents cross-clock leakage
                        if _intervals_overlap(c["start"], c["end"], target_u["start"], target_u["end"], margin=5.0):
                            continue
                        if c["text"] == target_u["text"]:
                            continue
                    r_end = min(c["end"], c["start"] + max_ref_sec)
                    if _is_audible(c["audio_path"], c["start"], r_end, 0, is_ref=True):
                        return c["audio_path"], c["start"], r_end, c["text"], True

            # Fallback to non-overlapping far-field DX utterance (solo preferred)
            for pool in (dx_solo_ref_by_spk.get(spk_id, []), dx_any_ref_by_spk.get(spk_id, [])):
                if not pool:
                    continue
                cands = list(pool)
                rng.shuffle(cands)
                for c in cands:
                    if target_u is not None:
                        if c["idx"] == target_u["idx"]:
                            continue
                        if _intervals_overlap(c["start"], c["end"], target_u["start"], target_u["end"], margin=0.5):
                            continue
                    r_end = min(c["end"], c["start"] + max_ref_sec)
                    if _is_audible(far_wav, c["start"], r_end, 0, is_ref=True):
                        return far_wav, c["start"], r_end, c["text"], False
            return None

        session_spks_info: Dict[str, Tuple[str, str]] = {}
        for u in dx_utts:
            session_spks_info.setdefault(u["speaker_id"], (u["spk_raw"], u["seat"]))
        all_session_spks = sorted(session_spks_info.keys())

        for u in dx_utts:
            if u["duration"] > max_utt_sec:
                stats["skipped_too_long"] += 1
                continue
            if not is_recognizable_target(u["text"]):
                stats["skipped_bad_text"] += 1
                continue
            if not _is_audible(far_wav, u["start"], u["end"], 0, is_ref=False):
                stats["skipped_silent_mix"] += 1
                continue

            ref_pick = _pick_aishell5_ref(u["speaker_id"], u["spk_raw"], u["seat"], u)
            if ref_pick is None:
                stats["skipped_no_ref"] += 1
                continue
            r_path, r_start, r_end, r_text, used_da = ref_pick
            stats["ref_near_da" if used_da else "ref_far_dx"] += 1

            scen = "overlap" if overlap_flags[u["idx"]] else "single"
            records.append(
                {
                    "id": f"aishell5_{sess_tag}_{u['idx']:05d}",
                    "mix_audio": far_wav,
                    "start": round(u["start"], 3),
                    "end": round(u["end"], 3),
                    "channel": 0,
                    "ref_audio": r_path,
                    "ref_start": round(r_start, 3),
                    "ref_end": round(r_end, 3),
                    "ref_channel": 0,
                    "ref_text": r_text,
                    "target": u["text"],
                    "duration": round(u["duration"], 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": scen,
                    "split": sp_name,
                    "is_negative": False,
                    "speaker_id": u["speaker_id"],
                }
            )
            stats[scen] += 1

            # Same-car hard negative (silent passenger during active speech window)
            if neg_ratio > 0 and rng.random() < neg_ratio:
                active_spks = {u["speaker_id"]} | {
                    o["speaker_id"]
                    for o in dx_utts
                    if _intervals_overlap(u["start"], u["end"], o["start"], o["end"], margin=0.2)
                }
                silent_spks = [s for s in all_session_spks if s not in active_spks]
                if silent_spks:
                    neg_spk = rng.choice(silent_spks)
                    neg_raw, neg_seat = session_spks_info[neg_spk]
                    neg_ref = _pick_aishell5_ref(neg_spk, neg_raw, neg_seat, target_u=None)
                    if neg_ref is not None:
                        nr_path, nr_start, nr_end, nr_text, _ = neg_ref
                        records.append(
                            {
                                "id": f"aishell5_neg_{sess_tag}_{u['idx']:05d}",
                                "mix_audio": far_wav,
                                "start": round(u["start"], 3),
                                "end": round(u["end"], 3),
                                "channel": 0,
                                "ref_audio": nr_path,
                                "ref_start": round(nr_start, 3),
                                "ref_end": round(nr_end, 3),
                                "ref_channel": 0,
                                "ref_text": nr_text,
                                "target": "",
                                "duration": round(u["duration"], 3),
                                "prompt": COCKTAIL_STANDARD_PROMPT,
                                "scenario": "real_negative",
                                "split": sp_name,
                                "is_negative": True,
                                "speaker_id": neg_spk,
                            }
                        )
                        stats["real_negative"] += 1

    out_path = output_dir / "aishell5_far.jsonl"
    write_jsonl(out_path, records)
    logger.info("[AISHELL-5] Wrote %d records -> %s | stats=%s", len(records), out_path, dict(stats))
    return out_path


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
    parser.add_argument(
        "--build_librimix",
        action="store_true",
        help="Also generate Paper Table 1 LibriMix (2mix/3mix) & LibriSpeechMix (2mix/3mix) from --librispeech_manifest.",
    )
    parser.add_argument(
        "--num_mixtures",
        type=int,
        default=500,
        help="Number of mixtures per Table 1 synthetic benchmark (generates N*2 samples for 2mix and N*3 for 3mix).",
    )
    parser.add_argument("--aishell1_manifest", type=str, default=None, help="AISHELL-1 test JSONL path.")
    parser.add_argument("--max_aishell_neg", type=int, default=1000, help="Cap AISHELL-1 Neg count (0 = all 7,176).")
    parser.add_argument("--ami_sdm_dir", type=str, default=None, help="Local HF save_to_disk path for AMI SDM test.")
    parser.add_argument("--ami_ihm_dir", type=str, default=None, help="Local HF save_to_disk path for AMI IHM test.")
    parser.add_argument("--commonvoice_zh_dir", type=str, default=None, help="Local HF save_to_disk path for CommonVoice zh test.")
    parser.add_argument("--wenetspeech_meeting_dir", type=str, default=None, help="Local HF save_to_disk path for WenetSpeech TEST_MEETING.")
    parser.add_argument("--notsofar_dir", type=str, default=None, help="Local Microsoft NOTSOFAR-1 eval_set directory.")
    parser.add_argument("--aishell5_dir", type=str, default=None, help="Local AISHELL-5 (OpenSLR 159) directory containing Dev/Eval1/Eval2.")
    parser.add_argument(
        "--aishell5_splits",
        nargs="+",
        default=["Dev", "Eval1", "Eval2"],
        help="AISHELL-5 splits to include (default: Dev Eval1 Eval2).",
    )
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
        ls_path = Path(args.librispeech_manifest)
        if args.build_librimix:
            build_librimix_and_librispeechmix(
                ls_path,
                out_dir,
                num_mixtures=args.num_mixtures,
                seed=args.seed,
            )
        else:
            build_single_and_neg_from_jsonl(
                ls_path,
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

    if args.ami_sdm_dir:
        build_ami_eval_manifest(Path(args.ami_sdm_dir), "sdm", out_dir, seed=args.seed)

    if args.ami_ihm_dir:
        build_ami_eval_manifest(Path(args.ami_ihm_dir), "ihm", out_dir, seed=args.seed)

    if args.commonvoice_zh_dir:
        build_hf_single_eval_manifest(Path(args.commonvoice_zh_dir), "commonvoice_zh", out_dir, seed=args.seed)

    if args.wenetspeech_meeting_dir:
        build_hf_single_eval_manifest(Path(args.wenetspeech_meeting_dir), "wenetspeech_meeting", out_dir, seed=args.seed)

    if args.notsofar_dir:
        build_notsofar_eval_manifest(Path(args.notsofar_dir), out_dir, seed=args.seed)

    if args.aishell5_dir:
        build_aishell5_eval_manifest(Path(args.aishell5_dir), args.aishell5_splits, out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
