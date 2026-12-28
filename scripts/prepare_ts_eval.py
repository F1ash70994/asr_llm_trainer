#!/usr/bin/env python3
"""Build reproducible Target-Speaker ASR (TS-ASR) evaluation benchmarks & negative-SNR stress tests.

Generates deterministic JSONL manifests (compatible with ``CocktailTSASRDataset`` and ``scripts/eval.py``)
and mixed 16kHz WAV files covering:
    1. ``single_speaker``: same-speaker enrollment + target utterance (evaluates FRR & Non-empty WER/CER)
    2. ``negative``: mismatched-speaker enrollment + non-target utterance (evaluates RR & FAR)
    3. ``mix_{K}spk_{SNR}db``: multi-speaker mixtures at exact RMS-controlled SIR (e.g. +5, 0, -5, -10 dB)

Examples:
    # From a speaker-labeled JSONL manifest (columns: id, audio_path, text, speaker_id)
    python scripts/prepare_ts_eval.py \\
      --input_jsonl data/aishell_test.jsonl \\
      --output_dir data/ts_eval_aishell \\
      --num_samples_per_scenario 100 \\
      --snr_list 5 0 -5 -10 \\
      --num_speakers_list 2 3

    # From HuggingFace LibriSpeech test-clean (auto-extracts speaker_id)
    python scripts/prepare_ts_eval.py \\
      --hf_dataset openslr/librispeech_asr --hf_subset clean --hf_split test \\
      --output_dir data/ts_eval_librispeech \\
      --num_samples_per_scenario 100 \\
      --snr_list 5 0 -5 -10 \\
      --num_speakers_list 2 3
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.audio_mixing import infer_speaker_id, mix_waveforms_at_sir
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


@dataclass
class UtteranceItem:
    id: str
    speaker_id: str
    audio_path: str
    text: str
    duration: float


# Re-exported alias for backwards compatibility with existing callers/tests
mix_at_sir = mix_waveforms_at_sir


def load_utterances_from_jsonl(
    manifest_path: Path,
    processor: AudioProcessor,
    *,
    audio_root: Optional[Path] = None,
) -> List[UtteranceItem]:
    items: List[UtteranceItem] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_path = str(obj.get("audio_path") or obj.get("audio_filepath") or "")
            if not raw_path:
                continue
            p = Path(raw_path)
            if not p.is_absolute() and audio_root is not None:
                p = audio_root / p
            utt_id = str(obj.get("id", f"utt_{idx:06d}"))
            spk = infer_speaker_id(row=obj, utt_id=utt_id, audio_path=str(p))
            text = str(obj.get("target") if obj.get("target") is not None else obj.get("text", "")).strip()
            dur = float(obj.get("duration", 0.0) or 0.0)
            if dur <= 0.0:
                _, dur = processor.load_audio(str(p))
            items.append(UtteranceItem(id=utt_id, speaker_id=spk, audio_path=str(p), text=text, duration=dur))
    return items


def load_utterances_from_hf(
    repo_id: str,
    subset: Optional[str],
    split: str,
    cache_wav_dir: Path,
    processor: AudioProcessor,
    *,
    max_source_utterances: int = 2000,
) -> List[UtteranceItem]:
    cache_wav_dir.mkdir(parents=True, exist_ok=True)
    ds = load_hf_audio_table(path=repo_id, subset=subset, split=split)

    items: List[UtteranceItem] = []
    limit = min(len(ds), max_source_utterances) if max_source_utterances > 0 else len(ds)
    for idx in range(limit):
        row = ds[idx]
        audio_obj = row["audio"]
        raw_audio_path = audio_obj.get("path", "") if isinstance(audio_obj, dict) else ""
        utt_id = str(
            row.get("id")
            or row.get("audio_id")
            or row.get("WavPath")
            or raw_audio_path
            or f"hf_{idx:06d}"
        )
        safe_stem = Path(utt_id).stem.replace("/", "_")
        wav_path = cache_wav_dir / f"{safe_stem}.wav"
        if not wav_path.is_file():
            wav_tensor, dur = processor.load_audio(audio_obj)
            sf.write(str(wav_path), wav_tensor.numpy(), processor.sample_rate)
        else:
            info = sf.info(str(wav_path))
            dur = float(info.duration)
        spk = infer_speaker_id(row=row, utt_id=utt_id, audio_path=str(raw_audio_path or wav_path))
        if spk.strip().lower() in {"", "none", "null", "unknown", "spk_unknown"}:
            continue
        text = str(
            row.get("raw_text")
            or row.get("text")
            or row.get("normalized_text")
            or row.get("sentence")
            or ""
        ).strip()
        if not text or dur > 24.0:
            continue
        items.append(UtteranceItem(id=safe_stem, speaker_id=spk, audio_path=str(wav_path), text=text, duration=dur))
    return items


def build_ts_eval_suite(
    utterances: Sequence[UtteranceItem],
    output_dir: Path,
    *,
    processor: AudioProcessor,
    num_samples_per_scenario: int = 100,
    snr_list: Sequence[float] = (5.0, 0.0, -5.0, -10.0),
    num_speakers_list: Sequence[int] = (2, 3),
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate single-speaker, negative, and multi-speaker SIR-controlled manifests + mixed WAVs."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    mix_wav_dir = output_dir / "mixed_wavs"
    mix_wav_dir.mkdir(parents=True, exist_ok=True)

    by_spk: Dict[str, List[UtteranceItem]] = defaultdict(list)
    ref_by_spk: Dict[str, List[UtteranceItem]] = defaultdict(list)
    for u in utterances:
        if u.duration < 1.0 or not is_recognizable_target(u.text):
            continue
        if not check_audio_slice_audible(u.audio_path, is_ref=False):
            continue
        by_spk[u.speaker_id].append(u)
        if is_recognizable_ref(u.text) and check_audio_slice_audible(u.audio_path, is_ref=True):
            ref_by_spk[u.speaker_id].append(u)

    eligible_spks = sorted(
        s for s, utts in by_spk.items() if len(utts) >= 2 and len(ref_by_spk.get(s, [])) >= 1
    )
    if len(eligible_spks) < max(num_speakers_list, default=2):
        raise ValueError(
            f"Need at least {max(num_speakers_list, default=2)} speakers with >=2 recognizable utterances "
            f"(>=1 ref-eligible); found {len(eligible_spks)}."
        )

    def _draw_ref_and_target(spk: str) -> Tuple[UtteranceItem, UtteranceItem]:
        ref_u = rng.choice(ref_by_spk[spk])
        tgt_pool = [u for u in by_spk[spk] if u.id != ref_u.id]
        tgt_u = rng.choice(tgt_pool)
        return ref_u, tgt_u

    wav_cache: Dict[str, np.ndarray] = {}

    def get_wav(path: str) -> np.ndarray:
        if path not in wav_cache:
            t, _ = processor.load_audio(path)
            wav_cache[path] = t.numpy()
        return wav_cache[path]

    all_entries: List[Dict[str, Any]] = []
    manifest_paths: Dict[str, Path] = {}

    def write_manifest(name: str, entries: List[Dict[str, Any]]) -> None:
        p = output_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        manifest_paths[name] = p
        logger.info("Wrote %s (%d samples)", p, len(entries))

    # 1. Single-speaker scenario (FRR & Non-empty WER/CER)
    single_entries: List[Dict[str, Any]] = []
    for i in range(num_samples_per_scenario):
        spk = eligible_spks[i % len(eligible_spks)]
        ref_utt, tgt_utt = _draw_ref_and_target(spk)
        entry = {
            "id": f"single_{i:05d}",
            "ref_audio": ref_utt.audio_path,
            "ref_text": ref_utt.text,
            "mix_audio": tgt_utt.audio_path,
            "target": tgt_utt.text,
            "duration": round(tgt_utt.duration, 3),
            "prompt": COCKTAIL_STANDARD_PROMPT,
            "scenario": "single_speaker",
            "snr_db": "clean",
            "num_interferers": 0,
            "is_negative": False,
            "speaker_id": spk,
        }
        single_entries.append(entry)
    write_manifest("single_speaker", single_entries)
    all_entries.extend(single_entries)

    # 2. Negative scenario (target speaker absent -> RR & FAR)
    neg_entries: List[Dict[str, Any]] = []
    for i in range(num_samples_per_scenario):
        ref_spk, other_spk = rng.sample(eligible_spks, 2)
        ref_utt = rng.choice(ref_by_spk[ref_spk])
        other_utt = rng.choice(by_spk[other_spk])
        entry = {
            "id": f"neg_{i:05d}",
            "ref_audio": ref_utt.audio_path,
            "ref_text": ref_utt.text,
            "mix_audio": other_utt.audio_path,
            "target": "",
            "duration": round(other_utt.duration, 3),
            "prompt": COCKTAIL_STANDARD_PROMPT,
            "scenario": "negative",
            "snr_db": "neg",
            "num_interferers": 1,
            "is_negative": True,
            "speaker_id": ref_spk,
        }
        neg_entries.append(entry)
    write_manifest("negative", neg_entries)
    all_entries.extend(neg_entries)

    # 3. Multi-speaker SIR-controlled stress-test scenarios
    for n_spk in num_speakers_list:
        n_interf = n_spk - 1
        for snr_db in snr_list:
            snr_tag = f"neg{abs(int(snr_db))}db" if snr_db < 0 else f"{int(snr_db)}db"
            scenario_name = f"mix_{n_spk}spk_{snr_tag}"
            entries: List[Dict[str, Any]] = []
            for i in range(num_samples_per_scenario):
                chosen_spks = rng.sample(eligible_spks, n_spk)
                tgt_spk = chosen_spks[0]
                interf_spks = chosen_spks[1:]

                ref_utt, tgt_utt = _draw_ref_and_target(tgt_spk)
                interf_utts = [rng.choice(by_spk[s]) for s in interf_spks]

                mixed_wav = mix_at_sir(
                    get_wav(tgt_utt.audio_path),
                    [get_wav(u.audio_path) for u in interf_utts],
                    sir_db=float(snr_db),
                    rng=rng,
                    random_offset=True,
                )
                out_wav = mix_wav_dir / f"{scenario_name}_{i:05d}.wav"
                sf.write(str(out_wav), mixed_wav, processor.sample_rate)

                entry = {
                    "id": f"{scenario_name}_{i:05d}",
                    "ref_audio": ref_utt.audio_path,
                    "ref_text": ref_utt.text,
                    "mix_audio": str(out_wav),
                    "target": tgt_utt.text,
                    "duration": round(len(mixed_wav) / float(processor.sample_rate), 3),
                    "prompt": COCKTAIL_STANDARD_PROMPT,
                    "scenario": scenario_name,
                    "snr_db": float(snr_db),
                    "num_interferers": n_interf,
                    "is_negative": False,
                    "speaker_id": tgt_spk,
                }
                entries.append(entry)
            write_manifest(scenario_name, entries)
            all_entries.extend(entries)

    write_manifest("all_eval", all_entries)
    return manifest_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TS-ASR multi-SNR & negative evaluation suite.")
    parser.add_argument("--input_jsonl", type=str, default=None, help="Local speaker-labeled JSONL manifest.")
    parser.add_argument("--audio_root", type=str, default=None, help="Optional root directory for relative paths.")
    parser.add_argument("--hf_dataset", type=str, default=None, help="HF dataset repo ID (e.g. openslr/librispeech_asr).")
    parser.add_argument("--hf_subset", type=str, default=None, help="HF dataset subset/config.")
    parser.add_argument("--hf_split", type=str, default="test", help="HF dataset split.")
    parser.add_argument("--max_source_utterances", type=int, default=2000)
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save mixed WAVs and JSONLs.")
    parser.add_argument("--num_samples_per_scenario", type=int, default=100)
    parser.add_argument("--snr_list", type=float, nargs="+", default=[5.0, 0.0, -5.0, -10.0])
    parser.add_argument("--num_speakers_list", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    processor = AudioProcessor(sample_rate=args.sample_rate, feature_type="waveform")

    if args.input_jsonl:
        utterances = load_utterances_from_jsonl(
            Path(args.input_jsonl),
            processor,
            audio_root=Path(args.audio_root) if args.audio_root else None,
        )
    elif args.hf_dataset:
        utterances = load_utterances_from_hf(
            args.hf_dataset,
            args.hf_subset,
            args.hf_split,
            cache_wav_dir=out_dir / "source_wavs",
            processor=processor,
            max_source_utterances=args.max_source_utterances,
        )
    else:
        raise ValueError("Provide either --input_jsonl or --hf_dataset.")

    logger.info("Loaded %d source utterances.", len(utterances))
    build_ts_eval_suite(
        utterances,
        out_dir,
        processor=processor,
        num_samples_per_scenario=args.num_samples_per_scenario,
        snr_list=args.snr_list,
        num_speakers_list=args.num_speakers_list,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
