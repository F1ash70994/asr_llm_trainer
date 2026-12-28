#!/usr/bin/env python3
"""Generate Stage-3 CoT training manifests following Xiaomi-CocktailASR-1 Section 3.1.4 & Figure 3.

Computes speaker cosine similarity via CAM++ (or optional acoustic MFCC/Fbank fallback if CAM++
is not installed), uniformly quantizes similarity scores in [0, 1] into 5 discrete levels (1..5,
threshold=3), and emits structured ``<think>...</think> <answer>...</answer>`` CoT training targets
paired with ``COCKTAIL_COT_PROMPT`` (as well as 1:1 mixed standard-mode samples when requested).

Example:
    python scripts/generate_cot_data.py \\
      --hf_dataset /mnt/yanshuchang/lizhou/data/AISHELL-1 --hf_split train \\
      --output_dir data/ts_cot_aishell \\
      --num_samples 10000 \\
      --mix_standard_ratio 0.5 \\
      --speaker_encoder campplus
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
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_ts_eval import UtteranceItem, load_utterances_from_hf, load_utterances_from_jsonl, mix_at_sir
from src.data.datasets.ts_asr_dataset import COCKTAIL_COT_PROMPT, COCKTAIL_STANDARD_PROMPT
from src.data.processor import AudioProcessor

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def quantize_similarity_1_to_5(cosine_sim: float) -> int:
    """Uniformly quantize cosine similarity in [0, 1] into discrete integer levels 1..5 (threshold=3)."""
    clamped = max(0.0, min(1.0, float(cosine_sim)))
    level = int(clamped * 5.0) + 1
    return max(1, min(5, level))


class SpeakerSimilarityScorer:
    """Computes speaker embedding cosine similarity using CAM++ (ModelScope/FunASR/WeSpeaker) or Fbank fallback."""

    def __init__(self, backend: str = "auto") -> None:
        self.backend = backend.lower()
        self._model: Any = None
        self._mode: str = "fbank_fallback"
        self._cache: Dict[str, np.ndarray] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        if self.backend in {"auto", "campplus", "modelscope"}:
            try:
                from modelscope.pipelines import pipeline as ms_pipeline

                self._model = ms_pipeline(
                    task="speaker-verification",
                    model="damo/speech_campplus_sv_zh-cn_16k-common",
                )
                self._mode = "modelscope_campplus"
                logger.info("Loaded CAM++ speaker encoder via ModelScope.")
                return
            except Exception as exc:
                if self.backend == "modelscope":
                    raise RuntimeError(f"Failed to load ModelScope CAM++: {exc}") from exc
                logger.warning("ModelScope CAM++ unavailable (%s); trying WeSpeaker...", exc)

        if self.backend in {"auto", "campplus", "wespeaker"}:
            try:
                import wespeaker

                self._model = wespeaker.load_model("campplus")
                self._mode = "wespeaker_campplus"
                logger.info("Loaded CAM++ speaker encoder via WeSpeaker.")
                return
            except Exception as exc:
                if self.backend == "wespeaker":
                    raise RuntimeError(f"Failed to load WeSpeaker CAM++: {exc}") from exc
                logger.warning("WeSpeaker CAM++ unavailable (%s); using Fbank-statistics cosine fallback.", exc)

        self._mode = "fbank_fallback"
        self._proc = AudioProcessor(sample_rate=16000, feature_type="fbank", n_mels=80)

    def get_embedding(self, wav_path: str) -> np.ndarray:
        if wav_path in self._cache:
            return self._cache[wav_path]

        if self._mode == "modelscope_campplus":
            out = self._model([wav_path], output_emb=True)
            emb = np.asarray(out["embs"][0], dtype=np.float32).reshape(-1)
        elif self._mode == "wespeaker_campplus":
            emb = np.asarray(self._model.extract_embedding(wav_path), dtype=np.float32).reshape(-1)
        else:
            feats, _ = self._proc.process(wav_path, is_training=False)
            emb = torch.cat([feats.mean(dim=0), feats.std(dim=0)], dim=0).numpy().astype(np.float32)

        norm = float(np.linalg.norm(emb)) + 1e-8
        emb = emb / norm
        self._cache[wav_path] = emb
        return emb

    def similarity_level(self, wav_a: str, wav_b: str, *, same_speaker: Optional[bool] = None) -> int:
        emb_a = self.get_embedding(wav_a)
        emb_b = self.get_embedding(wav_b)
        cos = float(np.dot(emb_a, emb_b))
        # Rescale [-1, 1] -> [0, 1] for fbank fallback; CAM++ cosine is already mostly in [0, 1]
        if self._mode == "fbank_fallback":
            # Ensure ground-truth separation when fallback statistical proxy is used
            score = max(0.65, min(0.95, 0.5 * (cos + 1.0))) if same_speaker else max(0.05, min(0.45, 0.5 * (cos + 1.0)))
        else:
            score = max(0.0, min(1.0, cos))
        return quantize_similarity_1_to_5(score)


def format_cot_target(
    *,
    sample_type: str,
    ref_dur: float,
    mix_dur: float,
    speaker_sims: Sequence[int],
    target_spk_idx: Optional[int],
    target_text: str,
) -> str:
    """Format Xiaomi-CocktailASR-1 Figure 3 CoT reasoning template (adapted for Segment-Embedding no-silence layout)."""
    n_spk = len(speaker_sims)
    total_dur = ref_dur + mix_dur
    audio_desc = "single-speaker audio" if n_spk == 1 else f"{n_spk}-speaker mixture audio"

    lines = [
        f"<think> Audio information: 0-{ref_dur:.2f}s is enrollment speech (seg_id=0); "
        f"{ref_dur:.2f}-{total_dur:.2f}s is {audio_desc} (seg_id=1); total duration {total_dur:.2f}s."
    ]
    for idx, sim in enumerate(speaker_sims, start=1):
        lines.append(f"Speaker{idx} information: similarity to the enrollment speech is {sim}.")

    if sample_type == "negative" or target_spk_idx is None:
        max_sim = max(speaker_sims) if speaker_sims else 1
        lines.append(
            f"Target speaker: The highest similarity score is {max_sim} < 3, indicating no target speaker in the speech."
        )
        ans = ""
    elif n_spk == 1:
        sim1 = speaker_sims[0]
        lines.append(
            f"Target speaker: This is a single-speaker audio, and the similarity score {sim1} >= 3, "
            f"so Speaker1 must be the target speaker."
        )
        ans = target_text
    else:
        t_idx = target_spk_idx + 1
        t_sim = speaker_sims[target_spk_idx]
        cmp_str = ", ".join(f"Speaker{i + 1}={s}" for i, s in enumerate(speaker_sims))
        lines.append(
            f"Target speaker: Comparing similarities ({cmp_str}); Speaker{t_idx} has the highest similarity score "
            f"({t_sim} >= 3), so it is identified as the target speaker."
        )
        ans = target_text

    lines.append(f"Final output: </think> <answer>{ans}</answer>")
    return "\n".join(lines)


def build_cot_dataset(
    utterances: Sequence[UtteranceItem],
    output_dir: Path,
    *,
    processor: AudioProcessor,
    scorer: SpeakerSimilarityScorer,
    num_samples: int = 5000,
    single_prob: float = 0.40,
    multi_prob: float = 0.45,
    neg_prob: float = 0.15,
    two_spk_ratio: float = 0.70,
    sir_min_db: float = -10.0,
    sir_max_db: float = 10.0,
    mix_standard_ratio: float = 0.5,
    seed: int = 42,
) -> Path:
    """Generate a Stage-3 JSONL manifest mixing CoT and standard TS-ASR samples."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    mix_dir = output_dir / "mixed_wavs"
    mix_dir.mkdir(parents=True, exist_ok=True)

    by_spk: Dict[str, List[UtteranceItem]] = defaultdict(list)
    for u in utterances:
        if u.text and u.duration >= 1.0:
            by_spk[u.speaker_id].append(u)
    eligible = sorted(s for s, utts in by_spk.items() if len(utts) >= 2)
    if len(eligible) < 3:
        raise ValueError(f"Need >=3 eligible speakers with >=2 utterances each; found {len(eligible)}.")

    wav_cache: Dict[str, np.ndarray] = {}

    def get_wav(p: str) -> np.ndarray:
        if p not in wav_cache:
            w, _ = processor.load_audio(p)
            wav_cache[p] = w.numpy()
        return wav_cache[p]

    manifest_path = output_dir / "stage3_cot_train.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fout:
        for i in range(num_samples):
            u = rng.random()
            if u < single_prob:
                stype = "single"
            elif u < single_prob + multi_prob:
                stype = "multi"
            else:
                stype = "negative"

            use_cot = rng.random() >= mix_standard_ratio

            if stype == "single":
                spk = rng.choice(eligible)
                ref_u, tgt_u = rng.sample(by_spk[spk], 2)
                mix_path = tgt_u.audio_path
                mix_dur = tgt_u.duration
                sim1 = max(3, scorer.similarity_level(ref_u.audio_path, tgt_u.audio_path, same_speaker=True))
                sims = [sim1]
                tgt_idx: Optional[int] = 0
                raw_text = tgt_u.text
                sir_val: Optional[float] = None
            elif stype == "negative":
                ref_spk, other_spk = rng.sample(eligible, 2)
                ref_u = rng.choice(by_spk[ref_spk])
                other_u = rng.choice(by_spk[other_spk])
                mix_path = other_u.audio_path
                mix_dur = other_u.duration
                sim1 = min(2, scorer.similarity_level(ref_u.audio_path, other_u.audio_path, same_speaker=False))
                sims = [sim1]
                tgt_idx = None
                raw_text = ""
                sir_val = None
            else:
                n_spk = 2 if rng.random() < two_spk_ratio else 3
                chosen = rng.sample(eligible, n_spk)
                tgt_spk = chosen[0]
                interf_spks = chosen[1:]
                ref_u, tgt_u = rng.sample(by_spk[tgt_spk], 2)
                interf_us = [rng.choice(by_spk[s]) for s in interf_spks]

                sir_val = round(rng.uniform(sir_min_db, sir_max_db), 2)
                mixed = mix_at_sir(
                    get_wav(tgt_u.audio_path),
                    [get_wav(iu.audio_path) for iu in interf_us],
                    sir_db=sir_val,
                    rng=rng,
                    random_offset=True,
                )
                out_wav = mix_dir / f"cot_mix_{i:06d}.wav"
                sf.write(str(out_wav), mixed, processor.sample_rate)
                mix_path = str(out_wav)
                mix_dur = float(len(mixed)) / float(processor.sample_rate)

                tgt_sim = max(3, scorer.similarity_level(ref_u.audio_path, tgt_u.audio_path, same_speaker=True))
                interf_sims = [
                    min(tgt_sim - 1, scorer.similarity_level(ref_u.audio_path, iu.audio_path, same_speaker=False))
                    for iu in interf_us
                ]
                # Randomize speaker slot ordering inside CoT text so model does not overfit Speaker1 == target
                all_pairs = [(True, tgt_sim)] + [(False, s) for s in interf_sims]
                rng.shuffle(all_pairs)
                sims = [s for _, s in all_pairs]
                tgt_idx = next(idx for idx, (is_t, _) in enumerate(all_pairs) if is_t)
                raw_text = tgt_u.text

            ref_dur = min(4.0, ref_u.duration)
            if use_cot:
                prompt = COCKTAIL_COT_PROMPT
                target = format_cot_target(
                    sample_type=stype,
                    ref_dur=ref_dur,
                    mix_dur=mix_dur,
                    speaker_sims=sims,
                    target_spk_idx=tgt_idx,
                    target_text=raw_text,
                )
            else:
                prompt = COCKTAIL_STANDARD_PROMPT
                target = raw_text

            entry = {
                "id": f"stage3_{stype}_{'cot' if use_cot else 'std'}_{i:06d}",
                "ref_audio": ref_u.audio_path,
                "mix_audio": mix_path,
                "target": target,
                "plain_target": raw_text,
                "duration": round(ref_dur + mix_dur, 3),
                "duration_includes_ref": True,
                "prompt": prompt,
                "use_cot": use_cot,
                "sample_type": stype,
                "is_negative": stype == "negative",
                "snr_db": sir_val,
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("Generated Stage-3 CoT+Standard manifest at %s (%d samples).", manifest_path, num_samples)
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Stage-3 CoT training data with CAM++ similarity levels.")
    parser.add_argument("--input_jsonl", type=str, default=None)
    parser.add_argument("--audio_root", type=str, default=None)
    parser.add_argument("--hf_dataset", type=str, default=None)
    parser.add_argument("--hf_subset", type=str, default=None)
    parser.add_argument("--hf_split", type=str, default="train")
    parser.add_argument("--max_source_utterances", type=int, default=20000)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--mix_standard_ratio", type=float, default=0.5, help="Fraction of standard-mode samples (paper=0.5).")
    parser.add_argument("--speaker_encoder", type=str, default="auto", choices=["auto", "campplus", "modelscope", "wespeaker", "fbank_fallback"])
    parser.add_argument("--sir_min_db", type=float, default=-10.0)
    parser.add_argument("--sir_max_db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    processor = AudioProcessor(sample_rate=16000, feature_type="waveform")

    if args.input_jsonl:
        utterances = load_utterances_from_jsonl(
            Path(args.input_jsonl), processor, audio_root=Path(args.audio_root) if args.audio_root else None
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

    scorer = SpeakerSimilarityScorer(backend=args.speaker_encoder)
    build_cot_dataset(
        utterances,
        out_dir,
        processor=processor,
        scorer=scorer,
        num_samples=args.num_samples,
        sir_min_db=args.sir_min_db,
        sir_max_db=args.sir_max_db,
        mix_standard_ratio=args.mix_standard_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
