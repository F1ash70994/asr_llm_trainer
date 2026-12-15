"""Online dynamic-mixing Target-Speaker ASR dataset with feature-level Segment Embedding support.

Supports multi-source scaling (from pilot AISHELL-1 + LibriSpeech up to 10k+ hour multi-corpus mixtures):
    - Reads local HuggingFace directories, ``save_to_disk`` Arrow folders, or JSONL manifests
      without upfront audio decoding (zero disk bloat).
    - Builds per-source speaker pools on startup and dynamically constructs every epoch:
        * Single-speaker TS-ASR pairs (same speaker, 2 distinct utterances)
        * Multi-speaker mixtures (2-spk / 3-spk at exact RMS-controlled SIR in [sir_min_db, sir_max_db])
        * Optional additive environmental background noise (MUSAN / DNS Noise)
        * Negative rejection samples (mismatched speaker reference -> target == "")
    - Concatenates ``ref_feats`` (seg_id=0) and ``mix_feats`` (seg_id=1) directly at the feature
      level with ZERO silence padding (also supports ``concat_mode="concat"`` for ablation).
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from src.core.registry import DATASET_REGISTRY
from src.data.audio_mixing import infer_speaker_id, mix_waveforms_at_sir
from src.data.datasets.base import AudioSample, BaseAudioDataset
from src.data.datasets.ts_asr_dataset import (
    COCKTAIL_STANDARD_PROMPT,
    concat_features_with_segment_ids,
    concat_reference_and_mixture,
    crop_reference_waveform,
)
from src.data.hf_utils import load_hf_audio_table, read_hf_column
from src.data.processor import AudioProcessor
from src.data.text_override import TextOverrideEntry, load_text_override_entries

logger = logging.getLogger(__name__)


@dataclass
class _SourceEntry:
    source_idx: int
    row_idx: int
    utt_id: str
    speaker_id: str
    text: str
    duration: float


class _CorpusBackend:
    """Lightweight handle for a single HF or JSONL corpus supporting O(1) audio loading by row_idx."""

    def __init__(self, spec: Mapping[str, Any], source_idx: int) -> None:
        self.source_idx = source_idx
        self.name = str(spec.get("alias") or spec.get("path") or spec.get("manifest_path") or f"src{source_idx}")
        self.format = str(spec.get("format", "huggingface")).lower()
        self.field_map = dict(spec.get("field_map") or {})
        self.default_duration = float(spec.get("default_duration", 5.0))
        self.weight = float(spec.get("weight", 1.0))
        raw_max_h = spec.get("max_hours")
        self.max_hours: Optional[float] = float(raw_max_h) if raw_max_h is not None else None
        self.max_samples = int(spec["max_samples"]) if spec.get("max_samples") else None
        self.audio_root = Path(spec["audio_root"]) if spec.get("audio_root") else None
        override_path = spec.get("text_override_path")
        self._text_override: Optional[Dict[str, TextOverrideEntry]] = (
            load_text_override_entries(override_path) if override_path else None
        )
        self.drop_unmatched_text_override = bool(spec.get("drop_unmatched_text_override", True))

        self._hf_ds: Any = None
        self._jsonl_rows: Optional[List[Dict[str, Any]]] = None
        self.entries: List[_SourceEntry] = []

        if self.format in {"jsonl", "json"}:
            self._init_jsonl(Path(spec["manifest_path"]))
        else:
            self._init_hf(spec)

    def _lookup_override(self, utt_id: str) -> Optional[TextOverrideEntry]:
        if self._text_override is None:
            return None
        return self._text_override.get(utt_id) or self._text_override.get(Path(utt_id).stem)

    def _init_jsonl(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Dynamic TS-ASR JSONL manifest not found: {path}")
        id_col = self.field_map.get("id", "id")
        audio_col = self.field_map.get("audio", "audio_path")
        text_col = self.field_map.get("target", "text")
        spk_col = self.field_map.get("speaker_id", "speaker_id")
        dur_col = self.field_map.get("duration", "duration")

        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                tar_path = obj.get("tar_path")
                tar_offset = obj.get("tar_offset")
                tar_size = obj.get("tar_size")

                raw_audio = obj.get(audio_col) or obj.get("audio_filepath") or obj.get("audio_path")
                if not raw_audio and not (tar_path and tar_offset is not None and tar_size is not None):
                    continue
                if raw_audio:
                    p = Path(str(raw_audio))
                    if not p.is_absolute() and self.audio_root is not None:
                        p = self.audio_root / p
                    audio_str = str(p)
                else:
                    audio_str = str(tar_path)

                utt_id = str(obj.get(id_col, f"{self.name}_{idx}"))
                text = str(obj.get(text_col) if obj.get(text_col) is not None else obj.get("target", "")).strip()
                dur = float(obj.get(dur_col, 0.0) or 0.0)
                if self._text_override is not None:
                    ov = self._lookup_override(utt_id)
                    if ov is not None:
                        text = ov.text
                        if dur <= 0.0 and ov.duration is not None:
                            dur = ov.duration
                    elif self.drop_unmatched_text_override:
                        continue
                if not text:
                    continue
                spk = infer_speaker_id(explicit_spk=obj.get(spk_col), row=obj, utt_id=utt_id, audio_path=audio_str)
                dur = dur or self.default_duration
                row_idx = len(rows)
                if tar_path and tar_offset is not None and tar_size is not None:
                    tp = Path(str(tar_path))
                    if not tp.is_absolute() and self.audio_root is not None:
                        tp = self.audio_root / tp
                    rows.append(
                        {
                            "tar_path": str(tp),
                            "tar_offset": int(tar_offset),
                            "tar_size": int(tar_size),
                        }
                    )
                else:
                    row_info: Dict[str, Any] = {"audio": audio_str}
                    if obj.get("start") is not None:
                        row_info["start"] = float(obj["start"])
                    if obj.get("end") is not None:
                        row_info["end"] = float(obj["end"])
                    if obj.get("channel") is not None:
                        row_info["channel"] = int(obj["channel"])
                    rows.append(row_info)
                self.entries.append(
                    _SourceEntry(
                        source_idx=self.source_idx,
                        row_idx=row_idx,
                        utt_id=utt_id,
                        speaker_id=f"s{self.source_idx}:{spk}",
                        text=text,
                        duration=dur,
                    )
                )
                if self.max_samples and len(rows) >= self.max_samples:
                    break
        self._jsonl_rows = rows

    def _init_hf(self, spec: Mapping[str, Any]) -> None:
        ds = load_hf_audio_table(
            path=str(spec["path"]),
            subset=spec.get("subset"),
            split=str(spec.get("split", "train")),
            load_from_disk=bool(spec.get("load_from_disk", False)),
            auto_concat_sharded_split=True,
        )
        if self.max_samples and len(ds) > self.max_samples:
            ds = ds.select(range(self.max_samples))

        self._hf_ds = ds
        cols = set(ds.column_names)
        id_col = self.field_map.get("id", "id" if "id" in cols else ("WavPath" if "WavPath" in cols else None))
        text_col = self.field_map.get("target", "text" if "text" in cols else "sentence")
        spk_col = self.field_map.get("speaker_id", "speaker_id" if "speaker_id" in cols else None)
        dur_col = self.field_map.get("duration", "duration" if "duration" in cols else None)
        self._audio_col = self.field_map.get("audio", "audio")

        raw_ids = read_hf_column(ds, id_col) if id_col and id_col in cols else None
        raw_texts = read_hf_column(ds, text_col) if text_col in cols else [""] * len(ds)
        raw_spks = read_hf_column(ds, spk_col) if spk_col and spk_col in cols else None
        raw_durs = read_hf_column(ds, dur_col) if dur_col and dur_col in cols else None

        dropped_unmatched = 0
        for idx in range(len(ds)):
            utt_id = str(raw_ids[idx]) if raw_ids is not None else f"{self.name}_{idx}"
            text = str(raw_texts[idx] or "").strip()
            dur = float(raw_durs[idx]) if (raw_durs is not None and raw_durs[idx]) else 0.0
            if self._text_override is not None:
                ov = self._lookup_override(utt_id)
                if ov is not None:
                    text = ov.text
                    if dur <= 0.0 and ov.duration is not None:
                        dur = ov.duration
                elif self.drop_unmatched_text_override:
                    dropped_unmatched += 1
                    continue
            if not text:
                continue
            explicit_spk = raw_spks[idx] if raw_spks is not None else None
            spk = infer_speaker_id(explicit_spk=explicit_spk, utt_id=utt_id, audio_path=utt_id)
            self.entries.append(
                _SourceEntry(
                    source_idx=self.source_idx,
                    row_idx=idx,
                    utt_id=utt_id,
                    speaker_id=f"s{self.source_idx}:{spk}",
                    text=text,
                    duration=dur if dur > 0.0 else self.default_duration,
                )
            )
        if dropped_unmatched > 0:
            logger.info(
                "[%s] text_override matched %d / %d samples (dropped %d unmatched).",
                self.name,
                len(self.entries),
                len(self.entries) + dropped_unmatched,
                dropped_unmatched,
            )

    def load_waveform(self, row_idx: int, processor: AudioProcessor) -> Tuple[torch.Tensor, float]:
        if self._jsonl_rows is not None:
            row = self._jsonl_rows[row_idx]
            if "tar_path" in row:
                with open(row["tar_path"], "rb") as tf:
                    tf.seek(row["tar_offset"])
                    raw_bytes = tf.read(row["tar_size"])
                return processor.load_audio({"bytes": raw_bytes})
            return processor.load_audio(
                row["audio"],
                start_sec=row.get("start"),
                end_sec=row.get("end"),
                channel=row.get("channel"),
            )
        audio_obj = self._hf_ds[row_idx][self._audio_col]
        return processor.load_audio(audio_obj)


@DATASET_REGISTRY.register("ts_asr_dynamic", aliases=["dynamic_ts_asr", "cocktail_dynamic"])
class DynamicCocktailTSASRDataset(BaseAudioDataset):
    """Online dynamic-mixing TS-ASR dataset producing feature-concatenated ``(ref, mix)`` + ``segment_ids``.

    Supports:
        - Single-speaker pairs (``single_prob``)
        - Multi-speaker mixtures (``multi_prob``, 2-spk & 3-spk at SIR in ``[sir_min_db, sir_max_db]``)
        - Negative samples (``neg_prob``, mismatched reference speaker -> ``target = ""``)
        - Optional background noise directory / manifest (``noise_dir``, ``noise_prob``)
        - Feature-level concatenation with BERT-style Segment IDs (``concat_mode="segment"``, zero silence)
          or Xiaomi waveform concatenation (``concat_mode="concat"``, 1s silence) for ablation.
    """

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        sources: Sequence[Mapping[str, Any]],
        default_prompt: str = COCKTAIL_STANDARD_PROMPT,
        default_system_prompt: Optional[str] = None,
        concat_mode: str = "segment",
        silence_sec: float = 1.0,
        ref_min_sec: float = 1.0,
        ref_max_sec: float = 4.0,
        single_prob: float = 0.40,
        multi_prob: float = 0.50,
        neg_prob: float = 0.10,
        two_spk_ratio: float = 0.70,
        sir_min_db: float = -10.0,
        sir_max_db: float = 10.0,
        noise_dir: Optional[Union[str, Sequence[str]]] = None,
        noise_prob: float = 0.0,
        noise_snr_min_db: float = 0.0,
        noise_snr_max_db: float = 20.0,
        concat_short_utts_prob: float = 0.0,
        short_utt_threshold_sec: float = 6.0,
        concat_short_utts_max_chunks: int = 3,
        max_total_duration: float = 29.5,
        min_duration: float = 0.0,
        max_duration: Optional[float] = 25.0,
        seed: int = 42,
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
        mode = str(concat_mode).lower()
        if mode not in {"segment", "concat"}:
            raise ValueError(f"Unsupported concat_mode '{concat_mode}'. Use 'segment' or 'concat'.")
        self.concat_mode = mode
        self.silence_sec = float(silence_sec)
        self.ref_min_sec = float(ref_min_sec)
        self.ref_max_sec = float(ref_max_sec)

        total_p = float(single_prob) + float(multi_prob) + float(neg_prob)
        if total_p <= 0:
            raise ValueError("Sum of single_prob + multi_prob + neg_prob must be > 0.")
        self.single_prob = float(single_prob) / total_p
        self.multi_prob = float(multi_prob) / total_p
        self.neg_prob = float(neg_prob) / total_p
        self.two_spk_ratio = float(two_spk_ratio)
        self.sir_min_db = float(sir_min_db)
        self.sir_max_db = float(sir_max_db)
        self.noise_prob = float(noise_prob)
        self.noise_snr_min_db = float(noise_snr_min_db)
        self.noise_snr_max_db = float(noise_snr_max_db)
        self.concat_short_utts_prob = float(concat_short_utts_prob)
        self.short_utt_threshold_sec = float(short_utt_threshold_sec)
        self.concat_short_utts_max_chunks = max(2, int(concat_short_utts_max_chunks))
        self.max_total_duration = float(max_total_duration)
        self.max_total_frames = int(round(self.max_total_duration * 100.0))
        self.seed = int(seed)
        self._epoch = 0

        if not sources:
            raise ValueError("DynamicCocktailTSASRDataset requires at least one entry in 'sources'.")

        self.backends: List[_CorpusBackend] = []
        self.items: List[_SourceEntry] = []
        self.spk_to_entries: Dict[str, List[_SourceEntry]] = defaultdict(list)
        self.source_to_spks: Dict[int, List[str]] = defaultdict(list)

        for src_idx, src_spec in enumerate(sources):
            backend = _CorpusBackend(src_spec, source_idx=src_idx)
            self.backends.append(backend)

            # Group by speaker and keep speakers with >= 2 utterances (needed for distinct ref + target)
            local_spk_map: Dict[str, List[_SourceEntry]] = defaultdict(list)
            for entry in backend.entries:
                if self._within_duration_bounds(entry.duration):
                    local_spk_map[entry.speaker_id].append(entry)

            eligible_entries: List[_SourceEntry] = []
            for spk, spk_list in local_spk_map.items():
                if len(spk_list) >= 2:
                    self.spk_to_entries[spk] = spk_list
                    self.source_to_spks[src_idx].append(spk)
                    eligible_entries.extend(spk_list)

            # Apply optional max_hours cap or integer/fractional weight (shuffled across speakers)
            weight = backend.weight
            max_hours = backend.max_hours
            if eligible_entries and weight > 0 and (max_hours is None or max_hours > 0):
                src_rng = random.Random(self.seed + src_idx * 9973)
                if max_hours is not None:
                    target_sec = max_hours * 3600.0
                    shuffled = list(eligible_entries)
                    src_rng.shuffle(shuffled)
                    acc_sec = 0.0
                    picked: List[_SourceEntry] = []
                    for e in shuffled:
                        if picked and acc_sec + e.duration > target_sec:
                            break
                        picked.append(e)
                        acc_sec += e.duration
                    self.items.extend(picked)
                    logger.info(
                        "Dynamic TS-ASR source '%s' capped to max_hours=%.2fh -> %d / %d entries (%.2fh).",
                        backend.name,
                        max_hours,
                        len(picked),
                        len(eligible_entries),
                        acc_sec / 3600.0,
                    )
                else:
                    reps = int(math.floor(weight))
                    frac = weight - reps
                    for _ in range(reps):
                        self.items.extend(eligible_entries)
                    if frac > 0:
                        take = max(1, int(round(len(eligible_entries) * frac)))
                        shuffled = list(eligible_entries)
                        src_rng.shuffle(shuffled)
                        self.items.extend(shuffled[:take])

        self.all_speakers: List[str] = sorted(self.spk_to_entries.keys())
        if len(self.all_speakers) < 2:
            raise ValueError(
                f"DynamicCocktailTSASRDataset needs >=2 speakers with >=2 utterances each; "
                f"found {len(self.all_speakers)}."
            )

        self._durations: List[float] = [
            min(self.max_total_duration, e.duration + self.ref_max_sec) for e in self.items
        ]

        # Optional background noise file list (supports a single dir/file or list of dirs/files)
        self.noise_files: List[str] = []
        if noise_dir:
            noise_specs = [noise_dir] if isinstance(noise_dir, (str, Path)) else list(noise_dir)
            for ns in noise_specs:
                nd = Path(str(ns))
                if nd.is_dir():
                    for ext in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
                        self.noise_files.extend(str(p) for p in sorted(nd.rglob(ext)))
                elif nd.is_file():
                    self.noise_files.extend(
                        line.strip() for line in nd.read_text(encoding="utf-8").splitlines() if line.strip()
                    )

        logger.info(
            "Loaded DynamicCocktailTSASRDataset: %d items, %d speakers across %d source(s) "
            "(mode=%s, single=%.2f, multi=%.2f, neg=%.2f, SIR=[%.1f, %.1f]dB, noises=%d).",
            len(self.items),
            len(self.all_speakers),
            len(self.backends),
            self.concat_mode,
            self.single_prob,
            self.multi_prob,
            self.neg_prob,
            self.sir_min_db,
            self.sir_max_db,
            len(self.noise_files),
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def get_durations(self) -> List[float]:
        return list(self._durations)

    def _sample_other_speakers(
        self,
        exclude_spk: str,
        source_idx: int,
        count: int,
        rng: random.Random,
    ) -> List[str]:
        # Prefer interfering speakers from the same corpus (same language & acoustic channel)
        pool = [s for s in self.source_to_spks.get(source_idx, []) if s != exclude_spk]
        if len(pool) < count:
            pool = [s for s in self.all_speakers if s != exclude_spk]
        return rng.sample(pool, min(count, len(pool)))

    def _load_entry_wav(self, entry: _SourceEntry) -> Tuple[torch.Tensor, float]:
        return self.backends[entry.source_idx].load_waveform(entry.row_idx, self.processor)

    @staticmethod
    def _compute_sample_max_mix_samples(
        base_wav: torch.Tensor,
        sr: int,
        max_mix_sec: float,
    ) -> int:
        """Bound interferer canvas expansion relative to base speech so short-bucket batches cannot spike VRAM."""
        base_dur_sec = float(base_wav.numel()) / float(sr)
        sample_max_mix_sec = min(max_mix_sec, max(base_dur_sec * 1.5, base_dur_sec + 4.0))
        return max(int(base_wav.numel()), int(round(sample_max_mix_sec * sr)))

    def _load_target_with_optional_concat(
        self,
        target_entry: _SourceEntry,
        same_spk_pool: Sequence[_SourceEntry],
        ref_entry: _SourceEntry,
        rng: random.Random,
    ) -> Tuple[torch.Tensor, str]:
        """Optionally splice 2-3 short same-speaker utterances (with brief pauses) to break short-ZH / long-EN bias."""
        wav, dur = self._load_entry_wav(target_entry)
        text = target_entry.text

        if (
            self.concat_short_utts_prob <= 0.0
            or dur >= self.short_utt_threshold_sec
            or rng.random() >= self.concat_short_utts_prob
        ):
            return wav, text

        candidates = [
            e
            for e in same_spk_pool
            if e.row_idx != ref_entry.row_idx and e.row_idx != target_entry.row_idx
        ]
        if not candidates:
            return wav, text

        sr = self.processor.sample_rate
        max_target_sec = max(self.short_utt_threshold_sec, self.max_total_duration - self.ref_max_sec - 2.0)
        n_extra = rng.randint(1, min(self.concat_short_utts_max_chunks - 1, len(candidates)))
        extras = rng.sample(candidates, n_extra)

        wav_parts = [wav]
        text_parts = [text]
        total_dur = dur
        for ex in extras:
            ex_wav, ex_dur = self._load_entry_wav(ex)
            pause_sec = rng.uniform(0.15, 0.40)
            if total_dur + pause_sec + ex_dur > max_target_sec:
                break
            wav_parts.append(torch.zeros(int(round(pause_sec * sr)), dtype=wav.dtype))
            wav_parts.append(ex_wav)
            text_parts.append(ex.text)
            total_dur += pause_sec + ex_dur

        sep = "" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else " "
        return torch.cat(wav_parts, dim=0).contiguous(), sep.join(text_parts)

    def __getitem__(self, index: int) -> AudioSample:
        rng = random.Random(self.seed + self._epoch * 1_000_003 + index)
        target_entry = self.items[index]
        target_spk = target_entry.speaker_id
        same_spk_pool = [e for e in self.spk_to_entries[target_spk] if e.row_idx != target_entry.row_idx]
        ref_entry = rng.choice(same_spk_pool) if same_spk_pool else target_entry

        u = rng.random()
        if u < self.single_prob:
            sample_type = "single"
        elif u < self.single_prob + self.multi_prob:
            sample_type = "multi"
        else:
            sample_type = "negative"

        # Optional background noise waveform
        noise_wav_np: Optional[np.ndarray] = None
        noise_snr: Optional[float] = None
        if self.noise_files and self.noise_prob > 0 and rng.random() < self.noise_prob:
            nw, _ = self.processor.load_audio(rng.choice(self.noise_files))
            noise_wav_np = nw.numpy()
            noise_snr = rng.uniform(self.noise_snr_min_db, self.noise_snr_max_db)

        # Compute mix cap upfront so target speech inserted into a longer interferer is never clipped off the right edge
        sr = self.processor.sample_rate
        max_mix_sec = max(
            1.0,
            self.max_total_duration - self.ref_max_sec - (self.silence_sec if self.concat_mode == "concat" else 0.0),
        )
        max_mix_samples = int(round(max_mix_sec * sr))

        if sample_type == "negative":
            # Target speaker is ABSENT: reference comes from a different speaker not in the mixture
            other_spks = self._sample_other_speakers(target_spk, target_entry.source_idx, 2, rng)
            neg_ref_spk = other_spks[0]
            ref_entry = rng.choice(self.spk_to_entries[neg_ref_spk])
            mix_wav, _ = self._load_entry_wav(target_entry)

            # 50% of negative samples are also 2-speaker mixtures of non-target speakers
            if len(other_spks) >= 2 and rng.random() < 0.5:
                interf_entry = rng.choice(self.spk_to_entries[other_spks[1]])
                interf_wav, _ = self._load_entry_wav(interf_entry)
                sir_db = rng.uniform(self.sir_min_db, self.sir_max_db)
                neg_max_mix_samples = self._compute_sample_max_mix_samples(mix_wav, sr, max_mix_sec)
                mixed_np = mix_waveforms_at_sir(
                    mix_wav.numpy(),
                    [interf_wav.numpy()],
                    sir_db=sir_db,
                    rng=rng,
                    noise_wav=noise_wav_np,
                    noise_snr_db=noise_snr,
                    max_length=neg_max_mix_samples,
                )
                mix_wav = torch.from_numpy(mixed_np)
            elif noise_wav_np is not None:
                mixed_np = mix_waveforms_at_sir(
                    mix_wav.numpy(),
                    [],
                    sir_db=0.0,
                    rng=rng,
                    noise_wav=noise_wav_np,
                    noise_snr_db=noise_snr,
                    max_length=max_mix_samples,
                )
                mix_wav = torch.from_numpy(mixed_np)
            target_text = ""
            meta_sir: Optional[float] = None
            n_interf = 1
        elif sample_type == "multi":
            n_interf = 1 if rng.random() < self.two_spk_ratio else 2
            interf_spks = self._sample_other_speakers(target_spk, target_entry.source_idx, n_interf, rng)
            target_wav, target_text = self._load_target_with_optional_concat(
                target_entry, same_spk_pool, ref_entry, rng
            )
            interf_wavs = [self._load_entry_wav(rng.choice(self.spk_to_entries[s]))[0].numpy() for s in interf_spks]
            sir_db = rng.uniform(self.sir_min_db, self.sir_max_db)
            # Allow longer interferers (leading/trailing bystander speech) while bounding expansion
            # relative to target_wav so short-bucket batches cannot explode past GPU VRAM limits.
            sample_max_mix_samples = self._compute_sample_max_mix_samples(target_wav, sr, max_mix_sec)
            mixed_np = mix_waveforms_at_sir(
                target_wav.numpy(),
                interf_wavs,
                sir_db=sir_db,
                rng=rng,
                noise_wav=noise_wav_np,
                noise_snr_db=noise_snr,
                max_length=sample_max_mix_samples,
            )
            mix_wav = torch.from_numpy(mixed_np)
            meta_sir = round(sir_db, 2)
        else:
            # Single-speaker positive pair
            mix_wav, target_text = self._load_target_with_optional_concat(
                target_entry, same_spk_pool, ref_entry, rng
            )
            if noise_wav_np is not None:
                mixed_np = mix_waveforms_at_sir(
                    mix_wav.numpy(),
                    [],
                    sir_db=0.0,
                    rng=rng,
                    noise_wav=noise_wav_np,
                    noise_snr_db=noise_snr,
                    max_length=max_mix_samples,
                )
                mix_wav = torch.from_numpy(mixed_np)
            meta_sir = None
            n_interf = 0

        ref_wav, _ = self._load_entry_wav(ref_entry)

        # Enforce max_total_duration so combined audio never overflows Whisper's 30s positional embeddings
        if mix_wav.numel() > max_mix_samples:
            mix_wav = mix_wav[:max_mix_samples]

        audio_segment_ids: Optional[torch.Tensor] = None
        if self.concat_mode == "segment":
            ref_seg, ref_used_sec = crop_reference_waveform(
                ref_wav,
                sample_rate=sr,
                ref_min_sec=self.ref_min_sec,
                ref_max_sec=self.ref_max_sec,
                is_training=self.is_training,
                rng=rng,
            )
            ref_feats = self.processor.extract_features(ref_seg, is_training=False)
            mix_feats = self.processor.extract_features(mix_wav, is_training=self.is_training)
            feats, audio_segment_ids = concat_features_with_segment_ids(
                ref_feats, mix_feats, max_total_frames=self.max_total_frames
            )
            duration = ref_used_sec + float(mix_wav.numel()) / float(sr)
        else:
            combined_wav, ref_used_sec = concat_reference_and_mixture(
                ref_wav,
                mix_wav,
                sample_rate=sr,
                silence_sec=self.silence_sec,
                ref_min_sec=self.ref_min_sec,
                ref_max_sec=self.ref_max_sec,
                is_training=self.is_training,
                rng=rng,
            )
            feats = self.processor.extract_features(combined_wav, is_training=self.is_training)
            duration = float(combined_wav.numel()) / float(sr)

        return AudioSample(
            id=f"{target_entry.utt_id}_{sample_type}_{self._epoch}_{index}",
            audio_features=feats,
            duration=duration,
            prompt=self.default_prompt,
            target=target_text,
            system_prompt=self.default_system_prompt,
            audio_path=None,
            include_audio=True,
            audio_segment_ids=audio_segment_ids,
            metadata={
                "sample_type": sample_type,
                "is_negative": sample_type == "negative",
                "num_interferers": n_interf,
                "snr_db": meta_sir,
                "ref_used_sec": round(ref_used_sec, 3),
                "speaker_id": target_spk,
            },
        )
