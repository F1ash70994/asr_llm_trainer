"""Shared acoustic mixing (exact RMS SIR/SNR) and speaker-ID inference utilities for TS-ASR."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np


def waveform_rms(wav: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a 1D waveform."""
    return float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)) + 1e-12))


def mix_waveforms_at_sir(
    target_wav: np.ndarray,
    interferer_wavs: Sequence[np.ndarray],
    sir_db: float,
    *,
    rng: random.Random,
    random_offset: bool = True,
    noise_wav: Optional[np.ndarray] = None,
    noise_snr_db: Optional[float] = None,
) -> np.ndarray:
    """Mix target waveform with 1..K interferers at exact RMS ``sir_db`` plus optional background noise.

    ``sir_db = 20 * log10(rms(target) / rms(sum_interferers))``.
    Negative ``sir_db`` (e.g. -5 or -10 dB) means the interfering speakers are louder than the target.
    """
    t_len = len(target_wav)
    mixed = target_wav.astype(np.float64)
    t_rms = waveform_rms(mixed)

    if interferer_wavs and t_rms > 1e-6:
        interf_sum = np.zeros(t_len, dtype=np.float64)
        for iw in interferer_wavs:
            if len(iw) == 0:
                continue
            buf = np.zeros(t_len, dtype=np.float64)
            if len(iw) >= t_len:
                start = rng.randint(0, len(iw) - t_len) if (random_offset and len(iw) > t_len) else 0
                buf[:] = iw[start : start + t_len]
            else:
                max_off = t_len - len(iw)
                offset = rng.randint(0, max_off) if (random_offset and max_off > 0) else 0
                buf[offset : offset + len(iw)] = iw
            iw_rms = waveform_rms(buf)
            if iw_rms > 1e-6:
                buf = buf / iw_rms
            interf_sum += buf

        i_rms = waveform_rms(interf_sum)
        if i_rms > 1e-6:
            desired_i_rms = t_rms / (10.0 ** (sir_db / 20.0))
            mixed = mixed + interf_sum * (desired_i_rms / i_rms)

    if noise_wav is not None and len(noise_wav) > 0 and noise_snr_db is not None and t_rms > 1e-6:
        if len(noise_wav) >= t_len:
            start = rng.randint(0, len(noise_wav) - t_len) if (random_offset and len(noise_wav) > t_len) else 0
            n_seg = noise_wav[start : start + t_len].astype(np.float64)
        else:
            reps = (t_len + len(noise_wav) - 1) // len(noise_wav)
            n_seg = np.tile(noise_wav, reps)[:t_len].astype(np.float64)
        n_rms = waveform_rms(n_seg)
        if n_rms > 1e-6:
            desired_n_rms = t_rms / (10.0 ** (noise_snr_db / 20.0))
            mixed = mixed + n_seg * (desired_n_rms / n_rms)

    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def infer_speaker_id(
    *,
    explicit_spk: Optional[Any] = None,
    row: Optional[Mapping[str, Any]] = None,
    utt_id: str = "",
    audio_path: str = "",
) -> str:
    """Resolve canonical speaker ID across AISHELL, MagicData, LibriSpeech, and generic corpora."""
    if explicit_spk is not None and str(explicit_spk).strip():
        return str(explicit_spk).strip()

    if row is not None:
        for key in ("speaker_id", "SpeakerID", "speaker", "spk_id", "spk"):
            val = row.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()

    stem = Path(audio_path).stem if audio_path else Path(utt_id).stem

    # AISHELL-1/2 convention: BAC009S0764W0121 -> S0764
    if stem.startswith("BAC") and "S" in stem and "W" in stem:
        s_idx = stem.find("S")
        w_idx = stem.find("W", s_idx)
        if w_idx > s_idx:
            return stem[s_idx:w_idx]

    # MagicData convention: 14_3555_20170812182124 -> 14_3555 (two numeric prefix parts)
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}_{parts[1]}"

    # LibriSpeech convention: 1089-134686-0000 -> 1089
    if "-" in stem:
        return stem.split("-", 1)[0]

    if len(parts) >= 2:
        return parts[0]

    return Path(audio_path).parent.name if audio_path else "spk_unknown"
