"""Audio feature extraction (Fbank, Whisper Log-Mel, raw waveform), resampling, and SpecAugment.

Supports heterogeneous audio sources without unnecessary disk I/O:
    - File paths (``str`` / ``Path``)
    - Raw encoded bytes (``bytes`` / ``bytearray`` / ``io.BytesIO``)
    - In-memory waveforms: ``(array_or_tensor, sample_rate)`` tuples or HuggingFace Audio dicts
      (``{"array": np.ndarray, "sampling_rate": int}`` or ``{"bytes": ..., "path": ...}``).
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None  # type: ignore[assignment]

try:
    import torchaudio
except ImportError:  # pragma: no cover
    torchaudio = None  # type: ignore[assignment]

AudioSource = Union[
    str,
    Path,
    bytes,
    bytearray,
    io.BytesIO,
    Mapping[str, Any],
    Tuple[Union[np.ndarray, torch.Tensor], int],
    np.ndarray,
    torch.Tensor,
]


def _hz_to_mel_htk(freq: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + freq / 700.0)


def _mel_to_hz_htk(mels: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    mels = (freq - f_min) / f_sp
    log_mask = freq >= min_log_hz
    mels = np.where(log_mask, min_log_mel + np.log(np.maximum(freq, 1e-10) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    freqs = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    *,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
    slaney: bool = False,
) -> torch.Tensor:
    """Create a Mel filterbank matrix of shape ``[n_fft // 2 + 1, n_mels]``."""
    f_max_val = float(sample_rate / 2.0 if f_max is None else f_max)
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)

    if slaney:
        m_min = _hz_to_mel_slaney(np.array([f_min]))[0]
        m_max = _hz_to_mel_slaney(np.array([f_max_val]))[0]
        m_pts = np.linspace(m_min, m_max, n_mels + 2)
        f_pts = _mel_to_hz_slaney(m_pts)
    else:
        m_min = _hz_to_mel_htk(np.array([f_min]))[0]
        m_max = _hz_to_mel_htk(np.array([f_max_val]))[0]
        m_pts = np.linspace(m_min, m_max, n_mels + 2)
        f_pts = _mel_to_hz_htk(m_pts)

    f_diff = np.diff(f_pts)
    slopes = np.expand_dims(f_pts, 0) - np.expand_dims(all_freqs, 1)  # [n_freqs, n_mels + 2]
    down_slopes = (-slopes[:, :-2]) / np.maximum(f_diff[:-1], 1e-10)
    up_slopes = slopes[:, 2:] / np.maximum(f_diff[1:], 1e-10)
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    if slaney:
        enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-10)
        fb *= enorm[np.newaxis, :]

    return torch.from_numpy(fb.astype(np.float32))


class SpecAugment(nn.Module):
    """Frequency and time masking for Mel/Fbank spectrograms ``[T, D]`` or ``[B, T, D]``."""

    def __init__(
        self,
        num_freq_masks: int = 2,
        freq_mask_width: int = 27,
        num_time_masks: int = 2,
        time_mask_width: int = 40,
        max_time_mask_ratio: float = 0.05,
        mask_value: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_freq_masks = int(num_freq_masks)
        self.freq_mask_width = int(freq_mask_width)
        self.num_time_masks = int(num_time_masks)
        self.time_mask_width = int(time_mask_width)
        self.max_time_mask_ratio = float(max_time_mask_ratio)
        self.mask_value = float(mask_value)

    def _mask_2d(self, spec: torch.Tensor) -> torch.Tensor:
        t_len, f_dim = spec.shape
        out = spec.clone()

        max_f = min(self.freq_mask_width, f_dim)
        if max_f > 0 and self.num_freq_masks > 0:
            for _ in range(self.num_freq_masks):
                width = int(torch.randint(0, max_f + 1, (1,)).item())
                if width > 0 and width < f_dim:
                    start = int(torch.randint(0, f_dim - width + 1, (1,)).item())
                    out[:, start : start + width] = self.mask_value

        ratio_cap = max(1, int(t_len * self.max_time_mask_ratio)) if t_len > 1 else 0
        max_t = min(self.time_mask_width, ratio_cap, t_len)
        if max_t > 0 and self.num_time_masks > 0:
            for _ in range(self.num_time_masks):
                width = int(torch.randint(0, max_t + 1, (1,)).item())
                if width > 0 and width < t_len:
                    start = int(torch.randint(0, t_len - width + 1, (1,)).item())
                    out[start : start + width, :] = self.mask_value

        return out

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if spec.dim() == 2:
            return self._mask_2d(spec)
        if spec.dim() == 3:
            return torch.stack([self._mask_2d(s) for s in spec], dim=0)
        raise ValueError(f"SpecAugment expects 2D [T, D] or 3D [B, T, D] tensor, got shape {spec.shape}")


class AudioProcessor:
    """Unified audio loading, resampling, feature extraction, and optional SpecAugment.

    Output contract:
        - ``fbank`` / ``mel`` / ``whisper_mel``: FloatTensor of shape ``[T_frames, n_mels]`` (~100Hz)
        - ``waveform``: FloatTensor of shape ``[T_samples]`` (16kHz mono)
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        feature_type: str = "fbank",
        n_mels: int = 80,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        cmvn: bool = False,
        normalize_waveform: bool = False,
        max_duration: Optional[float] = None,
        spec_augment_cfg: Optional[Dict[str, object]] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.feature_type = feature_type.lower()
        self.n_mels = int(n_mels)
        self.frame_length_ms = float(frame_length_ms)
        self.frame_shift_ms = float(frame_shift_ms)
        self.cmvn = bool(cmvn)
        self.normalize_waveform = bool(normalize_waveform)
        self.max_duration = float(max_duration) if max_duration is not None else None

        if self.feature_type not in {"fbank", "mel", "whisper_mel", "waveform"}:
            raise ValueError(
                f"Unsupported feature_type '{feature_type}'. "
                "Expected 'fbank', 'mel', 'whisper_mel', or 'waveform'."
            )

        self._resamplers: Dict[int, object] = {}

        self._win_length = int(round(self.sample_rate * self.frame_length_ms / 1000.0))
        self._hop_length = int(round(self.sample_rate * self.frame_shift_ms / 1000.0))
        self._n_fft_fbank = 1 << math.ceil(math.log2(max(self._win_length, 1)))
        self._fbank_mel_fb = build_mel_filterbank(
            self.sample_rate, self._n_fft_fbank, self.n_mels, f_min=20.0, slaney=False
        )
        self._whisper_mel_fb = build_mel_filterbank(
            self.sample_rate, 400, self.n_mels, f_min=0.0, slaney=True
        )

        self.spec_augment: Optional[SpecAugment] = None
        if spec_augment_cfg and bool(spec_augment_cfg.get("enabled", False)):
            self.spec_augment = SpecAugment(
                num_freq_masks=int(spec_augment_cfg.get("num_freq_masks", 2)),
                freq_mask_width=int(spec_augment_cfg.get("freq_mask_width", 27)),
                num_time_masks=int(spec_augment_cfg.get("num_time_masks", 2)),
                time_mask_width=int(spec_augment_cfg.get("time_mask_width", 40)),
                max_time_mask_ratio=float(spec_augment_cfg.get("max_time_mask_ratio", 0.05)),
            )

    @classmethod
    def from_config(cls, audio_cfg: Mapping[str, Any]) -> "AudioProcessor":
        return cls(
            sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            feature_type=str(audio_cfg.get("feature_type", "fbank")),
            n_mels=int(audio_cfg.get("n_mels", 80)),
            frame_length_ms=float(audio_cfg.get("frame_length_ms", 25.0)),
            frame_shift_ms=float(audio_cfg.get("frame_shift_ms", 10.0)),
            cmvn=bool(audio_cfg.get("cmvn", False)),
            normalize_waveform=bool(audio_cfg.get("normalize_waveform", False)),
            max_duration=audio_cfg.get("max_duration"),
            spec_augment_cfg=audio_cfg.get("spec_augment"),
        )

    def _resample(self, waveform: torch.Tensor, orig_sr: int) -> torch.Tensor:
        if orig_sr == self.sample_rate:
            return waveform
        if torchaudio is not None:
            if orig_sr not in self._resamplers:
                self._resamplers[orig_sr] = torchaudio.transforms.Resample(
                    orig_freq=orig_sr, new_freq=self.sample_rate
                )
            resampler = self._resamplers[orig_sr]
            return resampler(waveform)  # type: ignore[operator]

        from scipy.signal import resample_poly

        gcd = math.gcd(orig_sr, self.sample_rate)
        up = self.sample_rate // gcd
        down = orig_sr // gcd
        resampled = resample_poly(waveform.numpy(), up, down).astype(np.float32)
        return torch.from_numpy(resampled)

    @staticmethod
    def _to_mono_float_tensor(array_or_tensor: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(array_or_tensor, torch.Tensor):
            wav = array_or_tensor.detach().cpu().float()
        else:
            wav = torch.from_numpy(np.ascontiguousarray(array_or_tensor, dtype=np.float32))
        if wav.dim() == 2:
            # Handle both [C, T] and [T, C] by averaging along the smaller channel axis
            channel_dim = 0 if wav.shape[0] <= wav.shape[1] else 1
            wav = wav.mean(dim=channel_dim)
        elif wav.dim() > 2:
            wav = wav.reshape(-1)
        return wav.contiguous()

    def _decode_encoded_source(
        self,
        source: Union[str, Path, bytes, bytearray, io.BytesIO],
        *,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        channel: Optional[int] = None,
    ) -> Tuple[torch.Tensor, int]:
        waveform: Optional[torch.Tensor] = None
        orig_sr: Optional[int] = None

        if sf is not None:
            try:
                src_obj = (
                    io.BytesIO(source)
                    if isinstance(source, (bytes, bytearray))
                    else source
                )
                if start_sec is not None or end_sec is not None:
                    with sf.SoundFile(src_obj) as f:
                        sr = int(f.samplerate)
                        total_frames = len(f)
                        s_frame = max(0, min(total_frames, int(round((start_sec or 0.0) * sr))))
                        e_frame = (
                            max(s_frame, min(total_frames, int(round(end_sec * sr))))
                            if end_sec is not None
                            else total_frames
                        )
                        n_frames = max(1, e_frame - s_frame)
                        f.seek(s_frame)
                        data = f.read(frames=n_frames, dtype="float32", always_2d=True)
                else:
                    data, sr = sf.read(src_obj, dtype="float32", always_2d=True)

                if channel is not None and data.shape[1] > 0:
                    ch_idx = max(0, min(data.shape[1] - 1, int(channel)))
                    mono = data[:, ch_idx]
                else:
                    mono = data.mean(axis=1)
                waveform = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
                orig_sr = int(sr)
            except Exception:
                waveform = None

        if waveform is None:
            if torchaudio is None:
                raise RuntimeError(
                    "Unable to decode audio: neither soundfile nor torchaudio succeeded."
                )
            src_obj = (
                io.BytesIO(source)
                if isinstance(source, (bytes, bytearray))
                else str(source)
            )
            wav_2d, sr = torchaudio.load(src_obj)
            orig_sr = int(sr)
            if start_sec is not None or end_sec is not None:
                total_frames = wav_2d.shape[-1]
                s_frame = max(0, min(total_frames, int(round((start_sec or 0.0) * orig_sr))))
                e_frame = (
                    max(s_frame, min(total_frames, int(round(end_sec * orig_sr))))
                    if end_sec is not None
                    else total_frames
                )
                wav_2d = wav_2d[:, s_frame:max(s_frame + 1, e_frame)]
            if channel is not None and wav_2d.shape[0] > 0:
                ch_idx = max(0, min(wav_2d.shape[0] - 1, int(channel)))
                waveform = wav_2d[ch_idx].float()
            else:
                waveform = wav_2d.float().mean(dim=0)

        assert orig_sr is not None
        return waveform, orig_sr

    def load_audio(
        self,
        source: AudioSource,
        *,
        sample_rate: Optional[int] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        channel: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Load mono float32 waveform resampled to ``self.sample_rate`` and its duration in seconds."""
        waveform: torch.Tensor
        orig_sr: int

        if isinstance(source, tuple) and len(source) == 2 and isinstance(source[1], (int, float)):
            waveform = self._to_mono_float_tensor(source[0])
            orig_sr = int(source[1])
        elif isinstance(source, (np.ndarray, torch.Tensor)):
            waveform = self._to_mono_float_tensor(source)
            orig_sr = int(sample_rate or self.sample_rate)
        elif isinstance(source, Mapping):
            # Zero-unpack WebDataset tar byte-offset slice: {"tar_path": ..., "tar_offset": ..., "tar_size": ...}
            if (
                source.get("tar_path") is not None
                and source.get("tar_offset") is not None
                and source.get("tar_size") is not None
            ):
                with open(str(source["tar_path"]), "rb") as tf:
                    tf.seek(int(source["tar_offset"]))
                    raw_bytes = tf.read(int(source["tar_size"]))
                waveform, orig_sr = self._decode_encoded_source(
                    raw_bytes, start_sec=start_sec, end_sec=end_sec, channel=channel
                )
            # HuggingFace datasets Audio feature dict: {"array": ..., "sampling_rate": ...}
            # or non-decoded Audio(decode=False): {"bytes": ..., "path": ...}
            elif source.get("array") is not None:
                waveform = self._to_mono_float_tensor(source["array"])
                orig_sr = int(source.get("sampling_rate", sample_rate or self.sample_rate))
            elif source.get("bytes") is not None:
                waveform, orig_sr = self._decode_encoded_source(
                    source["bytes"], start_sec=start_sec, end_sec=end_sec, channel=channel
                )
            elif source.get("path") is not None:
                waveform, orig_sr = self._decode_encoded_source(
                    source["path"], start_sec=start_sec, end_sec=end_sec, channel=channel
                )
            else:
                raise ValueError(
                    f"Unsupported audio mapping keys: {list(source.keys())}. "
                    "Expected 'array', 'bytes', 'path', or ('tar_path', 'tar_offset', 'tar_size')."
                )
        elif isinstance(source, (str, Path, bytes, bytearray, io.BytesIO)):
            waveform, orig_sr = self._decode_encoded_source(
                source, start_sec=start_sec, end_sec=end_sec, channel=channel
            )
        else:
            raise TypeError(f"Unsupported audio source type: {type(source).__name__}")

        waveform = self._resample(waveform, orig_sr)

        if self.max_duration is not None and self.max_duration > 0:
            max_samples = int(round(self.max_duration * self.sample_rate))
            if waveform.numel() > max_samples:
                waveform = waveform[:max_samples]

        duration = waveform.numel() / float(self.sample_rate)
        return waveform, duration

    def _extract_fbank(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.numel() < self._win_length:
            waveform = torch.nn.functional.pad(waveform, (0, self._win_length - waveform.numel()))

        if torchaudio is not None:
            wav_scaled = waveform.unsqueeze(0) * 32768.0
            feats = torchaudio.compliance.kaldi.fbank(
                wav_scaled,
                num_mel_bins=self.n_mels,
                frame_length=self.frame_length_ms,
                frame_shift=self.frame_shift_ms,
                dither=0.0,
                energy_floor=1.0,
                sample_frequency=float(self.sample_rate),
            )
            return feats.to(torch.float32)

        window = torch.hann_window(self._win_length, dtype=torch.float32)
        stft = torch.stft(
            waveform,
            n_fft=self._n_fft_fbank,
            hop_length=self._hop_length,
            win_length=self._win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().pow(2.0).transpose(0, 1)
        mel_spec = torch.matmul(power, self._fbank_mel_fb)
        return torch.log(mel_spec.clamp(min=1e-10))

    def _extract_whisper_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Whisper-compatible Log-Mel extraction returning ``[T_frames, n_mels]``."""
        n_fft = 400
        hop_length = 160
        if waveform.numel() < n_fft:
            waveform = torch.nn.functional.pad(waveform, (0, n_fft - waveform.numel()))
        window = torch.hann_window(n_fft, dtype=torch.float32)
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            center=True,
            return_complex=True,
        )
        magnitudes = stft[:, :-1].abs().pow(2.0).transpose(0, 1)
        mel_spec = torch.matmul(magnitudes, self._whisper_mel_fb)
        log_spec = torch.log10(mel_spec.clamp(min=1e-10))
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec

    def extract_features(
        self,
        waveform: torch.Tensor,
        *,
        is_training: bool = False,
    ) -> torch.Tensor:
        """Transform 1D waveform ``[T_wav]`` into encoder-ready tensor."""
        if waveform.dim() == 2:
            waveform = waveform.mean(dim=0)
        waveform = waveform.to(torch.float32)

        if self.feature_type == "waveform":
            if self.normalize_waveform and waveform.numel() > 1:
                mean = waveform.mean()
                std = waveform.std().clamp(min=1e-5)
                waveform = (waveform - mean) / std
            return waveform

        if self.feature_type == "whisper_mel":
            feats = self._extract_whisper_mel(waveform)
        else:
            feats = self._extract_fbank(waveform)

        if self.cmvn and feats.shape[0] > 1:
            mean = feats.mean(dim=0, keepdim=True)
            std = feats.std(dim=0, keepdim=True).clamp(min=1e-5)
            feats = (feats - mean) / std

        if is_training and self.spec_augment is not None:
            feats = self.spec_augment(feats)

        return feats

    def process(
        self,
        source: AudioSource,
        *,
        sample_rate: Optional[int] = None,
        is_training: bool = False,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        channel: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Load audio from path, bytes, HF audio dict, or memory waveform and return ``(features, duration_sec)``."""
        waveform, duration = self.load_audio(
            source,
            sample_rate=sample_rate,
            start_sec=start_sec,
            end_sec=end_sec,
            channel=channel,
        )
        features = self.extract_features(waveform, is_training=is_training)
        return features, duration
