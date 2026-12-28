#!/usr/bin/env python3
r"""Lightweight Web UI to browse multiple eval output directories, search by ID, and play audio.

Supports:
  - Scanning a parent outputs directory (``--outputs_dir outputs/``) with a dropdown switcher + live refresh
  - Single-file mode (``--eval_results outputs/run/eval_results.jsonl``) for backwards compatibility
  - Multiple simultaneous audio backends (e.g., AISHELL-1 ZH + LibriSpeech EN in the same session)
  - Direct raw-bytes reading from HuggingFace Parquet/Arrow datasets (zero disk extraction & no torchcodec)
  - Local audio files (JSONL / Kaldi / CSV paths) and HTTP Range scrubbing in browser

Examples:
    # 1. Browse ALL eval runs under outputs/ (with both Chinese & English audio datasets loaded)
    python scripts/listen_demo.py \
      --outputs_dir outputs/ \
      --eval_data /mnt/yanshuchang/lizhou/data/AISHELL-1 /mnt/yanshuchang/lizhou/data/librispeech_asr:clean:test \
      --port 7860

    # 2. Browse ALL eval runs under outputs/ using eval YAML configs
    python scripts/listen_demo.py \
      --outputs_dir outputs/ \
      --data_cfg configs/eval/zh_aishell.yaml \
      --override data.eval.path=/mnt/yanshuchang/lizhou/data/AISHELL-1 \
      --port 7860

    # 3. Single eval_results.jsonl mode (still supported)
    python scripts/listen_demo.py \
      --eval_results outputs/canary_ft_zh_v3/eval_results.jsonl \
      --eval_data /mnt/yanshuchang/lizhou/data/AISHELL-1 \
      --port 7860
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import mimetypes
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.core.paths import get_data_root


_PREVIEW_CACHE_LOCK = threading.Lock()
_PREVIEW_CACHE: "OrderedDict[Tuple[str, int], Tuple[bytes, str, Optional[str], Optional[float]]]" = OrderedDict()
_PREVIEW_CACHE_MAX = 128

# Disk-backed HTTP 206 streaming thresholds for large long-form audio files
_STREAM_FILE_THRESHOLD_BYTES = 4 * 1024 * 1024  # > 4 MB streams directly from disk
_STREAM_TRANSCODE_DIR = Path(tempfile.gettempdir()) / "listen_demo_stream_cache"
_STREAM_TRANSCODE_MAX_FILES = 30
_STREAM_TRANSCODE_LOCKS_GUARD = threading.Lock()
_STREAM_TRANSCODE_LOCKS: Dict[str, threading.Lock] = {}
_FFMPEG_BIN: Optional[str] = shutil.which("ffmpeg")


def _get_or_transcode_stream_mp3(
    file_path: Path,
    file_size: int,
    mime: str,
) -> Tuple[Path, int, str]:
    """Transcode large uncompressed/lossless long audio (WAV/FLAC) to 16kHz mono 64kbps MP3
    for smooth, stutter-free HTTP 206 streaming over SSH tunnels (4x-48x lower bitrate).

    Cached on disk under /tmp/listen_demo_stream_cache with per-file locking and LRU eviction.
    Falls back seamlessly to the original file if ffmpeg is unavailable or transcoding fails.
    """
    if not _FFMPEG_BIN or mime not in {"audio/wav", "audio/x-wav", "audio/flac"} or file_size <= 1024 * 1024:
        return file_path, file_size, mime

    try:
        st = file_path.stat()
        key_raw = f"{file_path.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")
        cache_key = hashlib.sha1(key_raw).hexdigest()
        _STREAM_TRANSCODE_DIR.mkdir(parents=True, exist_ok=True)
        out_path = _STREAM_TRANSCODE_DIR / f"{cache_key}.mp3"

        if out_path.is_file() and out_path.stat().st_size > 0:
            try:
                os.utime(out_path, None)  # refresh LRU mtime
            except OSError:
                pass
            return out_path, out_path.stat().st_size, "audio/mpeg"

        with _STREAM_TRANSCODE_LOCKS_GUARD:
            file_lock = _STREAM_TRANSCODE_LOCKS.setdefault(cache_key, threading.Lock())

        with file_lock:
            if out_path.is_file() and out_path.stat().st_size > 0:
                return out_path, out_path.stat().st_size, "audio/mpeg"

            tmp_path = _STREAM_TRANSCODE_DIR / f".{cache_key}.{os.getpid()}.tmp.mp3"
            cmd = [
                _FFMPEG_BIN,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(file_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                "-f",
                "mp3",
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                os.replace(tmp_path, out_path)
                # Best-effort LRU cleanup
                try:
                    cached_files = sorted(
                        (p for p in _STREAM_TRANSCODE_DIR.glob("*.mp3") if not p.name.startswith(".")),
                        key=lambda p: p.stat().st_mtime,
                    )
                    while len(cached_files) > _STREAM_TRANSCODE_MAX_FILES:
                        old = cached_files.pop(0)
                        if old != out_path:
                            old.unlink(missing_ok=True)
                except OSError:
                    pass
                return out_path, out_path.stat().st_size, "audio/mpeg"
            else:
                tmp_path.unlink(missing_ok=True)
    except Exception:
        pass

    return file_path, file_size, mime


# Fast header-only audio duration probing (WAV / FLAC / OGG Vorbis & Opus) + persistent disk stats cache
_STATS_DISK_CACHE_PATH = Path(tempfile.gettempdir()) / "listen_demo_stats_cache.json"
_STATS_DISK_CACHE_LOCK = threading.Lock()


def _load_stats_disk_cache() -> Dict[str, Any]:
    try:
        if _STATS_DISK_CACHE_PATH.is_file():
            data = json.loads(_STATS_DISK_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_stats_disk_cache_entry(cache_key: str, entry: Dict[str, Any]) -> None:
    with _STATS_DISK_CACHE_LOCK:
        try:
            cache = _load_stats_disk_cache()
            cache[cache_key] = entry
            if len(cache) > 512:
                # Keep most recent 512 entries
                for old_k in list(cache.keys())[:-512]:
                    cache.pop(old_k, None)
            tmp = _STATS_DISK_CACHE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, _STATS_DISK_CACHE_PATH)
        except Exception:
            pass


def _probe_duration_from_bytes(data: bytes) -> Optional[float]:
    """Compute exact audio duration (seconds) from encoded bytes using header-only parsing."""
    n = len(data)
    if n < 12:
        return None

    # 1. WAV (RIFF....WAVE): parse fmt + data chunks without decoding
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        pos = 12
        byte_rate = 0
        data_size = 0
        while pos + 8 <= n:
            cid = data[pos : pos + 4]
            csize = struct.unpack_from("<I", data, pos + 4)[0]
            pos += 8
            if cid == b"fmt " and pos + 12 <= n:
                byte_rate = struct.unpack_from("<I", data, pos + 8)[0]
            elif cid == b"data":
                data_size = min(csize, n - pos)
                break
            pos += csize + (csize & 1)
        if byte_rate > 0 and data_size > 0:
            return data_size / float(byte_rate)

    # 2. FLAC (fLaC): STREAMINFO block at fixed offset 8..42 -> sample_rate (20b) + total_samples (36b)
    if data[:4] == b"fLaC" and n >= 26:
        # Block header is 4 bytes (bytes 4..7); STREAMINFO payload starts at byte 8.
        # Within STREAMINFO payload: bytes 10..17 hold sample_rate(20b) | ch(3b) | bps(5b) | total_samples(36b)
        val = int.from_bytes(data[18:26], "big")
        sr = (val >> 44) & 0xFFFFF
        total_samples = val & 0xFFFFFFFFF
        if sr > 0 and total_samples > 0:
            return total_samples / float(sr)

    # 3. OGG (OggS): Vorbis or Opus -> last OggS page granule_position / sample_rate
    if data[:4] == b"OggS" and n >= 44:
        sr = 0
        if b"OpusHead" in data[:128]:
            sr = 48000
        else:
            v_idx = data.find(b"\x01vorbis", 0, min(n, 256))
            if v_idx >= 0 and v_idx + 16 <= n:
                sr = struct.unpack_from("<I", data, v_idx + 12)[0]
        if sr > 0:
            last_ogg = data.rfind(b"OggS", max(0, n - 65536))
            if last_ogg >= 0 and last_ogg + 14 <= n:
                granule = struct.unpack_from("<q", data, last_ogg + 6)[0]
                if granule > 0:
                    return granule / float(sr)

    # 4. Fallback: soundfile.info (header-only via libsndfile)
    try:
        import soundfile as sf

        info = sf.info(io.BytesIO(data))
        if info.samplerate > 0 and info.frames > 0:
            return info.frames / float(info.samplerate)
    except Exception:
        pass
    return None


def _probe_audio_duration_fast(path: Path) -> Optional[float]:
    """Compute exact audio duration (seconds) of a disk file by reading only its header bytes."""
    try:
        file_size = path.stat().st_size
        if file_size < 12:
            return None
        with path.open("rb") as f:
            head = f.read(256)
            # Fast WAV header path (handles large WAV files without reading audio body)
            if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
                pos = 12
                byte_rate = 0
                data_size = 0
                # Scan chunks (read more if extra metadata chunks precede data)
                buf = head
                if b"data" not in buf:
                    f.seek(0)
                    buf = f.read(min(file_size, 65536))
                bn = len(buf)
                while pos + 8 <= bn:
                    cid = buf[pos : pos + 4]
                    csize = struct.unpack_from("<I", buf, pos + 4)[0]
                    pos += 8
                    if cid == b"fmt " and pos + 12 <= bn:
                        byte_rate = struct.unpack_from("<I", buf, pos + 8)[0]
                    elif cid == b"data":
                        data_size = csize if csize > 0 else max(0, file_size - pos)
                        break
                    pos += csize + (csize & 1)
                if byte_rate > 0 and data_size > 0:
                    return data_size / float(byte_rate)
            # Fast FLAC STREAMINFO path
            if head[:4] == b"fLaC" and len(head) >= 26:
                val = int.from_bytes(head[18:26], "big")
                sr = (val >> 44) & 0xFFFFF
                total_samples = val & 0xFFFFFFFFF
                if sr > 0 and total_samples > 0:
                    return total_samples / float(sr)
            # Fast OGG path (read last 64KB tail for granule_position)
            if head[:4] == b"OggS":
                sr = 0
                if b"OpusHead" in head[:128]:
                    sr = 48000
                else:
                    v_idx = head.find(b"\x01vorbis")
                    if v_idx >= 0 and v_idx + 16 <= len(head):
                        sr = struct.unpack_from("<I", head, v_idx + 12)[0]
                if sr > 0:
                    tail_sz = min(file_size, 65536)
                    f.seek(file_size - tail_sz)
                    tail = f.read(tail_sz)
                    last_ogg = tail.rfind(b"OggS")
                    if last_ogg >= 0 and last_ogg + 14 <= len(tail):
                        granule = struct.unpack_from("<q", tail, last_ogg + 6)[0]
                        if granule > 0:
                            return granule / float(sr)
    except Exception:
        pass

    # Fallback: soundfile.info (MP3, etc.)
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.samplerate > 0 and info.frames > 0:
            return info.frames / float(info.samplerate)
    except Exception:
        pass
    return None


def _parse_optional_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        out = float(val)
        return out if out >= 0.0 else None
    except (TypeError, ValueError):
        return None


def _extract_segment_spec(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Detect optional timestamped segment metadata (start/end/channel) on a row.

    Only returns a spec when the row explicitly carries start + end (or start + duration)
    timestamps (e.g. MagicData-RAMC, AISHELL-4, AliMeeting). Datasets without timestamps
    return ``None`` so their behavior and UI stay 100% unchanged.
    """
    start = None
    for k in ("start", "start_time", "offset", "seg_start"):
        if k in row and row[k] not in (None, ""):
            start = _parse_optional_float(row[k])
            if start is not None:
                break
    if start is None:
        return None

    end = None
    for k in ("end", "end_time", "seg_end"):
        if k in row and row[k] not in (None, ""):
            end = _parse_optional_float(row[k])
            if end is not None:
                break
    if end is None:
        dur = _parse_optional_float(row.get("duration"))
        if dur is not None and dur > 0:
            end = start + dur
    if end is None or end <= start:
        return None

    channel: Optional[int] = None
    for k in ("channel", "channel_id", "ch"):
        if k in row and row[k] not in (None, ""):
            try:
                channel = int(row[k])
                break
            except (TypeError, ValueError):
                pass
    return {"start": round(start, 3), "end": round(end, 3), "channel": channel}


def _extract_segment_wav(
    audio_path: Path,
    start: float,
    end: float,
    channel: Optional[int] = None,
) -> Tuple[bytes, str, str]:
    """Seek directly into a long audio file and extract only [start, end] as 16-bit mono WAV."""
    try:
        import soundfile as sf

        with sf.SoundFile(str(audio_path)) as f:
            sr = int(f.samplerate)
            total_frames = len(f)
            start_frame = max(0, min(total_frames, int(round(start * sr))))
            end_frame = max(start_frame, min(total_frames, int(round(end * sr))))
            n_frames = max(1, end_frame - start_frame)
            f.seek(start_frame)
            audio = f.read(frames=n_frames, dtype="float32", always_2d=True)
            ch_idx = 0 if channel is None else max(0, min(audio.shape[1] - 1, int(channel)))
            mono = audio[:, ch_idx]
            buf = io.BytesIO()
            sf.write(buf, mono, sr, format="WAV", subtype="PCM_16")
            fname = f"{audio_path.stem}_{start:.2f}_{end:.2f}.wav"
            return buf.getvalue(), "audio/wav", fname
    except ImportError:
        # Pure-stdlib WAV fallback (also used in minimal test environments without soundfile)
        import wave

        if audio_path.suffix.lower() != ".wav":
            raise ImportError("Segment slicing for non-WAV files requires `soundfile`.")
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            total_frames = wf.getnframes()
            start_frame = max(0, min(total_frames, int(round(start * sr))))
            end_frame = max(start_frame, min(total_frames, int(round(end * sr))))
            n_frames = max(1, end_frame - start_frame)
            wf.setpos(start_frame)
            raw = wf.readframes(n_frames)
            out_ch = n_ch
            if n_ch > 1:
                ch_idx = 0 if channel is None else max(0, min(n_ch - 1, int(channel)))
                frame_bytes = n_ch * sw
                raw = b"".join(
                    raw[i + ch_idx * sw : i + (ch_idx + 1) * sw]
                    for i in range(0, len(raw), frame_bytes)
                )
                out_ch = 1
            buf = io.BytesIO()
            with wave.open(buf, "wb") as out_wf:
                out_wf.setnchannels(out_ch)
                out_wf.setsampwidth(sw)
                out_wf.setframerate(sr)
                out_wf.writeframes(raw)
            fname = f"{audio_path.stem}_{start:.2f}_{end:.2f}.wav"
            return buf.getvalue(), "audio/wav", fname


def _extract_segment_preview_fast(
    audio_path: Path,
    start: float,
    end: float,
    channel: Optional[int] = None,
) -> Tuple[bytes, str, str, Optional[str], Optional[float]]:
    """Ultra-fast single-pass segment extraction for web preview (<200ms on 30-min 8ch FLAC).

    1. Primary path: single-pass `ffmpeg` with input-side `-ss` before `-i` (C-level demuxer seek)
       directly to 16kHz mono 48kbps MP3 (~6 KB/s -> 15s clip is only ~90 KB over SSH).
    2. Fallback path: single-pass `soundfile` seek -> `_encode_mono_preview_and_peaks` (zero WAV round-trip).
    """
    dur = max(0.05, float(end) - float(start))
    dur_rounded = round(dur, 3)

    if _FFMPEG_BIN:
        base_cmd = [
            _FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-ss",
            f"{max(0.0, float(start)):.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(audio_path),
            "-vn",
            "-sn",
            "-dn",
            "-threads",
            "2",
        ]
        out_args = ["-ar", "16000", "-ac", "1", "-b:a", "48k", "-f", "mp3", "pipe:1"]
        attempts: List[List[str]] = []
        if channel is not None and int(channel) >= 0:
            attempts.append(base_cmd + ["-af", f"pan=mono|c0=c{int(channel)}"] + out_args)
        attempts.append(base_cmd + out_args)
        for cmd in attempts:
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout and len(proc.stdout) > 128:
                    fname = f"{audio_path.stem}_{start:.2f}_{end:.2f}.mp3"
                    return proc.stdout, "audio/mpeg", fname, None, dur_rounded
            except Exception:
                continue

    # Fallback: single-pass soundfile seek -> mono float32 -> compact preview + peaks
    try:
        import soundfile as sf

        with sf.SoundFile(str(audio_path)) as f:
            sr = int(f.samplerate)
            total_frames = len(f)
            start_frame = max(0, min(total_frames, int(round(start * sr))))
            end_frame = max(start_frame, min(total_frames, int(round(end * sr))))
            n_frames = max(1, end_frame - start_frame)
            f.seek(start_frame)
            audio = f.read(frames=n_frames, dtype="float32", always_2d=True)
            ch_idx = 0 if channel is None else max(0, min(audio.shape[1] - 1, int(channel)))
            mono = audio[:, ch_idx]
        out_bytes, out_mime, peaks_b64, actual_dur = _encode_mono_preview_and_peaks(
            mono, sr, prefer_compress=True
        )
        ext = ".mp3" if out_mime == "audio/mpeg" else (".flac" if out_mime == "audio/flac" else ".wav")
        fname = f"{audio_path.stem}_{start:.2f}_{end:.2f}{ext}"
        return out_bytes, out_mime, fname, peaks_b64, actual_dur
    except Exception:
        wav_bytes, wav_mime, wav_fname = _extract_segment_wav(audio_path, start, end, channel)
        return wav_bytes, wav_mime, wav_fname, None, dur_rounded


def _transcode_local_preview_fast(
    audio_path: Path,
) -> Optional[Tuple[bytes, str, str, Optional[str], Optional[float]]]:
    """Single-pass ffmpeg transcode of a short local WAV/FLAC to compact 16kHz 48kbps MP3."""
    if not _FFMPEG_BIN:
        return None
    suffix = audio_path.suffix.lower()
    if suffix not in {".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac"}:
        return None
    try:
        fsize = audio_path.stat().st_size
        if fsize <= 96 * 1024 or fsize > _STREAM_FILE_THRESHOLD_BYTES:
            return None
        cmd = [
            _FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(audio_path),
            "-vn",
            "-sn",
            "-dn",
            "-threads",
            "2",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "48k",
            "-f",
            "mp3",
            "pipe:1",
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout and len(proc.stdout) > 128:
            return proc.stdout, "audio/mpeg", f"{audio_path.stem}.mp3", None, None
    except Exception:
        return None
    return None


def _encode_mono_preview_and_peaks(
    mono: Any,
    sr: int,
    *,
    num_bars: int = 260,
    prefer_compress: bool = True,
) -> Tuple[bytes, str, Optional[str], Optional[float]]:
    """Compute 260-bar waveform peaks and encode mono float32 audio once to compact 16kHz MP3/FLAC/WAV."""
    import numpy as np
    import soundfile as sf

    n_samples = int(mono.shape[0])
    if sr <= 0 or n_samples <= 0:
        return b"", "audio/wav", None, 0.0

    duration_sec = round(n_samples / float(sr), 3)

    # 1. Fast vectorized peak envelope (<0.5ms)
    usable = (n_samples // num_bars) * num_bars
    if usable >= num_bars:
        blocks = np.abs(mono[:usable]).reshape(num_bars, -1)
        if blocks.shape[1] > 128:
            blocks = blocks[:, :: (blocks.shape[1] // 128)]
        peaks = blocks.max(axis=1)
    else:
        peaks = np.abs(mono)
        if peaks.shape[0] < num_bars:
            peaks = np.interp(
                np.linspace(0, max(0, peaks.shape[0] - 1), num_bars),
                np.arange(peaks.shape[0]),
                peaks,
            )
    max_v = float(peaks.max()) if peaks.size else 0.0
    if max_v > 1e-4:
        peaks = peaks / max_v
    peaks_u8 = np.clip(np.round(peaks * 255.0), 0, 255).astype(np.uint8)
    peaks_b64 = base64.b64encode(peaks_u8.tobytes()).decode("ascii")

    # 2. Downsample high-SR (>22kHz) to 16kHz mono for fast SSH preview
    enc_mono = mono
    enc_sr = int(sr)
    if enc_sr > 22050:
        if enc_sr % 16000 == 0:
            enc_mono = enc_mono[:: enc_sr // 16000]
            enc_sr = 16000
        else:
            new_len = max(1, int(round(n_samples * 16000.0 / enc_sr)))
            enc_mono = np.interp(
                np.linspace(0, n_samples - 1, new_len),
                np.arange(n_samples),
                enc_mono,
            ).astype(np.float32)
            enc_sr = 16000

    # 3. Single-pass encode to compact MP3 (or FLAC / WAV fallback)
    if prefer_compress:
        for fmt, subtype, cand_mime in (
            ("MP3", None, "audio/mpeg"),
            ("FLAC", "PCM_16", "audio/flac"),
        ):
            try:
                buf = io.BytesIO()
                if subtype:
                    sf.write(buf, enc_mono, enc_sr, format=fmt, subtype=subtype)
                else:
                    sf.write(buf, enc_mono, enc_sr, format=fmt)
                cand = buf.getvalue()
                if cand:
                    return cand, cand_mime, peaks_b64, duration_sec
            except Exception:
                continue

    buf = io.BytesIO()
    sf.write(buf, enc_mono, enc_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav", peaks_b64, duration_sec


def _concat_ref_and_mix_preview(
    cache_id: str,
    ref_bytes: bytes,
    mix_bytes: bytes,
    *,
    silence_sec: float = 1.0,
    num_bars: int = 260,
) -> Tuple[bytes, str, Optional[str], Optional[float]]:
    """Single-pass decode -> 16kHz mono concat [ref + 1s silence + mix] -> peaks -> compact MP3/FLAC.

    Eliminates redundant intermediate WAV encode + second decode in `_prepare_preview_audio`,
    and caches the finished preview in `_PREVIEW_CACHE`.
    """
    ckey = (cache_id, len(ref_bytes) ^ (len(mix_bytes) << 1))
    with _PREVIEW_CACHE_LOCK:
        cached = _PREVIEW_CACHE.get(ckey)
        if cached is not None:
            _PREVIEW_CACHE.move_to_end(ckey)
            return cached

    import numpy as np
    import soundfile as sf

    ref_arr, ref_sr = sf.read(io.BytesIO(ref_bytes), dtype="float32", always_2d=False)
    mix_arr, mix_sr = sf.read(io.BytesIO(mix_bytes), dtype="float32", always_2d=False)
    ref_mono = ref_arr.mean(axis=1) if ref_arr.ndim == 2 else ref_arr
    mix_mono = mix_arr.mean(axis=1) if mix_arr.ndim == 2 else mix_arr

    # Target 16kHz for fast preview if source is high-SR (>22kHz), otherwise keep mix_sr
    target_sr = 16000 if int(mix_sr) > 22050 else int(mix_sr)

    def _resample_fast(arr: Any, src_sr: int, dst_sr: int) -> Any:
        if src_sr == dst_sr or arr.size <= 1:
            return arr.astype(np.float32, copy=False)
        if src_sr > dst_sr and src_sr % dst_sr == 0:
            return arr[:: src_sr // dst_sr].astype(np.float32, copy=False)
        new_len = max(1, int(round(arr.shape[0] * float(dst_sr) / float(src_sr))))
        return np.interp(
            np.linspace(0, arr.shape[0] - 1, new_len),
            np.arange(arr.shape[0]),
            arr,
        ).astype(np.float32)

    ref_mono = _resample_fast(ref_mono, int(ref_sr), target_sr)
    mix_mono = _resample_fast(mix_mono, int(mix_sr), target_sr)
    sil = np.zeros(max(0, int(round(silence_sec * target_sr))), dtype=np.float32)
    combined = np.concatenate([ref_mono, sil, mix_mono], axis=0)
    peak = float(np.max(np.abs(combined))) if combined.size else 0.0
    if peak > 0.99:
        combined = combined * (0.99 / peak)

    res = _encode_mono_preview_and_peaks(combined, target_sr, num_bars=num_bars, prefer_compress=True)
    with _PREVIEW_CACHE_LOCK:
        _PREVIEW_CACHE[ckey] = res
        _PREVIEW_CACHE.move_to_end(ckey)
        while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
            _PREVIEW_CACHE.popitem(last=False)
    return res


def _concat_ref_and_mix_wav_bytes(
    ref_bytes: bytes,
    mix_bytes: bytes,
    *,
    silence_sec: float = 1.0,
) -> Tuple[bytes, str]:
    """Concatenate ``[ref_audio] + [silence_sec zeros] + [mix_audio]`` into 16-bit mono WAV bytes."""
    import numpy as np
    import soundfile as sf

    ref_arr, ref_sr = sf.read(io.BytesIO(ref_bytes), dtype="float32", always_2d=False)
    mix_arr, mix_sr = sf.read(io.BytesIO(mix_bytes), dtype="float32", always_2d=False)
    ref_mono = ref_arr.mean(axis=1) if ref_arr.ndim == 2 else ref_arr
    mix_mono = mix_arr.mean(axis=1) if mix_arr.ndim == 2 else mix_arr

    target_sr = int(mix_sr)
    if int(ref_sr) != target_sr and ref_mono.size > 1:
        new_len = max(1, int(round(ref_mono.shape[0] * float(target_sr) / float(ref_sr))))
        ref_mono = np.interp(
            np.linspace(0, ref_mono.shape[0] - 1, new_len),
            np.arange(ref_mono.shape[0]),
            ref_mono,
        ).astype(np.float32)

    sil = np.zeros(max(0, int(round(silence_sec * target_sr))), dtype=np.float32)
    combined = np.concatenate([ref_mono.astype(np.float32), sil, mix_mono.astype(np.float32)], axis=0)
    peak = float(np.max(np.abs(combined))) if combined.size else 0.0
    if peak > 0.99:
        combined = combined * (0.99 / peak)

    buf = io.BytesIO()
    sf.write(buf, combined, target_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav"


def _prepare_preview_audio(
    cache_id: str,
    data: bytes,
    mime: str,
    num_bars: int = 260,
) -> Tuple[bytes, str, Optional[str], Optional[float]]:
    """Optimize audio for fast web preview over SSH and precompute waveform peaks.

    Returns (out_bytes, out_mime, peaks_b64, duration_sec).
    - Precomputes 260-bar waveform peaks on server (<1ms) so browser skips decodeAudioData().
    - Compresses large WAVs (>128KB or >22kHz, e.g. FLEURS 48kHz/long WAVs) to 16kHz mono
      MP3/FLAC (5x-20x smaller, 100% Chrome/Safari/Firefox compatible).
    - Gracefully falls back to original bytes if soundfile/numpy is unavailable.
    """
    ckey = (cache_id, len(data))
    with _PREVIEW_CACHE_LOCK:
        cached = _PREVIEW_CACHE.get(ckey)
        if cached is not None:
            _PREVIEW_CACHE.move_to_end(ckey)
            return cached

    out_bytes = data
    out_mime = mime
    peaks_b64: Optional[str] = None
    duration_sec: Optional[float] = None

    try:
        import numpy as np
        import soundfile as sf

        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            mono = audio.mean(axis=1)
        else:
            mono = audio
        n_samples = int(mono.shape[0])
        if sr > 0 and n_samples > 0:
            duration_sec = round(n_samples / float(sr), 3)
            # Fast vectorized peak envelope (260 bars -> 260 uint8 bytes -> base64)
            usable = (n_samples // num_bars) * num_bars
            if usable >= num_bars:
                blocks = np.abs(mono[:usable]).reshape(num_bars, -1)
                # Stride inside each block if very long
                if blocks.shape[1] > 128:
                    step = blocks.shape[1] // 128
                    blocks = blocks[:, ::step]
                peaks = blocks.max(axis=1)
            else:
                peaks = np.abs(mono)
                if peaks.shape[0] < num_bars:
                    peaks = np.interp(
                        np.linspace(0, max(0, peaks.shape[0] - 1), num_bars),
                        np.arange(peaks.shape[0]),
                        peaks,
                    )
            max_v = float(peaks.max()) if peaks.size else 0.0
            if max_v > 1e-4:
                peaks = peaks / max_v
            peaks_u8 = np.clip(np.round(peaks * 255.0), 0, 255).astype(np.uint8)
            peaks_b64 = base64.b64encode(peaks_u8.tobytes()).decode("ascii")

            # Transcode large/high-SR WAVs to compact 16kHz mono MP3 or FLAC for fast SSH transfer
            if mime == "audio/wav" and (len(data) > 128 * 1024 or sr > 22050):
                enc_mono = mono
                enc_sr = int(sr)
                if enc_sr > 22050:
                    if enc_sr % 16000 == 0:
                        enc_mono = enc_mono[:: enc_sr // 16000]
                        enc_sr = 16000
                    else:
                        new_len = max(1, int(round(n_samples * 16000.0 / enc_sr)))
                        enc_mono = np.interp(
                            np.linspace(0, n_samples - 1, new_len),
                            np.arange(n_samples),
                            enc_mono,
                        ).astype(np.float32)
                        enc_sr = 16000
                for fmt, subtype, cand_mime in (
                    ("MP3", None, "audio/mpeg"),
                    ("FLAC", "PCM_16", "audio/flac"),
                ):
                    try:
                        buf = io.BytesIO()
                        if subtype:
                            sf.write(buf, enc_mono, enc_sr, format=fmt, subtype=subtype)
                        else:
                            sf.write(buf, enc_mono, enc_sr, format=fmt)
                        cand = buf.getvalue()
                        if cand and len(cand) < len(out_bytes):
                            out_bytes = cand
                            out_mime = cand_mime
                            break
                    except Exception:
                        continue
    except Exception:
        pass

    res = (out_bytes, out_mime, peaks_b64, duration_sec)
    with _PREVIEW_CACHE_LOCK:
        _PREVIEW_CACHE[ckey] = res
        _PREVIEW_CACHE.move_to_end(ckey)
        while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
            _PREVIEW_CACHE.popitem(last=False)
    return res


def _parse_field_map(pairs: Sequence[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --field_map entry '{item}'. Expected 'canonical=column'.")
        k, v = item.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def _detect_audio_mime_and_ext(data: bytes, filename_hint: Optional[str] = None) -> Tuple[str, str]:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav", ".wav"
    if data[:4] == b"fLaC":
        return "audio/flac", ".flac"
    if data[:4] == b"OggS":
        return "audio/ogg", ".ogg"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg", ".mp3"
    if filename_hint:
        mime, _ = mimetypes.guess_type(filename_hint)
        ext = Path(filename_hint).suffix or ".wav"
        if mime:
            return mime, ext
    return "audio/wav", ".wav"


def _parse_eval_data_arg(
    raw: str,
    *,
    default_format: Optional[str] = None,
    default_subset: Optional[str] = None,
    default_split: str = "test",
    default_field_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Parse shorthand ``PATH``, ``PATH:SUBSET``, ``PATH:SUBSET:SPLIT``, or ``PATH::SPLIT``."""
    path_str = raw
    subset = default_subset
    split = default_split

    # Only split on ':' if the raw path itself does not exist as a literal file/dir
    if ":" in raw and not Path(raw).exists():
        parts = raw.split(":")
        if len(parts) == 2:
            path_str, p1 = parts
            if p1:
                subset = p1
        elif len(parts) >= 3:
            path_str = parts[0]
            if parts[1]:
                subset = parts[1]
            if parts[2]:
                split = parts[2]

    p = Path(path_str)
    fmt = default_format
    if fmt is None:
        fmt = "kaldi" if (p.is_dir() and (p / "wav.scp").is_file()) else "huggingface"

    spec: Dict[str, Any] = {"name": fmt}
    if fmt == "kaldi":
        spec["data_dir"] = path_str
    else:
        spec["path"] = path_str
        if subset:
            spec["subset"] = subset
        spec["split"] = split
    if default_field_map:
        spec["field_map"] = dict(default_field_map)
    return spec


class _HFSourceIndex:
    """Indexed HuggingFace dataset source serving raw encoded bytes without torchcodec."""

    def __init__(self, ds: Any, *, label: str, audio_col: str, id_col: Optional[str]) -> None:
        self.ds = ds
        self.label = label
        self.audio_col = audio_col
        col_names = list(getattr(ds, "column_names", []) or [])
        if hasattr(ds, "select_columns") and audio_col in col_names and len(col_names) > 1:
            try:
                self.audio_ds = ds.select_columns([audio_col])
            except Exception:
                self.audio_ds = ds
        else:
            self.audio_ds = ds
        self.id_to_idx: Dict[str, int] = {}
        self.stem_to_idx: Dict[str, int] = {}

        if id_col is not None:
            id_values = ds[id_col]
            for idx, val in enumerate(id_values):
                key = str(val)
                self.id_to_idx[key] = idx
                self.stem_to_idx[Path(key).name] = idx
                self.stem_to_idx[Path(key).stem] = idx

    def find_index(self, sample_id: str, audio_path_hint: Optional[str] = None) -> Optional[int]:
        idx = self.id_to_idx.get(sample_id)
        if idx is not None:
            return idx
        idx = self.stem_to_idx.get(Path(sample_id).name)
        if idx is not None:
            return idx
        idx = self.stem_to_idx.get(Path(sample_id).stem)
        if idx is not None:
            return idx
        if audio_path_hint:
            idx = self.id_to_idx.get(audio_path_hint) or self.stem_to_idx.get(
                Path(audio_path_hint).name
            ) or self.stem_to_idx.get(Path(audio_path_hint).stem)
            if idx is not None:
                return idx
        return None


class MultiAudioResolver:
    """Resolves raw audio bytes by sample ID across local files, Kaldi maps, and multiple HF datasets."""

    def __init__(
        self,
        *,
        ds_specs: Sequence[Mapping[str, Any]] = (),
        audio_root: str = "",
        ds_explorer: Optional[Any] = None,
        cache_max_entries: int = 128,
        cache_max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.audio_root = Path(audio_root) if audio_root else None
        self.ds_explorer = ds_explorer
        self._hf_sources: List[_HFSourceIndex] = []
        self._kaldi_wav_map: Dict[str, str] = {}
        self._lazy_lock = threading.Lock()
        self._lazy_indexed_keys: set = set()
        self._cache_lock = threading.Lock()
        self._audio_cache: "OrderedDict[Tuple[str, str], Tuple[bytes, str, str]]" = OrderedDict()
        self._audio_cache_bytes = 0
        self._cache_max_entries = max(0, int(cache_max_entries))
        self._cache_max_bytes = max(0, int(cache_max_bytes))

        for spec in ds_specs:
            self._register_source(spec)

    def _register_source(self, ds_spec: Mapping[str, Any]) -> None:
        ds_name = str(ds_spec.get("name", "huggingface")).lower()
        if ds_name == "kaldi":
            wav_scp = Path(str(ds_spec["data_dir"])) / str(ds_spec.get("wav_scp", "wav.scp"))
            if wav_scp.is_file():
                count = 0
                with wav_scp.open("r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split(maxsplit=1)
                        if len(parts) == 2 and not parts[1].endswith("|"):
                            self._kaldi_wav_map[parts[0]] = parts[1].strip()
                            count += 1
                print(f"[AudioDemo] Indexed {count} Kaldi wav.scp entries from {wav_scp}")
            return

        if ds_name not in {"huggingface", "hf", "parquet"}:
            return

        import datasets

        path = ds_spec.get("path")
        subset = ds_spec.get("subset")
        split = str(ds_spec.get("split", "test"))
        data_files = ds_spec.get("data_files")
        load_from_disk = bool(ds_spec.get("load_from_disk", False))
        field_map = dict(ds_spec.get("field_map") or {})

        loaded_pairs: List[Tuple[str, Any]] = []
        if load_from_disk:
            loaded = datasets.load_from_disk(str(path))
            ds = loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded
            loaded_pairs.append((f"{path}/{split}", ds))
        else:
            resolved_path = path
            resolved_files = data_files
            if resolved_path and Path(str(resolved_path)).suffix.lower() in {".parquet", ".arrow"}:
                resolved_files = resolved_path
                resolved_path = "parquet" if Path(str(resolved_path)).suffix.lower() == ".parquet" else "arrow"

            def _load_one(sub_name: Optional[str]) -> Any:
                kwargs: Dict[str, Any] = {"split": split}
                if sub_name:
                    kwargs["name"] = sub_name
                if resolved_files is not None:
                    kwargs["data_files"] = resolved_files
                return datasets.load_dataset(str(resolved_path or "parquet"), **kwargs)

            try:
                ds = _load_one(subset)
                loaded_pairs.append((f"{path}/{subset or '-'}/{split}", ds))
            except ValueError as exc:
                # Auto-discover configs for multi-subset HF datasets (e.g., librispeech_asr -> clean, other)
                if subset is None and resolved_path and "Config name is missing" in str(exc):
                    configs = datasets.get_dataset_config_names(str(resolved_path))
                    for cfg_name in configs:
                        try:
                            ds = _load_one(cfg_name)
                            loaded_pairs.append((f"{path}/{cfg_name}/{split}", ds))
                        except Exception:
                            continue
                else:
                    raise

        for label, ds in loaded_pairs:
            features = getattr(ds, "features", None)
            if features and hasattr(ds, "cast_column"):
                for col_name, feat in list(features.items()):
                    if isinstance(feat, datasets.Audio):
                        ds = ds.cast_column(col_name, datasets.Audio(decode=False))

            col_names = list(getattr(ds, "column_names", []) or [])
            audio_col = field_map.get("audio", "audio")
            if audio_col not in col_names and features:
                for col_name, feat in features.items():
                    if isinstance(feat, datasets.Audio):
                        audio_col = col_name
                        break

            id_col: Optional[str] = field_map.get("id")
            if not id_col or id_col not in col_names:
                id_col = None
                for candidate in ("id", "WavPath", "utt_id", "file", "audio_path"):
                    if candidate in col_names:
                        id_col = candidate
                        break

            self._hf_sources.append(
                _HFSourceIndex(ds, label=label, audio_col=audio_col, id_col=id_col)
            )
            print(
                f"[AudioDemo] Indexed HF source ({label}): "
                f"{len(ds)} rows, id_col='{id_col}', audio_col='{audio_col}'"
            )

    def _resolve_local_file(self, raw_path: Optional[str]) -> Optional[Path]:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.is_file():
            return p
        if self.audio_root is not None:
            candidate = self.audio_root / p
            if candidate.is_file():
                return candidate
        if self.ds_explorer is not None and getattr(self.ds_explorer, "datasets_dir", None) is not None:
            candidate = self.ds_explorer.datasets_dir / p
            if candidate.is_file():
                return candidate
        return None

    def _cache_get(self, key: Tuple[str, str]) -> Optional[Tuple[bytes, str, str]]:
        if self._cache_max_entries <= 0:
            return None
        with self._cache_lock:
            hit = self._audio_cache.get(key)
            if hit is not None:
                self._audio_cache.move_to_end(key)
            return hit

    def _cache_put(self, key: Tuple[str, str], val: Tuple[bytes, str, str]) -> None:
        if self._cache_max_entries <= 0 or self._cache_max_bytes <= 0:
            return
        size = len(val[0])
        if size > self._cache_max_bytes:
            return
        with self._cache_lock:
            old = self._audio_cache.pop(key, None)
            if old is not None:
                self._audio_cache_bytes -= len(old[0])
            self._audio_cache[key] = val
            self._audio_cache_bytes += size
            while (
                len(self._audio_cache) > self._cache_max_entries
                or self._audio_cache_bytes > self._cache_max_bytes
            ):
                _, evicted = self._audio_cache.popitem(last=False)
                self._audio_cache_bytes -= len(evicted[0])

    def get_audio_bytes(
        self,
        sample_id: str,
        *,
        audio_path_hint: Optional[str] = None,
        run_id_hint: Optional[str] = None,
        allow_lazy_hf: bool = True,
    ) -> Tuple[bytes, str, str]:
        """Return ``(raw_bytes, mime_type, download_filename)`` for ``sample_id``."""
        cache_key = (sample_id, audio_path_hint or "")
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        result = self._load_audio_bytes(
            sample_id,
            audio_path_hint=audio_path_hint,
            run_id_hint=run_id_hint,
            allow_lazy_hf=allow_lazy_hf,
        )
        self._cache_put(cache_key, result)
        return result

    def _extract_from_hf_source(
        self,
        src: _HFSourceIndex,
        sample_id: str,
        audio_path_hint: Optional[str] = None,
        allow_hf_index_fallback: bool = False,
    ) -> Optional[Tuple[bytes, str, str]]:
        idx = src.find_index(sample_id, audio_path_hint=audio_path_hint)
        if idx is None and allow_hf_index_fallback:
            m = re.fullmatch(r"hf_(\d+)", sample_id)
            if m:
                cand = int(m.group(1))
                if 0 <= cand < len(src.ds):
                    idx = cand
        if idx is None:
            return None

        row = src.audio_ds[idx]
        audio_val = row.get(src.audio_col)
        if isinstance(audio_val, Mapping):
            raw_bytes = audio_val.get("bytes")
            hint_path = audio_val.get("path")
            if raw_bytes is not None:
                data = bytes(raw_bytes)
                mime, ext = _detect_audio_mime_and_ext(data, hint_path)
                fname = Path(hint_path).name if hint_path else f"{Path(sample_id).stem}{ext}"
                return data, mime, fname
            if hint_path:
                local_file = self._resolve_local_file(str(hint_path))
                if local_file is not None:
                    data = local_file.read_bytes()
                    mime, _ = _detect_audio_mime_and_ext(data, local_file.name)
                    return data, mime, local_file.name
            if audio_val.get("array") is not None:
                import soundfile as sf

                buf = io.BytesIO()
                sf.write(
                    buf,
                    audio_val["array"],
                    int(audio_val.get("sampling_rate", 16000)),
                    format="WAV",
                )
                return buf.getvalue(), "audio/wav", f"{Path(sample_id).stem}.wav"
        elif isinstance(audio_val, (str, Path)):
            local_file = self._resolve_local_file(str(audio_val))
            if local_file is not None:
                data = local_file.read_bytes()
                mime, _ = _detect_audio_mime_and_ext(data, local_file.name)
                return data, mime, local_file.name
        return None

    def _lazy_find_in_ds_explorer(
        self,
        sample_id: str,
        *,
        audio_path_hint: Optional[str] = None,
        run_id_hint: Optional[str] = None,
    ) -> Optional[Tuple[bytes, str, str]]:
        """Lazily index HF test/dev splits from --datasets_dir on demand (zero startup cost)."""
        if self.ds_explorer is None:
            return None

        datasets_list = [d for d in self.ds_explorer.list_datasets() if d.get("kind") in {"hf", "hf_disk"}]
        if not datasets_list:
            return None

        # Prioritize datasets whose name appears in run_id_hint (e.g. 'aishell' -> AISHELL-1, 'libri' -> librispeech_asr)
        hint_low = f"{run_id_hint or ''} {audio_path_hint or ''}".lower()

        def _ds_priority(d: Mapping[str, Any]) -> Tuple[int, str]:
            name_low = str(d.get("name", "")).lower()
            tokens = [t for t in re.split(r"[^a-z0-9]+", name_low) if len(t) >= 3]
            if name_low and name_low in hint_low:
                return (0, name_low)
            if tokens and any(t in hint_low for t in tokens):
                return (1, name_low)
            return (2, name_low)

        datasets_list.sort(key=_ds_priority)

        # Build prioritized (ds_id, subset, split) candidates: test/dev/val splits first (skip huge train splits)
        candidates: List[Tuple[int, str, str, str]] = []
        for ds_rank, d in enumerate(datasets_list):
            ds_id = d["id"]
            try:
                info = self.ds_explorer.get_dataset_info(ds_id)
            except Exception:
                continue
            for sub in info.get("subsets", ["default"]):
                sub_low = str(sub).lower()
                sub_bonus = 0 if (sub_low != "default" and sub_low in hint_low) else (1 if sub_low == "clean" else 2)
                for sp in info.get("splits_by_subset", {}).get(sub, []):
                    sp_low = str(sp).lower()
                    if "train" in sp_low:
                        continue  # Eval sets are test/dev/val; never eagerly index massive train splits
                    sp_rank = 0 if "test" in sp_low else (1 if ("dev" in sp_low or "val" in sp_low) else 2)
                    candidates.append((ds_rank * 100 + sub_bonus * 10 + sp_rank, ds_id, sub, sp))

        candidates.sort(key=lambda x: x[0])

        with self._lazy_lock:
            t_lazy_start = time.monotonic()
            indexed_this_call = 0
            for _, ds_id, sub, sp in candidates:
                if indexed_this_call >= 4 or (time.monotonic() - t_lazy_start) >= 4.0:
                    break
                key = (ds_id, sub, sp)
                if key in self._lazy_indexed_keys:
                    continue
                self._lazy_indexed_keys.add(key)
                indexed_this_call += 1
                try:
                    entry = self.ds_explorer._get_hf_split(ds_id, sub, sp)
                    src = _HFSourceIndex(
                        entry["ds"],
                        label=f"{ds_id}/{sub}/{sp}",
                        audio_col=entry["audio_col"] or "audio",
                        id_col=entry["id_col"],
                    )
                    self._hf_sources.append(src)
                    print(
                        f"[AudioDemo] Lazy-indexed HF eval audio source ({src.label}): "
                        f"{len(entry['ds'])} rows, id_col='{entry['id_col']}'"
                    )
                    hit = self._extract_from_hf_source(src, sample_id, audio_path_hint=audio_path_hint)
                    if hit is not None:
                        return hit
                except Exception:
                    continue
        return None

    def _load_audio_bytes(
        self,
        sample_id: str,
        *,
        audio_path_hint: Optional[str] = None,
        run_id_hint: Optional[str] = None,
        allow_lazy_hf: bool = True,
    ) -> Tuple[bytes, str, str]:
        # 1. Direct local file path from eval_results.jsonl
        local_file = self._resolve_local_file(audio_path_hint)
        if local_file is not None:
            data = local_file.read_bytes()
            mime, _ = _detect_audio_mime_and_ext(data, local_file.name)
            return data, mime, local_file.name

        # 2. Kaldi wav.scp map
        if sample_id in self._kaldi_wav_map:
            local_file = self._resolve_local_file(self._kaldi_wav_map[sample_id])
            if local_file is not None:
                data = local_file.read_bytes()
                mime, ext = _detect_audio_mime_and_ext(data, local_file.name)
                return data, mime, f"{Path(sample_id).stem}{ext}"

        # 3. Search all indexed HuggingFace dataset sources
        for src in self._hf_sources:
            hit = self._extract_from_hf_source(
                src,
                sample_id,
                audio_path_hint=audio_path_hint,
                allow_hf_index_fallback=(len(self._hf_sources) == 1),
            )
            if hit is not None:
                return hit

        # 4. Lazy fallback: search HF test/dev splits under --datasets_dir on demand (bounded to 4s)
        if allow_lazy_hf:
            lazy_hit = self._lazy_find_in_ds_explorer(
                sample_id, audio_path_hint=audio_path_hint, run_id_hint=run_id_hint
            )
            if lazy_hit is not None:
                return lazy_hit

        raise FileNotFoundError(
            f"Audio not found for id='{sample_id}'. "
            f"Pass --datasets_dir {get_data_root()} or --eval_data <dataset_path>."
        )


class EvalRunManager:
    """Discovers and manages one or more evaluation result directories with cached loading."""

    def __init__(
        self,
        *,
        outputs_dir: Optional[Path] = None,
        eval_results_path: Optional[Path] = None,
        audio_resolver: MultiAudioResolver,
    ) -> None:
        self.outputs_dir = outputs_dir
        self.single_results_path = eval_results_path
        self.audio_resolver = audio_resolver
        self._lock = threading.Lock()

        # run_id -> {"id", "name", "results_path", "summary_path", "summary", "mtime"}
        self._runs: Dict[str, Dict[str, Any]] = {}
        # Fast in-memory preview cache keyed by (run_id, sample_id, mode) -> returns in <1ms
        self._fast_preview_lock = threading.Lock()
        self._fast_preview_cache: "OrderedDict[Tuple[Optional[str], str, str], Tuple[bytes, str, str, Optional[str], Optional[float]]]" = OrderedDict()
        self._fast_preview_max = 256

        # Lightweight daemon background prefetcher (never blocks Ctrl+C)
        self._prefetch_lock = threading.Lock()
        self._prefetch_cond = threading.Condition(self._prefetch_lock)
        self._prefetch_queue: List[Tuple[Optional[str], str, str]] = []
        self._prefetch_pending: set = set()
        self._prefetch_started = False
        # run_id -> (mtime, records_list, records_by_id)
        self._cache: Dict[str, Tuple[float, List[Dict[str, Any]], Dict[str, Dict[str, Any]]]] = {}
        # (run_id, mtime, sort_by) -> pre-sorted records_list
        self._sorted_cache: Dict[Tuple[str, float, str], List[Dict[str, Any]]] = {}
        # (run_id, mtime) -> (is_ts_asr, ts_error_counts)
        self._ts_info_cache: Dict[Tuple[str, float], Tuple[bool, Dict[str, int]]] = {}
        self.refresh_runs()

    @staticmethod
    def _read_summary(summary_path: Path) -> Dict[str, Any]:
        if not summary_path.is_file():
            return {}
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def refresh_runs(self) -> List[Dict[str, Any]]:
        discovered: Dict[str, Dict[str, Any]] = {}

        if self.single_results_path is not None:
            p = self.single_results_path
            if not p.is_file():
                raise FileNotFoundError(f"eval_results.jsonl not found: {p}")
            run_id = p.parent.name or p.stem
            summary_path = p.parent / "eval_summary.json"
            discovered[run_id] = {
                "id": run_id,
                "name": run_id,
                "results_path": p,
                "summary_path": summary_path,
                "summary": self._read_summary(summary_path),
                "mtime": p.stat().st_mtime,
            }
        elif self.outputs_dir is not None:
            root = self.outputs_dir
            if not root.is_dir():
                raise FileNotFoundError(f"outputs_dir not found: {root}")

            result_files = sorted(root.rglob("eval_results.jsonl"))
            # Also include folders that only have badcases.jsonl if eval_results.jsonl is missing
            seen_dirs = {f.parent.resolve() for f in result_files}
            for bc in sorted(root.rglob("badcases.jsonl")):
                if bc.parent.resolve() not in seen_dirs:
                    result_files.append(bc)
                    seen_dirs.add(bc.parent.resolve())

            for rf in result_files:
                rel_dir = rf.parent.relative_to(root)
                run_id = "." if str(rel_dir) == "." else rel_dir.as_posix()
                display_name = root.name if run_id == "." else run_id
                summary_path = rf.parent / "eval_summary.json"
                discovered[run_id] = {
                    "id": run_id,
                    "name": display_name,
                    "results_path": rf,
                    "summary_path": summary_path,
                    "summary": self._read_summary(summary_path),
                    "mtime": rf.stat().st_mtime,
                }

        # Sort newest modified first so latest experiment appears at top of dropdown
        ordered = sorted(discovered.values(), key=lambda x: (-x["mtime"], x["name"]))
        with self._lock:
            self._runs = {item["id"]: item for item in ordered}
            # Drop stale cache entries for deleted runs
            for stale_id in list(self._cache.keys()):
                if stale_id not in self._runs:
                    self._cache.pop(stale_id, None)
            for stale_key in list(self._sorted_cache.keys()):
                if stale_key[0] not in self._runs:
                    self._sorted_cache.pop(stale_key, None)
            for stale_ts_key in list(self._ts_info_cache.keys()):
                if stale_ts_key[0] not in self._runs:
                    self._ts_info_cache.pop(stale_ts_key, None)
        print(f"[AudioDemo] Discovered {len(self._runs)} evaluation run(s).")
        return self.list_runs()

    def list_runs(self, query: str = "") -> List[Dict[str, Any]]:
        tokens = [tok for tok in query.strip().lower().split() if tok]
        out: List[Dict[str, Any]] = []
        for r in self._runs.values():
            summary = r["summary"]
            metrics = summary.get("metrics") or {}
            metric_name = str(summary.get("metric_name", "")).lower()
            primary_val = metrics.get(metric_name) if metric_name else None
            item = {
                "id": r["id"],
                "name": r["name"],
                "results_path": str(r["results_path"]),
                "metric_name": metric_name,
                "primary_score": primary_val,
                "text_normalizer": summary.get("text_normalizer", ""),
                "num_samples": summary.get("num_samples"),
                "mtime": r["mtime"],
                "summary": summary,
            }
            if tokens:
                haystack = " ".join(
                    str(v)
                    for v in (
                        item["id"],
                        item["name"],
                        item["results_path"],
                        item["metric_name"],
                        item["text_normalizer"],
                    )
                    if v
                ).lower()
                if not all(tok in haystack for tok in tokens):
                    continue
            out.append(item)
        return out

    def _get_run_records(
        self, run_id: Optional[str]
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        if not self._runs:
            raise FileNotFoundError("No evaluation result directories found.")
        target_id = run_id if (run_id and run_id in self._runs) else next(iter(self._runs.keys()))
        meta = self._runs[target_id]
        path: Path = meta["results_path"]
        cur_mtime = path.stat().st_mtime

        with self._lock:
            cached = self._cache.get(target_id)
            if cached is not None and cached[0] == cur_mtime:
                return meta, cached[1], cached[2]

        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj.setdefault("id", f"row_{line_no}")
                obj.setdefault("prediction", "")
                obj.setdefault("reference", "")
                obj.setdefault("sample_score", 0.0)
                obj.setdefault("duration", 0.0)
                records.append(obj)
        by_id = {str(r["id"]): r for r in records}
        # Refresh summary too in case run finished updating
        summary = self._read_summary(meta["summary_path"])
        with self._lock:
            meta["summary"] = summary
            meta["mtime"] = cur_mtime
            self._cache[target_id] = (cur_mtime, records, by_id)
            for k in list(self._sorted_cache.keys()):
                if k[0] == target_id and k[1] != cur_mtime:
                    self._sorted_cache.pop(k, None)
            for k in list(self._ts_info_cache.keys()):
                if k[0] == target_id and k[1] != cur_mtime:
                    self._ts_info_cache.pop(k, None)
        return meta, records, by_id

    _TS_METRIC_KEYS = frozenset(
        {"ts_wer", "ts_cer", "non_empty_wer", "non_empty_cer", "frr", "rr", "far"}
    )
    _TS_ERROR_TYPES = frozenset(
        {"high_error", "minor_error", "false_rejection", "false_alarm"}
    )
    _ALL_TS_ERROR_TYPES = frozenset(
        {"high_error", "minor_error", "false_rejection", "false_alarm", "ok"}
    )

    @classmethod
    def _is_ts_asr_run(
        cls,
        summary: Mapping[str, Any],
        records: Sequence[Mapping[str, Any]],
    ) -> bool:
        """Auto-detect whether an evaluation run is a Target-Speaker ASR (TS-ASR) run."""
        metric_name = str(summary.get("metric_name") or "").strip().lower()
        if metric_name.startswith("ts_"):
            return True
        metrics = summary.get("metrics")
        if isinstance(metrics, Mapping) and any(k in metrics for k in cls._TS_METRIC_KEYS):
            return True
        breakdown = summary.get("error_breakdown")
        if isinstance(breakdown, Mapping) and any(k in breakdown for k in cls._TS_ERROR_TYPES):
            return True
        # Fallback when eval_summary.json is absent: inspect a small prefix of records
        for rec in records[:50]:
            if str(rec.get("error_type") or "") in cls._TS_ERROR_TYPES:
                return True
            meta = rec.get("metadata") or {}
            if (
                meta.get("ref_audio_path")
                or rec.get("ref_audio_path")
                or rec.get("ref_audio")
                or "is_negative" in meta
                or "num_interferers" in meta
            ):
                return True
        return False

    @classmethod
    def _resolve_ts_error_type(cls, rec: Mapping[str, Any]) -> str:
        """Return the TS-ASR error category for a record, inferring cleanly if missing."""
        raw = str(rec.get("error_type") or "").strip()
        if raw in cls._ALL_TS_ERROR_TYPES:
            return raw
        ref_txt = str(rec.get("reference") or "").strip()
        pred_txt = str(rec.get("prediction") or "").strip()
        score = float(rec.get("sample_score", 0.0) or 0.0)
        if not ref_txt:
            return "ok" if not pred_txt else "false_alarm"
        if not pred_txt:
            return "false_rejection"
        if score <= 1e-9:
            return "ok"
        return "high_error" if score >= 0.5 else "minor_error"

    @classmethod
    def _is_non_empty_positive(cls, rec: Mapping[str, Any], err_type: str) -> bool:
        if err_type in {"high_error", "minor_error"}:
            return True
        if err_type in {"false_rejection", "false_alarm"}:
            return False
        return bool(str(rec.get("reference") or "").strip()) and bool(
            str(rec.get("prediction") or "").strip()
        )

    @classmethod
    def _matches_ts_error_filter(cls, rec: Mapping[str, Any], error_type_filter: str) -> bool:
        flt = error_type_filter.strip().lower()
        if not flt or flt == "all":
            return True
        et = cls._resolve_ts_error_type(rec)
        if flt == "non_empty_error":
            return et in {"high_error", "minor_error"}
        if flt == "non_empty":
            return cls._is_non_empty_positive(rec, et)
        return et == flt

    def _get_ts_run_info(
        self,
        meta: Mapping[str, Any],
        records: Sequence[Mapping[str, Any]],
    ) -> Tuple[bool, Dict[str, int]]:
        cache_key = (str(meta["id"]), float(meta["mtime"]))
        with self._lock:
            hit = self._ts_info_cache.get(cache_key)
        if hit is not None:
            return hit

        summary = meta.get("summary") or {}
        is_ts = self._is_ts_asr_run(summary, records)
        if not is_ts:
            res: Tuple[bool, Dict[str, int]] = (False, {})
        else:
            counts: Dict[str, int] = {
                "all": len(records),
                "non_empty_error": 0,
                "non_empty": 0,
                "high_error": 0,
                "minor_error": 0,
                "false_rejection": 0,
                "false_alarm": 0,
                "ok": 0,
            }
            for rec in records:
                et = self._resolve_ts_error_type(rec)
                if et in counts:
                    counts[et] += 1
                if et in {"high_error", "minor_error"}:
                    counts["non_empty_error"] += 1
                if self._is_non_empty_positive(rec, et):
                    counts["non_empty"] += 1
            res = (True, counts)

        with self._lock:
            self._ts_info_cache[cache_key] = res
        return res

    @staticmethod
    def _sort_records(records: List[Dict[str, Any]], sort_by: str) -> List[Dict[str, Any]]:
        if sort_by == "score_desc":
            return sorted(records, key=lambda r: float(r.get("sample_score", 0.0)), reverse=True)
        if sort_by == "score_asc":
            return sorted(records, key=lambda r: float(r.get("sample_score", 0.0)))
        if sort_by == "dur_desc":
            return sorted(records, key=lambda r: float(r.get("duration", 0.0)), reverse=True)
        if sort_by == "id_asc":
            return sorted(records, key=lambda r: str(r["id"]))
        return records

    def search(
        self,
        *,
        run_id: Optional[str] = None,
        query: str = "",
        sort_by: str = "score_desc",
        min_score: Optional[float] = None,
        error_type: str = "",
        page: int = 1,
        page_size: int = 30,
    ) -> Dict[str, Any]:
        meta, records, _ = self._get_run_records(run_id)
        is_ts_asr, ts_error_counts = self._get_ts_run_info(meta, records)
        q = query.strip().lower()
        eff_err = error_type.strip().lower() if is_ts_asr else ""
        if eff_err == "all":
            eff_err = ""

        if not q and min_score is None and not eff_err:
            sort_key = (meta["id"], float(meta["mtime"]), sort_by)
            with self._lock:
                filtered = self._sorted_cache.get(sort_key)
            if filtered is None:
                filtered = self._sort_records(records, sort_by)
                with self._lock:
                    self._sorted_cache[sort_key] = filtered
        else:
            filtered = records
            if eff_err:
                filtered = [
                    r for r in filtered if self._matches_ts_error_filter(r, eff_err)
                ]
            if q:
                filtered = [
                    r
                    for r in filtered
                    if q in str(r["id"]).lower()
                    or q in str(r.get("reference", "")).lower()
                    or q in str(r.get("prediction", "")).lower()
                ]
            if min_score is not None:
                filtered = [r for r in filtered if float(r.get("sample_score", 0.0)) >= min_score]
            filtered = self._sort_records(filtered, sort_by)

        total = len(filtered)
        page_size = max(1, min(200, int(page_size)))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(total_pages, int(page)))
        start = (page - 1) * page_size
        items = filtered[start : start + page_size]

        # Warm top 3 items on the current page in background daemon threads
        for it in items[:3]:
            it_id = str(it.get("id") or "")
            if not it_id:
                continue
            it_meta = it.get("metadata") or {}
            if it_meta.get("ref_audio_path") or it.get("ref_audio_path") or it.get("ref_audio"):
                self._enqueue_prefetch(meta["id"], it_id, "ref")
                self._enqueue_prefetch(meta["id"], it_id, "mix")
            else:
                self._enqueue_prefetch(meta["id"], it_id, "auto")

        return {
            "run_id": meta["id"],
            "run_name": meta["name"],
            "total": total,
            "total_all": len(records),
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
            "summary": meta["summary"],
            "results_path": str(meta["results_path"]),
            "is_ts_asr": is_ts_asr,
            "error_type": eff_err,
            "error_counts": ts_error_counts,
        }

    def _resolve_eval_audio_or_segment(
        self,
        sample_id: str,
        *,
        audio_path_hint: Optional[str],
        run_id: Optional[str],
        seg_spec: Optional[Dict[str, Any]] = None,
        allow_lazy_hf: bool = True,
    ) -> Tuple[bytes, str, str]:
        """Resolve an eval audio clip, using zero-copy seek slicing when start/end timestamps exist."""
        local_file: Optional[Path] = None
        if audio_path_hint:
            local_file = self.audio_resolver._resolve_local_file(str(audio_path_hint))
            if local_file is None and seg_spec is not None:
                # Fallback to local index by filename/stem so moved/relative paths still get sliced
                hint_p = Path(str(audio_path_hint))
                for cand_key in (hint_p.name, hint_p.stem, sample_id):
                    hit = self.audio_resolver._local_index.get(cand_key)
                    if hit is not None and hit.is_file():
                        local_file = hit
                        break
        if local_file is not None and seg_spec is not None:
            cache_key = (
                f"{sample_id}__seg_{seg_spec['start']:.3f}_{seg_spec['end']:.3f}_{seg_spec.get('channel')}",
                str(local_file),
            )
            cached = self.audio_resolver._cache_get(cache_key)
            if cached is not None:
                return cached
            sliced = _extract_segment_wav(
                local_file, seg_spec["start"], seg_spec["end"], seg_spec.get("channel")
            )
            self.audio_resolver._cache_put(cache_key, sliced)
            return sliced
        return self.audio_resolver.get_audio_bytes(
            sample_id,
            audio_path_hint=audio_path_hint,
            run_id_hint=run_id,
            allow_lazy_hf=allow_lazy_hf,
        )

    @staticmethod
    def _parse_optional_channel(*sources: Mapping[str, Any], keys: Tuple[str, ...]) -> Optional[int]:
        for src in sources:
            if not isinstance(src, Mapping):
                continue
            for k in keys:
                val = src.get(k)
                if val in (None, ""):
                    continue
                try:
                    return int(val)
                except (TypeError, ValueError):
                    continue
        return None

    @staticmethod
    def _extract_eval_seg_specs(
        rec: Optional[Mapping[str, Any]],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Extract optional (mix_seg, ref_seg) from eval record & its metadata."""
        if not rec:
            return None, None
        meta = rec.get("metadata") or {}
        sources = (meta, rec)

        # 1. Mix segment: check explicit mix_* keys first, then generic start/end on meta or rec
        mix_seg: Optional[Dict[str, Any]] = None
        ms: Optional[float] = None
        me: Optional[float] = None
        for src in sources:
            if ms is None:
                for k in ("mix_start", "mix_start_time", "mix_offset", "mix_seg_start"):
                    ms = _parse_optional_float(src.get(k))
                    if ms is not None:
                        break
            if me is None:
                for k in ("mix_end", "mix_end_time", "mix_seg_end"):
                    me = _parse_optional_float(src.get(k))
                    if me is not None:
                        break
        if ms is not None and me is not None and me > ms:
            mch = EvalRunManager._parse_optional_channel(
                meta, rec, keys=("mix_channel", "mix_channel_id", "mix_ch", "channel", "channel_id", "ch")
            )
            mix_seg = {"start": round(ms, 3), "end": round(me, 3), "channel": mch}
        if mix_seg is None:
            mix_seg = _extract_segment_spec(meta) or _extract_segment_spec(rec)

        # 2. Ref segment: check ref_* keys on both meta and top-level rec
        ref_seg: Optional[Dict[str, Any]] = None
        rs: Optional[float] = None
        re_: Optional[float] = None
        for src in sources:
            if rs is None:
                for k in ("ref_start", "ref_start_time", "ref_offset", "ref_seg_start"):
                    rs = _parse_optional_float(src.get(k))
                    if rs is not None:
                        break
            if re_ is None:
                for k in ("ref_end", "ref_end_time", "ref_seg_end"):
                    re_ = _parse_optional_float(src.get(k))
                    if re_ is not None:
                        break
        if rs is not None and re_ is None:
            for src in sources:
                for k in ("ref_duration", "ref_used_sec"):
                    rdur = _parse_optional_float(src.get(k))
                    if rdur is not None and rdur > 0:
                        re_ = rs + rdur
                        break
                if re_ is not None:
                    break
        if rs is not None and re_ is not None and re_ > rs:
            rch = EvalRunManager._parse_optional_channel(
                meta, rec, keys=("ref_channel", "ref_channel_id", "ref_ch")
            )
            ref_seg = {"start": round(rs, 3), "end": round(re_, 3), "channel": rch}
        return mix_seg, ref_seg

    def get_audio_bytes(
        self,
        sample_id: str,
        *,
        run_id: Optional[str] = None,
        audio_mode: str = "auto",
    ) -> Tuple[bytes, str, str]:
        rec: Optional[Mapping[str, Any]] = None
        audio_path_hint: Optional[str] = None
        ref_path_hint: Optional[str] = None
        if self._runs:
            _, _, by_id = self._get_run_records(run_id)
            rec = by_id.get(sample_id)
            if rec is not None:
                meta = rec.get("metadata") or {}
                audio_path_hint = meta.get("mix_audio_path") or rec.get("audio_path")
                ref_path_hint = meta.get("ref_audio_path") or rec.get("ref_audio_path") or rec.get("ref_audio")

        mix_seg, ref_seg = self._extract_eval_seg_specs(rec)
        mode = str(audio_mode or "auto").lower()
        if ref_path_hint and mode in {"concat", "ref"}:
            if mode == "ref":
                return self._resolve_eval_audio_or_segment(
                    f"{sample_id}__ref",
                    audio_path_hint=str(ref_path_hint),
                    run_id=run_id,
                    seg_spec=ref_seg,
                    allow_lazy_hf=False,
                )
            # Explicit mode == "concat": return [ref_audio + 1.0s silence + mix_audio]
            try:
                ref_bytes, _, _ = self._resolve_eval_audio_or_segment(
                    f"{sample_id}__ref",
                    audio_path_hint=str(ref_path_hint),
                    run_id=run_id,
                    seg_spec=ref_seg,
                    allow_lazy_hf=False,
                )
                mix_bytes, _, _ = self._resolve_eval_audio_or_segment(
                    sample_id,
                    audio_path_hint=audio_path_hint,
                    run_id=run_id,
                    seg_spec=mix_seg,
                    allow_lazy_hf=not bool(audio_path_hint and ("/" in str(audio_path_hint) or "\\" in str(audio_path_hint))),
                )
                wav_bytes, wav_mime = _concat_ref_and_mix_wav_bytes(ref_bytes, mix_bytes, silence_sec=1.0)
                return wav_bytes, wav_mime, f"{Path(sample_id).stem}_ref_1s_mix.wav"
            except Exception as exc:
                print(f"[AudioDemo] concat ref+mix failed for {sample_id}, falling back to mix: {exc}")

        return self._resolve_eval_audio_or_segment(
            sample_id,
            audio_path_hint=audio_path_hint,
            run_id=run_id,
            seg_spec=mix_seg,
            allow_lazy_hf=True,
        )

    def _ensure_prefetch_workers(self) -> None:
        if self._prefetch_started:
            return
        with self._prefetch_lock:
            if self._prefetch_started:
                return
            self._prefetch_started = True
            for i in range(2):
                t = threading.Thread(
                    target=self._prefetch_worker_loop,
                    name=f"eval-audio-prefetch-{i}",
                    daemon=True,
                )
                t.start()

    def _enqueue_prefetch(self, run_id: Optional[str], sample_id: str, audio_mode: str) -> None:
        key = (run_id, sample_id, str(audio_mode or "auto").lower())
        with self._fast_preview_lock:
            if key in self._fast_preview_cache:
                return
        self._ensure_prefetch_workers()
        with self._prefetch_cond:
            if key in self._prefetch_pending:
                return
            # Bound queue to 16 so stale pages never starve interactive clicks
            if len(self._prefetch_queue) >= 16:
                dropped = self._prefetch_queue.pop(0)
                self._prefetch_pending.discard(dropped)
            self._prefetch_queue.append(key)
            self._prefetch_pending.add(key)
            self._prefetch_cond.notify()

    def _prefetch_worker_loop(self) -> None:
        while True:
            with self._prefetch_cond:
                while not self._prefetch_queue:
                    self._prefetch_cond.wait()
                key = self._prefetch_queue.pop(0)
            run_id, sample_id, mode = key
            try:
                self.get_preview_audio(sample_id, run_id=run_id, audio_mode=mode, _from_prefetch=True)
            except Exception:
                pass
            finally:
                with self._prefetch_cond:
                    self._prefetch_pending.discard(key)

    def _fast_preview_get(
        self, key: Tuple[Optional[str], str, str]
    ) -> Optional[Tuple[bytes, str, str, Optional[str], Optional[float]]]:
        with self._fast_preview_lock:
            hit = self._fast_preview_cache.get(key)
            if hit is not None:
                self._fast_preview_cache.move_to_end(key)
            return hit

    def _fast_preview_put(
        self,
        key: Tuple[Optional[str], str, str],
        val: Tuple[bytes, str, str, Optional[str], Optional[float]],
    ) -> None:
        with self._fast_preview_lock:
            self._fast_preview_cache[key] = val
            self._fast_preview_cache.move_to_end(key)
            while len(self._fast_preview_cache) > self._fast_preview_max:
                self._fast_preview_cache.popitem(last=False)

    def _resolve_local_eval_file(
        self,
        sample_id: str,
        audio_path_hint: Optional[str],
    ) -> Optional[Path]:
        if not audio_path_hint:
            return None
        local_file = self.audio_resolver._resolve_local_file(str(audio_path_hint))
        if local_file is None:
            hint_p = Path(str(audio_path_hint))
            for cand_key in (hint_p.name, hint_p.stem, sample_id):
                hit = self.audio_resolver._local_index.get(cand_key)
                if hit is not None and hit.is_file():
                    local_file = hit
                    break
        return local_file

    def get_preview_audio(
        self,
        sample_id: str,
        *,
        run_id: Optional[str] = None,
        audio_mode: str = "auto",
        _from_prefetch: bool = False,
    ) -> Tuple[bytes, str, str, Optional[str], Optional[float]]:
        """Fast single-pass preview path for `/api/audio`."""
        mode = str(audio_mode or "auto").lower()
        fast_key = (run_id, sample_id, mode)
        cached_fast = self._fast_preview_get(fast_key)
        if cached_fast is not None:
            if not _from_prefetch and mode in {"ref", "mix"}:
                self._enqueue_prefetch(run_id, sample_id, "mix" if mode == "ref" else "ref")
            return cached_fast

        rec: Optional[Mapping[str, Any]] = None
        audio_path_hint: Optional[str] = None
        ref_path_hint: Optional[str] = None
        if self._runs:
            _, _, by_id = self._get_run_records(run_id)
            rec = by_id.get(sample_id)
            if rec is not None:
                meta = rec.get("metadata") or {}
                audio_path_hint = meta.get("mix_audio_path") or rec.get("audio_path")
                ref_path_hint = meta.get("ref_audio_path") or rec.get("ref_audio_path") or rec.get("ref_audio")

        mix_seg, ref_seg = self._extract_eval_seg_specs(rec)
        cache_id = f"eval:{run_id}:{sample_id}:{mode}"

        # Interactive click on ref <-> mix: immediately warm the companion clip in background
        if not _from_prefetch and ref_path_hint and mode in {"ref", "mix"}:
            self._enqueue_prefetch(run_id, sample_id, "mix" if mode == "ref" else "ref")

        # Ultra-fast single-pass local path (avoids WAV round-trip & 8-ch FLAC decode overhead)
        if mode != "concat":
            target_hint = str(ref_path_hint) if (mode == "ref" and ref_path_hint) else audio_path_hint
            target_seg = ref_seg if (mode == "ref" and ref_path_hint) else mix_seg
            target_id = f"{sample_id}__ref" if (mode == "ref" and ref_path_hint) else sample_id
            local_file = self._resolve_local_eval_file(target_id, target_hint)
            if local_file is not None:
                if target_seg is not None:
                    res = _extract_segment_preview_fast(
                        local_file,
                        target_seg["start"],
                        target_seg["end"],
                        target_seg.get("channel"),
                    )
                    self._fast_preview_put(fast_key, res)
                    return res
                fast_local = _transcode_local_preview_fast(local_file)
                if fast_local is not None:
                    self._fast_preview_put(fast_key, fast_local)
                    return fast_local

        if ref_path_hint and mode == "concat":
            try:
                ref_bytes, _, _ = self._resolve_eval_audio_or_segment(
                    f"{sample_id}__ref",
                    audio_path_hint=str(ref_path_hint),
                    run_id=run_id,
                    seg_spec=ref_seg,
                    allow_lazy_hf=False,
                )
                mix_bytes, _, _ = self._resolve_eval_audio_or_segment(
                    sample_id,
                    audio_path_hint=audio_path_hint,
                    run_id=run_id,
                    seg_spec=mix_seg,
                    allow_lazy_hf=not bool(audio_path_hint and ("/" in str(audio_path_hint) or "\\" in str(audio_path_hint))),
                )
                out_bytes, out_mime, peaks_b64, dur_sec = _concat_ref_and_mix_preview(
                    cache_id, ref_bytes, mix_bytes, silence_sec=1.0
                )
                ext = ".mp3" if out_mime == "audio/mpeg" else (".flac" if out_mime == "audio/flac" else ".wav")
                res = (out_bytes, out_mime, f"{Path(sample_id).stem}_ref_1s_mix{ext}", peaks_b64, dur_sec)
                self._fast_preview_put(fast_key, res)
                return res
            except Exception as exc:
                print(f"[AudioDemo] fast preview concat failed for {sample_id}, falling back to mix: {exc}")

        data, mime, fname = self.get_audio_bytes(sample_id, run_id=run_id, audio_mode=mode)
        out_bytes, out_mime, peaks_b64, dur_sec = _prepare_preview_audio(cache_id, data, mime)
        res = (out_bytes, out_mime, fname, peaks_b64, dur_sec)
        self._fast_preview_put(fast_key, res)
        return res


class DatasetExplorerManager:
    """True lazy-loading explorer for raw HF Parquet/Arrow, JSONL, and Kaldi audio datasets.

    - Zero dataset loading at startup: only discovers dataset paths.
    - Subsets (e.g. ``en``, ``clean``) and splits (e.g. ``train``, ``validation``, ``test``)
      are inspected via lightweight metadata APIs on demand.
    - Browsing, tag/label filtering (e.g. ``language=en``, ``gender=FEMALE``), and keyword
      search all stream/chunk lazily from ``cursor`` and stop immediately once ``limit``
      matches are found, never decoding audio bytes until the user clicks Play.
    """

    _TEXT_PRIORITY = (
        "raw_text",
        "raw_transcription",
        "text",
        "transcription",
        "target",
        "sentence",
    )
    _ID_PRIORITY = ("audio_id", "id", "utt", "utt_id", "WavPath", "filename", "file", "audio_path")
    _JSONL_AUDIO_KEYS = (
        "audio_path",
        "audio_filepath",
        "audio",
        "wav_path",
        "wav",
        "filepath",
        "file_path",
        "path",
        "filename",
        "file_name",
        "file",
    )
    _SKIP_TAG_COLS = {"audio", "audio_path", "audio_filepath", "path", "file", "num_samples"}

    def __init__(
        self,
        *,
        datasets_dir: Optional[Path] = None,
        extra_paths: Sequence[str] = (),
        audio_root: str = "",
        audio_cache_size: int = 128,
    ) -> None:
        self.datasets_dir = datasets_dir
        self.extra_paths = list(extra_paths)
        self.audio_root = Path(audio_root) if audio_root else None

        self._lock = threading.Lock()
        # ds_id -> {"id", "name", "kind", "path"}
        self._datasets: Dict[str, Dict[str, Any]] = {}
        # ds_id -> {"subsets": [...], "splits_by_subset": {subset: [...]}}
        self._info_cache: Dict[str, Dict[str, Any]] = {}
        # (ds_id, subset, split) -> {"ds", "total", "audio_col", "id_col", "text_col", "tag_cols", "tag_values", "non_audio_cols"}
        self._hf_split_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        # jsonl_path_str -> {"mtime", "offsets": [byte_offset_every_stride], "stride", "total": Optional[int], "tag_cols", "tag_values"}
        self._jsonl_meta_cache: Dict[str, Dict[str, Any]] = {}
        self._jsonl_audio_dir_cache: Dict[str, Path] = {}
        self._jsonl_zip_index_cache: Dict[str, Dict[str, Tuple[Path, str]]] = {}
        self._wds_tar_index_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._wds_tars_cache: Dict[str, Dict[str, List[Path]]] = {}
        self._audio_dir_files_cache: Dict[Tuple[str, str], List[Path]] = {}
        self._stats_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._stats_locks: Dict[Tuple[str, str, str], threading.Lock] = {}
        self._audio_cache: "OrderedDict[Tuple[str, str, str, int], Tuple[bytes, str, str]]" = OrderedDict()
        self._audio_cache_size = max(0, int(audio_cache_size))

        self.refresh_datasets()

    @staticmethod
    def _is_hf_dataset_dir(p: Path) -> bool:
        if not p.is_dir():
            return False
        if (p / "dataset_dict.json").is_file() or (p / "dataset_info.json").is_file():
            return True
        if any(p.glob("*.parquet")) or any(p.glob("*.arrow")):
            return True
        # Check up to 3 directory levels (e.g., librispeech_asr/clean/data/*.parquet)
        skip_names = {"wav", "wavs", "audio", "audios", "flac", "mp3", "clips"}
        for sub1 in p.iterdir():
            if not sub1.is_dir() or sub1.name.startswith(".") or sub1.name.lower() in skip_names:
                continue
            if any(sub1.glob("*.parquet")) or any(sub1.glob("*.arrow")):
                return True
            if (sub1 / "dataset_info.json").is_file() or (sub1 / "dataset_dict.json").is_file():
                return True
            for sub2 in sub1.iterdir():
                if not sub2.is_dir() or sub2.name.startswith(".") or sub2.name.lower() in skip_names:
                    continue
                if any(sub2.glob("*.parquet")) or any(sub2.glob("*.arrow")):
                    return True
                if (sub2 / "dataset_info.json").is_file():
                    return True
        return False

    @staticmethod
    def _is_wds_tar_dir(p: Path) -> bool:
        """Detect WebDataset .tar directories (e.g. Emilia/EN/*.tar, Emilia/ZH/*.tar, up to 3 levels)."""
        if not p.is_dir():
            return False
        if any(p.glob("*.tar")):
            return True
        skip_names = {"wav", "wavs", "audio", "audios", "flac", "mp3", "clips"}
        for sub1 in p.iterdir():
            if not sub1.is_dir() or sub1.name.startswith(".") or sub1.name.lower() in skip_names:
                continue
            if any(sub1.glob("*.tar")):
                return True
            for sub2 in sub1.iterdir():
                if not sub2.is_dir() or sub2.name.startswith(".") or sub2.name.lower() in skip_names:
                    continue
                if any(sub2.glob("*.tar")):
                    return True
        return False

    @staticmethod
    def _scan_wds_tar_layout(path: Path) -> Tuple[List[str], Dict[str, List[str]], Dict[str, List[Path]]]:
        """Group all .tar shards under a WebDataset directory by relative parent folder (e.g. EN, ZH)."""
        if path.is_file() and path.suffix.lower() == ".tar":
            return ["default"], {"default": ["all"]}, {"default": [path]}

        tars_by_subset: Dict[str, List[Path]] = {}
        for dirpath, dirnames, filenames in os.walk(path):
            # Prune hidden directories (.cache, .git, etc.)
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            tar_files = sorted(Path(dirpath) / fn for fn in filenames if fn.lower().endswith(".tar"))
            if not tar_files:
                continue
            rel = Path(dirpath).relative_to(path)
            sub_name = "default" if str(rel) == "." else str(rel).replace("\\", "/")
            tars_by_subset.setdefault(sub_name, []).extend(tar_files)

        subsets = sorted(tars_by_subset.keys())
        splits_by_subset: Dict[str, List[str]] = {}
        for sub in subsets:
            tars = tars_by_subset[sub]
            # Always put 'all' first to browse across all shards lazily, plus individual shard names (capped at 100)
            shard_names = [t.stem for t in tars[:100]]
            splits_by_subset[sub] = ["all"] + shard_names if len(tars) > 1 else [tars[0].stem]
        return subsets, splits_by_subset, tars_by_subset

    @classmethod
    def _is_audio_dir(cls, p: Path) -> bool:
        """Detect plain audio folder datasets (e.g. musan/{music,noise,speech}/**/*.wav)."""
        if not p.is_dir():
            return False
        exts = cls._WDS_AUDIO_EXTS
        # Fast bounded BFS (up to 4 levels, stops immediately on first audio file)
        queue: List[Tuple[Path, int]] = [(p, 0)]
        checked_dirs = 0
        while queue and checked_dirs < 200:
            cur, depth = queue.pop(0)
            checked_dirs += 1
            try:
                for entry in cur.iterdir():
                    if entry.name.startswith("."):
                        continue
                    if entry.is_file() and entry.suffix.lower() in exts:
                        return True
                    if entry.is_dir() and depth < 4:
                        queue.append((entry, depth + 1))
            except OSError:
                continue
        return False

    @classmethod
    def _scan_audio_dir_splits(cls, root: Path) -> List[str]:
        """List top-level category subdirs containing audio (e.g. music, noise, speech) + 'all'."""
        cats: List[str] = []
        try:
            for child in sorted(root.iterdir()):
                if child.is_dir() and not child.name.startswith(".") and cls._is_audio_dir(child):
                    cats.append(child.name)
        except OSError:
            pass
        if len(cats) > 1:
            return ["all"] + cats
        if len(cats) == 1:
            return cats
        return ["all"]

    def _register_path(
        self,
        discovered: Dict[str, Dict[str, Any]],
        raw_path: Path,
        seen_roots: Optional[set] = None,
    ) -> None:
        p = raw_path.resolve()
        if not p.exists():
            return
        if seen_roots is not None:
            if p in seen_roots:
                return
            seen_roots.add(p)

        if p.is_file() and p.suffix.lower() in {".jsonl", ".json"}:
            ds_id = f"{p.parent.name}/{p.name}"
            discovered[ds_id] = {"id": ds_id, "name": ds_id, "kind": "jsonl_file", "path": str(p)}
            return
        if p.is_file() and p.suffix.lower() in {".parquet", ".arrow"}:
            ds_id = f"{p.parent.name}/{p.name}"
            discovered[ds_id] = {"id": ds_id, "name": ds_id, "kind": "hf", "path": str(p)}
            return
        if p.is_file() and p.suffix.lower() == ".tar":
            ds_id = f"{p.parent.name}/{p.name}"
            discovered[ds_id] = {"id": ds_id, "name": ds_id, "kind": "wds_tar", "path": str(p)}
            return
        if not p.is_dir():
            return

        # Each dataset directory maps 1-to-1 to a single clean entry named `p.name`
        name = p.name
        if self._is_hf_dataset_dir(p):
            discovered[name] = {"id": name, "name": name, "kind": "hf", "path": str(p)}
            return
        if any(p.glob("*.jsonl")):
            discovered[name] = {"id": name, "name": name, "kind": "jsonl_dir", "path": str(p)}
            return
        if (p / "manifests").is_dir() and any((p / "manifests").glob("*.jsonl")):
            discovered[name] = {"id": name, "name": name, "kind": "jsonl_dir", "path": str(p / "manifests")}
            return
        # Check 1-level nested manifests dir (e.g., AISHELL-1_full/data_aishell/manifests/*.jsonl)
        for sub in sorted(p.iterdir()):
            if sub.is_dir() and not sub.name.startswith("."):
                if (sub / "manifests").is_dir() and any((sub / "manifests").glob("*.jsonl")):
                    discovered[name] = {"id": name, "name": name, "kind": "jsonl_dir", "path": str(sub / "manifests")}
                    return
                if any(sub.glob("*.jsonl")):
                    discovered[name] = {"id": name, "name": name, "kind": "jsonl_dir", "path": str(sub)}
                    return
        if self._is_wds_tar_dir(p):
            discovered[name] = {"id": name, "name": name, "kind": "wds_tar", "path": str(p)}
            return
        if self._is_audio_dir(p):
            discovered[name] = {"id": name, "name": name, "kind": "audio_dir", "path": str(p)}
            return

    def refresh_datasets(self) -> List[Dict[str, Any]]:
        discovered: Dict[str, Dict[str, Any]] = {}
        seen_roots: set = set()
        if self.datasets_dir is not None and self.datasets_dir.is_dir():
            # Strictly 1-to-1 with direct child directories under --datasets_dir
            for child in sorted(self.datasets_dir.iterdir()):
                if child.name.startswith(".") or not child.is_dir():
                    continue
                self._register_path(discovered, child, seen_roots=seen_roots)
            # Only treat datasets_dir itself as a dataset if it has no child datasets
            if not discovered:
                self._register_path(discovered, self.datasets_dir, seen_roots=seen_roots)

        for raw in self.extra_paths:
            path_part = raw.split(":")[0] if (":" in raw and not Path(raw).exists()) else raw
            p = Path(path_part)
            if p.exists():
                self._register_path(discovered, p, seen_roots=seen_roots)

        with self._lock:
            self._datasets = dict(sorted(discovered.items(), key=lambda kv: kv[0].lower()))
            self._info_cache.clear()
        print(f"[DatasetExplorer] Discovered {len(self._datasets)} dataset(s) (lazy, zero preloading).")
        return self.list_datasets()

    def list_datasets(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._datasets.values())

    @staticmethod
    def _sort_splits(splits: Sequence[str]) -> List[str]:
        def _rank(name: str) -> Tuple[int, str]:
            low = name.lower()
            if low == "train" or low.startswith("train"):
                return (0, low)
            if low in {"dev", "val", "valid", "validation"} or low.startswith(("dev", "val")):
                return (1, low)
            if low == "test" or low.startswith("test"):
                return (2, low)
            return (3, low)

        return sorted(splits, key=_rank)

    @staticmethod
    def _scan_local_parquet_layout(path: Path) -> Optional[Tuple[List[str], Dict[str, List[str]]]]:
        """Detect <subset>/<split>/*.parquet directory layout (e.g., librispeech_asr/clean/test/0000.parquet)."""
        if not path.is_dir():
            return None
        skip_names = {"wav", "wavs", "audio", "audios", "flac", "mp3", "clips"}
        subsets: List[str] = []
        splits_by_subset: Dict[str, List[str]] = {}
        for sub1 in sorted(path.iterdir()):
            if not sub1.is_dir() or sub1.name.startswith(".") or sub1.name.lower() in skip_names:
                continue
            sp_list: List[str] = []
            for sub2 in sorted(sub1.iterdir()):
                if not sub2.is_dir() or sub2.name.startswith(".") or sub2.name.lower() in skip_names:
                    continue
                if any(sub2.glob("*.parquet")) or any(sub2.glob("*.arrow")):
                    sp_list.append(sub2.name)
            if sp_list:
                subsets.append(sub1.name)
                splits_by_subset[sub1.name] = DatasetExplorerManager._sort_splits(sp_list)
        if subsets:
            return subsets, splits_by_subset
        return None

    def get_dataset_info(self, ds_id: str) -> Dict[str, Any]:
        with self._lock:
            meta = self._datasets.get(ds_id)
            cached = self._info_cache.get(ds_id)
        if meta is None:
            raise FileNotFoundError(f"Unknown dataset '{ds_id}'.")
        if cached is not None:
            return cached

        kind = meta["kind"]
        path = Path(meta["path"])
        info: Dict[str, Any]

        if kind == "jsonl_file":
            info = {
                "id": ds_id,
                "name": meta["name"],
                "kind": kind,
                "path": str(path),
                "subsets": ["default"],
                "splits_by_subset": {"default": [path.stem]},
            }
        elif kind == "jsonl_dir":
            splits = self._sort_splits([p.stem for p in path.glob("*.jsonl")])
            info = {
                "id": ds_id,
                "name": meta["name"],
                "kind": kind,
                "path": str(path),
                "subsets": ["default"],
                "splits_by_subset": {"default": splits},
            }
        elif kind == "wds_tar":
            subsets, splits_by_subset, tars_by_subset = self._scan_wds_tar_layout(path)
            with self._lock:
                self._wds_tars_cache[ds_id] = tars_by_subset
            info = {
                "id": ds_id,
                "name": meta["name"],
                "kind": "wds_tar",
                "path": str(path),
                "subsets": subsets or ["default"],
                "splits_by_subset": splits_by_subset or {"default": ["all"]},
            }
        elif kind == "audio_dir":
            splits = self._scan_audio_dir_splits(path)
            info = {
                "id": ds_id,
                "name": meta["name"],
                "kind": "audio_dir",
                "path": str(path),
                "subsets": ["default"],
                "splits_by_subset": {"default": splits},
            }
        else:
            import datasets

            if (path / "dataset_dict.json").is_file():
                dd_meta = json.loads((path / "dataset_dict.json").read_text(encoding="utf-8"))
                splits = list(dd_meta.get("splits", []))
                info = {
                    "id": ds_id,
                    "name": meta["name"],
                    "kind": "hf_disk",
                    "path": str(path),
                    "subsets": ["default"],
                    "splits_by_subset": {"default": splits or ["train"]},
                }
            elif (path / "dataset_info.json").is_file():
                info = {
                    "id": ds_id,
                    "name": meta["name"],
                    "kind": "hf_disk",
                    "path": str(path),
                    "subsets": ["default"],
                    "splits_by_subset": {"default": ["default"]},
                }
            else:
                load_path = str(path)
                local_layout = self._scan_local_parquet_layout(path)
                if path.is_file() and path.suffix.lower() in {".parquet", ".arrow"}:
                    subsets = ["default"]
                    splits_by_subset = {"default": ["train"]}
                elif local_layout is not None:
                    subsets, splits_by_subset = local_layout
                else:
                    try:
                        subsets = list(datasets.get_dataset_config_names(load_path))
                    except Exception:
                        subsets = ["default"]
                    if not subsets:
                        subsets = ["default"]
                    splits_by_subset: Dict[str, List[str]] = {}
                    for sub in subsets:
                        try:
                            sp = list(
                                datasets.get_dataset_split_names(
                                    load_path,
                                    config_name=None if sub == "default" else sub,
                                )
                            )
                            if sp:
                                splits_by_subset[sub] = sp
                        except Exception:
                            splits_by_subset[sub] = ["train"]
                info = {
                    "id": ds_id,
                    "name": meta["name"],
                    "kind": "hf",
                    "path": str(path),
                    "subsets": subsets,
                    "splits_by_subset": splits_by_subset,
                }

        with self._lock:
            self._info_cache[ds_id] = info
        return info

    def _get_hf_split(self, ds_id: str, subset: str, split: str) -> Dict[str, Any]:
        key = (ds_id, subset, split)
        with self._lock:
            cached = self._hf_split_cache.get(key)
        if cached is not None:
            return cached

        info = self.get_dataset_info(ds_id)
        path = Path(info["path"])
        import datasets

        if info["kind"] == "hf_disk":
            loaded = datasets.load_from_disk(str(path))
            ds = loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded
        elif path.is_file() and path.suffix.lower() in {".parquet", ".arrow"}:
            fmt = "parquet" if path.suffix.lower() == ".parquet" else "arrow"
            ds = datasets.load_dataset(fmt, data_files=str(path), split=split)
        else:
            # Direct parquet/arrow split-dir fast path (e.g., librispeech_asr/clean/train.100/*.parquet)
            split_dir = path / subset / split
            direct_parquets = sorted(str(f) for f in split_dir.glob("*.parquet")) if split_dir.is_dir() else []
            direct_arrows = sorted(str(f) for f in split_dir.glob("*.arrow")) if (split_dir.is_dir() and not direct_parquets) else []
            if direct_parquets:
                ds = datasets.load_dataset("parquet", data_files=direct_parquets, split="train")
            elif direct_arrows:
                ds = datasets.load_dataset("arrow", data_files=direct_arrows, split="train")
            else:
                # Direct parquet/arrow fast path for flat or data/*.parquet repos (e.g. corypaik/musan)
                flat_parquets = sorted(str(f) for f in (path / "data").glob(f"{split}*.parquet")) if (path / "data").is_dir() else []
                if not flat_parquets and (path / "data").is_dir():
                    flat_parquets = sorted(str(f) for f in (path / "data").glob("*.parquet"))
                if not flat_parquets:
                    flat_parquets = sorted(str(f) for f in path.glob(f"{split}*.parquet"))
                if flat_parquets:
                    ds = datasets.load_dataset("parquet", data_files=flat_parquets, split="train")
                else:
                    kwargs: Dict[str, Any] = {"split": split}
                    if subset and subset != "default":
                        kwargs["name"] = subset
                    ds = datasets.load_dataset(str(path), **kwargs)

        features = getattr(ds, "features", None)
        audio_col: Optional[str] = None
        class_label_maps: Dict[str, List[str]] = {}
        if features and hasattr(ds, "cast_column"):
            for col_name, feat in list(features.items()):
                if isinstance(feat, datasets.Audio):
                    ds = ds.cast_column(col_name, datasets.Audio(decode=False))
                    if audio_col is None:
                        audio_col = col_name
                elif isinstance(feat, datasets.ClassLabel) and getattr(feat, "names", None):
                    class_label_maps[col_name] = list(feat.names)

        col_names = list(getattr(ds, "column_names", []) or [])
        if audio_col is None and "audio" in col_names:
            audio_col = "audio"

        id_col = next((c for c in self._ID_PRIORITY if c in col_names), None)
        text_col = next((c for c in self._TEXT_PRIORITY if c in col_names), None)
        non_audio_cols = [c for c in col_names if c != audio_col]

        # Detect tag/label columns and sample unique values from first 2,000 rows only (lazy!)
        tag_cols = [
            c
            for c in non_audio_cols
            if c not in self._SKIP_TAG_COLS
            and c != id_col
            and c not in self._TEXT_PRIORITY
        ]
        tag_values: Dict[str, List[str]] = {}
        sample_n = min(len(ds), 2000)
        if sample_n > 0 and tag_cols:
            sample_table = ds.select(range(sample_n))
            for col in tag_cols:
                cl_names = class_label_maps.get(col)
                if cl_names:
                    tag_values[col] = sorted(cl_names)
                    continue
                vals = sample_table[col]
                uniq: List[str] = []
                seen = set()
                for v in vals:
                    if v is None:
                        continue
                    sv = str(v).strip()
                    if sv and sv not in seen:
                        seen.add(sv)
                        uniq.append(sv)
                        if len(uniq) >= 50:
                            break
                if uniq:
                    tag_values[col] = sorted(uniq)

        entry = {
            "ds": ds,
            "total": len(ds),
            "audio_col": audio_col,
            "id_col": id_col,
            "text_col": text_col,
            "non_audio_cols": non_audio_cols,
            "tag_cols": tag_cols,
            "tag_values": tag_values,
            "class_label_maps": class_label_maps,
        }
        with self._lock:
            self._hf_split_cache[key] = entry
        return entry

    def _resolve_jsonl_path(self, ds_id: str, split: str) -> Path:
        info = self.get_dataset_info(ds_id)
        p = Path(info["path"])
        if info["kind"] == "jsonl_file":
            return p
        candidate = p / f"{split}.jsonl"
        if not candidate.is_file():
            raise FileNotFoundError(f"JSONL split not found: {candidate}")
        return candidate

    def _get_jsonl_meta(self, path: Path) -> Dict[str, Any]:
        key = str(path)
        mtime = path.stat().st_mtime
        with self._lock:
            cached = self._jsonl_meta_cache.get(key)
        if cached is not None and cached["mtime"] == mtime:
            return cached

        # Sample only first 500 lines to inspect schema/tags lazily (takes <2ms)
        tag_cols_set = set()
        tag_values: Dict[str, List[str]] = {}
        seen_per_col: Dict[str, set] = {}
        with path.open("rb") as f:
            for idx in range(500):
                raw = f.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k in self._SKIP_TAG_COLS or k in self._TEXT_PRIORITY or k in self._ID_PRIORITY or k == "duration":
                            continue
                        if isinstance(v, (str, int, float, bool)):
                            tag_cols_set.add(k)
                            s = seen_per_col.setdefault(k, set())
                            sv = str(v).strip()
                            if sv and sv not in s and len(s) < 50:
                                s.add(sv)
                                tag_values.setdefault(k, []).append(sv)
        for k in tag_values:
            tag_values[k].sort()

        meta = {
            "mtime": mtime,
            "file_size": path.stat().st_size,
            "tag_cols": sorted(tag_cols_set),
            "tag_values": tag_values,
        }
        with self._lock:
            self._jsonl_meta_cache[key] = meta
        return meta

    @staticmethod
    def _sanitize_raw_meta(row: Mapping[str, Any]) -> Dict[str, Any]:
        """Convert an original row dict into a clean JSON-serializable dict (stripping binary audio)."""
        def _clean(val: Any) -> Any:
            if val is None or isinstance(val, (str, int, float, bool)):
                return val
            if isinstance(val, (bytes, bytearray, memoryview)):
                return f"<{len(val)} bytes>"
            if isinstance(val, Mapping):
                return {str(k): _clean(v) for k, v in val.items() if str(k) != "array"}
            if isinstance(val, (list, tuple)):
                if len(val) > 64:
                    return f"<list len={len(val)}>"
                return [_clean(x) for x in val]
            return str(val)

        out: Dict[str, Any] = {}
        for k, v in row.items():
            ks = str(k)
            if ks == "audio" and isinstance(v, Mapping):
                cleaned_audio = {ak: _clean(av) for ak, av in v.items() if ak not in {"bytes", "array"}}
                if cleaned_audio:
                    out[ks] = cleaned_audio
                continue
            out[ks] = _clean(v)
        return out

    def _format_row_item(
        self,
        *,
        row_idx: int,
        row: Mapping[str, Any],
        id_col: Optional[str],
        text_col: Optional[str],
        tag_cols: Sequence[str],
    ) -> Dict[str, Any]:
        sample_id = str(row.get(id_col)) if (id_col and row.get(id_col) is not None) else f"row_{row_idx}"
        text = str(row.get(text_col) or "") if text_col else ""
        if not text:
            for c in self._TEXT_PRIORITY:
                if row.get(c):
                    text = str(row[c])
                    break
        alt_texts: Dict[str, str] = {}
        for c in self._TEXT_PRIORITY:
            if c != text_col and row.get(c):
                val = str(row[c])
                if val != text:
                    alt_texts[c] = val

        tags: Dict[str, Any] = {}
        for c in tag_cols:
            v = row.get(c)
            if v is not None and str(v).strip() != "":
                tags[c] = v

        seg = _extract_segment_spec(row)
        dur = row.get("duration")
        if dur is None and seg is not None:
            dur = round(seg["end"] - seg["start"], 3)
        if dur is None and row.get("num_samples"):
            try:
                dur = round(float(row["num_samples"]) / 16000.0, 2)
            except Exception:
                dur = None

        out: Dict[str, Any] = {
            "row_idx": int(row_idx),
            "id": sample_id,
            "text": text,
            "alt_texts": alt_texts,
            "duration": float(dur) if dur is not None else None,
            "tags": tags,
            "has_segment": seg is not None,
            "raw_meta": self._sanitize_raw_meta(row),
        }
        if seg is not None:
            out["start"] = seg["start"]
            out["end"] = seg["end"]
            if seg["channel"] is not None:
                out["channel"] = seg["channel"]
        return out

    _WDS_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac"}
    _WDS_BLOCK_STRIDE = 100_000_000  # Up to 50 GB per tar shard (in 512-byte blocks)
    _WDS_AUTO_STATS_MAX_SHARDS = 30  # Defer auto full-scan stats when tar count exceeds this

    @staticmethod
    def _parse_tar_size(raw: bytes) -> int:
        if not raw:
            return 0
        if raw[0] & 0x80:
            # GNU base-256 encoding
            val = raw[0] & 0x7F
            for b in raw[1:]:
                val = (val << 8) | b
            return val
        s = raw.rstrip(b"\x00 ").strip()
        return int(s, 8) if s else 0

    @staticmethod
    def _is_valid_tar_header(hdr: bytes) -> bool:
        if len(hdr) != 512 or hdr == b"\x00" * 512:
            return False
        chk_raw = hdr[148:156].rstrip(b"\x00 ").strip()
        if not chk_raw:
            return False
        try:
            expected = int(chk_raw, 8)
        except ValueError:
            return False
        actual = sum(hdr[:148]) + 8 * 32 + sum(hdr[156:512])
        return actual == expected

    @classmethod
    def _read_one_tar_header(cls, fh: Any, pos: int) -> Optional[Tuple[str, int, int, int, bytes]]:
        """Read one logical tar entry starting at `pos`.

        Handles GNU LongName ('L') and PAX ('x') extended headers.
        Returns (member_name, data_offset, data_size, next_hdr_pos, typeflag) or None at EOF.
        """
        long_name: Optional[str] = None
        while True:
            fh.seek(pos)
            hdr = fh.read(512)
            if len(hdr) < 512 or hdr == b"\x00" * 512:
                return None
            size = cls._parse_tar_size(hdr[124:136])
            typeflag = hdr[156:157]
            data_offset = pos + 512
            padded = (size + 511) & ~511
            next_pos = data_offset + padded

            if typeflag == b"L":  # GNU LongName
                fh.seek(data_offset)
                long_name = fh.read(size).rstrip(b"\x00").decode("utf-8", errors="ignore")
                pos = next_pos
                continue
            if typeflag == b"x":  # PAX extended header
                fh.seek(data_offset)
                pax_raw = fh.read(size).decode("utf-8", errors="ignore")
                for line in pax_raw.splitlines():
                    if " path=" in line:
                        long_name = line.split(" path=", 1)[1]
                pos = next_pos
                continue

            if long_name is not None:
                name = long_name
            else:
                name_raw = hdr[0:100].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                prefix_raw = hdr[345:500].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                name = f"{prefix_raw}/{name_raw}" if prefix_raw else name_raw
            return name, data_offset, size, next_pos, typeflag

    @classmethod
    def _iter_wds_pairs_streaming(cls, fh: Any, start_offset: int = 0):
        """Stream paired (audio, json, txt) WebDataset samples starting from `start_offset`.

        Reads ONLY 512-byte tar headers as needed and stops immediately when the caller breaks,
        so fetching 20 items from a 500MB tar reads ~40 headers (<5ms even over NFS).
        Yields (rec_dict, next_hdr_offset_after_rec).
        """
        pos = start_offset
        cur_stem: Optional[str] = None
        cur_rec: Optional[Dict[str, Any]] = None

        while True:
            parsed = cls._read_one_tar_header(fh, pos)
            if parsed is None:
                if cur_rec is not None and cur_rec["audio_offset"] >= 0:
                    yield cur_rec, pos
                return
            mname, data_offset, size, next_pos, typeflag = parsed
            if typeflag not in (b"0", b"\x00"):
                pos = next_pos
                continue
            if mname.startswith("./"):
                mname = mname[2:]
            p_mem = Path(mname)
            ext = p_mem.suffix.lower()
            stem = str(p_mem.with_suffix(""))

            if cur_stem is not None and stem != cur_stem:
                if cur_rec is not None and cur_rec["audio_offset"] >= 0:
                    yield cur_rec, pos
                cur_rec = None

            if cur_rec is None:
                cur_stem = stem
                cur_rec = {
                    "stem": p_mem.stem,
                    "audio_hdr_offset": -1,
                    "audio_offset": -1,
                    "audio_size": 0,
                    "audio_ext": "",
                    "json_offset": -1,
                    "json_size": 0,
                    "txt_offset": -1,
                    "txt_size": 0,
                }

            if ext in cls._WDS_AUDIO_EXTS and cur_rec["audio_offset"] < 0:
                cur_rec["audio_hdr_offset"] = pos
                cur_rec["audio_offset"] = data_offset
                cur_rec["audio_size"] = size
                cur_rec["audio_ext"] = ext
            elif ext == ".json" and cur_rec["json_offset"] < 0:
                cur_rec["json_offset"] = data_offset
                cur_rec["json_size"] = size
            elif ext == ".txt" and cur_rec["txt_offset"] < 0:
                cur_rec["txt_offset"] = data_offset
                cur_rec["txt_size"] = size

            pos = next_pos

    @classmethod
    def _find_random_tar_offset(cls, fh: Any, file_size: int) -> int:
        """Jump to a random 512-byte aligned tar header inside a large tar without full scanning."""
        if file_size <= 2 * 1024 * 1024:
            return 0
        # Pick a random block offset and scan forward up to 256KB for a valid tar header checksum
        rand_block = random.randint(0, max(0, (file_size - 262144) // 512))
        base = rand_block * 512
        fh.seek(base)
        buf = fh.read(min(262144, file_size - base))
        n_blocks = len(buf) // 512
        for b in range(n_blocks):
            hdr = buf[b * 512 : (b + 1) * 512]
            if hdr[257:262] == b"ustar" and cls._is_valid_tar_header(hdr):
                return base + b * 512
        return 0

    def _resolve_wds_tars(self, ds_id: str, subset: str, split: str) -> List[Path]:
        self.get_dataset_info(ds_id)
        with self._lock:
            tars_map = self._wds_tars_cache.get(ds_id, {})
        tars = tars_map.get(subset)
        if not tars and tars_map:
            tars = next(iter(tars_map.values()))
        if not tars:
            raise FileNotFoundError(f"No .tar shards found for dataset '{ds_id}' subset '{subset}'.")
        if split and split != "all":
            matched = [t for t in tars if t.stem == split]
            if matched:
                return matched
        return list(tars)

    def _get_wds_tag_schema(self, tar_path: Path) -> Tuple[List[str], Dict[str, List[str]]]:
        """Lazily sample only the first 40 entries of a tar shard (<5ms) to discover tag columns."""
        key = f"schema:{tar_path}"
        mtime = tar_path.stat().st_mtime_ns
        with self._lock:
            cached = self._wds_tar_index_cache.get(key)
            if cached is not None and cached["mtime"] == mtime:
                return cached["tag_cols"], cached["tag_values"]

        tag_cols_set = set()
        tag_values: Dict[str, List[str]] = {}
        seen_per_col: Dict[str, set] = {}
        with tar_path.open("rb") as fh:
            for idx, (rec, _) in enumerate(self._iter_wds_pairs_streaming(fh, 0)):
                if idx >= 40:
                    break
                if rec["json_offset"] < 0 or rec["json_size"] <= 0:
                    continue
                fh.seek(rec["json_offset"])
                try:
                    obj = json.loads(fh.read(rec["json_size"]).decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if (
                            k in self._SKIP_TAG_COLS
                            or k in self._TEXT_PRIORITY
                            or k in self._ID_PRIORITY
                            or k in {"duration", "wav"}
                        ):
                            continue
                        if isinstance(v, (str, int, float, bool)):
                            tag_cols_set.add(k)
                            s = seen_per_col.setdefault(k, set())
                            sv = str(v).strip()
                            if sv and sv not in s and len(s) < 50:
                                s.add(sv)
                                tag_values.setdefault(k, []).append(sv)
        for k in tag_values:
            tag_values[k].sort()

        res = {"mtime": mtime, "tag_cols": sorted(tag_cols_set), "tag_values": tag_values}
        with self._lock:
            self._wds_tar_index_cache[key] = res
            while len(self._wds_tar_index_cache) > 128:
                self._wds_tar_index_cache.popitem(last=False)
        return res["tag_cols"], res["tag_values"]

    @staticmethod
    def _read_wds_entry_meta(fh: Any, rec: Dict[str, Any]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        if rec["json_offset"] >= 0 and rec["json_size"] > 0:
            fh.seek(rec["json_offset"])
            raw = fh.read(rec["json_size"])
            try:
                parsed = json.loads(raw.decode("utf-8", errors="ignore"))
                if isinstance(parsed, dict):
                    obj = parsed
            except Exception:
                pass
        if not obj.get("text") and rec["txt_offset"] >= 0 and rec["txt_size"] > 0:
            fh.seek(rec["txt_offset"])
            obj["text"] = fh.read(rec["txt_size"]).decode("utf-8", errors="ignore").strip()
        if "id" not in obj:
            obj["id"] = rec["stem"]
        return obj

    def _query_wds_items(
        self,
        *,
        ds_id: str,
        subset: str,
        split: str,
        cursor: int,
        limit: int,
        q: str,
        t_col: str,
        t_val: str,
        random_sample: bool,
    ) -> Dict[str, Any]:
        tars = self._resolve_wds_tars(ds_id, subset, split)
        n_tars = len(tars)
        items: List[Dict[str, Any]] = []
        tag_cols, tag_values = self._get_wds_tag_schema(tars[0]) if n_tars > 0 else ([], {})

        if random_sample and not q and not (t_col and t_val) and n_tars > 0:
            # O(1) random sampling: jump to random 512B offsets in up to 10 random tar shards (<20ms!)
            chosen_tar_idxs = random.sample(range(n_tars), min(n_tars, 10))
            per_tar = max(2, (limit + len(chosen_tar_idxs) - 1) // len(chosen_tar_idxs))
            for ti in chosen_tar_idxs:
                if len(items) >= limit:
                    break
                tp = tars[ti]
                try:
                    fsize = tp.stat().st_size
                    with tp.open("rb") as fh:
                        start_off = self._find_random_tar_offset(fh, fsize)
                        taken = 0
                        for rec, _ in self._iter_wds_pairs_streaming(fh, start_off):
                            obj = self._read_wds_entry_meta(fh, rec)
                            id_k = next((k for k in self._ID_PRIORITY if k in obj), "id")
                            text_k = next((k for k in self._TEXT_PRIORITY if k in obj), "text")
                            row_id = ti * self._WDS_BLOCK_STRIDE + (rec["audio_hdr_offset"] // 512)
                            items.append(
                                self._format_row_item(
                                    row_idx=row_id,
                                    row=obj,
                                    id_col=id_k,
                                    text_col=text_k,
                                    tag_cols=tag_cols,
                                )
                            )
                            taken += 1
                            if taken >= per_tar or len(items) >= limit:
                                break
                except Exception:
                    continue
            return {
                "ds_id": ds_id,
                "subset": subset,
                "split": split,
                "total_rows": None,
                "cursor": 0,
                "next_cursor": 0,
                "scanned_to": len(items),
                "has_more": True,
                "tag_cols": tag_cols,
                "tag_values": tag_values,
                "items": items,
            }

        # True streaming byte-offset lazy browsing & time-budgeted search (zero full-tar scan!)
        tar_idx = cursor // self._WDS_BLOCK_STRIDE
        byte_offset = (cursor % self._WDS_BLOCK_STRIDE) * 512
        scanned_count = 0
        next_tar_idx = tar_idx
        next_byte_offset = byte_offset
        is_filtering = bool(q or (t_col and t_val))
        q_bytes = q.encode("utf-8") if q else b""
        t_val_bytes = t_val.encode("utf-8") if (t_col and t_val) else b""
        t_start = time.monotonic()
        timed_out = False

        while tar_idx < n_tars and len(items) < limit:
            tp = tars[tar_idx]
            reached_eof = True
            with tp.open("rb") as fh:
                for rec, after_pos in self._iter_wds_pairs_streaming(fh, byte_offset):
                    scanned_count += 1
                    next_tar_idx = tar_idx
                    next_byte_offset = after_pos

                    # Fast pre-JSON byte filter when searching (skips 99.9% of json.loads calls!)
                    obj: Optional[Dict[str, Any]] = None
                    if is_filtering and rec["json_offset"] >= 0 and rec["json_size"] > 0:
                        fh.seek(rec["json_offset"])
                        raw_json = fh.read(rec["json_size"])
                        if b"\\u" not in raw_json:
                            low_raw = raw_json.lower()
                            if q_bytes and q_bytes not in low_raw:
                                if (scanned_count & 255) == 0:
                                    elapsed = time.monotonic() - t_start
                                    if (items and elapsed >= 1.2) or elapsed >= 2.5:
                                        reached_eof = False
                                        timed_out = True
                                        break
                                continue
                            if t_val_bytes and t_val_bytes not in low_raw:
                                if (scanned_count & 255) == 0:
                                    elapsed = time.monotonic() - t_start
                                    if (items and elapsed >= 1.2) or elapsed >= 2.5:
                                        reached_eof = False
                                        timed_out = True
                                        break
                                continue
                        try:
                            parsed = json.loads(raw_json.decode("utf-8", errors="ignore"))
                            if isinstance(parsed, dict):
                                obj = parsed
                        except Exception:
                            obj = {}
                        if "id" not in obj:
                            obj["id"] = rec["stem"]
                    else:
                        obj = self._read_wds_entry_meta(fh, rec)

                    if t_col and t_val:
                        cell = obj.get(t_col)
                        if cell is None or t_val not in str(cell).lower():
                            continue
                    if q:
                        if not any(q in str(v).lower() for v in obj.values() if v is not None):
                            continue
                    id_k = next((k for k in self._ID_PRIORITY if k in obj), "id")
                    text_k = next((k for k in self._TEXT_PRIORITY if k in obj), "text")
                    row_id = tar_idx * self._WDS_BLOCK_STRIDE + (rec["audio_hdr_offset"] // 512)
                    items.append(
                        self._format_row_item(
                            row_idx=row_id,
                            row=obj,
                            id_col=id_k,
                            text_col=text_k,
                            tag_cols=tag_cols,
                        )
                    )
                    if len(items) >= limit:
                        reached_eof = False
                        break
                    if is_filtering and (time.monotonic() - t_start) >= 1.2:
                        reached_eof = False
                        timed_out = True
                        break
            if reached_eof:
                tar_idx += 1
                byte_offset = 0
                next_tar_idx = tar_idx
                next_byte_offset = 0
                if is_filtering:
                    elapsed = time.monotonic() - t_start
                    if (items and elapsed >= 0.8) or elapsed >= 2.5:
                        timed_out = True
                        break
            else:
                break

        next_cursor = next_tar_idx * self._WDS_BLOCK_STRIDE + (next_byte_offset // 512)
        has_more = next_tar_idx < n_tars
        return {
            "ds_id": ds_id,
            "subset": subset,
            "split": split,
            "total_rows": None,
            "cursor": cursor,
            "next_cursor": next_cursor,
            "scanned_to": scanned_count,
            "has_more": has_more,
            "partial": timed_out and has_more,
            "shard_progress": f"{min(next_tar_idx + (1 if next_byte_offset > 0 else 0), n_tars)}/{n_tars}",
            "tag_cols": tag_cols,
            "tag_values": tag_values,
            "items": items,
        }

    def _get_audio_dir_files(self, ds_id: str, split: str) -> List[Path]:
        key = (ds_id, split)
        with self._lock:
            cached = self._audio_dir_files_cache.get(key)
        if cached is not None:
            return cached

        info = self.get_dataset_info(ds_id)
        root = Path(info["path"])
        target = root if (not split or split == "all") else (root / split)
        if not target.is_dir():
            target = root

        exts = self._WDS_AUDIO_EXTS
        files: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fn in sorted(filenames):
                if Path(fn).suffix.lower() in exts:
                    files.append(Path(dirpath) / fn)

        with self._lock:
            self._audio_dir_files_cache[key] = files
        return files

    def _query_audio_dir_items(
        self,
        *,
        ds_id: str,
        subset: str,
        split: str,
        cursor: int,
        limit: int,
        q: str,
        t_col: str,
        t_val: str,
        random_sample: bool,
    ) -> Dict[str, Any]:
        info = self.get_dataset_info(ds_id)
        root = Path(info["path"])
        files = self._get_audio_dir_files(ds_id, split)
        total = len(files)

        # Build tag options (category = top-level dir, subdir = 2nd-level dir, ext = suffix)
        cats: set = set()
        subdirs: set = set()
        exts: set = set()
        for fp in files[:2000]:
            rel = fp.relative_to(root)
            parts = rel.parts
            if len(parts) >= 2:
                cats.add(parts[0])
            if len(parts) >= 3:
                subdirs.add(parts[1])
            exts.add(fp.suffix.lower().lstrip("."))

        tag_cols = [c for c, s in (("category", cats), ("subdir", subdirs), ("ext", exts)) if s]
        tag_values: Dict[str, List[str]] = {}
        if cats:
            tag_values["category"] = sorted(cats)[:50]
        if subdirs:
            tag_values["subdir"] = sorted(subdirs)[:50]
        if exts:
            tag_values["ext"] = sorted(exts)[:50]

        def _make_item(idx: int, fp: Path) -> Dict[str, Any]:
            rel = fp.relative_to(root)
            parts = rel.parts
            tags: Dict[str, str] = {}
            if len(parts) >= 2:
                tags["category"] = parts[0]
            if len(parts) >= 3:
                tags["subdir"] = parts[1]
            tags["ext"] = fp.suffix.lower().lstrip(".")
            return {
                "row_idx": idx,
                "id": str(rel).replace("\\", "/"),
                "text": fp.stem,
                "alt_texts": {},
                "duration": None,
                "tags": tags,
                "has_segment": False,
                "start": None,
                "end": None,
                "channel": None,
                "raw_meta": {
                    "id": str(rel).replace("\\", "/"),
                    "path": str(fp),
                    "filename": fp.name,
                    **tags,
                },
            }

        items: List[Dict[str, Any]] = []
        if random_sample and total > 0 and not q and not (t_col and t_val):
            chosen = sorted(random.sample(range(total), min(limit, total)))
            items = [_make_item(i, files[i]) for i in chosen]
            return {
                "ds_id": ds_id,
                "subset": subset,
                "split": split,
                "total_rows": total,
                "cursor": 0,
                "next_cursor": 0,
                "scanned_to": total,
                "has_more": True,
                "tag_cols": tag_cols,
                "tag_values": tag_values,
                "items": items,
            }

        pos = cursor
        while pos < total and len(items) < limit:
            fp = files[pos]
            it = _make_item(pos, fp)
            pos += 1
            if t_col and t_val:
                cell = it["tags"].get(t_col)
                if cell is None or t_val not in str(cell).lower():
                    continue
            if q:
                if q not in it["id"].lower() and q not in it["text"].lower():
                    continue
            items.append(it)

        return {
            "ds_id": ds_id,
            "subset": subset,
            "split": split,
            "total_rows": total,
            "cursor": cursor,
            "next_cursor": pos,
            "scanned_to": pos,
            "has_more": pos < total,
            "tag_cols": tag_cols,
            "tag_values": tag_values,
            "items": items,
        }

    def _compute_split_sig(self, info: Dict[str, Any], subset: str, split: str) -> str:
        """Build a stable cache signature for a split based on file paths, sizes, and mtimes."""
        kind = info["kind"]
        if kind in {"jsonl_file", "jsonl_dir"}:
            p = self._resolve_jsonl_path(info["id"], split)
            st = p.stat()
            return f"jsonl|{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if kind == "wds_tar":
            tars = self._resolve_wds_tars(info["id"], subset, split)
            sig_parts = [f"{t.name}:{t.stat().st_size}:{t.stat().st_mtime_ns}" for t in tars[:64]]
            return f"wds|{info['path']}|{subset}|{split}|{len(tars)}|{'|'.join(sig_parts)}"
        if kind == "audio_dir":
            files = self._get_audio_dir_files(info["id"], split)
            sig_parts = [f"{f.name}:{f.stat().st_size}" for f in files[:32]]
            return f"audio_dir|{info['path']}|{split}|{len(files)}|{'|'.join(sig_parts)}"
        p = Path(info["path"]).resolve()
        split_dir = p / subset / split
        if split_dir.is_dir():
            files = sorted(list(split_dir.glob("*.parquet")) + list(split_dir.glob("*.arrow")))
            sig_parts = [f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files[:64]]
            return f"hf_dir|{split_dir}|{len(files)}|{'|'.join(sig_parts)}"
        if p.is_file():
            st = p.stat()
            return f"hf_file|{p}|{st.st_size}|{st.st_mtime_ns}"
        st = p.stat()
        return f"hf|{p}|{subset}|{split}|{st.st_mtime_ns}"

    def get_split_stats(
        self,
        *,
        ds_id: str,
        subset: str = "default",
        split: str = "train",
        force: bool = False,
    ) -> Dict[str, Any]:
        """Compute exact total_rows and exact total_seconds for a dataset split (no sampling).

        For massive WebDataset tar collections (>30 shards) without a cached result, returns
        immediately with shard count & disk size unless ``force=True``, avoiding NFS I/O stalls
        while the user is browsing.
        """
        key = (ds_id, subset, split)
        info = self.get_dataset_info(ds_id)
        sig = self._compute_split_sig(info, subset, split)

        with self._lock:
            cached = self._stats_cache.get(key)
            if cached is not None and cached.get("_sig") == sig:
                return {k: v for k, v in cached.items() if k != "_sig"}
            lock = self._stats_locks.setdefault(key, threading.Lock())

        with lock:
            with self._lock:
                cached = self._stats_cache.get(key)
                if cached is not None and cached.get("_sig") == sig:
                    return {k: v for k, v in cached.items() if k != "_sig"}

            # Check persistent disk cache
            disk_key = hashlib.sha1(sig.encode("utf-8")).hexdigest()
            disk_cache = _load_stats_disk_cache()
            disk_hit = disk_cache.get(disk_key)
            if isinstance(disk_hit, dict) and disk_hit.get("_sig") == sig:
                out = dict(disk_hit)
                out["ds_id"] = ds_id
                out["subset"] = subset
                out["split"] = split
                with self._lock:
                    self._stats_cache[key] = out
                return {k: v for k, v in out.items() if k != "_sig"}

            total_rows = 0
            counted_rows = 0
            total_seconds = 0.0
            source = "metadata"
            dur_keys = ("duration", "audio_duration", "dur", "length", "duration_sec")

            if info["kind"] in {"jsonl_file", "jsonl_dir"}:
                path = self._resolve_jsonl_path(ds_id, split)
                missing_dur_paths: List[Path] = []
                with path.open("rb") as f:
                    for raw in f:
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        total_rows += 1
                        dur_val: Optional[float] = None
                        for dk in dur_keys:
                            v = _parse_optional_float(obj.get(dk))
                            if v is not None and v > 0:
                                dur_val = v
                                break
                        if dur_val is None:
                            seg = _extract_segment_spec(obj)
                            if seg is not None and seg["end"] > seg["start"]:
                                dur_val = seg["end"] - seg["start"]
                        if dur_val is not None:
                            total_seconds += dur_val
                            counted_rows += 1
                        else:
                            try:
                                ap = self._resolve_jsonl_audio_path(ds_id, path, obj, total_rows - 1)
                                missing_dur_paths.append(ap)
                            except Exception:
                                pass

                if missing_dur_paths:
                    source = "audio_header" if counted_rows == 0 else "mixed"
                    # Deduplicate identical paths if multiple rows share a file (though segment rows already had dur)
                    unique_paths = list(dict.fromkeys(missing_dur_paths))
                    dur_by_path: Dict[Path, Optional[float]] = {}
                    with ThreadPoolExecutor(max_workers=8) as ex:
                        for ap, d_sec in zip(unique_paths, ex.map(_probe_audio_duration_fast, unique_paths)):
                            dur_by_path[ap] = d_sec
                    for ap in missing_dur_paths:
                        d_sec = dur_by_path.get(ap)
                        if d_sec is not None and d_sec > 0:
                            total_seconds += d_sec
                            counted_rows += 1
            elif info["kind"] == "wds_tar":
                tars = self._resolve_wds_tars(ds_id, subset, split)
                if not force and len(tars) > self._WDS_AUTO_STATS_MAX_SHARDS:
                    total_bytes = sum(t.stat().st_size for t in tars)
                    return {
                        "ds_id": ds_id,
                        "subset": subset,
                        "split": split,
                        "deferred": True,
                        "shard_count": len(tars),
                        "total_bytes": total_bytes,
                        "total_rows": None,
                        "counted_duration_rows": 0,
                        "total_seconds": 0.0,
                        "avg_seconds": 0.0,
                        "source": "deferred",
                    }

                def _stat_one_tar(tp: Path) -> Tuple[int, int, float]:
                    t_rows = 0
                    t_counted = 0
                    t_sec = 0.0
                    try:
                        with tp.open("rb") as fh:
                            for rec, _ in self._iter_wds_pairs_streaming(fh, 0):
                                t_rows += 1
                                dur_v: Optional[float] = None
                                if rec["json_offset"] >= 0 and rec["json_size"] > 0:
                                    fh.seek(rec["json_offset"])
                                    try:
                                        obj = json.loads(fh.read(rec["json_size"]).decode("utf-8", errors="ignore"))
                                        if isinstance(obj, dict):
                                            for dk in dur_keys:
                                                fv = _parse_optional_float(obj.get(dk))
                                                if fv is not None and fv > 0:
                                                    dur_v = fv
                                                    break
                                    except Exception:
                                        pass
                                if dur_v is None and rec["audio_offset"] >= 0 and rec["audio_size"] > 0:
                                    fh.seek(rec["audio_offset"])
                                    dur_v = _probe_duration_from_bytes(fh.read(rec["audio_size"]))
                                if dur_v is not None and dur_v > 0:
                                    t_sec += dur_v
                                    t_counted += 1
                    except Exception:
                        pass
                    return t_rows, t_counted, t_sec

                with ThreadPoolExecutor(max_workers=4) as ex:
                    for r_n, c_n, s_n in ex.map(_stat_one_tar, tars):
                        total_rows += r_n
                        counted_rows += c_n
                        total_seconds += s_n
            elif info["kind"] == "audio_dir":
                source = "audio_header"
                files = self._get_audio_dir_files(ds_id, split)
                total_rows = len(files)
                with ThreadPoolExecutor(max_workers=8) as ex:
                    for d_sec in ex.map(_probe_audio_duration_fast, files):
                        if d_sec is not None and d_sec > 0:
                            total_seconds += d_sec
                            counted_rows += 1
            else:
                entry = self._get_hf_split(ds_id, subset, split)
                ds = entry["ds"]
                total_rows = int(entry["total"])
                col_names = list(getattr(ds, "column_names", []) or [])
                dur_col = next((c for c in dur_keys if c in col_names), None)

                if dur_col is not None and total_rows > 0:
                    dur_ds = ds.select_columns([dur_col]) if hasattr(ds, "select_columns") else ds
                    for pos in range(0, total_rows, 8192):
                        vals = dur_ds[pos : min(total_rows, pos + 8192)][dur_col]
                        for v in vals:
                            fv = _parse_optional_float(v)
                            if fv is not None and fv > 0:
                                total_seconds += fv
                                counted_rows += 1
                else:
                    # Check explicit start/end timestamp columns before touching audio column
                    start_col = next((c for c in ("start", "start_time", "begin_time", "offset") if c in col_names), None)
                    end_col = next((c for c in ("end", "end_time", "stop_time") if c in col_names), None)
                    if start_col and end_col and total_rows > 0:
                        se_ds = ds.select_columns([start_col, end_col]) if hasattr(ds, "select_columns") else ds
                        for pos in range(0, total_rows, 8192):
                            batch = se_ds[pos : min(total_rows, pos + 8192)]
                            for sv, ev in zip(batch[start_col], batch[end_col]):
                                sf_v = _parse_optional_float(sv)
                                ef_v = _parse_optional_float(ev)
                                if sf_v is not None and ef_v is not None and ef_v > sf_v:
                                    total_seconds += ef_v - sf_v
                                    counted_rows += 1
                    elif entry["audio_col"] is not None and total_rows > 0:
                        source = "audio_header"
                        audio_col = entry["audio_col"]
                        audio_only_ds = entry.get("audio_only_ds")
                        if audio_only_ds is None:
                            audio_only_ds = ds.select_columns([audio_col]) if hasattr(ds, "select_columns") else ds
                            entry["audio_only_ds"] = audio_only_ds
                        disk_paths_to_probe: List[Path] = []
                        for pos in range(0, total_rows, 2048):
                            batch_vals = audio_only_ds[pos : min(total_rows, pos + 2048)][audio_col]
                            for av in batch_vals:
                                d_sec: Optional[float] = None
                                if isinstance(av, Mapping):
                                    raw_b = av.get("bytes")
                                    if raw_b is not None:
                                        d_sec = _probe_duration_from_bytes(bytes(raw_b))
                                    elif av.get("path"):
                                        p_cand = Path(str(av["path"]))
                                        if p_cand.is_file():
                                            disk_paths_to_probe.append(p_cand)
                                            continue
                                elif isinstance(av, (str, Path)):
                                    p_cand = Path(str(av))
                                    if p_cand.is_file():
                                        disk_paths_to_probe.append(p_cand)
                                        continue
                                if d_sec is not None and d_sec > 0:
                                    total_seconds += d_sec
                                    counted_rows += 1
                        if disk_paths_to_probe:
                            unique_paths = list(dict.fromkeys(disk_paths_to_probe))
                            dur_by_path = {}
                            with ThreadPoolExecutor(max_workers=8) as ex:
                                for ap, d_sec in zip(unique_paths, ex.map(_probe_audio_duration_fast, unique_paths)):
                                    dur_by_path[ap] = d_sec
                            for ap in disk_paths_to_probe:
                                d_sec = dur_by_path.get(ap)
                                if d_sec is not None and d_sec > 0:
                                    total_seconds += d_sec
                                    counted_rows += 1

            avg_seconds = (total_seconds / counted_rows) if counted_rows > 0 else 0.0
            res = {
                "_sig": sig,
                "ds_id": ds_id,
                "subset": subset,
                "split": split,
                "total_rows": total_rows,
                "counted_duration_rows": counted_rows,
                "total_seconds": round(total_seconds, 3),
                "avg_seconds": round(avg_seconds, 3),
                "source": source,
            }
            with self._lock:
                self._stats_cache[key] = res
            _save_stats_disk_cache_entry(disk_key, res)
            return {k: v for k, v in res.items() if k != "_sig"}

    def query_items(
        self,
        *,
        ds_id: str,
        subset: str = "default",
        split: str = "train",
        cursor: int = 0,
        limit: int = 20,
        query: str = "",
        tag_col: str = "",
        tag_val: str = "",
        random_sample: bool = False,
        max_scan: int = 25000,
    ) -> Dict[str, Any]:
        info = self.get_dataset_info(ds_id)
        limit = max(1, min(100, int(limit)))
        cursor = max(0, int(cursor))
        q = query.strip().lower()
        t_col = tag_col.strip()
        t_val = tag_val.strip().lower()

        if info["kind"] in {"jsonl_file", "jsonl_dir"}:
            return self._query_jsonl_items(
                ds_id=ds_id,
                subset=subset,
                split=split,
                cursor=cursor,
                limit=limit,
                q=q,
                t_col=t_col,
                t_val=t_val,
                random_sample=random_sample,
                max_scan=max_scan,
            )
        if info["kind"] == "wds_tar":
            return self._query_wds_items(
                ds_id=ds_id,
                subset=subset,
                split=split,
                cursor=cursor,
                limit=limit,
                q=q,
                t_col=t_col,
                t_val=t_val,
                random_sample=random_sample,
            )
        if info["kind"] == "audio_dir":
            return self._query_audio_dir_items(
                ds_id=ds_id,
                subset=subset,
                split=split,
                cursor=cursor,
                limit=limit,
                q=q,
                t_col=t_col,
                t_val=t_val,
                random_sample=random_sample,
            )

        entry = self._get_hf_split(ds_id, subset, split)
        ds = entry["ds"]
        total = entry["total"]
        id_col = entry["id_col"]
        text_col = entry["text_col"]
        tag_cols = entry["tag_cols"]
        non_audio_cols = entry["non_audio_cols"]
        class_label_maps = entry.get("class_label_maps") or {}

        def _decode_row_labels(row_obj: Mapping[str, Any]) -> Dict[str, Any]:
            if not class_label_maps:
                return dict(row_obj)
            out = dict(row_obj)
            for col_k, names_list in class_label_maps.items():
                v = out.get(col_k)
                if isinstance(v, int) and 0 <= v < len(names_list):
                    out[col_k] = names_list[v]
            return out

        # Drop audio column from projection so Arrow never touches audio bytes during browse/search!
        meta_ds = ds.select_columns(non_audio_cols) if non_audio_cols else ds

        items: List[Dict[str, Any]] = []
        scanned_to = cursor

        if random_sample and total > 0 and not q and not (t_col and t_val):
            k = min(limit, total)
            chosen = sorted(random.sample(range(total), k))
            batch = meta_ds.select(chosen)
            for idx_pos, row_idx in enumerate(chosen):
                items.append(
                    self._format_row_item(
                        row_idx=row_idx,
                        row=_decode_row_labels(batch[idx_pos]),
                        id_col=id_col,
                        text_col=text_col,
                        tag_cols=tag_cols,
                    )
                )
            scanned_to = total
            next_cursor = 0
            has_more = True
        elif not q and not (t_col and t_val):
            end = min(total, cursor + limit)
            if cursor < end:
                batch = meta_ds.select(range(cursor, end))
                for offset in range(end - cursor):
                    items.append(
                        self._format_row_item(
                            row_idx=cursor + offset,
                            row=_decode_row_labels(batch[offset]),
                            id_col=id_col,
                            text_col=text_col,
                            tag_cols=tag_cols,
                        )
                    )
            scanned_to = end
            next_cursor = end
            has_more = end < total
        else:
            # Global lazy chunked search starting from cursor: scans until `limit` matches are found
            # or the end of the dataset is reached (no artificial max_scan cutoff).
            chunk_size = 4096
            pos = cursor
            while pos < total and len(items) < limit:
                chunk_end = min(total, pos + chunk_size)
                chunk_cols = meta_ds[pos:chunk_end]
                n_chunk = chunk_end - pos
                for local_i in range(n_chunk):
                    if t_col and t_val:
                        cell = chunk_cols.get(t_col, [None] * n_chunk)[local_i]
                        cl_names = class_label_maps.get(t_col)
                        if cl_names and isinstance(cell, int) and 0 <= cell < len(cl_names):
                            cell = cl_names[cell]
                        if cell is None or t_val not in str(cell).lower():
                            continue
                    if q:
                        matched = False
                        for col_k, col_vals in chunk_cols.items():
                            v = col_vals[local_i]
                            cl_names = class_label_maps.get(col_k)
                            if cl_names and isinstance(v, int) and 0 <= v < len(cl_names):
                                v = cl_names[v]
                            if v is not None and q in str(v).lower():
                                matched = True
                                break
                        if not matched:
                            continue
                    row_dict = _decode_row_labels({c: chunk_cols[c][local_i] for c in chunk_cols})
                    items.append(
                        self._format_row_item(
                            row_idx=pos + local_i,
                            row=row_dict,
                            id_col=id_col,
                            text_col=text_col,
                            tag_cols=tag_cols,
                        )
                    )
                    if len(items) >= limit:
                        pos = pos + local_i + 1
                        break
                else:
                    pos = chunk_end
            scanned_to = pos
            next_cursor = pos
            has_more = pos < total

        return {
            "ds_id": ds_id,
            "subset": subset,
            "split": split,
            "total_rows": total,
            "cursor": cursor,
            "next_cursor": next_cursor,
            "scanned_to": scanned_to,
            "has_more": has_more,
            "tag_cols": tag_cols,
            "tag_values": entry["tag_values"],
            "items": items,
        }

    def _query_jsonl_items(
        self,
        *,
        ds_id: str,
        subset: str,
        split: str,
        cursor: int,
        limit: int,
        q: str,
        t_col: str,
        t_val: str,
        random_sample: bool,
        max_scan: int,
    ) -> Dict[str, Any]:
        path = self._resolve_jsonl_path(ds_id, split)
        meta = self._get_jsonl_meta(path)
        tag_cols = meta["tag_cols"]
        items: List[Dict[str, Any]] = []
        scanned_to = cursor
        has_more = False

        if random_sample and not q and not (t_col and t_val) and meta["file_size"] > 0:
            # O(1) random line sampling via random byte offsets
            seen_offsets = set()
            with path.open("rb") as f:
                for _ in range(limit * 4):
                    if len(items) >= limit:
                        break
                    pos = random.randint(0, max(0, meta["file_size"] - 1))
                    f.seek(pos)
                    if pos > 0:
                        f.readline()  # align to next full line
                    line_offset = f.tell()
                    raw = f.readline()
                    if not raw or line_offset in seen_offsets:
                        continue
                    seen_offsets.add(line_offset)
                    try:
                        obj = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    # Use byte offset as row_idx for O(1) audio seek later!
                    id_k = next((k for k in self._ID_PRIORITY if k in obj), "id")
                    text_k = next((k for k in self._TEXT_PRIORITY if k in obj), "text")
                    items.append(
                        self._format_row_item(
                            row_idx=line_offset,
                            row=obj,
                            id_col=id_k,
                            text_col=text_k,
                            tag_cols=tag_cols,
                        )
                    )
            return {
                "ds_id": ds_id,
                "subset": subset,
                "split": split,
                "total_rows": None,
                "cursor": 0,
                "next_cursor": 0,
                "scanned_to": len(items),
                "has_more": True,
                "tag_cols": tag_cols,
                "tag_values": meta["tag_values"],
                "items": items,
            }

        # Cursor is byte offset for JSONL -> instant O(1) seek, then scan globally until `limit` matches or EOF!
        scanned_lines = 0
        with path.open("rb") as f:
            f.seek(cursor)
            while len(items) < limit:
                line_offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                scanned_lines += 1
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                # Fast pre-filter before json.loads when no \u escapes are present
                if (q or (t_col and t_val)) and "\\u" not in line:
                    low_line = line.lower()
                    if q and q not in low_line:
                        continue
                    if t_col and t_val and t_val not in low_line:
                        continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if t_col and t_val:
                    cell = obj.get(t_col)
                    if cell is None or t_val not in str(cell).lower():
                        continue
                if q:
                    if not any(q in str(v).lower() for v in obj.values() if v is not None):
                        continue
                id_k = next((k for k in self._ID_PRIORITY if k in obj), "id")
                text_k = next((k for k in self._TEXT_PRIORITY if k in obj), "text")
                items.append(
                    self._format_row_item(
                        row_idx=line_offset,
                        row=obj,
                        id_col=id_k,
                        text_col=text_k,
                        tag_cols=tag_cols,
                    )
                )
            next_cursor = f.tell()
            has_more = next_cursor < meta["file_size"]

        return {
            "ds_id": ds_id,
            "subset": subset,
            "split": split,
            "total_rows": None,
            "cursor": cursor,
            "next_cursor": next_cursor,
            "scanned_to": scanned_lines,
            "has_more": has_more,
            "tag_cols": tag_cols,
            "tag_values": meta["tag_values"],
            "items": items,
        }

    def _resolve_jsonl_audio_path(
        self,
        ds_id: str,
        jsonl_path: Path,
        obj: Mapping[str, Any],
        row_idx: int,
    ) -> Path:
        audio_raw: Any = None
        for k in self._JSONL_AUDIO_KEYS:
            v = obj.get(k)
            if v:
                audio_raw = v
                break
        if isinstance(audio_raw, Mapping):
            audio_raw = audio_raw.get("path") or audio_raw.get("filepath") or audio_raw.get("filename")
        if not audio_raw:
            raise FileNotFoundError(
                f"No audio path field ({', '.join(self._JSONL_AUDIO_KEYS[:6])}, ...) in JSONL row at offset {row_idx}"
            )

        raw_str = str(audio_raw).strip()
        ap = Path(raw_str)
        if ap.is_file():
            return ap

        # Try prefix-sharded layout too (e.g. "1001_32680_36230.wav" -> "<base>/1001/1001_32680_36230.wav")
        prefix = ap.name.split("_", 1)[0] if "_" in ap.name else ""

        def _try_base(base: Path) -> Optional[Path]:
            cand = base / ap
            if cand.is_file():
                return cand
            if prefix:
                cand2 = base / prefix / ap.name
                if cand2.is_file():
                    return cand2
            return None

        # 1. Fast path: previously resolved base dir for this dataset
        cached_base = self._jsonl_audio_dir_cache.get(ds_id)
        if cached_base is not None:
            hit = _try_base(cached_base)
            if hit is not None:
                return hit

        # 2. Build ordered candidate base directories (bounded, O(1) stat checks)
        bases: List[Path] = []
        if self.audio_root is not None:
            bases.append(self.audio_root)
        p_dir = jsonl_path.parent
        p_parent = p_dir.parent
        bases.append(p_dir)
        if p_parent != p_dir:
            bases.append(p_parent)

        common_subs = ("wav", "wavs", "audio", "audios", "clips", "data", "flac", "mp3", "train", "dev", "test")
        for root in (p_dir, p_parent):
            for sub in common_subs:
                d = root / sub
                if d.is_dir():
                    bases.append(d)
        # Also check any direct subdirectory of jsonl_path.parent (e.g. WSC-Train/wsc_wavs)
        try:
            for child in sorted(p_dir.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    bases.append(child)
        except OSError:
            pass

        seen: set = set()
        for base in bases:
            if base in seen:
                continue
            seen.add(base)
            hit = _try_base(base)
            if hit is not None:
                self._jsonl_audio_dir_cache[ds_id] = base
                return hit

        raise FileNotFoundError(
            f"Audio file '{raw_str}' not found under {p_dir} (or wav/audio/prefix subdirs)."
        )

    def _read_jsonl_audio_from_zip(
        self,
        ds_id: str,
        jsonl_path: Path,
        obj: Mapping[str, Any],
    ) -> Optional[Tuple[bytes, str, str]]:
        """Zero-extraction fallback: read audio directly from sibling *.zip (e.g. WenetSpeech-Chuan.zip)."""
        audio_raw: Any = None
        for k in self._JSONL_AUDIO_KEYS:
            v = obj.get(k)
            if v:
                audio_raw = v
                break
        if isinstance(audio_raw, Mapping):
            audio_raw = audio_raw.get("path") or audio_raw.get("filepath") or audio_raw.get("filename")
        if not audio_raw:
            return None
        raw_str = str(audio_raw).strip().replace("\\", "/")
        base_name = Path(raw_str).name

        with self._lock:
            zmap = self._jsonl_zip_index_cache.get(ds_id)
        if zmap is None:
            zmap = {}
            zip_dirs = [jsonl_path.parent]
            if jsonl_path.parent.parent != jsonl_path.parent:
                zip_dirs.append(jsonl_path.parent.parent)
            for zd in zip_dirs:
                for zp in sorted(zd.glob("*.zip")):
                    try:
                        with zipfile.ZipFile(zp, "r") as zf:
                            for name in zf.namelist():
                                if name.endswith("/"):
                                    continue
                                norm_name = name.lstrip("./")
                                zmap.setdefault(norm_name, (zp, name))
                                bn = Path(norm_name).name
                                zmap.setdefault(bn, (zp, name))
                    except Exception:
                        continue
            with self._lock:
                self._jsonl_zip_index_cache[ds_id] = zmap

        hit = zmap.get(raw_str.lstrip("./")) or zmap.get(base_name)
        if hit is None:
            return None
        zp, member_name = hit
        with zipfile.ZipFile(zp, "r") as zf:
            data = zf.read(member_name)
        mime, _ = _detect_audio_mime_and_ext(data, base_name)
        return data, mime, base_name

    def get_audio_source(
        self,
        *,
        ds_id: str,
        subset: str = "default",
        split: str = "train",
        row_idx: int,
        mode: str = "auto",
    ) -> Dict[str, Any]:
        """Resolve audio for a dataset row as either in-memory bytes or a disk-streamed file.

        - ``mode="segment"`` (or ``mode="auto"`` when row has ``start``/``end`` timestamps):
          performs zero-copy seek into the source file and returns only ``[start, end]`` as mono WAV.
        - ``mode="full"`` (or ``mode="auto"`` without timestamps):
          if the backing disk file exceeds ``_STREAM_FILE_THRESHOLD_BYTES`` (4 MB), returns a
          ``{"kind": "file", ...}`` descriptor for direct disk-backed HTTP 206 Range streaming
          without loading the full file into memory.
        """
        norm_mode = mode if mode in {"auto", "segment", "full"} else "auto"
        cache_key = (ds_id, subset, split, int(row_idx), norm_mode)
        with self._lock:
            cached = self._audio_cache.get(cache_key)
            if cached is not None:
                self._audio_cache.move_to_end(cache_key)
                data, mime, fname = cached
                return {"kind": "bytes", "data": data, "mime": mime, "fname": fname}

        info = self.get_dataset_info(ds_id)
        result: Optional[Tuple[bytes, str, str]] = None

        if info["kind"] in {"jsonl_file", "jsonl_dir"}:
            path = self._resolve_jsonl_path(ds_id, split)
            with path.open("rb") as f:
                f.seek(int(row_idx))
                raw = f.readline()
            if not raw:
                raise FileNotFoundError(f"JSONL offset {row_idx} out of bounds in {path}")
            obj = json.loads(raw.decode("utf-8"))
            try:
                ap = self._resolve_jsonl_audio_path(ds_id, path, obj, row_idx)
            except FileNotFoundError:
                zip_res = self._read_jsonl_audio_from_zip(ds_id, path, obj)
                if zip_res is not None:
                    result = zip_res
                    ap = None
                else:
                    raise
            if ap is not None:
                seg = _extract_segment_spec(obj)
                if seg is not None and norm_mode in {"auto", "segment"}:
                    result = _extract_segment_wav(ap, seg["start"], seg["end"], seg.get("channel"))
                else:
                    file_size = ap.stat().st_size
                    if file_size > _STREAM_FILE_THRESHOLD_BYTES or norm_mode == "full":
                        with ap.open("rb") as af:
                            head = af.read(64)
                        mime, _ = _detect_audio_mime_and_ext(head, ap.name)
                        return {
                            "kind": "file",
                            "path": ap,
                            "size": file_size,
                            "mime": mime,
                            "fname": ap.name,
                        }
                    data = ap.read_bytes()
                    mime, _ = _detect_audio_mime_and_ext(data, ap.name)
                    result = (data, mime, ap.name)
        elif info["kind"] == "wds_tar":
            tars = self._resolve_wds_tars(ds_id, subset, split)
            tar_idx, hdr_block = divmod(int(row_idx), self._WDS_BLOCK_STRIDE)
            if not (0 <= tar_idx < len(tars)):
                raise FileNotFoundError(f"Tar shard index {tar_idx} out of range (len={len(tars)}).")
            tp = tars[tar_idx]
            hdr_pos = hdr_block * 512
            with tp.open("rb") as fh:
                parsed = self._read_one_tar_header(fh, hdr_pos)
                if parsed is None:
                    raise FileNotFoundError(f"Tar header not found at block {hdr_block} in {tp.name}")
                mname, data_offset, data_size, _, _ = parsed
                fh.seek(data_offset)
                data = fh.read(data_size)
            fname = Path(mname).name or f"sample_{hdr_block}.mp3"
            mime, _ = _detect_audio_mime_and_ext(data, fname)
            result = (data, mime, fname)
        elif info["kind"] == "audio_dir":
            files = self._get_audio_dir_files(ds_id, split)
            if not (0 <= int(row_idx) < len(files)):
                raise FileNotFoundError(f"Audio index {row_idx} out of range (len={len(files)}).")
            ap = files[int(row_idx)]
            file_size = ap.stat().st_size
            if file_size > _STREAM_FILE_THRESHOLD_BYTES:
                with ap.open("rb") as af:
                    head = af.read(64)
                mime, _ = _detect_audio_mime_and_ext(head, ap.name)
                return {
                    "kind": "file",
                    "path": ap,
                    "size": file_size,
                    "mime": mime,
                    "fname": ap.name,
                }
            data = ap.read_bytes()
            mime, _ = _detect_audio_mime_and_ext(data, ap.name)
            result = (data, mime, ap.name)
        else:
            entry = self._get_hf_split(ds_id, subset, split)
            ds = entry["ds"]
            audio_col = entry["audio_col"]
            if audio_col is None:
                raise FileNotFoundError(f"No audio column in dataset '{ds_id}'.")
            if not (0 <= row_idx < len(ds)):
                raise FileNotFoundError(f"Row index {row_idx} out of range (len={len(ds)}).")
            audio_only_ds = entry.get("audio_only_ds")
            if audio_only_ds is None:
                audio_only_ds = ds.select_columns([audio_col]) if hasattr(ds, "select_columns") else ds
                entry["audio_only_ds"] = audio_only_ds
            audio_val = audio_only_ds[row_idx].get(audio_col)
            if isinstance(audio_val, Mapping):
                raw_bytes = audio_val.get("bytes")
                hint_path = audio_val.get("path")
                if raw_bytes is not None:
                    data = bytes(raw_bytes)
                    mime, ext = _detect_audio_mime_and_ext(data, hint_path)
                    fname = Path(hint_path).name if hint_path else f"row_{row_idx}{ext}"
                    result = (data, mime, fname)
                elif hint_path and Path(str(hint_path)).is_file():
                    ap = Path(str(hint_path))
                    file_size = ap.stat().st_size
                    if file_size > _STREAM_FILE_THRESHOLD_BYTES:
                        with ap.open("rb") as af:
                            head = af.read(64)
                        mime, _ = _detect_audio_mime_and_ext(head, ap.name)
                        return {
                            "kind": "file",
                            "path": ap,
                            "size": file_size,
                            "mime": mime,
                            "fname": ap.name,
                        }
                    data = ap.read_bytes()
                    mime, _ = _detect_audio_mime_and_ext(data, ap.name)
                    result = (data, mime, ap.name)
                elif audio_val.get("array") is not None:
                    import soundfile as sf

                    buf = io.BytesIO()
                    sf.write(
                        buf,
                        audio_val["array"],
                        int(audio_val.get("sampling_rate", 16000)),
                        format="WAV",
                    )
                    result = (buf.getvalue(), "audio/wav", f"row_{row_idx}.wav")
            elif isinstance(audio_val, (str, Path)) and Path(str(audio_val)).is_file():
                ap = Path(str(audio_val))
                file_size = ap.stat().st_size
                if file_size > _STREAM_FILE_THRESHOLD_BYTES:
                    with ap.open("rb") as af:
                        head = af.read(64)
                    mime, _ = _detect_audio_mime_and_ext(head, ap.name)
                    return {
                        "kind": "file",
                        "path": ap,
                        "size": file_size,
                        "mime": mime,
                        "fname": ap.name,
                    }
                data = ap.read_bytes()
                mime, _ = _detect_audio_mime_and_ext(data, ap.name)
                result = (data, mime, ap.name)

        if result is None:
            raise FileNotFoundError(f"Unable to load audio for {ds_id}/{subset}/{split} row {row_idx}.")

        if self._audio_cache_size > 0 and len(result[0]) <= _STREAM_FILE_THRESHOLD_BYTES:
            with self._lock:
                self._audio_cache[cache_key] = result
                self._audio_cache.move_to_end(cache_key)
                while len(self._audio_cache) > self._audio_cache_size:
                    self._audio_cache.popitem(last=False)
        data, mime, fname = result
        return {"kind": "bytes", "data": data, "mime": mime, "fname": fname}

    def get_audio_bytes(
        self,
        *,
        ds_id: str,
        subset: str = "default",
        split: str = "train",
        row_idx: int,
        mode: str = "auto",
    ) -> Tuple[bytes, str, str]:
        src = self.get_audio_source(
            ds_id=ds_id, subset=subset, split=split, row_idx=row_idx, mode=mode
        )
        if src["kind"] == "file":
            return Path(src["path"]).read_bytes(), src["mime"], src["fname"]
        return src["data"], src["mime"], src["fname"]


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ASR 评测结果浏览器 & 音频试听器</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
      --good: #22c55e; --warn: #f59e0b; --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 20px;
    }
    .container { max-width: 1320px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 16px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 20px; font-weight: 600; }
    .meta { font-size: 13px; color: var(--muted); }
    .run-bar {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      background: #172033; padding: 14px; border-radius: 10px;
      border: 1px solid var(--border); margin-bottom: 12px;
    }
    .run-bar label { font-size: 13px; font-weight: 600; color: var(--accent); white-space: nowrap; }
    .run-filter-wrap {
      position: relative; display: flex; align-items: center; min-width: 220px; flex: 0 1 280px;
    }
    #runFilterInput { width: 100%; padding-right: 30px; }
    .run-filter-clear {
      position: absolute; right: 6px; background: transparent; color: var(--muted);
      border: none; padding: 2px 6px; font-size: 15px; line-height: 1; cursor: pointer;
      display: none;
    }
    .run-filter-clear.visible { display: inline-block; }
    .run-filter-clear:hover { color: var(--text); opacity: 1; }
    #runSelect { flex: 1; min-width: 300px; font-weight: 500; }
    .run-count {
      font-size: 12px; color: var(--muted); white-space: nowrap;
      background: #0f172a; border: 1px solid var(--border);
      padding: 4px 8px; border-radius: 999px;
    }
    .stats-strip {
      display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px;
    }
    .stat-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 8px;
      padding: 8px 14px; min-width: 120px; transition: border-color 0.15s, background 0.15s;
    }
    .stat-card.clickable { cursor: pointer; }
    .stat-card.clickable:hover { border-color: var(--accent); background: rgba(56,189,248,0.08); }
    .stat-card.clickable.active { border-color: var(--accent); background: rgba(56,189,248,0.16); }
    .stat-card .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .stat-card .v { font-size: 16px; font-weight: 700; margin-top: 2px; }
    .controls {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      background: var(--card); padding: 14px; border-radius: 10px;
      border: 1px solid var(--border); margin-bottom: 16px;
    }
    input[type="text"], select {
      background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 8px 12px; font-size: 14px; outline: none;
    }
    input[type="text"]:focus, select:focus { border-color: var(--accent); }
    #searchInput { flex: 1; min-width: 260px; }
    button {
      background: var(--accent); color: #0f172a; border: none; border-radius: 6px;
      padding: 8px 14px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    button.secondary { background: #334155; color: var(--text); font-weight: 500; }
    button:hover { opacity: 0.9; }
    button:disabled { opacity: 0.4; cursor: not-allowed; }
    .player-bar {
      position: sticky; top: 10px; z-index: 20;
      background: #0b1324; border: 1px solid var(--accent); border-radius: 10px;
      padding: 12px 16px; margin-bottom: 16px; display: none;
      box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .player-bar.active { display: block; }
    .player-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 8px; flex-wrap: wrap; }
    .player-title { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 0; }
    .player-status {
      display: none; align-items: center; gap: 6px; font-size: 12px; font-weight: 600;
      padding: 3px 10px; border-radius: 999px; white-space: nowrap;
    }
    .player-status.visible { display: inline-flex; }
    .player-status.loading { background: rgba(56,189,248,0.18); color: var(--accent); }
    .player-status.ready { background: rgba(34,197,94,0.18); color: #4ade80; }
    .player-status.error { background: rgba(239,68,68,0.18); color: #f87171; }
    .player-texts { font-size: 14px; line-height: 1.6; margin-bottom: 8px; }
    .player-texts .label { color: var(--muted); font-size: 12px; margin-right: 6px; }
    .player-err { color: #f87171; font-size: 12px; margin-top: 6px; display: none; }
    audio { width: 100%; height: 38px; }
    .wave-wrap {
      position: relative; width: 100%; height: 74px; margin-bottom: 8px;
      background: #070d1a; border: 1px solid #1e293b; border-radius: 8px;
      overflow: hidden; cursor: pointer; user-select: none;
    }
    .wave-wrap:hover { border-color: #334155; }
    .wave-canvas { width: 100%; height: 100%; display: block; }
    .wave-overlay {
      position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
      gap: 8px; font-size: 12px; color: var(--muted); background: rgba(7,13,26,0.65);
      pointer-events: none;
    }
    .wave-overlay.visible { display: flex; }
    .wave-time {
      position: absolute; top: 5px; right: 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px; color: #cbd5e1; background: rgba(15,23,42,0.82);
      padding: 2px 7px; border-radius: 999px; border: 1px solid rgba(56,189,248,0.25);
      pointer-events: none;
    }
    .spinner {
      display: inline-block; width: 13px; height: 13px;
      border: 2px solid rgba(56,189,248,0.28); border-top-color: var(--accent);
      border-radius: 50%; animation: spin 0.75s linear infinite; vertical-align: middle;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .loading-banner {
      display: none; align-items: center; justify-content: center; gap: 10px;
      background: rgba(56,189,248,0.1); border: 1px solid rgba(56,189,248,0.35);
      color: var(--accent); border-radius: 10px; padding: 12px 16px;
      margin-bottom: 12px; font-size: 14px; font-weight: 500;
    }
    .loading-banner.visible { display: flex; }
    .list { display: flex; flex-direction: column; gap: 10px; transition: opacity 0.15s; }
    .list.loading { opacity: 0.45; pointer-events: none; }
    .play-btn { padding: 4px 10px; font-size: 12px; display: inline-flex; align-items: center; gap: 5px; }
    .play-btn.loading { background: #1e3a5f; color: var(--accent); }
    .play-btn.playing { background: rgba(34,197,94,0.22); color: #4ade80; }
    .item {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 16px; transition: border-color 0.15s;
    }
    .item:hover { border-color: #475569; }
    .item.playing { border-color: var(--accent); }
    .item-top {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 8px; margin-bottom: 8px;
    }
    .id-text { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; color: var(--accent); word-break: break-all; }
    .badges { display: flex; gap: 8px; align-items: center; font-size: 12px; }
    .badge { padding: 2px 8px; border-radius: 999px; font-weight: 600; }
    .badge.good { background: rgba(34,197,94,0.18); color: #4ade80; }
    .badge.warn { background: rgba(245,158,11,0.18); color: #fbbf24; }
    .badge.bad { background: rgba(239,68,68,0.18); color: #f87171; }
    .badge.dur { background: #334155; color: #cbd5e1; }
    .badge.err-fr { background: rgba(168,85,247,0.2); color: #c084fc; }
    .badge.err-fa { background: rgba(244,63,94,0.2); color: #fb7185; }
    .text-row { font-size: 14px; line-height: 1.55; margin: 4px 0; word-break: break-word; }
    .text-row .tag {
      display: inline-block; width: 42px; font-size: 12px; font-weight: 600;
      color: var(--muted);
    }
    .ref-val { color: #e2e8f0; }
    .pred-val { color: #fde68a; }
    .pagination {
      display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 10px;
      margin-top: 18px; font-size: 14px; color: var(--muted);
    }
    .page-jump {
      display: inline-flex; align-items: center; gap: 6px; margin-left: 6px;
    }
    .page-jump input {
      width: 68px; min-width: 0; padding: 6px 8px; text-align: center; font-size: 13px;
    }
    .empty { text-align: center; padding: 48px; color: var(--muted); }
    a.dl { color: var(--muted); font-size: 12px; text-decoration: none; border: 1px solid var(--border); padding: 4px 8px; border-radius: 6px; }
    a.dl:hover { color: var(--text); border-color: var(--text); }
    .tab-bar {
      display: flex; gap: 8px; margin-bottom: 16px; border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }
    .tab-btn {
      background: #172033; color: var(--muted); border: 1px solid var(--border);
      border-radius: 8px; padding: 9px 18px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    .tab-btn:hover { color: var(--text); border-color: #475569; }
    .tab-btn.active {
      background: var(--accent); color: #0f172a; border-color: var(--accent);
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .ds-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
    .ds-tag-pill {
      font-size: 11px; padding: 2px 8px; border-radius: 999px;
      background: rgba(56,189,248,0.12); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.25);
      cursor: pointer;
    }
    .ds-tag-pill:hover { background: rgba(56,189,248,0.25); }
    .load-more-wrap {
      display: flex; justify-content: center; align-items: center; gap: 14px;
      margin-top: 18px; font-size: 13px; color: var(--muted);
    }
    .raw-json-box {
      margin-top: 8px; border-top: 1px dashed rgba(148, 163, 184, 0.2); padding-top: 6px;
    }
    .raw-json-box summary {
      cursor: pointer; font-size: 12px; color: var(--muted); user-select: none;
      list-style: none; display: inline-flex; align-items: center; gap: 5px;
    }
    .raw-json-box summary::-webkit-details-marker { display: none; }
    .raw-json-box summary::before {
      content: "▸"; display: inline-block; transition: transform 0.15s; font-size: 11px;
    }
    .raw-json-box[open] summary::before { transform: rotate(90deg); }
    .raw-json-box summary:hover { color: var(--accent); }
    .raw-json-body {
      margin-top: 6px; background: #070d1a; border: 1px solid #1e293b; border-radius: 6px;
      padding: 8px 10px; position: relative;
    }
    .raw-json-copy {
      position: absolute; top: 6px; right: 8px; padding: 2px 8px; font-size: 11px;
      background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 4px; cursor: pointer;
    }
    .raw-json-copy:hover { border-color: var(--accent); color: var(--accent); }
    .raw-json-pre {
      margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px; line-height: 1.5; color: #cbd5e1;
      white-space: pre-wrap; word-break: break-word; max-height: 260px; overflow: auto;
      padding-right: 60px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>🎧 ASR 数据集 & 评测结果音频试听器</h1>
        <div class="meta" id="summaryMeta">就绪</div>
      </div>
      <div class="meta" id="countMeta"></div>
    </header>

    <div class="tab-bar">
      <button id="tabBtnDataset" class="tab-btn active" type="button" onclick="switchTab('dataset')">📂 数据集浏览器（懒加载试听）</button>
      <button id="tabBtnEval" class="tab-btn" type="button" onclick="switchTab('eval')">📊 评测结果对比 & 试听</button>
    </div>

    <!-- ===================== 第一栏：Dataset 懒加载浏览器 ===================== -->
    <div id="tabPanelDataset" class="tab-panel active">
      <div class="run-bar">
        <label for="dsSelect">数据集</label>
        <div class="run-filter-wrap">
          <input id="dsFilterInput" type="text" placeholder="搜索筛选数据集目录（空格分隔多关键词）..." autocomplete="off" />
          <button id="dsFilterClear" class="run-filter-clear" type="button" title="清空筛选 (Esc)" onclick="clearDsFilter()">×</button>
        </div>
        <select id="dsSelect" style="min-width:190px; flex:1;"></select>
        <span id="dsFilterCount" class="run-count"></span>
        <label for="dsSubsetSelect">子集 / 语种</label>
        <select id="dsSubsetSelect" style="min-width:120px;"></select>
        <label for="dsSplitSelect">分片 (Split)</label>
        <select id="dsSplitSelect" style="min-width:120px;"></select>
        <button id="dsRefreshBtn" class="secondary" type="button" onclick="loadDatasetList(true)">🔄 刷新</button>
      </div>

      <div id="dsStatsStrip" class="stats-strip"></div>

      <div class="controls">
        <select id="dsTagColSelect" style="min-width:140px;">
          <option value="">全部标签列</option>
        </select>
        <input id="dsTagValInput" type="text" list="dsTagValDatalist" placeholder="标签值筛选（如 en / FEMALE / accent）..." style="min-width:180px;" />
        <datalist id="dsTagValDatalist"></datalist>
        <input id="dsQueryInput" type="text" placeholder="关键词懒加载搜索（文本 / ID），回车搜索..." style="flex:1; min-width:220px;" />
        <button type="button" onclick="dsSearch(true, false)">🔍 搜索</button>
        <button class="secondary" type="button" onclick="dsSearch(true, true)">🎲 随机 20 条</button>
        <button class="secondary" type="button" onclick="dsReset()">重置</button>
      </div>

      <div id="dsPlayerBar" class="player-bar">
        <div class="player-head">
          <div class="player-title">
            <span class="id-text" id="dsPlayerId"></span>
            <span id="dsPlayerStatus" class="player-status"></span>
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <button id="dsModeToggleBtn" class="secondary" style="display:none; padding:4px 10px; font-size:12px;" type="button" onclick="dsTogglePlayMode()"></button>
            <a id="dsPlayerDownload" class="dl" href="#" download>下载音频</a>
            <button class="secondary" style="padding:4px 10px; font-size:12px;" onclick="dsClosePlayer()">关闭</button>
          </div>
        </div>
        <div class="player-texts">
          <div><span class="label">TXT:</span><span id="dsPlayerText" class="ref-val"></span></div>
          <div id="dsPlayerTags" class="ds-tags"></div>
        </div>
        <div class="wave-wrap" id="dsWaveWrap" title="点击或拖动波形可跳转播放进度">
          <canvas class="wave-canvas" id="dsWaveCanvas"></canvas>
          <div class="wave-overlay" id="dsWaveOverlay"><span class="spinner"></span><span>正在绘制波形...</span></div>
          <div class="wave-time" id="dsWaveTime">0:00.00 / 0:00.00</div>
        </div>
        <audio id="dsAudioPlayer" controls preload="auto"></audio>
        <div id="dsPlayerErr" class="player-err"></div>
      </div>

      <div id="dsLoading" class="loading-banner">
        <span class="spinner"></span>
        <span id="dsLoadingText">正在懒加载数据...</span>
      </div>
      <div id="dsList" class="list"></div>
      <div id="dsLoadMoreWrap" class="load-more-wrap"></div>
    </div>

    <!-- ===================== 第二栏：评测结果浏览器（与原版完全一致） ===================== -->
    <div id="tabPanelEval" class="tab-panel">
      <div class="run-bar">
        <label for="runSelect">评测结果目录</label>
        <div class="run-filter-wrap">
          <input id="runFilterInput" type="text" placeholder="搜索筛选目录（空格分隔多关键词）..." autocomplete="off" />
          <button id="runFilterClear" class="run-filter-clear" type="button" title="清空筛选 (Esc)" onclick="clearRunFilter()">×</button>
        </div>
        <select id="runSelect"></select>
        <span id="runFilterCount" class="run-count"></span>
        <button id="refreshRunsBtn" class="secondary" onclick="loadRuns(true)">🔄 刷新目录</button>
      </div>

      <div id="statsStrip" class="stats-strip"></div>

      <div class="controls">
        <input id="searchInput" type="text" placeholder="输入样本 ID（如 BAC009S0770W0259）、参考文本或预测文本，回车搜索..." />
        <select id="errorTypeSelect" style="display:none;" title="按 TS-ASR 错误类型筛选"></select>
        <select id="sortSelect">
          <option value="score_desc">错误率从高到低 (Badcases 优先)</option>
          <option value="score_asc">错误率从低到高 (最好优先)</option>
          <option value="id_asc">按样本 ID 排序</option>
          <option value="dur_desc">按音频时长从长到短</option>
        </select>
        <button onclick="doSearch(1)">搜索</button>
        <button class="secondary" onclick="resetSearch()">重置</button>
      </div>

      <div id="playerBar" class="player-bar">
        <div class="player-head">
          <div class="player-title">
            <span class="id-text" id="playerId"></span>
            <span id="playerStatus" class="player-status"></span>
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <a id="playerDownload" class="dl" href="#" download>下载音频</a>
            <button class="secondary" style="padding:4px 10px; font-size:12px;" onclick="closePlayer()">关闭</button>
          </div>
        </div>
        <div class="player-texts">
          <div><span class="label">REF:</span><span id="playerRef" class="ref-val"></span></div>
          <div><span class="label">PRD:</span><span id="playerPred" class="pred-val"></span></div>
        </div>
        <div class="wave-wrap" id="evalWaveWrap" title="点击或拖动波形可跳转播放进度">
          <canvas class="wave-canvas" id="evalWaveCanvas"></canvas>
          <div class="wave-overlay" id="evalWaveOverlay"><span class="spinner"></span><span>正在绘制波形...</span></div>
          <div class="wave-time" id="evalWaveTime">0:00.00 / 0:00.00</div>
        </div>
        <audio id="audioPlayer" controls preload="auto"></audio>
        <div id="playerErr" class="player-err"></div>
      </div>

      <div id="listLoading" class="loading-banner">
        <span class="spinner"></span>
        <span id="listLoadingText">正在加载评测结果...</span>
      </div>
      <div id="list" class="list"></div>
      <div id="pagination" class="pagination"></div>
    </div>
  </div>

  <script>
    let allRuns = [];
    let filteredRuns = [];
    let currentRunId = "";
    let currentPage = 1;
    let totalPages = 1;
    let currentEvalItems = [];
    let currentPlayingId = null;
    let audioLoadState = "idle"; // "idle" | "loading" | "playing" | "ready" | "error"
    let audioLoadStartMs = 0;
    let activeSearchController = null;
    let searchSeq = 0;

    function esc(str) {
      return String(str ?? "").replace(/[&<>"']/g, s => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[s]));
    }

    function getRawJsonTarget(sourceKind, idx) {
      if (sourceKind === "ds") {
        const it = dsCurrentItems[idx];
        return it ? (it.raw_meta || it) : null;
      }
      return currentEvalItems[idx] || null;
    }

    function renderRawJsonBox(detailsEl, sourceKind, idx) {
      if (!detailsEl || !detailsEl.open) return;
      const pre = detailsEl.querySelector(".raw-json-pre");
      if (!pre || pre.dataset.rendered === "1") return;
      const obj = getRawJsonTarget(sourceKind, idx);
      pre.textContent = obj ? JSON.stringify(obj, null, 2) : "{}";
      pre.dataset.rendered = "1";
    }

    function copyRawJson(btn, sourceKind, idx) {
      const obj = getRawJsonTarget(sourceKind, idx);
      const txt = obj ? JSON.stringify(obj, null, 2) : "{}";
      const done = () => {
        const prev = btn.textContent;
        btn.textContent = "✓ 已复制";
        setTimeout(() => { btn.textContent = prev; }, 1200);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).then(done).catch(() => {});
      } else {
        const ta = document.createElement("textarea");
        ta.value = txt;
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); done(); } catch (_) {}
        document.body.removeChild(ta);
      }
    }

    // ===================== Shared Audio Waveform Viewer (Web Audio API + Canvas) =====================
    let sharedAudioCtx = null;
    function getSharedAudioCtx() {
      if (!sharedAudioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) sharedAudioCtx = new AC();
      }
      return sharedAudioCtx;
    }

    function formatWaveTime(sec) {
      if (!Number.isFinite(sec) || sec < 0) return "0:00.00";
      const m = Math.floor(sec / 60);
      const s = sec - m * 60;
      return `${m}:${s < 10 ? "0" : ""}${s.toFixed(2)}`;
    }

    function createWaveformController({ wrapId, canvasId, overlayId, timeId, audioId }) {
      const wrap = document.getElementById(wrapId);
      const canvas = document.getElementById(canvasId);
      const overlay = document.getElementById(overlayId);
      const timeEl = document.getElementById(timeId);
      const audio = document.getElementById(audioId);

      let peaks = null; // Float32Array of normalized [0..1] bar heights
      let decodedDuration = 0;
      let loadSeq = 0;
      let abortCtrl = null;
      let rafId = null;
      let hoverRatio = null;
      let isDragging = false;

      function setOverlay(show, text = "正在绘制波形...", withSpinner = true) {
        if (!overlay) return;
        overlay.classList.toggle("visible", show);
        if (show) {
          overlay.innerHTML = withSpinner
            ? `<span class="spinner"></span><span>${esc(text)}</span>`
            : `<span>${esc(text)}</span>`;
        }
      }

      function getDuration() {
        const ad = audio && Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 0;
        return ad || decodedDuration || 0;
      }

      function updateTimeBadge() {
        if (!timeEl) return;
        const dur = getDuration();
        const cur = (hoverRatio !== null && dur > 0) ? hoverRatio * dur : (audio ? audio.currentTime : 0);
        const prefix = hoverRatio !== null ? "⌖ " : "";
        timeEl.textContent = `${prefix}${formatWaveTime(cur)} / ${formatWaveTime(dur)}`;
      }

      function draw() {
        if (!canvas || !wrap) return;
        const rect = wrap.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const dpr = window.devicePixelRatio || 1;
        const w = Math.floor(rect.width * dpr);
        const h = Math.floor(rect.height * dpr);
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, w, h);

        // Center baseline
        const midY = h / 2;
        ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
        ctx.lineWidth = Math.max(1, dpr);
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(w, midY);
        ctx.stroke();

        const dur = getDuration();
        const cur = audio ? (audio.currentTime || 0) : 0;
        const progress = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;

        if (peaks && peaks.length) {
          const n = peaks.length;
          const step = w / n;
          const barW = Math.max(1.2 * dpr, step * 0.68);
          const maxBarH = h * 0.84;

          for (let i = 0; i < n; i++) {
            const x = i * step + (step - barW) / 2;
            const barRatio = (i + 0.5) / n;
            const amp = peaks[i];
            const barH = Math.max(2 * dpr, amp * maxBarH);
            const y = midY - barH / 2;
            if (barRatio <= progress) {
              ctx.fillStyle = "#38bdf8";
            } else if (hoverRatio !== null && barRatio <= hoverRatio) {
              ctx.fillStyle = "rgba(125, 211, 252, 0.42)";
            } else {
              ctx.fillStyle = "#334155";
            }
            ctx.fillRect(x, y, barW, barH);
          }
        }

        // Playhead line
        if (dur > 0) {
          const px = progress * w;
          ctx.strokeStyle = "#e0f2fe";
          ctx.lineWidth = Math.max(1.5, 1.5 * dpr);
          ctx.beginPath();
          ctx.moveTo(px, 0);
          ctx.lineTo(px, h);
          ctx.stroke();
        }

        // Hover guideline
        if (hoverRatio !== null) {
          const hx = hoverRatio * w;
          ctx.strokeStyle = "rgba(253, 230, 138, 0.65)";
          ctx.lineWidth = Math.max(1, dpr);
          ctx.beginPath();
          ctx.moveTo(hx, 0);
          ctx.lineTo(hx, h);
          ctx.stroke();
        }
        updateTimeBadge();
      }

      function stopLoop() {
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }

      function startLoop() {
        stopLoop();
        const tick = () => {
          draw();
          if (audio && !audio.paused && !audio.ended) {
            rafId = requestAnimationFrame(tick);
          } else {
            rafId = null;
          }
        };
        rafId = requestAnimationFrame(tick);
      }

      function seekFromClientX(clientX) {
        const dur = getDuration();
        if (!wrap || !audio || dur <= 0) return;
        const rect = wrap.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        audio.currentTime = ratio * dur;
        draw();
      }

      if (wrap) {
        wrap.addEventListener("pointerdown", e => {
          isDragging = true;
          try { wrap.setPointerCapture(e.pointerId); } catch (_) {}
          seekFromClientX(e.clientX);
        });
        wrap.addEventListener("pointermove", e => {
          const rect = wrap.getBoundingClientRect();
          if (rect.width > 0) {
            hoverRatio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          }
          if (isDragging) {
            seekFromClientX(e.clientX);
          } else {
            draw();
          }
        });
        wrap.addEventListener("pointerup", e => {
          isDragging = false;
          try { wrap.releasePointerCapture(e.pointerId); } catch (_) {}
        });
        wrap.addEventListener("pointerleave", () => {
          isDragging = false;
          hoverRatio = null;
          draw();
        });
      }

      if (audio) {
        audio.addEventListener("play", startLoop);
        audio.addEventListener("playing", startLoop);
        audio.addEventListener("pause", () => { stopLoop(); draw(); });
        audio.addEventListener("ended", () => { stopLoop(); draw(); });
        audio.addEventListener("timeupdate", draw);
        audio.addEventListener("seeked", draw);
        audio.addEventListener("loadedmetadata", draw);
      }
      window.addEventListener("resize", draw);

      function setPeaks(newPeaks, dur) {
        loadSeq++;
        peaks = newPeaks;
        decodedDuration = dur || 0;
        hoverRatio = null;
        setOverlay(false);
        draw();
        if (audio && !audio.paused && !audio.ended) startLoop();
      }

      function showLoading(msg = "正在加载音频并绘制波形...", withSpinner = true) {
        loadSeq++;
        peaks = null;
        decodedDuration = 0;
        hoverRatio = null;
        setOverlay(true, msg, withSpinner);
        draw();
      }

      async function loadFromBuffer(buf, onDecoded = null) {
        const seq = ++loadSeq;
        peaks = null;
        decodedDuration = 0;
        hoverRatio = null;
        setOverlay(true, "正在绘制波形...", true);
        draw();

        // Fast path (<0.3ms): direct PCM WAV peak extraction without decodeAudioData!
        const wavRes = tryExtractWavPeaks(buf, 260);
        if (wavRes) {
          if (seq !== loadSeq) return;
          peaks = wavRes.peaks;
          decodedDuration = wavRes.duration || 0;
          setOverlay(false);
          draw();
          if (audio && !audio.paused && !audio.ended) startLoop();
          if (onDecoded) onDecoded(peaks, decodedDuration);
          return;
        }

        // Fallback for compressed audio (FLAC / MP3 / OGG) using Web Audio API
        try {
          const ctx = getSharedAudioCtx();
          if (!ctx) {
            setOverlay(true, "当前浏览器不支持 Web Audio 波形", false);
            return;
          }
          const audioBuf = await ctx.decodeAudioData(buf.slice(0));
          if (seq !== loadSeq) return;

          const dur = audioBuf.duration || 0;
          const ch0 = audioBuf.getChannelData(0);
          const numBars = 260;
          const blockSize = Math.max(1, Math.floor(ch0.length / numBars));
          const rawPeaks = new Float32Array(numBars);
          let maxVal = 0;
          for (let i = 0; i < numBars; i++) {
            const start = i * blockSize;
            const end = Math.min(ch0.length, start + blockSize);
            let peak = 0;
            const stride = Math.max(1, Math.floor((end - start) / 128));
            for (let j = start; j < end; j += stride) {
              const v = Math.abs(ch0[j]);
              if (v > peak) peak = v;
            }
            rawPeaks[i] = peak;
            if (peak > maxVal) maxVal = peak;
          }
          const norm = maxVal > 1e-4 ? maxVal : 1;
          for (let i = 0; i < numBars; i++) rawPeaks[i] /= norm;
          peaks = rawPeaks;
          decodedDuration = dur;
          setOverlay(false);
          draw();
          if (audio && !audio.paused && !audio.ended) startLoop();
          if (onDecoded) onDecoded(peaks, decodedDuration);
        } catch (err) {
          if (seq !== loadSeq) return;
          setOverlay(true, "暂不支持该音频波形预览", false);
        }
      }

      function clear() {
        loadSeq++;
        if (abortCtrl) abortCtrl.abort();
        stopLoop();
        peaks = null;
        decodedDuration = 0;
        hoverRatio = null;
        setOverlay(false);
        draw();
      }

      return { setPeaks, showLoading, loadFromBuffer, clear, draw };
    }

    // Zero-decode fast PCM WAV peak extractor (<0.3ms for typical ASR utterances)
    function tryExtractWavPeaks(buf, numBars = 260) {
      if (!buf || buf.byteLength < 44) return null;
      const view = new DataView(buf);
      // "RIFF" ... "WAVE"
      if (view.getUint32(0, false) !== 0x52494646 || view.getUint32(8, false) !== 0x57415645) {
        return null;
      }
      let offset = 12;
      let audioFormat = 0, numChannels = 0, sampleRate = 0, bitsPerSample = 0;
      let dataOffset = -1, dataSize = 0;
      while (offset + 8 <= buf.byteLength) {
        const chunkId = view.getUint32(offset, false);
        const chunkSize = view.getUint32(offset + 4, true);
        offset += 8;
        if (chunkId === 0x666d7420) { // "fmt "
          if (offset + 16 > buf.byteLength) return null;
          audioFormat = view.getUint16(offset, true);
          numChannels = view.getUint16(offset + 2, true);
          sampleRate = view.getUint32(offset + 4, true);
          bitsPerSample = view.getUint16(offset + 14, true);
        } else if (chunkId === 0x64617461) { // "data"
          dataOffset = offset;
          dataSize = Math.min(chunkSize, buf.byteLength - offset);
          break;
        }
        offset += chunkSize + (chunkSize & 1);
      }
      if (dataOffset < 0 || dataSize <= 0 || numChannels <= 0 || sampleRate <= 0) return null;
      if (!((audioFormat === 1 && (bitsPerSample === 16 || bitsPerSample === 8)) || (audioFormat === 3 && bitsPerSample === 32))) {
        return null;
      }
      const bytesPerSample = bitsPerSample >> 3;
      const frameStride = bytesPerSample * numChannels;
      const totalFrames = Math.floor(dataSize / frameStride);
      if (totalFrames <= 0) return null;

      const duration = totalFrames / sampleRate;
      const rawPeaks = new Float32Array(numBars);
      const framesPerBar = Math.max(1, totalFrames / numBars);
      let maxVal = 0;

      for (let i = 0; i < numBars; i++) {
        const fStart = Math.floor(i * framesPerBar);
        const fEnd = Math.min(totalFrames, Math.max(fStart + 1, Math.floor((i + 1) * framesPerBar)));
        const step = Math.max(1, Math.floor((fEnd - fStart) / 96));
        let peak = 0;
        for (let f = fStart; f < fEnd; f += step) {
          const bytePos = dataOffset + f * frameStride;
          let v = 0;
          if (audioFormat === 1 && bitsPerSample === 16) {
            v = Math.abs(view.getInt16(bytePos, true)) / 32768;
          } else if (audioFormat === 1 && bitsPerSample === 8) {
            v = Math.abs(view.getUint8(bytePos) - 128) / 128;
          } else if (audioFormat === 3 && bitsPerSample === 32) {
            v = Math.abs(view.getFloat32(bytePos, true));
          }
          if (v > peak) peak = v;
        }
        rawPeaks[i] = peak;
        if (peak > maxVal) maxVal = peak;
      }
      const norm = maxVal > 1e-4 ? maxVal : 1;
      for (let i = 0; i < numBars; i++) rawPeaks[i] /= norm;
      return { peaks: rawPeaks, duration };
    }

    // Frontend LRU audio + waveform cache (0ms instant replay, single-fetch shared with <audio>)
    const AUDIO_CACHE_MAX = 32;
    const audioAssetCache = new Map(); // url -> { blobUrl, peaks, duration }
    function getCachedAudioAsset(url) {
      const hit = audioAssetCache.get(url);
      if (hit) {
        audioAssetCache.delete(url);
        audioAssetCache.set(url, hit);
      }
      return hit || null;
    }
    function putCachedAudioAsset(url, entry) {
      if (audioAssetCache.has(url)) audioAssetCache.delete(url);
      audioAssetCache.set(url, entry);
      while (audioAssetCache.size > AUDIO_CACHE_MAX) {
        const oldestKey = audioAssetCache.keys().next().value;
        const oldestVal = audioAssetCache.get(oldestKey);
        audioAssetCache.delete(oldestKey);
        if (oldestVal && oldestVal.blobUrl) {
          try { URL.revokeObjectURL(oldestVal.blobUrl); } catch (_) {}
        }
      }
    }

    const evalAudioFetchRef = { ctrl: null };
    const dsAudioFetchRef = { ctrl: null };

    function playStreamDirectly({ url, audioEl, waveCtrl, fetchRef, seekTo = 0, isStillCurrent, onError }) {
      if (fetchRef.ctrl) {
        fetchRef.ctrl.abort();
        fetchRef.ctrl = null;
      }
      if (waveCtrl) {
        waveCtrl.clear();
        if (waveCtrl.showLoading) {
          waveCtrl.showLoading("流式边下边播模式（自动低码率压缩，可直接拖动进度条）", false);
        }
      }
      audioEl.preload = "auto";
      if (seekTo > 0) {
        // Wait for metadata and seek BEFORE calling play() so we don't waste bandwidth
        // downloading & playing from 0s before jumping to seekTo.
        const onMeta = () => {
          audioEl.removeEventListener("loadedmetadata", onMeta);
          if (!isStillCurrent()) return;
          try {
            if (Number.isFinite(audioEl.duration) && seekTo < audioEl.duration) {
              audioEl.currentTime = seekTo;
            }
          } catch (_) {}
          audioEl.play().catch(() => {});
        };
        audioEl.addEventListener("loadedmetadata", onMeta);
        audioEl.src = url;
        audioEl.load();
      } else {
        audioEl.src = url;
        audioEl.load();
        audioEl.play().catch(() => {});
      }
    }

    async function fetchAudioOnceAndPlay({ url, audioEl, waveCtrl, fetchRef, isStillCurrent, onError }) {
      if (fetchRef.ctrl) {
        fetchRef.ctrl.abort();
        fetchRef.ctrl = null;
      }
      const cached = getCachedAudioAsset(url);
      if (cached) {
        if (cached.peaks) waveCtrl.setPeaks(cached.peaks, cached.duration);
        audioEl.src = cached.blobUrl;
        audioEl.load();
        audioEl.play().catch(() => {});
        return;
      }

      const ctrl = new AbortController();
      fetchRef.ctrl = ctrl;
      waveCtrl.showLoading("正在下载音频...");

      try {
        const resp = await fetch(url, { signal: ctrl.signal });
        if (!resp.ok) {
          let msg = resp.statusText;
          try {
            const j = await resp.json();
            if (j && j.error) msg = j.error;
          } catch (_) {}
          throw new Error(msg);
        }
        const isStream = resp.headers.get("X-Audio-Stream") === "1";
        const contentLen = parseInt(resp.headers.get("Content-Length") || "0", 10);
        if (isStream || contentLen > 4 * 1024 * 1024) {
          // Large file: abort full-buffer download immediately and hand off to native HTTP 206 streaming!
          ctrl.abort();
          if (!isStillCurrent()) return;
          playStreamDirectly({ url, audioEl, waveCtrl, fetchRef, isStillCurrent, onError });
          return;
        }
        const contentType = resp.headers.get("Content-Type") || "audio/wav";
        const peaksHeader = resp.headers.get("X-Wave-Peaks");
        const durHeader = resp.headers.get("X-Wave-Duration");
        const buf = await resp.arrayBuffer();
        if (!isStillCurrent()) return;

        const blobUrl = URL.createObjectURL(new Blob([buf], { type: contentType }));
        const cacheEntry = { blobUrl, peaks: null, duration: 0 };
        putCachedAudioAsset(url, cacheEntry);

        audioEl.src = blobUrl;
        audioEl.load();
        audioEl.play().catch(() => {});

        // Fastest path (0.05ms): use server-precomputed waveform peaks from X-Wave-Peaks header!
        if (peaksHeader) {
          try {
            const bin = atob(peaksHeader);
            const arr = new Float32Array(bin.length);
            for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i) / 255.0;
            const dur = durHeader ? parseFloat(durHeader) : 0;
            cacheEntry.peaks = arr;
            cacheEntry.duration = Number.isFinite(dur) ? dur : 0;
            waveCtrl.setPeaks(arr, cacheEntry.duration);
            return;
          } catch (_) {}
        }

        waveCtrl.loadFromBuffer(buf, (peaks, duration) => {
          cacheEntry.peaks = peaks;
          cacheEntry.duration = duration;
        });
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (!isStillCurrent()) return;
        waveCtrl.clear();
        if (onError) onError(err.message || String(err));
      }
    }

    const evalWave = createWaveformController({
      wrapId: "evalWaveWrap",
      canvasId: "evalWaveCanvas",
      overlayId: "evalWaveOverlay",
      timeId: "evalWaveTime",
      audioId: "audioPlayer",
    });
    const dsWave = createWaveformController({
      wrapId: "dsWaveWrap",
      canvasId: "dsWaveCanvas",
      overlayId: "dsWaveOverlay",
      timeId: "dsWaveTime",
      audioId: "dsAudioPlayer",
    });

    function scoreClass(score) {
      if (score <= 0.1) return "good";
      if (score <= 0.5) return "warn";
      return "bad";
    }

    function formatRunOption(run) {
      const parts = [run.name];
      const info = [];
      if (run.metric_name && run.primary_score !== null && run.primary_score !== undefined) {
        const val = run.metric_name === "bleu"
          ? Number(run.primary_score).toFixed(2)
          : (Number(run.primary_score) * 100).toFixed(2) + "%";
        info.push(`${run.metric_name.toUpperCase()}: ${val}`);
      }
      if (run.text_normalizer) info.push(run.text_normalizer);
      if (run.num_samples) info.push(`${run.num_samples}条`);
      if (info.length) parts.push(`[${info.join(" | ")}]`);
      return parts.join("  ");
    }

    function resetErrorTypeFilterUI() {
      const sel = document.getElementById("errorTypeSelect");
      if (!sel) return;
      sel.value = "";
      sel.style.display = "none";
      sel.innerHTML = "";
    }

    function syncErrorTypeFilter(isTsAsr, errorCounts, activeFilter) {
      const sel = document.getElementById("errorTypeSelect");
      if (!sel) return;
      if (!isTsAsr) {
        resetErrorTypeFilterUI();
        return;
      }
      const c = errorCounts || {};
      const opts = [
        ["", `全部类型 (${c.all ?? 0})`],
        ["non_empty_error", `Non-Empty 错误 (${c.non_empty_error ?? 0})`],
        ["high_error", `└ 严重错误 high_error (${c.high_error ?? 0})`],
        ["minor_error", `└ 轻微错误 minor_error (${c.minor_error ?? 0})`],
        ["false_rejection", `漏拒 false_rejection / FRR (${c.false_rejection ?? 0})`],
        ["false_alarm", `误报 false_alarm / FAR (${c.false_alarm ?? 0})`],
        ["non_empty", `全部 Non-Empty 正样本 (${c.non_empty ?? 0})`],
        ["ok", `完全正确 ok (${c.ok ?? 0})`],
      ];
      sel.innerHTML = opts.map(([val, label]) => `<option value="${esc(val)}">${esc(label)}</option>`).join("");
      sel.value = activeFilter || "";
      sel.style.display = "";
    }

    function toggleTsErrorFilter(filterVal) {
      const sel = document.getElementById("errorTypeSelect");
      if (!sel || sel.style.display === "none") return;
      sel.value = sel.value === filterVal ? "" : filterVal;
      doSearch(1);
    }

    function errTypeBadgeClass(errType) {
      if (errType === "high_error") return "bad";
      if (errType === "minor_error") return "warn";
      if (errType === "false_rejection") return "err-fr";
      if (errType === "false_alarm") return "err-fa";
      if (errType === "ok") return "good";
      return "dur";
    }

    function renderStats(summary, isTsAsr = false, activeErrorType = "") {
      const el = document.getElementById("statsStrip");
      const m = (summary && summary.metrics) || {};
      const metricName = (summary && summary.metric_name) || "";
      if (!metricName && !Object.keys(m).length) {
        el.innerHTML = "";
        return;
      }
      // Each card: { k, v, filter?, title? }
      const cards = [];
      if (metricName && m[metricName] !== undefined) {
        const val = metricName === "bleu"
          ? Number(m[metricName]).toFixed(2)
          : (Number(m[metricName]) * 100).toFixed(2) + "%";
        cards.push({ k: metricName.toUpperCase(), v: val });
      }
      if (isTsAsr) {
        if (m.non_empty_cer !== undefined) {
          cards.push({
            k: "NON_EMPTY_CER",
            v: (Number(m.non_empty_cer) * 100).toFixed(2) + "%",
            filter: "non_empty_error",
            title: "点击筛选 Non-Empty 错误样本 (high_error + minor_error)",
          });
        } else if (m.non_empty_wer !== undefined) {
          cards.push({
            k: "NON_EMPTY_WER",
            v: (Number(m.non_empty_wer) * 100).toFixed(2) + "%",
            filter: "non_empty_error",
            title: "点击筛选 Non-Empty 错误样本 (high_error + minor_error)",
          });
        }
        if (m.frr !== undefined) {
          cards.push({
            k: "FRR 漏拒",
            v: (Number(m.frr) * 100).toFixed(2) + "%",
            filter: "false_rejection",
            title: "点击筛选漏拒 (false_rejection) 样本",
          });
        }
        if (m.rr !== undefined) {
          cards.push({ k: "RR 拒识", v: (Number(m.rr) * 100).toFixed(2) + "%" });
        }
        if (m.far !== undefined) {
          cards.push({
            k: "FAR 误报",
            v: (Number(m.far) * 100).toFixed(2) + "%",
            filter: "false_alarm",
            title: "点击筛选误报 (false_alarm) 样本",
          });
        }
      }
      if (m.sub_rate !== undefined) cards.push({ k: "SUB 替换", v: (m.sub_rate * 100).toFixed(2) + "%" });
      if (m.del_rate !== undefined) cards.push({ k: "DEL 删除", v: (m.del_rate * 100).toFixed(2) + "%" });
      if (m.ins_rate !== undefined) cards.push({ k: "INS 插入", v: (m.ins_rate * 100).toFixed(2) + "%" });
      if (summary.text_normalizer) cards.push({ k: "Normalizer", v: summary.text_normalizer });
      if (summary.num_samples !== undefined) cards.push({ k: "样本数", v: summary.num_samples });
      if (summary.effective_system_rtf !== undefined) {
        cards.push({ k: "有效 RTF", v: Number(summary.effective_system_rtf).toFixed(4) });
      }
      el.innerHTML = cards.map(c => {
        if (c.filter) {
          const act = activeErrorType === c.filter ? " active" : "";
          return `
            <div class="stat-card clickable${act}" title="${esc(c.title || "")}" onclick="toggleTsErrorFilter('${esc(c.filter)}')">
              <div class="k">${esc(c.k)}</div>
              <div class="v">${esc(c.v)}</div>
            </div>`;
        }
        return `
          <div class="stat-card">
            <div class="k">${esc(c.k)}</div>
            <div class="v">${esc(c.v)}</div>
          </div>`;
      }).join("");
    }

    function getRunSearchText(run) {
      return [
        run.name,
        run.id,
        run.results_path,
        run.metric_name,
        run.text_normalizer,
        formatRunOption(run),
      ].filter(Boolean).join(" ").toLowerCase();
    }

    function clearRunFilter() {
      const input = document.getElementById("runFilterInput");
      input.value = "";
      applyRunFilter(false);
      input.focus();
    }

    function applyRunFilter(forceReload = false) {
      const input = document.getElementById("runFilterInput");
      const clearBtn = document.getElementById("runFilterClear");
      const select = document.getElementById("runSelect");
      const countEl = document.getElementById("runFilterCount");

      const rawQuery = input ? input.value : "";
      if (clearBtn) clearBtn.classList.toggle("visible", rawQuery.length > 0);

      const tokens = rawQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
      filteredRuns = tokens.length
        ? allRuns.filter(r => {
            const hay = getRunSearchText(r);
            return tokens.every(tok => hay.includes(tok));
          })
        : allRuns.slice();

      if (countEl) {
        if (!allRuns.length) {
          countEl.textContent = "0 个目录";
        } else if (tokens.length) {
          countEl.textContent = `匹配 ${filteredRuns.length} / ${allRuns.length}`;
        } else {
          countEl.textContent = `共 ${allRuns.length} 个目录`;
        }
      }

      if (!allRuns.length) {
        select.disabled = true;
        select.innerHTML = '<option value="">未发现任何评测结果目录 (eval_results.jsonl)</option>';
        currentRunId = "";
        closePlayer();
        resetErrorTypeFilterUI();
        document.getElementById("summaryMeta").textContent = "目录为空";
        document.getElementById("countMeta").textContent = "";
        document.getElementById("statsStrip").innerHTML = "";
        document.getElementById("list").innerHTML = '<div class="empty">当前目录下未找到包含 eval_results.jsonl 的评测结果目录。</div>';
        document.getElementById("pagination").innerHTML = "";
        return;
      }

      if (!filteredRuns.length) {
        select.disabled = true;
        select.innerHTML = `<option value="">未匹配到符合 "${esc(rawQuery.trim())}" 的评测目录</option>`;
        currentRunId = "";
        closePlayer();
        resetErrorTypeFilterUI();
        document.getElementById("summaryMeta").textContent = "无匹配的评测目录";
        document.getElementById("countMeta").textContent = "";
        document.getElementById("statsStrip").innerHTML = "";
        document.getElementById("list").innerHTML = '<div class="empty">未匹配到评测结果目录，请调整搜索关键词或清空筛选。</div>';
        document.getElementById("pagination").innerHTML = "";
        return;
      }

      select.disabled = false;
      const prevId = currentRunId;
      select.innerHTML = filteredRuns.map(r => `<option value="${esc(r.id)}">${esc(formatRunOption(r))}</option>`).join("");
      if (prevId && filteredRuns.some(r => r.id === prevId)) {
        select.value = prevId;
      } else {
        select.value = filteredRuns[0].id;
      }

      const nextId = select.value;
      const changed = nextId !== prevId;
      currentRunId = nextId;
      if (changed) {
        closePlayer();
        resetErrorTypeFilterUI();
      }
      if (changed || forceReload) {
        doSearch(1);
      }
    }

    function setListLoading(isLoading, message = "正在加载评测结果...") {
      const banner = document.getElementById("listLoading");
      const textEl = document.getElementById("listLoadingText");
      const listEl = document.getElementById("list");
      if (textEl) textEl.textContent = message;
      if (banner) banner.classList.toggle("visible", isLoading);
      if (listEl) listEl.classList.toggle("loading", isLoading);
    }

    function setPlayerStatus(state, text = "") {
      audioLoadState = state;
      const el = document.getElementById("playerStatus");
      if (el) {
        if (!text || state === "idle") {
          el.className = "player-status";
          el.innerHTML = "";
        } else if (state === "loading") {
          el.className = "player-status visible loading";
          el.innerHTML = `<span class="spinner"></span><span>${esc(text)}</span>`;
        } else if (state === "playing" || state === "ready") {
          el.className = "player-status visible ready";
          el.textContent = text;
        } else {
          el.className = "player-status visible error";
          el.textContent = text;
        }
      }
      syncPlayButtons();
    }

    let currentPlayingMode = "auto";

    function syncPlayButtons() {
      document.querySelectorAll("#list .item").forEach(el => {
        const isCurrent = el.dataset.id === currentPlayingId;
        el.classList.toggle("playing", isCurrent);
        el.querySelectorAll(".play-btn").forEach(btn => {
          const btnMode = btn.dataset.audioMode || "auto";
          const idleLabel = btn.dataset.idleLabel || "▶ 试听";
          const isThisBtn = isCurrent && (btnMode === currentPlayingMode || (btnMode === "auto" && currentPlayingMode === "auto"));
          btn.classList.remove("loading", "playing");
          if (isThisBtn && audioLoadState === "loading") {
            btn.classList.add("loading");
            btn.innerHTML = '<span class="spinner"></span> 加载中...';
          } else if (isThisBtn && audioLoadState === "playing") {
            btn.classList.add("playing");
            btn.textContent = "🔊 播放中";
          } else {
            btn.textContent = idleLabel;
          }
        });
      });
    }

    async function loadRuns(refresh = false) {
      const btn = document.getElementById("refreshRunsBtn");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "⏳ 刷新中...";
      }
      setListLoading(true, refresh ? "正在刷新评测结果目录..." : "正在扫描评测结果目录...");
      try {
        const resp = await fetch(`/api/runs${refresh ? "?refresh=1" : ""}`);
        const data = await resp.json();
        allRuns = data.runs || [];
        applyRunFilter(true);
      } catch (err) {
        setListLoading(false);
        document.getElementById("summaryMeta").textContent = "加载评测目录失败";
        document.getElementById("list").innerHTML = `<div class="empty">加载评测目录失败：${esc(err.message || err)}</div>`;
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "🔄 刷新目录";
        }
      }
    }

    function bindAudioEvents() {
      const player = document.getElementById("audioPlayer");
      player.addEventListener("loadstart", () => {
        if (!currentPlayingId) return;
        setPlayerStatus("loading", "正在加载音频...");
      });
      player.addEventListener("waiting", () => {
        if (!currentPlayingId) return;
        setPlayerStatus("loading", "正在缓冲音频...");
      });
      player.addEventListener("canplay", () => {
        if (!currentPlayingId) return;
        const elapsed = audioLoadStartMs ? ((performance.now() - audioLoadStartMs) / 1000).toFixed(2) : null;
        if (player.paused) {
          setPlayerStatus("ready", elapsed ? `已就绪 (${elapsed}s)` : "已就绪");
        } else {
          setPlayerStatus("playing", elapsed ? `播放中 (${elapsed}s)` : "播放中");
        }
      });
      player.addEventListener("playing", () => {
        if (!currentPlayingId) return;
        const elapsed = audioLoadStartMs ? ((performance.now() - audioLoadStartMs) / 1000).toFixed(2) : null;
        audioLoadStartMs = 0;
        setPlayerStatus("playing", elapsed ? `播放中 (${elapsed}s)` : "播放中");
      });
      player.addEventListener("pause", () => {
        if (!currentPlayingId || audioLoadState === "loading" || audioLoadState === "error") return;
        setPlayerStatus("ready", "已暂停");
      });
      player.addEventListener("ended", () => {
        if (!currentPlayingId) return;
        setPlayerStatus("ready", "播放完成");
      });
    }

    function playEvalItemByIdx(idx, audioMode = "auto") {
      const item = currentEvalItems[idx];
      if (!item) return;
      playItem(item.id, item.reference || "", item.prediction || "", audioMode);
    }

    function playItem(id, refText, predText, audioMode = "auto") {
      currentPlayingId = id;
      currentPlayingMode = audioMode || "auto";
      audioLoadStartMs = performance.now();
      const bar = document.getElementById("playerBar");
      const player = document.getElementById("audioPlayer");
      const errEl = document.getElementById("playerErr");
      errEl.style.display = "none";
      errEl.textContent = "";

      const modeParam = currentPlayingMode !== "auto" ? `&mode=${encodeURIComponent(currentPlayingMode)}` : "";
      const url = `/api/audio?run=${encodeURIComponent(currentRunId)}&id=${encodeURIComponent(id)}${modeParam}`;
      const modeLabelMap = { ref: " [参考语音]", mix: " [待识别语音]" };
      const modeTag = modeLabelMap[currentPlayingMode] || "";
      document.getElementById("playerId").textContent = `[${currentRunId}]  ${id}${modeTag}`;
      document.getElementById("playerRef").textContent = refText;
      document.getElementById("playerPred").textContent = predText;
      document.getElementById("playerDownload").href = url + "&download=1";
      bar.classList.add("active");
      setPlayerStatus("loading", "正在加载音频...");

      player.onerror = () => {
        if (currentPlayingId !== id) return;
        setPlayerStatus("error", "播放失败");
      };
      fetchAudioOnceAndPlay({
        url,
        audioEl: player,
        waveCtrl: evalWave,
        fetchRef: evalAudioFetchRef,
        isStillCurrent: () => currentPlayingId === id && currentPlayingMode === (audioMode || "auto"),
        onError: msg => {
          setPlayerStatus("error", "加载失败");
          errEl.textContent = "音频加载失败：" + msg;
          errEl.style.display = "block";
        },
      });
    }

    function closePlayer() {
      if (evalAudioFetchRef.ctrl) {
        evalAudioFetchRef.ctrl.abort();
        evalAudioFetchRef.ctrl = null;
      }
      const player = document.getElementById("audioPlayer");
      player.pause();
      player.removeAttribute("src");
      player.load();
      evalWave.clear();
      document.getElementById("playerBar").classList.remove("active");
      currentPlayingId = null;
      audioLoadStartMs = 0;
      setPlayerStatus("idle", "");
    }

    function resetSearch() {
      document.getElementById("searchInput").value = "";
      document.getElementById("sortSelect").value = "score_desc";
      const errSel = document.getElementById("errorTypeSelect");
      if (errSel) errSel.value = "";
      doSearch(1);
    }

    async function doSearch(page = 1) {
      if (!currentRunId) {
        setListLoading(false);
        return;
      }
      if (activeSearchController) {
        activeSearchController.abort();
      }
      const controller = new AbortController();
      activeSearchController = controller;
      const seq = ++searchSeq;

      currentPage = page;
      const q = document.getElementById("searchInput").value;
      const sort = document.getElementById("sortSelect").value;
      const errSel = document.getElementById("errorTypeSelect");
      const errorType = (errSel && errSel.style.display !== "none") ? errSel.value : "";
      setListLoading(true, `正在加载 [${currentRunId}] 的评测结果...`);
      document.getElementById("summaryMeta").textContent = `正在加载目录: ${currentRunId} ...`;

      let data;
      try {
        const errParam = errorType ? `&error_type=${encodeURIComponent(errorType)}` : "";
        const resp = await fetch(
          `/api/records?run=${encodeURIComponent(currentRunId)}&q=${encodeURIComponent(q)}&sort=${encodeURIComponent(sort)}${errParam}&page=${page}&page_size=30`,
          { signal: controller.signal }
        );
        data = await resp.json();
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (seq === searchSeq) {
          setListLoading(false);
          document.getElementById("summaryMeta").textContent = `加载失败: ${currentRunId}`;
          document.getElementById("list").innerHTML = `<div class="empty">加载失败：${esc(err.message || err)}</div>`;
        }
        return;
      }
      if (seq !== searchSeq) return;
      setListLoading(false);

      if (data.error) {
        document.getElementById("list").innerHTML = `<div class="empty">${esc(data.error)}</div>`;
        return;
      }

      totalPages = data.total_pages;
      document.getElementById("summaryMeta").textContent = `当前文件: ${data.results_path}`;
      document.getElementById("countMeta").textContent = `匹配 ${data.total} / 共 ${data.total_all} 条`;
      const isTsAsr = Boolean(data.is_ts_asr);
      syncErrorTypeFilter(isTsAsr, data.error_counts || {}, data.error_type || "");
      renderStats(data.summary, isTsAsr, data.error_type || "");

      currentEvalItems = data.items || [];
      const listEl = document.getElementById("list");
      if (!currentEvalItems.length) {
        listEl.innerHTML = '<div class="empty">未找到匹配的样本，请检查筛选条件、ID 或关键字。</div>';
      } else {
        listEl.innerHTML = currentEvalItems.map((item, idx) => {
          const score = Number(item.sample_score || 0);
          const dur = Number(item.duration || 0).toFixed(2);
          const isPlaying = item.id === currentPlayingId ? " playing" : "";
          const audioUrl = `/api/audio?run=${encodeURIComponent(currentRunId)}&id=${encodeURIComponent(item.id)}`;
          const hasRef = Boolean(item.metadata && item.metadata.ref_audio_path);
          const errBadge = item.error_type
            ? `<span class="badge ${errTypeBadgeClass(item.error_type)}">${esc(item.error_type)}</span>`
            : "";
          const playButtons = hasRef
            ? `<button type="button" class="play-btn" data-audio-mode="ref" data-idle-label="▶ 参考语音" onclick="playEvalItemByIdx(${idx}, 'ref')">▶ 参考语音</button>
               <button type="button" class="play-btn" data-audio-mode="mix" data-idle-label="▶ 待识别语音" onclick="playEvalItemByIdx(${idx}, 'mix')">▶ 待识别语音</button>`
            : `<button type="button" class="play-btn" data-audio-mode="auto" data-idle-label="▶ 试听" onclick="playEvalItemByIdx(${idx}, 'auto')">▶ 试听</button>`;
          const dlUrl = hasRef ? `${audioUrl}&mode=mix&download=1` : `${audioUrl}&download=1`;
          return `
            <div class="item${isPlaying}" data-id="${esc(item.id)}">
              <div class="item-top">
                <span class="id-text">${esc(item.id)}</span>
                <div class="badges">
                  ${errBadge}
                  <span class="badge ${scoreClass(score)}">Score ${(score * 100).toFixed(1)}%</span>
                  <span class="badge dur">${dur}s</span>
                  ${playButtons}
                  <a class="dl" href="${dlUrl}" download>下载</a>
                </div>
              </div>
              <div class="text-row"><span class="tag">REF</span><span class="ref-val">${esc(item.reference)}</span></div>
              <div class="text-row"><span class="tag">PRD</span><span class="pred-val">${esc(item.prediction)}</span></div>
              <details class="raw-json-box" ontoggle="renderRawJsonBox(this, 'eval', ${idx})">
                <summary>查看原始 JSON</summary>
                <div class="raw-json-body">
                  <button type="button" class="raw-json-copy" onclick="copyRawJson(this, 'eval', ${idx})">复制</button>
                  <pre class="raw-json-pre"></pre>
                </div>
              </details>
            </div>`;
        }).join("");
        syncPlayButtons();
      }

      document.getElementById("pagination").innerHTML = `
        <button class="secondary" ${data.page <= 1 ? "disabled" : ""} onclick="jumpToEvalPage(1)">首页</button>
        <button class="secondary" ${data.page <= 1 ? "disabled" : ""} onclick="jumpToEvalPage(${data.page - 1})">上一页</button>
        <span>第 ${data.page} / ${data.total_pages} 页</span>
        <button class="secondary" ${data.page >= data.total_pages ? "disabled" : ""} onclick="jumpToEvalPage(${data.page + 1})">下一页</button>
        <button class="secondary" ${data.page >= data.total_pages ? "disabled" : ""} onclick="jumpToEvalPage(${data.total_pages})">末页</button>
        <span class="page-jump">
          <span>跳至</span>
          <input id="pageJumpInput" type="number" min="1" max="${data.total_pages}" value="${data.page}"
            onkeydown="if (event.key === 'Enter') { event.preventDefault(); jumpToEvalPageFromInput(); }" />
          <span>页</span>
          <button class="secondary" type="button" onclick="jumpToEvalPageFromInput()">跳转</button>
        </span>
      `;

      // Auto-play immediately if user searched an exact unique sample ID
      if (q.trim() && data.items.length === 1) {
        const only = data.items[0];
        const onlyHasRef = Boolean(only.metadata && only.metadata.ref_audio_path);
        playItem(only.id, only.reference || "", only.prediction || "", onlyHasRef ? "mix" : "auto");
      }
    }

    function jumpToEvalPage(targetPage) {
      const p = Math.max(1, Math.min(totalPages, parseInt(targetPage, 10) || 1));
      doSearch(p);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function jumpToEvalPageFromInput() {
      const input = document.getElementById("pageJumpInput");
      if (!input) return;
      const raw = parseInt(input.value, 10);
      if (!Number.isFinite(raw)) {
        input.value = String(currentPage);
        input.focus();
        return;
      }
      const p = Math.max(1, Math.min(totalPages, raw));
      input.value = String(p);
      jumpToEvalPage(p);
    }

    document.getElementById("runFilterInput").addEventListener("input", () => {
      applyRunFilter(false);
    });
    document.getElementById("runFilterInput").addEventListener("keydown", e => {
      if (e.key === "Escape") {
        e.preventDefault();
        clearRunFilter();
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        if (!filteredRuns.length) return;
        e.preventDefault();
        const select = document.getElementById("runSelect");
        const curIdx = filteredRuns.findIndex(r => r.id === currentRunId);
        const delta = e.key === "ArrowDown" ? 1 : -1;
        const nextIdx = curIdx < 0
          ? 0
          : (curIdx + delta + filteredRuns.length) % filteredRuns.length;
        select.value = filteredRuns[nextIdx].id;
        currentRunId = select.value;
        closePlayer();
        resetErrorTypeFilterUI();
        doSearch(1);
      } else if (e.key === "Enter") {
        if (currentRunId) doSearch(1);
      }
    });
    document.getElementById("runSelect").addEventListener("change", e => {
      currentRunId = e.target.value;
      closePlayer();
      resetErrorTypeFilterUI();
      doSearch(1);
    });
    document.getElementById("searchInput").addEventListener("keydown", e => {
      if (e.key === "Enter") doSearch(1);
    });
    document.getElementById("errorTypeSelect").addEventListener("change", () => doSearch(1));
    document.getElementById("sortSelect").addEventListener("change", () => doSearch(1));

    bindAudioEvents();

    // ===================== Tab Switcher & Tab 1: Dataset Explorer =====================
    let activeTab = "dataset";
    let evalInitialized = false;
    let dsInitialized = false;
    let dsListAll = [];
    let dsFilteredList = [];
    let currentDsId = "";
    let dsCurrentInfo = null;
    let dsCurrentItems = [];
    let dsNextCursor = 0;
    let dsHasMore = false;
    let dsTotalRows = null;
    let dsTagValuesMap = {};
    let dsPlayingRowIdx = null;
    let dsAudioLoadState = "idle"; // "idle" | "loading" | "playing" | "ready" | "error"
    let dsAudioLoadStartMs = 0;
    let dsInfoController = null;
    let dsSearchController = null;
    let dsStatsController = null;
    let dsSearchSeq = 0;
    let dsStatsSeq = 0;
    let dsIsAppending = false;
    let dsRandomMode = false;
    let dsScrollObserver = null;

    function switchTab(tab) {
      activeTab = tab;
      document.getElementById("tabBtnDataset").classList.toggle("active", tab === "dataset");
      document.getElementById("tabBtnEval").classList.toggle("active", tab === "eval");
      document.getElementById("tabPanelDataset").classList.toggle("active", tab === "dataset");
      document.getElementById("tabPanelEval").classList.toggle("active", tab === "eval");
      if (tab === "eval") {
        dsClosePlayer();
        if (!evalInitialized) {
          evalInitialized = true;
          loadRuns(false);
        }
      } else {
        closePlayer();
        if (!dsInitialized) {
          dsInitialized = true;
          loadDatasetList(false);
        }
      }
    }

    function setDsLoading(isLoading, message = "正在懒加载数据...") {
      const banner = document.getElementById("dsLoading");
      const textEl = document.getElementById("dsLoadingText");
      const listEl = document.getElementById("dsList");
      if (textEl) textEl.textContent = message;
      if (banner) banner.classList.toggle("visible", isLoading);
      if (listEl) listEl.classList.toggle("loading", isLoading);
    }

    function setDsPlayerStatus(state, text = "") {
      dsAudioLoadState = state;
      const el = document.getElementById("dsPlayerStatus");
      if (el) {
        if (!text || state === "idle") {
          el.className = "player-status";
          el.innerHTML = "";
        } else if (state === "loading") {
          el.className = "player-status visible loading";
          el.innerHTML = `<span class="spinner"></span><span>${esc(text)}</span>`;
        } else if (state === "playing" || state === "ready") {
          el.className = "player-status visible ready";
          el.textContent = text;
        } else {
          el.className = "player-status visible error";
          el.textContent = text;
        }
      }
      syncDsPlayButtons();
    }

    function syncDsPlayButtons() {
      document.querySelectorAll("#dsList .item").forEach(el => {
        const isCurrent = dsPlayingRowIdx !== null && Number(el.dataset.dsIdx) === dsPlayingRowIdx;
        el.classList.toggle("playing", isCurrent);
        const btn = el.querySelector(".play-btn");
        if (!btn) return;
        btn.classList.remove("loading", "playing");
        if (isCurrent && dsAudioLoadState === "loading") {
          btn.classList.add("loading");
          btn.innerHTML = '<span class="spinner"></span> 加载中...';
        } else if (isCurrent && dsAudioLoadState === "playing") {
          btn.classList.add("playing");
          btn.textContent = "🔊 播放中";
        } else {
          btn.textContent = btn.dataset.idleLabel || "▶ 试听";
        }
      });
    }

    function bindDsAudioEvents() {
      const player = document.getElementById("dsAudioPlayer");
      player.addEventListener("loadstart", () => {
        if (dsPlayingRowIdx === null) return;
        setDsPlayerStatus("loading", "正在加载音频...");
      });
      player.addEventListener("waiting", () => {
        if (dsPlayingRowIdx === null) return;
        setDsPlayerStatus("loading", "正在缓冲音频...");
      });
      player.addEventListener("canplay", () => {
        if (dsPlayingRowIdx === null) return;
        const elapsed = dsAudioLoadStartMs ? ((performance.now() - dsAudioLoadStartMs) / 1000).toFixed(2) : null;
        if (player.paused) {
          setDsPlayerStatus("ready", elapsed ? `已就绪 (${elapsed}s)` : "已就绪");
        } else {
          setDsPlayerStatus("playing", elapsed ? `播放中 (${elapsed}s)` : "播放中");
        }
      });
      player.addEventListener("playing", () => {
        if (dsPlayingRowIdx === null) return;
        const elapsed = dsAudioLoadStartMs ? ((performance.now() - dsAudioLoadStartMs) / 1000).toFixed(2) : null;
        dsAudioLoadStartMs = 0;
        setDsPlayerStatus("playing", elapsed ? `播放中 (${elapsed}s)` : "播放中");
      });
      player.addEventListener("pause", () => {
        if (dsPlayingRowIdx === null || dsAudioLoadState === "loading" || dsAudioLoadState === "error") return;
        setDsPlayerStatus("ready", "已暂停");
      });
      player.addEventListener("ended", () => {
        if (dsPlayingRowIdx === null) return;
        setDsPlayerStatus("ready", "播放完成");
      });
    }

    function formatAdaptiveDuration(totalSeconds) {
      const sec = Number(totalSeconds);
      if (!Number.isFinite(sec) || sec <= 0) return "0 秒";
      if (sec < 60) return `${sec.toFixed(1)} 秒`;
      if (sec < 3600) return `${(sec / 60).toFixed(1)} 分钟`;
      const hours = sec / 3600;
      if (hours < 1000) return `${hours.toFixed(2)} 小时`;
      if (hours < 1000000) return `${(hours / 1000).toFixed(2)} k小时`;
      return `${(hours / 1000000).toFixed(2)} M小时`;
    }

    const dsStatsClientCache = new Map(); // "dsId|subset|split" -> stats

    function renderDsStatsLoading(dsName, subset, split) {
      const el = document.getElementById("dsStatsStrip");
      if (!el) return;
      const scope = subset && subset !== "default" ? `${subset}/${split}` : split;
      el.innerHTML = `
        <div class="stat-card">
          <div class="k">当前分片 (${esc(scope)}) 条目数</div>
          <div class="v" style="font-size:13px; color:var(--accent); font-weight:500;"><span class="spinner"></span> 统计中...</div>
        </div>
        <div class="stat-card">
          <div class="k">当前分片 (${esc(scope)}) 总时长</div>
          <div class="v" style="font-size:13px; color:var(--accent); font-weight:500;"><span class="spinner"></span> 统计中...</div>
        </div>`;
    }

    function formatBytesSize(bytes) {
      const b = Number(bytes || 0);
      if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
      if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
      if (b < 1024 * 1024 * 1024 * 1024) return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
      return `${(b / (1024 * 1024 * 1024 * 1024)).toFixed(2)} TB`;
    }

    function renderDsStats(stats) {
      const el = document.getElementById("dsStatsStrip");
      if (!el) return;
      if (!stats) {
        el.innerHTML = "";
        return;
      }
      const scope = stats.subset && stats.subset !== "default" ? `${stats.subset}/${stats.split}` : (stats.split || "default");
      if (stats.deferred) {
        const shards = Number(stats.shard_count || 0);
        const sizeStr = formatBytesSize(stats.total_bytes || 0);
        el.innerHTML = `
          <div class="stat-card">
            <div class="k">当前分片 (${esc(scope)}) 归档数</div>
            <div class="v">${shards.toLocaleString()} 个 tar</div>
          </div>
          <div class="stat-card">
            <div class="k">磁盘总大小</div>
            <div class="v">${esc(sizeStr)}</div>
          </div>
          <div class="stat-card" style="display:flex; align-items:center; gap:10px;">
            <div>
              <div class="k">超大数据集按需统计（算一次永久缓存）</div>
              <div style="margin-top:4px;">
                <button type="button" class="secondary" style="padding:4px 10px; font-size:12px;"
                  onclick="triggerForceDsStats()">📊 点击统计精确条目数与总时长</button>
              </div>
            </div>
          </div>`;
        return;
      }
      const totalRows = Number(stats.total_rows || 0);
      const counted = Number(stats.counted_duration_rows || 0);
      const totalSec = Number(stats.total_seconds || 0);
      const avgSec = Number(stats.avg_seconds || 0);
      const exactHours = (totalSec / 3600).toFixed(2);
      const durText = counted > 0 ? formatAdaptiveDuration(totalSec) : "暂无音频时长";
      const partialNote = (counted > 0 && counted < totalRows)
        ? ` (已计 ${counted.toLocaleString()} / ${totalRows.toLocaleString()} 条)`
        : "";
      const cards = [
        [`当前分片 (${scope}) 条目数`, `${totalRows.toLocaleString()} 条`, `共 ${totalRows.toLocaleString()} 条样本`],
        [`当前分片 (${scope}) 总时长`, durText, `精确总时长: ${exactHours} 小时 (${Math.round(totalSec).toLocaleString()} 秒)${partialNote}`],
      ];
      if (counted > 0) {
        cards.push(["平均时长", `${avgSec.toFixed(2)} 秒/条`, `基于 ${counted.toLocaleString()} 条真实统计`]);
      }
      el.innerHTML = cards.map(([k, v, title]) => `
        <div class="stat-card" title="${esc(title)}">
          <div class="k">${esc(k)}</div>
          <div class="v">${esc(v)}</div>
        </div>`).join("");
    }

    function triggerForceDsStats() {
      const dsId = document.getElementById("dsSelect").value;
      const subset = document.getElementById("dsSubsetSelect").value || "default";
      const split = document.getElementById("dsSplitSelect").value || "train";
      loadDsStats(dsId, subset, split, true);
    }

    async function loadDsStats(dsId, subset, split, force = false) {
      if (!dsId) {
        renderDsStats(null);
        return;
      }
      if (dsStatsController) dsStatsController.abort();
      const cacheKey = `${dsId}|${subset}|${split}`;
      if (!force) {
        const hit = dsStatsClientCache.get(cacheKey);
        if (hit && !hit.deferred) {
          dsStatsSeq++;
          renderDsStats(hit);
          if (hit.total_rows !== null && hit.total_rows !== undefined) {
            dsTotalRows = hit.total_rows;
          }
          return;
        }
      }

      const ctrl = new AbortController();
      dsStatsController = ctrl;
      const seq = ++dsStatsSeq;
      const dsName = getDsDisplayName(dsId);
      renderDsStatsLoading(dsName, subset, split);
      try {
        const url = `/api/ds/stats?ds=${encodeURIComponent(dsId)}&subset=${encodeURIComponent(subset)}&split=${encodeURIComponent(split)}${force ? "&force=1" : ""}`;
        const resp = await fetch(url, { signal: ctrl.signal });
        const stats = await resp.json();
        if (seq !== dsStatsSeq) return;
        if (stats.error) throw new Error(stats.error);
        if (!stats.deferred) {
          dsStatsClientCache.set(cacheKey, stats);
        }
        renderDsStats(stats);
        if (stats.total_rows !== null && stats.total_rows !== undefined) {
          dsTotalRows = stats.total_rows;
        }
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (seq !== dsStatsSeq) return;
        const el = document.getElementById("dsStatsStrip");
        if (el) {
          el.innerHTML = `<div class="stat-card"><div class="k">统计失败</div><div class="v" style="font-size:12px; color:#f87171;">${esc(err.message || err)}</div></div>`;
        }
      }
    }

    function getDsDisplayName(dsId) {
      const found = dsListAll.find(d => d.id === dsId);
      return found ? found.name : dsId;
    }

    function clearDsFilter() {
      const input = document.getElementById("dsFilterInput");
      if (input) {
        input.value = "";
        applyDsFilter(false);
        input.focus();
      }
    }

    function applyDsFilter(forceReload = false) {
      const input = document.getElementById("dsFilterInput");
      const clearBtn = document.getElementById("dsFilterClear");
      const sel = document.getElementById("dsSelect");
      const countEl = document.getElementById("dsFilterCount");

      const rawQuery = input ? input.value : "";
      if (clearBtn) clearBtn.classList.toggle("visible", rawQuery.length > 0);

      const tokens = rawQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
      dsFilteredList = tokens.length
        ? dsListAll.filter(d => {
            const hay = [d.name, d.id, d.kind, d.path].filter(Boolean).join(" ").toLowerCase();
            return tokens.every(tok => hay.includes(tok));
          })
        : dsListAll.slice();

      if (countEl) {
        if (!dsListAll.length) {
          countEl.textContent = "0 个目录";
        } else if (tokens.length) {
          countEl.textContent = `匹配 ${dsFilteredList.length} / ${dsListAll.length}`;
        } else {
          countEl.textContent = `共 ${dsListAll.length} 个`;
        }
      }

      if (!dsListAll.length) {
        sel.disabled = true;
        sel.innerHTML = '<option value="">未发现数据集（请传 --datasets_dir /mnt/yanshuchang/lizhou/data 或 --eval_data）</option>';
        currentDsId = "";
        dsClosePlayer();
        document.getElementById("dsSubsetSelect").innerHTML = "";
        document.getElementById("dsSplitSelect").innerHTML = "";
        document.getElementById("dsList").innerHTML =
          '<div class="empty">当前未配置数据集目录。启动时加上 <code>--datasets_dir /mnt/yanshuchang/lizhou/data</code> 即可在此懒加载浏览全部数据集。</div>';
        document.getElementById("dsLoadMoreWrap").innerHTML = "";
        setDsLoading(false);
        return;
      }

      if (!dsFilteredList.length) {
        sel.disabled = true;
        sel.innerHTML = `<option value="">未匹配到符合 "${esc(rawQuery.trim())}" 的数据集</option>`;
        currentDsId = "";
        if (dsInfoController) dsInfoController.abort();
        if (dsSearchController) dsSearchController.abort();
        if (dsStatsController) dsStatsController.abort();
        renderDsStats(null);
        dsClosePlayer();
        document.getElementById("dsSubsetSelect").innerHTML = "";
        document.getElementById("dsSplitSelect").innerHTML = "";
        document.getElementById("summaryMeta").textContent = "无匹配的数据集目录";
        document.getElementById("countMeta").textContent = "";
        document.getElementById("dsList").innerHTML = '<div class="empty">未匹配到数据集目录，请调整搜索关键词或清空筛选。</div>';
        document.getElementById("dsLoadMoreWrap").innerHTML = "";
        setDsLoading(false);
        return;
      }

      sel.disabled = false;
      const prevId = currentDsId;
      sel.innerHTML = dsFilteredList.map(d => `<option value="${esc(d.id)}">${esc(d.name)} [${esc(d.kind)}]</option>`).join("");
      if (prevId && dsFilteredList.some(d => d.id === prevId)) {
        sel.value = prevId;
      } else {
        sel.value = dsFilteredList[0].id;
      }

      const nextId = sel.value;
      const changed = nextId !== prevId;
      currentDsId = nextId;
      if (changed || forceReload) {
        onDatasetChanged();
      }
    }

    async function loadDatasetList(refresh = false) {
      if (refresh) dsStatsClientCache.clear();
      const btn = document.getElementById("dsRefreshBtn");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "⏳ 刷新中...";
      }
      setDsLoading(true, refresh ? "正在刷新数据集列表..." : "正在扫描数据集列表...");
      try {
        const resp = await fetch(`/api/ds/list${refresh ? "?refresh=1" : ""}`);
        const data = await resp.json();
        dsListAll = data.datasets || [];
        if (!dsListAll.length) {
          applyDsFilter(false);
          if (!refresh && !evalInitialized) {
            // Auto-switch to Tab 2 if no datasets configured
            switchTab("eval");
          }
          return;
        }
        applyDsFilter(true);
      } catch (err) {
        setDsLoading(false);
        document.getElementById("dsList").innerHTML = `<div class="empty">加载数据集列表失败：${esc(err.message)}</div>`;
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "🔄 刷新";
        }
      }
    }

    async function onDatasetChanged() {
      const dsId = document.getElementById("dsSelect").value;
      if (!dsId) return;
      const dsName = getDsDisplayName(dsId);

      // Abort any previous in-flight dataset info or items request
      if (dsInfoController) dsInfoController.abort();
      if (dsSearchController) dsSearchController.abort();
      dsIsAppending = false;
      dsHasMore = false;
      const infoCtrl = new AbortController();
      dsInfoController = infoCtrl;
      const seq = ++dsSearchSeq;

      dsClosePlayer();
      // Reset filters from previous dataset so the new dataset displays immediately
      document.getElementById("dsTagColSelect").innerHTML = '<option value="">标签列（可选）</option>';
      document.getElementById("dsTagValInput").value = "";
      document.getElementById("dsQueryInput").value = "";
      dsTagValuesMap = {};
      updateTagDatalist();

      document.getElementById("dsLoadMoreWrap").innerHTML = "";
      document.getElementById("summaryMeta").textContent = `正在切换数据集: ${dsName} ...`;
      document.getElementById("countMeta").textContent = "";
      setDsLoading(true, `正在加载数据集 [${dsName}] 的元信息与音频列表...`);

      try {
        const resp = await fetch(`/api/ds/info?ds=${encodeURIComponent(dsId)}`, { signal: infoCtrl.signal });
        const info = await resp.json();
        if (seq !== dsSearchSeq) return;
        if (info.error) throw new Error(info.error);
        dsCurrentInfo = info;
        const subSel = document.getElementById("dsSubsetSelect");
        const subsets = info.subsets || ["default"];
        subSel.innerHTML = subsets.map(s => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
        subSel.value = subsets[0];
        populateSplitsForSubset();
        const curSubset = document.getElementById("dsSubsetSelect").value || "default";
        const curSplit = document.getElementById("dsSplitSelect").value || "train";
        loadDsStats(dsId, curSubset, curSplit);
        await dsSearch(true, false);
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (seq === dsSearchSeq) {
          setDsLoading(false);
          document.getElementById("summaryMeta").textContent = `加载失败: ${dsName}`;
          document.getElementById("dsList").innerHTML = `<div class="empty">读取数据集元信息失败：${esc(err.message)}</div>`;
        }
      }
    }

    function populateSplitsForSubset() {
      if (!dsCurrentInfo) return;
      const subset = document.getElementById("dsSubsetSelect").value || "default";
      const splits = (dsCurrentInfo.splits_by_subset && dsCurrentInfo.splits_by_subset[subset]) || ["train"];
      const spSel = document.getElementById("dsSplitSelect");
      spSel.innerHTML = splits.map(s => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
      spSel.value = splits[0];
    }

    function updateTagDatalist() {
      const col = document.getElementById("dsTagColSelect").value;
      const dl = document.getElementById("dsTagValDatalist");
      const vals = (col && dsTagValuesMap[col]) ? dsTagValuesMap[col] : [];
      dl.innerHTML = vals.map(v => `<option value="${esc(v)}"></option>`).join("");
    }

    function populateTagColumns(tagCols, tagValues) {
      dsTagValuesMap = tagValues || {};
      const sel = document.getElementById("dsTagColSelect");
      const prev = sel.value;
      const opts = ['<option value="">标签列（可选）</option>']
        .concat((tagCols || []).map(c => `<option value="${esc(c)}">${esc(c)}</option>`));
      sel.innerHTML = opts.join("");
      if (prev && (tagCols || []).includes(prev)) {
        sel.value = prev;
      }
      updateTagDatalist();
    }

    function filterByTagPill(col, val) {
      document.getElementById("dsTagColSelect").value = col;
      updateTagDatalist();
      document.getElementById("dsTagValInput").value = val;
      dsSearch(true, false);
    }

    function dsReset() {
      document.getElementById("dsTagColSelect").value = "";
      document.getElementById("dsTagValInput").value = "";
      document.getElementById("dsQueryInput").value = "";
      updateTagDatalist();
      dsSearch(true, false);
    }

    function buildDsItemHtml(item, idx, dsId, subset, split) {
      const isPlaying = dsPlayingRowIdx !== null && item.row_idx === dsPlayingRowIdx ? " playing" : "";
      const durHtml = item.duration !== null && item.duration !== undefined
        ? `<span class="badge dur">${Number(item.duration).toFixed(2)}s</span>` : "";
      const hasSeg = Boolean(item.has_segment);
      const segBadge = hasSeg
        ? `<span class="badge" style="background:rgba(59,130,246,0.16); color:#93c5fd;">⏱ ${Number(item.start).toFixed(2)}s–${Number(item.end).toFixed(2)}s${item.channel !== undefined && item.channel !== null ? ` · ch${item.channel}` : ""}</span>`
        : "";
      const audioUrl = `/api/ds/audio?ds=${encodeURIComponent(dsId)}&subset=${encodeURIComponent(subset)}&split=${encodeURIComponent(split)}&idx=${item.row_idx}`;
      const playBtns = hasSeg
        ? `<button type="button" class="play-btn" data-idle-label="▶ 听片段" onclick="dsPlayItem(${idx}, 'segment')">▶ 听片段</button>
           <button type="button" class="secondary" style="padding:4px 10px; font-size:12px;" title="流式边下边播完整长音频，并自动定位到该时间戳" onclick="dsPlayItem(${idx}, 'full')">📻 听完整</button>`
        : `<button type="button" class="play-btn" data-idle-label="▶ 试听" onclick="dsPlayItem(${idx})">▶ 试听</button>`;
      const tagsHtml = Object.entries(item.tags || {}).map(([k, v]) =>
        `<span class="ds-tag-pill" title="点击按此标签筛选" data-tag-col="${esc(k)}" data-tag-val="${esc(String(v))}" onclick="filterByTagPill(this.dataset.tagCol, this.dataset.tagVal)">${esc(k)}: ${esc(v)}</span>`
      ).join("");
      const altHtml = Object.entries(item.alt_texts || {}).map(([k, v]) =>
        `<div class="text-row" style="font-size:12px; color:var(--muted);"><span class="tag" style="width:auto; margin-right:6px;">${esc(k)}</span>${esc(v)}</div>`
      ).join("");
      return `
        <div class="item${isPlaying}" data-ds-idx="${item.row_idx}">
          <div class="item-top">
            <span class="id-text">#${item.row_idx}  ${esc(item.id)}</span>
            <div class="badges">
              ${segBadge}
              ${durHtml}
              ${playBtns}
              <a class="dl" href="${audioUrl}&download=1" download>下载</a>
            </div>
          </div>
          <div class="text-row"><span class="tag">TXT</span><span class="ref-val">${esc(item.text || "(无文本)")}</span></div>
          ${altHtml}
          ${tagsHtml ? `<div class="ds-tags">${tagsHtml}</div>` : ""}
          <details class="raw-json-box" ontoggle="renderRawJsonBox(this, 'ds', ${idx})">
            <summary>查看原始标签 JSON</summary>
            <div class="raw-json-body">
              <button type="button" class="raw-json-copy" onclick="copyRawJson(this, 'ds', ${idx})">复制</button>
              <pre class="raw-json-pre"></pre>
            </div>
          </details>
        </div>`;
    }

    function updateDsFooter(randomMode) {
      const moreEl = document.getElementById("dsLoadMoreWrap");
      if (randomMode) {
        moreEl.innerHTML = `<button id="dsLoadMoreBtn" class="secondary" type="button" onclick="dsSearch(true, true)">🎲 再随机抽 20 条</button>`;
      } else if (dsHasMore) {
        moreEl.innerHTML = `
          <button id="dsLoadMoreBtn" class="secondary" type="button" onclick="dsSearch(false, false)">⬇️ 下滑自动加载 / 手动继续搜索下一批</button>
          <span>已展示 ${dsCurrentItems.length} 条${dsTotalRows !== null ? ` / 数据集共 ${dsTotalRows.toLocaleString()} 条` : ""}</span>`;
      } else {
        moreEl.innerHTML = dsCurrentItems.length
          ? `<span>已全局扫描完毕（共匹配展示 ${dsCurrentItems.length} 条）</span>`
          : "";
      }
    }

    async function dsSearch(reset = true, randomMode = false) {
      const dsId = document.getElementById("dsSelect").value;
      const subset = document.getElementById("dsSubsetSelect").value || "default";
      const split = document.getElementById("dsSplitSelect").value || "train";
      if (!dsId) {
        setDsLoading(false);
        return;
      }
      if (!reset && (dsIsAppending || !dsHasMore)) {
        return;
      }
      const dsName = getDsDisplayName(dsId);

      if (reset) {
        if (dsSearchController) dsSearchController.abort();
        dsIsAppending = false;
        dsRandomMode = randomMode;
      } else {
        dsIsAppending = true;
      }

      const controller = new AbortController();
      dsSearchController = controller;
      const seq = ++dsSearchSeq;

      const cursor = reset ? 0 : dsNextCursor;
      const q = document.getElementById("dsQueryInput").value;
      const tagCol = document.getElementById("dsTagColSelect").value;
      const tagVal = document.getElementById("dsTagValInput").value;
      const isFiltering = Boolean(q.trim() || (tagCol && tagVal.trim()));

      if (reset) {
        document.getElementById("summaryMeta").textContent = `正在加载 [${dsName} / ${subset} / ${split}] ...`;
        const loadingMsg = randomMode
          ? `正在从 [${dsName} / ${subset} / ${split}] 随机抽样 20 条...`
          : (isFiltering
              ? `正在全局搜索 [${dsName} / ${subset} / ${split}] 匹配样本...`
              : `正在懒加载 [${dsName} / ${subset} / ${split}] 的音频列表...`);
        setDsLoading(true, loadingMsg);
      } else {
        // Append mode: do NOT dim or disturb already-rendered items; show compact spinner at bottom
        const moreEl = document.getElementById("dsLoadMoreWrap");
        moreEl.innerHTML = `
          <span class="spinner"></span>
          <span>正在从已完成位置继续向后${isFiltering ? "搜索" : "加载"}下一批...</span>`;
      }

      let data;
      let curCursor = cursor;
      let totalScanned = 0;
      try {
        // Time-budgeted lazy search loop: if a huge tar dataset returns a partial 0-hit slice,
        // update live progress and continue scanning until >=1 match is found or EOF (cancelable anytime!).
        while (true) {
          const url = `/api/ds/items?ds=${encodeURIComponent(dsId)}&subset=${encodeURIComponent(subset)}&split=${encodeURIComponent(split)}&cursor=${curCursor}&limit=20&q=${encodeURIComponent(q)}&tag_col=${encodeURIComponent(tagCol)}&tag_val=${encodeURIComponent(tagVal)}&random=${randomMode ? "1" : "0"}`;
          const resp = await fetch(url, { signal: controller.signal });
          data = await resp.json();
          if (seq !== dsSearchSeq) return;
          if (data.error) break;
          totalScanned += Number(data.scanned_to || 0);
          if (data.partial && (!data.items || data.items.length === 0) && data.has_more && data.next_cursor !== curCursor) {
            curCursor = data.next_cursor;
            const prog = data.shard_progress ? `（已扫描 ${data.shard_progress} 个 tar 包，共 ${totalScanned.toLocaleString()} 条）` : "";
            if (reset) {
              setDsLoading(true, `正在懒加载搜索 [${dsName} / ${subset} / ${split}] ${prog}...`);
            } else {
              document.getElementById("dsLoadMoreWrap").innerHTML = `
                <span class="spinner"></span>
                <span>正在继续向后搜索 ${esc(prog)}...</span>`;
            }
            continue;
          }
          break;
        }
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (seq === dsSearchSeq) {
          dsIsAppending = false;
          if (reset) {
            setDsLoading(false);
            document.getElementById("summaryMeta").textContent = `加载失败: ${dsName}`;
            document.getElementById("dsList").innerHTML = `<div class="empty">加载失败：${esc(err.message || err)}</div>`;
          } else {
            document.getElementById("dsLoadMoreWrap").innerHTML = `
              <button id="dsLoadMoreBtn" class="secondary" type="button" onclick="dsSearch(false, false)">⚠️ 继续加载失败，点击重试</button>
              <span style="color:var(--err);">${esc(err.message || err)}</span>`;
          }
        }
        return;
      }

      if (seq !== dsSearchSeq) return;
      dsIsAppending = false;
      if (reset) setDsLoading(false);

      if (data.error) {
        if (reset) {
          document.getElementById("dsList").innerHTML = `<div class="empty">${esc(data.error)}</div>`;
        } else {
          document.getElementById("dsLoadMoreWrap").innerHTML = `<span style="color:var(--err);">${esc(data.error)}</span>`;
        }
        return;
      }

      populateTagColumns(data.tag_cols || [], data.tag_values || {});
      const newItems = data.items || [];
      const prevLen = reset ? 0 : dsCurrentItems.length;
      if (reset) {
        dsCurrentItems = newItems;
      } else {
        dsCurrentItems = dsCurrentItems.concat(newItems);
      }
      dsNextCursor = data.next_cursor || 0;
      dsHasMore = Boolean(data.has_more);
      dsTotalRows = data.total_rows;

      document.getElementById("summaryMeta").textContent =
        `数据集: ${dsName} / ${subset} / ${split}` + (dsTotalRows !== null ? ` (共 ${dsTotalRows.toLocaleString()} 条)` : "");
      document.getElementById("countMeta").textContent =
        `当前已展示 ${dsCurrentItems.length} 条` + (dsTotalRows !== null ? ` | 已扫描至第 ${data.scanned_to} 行` : "");

      const listEl = document.getElementById("dsList");
      if (reset) {
        if (!dsCurrentItems.length) {
          listEl.innerHTML = '<div class="empty">已全局扫描完毕，未找到匹配样本，请修改筛选条件或关键词。</div>';
        } else {
          listEl.innerHTML = dsCurrentItems
            .map((item, idx) => buildDsItemHtml(item, idx, dsId, subset, split))
            .join("");
          syncDsPlayButtons();
        }
      } else if (newItems.length) {
        // Seamlessly append new items without re-rendering existing items
        const appendHtml = newItems
          .map((item, offset) => buildDsItemHtml(item, prevLen + offset, dsId, subset, split))
          .join("");
        listEl.insertAdjacentHTML("beforeend", appendHtml);
        syncDsPlayButtons();
      }
      updateDsFooter(randomMode);
    }

    function initDsInfiniteScroll() {
      const sentinel = document.getElementById("dsLoadMoreWrap");
      if (!sentinel || typeof IntersectionObserver === "undefined") return;
      if (dsScrollObserver) dsScrollObserver.disconnect();
      dsScrollObserver = new IntersectionObserver(entries => {
        for (const entry of entries) {
          if (
            entry.isIntersecting &&
            activeTab === "dataset" &&
            !dsRandomMode &&
            dsHasMore &&
            !dsIsAppending &&
            dsCurrentItems.length > 0
          ) {
            dsSearch(false, false);
          }
        }
      }, { rootMargin: "240px 0px" });
      dsScrollObserver.observe(sentinel);
    }

    let dsPlayingListIdx = null;
    let dsPlayingMode = "auto"; // "auto" | "segment" | "full"

    function dsTogglePlayMode() {
      if (dsPlayingListIdx === null) return;
      const nextMode = dsPlayingMode === "full" ? "segment" : "full";
      dsPlayItem(dsPlayingListIdx, nextMode);
    }

    function dsPlayItem(localListIdx, mode = "auto") {
      const item = dsCurrentItems[localListIdx];
      if (!item) return;
      const dsId = document.getElementById("dsSelect").value;
      const dsName = getDsDisplayName(dsId);
      const subset = document.getElementById("dsSubsetSelect").value || "default";
      const split = document.getElementById("dsSplitSelect").value || "train";
      const effectiveMode = item.has_segment
        ? (mode === "full" ? "full" : "segment")
        : "auto";
      dsPlayingListIdx = localListIdx;
      dsPlayingMode = effectiveMode;
      dsPlayingRowIdx = item.row_idx;
      dsAudioLoadStartMs = performance.now();

      const bar = document.getElementById("dsPlayerBar");
      const player = document.getElementById("dsAudioPlayer");
      const errEl = document.getElementById("dsPlayerErr");
      const modeBtn = document.getElementById("dsModeToggleBtn");
      errEl.style.display = "none";
      errEl.textContent = "";

      const modeParam = effectiveMode !== "auto" ? `&mode=${effectiveMode}` : "";
      const url = `/api/ds/audio?ds=${encodeURIComponent(dsId)}&subset=${encodeURIComponent(subset)}&split=${encodeURIComponent(split)}&idx=${item.row_idx}${modeParam}`;
      const segSuffix = item.has_segment
        ? (effectiveMode === "full"
            ? `  [完整长音频 · 定位 ${Number(item.start).toFixed(2)}s]`
            : `  [片段 ${Number(item.start).toFixed(2)}s–${Number(item.end).toFixed(2)}s]`)
        : "";
      document.getElementById("dsPlayerId").textContent = `[${dsName}/${subset}/${split} #${item.row_idx}]  ${item.id}${segSuffix}`;
      document.getElementById("dsPlayerText").textContent = item.text || "(无文本)";
      document.getElementById("dsPlayerTags").innerHTML = Object.entries(item.tags || {}).map(([k, v]) =>
        `<span class="ds-tag-pill">${esc(k)}: ${esc(v)}</span>`
      ).join("");
      document.getElementById("dsPlayerDownload").href = url + "&download=1";
      if (modeBtn) {
        if (item.has_segment) {
          modeBtn.style.display = "inline-block";
          modeBtn.textContent = effectiveMode === "full"
            ? "⏱ 切回按时间戳听"
            : "📻 切换听完整音频";
        } else {
          modeBtn.style.display = "none";
        }
      }
      bar.classList.add("active");
      setDsPlayerStatus("loading", effectiveMode === "full" ? "正在流式缓冲完整音频..." : "正在加载音频...");

      player.onerror = () => {
        if (dsPlayingRowIdx !== item.row_idx) return;
        setDsPlayerStatus("error", "播放失败");
      };

      // Use native HTTP 206 streaming immediately for full-mode long audio or >= 120s clips
      if (effectiveMode === "full" || (!item.has_segment && item.duration !== null && Number(item.duration) >= 120)) {
        playStreamDirectly({
          url,
          audioEl: player,
          waveCtrl: dsWave,
          fetchRef: dsAudioFetchRef,
          seekTo: (item.has_segment && effectiveMode === "full" && Number(item.start) > 0) ? Number(item.start) : 0,
          isStillCurrent: () => dsPlayingRowIdx === item.row_idx && dsPlayingMode === effectiveMode,
          onError: msg => {
            setDsPlayerStatus("error", "加载失败");
            errEl.textContent = "音频加载失败：" + msg;
            errEl.style.display = "block";
          },
        });
        return;
      }

      fetchAudioOnceAndPlay({
        url,
        audioEl: player,
        waveCtrl: dsWave,
        fetchRef: dsAudioFetchRef,
        isStillCurrent: () => dsPlayingRowIdx === item.row_idx && dsPlayingMode === effectiveMode,
        onError: msg => {
          setDsPlayerStatus("error", "加载失败");
          errEl.textContent = "音频加载失败：" + msg;
          errEl.style.display = "block";
        },
      });
    }

    function dsClosePlayer() {
      if (dsAudioFetchRef.ctrl) {
        dsAudioFetchRef.ctrl.abort();
        dsAudioFetchRef.ctrl = null;
      }
      const player = document.getElementById("dsAudioPlayer");
      if (player) {
        player.pause();
        player.removeAttribute("src");
        player.load();
      }
      dsWave.clear();
      const bar = document.getElementById("dsPlayerBar");
      if (bar) bar.classList.remove("active");
      const modeBtn = document.getElementById("dsModeToggleBtn");
      if (modeBtn) modeBtn.style.display = "none";
      dsPlayingListIdx = null;
      dsPlayingMode = "auto";
      dsPlayingRowIdx = null;
      dsAudioLoadStartMs = 0;
      setDsPlayerStatus("idle", "");
    }

    bindDsAudioEvents();
    initDsInfiniteScroll();

    document.getElementById("dsFilterInput").addEventListener("input", () => {
      applyDsFilter(false);
    });
    document.getElementById("dsFilterInput").addEventListener("keydown", e => {
      if (e.key === "Escape") {
        e.preventDefault();
        clearDsFilter();
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        if (!dsFilteredList.length) return;
        e.preventDefault();
        const sel = document.getElementById("dsSelect");
        const curIdx = dsFilteredList.findIndex(d => d.id === currentDsId);
        const delta = e.key === "ArrowDown" ? 1 : -1;
        const nextIdx = curIdx < 0
          ? 0
          : (curIdx + delta + dsFilteredList.length) % dsFilteredList.length;
        sel.value = dsFilteredList[nextIdx].id;
        currentDsId = sel.value;
        onDatasetChanged();
      } else if (e.key === "Enter") {
        if (currentDsId) onDatasetChanged();
      }
    });
    document.getElementById("dsSelect").addEventListener("change", e => {
      currentDsId = e.target.value;
      onDatasetChanged();
    });
    document.getElementById("dsSubsetSelect").addEventListener("change", () => {
      dsClosePlayer();
      populateSplitsForSubset();
      const dsId = document.getElementById("dsSelect").value;
      const subset = document.getElementById("dsSubsetSelect").value || "default";
      const split = document.getElementById("dsSplitSelect").value || "train";
      loadDsStats(dsId, subset, split);
      dsSearch(true, false);
    });
    document.getElementById("dsSplitSelect").addEventListener("change", () => {
      dsClosePlayer();
      const dsId = document.getElementById("dsSelect").value;
      const subset = document.getElementById("dsSubsetSelect").value || "default";
      const split = document.getElementById("dsSplitSelect").value || "train";
      loadDsStats(dsId, subset, split);
      dsSearch(true, false);
    });
    document.getElementById("dsTagColSelect").addEventListener("change", () => updateTagDatalist());
    document.getElementById("dsTagValInput").addEventListener("keydown", e => {
      if (e.key === "Enter") dsSearch(true, false);
    });
    document.getElementById("dsQueryInput").addEventListener("keydown", e => {
      if (e.key === "Enter") dsSearch(true, false);
    });

    // Initialize Tab 1 (auto-falls back to Tab 2 if no datasets discovered)
    dsInitialized = true;
    loadDatasetList(false);
  </script>
</body>
</html>
"""


def make_handler(manager: Optional[EvalRunManager], ds_explorer: DatasetExplorerManager):
    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.1 enables persistent Keep-Alive connections, avoiding repeated
        # SSH tunnel channel setups on every API call and audio Range request.
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal clean

        def _write_body(self, body: bytes) -> None:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_bytes(
            self,
            body: bytes,
            *,
            content_type: str,
            status: int = HTTPStatus.OK,
            compress: bool = False,
            compress_level: int = 5,
            extra_headers: Optional[Sequence[Tuple[str, str]]] = None,
        ) -> None:
            use_gzip = (
                compress
                and len(body) >= 1024
                and "gzip" in self.headers.get("Accept-Encoding", "").lower()
            )
            if use_gzip:
                body = gzip.compress(body, compresslevel=compress_level)

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self._write_body(body)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(
                body,
                content_type="application/json; charset=utf-8",
                status=status,
                compress=True,
            )

        def _serve_file_stream(
            self,
            *,
            file_path: Path,
            file_size: int,
            mime: str,
            fname: str,
            download: bool = False,
        ) -> None:
            """Stream a local audio file directly from disk using continuous HTTP 206 Range.

            - For preview playback (not download), large WAV/FLAC files are transcoded once to
              16kHz mono 64kbps MP3 (8 KB/s) so playback stays stutter-free over SSH tunnels.
            - Open-ended ``Range: bytes=start-`` streams continuously to EOF (TCP backpressure
              handles pacing naturally without artificial 1 MB cutoffs that cause pauses).
            """
            if not download:
                file_path, file_size, mime = _get_or_transcode_stream_mp3(file_path, int(file_size), mime)

            total = int(file_size)
            cache_header = ("Cache-Control", "private, max-age=3600")
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes=") and not download:
                range_spec = range_header[len("bytes=") :].split(",")[0].strip()
                start_s, _, end_s = range_spec.partition("-")
                start = int(start_s) if start_s else 0
                end = min(int(end_s), total - 1) if end_s else total - 1
                if start > end or start >= total:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("X-Audio-Stream", "1")
                self.send_header(cache_header[0], cache_header[1])
                self.end_headers()
                try:
                    with file_path.open("rb") as af:
                        af.seek(start)
                        remaining = length
                        first_chunk = True
                        while remaining > 0:
                            chunk = af.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            if first_chunk:
                                self.wfile.flush()
                                first_chunk = False
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(total))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Audio-Stream", "1")
            self.send_header(cache_header[0], cache_header[1])
            if download:
                safe_name = urllib.parse.quote(fname)
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{safe_name}")
            self.end_headers()
            try:
                with file_path.open("rb") as af:
                    while True:
                        chunk = af.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in {"/", "/index.html"}:
                self._send_bytes(
                    HTML_PAGE.encode("utf-8"),
                    content_type="text/html; charset=utf-8",
                    compress=True,
                )
                return

            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/api/ds/list":
                refresh = qs.get("refresh", ["0"])[0] == "1"
                datasets_list = ds_explorer.refresh_datasets() if refresh else ds_explorer.list_datasets()
                self._send_json({"datasets": datasets_list})
                return

            if parsed.path == "/api/ds/info":
                ds_id = qs.get("ds", [""])[0]
                if not ds_id:
                    self._send_json({"error": "Missing 'ds' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    self._send_json(ds_explorer.get_dataset_info(ds_id))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return

            if parsed.path == "/api/ds/stats":
                ds_id = qs.get("ds", [""])[0]
                subset = qs.get("subset", ["default"])[0] or "default"
                split = qs.get("split", ["train"])[0] or "train"
                force = qs.get("force", ["0"])[0] == "1"
                if not ds_id:
                    self._send_json({"error": "Missing 'ds' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    stats = ds_explorer.get_split_stats(
                        ds_id=ds_id, subset=subset, split=split, force=force
                    )
                    self._send_json(stats)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/ds/items":
                ds_id = qs.get("ds", [""])[0]
                subset = qs.get("subset", ["default"])[0] or "default"
                split = qs.get("split", ["train"])[0] or "train"
                cursor = int(qs.get("cursor", ["0"])[0])
                limit = int(qs.get("limit", ["20"])[0])
                q = qs.get("q", [""])[0]
                tag_col = qs.get("tag_col", [""])[0]
                tag_val = qs.get("tag_val", [""])[0]
                random_sample = qs.get("random", ["0"])[0] == "1"
                if not ds_id:
                    self._send_json({"error": "Missing 'ds' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    res = ds_explorer.query_items(
                        ds_id=ds_id,
                        subset=subset,
                        split=split,
                        cursor=cursor,
                        limit=limit,
                        query=q,
                        tag_col=tag_col,
                        tag_val=tag_val,
                        random_sample=random_sample,
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/ds/audio":
                ds_id = qs.get("ds", [""])[0]
                subset = qs.get("subset", ["default"])[0] or "default"
                split = qs.get("split", ["train"])[0] or "train"
                row_idx_raw = qs.get("idx", [""])[0]
                mode = qs.get("mode", ["auto"])[0] or "auto"
                download = qs.get("download", ["0"])[0] == "1"
                if not ds_id or not row_idx_raw:
                    self._send_json({"error": "Missing 'ds' or 'idx' parameter."}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    src = ds_explorer.get_audio_source(
                        ds_id=ds_id,
                        subset=subset,
                        split=split,
                        row_idx=int(row_idx_raw),
                        mode=mode,
                    )
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return

                if src["kind"] == "file":
                    self._serve_file_stream(
                        file_path=src["path"],
                        file_size=src["size"],
                        mime=src["mime"],
                        fname=src["fname"],
                        download=download,
                    )
                    return

                data, mime, fname = src["data"], src["mime"], src["fname"]

                total = len(data)
                cache_header = ("Cache-Control", "private, max-age=3600")
                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes=") and not download:
                    range_spec = range_header[len("bytes=") :].split(",")[0].strip()
                    start_s, _, end_s = range_spec.partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else total - 1
                    end = min(end, total - 1)
                    if start > end or start >= total:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk = data[start : end + 1]
                    self._send_bytes(
                        chunk,
                        content_type=mime,
                        status=HTTPStatus.PARTIAL_CONTENT,
                        extra_headers=[
                            ("Accept-Ranges", "bytes"),
                            ("Content-Range", f"bytes {start}-{end}/{total}"),
                            cache_header,
                        ],
                    )
                    return

                headers: List[Tuple[str, str]] = [("Accept-Ranges", "bytes"), cache_header]
                if download:
                    safe_name = urllib.parse.quote(fname)
                    headers.append(("Content-Disposition", f"attachment; filename*=UTF-8''{safe_name}"))
                    self._send_bytes(data, content_type=mime, status=HTTPStatus.OK, extra_headers=headers)
                    return

                out_bytes, out_mime, peaks_b64, dur_sec = _prepare_preview_audio(
                    f"ds:{ds_id}:{subset}:{split}:{row_idx_raw}:{mode}", data, mime
                )
                if peaks_b64:
                    headers.append(("X-Wave-Peaks", peaks_b64))
                if dur_sec is not None:
                    headers.append(("X-Wave-Duration", str(dur_sec)))
                self._send_bytes(
                    out_bytes,
                    content_type=out_mime,
                    status=HTTPStatus.OK,
                    compress=(out_mime == "audio/wav"),
                    compress_level=1,
                    extra_headers=headers,
                )
                return

            if parsed.path == "/api/runs":
                if manager is None:
                    self._send_json({"runs": []})
                    return
                refresh = qs.get("refresh", ["0"])[0] == "1"
                q = qs.get("q", [""])[0]
                if refresh:
                    manager.refresh_runs()
                runs = manager.list_runs(query=q)
                self._send_json({"runs": runs})
                return

            if parsed.path == "/api/records":
                if manager is None:
                    self._send_json({"error": "No evaluation outputs_dir configured."}, status=HTTPStatus.NOT_FOUND)
                    return
                run_id = qs.get("run", [""])[0] or None
                q = qs.get("q", [""])[0]
                sort_by = qs.get("sort", ["score_desc"])[0]
                page = int(qs.get("page", ["1"])[0])
                page_size = int(qs.get("page_size", ["30"])[0])
                min_score_raw = qs.get("min_score", [None])[0]
                min_score = float(min_score_raw) if min_score_raw not in (None, "") else None
                error_type = qs.get("error_type", [""])[0] or ""
                try:
                    res = manager.search(
                        run_id=run_id,
                        query=q,
                        sort_by=sort_by,
                        min_score=min_score,
                        error_type=error_type,
                        page=page,
                        page_size=page_size,
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return

            if parsed.path == "/api/audio":
                if manager is None:
                    self._send_json({"error": "No evaluation outputs_dir configured."}, status=HTTPStatus.NOT_FOUND)
                    return
                run_id = qs.get("run", [""])[0] or None
                sample_id = qs.get("id", [""])[0]
                audio_mode = qs.get("mode", ["auto"])[0] or "auto"
                download = qs.get("download", ["0"])[0] == "1"
                if not sample_id:
                    self._send_json({"error": "Missing 'id' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                    return
                t0 = time.monotonic()
                cache_header = ("Cache-Control", "private, max-age=3600")
                range_header = self.headers.get("Range")

                # Fast single-pass preview path (non-download, non-Range) — avoids double decode/encode!
                if not download and not (range_header and range_header.startswith("bytes=")):
                    try:
                        out_bytes, out_mime, fname, peaks_b64, dur_sec = manager.get_preview_audio(
                            sample_id, run_id=run_id, audio_mode=audio_mode
                        )
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                        return
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    srv_ms = int(round((time.monotonic() - t0) * 1000))
                    headers: List[Tuple[str, str]] = [
                        ("Accept-Ranges", "bytes"),
                        cache_header,
                        ("X-Server-Ms", str(srv_ms)),
                    ]
                    if peaks_b64:
                        headers.append(("X-Wave-Peaks", peaks_b64))
                    if dur_sec is not None:
                        headers.append(("X-Wave-Duration", str(dur_sec)))
                    self._send_bytes(
                        out_bytes,
                        content_type=out_mime,
                        status=HTTPStatus.OK,
                        compress=(out_mime == "audio/wav"),
                        compress_level=1,
                        extra_headers=headers,
                    )
                    return

                try:
                    data, mime, fname = manager.get_audio_bytes(
                        sample_id, run_id=run_id, audio_mode=audio_mode
                    )
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return

                total = len(data)
                if range_header and range_header.startswith("bytes=") and not download:
                    range_spec = range_header[len("bytes=") :].split(",")[0].strip()
                    start_s, _, end_s = range_spec.partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else total - 1
                    end = min(end, total - 1)
                    if start > end or start >= total:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk = data[start : end + 1]
                    self._send_bytes(
                        chunk,
                        content_type=mime,
                        status=HTTPStatus.PARTIAL_CONTENT,
                        extra_headers=[
                            ("Accept-Ranges", "bytes"),
                            ("Content-Range", f"bytes {start}-{end}/{total}"),
                            cache_header,
                        ],
                    )
                    return

                headers = [("Accept-Ranges", "bytes"), cache_header]
                if download:
                    safe_name = urllib.parse.quote(fname)
                    headers.append(("Content-Disposition", f"attachment; filename*=UTF-8''{safe_name}"))
                    self._send_bytes(data, content_type=mime, status=HTTPStatus.OK, extra_headers=headers)
                    return

            self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive Web UI to browse multiple eval output directories and listen to audio."
    )
    parser.add_argument(
        "--datasets_dir",
        type=str,
        default=None,
        help=f"Optional root directory of raw datasets to browse lazily in Tab 1 (e.g. {get_data_root()}).",
    )
    parser.add_argument(
        "--browse_data",
        nargs="+",
        default=[],
        help="Optional explicit dataset path(s) (HF dir / JSONL dir / JSONL file) to browse lazily in Tab 1.",
    )
    parser.add_argument(
        "--outputs_dir",
        type=str,
        default=None,
        help="Root directory containing one or more eval output subdirectories (e.g. outputs/).",
    )
    parser.add_argument(
        "--eval_results",
        type=str,
        default=None,
        help="Path to a single eval_results.jsonl (or a directory, treated same as --outputs_dir).",
    )
    parser.add_argument(
        "--data_cfg",
        nargs="+",
        default=[],
        help="Optional eval data YAML(s) (e.g. configs/eval/zh_aishell.yaml configs/eval/en_librispeech.yaml).",
    )
    parser.add_argument(
        "--eval_data",
        nargs="+",
        default=[],
        help=(
            "Optional dataset path(s) for audio lookup. Supports PATH or PATH:SUBSET:SPLIT, "
            f"e.g. --eval_data {get_data_root()}/AISHELL-1 {get_data_root()}/librispeech_asr:clean:test"
        ),
    )
    parser.add_argument("--eval_format", type=str, default=None, help="huggingface | kaldi | jsonl")
    parser.add_argument("--eval_subset", type=str, default=None, help="Default HF dataset subset/config name.")
    parser.add_argument("--eval_split", type=str, default="test", help="Default HF dataset split name.")
    parser.add_argument("--field_map", nargs="*", default=[], help="e.g. --field_map id=WavPath audio=audio")
    parser.add_argument("--audio_root", type=str, default="", help="Optional root for relative audio file paths.")
    parser.add_argument("--override", nargs="*", default=[], help="Dot-notation config overrides for --data_cfg.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (default 0.0.0.0).")
    parser.add_argument("--port", type=int, default=7860, help="HTTP port (default 7860).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    outputs_dir: Optional[Path] = Path(args.outputs_dir) if args.outputs_dir else None
    eval_results_path: Optional[Path] = None

    if args.eval_results:
        p = Path(args.eval_results)
        if p.is_dir():
            outputs_dir = p
        else:
            eval_results_path = p

    if outputs_dir is None and eval_results_path is None:
        default_dir = Path("outputs")
        if default_dir.is_dir():
            outputs_dir = default_dir

    ds_specs: List[Dict[str, Any]] = []
    extra_browse_paths: List[str] = list(args.browse_data or [])
    for cfg_path in args.data_cfg:
        cfg = load_config(data_cfg=cfg_path, overrides=args.override)
        raw_spec = cfg.get("data", {}).get("eval") or cfg.get("data", {}).get("val")
        if raw_spec is not None:
            ds_specs.append(dict(raw_spec))
            p_cand = raw_spec.get("path") or raw_spec.get("manifest_path") or raw_spec.get("data_dir")
            if p_cand:
                extra_browse_paths.append(str(p_cand))

    fmap = _parse_field_map(args.field_map)
    for raw_src in args.eval_data:
        extra_browse_paths.append(raw_src)
        ds_specs.append(
            _parse_eval_data_arg(
                raw_src,
                default_format=args.eval_format,
                default_subset=args.eval_subset,
                default_split=args.eval_split,
                default_field_map=fmap or None,
            )
        )

    datasets_dir = Path(args.datasets_dir) if args.datasets_dir else None
    ds_explorer = DatasetExplorerManager(
        datasets_dir=datasets_dir,
        extra_paths=extra_browse_paths,
        audio_root=args.audio_root,
    )

    manager: Optional[EvalRunManager] = None
    if outputs_dir is not None or eval_results_path is not None:
        audio_resolver = MultiAudioResolver(
            ds_specs=ds_specs, audio_root=args.audio_root, ds_explorer=ds_explorer
        )
        manager = EvalRunManager(
            outputs_dir=outputs_dir,
            eval_results_path=eval_results_path,
            audio_resolver=audio_resolver,
        )

    if manager is None and not ds_explorer.list_datasets():
        raise ValueError(
            "Please provide at least one of --datasets_dir, --browse_data, --outputs_dir, or --eval_results."
        )

    class _FastShutdownHTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        block_on_close = False
        allow_reuse_address = True

    server = _FastShutdownHTTPServer((args.host, args.port), make_handler(manager, ds_explorer))

    def _handle_term(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt()

    try:
        import signal

        signal.signal(signal.SIGTERM, _handle_term)
    except Exception:
        pass

    print("=" * 72)
    print(f"Audio Eval Browser running at: http://127.0.0.1:{args.port}")
    print(f"If on remote Linux server, forward port locally via:")
    print(f"  ssh -L {args.port}:127.0.0.1:{args.port} <user>@<server_ip>")
    print("Press Ctrl+C to stop.")
    print("=" * 72)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nShutting down Audio Eval Browser...", flush=True)
        try:
            server.server_close()
        except Exception:
            pass
        # Exit immediately so lingering background stats/ThreadPoolExecutor workers don't block Ctrl+C
        os._exit(0)


if __name__ == "__main__":
    main()
