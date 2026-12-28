"""Unified text & waveform recognizability filters for TS-ASR evaluation and enrollment.

Prevents invalid samples where either the target mixture (``mix_audio``) or enrollment reference
(``ref_audio``) contains no recognizable lexical speech (e.g. 1-character backchannels/grunts
like ``嗯。`` / ``啊。`` / ``对。``, English fillers like ``Mm-hmm.`` / ``Yeah.``, punctuation-only
strings, or silent/near-silent audio slices).
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None  # type: ignore[assignment]

_THREAD_LOCAL = threading.local()
_MAX_CACHED_SF_HANDLES = 8


def _get_cached_soundfile(path_str: str) -> Any:
    """Per-thread LRU cache of open ``sf.SoundFile`` handles (avoids thousands of NFS open/close calls)."""
    cache: Optional["OrderedDict[str, Any]"] = getattr(_THREAD_LOCAL, "sf_cache", None)
    if cache is None:
        cache = OrderedDict()
        _THREAD_LOCAL.sf_cache = cache
    fh = cache.get(path_str)
    if fh is not None and not getattr(fh, "closed", False):
        cache.move_to_end(path_str)
        return fh
    fh = sf.SoundFile(path_str)
    cache[path_str] = fh
    while len(cache) > _MAX_CACHED_SF_HANDLES:
        _, old_fh = cache.popitem(last=False)
        try:
            old_fh.close()
        except Exception:
            pass
    return fh

_MARKUP_RE = re.compile(
    r"(<[^>]+>|\[[^\]]+\]|\([^)]*\)|\*+|\$+|SIL|NOISE|LAUGHTER|MUSIC|APPLAUSE)",
    flags=re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:['-][a-zA-Z0-9]+)*")

# Pure backchannel / grunt / interjection characters (only rejected when the ENTIRE utterance
# consists exclusively of these filler characters with no lexical content).
ZH_FILLER_CHARS = frozenset("嗯啊哦呃唉哎噢哼喂哈呵嘿嘶嘘唔呐嘛呀吧呢哇喔诶")

# Pure English backchannels / grunts / fillers (only rejected when EVERY token in the utterance
# belongs to this set, e.g. "Mm-hmm.", "Yeah.", "Um uh-huh.", "Okay.").
EN_FILLER_WORDS = frozenset(
    {
        "uh",
        "um",
        "umm",
        "uhh",
        "uh-huh",
        "uhhuh",
        "mm",
        "mmm",
        "mm-hmm",
        "mmhmm",
        "mhm",
        "hm",
        "hmm",
        "hmmm",
        "ah",
        "ahh",
        "oh",
        "ohh",
        "eh",
        "er",
        "erm",
        "huh",
        "ha",
        "haha",
        "hehe",
        "yeah",
        "yep",
        "yup",
        "ya",
        "nah",
        "nope",
        "okay",
        "ok",
        "o.k",
    }
)


def extract_lexical_units(text: str) -> Tuple[list[str], list[str]]:
    """Strip corpus noise/markup tags and return ``(zh_chars, en_words_lower)``."""
    cleaned = _MARKUP_RE.sub(" ", str(text or ""))
    zh_chars = _CJK_RE.findall(cleaned)
    en_words = [w.lower() for w in _LATIN_WORD_RE.findall(cleaned)]
    return zh_chars, en_words


def is_pure_filler(text: str) -> bool:
    """Return True if ``text`` contains no recognizable lexical words (empty or pure fillers/grunts)."""
    zh_chars, en_words = extract_lexical_units(text)
    if not zh_chars and not en_words:
        return True
    zh_all_filler = all(ch in ZH_FILLER_CHARS for ch in zh_chars) if zh_chars else True
    en_all_filler = all(w in EN_FILLER_WORDS for w in en_words) if en_words else True
    return zh_all_filler and en_all_filler


def is_recognizable_speech_text(
    text: str,
    *,
    min_zh_chars: int = 2,
    min_en_words: int = 2,
    reject_pure_filler: bool = True,
) -> bool:
    """Check whether ``text`` has enough recognizable lexical content for TS-ASR evaluation.

    Rules:
        - Must contain at least one CJK character or alphanumeric word after stripping markup/punctuation.
        - If ``reject_pure_filler=True``, rejects utterances made purely of backchannels/grunts
          (e.g. ``嗯。``, ``嗯嗯。``, ``啊。``, ``Mm-hmm.``, ``Yeah.``, ``Um uh.``).
        - Pure Chinese utterances require ``len(zh_chars) >= min_zh_chars`` (default 2, filtering
          all 1-char interjections like ``嗯。`` / ``啊。`` / ``对。`` / ``哦。``).
        - Pure English utterances require ``len(en_words) >= min_en_words`` (default 2, filtering
          isolated 1-word fragments like ``Yeah.`` / ``Right.`` / ``Okay.``).
        - Mixed ZH+EN code-switched utterances require ``len(zh_chars) + len(en_words) >= min(min_zh_chars, min_en_words)``.
    """
    zh_chars, en_words = extract_lexical_units(text)
    if not zh_chars and not en_words:
        return False
    if reject_pure_filler and is_pure_filler(text):
        return False

    if zh_chars and not en_words:
        return len(zh_chars) >= min_zh_chars
    if en_words and not zh_chars:
        return len(en_words) >= min_en_words
    # Code-switched ZH + EN
    return (len(zh_chars) + len(en_words)) >= max(min_zh_chars, min_en_words)


def is_recognizable_target(
    text: str,
    *,
    min_zh_chars: int = 2,
    min_en_words: int = 2,
) -> bool:
    """Validate a positive TS-ASR target transcription (``mix_audio``)."""
    return is_recognizable_speech_text(
        text,
        min_zh_chars=min_zh_chars,
        min_en_words=min_en_words,
        reject_pure_filler=True,
    )


def is_recognizable_ref(
    text: str,
    *,
    min_zh_chars: int = 4,
    min_en_words: int = 3,
) -> bool:
    """Validate an enrollment reference transcription (``ref_audio``) so timbre cues are clear."""
    return is_recognizable_speech_text(
        text,
        min_zh_chars=min_zh_chars,
        min_en_words=min_en_words,
        reject_pure_filler=True,
    )


def check_waveform_audible(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    min_rms: float = 0.001,
    min_peak: float = 0.008,
    min_active_ratio: float = 0.05,
    frame_rms_thresh: float = 0.001,
) -> bool:
    """Verify a mono float waveform contains genuine audible signal (not silence / zeroed slice)."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return False
    peak = float(np.max(np.abs(arr)))
    if peak < min_peak:
        return False
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < min_rms:
        return False

    frame_len = max(1, int(round(0.02 * sample_rate)))  # 20ms frames
    n_frames = arr.size // frame_len
    if n_frames > 0:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active_ratio = float(np.mean(frame_rms >= frame_rms_thresh))
        if active_ratio < min_active_ratio:
            return False
    return True


def check_audio_slice_audible(
    audio_path: Union[str, Path],
    *,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    channel: Optional[int] = None,
    is_ref: bool = False,
) -> bool:
    """Fast O(1) disk slice energy check ensuring an audio segment is neither missing nor silent.

    Uses slightly stricter thresholds for ``is_ref=True`` (enrollment reference must be clearly
    audible) and conservative thresholds for ``is_ref=False`` (preserving quiet far-field mixes).
    """
    p = Path(str(audio_path))
    if not p.is_file():
        return False
    if sf is None:
        return True

    try:
        if start_sec is not None or end_sec is not None:
            f = _get_cached_soundfile(str(p))
            sr = int(f.samplerate)
            total_frames = len(f)
            s_frame = max(0, min(total_frames, int(round((start_sec or 0.0) * sr))))
            e_frame = (
                max(s_frame, min(total_frames, int(round(end_sec * sr))))
                if end_sec is not None
                else total_frames
            )
            n_frames = e_frame - s_frame
            if n_frames <= 0:
                return False
            f.seek(s_frame)
            data = f.read(frames=n_frames, dtype="float32", always_2d=True)
        else:
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    except Exception:
        return False

    if data.size == 0:
        return False
    if channel is not None and data.shape[1] > 0:
        ch = max(0, min(data.shape[1] - 1, int(channel)))
        mono = data[:, ch]
    else:
        mono = data.mean(axis=1)

    if is_ref:
        return check_waveform_audible(
            mono,
            sample_rate=sr,
            min_rms=0.002,
            min_peak=0.012,
            min_active_ratio=0.10,
            frame_rms_thresh=0.002,
        )
    return check_waveform_audible(
        mono,
        sample_rate=sr,
        min_rms=0.0008,
        min_peak=0.006,
        min_active_ratio=0.05,
        frame_rms_thresh=0.0008,
    )
