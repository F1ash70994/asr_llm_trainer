"""Evaluation metric registry: WER, CER, BLEU, and Accuracy."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.core.registry import METRIC_REGISTRY

logger = logging.getLogger(__name__)

VALID_TEXT_NORMALIZERS = {
    "default",
    "basic",
    "builtin",
    "whisper_en",
    "whisper_english",
    "en",
    "whisper_zh",
    "whisper_chinese",
    "zh",
    "auto",
    "none",
    "raw",
}

_NORMALIZER_ALIASES: Dict[str, str] = {
    "default": "default",
    "basic": "default",
    "builtin": "default",
    "whisper_en": "whisper_en",
    "whisper_english": "whisper_en",
    "en": "whisper_en",
    "whisper_zh": "whisper_zh",
    "whisper_chinese": "whisper_zh",
    "zh": "whisper_zh",
    "auto": "auto",
    "none": "none",
    "raw": "none",
}


def _strip_punctuation(text: str) -> str:
    """Remove Unicode punctuation and symbols while preserving CJK/Latin letters and digits."""
    chars: List[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            chars.append(" ")
        else:
            chars.append(ch)
    return "".join(chars)


def normalize_text(text: str, *, lowercase: bool = True, remove_punct: bool = True) -> str:
    """Normalize prediction/reference text for fair ASR/QA evaluation."""
    s = unicodedata.normalize("NFKC", text).strip()
    if lowercase:
        s = s.lower()
    if remove_punct:
        s = _strip_punctuation(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def resolve_text_normalizer_name(
    normalizer: Optional[str],
    *,
    metric_name: str = "wer",
) -> str:
    """Resolve text normalizer name/alias into canonical ``default``, ``whisper_en``, ``whisper_zh``, or ``none``."""
    raw = "default" if normalizer is None else str(normalizer).strip().lower()
    if not raw:
        raw = "default"
    canonical = _NORMALIZER_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(
            f"Unsupported text_normalizer '{normalizer}'. "
            "Choose from: 'default', 'whisper_en', 'whisper_zh', 'auto', or 'none'."
        )
    if canonical == "auto":
        m = metric_name.lower()
        if m in {"wer", "ts_wer", "ts-wer"}:
            return "whisper_en"
        if m in {"cer", "ts_cer", "ts-cer"}:
            return "whisper_zh"
        return "default"
    return canonical


def _load_whisper_english_normalizer() -> Callable[[str], str]:
    """Instantiate Whisper's English text normalizer from ``whisper_normalizer`` (or fallbacks)."""
    try:
        from whisper_normalizer.english import EnglishTextNormalizer

        return EnglishTextNormalizer()
    except ImportError:
        pass

    try:
        from whisper_normalizer import Normalizer

        return Normalizer("en")
    except ImportError:
        pass

    try:
        from whisper.normalizers.english import EnglishTextNormalizer

        return EnglishTextNormalizer()
    except ImportError:
        pass

    try:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        logger.warning(
            "Neither `whisper-normalizer` nor `openai-whisper` is installed; falling back to "
            "`transformers.models.whisper.english_normalizer.EnglishTextNormalizer({})` "
            "(without UK->US spelling dictionary). Install `pip install whisper-normalizer` "
            "for full Whisper English normalization parity."
        )
        return EnglishTextNormalizer({})
    except ImportError as exc:
        raise ImportError(
            "text_normalizer='whisper_en' requires `whisper-normalizer` (recommended), "
            "`openai-whisper`, or `transformers`. Install via: pip install whisper-normalizer"
        ) from exc


def _load_whisper_chinese_normalizer() -> Callable[[str], str]:
    """Instantiate Whisper's Chinese text normalizer from ``whisper_normalizer`` (or fallbacks)."""
    try:
        from whisper_normalizer import Normalizer

        return Normalizer("zh")
    except ImportError:
        pass

    try:
        from whisper_normalizer.international import ChineseTextNormalizer

        return ChineseTextNormalizer()
    except ImportError:
        pass

    try:
        from whisper_normalizer.chinese import ChineseTextNormalizer

        return ChineseTextNormalizer()
    except ImportError:
        pass

    try:
        from whisper_normalizer.basic import BasicTextNormalizer

        logger.warning(
            "Installed `whisper_normalizer` does not expose `Normalizer('zh')` or "
            "`ChineseTextNormalizer`; falling back to `whisper_normalizer.basic.BasicTextNormalizer()`. "
            "Upgrade via `pip install -U whisper-normalizer` for full Chinese normalization."
        )
        return BasicTextNormalizer()
    except ImportError:
        pass

    try:
        from whisper.normalizers.basic import BasicTextNormalizer

        logger.warning(
            "`whisper-normalizer` is not installed; falling back to `whisper.normalizers.basic.BasicTextNormalizer()`. "
            "Install `pip install -U whisper-normalizer` for dedicated Chinese normalization."
        )
        return BasicTextNormalizer()
    except ImportError:
        pass

    try:
        from transformers.models.whisper.english_normalizer import BasicTextNormalizer

        logger.warning(
            "`whisper-normalizer` is not installed; falling back to "
            "`transformers.models.whisper.english_normalizer.BasicTextNormalizer()`. "
            "Install `pip install -U whisper-normalizer` for dedicated Chinese normalization."
        )
        return BasicTextNormalizer()
    except ImportError as exc:
        raise ImportError(
            "text_normalizer='whisper_zh' requires `whisper-normalizer`. "
            "Install via: pip install -U whisper-normalizer"
        ) from exc


def build_text_normalizer(
    normalizer: Optional[str] = "default",
    *,
    metric_name: str = "wer",
    lowercase: bool = True,
    remove_punct: bool = True,
) -> Callable[[str], str]:
    """Build a callable text normalizer (``default`` | ``whisper_en`` | ``whisper_zh`` | ``auto`` | ``none``)."""
    resolved = resolve_text_normalizer_name(normalizer, metric_name=metric_name)
    if resolved == "default":
        return lambda text: normalize_text(
            str(text or ""), lowercase=lowercase, remove_punct=remove_punct
        )
    if resolved == "none":
        return lambda text: re.sub(
            r"\s+", " ", unicodedata.normalize("NFKC", str(text or ""))
        ).strip()
    if resolved == "whisper_en":
        whisper_norm = _load_whisper_english_normalizer()
        # Strip bracket punctuation BEFORE Whisper's EnglishTextNormalizer so it
        # keeps meaningful text inside (...) and [...] instead of deleting it
        # (e.g. "Fathom (6 feet)" -> "fathom 6 feet").
        bracket_re = re.compile(r"[()\[\]（）【】]")
        return lambda text: str(whisper_norm(bracket_re.sub(" ", str(text or "")))).strip()
    if resolved == "whisper_zh":
        whisper_norm = _load_whisper_chinese_normalizer()
        # Strip word-segmentation spaces between CJK characters (e.g. AISHELL-1 references
        # like "二十二  二零一五") BEFORE running Chinese ITN so REF and continuous PRD
        # receive identical input while preserving spaces around Latin/English words.
        cjk_space_re = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
        return lambda text: str(whisper_norm(cjk_space_re.sub("", str(text or "")))).strip()
    raise ValueError(f"Unsupported resolved text_normalizer: '{resolved}'.")


def _edit_distance_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int, int]:
    """Compute Levenshtein edit distance and (substitutions, deletions, insertions, total_errors)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m, m
    if m == 0:
        return 0, n, 0, n

    # dp[i][j] = (total_edits, subs, dels, ins)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                row_cur[j] = row_prev[j - 1]
            else:
                sub = row_prev[j - 1]
                delete = row_prev[j]
                ins = row_cur[j - 1]
                best_sub = (sub[0] + 1, sub[1] + 1, sub[2], sub[3])
                best_del = (delete[0] + 1, delete[1], delete[2] + 1, delete[3])
                best_ins = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
                row_cur[j] = min(best_sub, best_del, best_ins, key=lambda x: x[0])

    total, subs, dels, ins = dp[n][m]
    return subs, dels, ins, total


class BaseMetric(ABC):
    """Abstract base class for evaluation metrics."""

    primary_key: str = "score"
    higher_is_better: bool = True

    @abstractmethod
    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        """Compute corpus-level metric dictionary."""

    @abstractmethod
    def score_sample(self, prediction: str, reference: str) -> float:
        """Compute per-sample error/score (used for badcase ranking)."""

    def is_worse(self, score_a: float, score_b: float) -> bool:
        """Return True if ``score_a`` is worse than ``score_b``."""
        return score_a < score_b if self.higher_is_better else score_a > score_b

    def classify_sample(self, prediction: str, reference: str) -> Optional[str]:
        """Optional per-sample error category (overridden by specialized metrics such as TS-ASR)."""
        return None

    def select_badcases(
        self,
        records: Sequence[Dict[str, Any]],
        limit: int,
    ) -> Optional[List[Dict[str, Any]]]:
        """Optional custom badcase selector (returning ``None`` falls back to standard score sorting)."""
        return None


@METRIC_REGISTRY.register("wer")
class WERMetric(BaseMetric):
    """Word Error Rate (lower is better), ideal for English and space-delimited ASR."""

    primary_key = "wer"
    higher_is_better = False

    def __init__(
        self,
        lowercase: bool = True,
        remove_punct: bool = True,
        normalizer: str = "default",
    ) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.normalizer_name = resolve_text_normalizer_name(normalizer, metric_name="wer")
        self._normalizer = build_text_normalizer(
            self.normalizer_name,
            metric_name="wer",
            lowercase=self.lowercase,
            remove_punct=self.remove_punct,
        )

    def _tokenize(self, text: str) -> List[str]:
        norm = self._normalizer(text)
        return norm.split() if norm else []

    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        if len(predictions) != len(references):
            raise ValueError(
                f"WERMetric length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )
        total_subs = total_dels = total_ins = total_ref_words = 0
        for pred, ref in zip(predictions, references):
            ref_words = self._tokenize(ref)
            hyp_words = self._tokenize(pred)
            subs, dels, ins, _ = _edit_distance_ops(ref_words, hyp_words)
            total_subs += subs
            total_dels += dels
            total_ins += ins
            total_ref_words += len(ref_words)

        denom = max(total_ref_words, 1)
        total_err = total_subs + total_dels + total_ins
        return {
            "wer": total_err / denom,
            "wer_percent": 100.0 * total_err / denom,
            "sub_rate": total_subs / denom,
            "del_rate": total_dels / denom,
            "ins_rate": total_ins / denom,
            "total_ref_words": float(total_ref_words),
        }

    def score_sample(self, prediction: str, reference: str) -> float:
        ref_words = self._tokenize(reference)
        hyp_words = self._tokenize(prediction)
        _, _, _, edits = _edit_distance_ops(ref_words, hyp_words)
        if not ref_words:
            return 0.0 if not hyp_words else 1.0
        return edits / len(ref_words)


@METRIC_REGISTRY.register("cer")
class CERMetric(BaseMetric):
    """Character Error Rate (lower is better), ideal for Chinese/CJK and multilingual ASR."""

    primary_key = "cer"
    higher_is_better = False

    def __init__(
        self,
        lowercase: bool = True,
        remove_punct: bool = True,
        normalizer: str = "default",
    ) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.normalizer_name = resolve_text_normalizer_name(normalizer, metric_name="cer")
        self._normalizer = build_text_normalizer(
            self.normalizer_name,
            metric_name="cer",
            lowercase=self.lowercase,
            remove_punct=self.remove_punct,
        )

    def _tokenize(self, text: str) -> List[str]:
        norm = self._normalizer(text)
        return list(norm.replace(" ", ""))

    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        if len(predictions) != len(references):
            raise ValueError(
                f"CERMetric length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )
        total_subs = total_dels = total_ins = total_ref_chars = 0
        for pred, ref in zip(predictions, references):
            ref_chars = self._tokenize(ref)
            hyp_chars = self._tokenize(pred)
            subs, dels, ins, _ = _edit_distance_ops(ref_chars, hyp_chars)
            total_subs += subs
            total_dels += dels
            total_ins += ins
            total_ref_chars += len(ref_chars)

        denom = max(total_ref_chars, 1)
        total_err = total_subs + total_dels + total_ins
        return {
            "cer": total_err / denom,
            "cer_percent": 100.0 * total_err / denom,
            "sub_rate": total_subs / denom,
            "del_rate": total_dels / denom,
            "ins_rate": total_ins / denom,
            "total_ref_chars": float(total_ref_chars),
        }

    def score_sample(self, prediction: str, reference: str) -> float:
        ref_chars = self._tokenize(reference)
        hyp_chars = self._tokenize(prediction)
        _, _, _, edits = _edit_distance_ops(ref_chars, hyp_chars)
        if not ref_chars:
            return 0.0 if not hyp_chars else 1.0
        return edits / len(ref_chars)


@METRIC_REGISTRY.register("bleu")
class BLEUMetric(BaseMetric):
    """Corpus BLEU-4 metric (higher is better, 0~100 scale) for speech translation / captioning."""

    primary_key = "bleu"
    higher_is_better = True

    def __init__(
        self,
        max_order: int = 4,
        smooth: bool = True,
        normalizer: str = "default",
    ) -> None:
        self.max_order = max_order
        self.smooth = smooth
        self.normalizer_name = resolve_text_normalizer_name(normalizer, metric_name="bleu")
        self._normalizer = (
            build_text_normalizer(self.normalizer_name, metric_name="bleu")
            if self.normalizer_name != "default"
            else None
        )

    @staticmethod
    def _ngrams(tokens: Sequence[str], n: int) -> Counter:
        return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))

    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        if len(predictions) != len(references):
            raise ValueError(
                f"BLEUMetric length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )
        norm_preds = (
            [self._normalizer(p) for p in predictions]
            if self._normalizer is not None
            else list(predictions)
        )
        norm_refs = (
            [self._normalizer(r) for r in references]
            if self._normalizer is not None
            else list(references)
        )
        try:
            import sacrebleu

            result = sacrebleu.corpus_bleu(norm_preds, [norm_refs])
            return {"bleu": float(result.score)}
        except ImportError:
            pass

        matches = [0] * self.max_order
        possible = [0] * self.max_order
        pred_len = 0
        ref_len = 0

        for pred, ref in zip(norm_preds, norm_refs):
            p_toks = (
                pred.split()
                if self._normalizer is not None
                else normalize_text(pred, lowercase=True, remove_punct=False).split()
            )
            r_toks = (
                ref.split()
                if self._normalizer is not None
                else normalize_text(ref, lowercase=True, remove_punct=False).split()
            )
            pred_len += len(p_toks)
            ref_len += len(r_toks)
            for n in range(1, self.max_order + 1):
                p_ngrams = self._ngrams(p_toks, n)
                r_ngrams = self._ngrams(r_toks, n)
                overlap = p_ngrams & r_ngrams
                matches[n - 1] += sum(overlap.values())
                possible[n - 1] += max(len(p_toks) - n + 1, 0)

        if pred_len == 0:
            return {"bleu": 0.0}

        precisions: List[float] = []
        for i in range(self.max_order):
            if self.smooth:
                precisions.append((matches[i] + 1.0) / (possible[i] + 1.0))
            else:
                if matches[i] == 0 or possible[i] == 0:
                    return {"bleu": 0.0}
                precisions.append(matches[i] / possible[i])

        geo_mean = math.exp(sum(math.log(p) for p in precisions) / self.max_order)
        bp = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / max(pred_len, 1))
        return {"bleu": 100.0 * bp * geo_mean}

    def score_sample(self, prediction: str, reference: str) -> float:
        return self.compute([prediction], [reference])["bleu"]


@METRIC_REGISTRY.register("acc", aliases=["accuracy"])
class AccuracyMetric(BaseMetric):
    """Exact-match / normalized accuracy (higher is better) for Audio QA and classification."""

    primary_key = "acc"
    higher_is_better = True

    def __init__(
        self,
        lowercase: bool = True,
        remove_punct: bool = True,
        normalizer: str = "default",
    ) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.normalizer_name = resolve_text_normalizer_name(normalizer, metric_name="acc")
        self._normalizer = build_text_normalizer(
            self.normalizer_name,
            metric_name="acc",
            lowercase=self.lowercase,
            remove_punct=self.remove_punct,
        )

    def _norm(self, text: str) -> str:
        return self._normalizer(text)

    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        if len(predictions) != len(references):
            raise ValueError(
                f"AccuracyMetric length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )
        if not references:
            return {"acc": 0.0, "acc_percent": 0.0}
        correct = sum(1 for p, r in zip(predictions, references) if self._norm(p) == self._norm(r))
        acc = correct / len(references)
        return {
            "acc": acc,
            "acc_percent": 100.0 * acc,
            "correct": float(correct),
            "total": float(len(references)),
        }

    def score_sample(self, prediction: str, reference: str) -> float:
        return 1.0 if self._norm(prediction) == self._norm(reference) else 0.0


class _BaseTargetSpeakerASRMetric(BaseMetric):
    """Target-Speaker ASR metric suite following Xiaomi-CocktailASR-1 Section 4.2.

    Reports:
        - ``ts_wer`` / ``ts_cer`` (and ``*_percent``): error rate across positive samples.
        - ``non_empty_wer`` / ``non_empty_cer`` (and ``*_percent``): error rate on non-empty predictions
          among positive samples (isolating transcription accuracy from false rejections).
        - ``frr`` / ``frr_percent``: False Rejection Rate on positive samples (lower is better).
        - ``rr`` / ``rr_percent``: Rejection Rate on negative samples where reference is empty (higher is better).
        - ``far`` / ``far_percent``: False Alarm Rate on negative samples (``1 - rr``).
        - ``overall_wer`` / ``overall_cer``: corpus error rate including insertions on negative samples.
    """

    higher_is_better = False
    _unit: str = "wer"  # "wer" or "cer"

    def __init__(
        self,
        lowercase: bool = True,
        remove_punct: bool = True,
        normalizer: str = "default",
    ) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.normalizer_name = resolve_text_normalizer_name(normalizer, metric_name=self.primary_key)
        self._normalizer = build_text_normalizer(
            self.normalizer_name,
            metric_name=self.primary_key,
            lowercase=self.lowercase,
            remove_punct=self.remove_punct,
        )

    def _tokenize(self, text: str) -> List[str]:
        norm = self._normalizer(text)
        if not norm:
            return []
        if self._unit == "cer":
            return list(norm.replace(" ", ""))
        return norm.split()

    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        if len(predictions) != len(references):
            raise ValueError(
                f"{type(self).__name__} length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )

        pos_subs = pos_dels = pos_ins = pos_ref_toks = 0
        ne_subs = ne_dels = ne_ins = ne_ref_toks = 0
        neg_ins = 0
        num_pos = num_false_reject = 0
        num_neg = num_correct_reject = 0

        for pred, ref in zip(predictions, references):
            ref_toks = self._tokenize(ref)
            hyp_toks = self._tokenize(pred)

            if not ref_toks:
                num_neg += 1
                if not hyp_toks:
                    num_correct_reject += 1
                else:
                    neg_ins += len(hyp_toks)
                continue

            num_pos += 1
            subs, dels, ins, _ = _edit_distance_ops(ref_toks, hyp_toks)
            pos_subs += subs
            pos_dels += dels
            pos_ins += ins
            pos_ref_toks += len(ref_toks)

            if not hyp_toks:
                num_false_reject += 1
            else:
                ne_subs += subs
                ne_dels += dels
                ne_ins += ins
                ne_ref_toks += len(ref_toks)

        u = self._unit
        pos_err = pos_subs + pos_dels + pos_ins
        ts_err_rate = pos_err / max(pos_ref_toks, 1) if num_pos > 0 else 0.0
        ne_err = ne_subs + ne_dels + ne_ins
        ne_err_rate = ne_err / max(ne_ref_toks, 1) if ne_ref_toks > 0 else 0.0
        overall_err_rate = (pos_err + neg_ins) / max(pos_ref_toks, 1) if pos_ref_toks > 0 else float(neg_ins)

        frr = num_false_reject / num_pos if num_pos > 0 else 0.0
        rr = num_correct_reject / num_neg if num_neg > 0 else 0.0
        far = 1.0 - rr if num_neg > 0 else 0.0

        return {
            f"ts_{u}": ts_err_rate,
            f"ts_{u}_percent": 100.0 * ts_err_rate,
            f"non_empty_{u}": ne_err_rate,
            f"non_empty_{u}_percent": 100.0 * ne_err_rate,
            f"overall_{u}": overall_err_rate,
            f"overall_{u}_percent": 100.0 * overall_err_rate,
            "frr": frr,
            "frr_percent": 100.0 * frr,
            "rr": rr,
            "rr_percent": 100.0 * rr,
            "far": far,
            "far_percent": 100.0 * far,
            "num_positive": float(num_pos),
            "num_negative": float(num_neg),
        }

    def score_sample(self, prediction: str, reference: str) -> float:
        """Compute scale-aligned per-sample error for TS-ASR.

        - Positive sample: ``edits / len(ref_toks)`` (0.0 = exact, 1.0 = full miss / false rejection,
          >1.0 when hallucinated/confused speech exceeds reference length).
        - Negative sample (empty reference): ``0.0`` if correctly rejected else ``1.0`` (aligned with
          full failure on positive samples so long false alarms do not crowd out positive badcases).
        """
        ref_toks = self._tokenize(reference)
        hyp_toks = self._tokenize(prediction)
        if not ref_toks:
            return 0.0 if not hyp_toks else 1.0
        _, _, _, edits = _edit_distance_ops(ref_toks, hyp_toks)
        return edits / len(ref_toks)

    def classify_sample(self, prediction: str, reference: str) -> str:
        """Classify a TS-ASR sample into ``ok``, ``false_alarm``, ``false_rejection``, ``high_error``, or ``minor_error``."""
        ref_toks = self._tokenize(reference)
        hyp_toks = self._tokenize(prediction)
        if not ref_toks:
            return "ok" if not hyp_toks else "false_alarm"
        if not hyp_toks:
            return "false_rejection"
        _, _, _, edits = _edit_distance_ops(ref_toks, hyp_toks)
        if edits == 0:
            return "ok"
        err_rate = edits / len(ref_toks)
        return "high_error" if err_rate >= 0.5 else "minor_error"

    def select_badcases(
        self,
        records: Sequence[Dict[str, Any]],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Select balanced TS-ASR badcases across failure modes via round-robin over severity buckets."""
        if limit <= 0:
            return []

        bucket_order = ("high_error", "false_rejection", "false_alarm", "minor_error")
        buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in bucket_order}

        for rec in records:
            err_type = rec.get("error_type") or self.classify_sample(
                str(rec.get("prediction", "")), str(rec.get("reference", ""))
            )
            if err_type in buckets:
                buckets[err_type].append(rec)

        buckets["high_error"].sort(
            key=lambda r: (float(r.get("sample_score", 0.0)), len(str(r.get("reference", "")))),
            reverse=True,
        )
        buckets["false_rejection"].sort(
            key=lambda r: (len(str(r.get("reference", ""))), float(r.get("sample_score", 0.0))),
            reverse=True,
        )
        buckets["false_alarm"].sort(
            key=lambda r: len(self._tokenize(str(r.get("prediction", "")))),
            reverse=True,
        )
        buckets["minor_error"].sort(
            key=lambda r: float(r.get("sample_score", 0.0)),
            reverse=True,
        )

        # Round-robin across non-empty buckets so no single error type dominates badcases.jsonl
        selected: List[Dict[str, Any]] = []
        cursors = {k: 0 for k in bucket_order}
        while len(selected) < limit:
            progressed = False
            for b_name in bucket_order:
                idx = cursors[b_name]
                if idx < len(buckets[b_name]):
                    selected.append(buckets[b_name][idx])
                    cursors[b_name] = idx + 1
                    progressed = True
                    if len(selected) >= limit:
                        break
            if not progressed:
                break
        return selected


@METRIC_REGISTRY.register("ts_wer", aliases=["ts-wer"])
class TargetSpeakerWERMetric(_BaseTargetSpeakerASRMetric):
    """Target-Speaker Word Error Rate + FRR + RR + Non-empty WER (English TS-ASR)."""

    primary_key = "ts_wer"
    _unit = "wer"


@METRIC_REGISTRY.register("ts_cer", aliases=["ts-cer"])
class TargetSpeakerCERMetric(_BaseTargetSpeakerASRMetric):
    """Target-Speaker Character Error Rate + FRR + RR + Non-empty CER (Chinese/CJK TS-ASR)."""

    primary_key = "ts_cer"
    _unit = "cer"
