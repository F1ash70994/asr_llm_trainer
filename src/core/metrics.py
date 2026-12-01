"""Evaluation metric registry: WER, CER, BLEU, and Accuracy."""

from __future__ import annotations

import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from src.core.registry import METRIC_REGISTRY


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


@METRIC_REGISTRY.register("wer")
class WERMetric(BaseMetric):
    """Word Error Rate (lower is better), ideal for English and space-delimited ASR."""

    primary_key = "wer"
    higher_is_better = False

    def __init__(self, lowercase: bool = True, remove_punct: bool = True) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct

    def _tokenize(self, text: str) -> List[str]:
        norm = normalize_text(text, lowercase=self.lowercase, remove_punct=self.remove_punct)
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

    def __init__(self, lowercase: bool = True, remove_punct: bool = True) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct

    def _tokenize(self, text: str) -> List[str]:
        norm = normalize_text(text, lowercase=self.lowercase, remove_punct=self.remove_punct)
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

    def __init__(self, max_order: int = 4, smooth: bool = True) -> None:
        self.max_order = max_order
        self.smooth = smooth

    @staticmethod
    def _ngrams(tokens: Sequence[str], n: int) -> Counter:
        return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))

    def compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
        if len(predictions) != len(references):
            raise ValueError(
                f"BLEUMetric length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )
        try:
            import sacrebleu

            result = sacrebleu.corpus_bleu(list(predictions), [list(references)])
            return {"bleu": float(result.score)}
        except ImportError:
            pass

        matches = [0] * self.max_order
        possible = [0] * self.max_order
        pred_len = 0
        ref_len = 0

        for pred, ref in zip(predictions, references):
            p_toks = normalize_text(pred, lowercase=True, remove_punct=False).split()
            r_toks = normalize_text(ref, lowercase=True, remove_punct=False).split()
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

    def __init__(self, lowercase: bool = True, remove_punct: bool = True) -> None:
        self.lowercase = lowercase
        self.remove_punct = remove_punct

    def _norm(self, text: str) -> str:
        return normalize_text(text, lowercase=self.lowercase, remove_punct=self.remove_punct)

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
