"""Multi-GPU distributed batch evaluator with all-gather aggregation, metric registry, and badcase dump."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from torch.utils.data import DataLoader
from tqdm import tqdm

import src.core.metrics  # noqa: F401  # ensure metrics are registered
from src.core.dist_utils import all_gather_object, broadcast_object, is_main_process
from src.core.logger import TensorBoardLogger
from src.core.metrics import BaseMetric, resolve_text_normalizer_name
from src.core.registry import METRIC_REGISTRY
from src.data.datasets.base import AudioSample, BaseAudioDataset
from src.data.sampler import DistributedSortedEvalSampler
from src.inference.predictor import AudioLLMPredictor

logger = logging.getLogger(__name__)


def _identity_collate(samples: List[AudioSample]) -> List[AudioSample]:
    return samples


class DistributedEvaluator:
    """Parallel multi-GPU evaluator reusing ``AudioLLMPredictor`` and ``METRIC_REGISTRY``.

    Pipeline (Section 4.6):
        1. Duration-sorted sharding via ``DistributedSortedEvalSampler`` (zero sample duplication).
        2. Parallel batched generation via ``AudioLLMPredictor.predict_batch()``.
        3. ``all_gather_object()`` collects ``(id, pred, ref, ...)`` to Rank-0 and deduplicates by ``id``.
        4. Computes metric(s) via ``METRIC_REGISTRY``, dumps ``eval_results.jsonl`` + worst
           ``badcases.jsonl`` + ``eval_summary.json``, and optionally logs ``val/<metric>`` to TensorBoard.
    """

    def __init__(
        self,
        predictor: AudioLLMPredictor,
        dataset: BaseAudioDataset,
        *,
        metric_name: str = "wer",
        text_normalizer: str = "default",
        output_dir: Union[str, Path] = "outputs/eval",
        batch_size: int = 16,
        num_workers: int = 2,
        generation_kwargs: Optional[Mapping[str, Any]] = None,
        num_badcases: int = 100,
        tb_logger: Optional[TensorBoardLogger] = None,
        global_step: int = 0,
    ) -> None:
        self.predictor = predictor
        self.dataset = dataset
        self.metric_name = metric_name.lower()
        self.text_normalizer = resolve_text_normalizer_name(
            text_normalizer, metric_name=self.metric_name
        )
        self.metric: BaseMetric = METRIC_REGISTRY.build(
            self.metric_name,
            normalizer=self.text_normalizer,
        )
        self.output_dir = Path(output_dir)
        self.batch_size = max(1, int(batch_size))
        self.num_workers = max(0, int(num_workers))
        self.generation_kwargs = dict(generation_kwargs or {})
        self.num_badcases = max(0, int(num_badcases))
        self.tb_logger = tb_logger
        self.global_step = int(global_step)

    def evaluate(self) -> Dict[str, Any]:
        """Run distributed evaluation across all ranks and return the summary dictionary."""
        sampler = DistributedSortedEvalSampler(self.dataset.get_durations())
        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            collate_fn=_identity_collate,
            pin_memory=False,
        )

        wall_start = time.perf_counter()
        local_records: List[Dict[str, Any]] = []
        total_batches = len(loader)
        log_every = max(1, min(25, total_batches // 10)) if total_batches > 0 else 1

        progress = tqdm(
            loader,
            total=total_batches,
            desc=f"Eval ({self.metric_name}/{self.text_normalizer})",
            disable=not is_main_process(),
            dynamic_ncols=True,
        )

        for batch_idx, batch_samples in enumerate(progress, start=1):
            preds = self.predictor.predict_batch(batch_samples, **self.generation_kwargs)
            for sample, pred in zip(batch_samples, preds):
                safe_meta = {
                    k: v
                    for k, v in (sample.metadata or {}).items()
                    if isinstance(v, (str, int, float, bool)) or v is None
                }
                rec_entry: Dict[str, Any] = {
                    "id": sample.id,
                    "prediction": pred.text,
                    "raw_prediction": pred.raw_text,
                    "reference": sample.target,
                    "prompt": sample.prompt,
                    "audio_path": sample.audio_path,
                    "duration": pred.audio_duration_sec,
                    "infer_time_sec": pred.infer_time_sec,
                    "rtf": pred.rtf,
                }
                if safe_meta:
                    rec_entry["metadata"] = safe_meta
                local_records.append(rec_entry)
            if is_main_process():
                elapsed = max(time.perf_counter() - wall_start, 1e-6)
                samples_done = len(local_records)
                speed = samples_done / elapsed
                progress.set_postfix(
                    samples=samples_done,
                    sps=f"{speed:.1f}/s",
                )
                if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches:
                    eta_sec = (total_batches - batch_idx) * (elapsed / batch_idx)
                    logger.info(
                        "Eval progress: batch %d/%d (%d local samples) | %.1f samples/s | elapsed %.1fs | ETA %.1fs",
                        batch_idx,
                        total_batches,
                        samples_done,
                        speed,
                        elapsed,
                        eta_sec,
                    )

        gathered_lists = all_gather_object(local_records)
        wall_elapsed = max(time.perf_counter() - wall_start, 1e-6)

        summary: Optional[Dict[str, Any]] = None
        if is_main_process():
            # Merge, deduplicate by sample id, and sort deterministically
            dedup: Dict[str, Dict[str, Any]] = {}
            for chunk in gathered_lists:
                for rec in chunk:
                    dedup[rec["id"]] = rec
            ordered_records = [dedup[k] for k in sorted(dedup.keys())]

            predictions = [r["prediction"] for r in ordered_records]
            references = [r["reference"] for r in ordered_records]
            metric_scores = self.metric.compute(predictions, references)

            error_counts: Dict[str, int] = {}
            for rec in ordered_records:
                rec["sample_score"] = float(
                    self.metric.score_sample(rec["prediction"], rec["reference"])
                )
                err_type = self.metric.classify_sample(rec["prediction"], rec["reference"])
                if err_type is not None:
                    rec["error_type"] = err_type
                    error_counts[err_type] = error_counts.get(err_type, 0) + 1

            total_audio_sec = sum(float(r["duration"]) for r in ordered_records)
            avg_rtf = (
                sum(float(r["rtf"]) for r in ordered_records) / max(len(ordered_records), 1)
            )
            effective_rtf = wall_elapsed / max(total_audio_sec, 1e-6) if total_audio_sec > 0 else 0.0

            summary = {
                "metric_name": self.metric_name,
                "text_normalizer": self.text_normalizer,
                "num_samples": len(ordered_records),
                "total_audio_seconds": total_audio_sec,
                "wall_time_seconds": wall_elapsed,
                "avg_sample_rtf": avg_rtf,
                "effective_system_rtf": effective_rtf,
                "metrics": metric_scores,
            }
            if error_counts:
                summary["error_breakdown"] = dict(sorted(error_counts.items()))

            # Optional per-subgroup metric breakdown (e.g., scenario / snr_db for TS-ASR stress tests)
            subgroup_key: Optional[str] = None
            for candidate_key in ("scenario", "subset", "snr_db"):
                if any(candidate_key in (r.get("metadata") or {}) for r in ordered_records):
                    subgroup_key = candidate_key
                    break
            if subgroup_key is not None:
                grouped: Dict[str, List[Dict[str, Any]]] = {}
                for rec in ordered_records:
                    val = (rec.get("metadata") or {}).get(subgroup_key, "unknown")
                    grouped.setdefault(str(val), []).append(rec)
                if len(grouped) > 1:
                    summary["subgroup_by"] = subgroup_key
                    summary["subgroup_metrics"] = {
                        grp_name: {
                            "num_samples": len(grp_recs),
                            **self.metric.compute(
                                [r["prediction"] for r in grp_recs],
                                [r["reference"] for r in grp_recs],
                            ),
                        }
                        for grp_name, grp_recs in sorted(grouped.items())
                    }

            self._write_outputs(ordered_records, summary)

            if self.tb_logger is not None:
                primary_key = self.metric.primary_key
                val_log = {primary_key: metric_scores[primary_key]}
                for k, v in metric_scores.items():
                    if k != primary_key:
                        val_log[f"{primary_key}_{k}"] = v
                self.tb_logger.log_val_metrics(self.global_step, val_log)
                self.tb_logger.flush()

            logger.info(
                "Evaluation complete (%d samples, %.1fs audio in %.2fs, effective RTF=%.4f, normalizer=%s) | %s",
                len(ordered_records),
                total_audio_sec,
                wall_elapsed,
                effective_rtf,
                self.text_normalizer,
                ", ".join(f"{k}={v:.4f}" for k, v in metric_scores.items()),
            )

        summary = broadcast_object(summary, src=0)
        assert summary is not None
        return summary

    def _write_outputs(
        self,
        records: List[Dict[str, Any]],
        summary: Dict[str, Any],
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        results_path = self.output_dir / "eval_results.jsonl"
        with results_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Use metric-specific badcase selector when provided (e.g., TS-ASR balanced failure modes),
        # otherwise preserve standard worst-score-first sorting for general ASR/QA metrics.
        if self.num_badcases <= 0:
            badcases = []
        else:
            custom_badcases = self.metric.select_badcases(records, self.num_badcases)
            if custom_badcases is not None:
                badcases = custom_badcases
            else:
                reverse_sort = not self.metric.higher_is_better
                worst_first = sorted(records, key=lambda r: r["sample_score"], reverse=reverse_sort)
                badcases = worst_first[: self.num_badcases]

        badcase_path = self.output_dir / "badcases.jsonl"
        with badcase_path.open("w", encoding="utf-8") as f:
            for rec in badcases:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        summary_path = self.output_dir / "eval_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(
            "Saved evaluation artifacts to %s (results=%s, badcases=%s, summary=%s).",
            self.output_dir,
            results_path.name,
            badcase_path.name,
            summary_path.name,
        )
