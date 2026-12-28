#!/usr/bin/env python3
"""Filter dirty samples (bad mix/ref text or silent slices) from an existing eval manifest,
export the exact kept subset JSONL (preserving original ref_audio), and 0-GPU rescore
already-finished model outputs (e.g. Xiaomi & Stage 2) on that exact kept subset.

Guarantees 100% apples-to-apples comparison without re-running slow baseline GPU inference:
  - Kept samples have IDENTICAL (ref_audio, mix_audio) inputs as the original run, so filtering
    existing ``eval_results.jsonl`` and recomputing metrics is mathematically identical to re-running.
  - A new model (e.g. Stage 2.5) only needs to run GPU inference on ``--out_manifest``.

Example:
    python scripts/rescore_filtered_eval.py \
      --raw_manifest data/paper_eval/backup_raw/ami_ihm_test.jsonl \
      --out_manifest data/paper_eval_filtered/ami_ihm_test.jsonl \
      --rescore_runs \
        outputs/ts_asr/paper_eval/ami_ihm_test_cocktailasr1_std:outputs/ts_asr/clean_eval_3models/ami_ihm_test_xiaomi_std \
        outputs/ts_asr/paper_eval/ami_ihm_test_stage2_final:outputs/ts_asr/clean_eval_3models/ami_ihm_test_stage2_final
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import src.core.metrics  # noqa: F401
from src.core.registry import METRIC_REGISTRY
from src.data.eval_quality import (
    check_audio_slice_audible,
    is_recognizable_ref,
    is_recognizable_target,
)


def _build_ref_text_lookup(
    rows: List[Dict[str, Any]],
    *,
    extra_text_manifests: Optional[List[Path]] = None,
) -> Tuple[Dict[str, str], Dict[Tuple[str, float], str]]:
    """Build ``path -> text`` and ``(path, round(start, 2)) -> text`` lookups for ref text checks."""
    by_path: Dict[str, str] = {}
    by_slice: Dict[Tuple[str, float], str] = {}

    def _ingest(rec: Dict[str, Any]) -> None:
        text = str(rec.get("target") if rec.get("target") is not None else rec.get("text", "")).strip()
        if not text:
            return
        mix_p = str(rec.get("mix_audio") or rec.get("audio_path") or rec.get("audio_filepath") or "").strip()
        if not mix_p:
            return
        if rec.get("start") is not None:
            by_slice[(mix_p, round(float(rec["start"]), 2))] = text
        else:
            by_path.setdefault(mix_p, text)

    for r in rows:
        _ingest(r)
    for mp in extra_text_manifests or []:
        if mp.is_file():
            with mp.open("r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if ln:
                        _ingest(json.loads(ln))
    return by_path, by_slice


def _lookup_ref_text(
    rec: Dict[str, Any],
    by_path: Dict[str, str],
    by_slice: Dict[Tuple[str, float], str],
) -> Optional[str]:
    if rec.get("ref_text") is not None:
        return str(rec["ref_text"])
    ref_p = str(rec.get("ref_audio") or "").strip()
    if not ref_p:
        return None
    if rec.get("ref_start") is not None:
        rs = round(float(rec["ref_start"]), 2)
        for delta in (0.0, 0.01, -0.01):
            hit = by_slice.get((ref_p, round(rs + delta, 2)))
            if hit is not None:
                return hit
        return None
    return by_path.get(ref_p)


def filter_manifest(
    raw_manifest: Path,
    out_manifest: Path,
    *,
    extra_text_manifests: Optional[List[Path]] = None,
    check_audio: bool = True,
    workers: int = 16,
) -> Set[str]:
    rows = [json.loads(ln) for ln in raw_manifest.open("r", encoding="utf-8") if ln.strip()]
    by_path, by_slice = _build_ref_text_lookup(rows, extra_text_manifests=extra_text_manifests)

    def _keep_one(rec: Dict[str, Any]) -> Tuple[bool, str]:
        is_neg = bool(rec.get("is_negative", False))
        target = str(rec.get("target") if rec.get("target") is not None else rec.get("text", "")).strip()
        if not is_neg and not is_recognizable_target(target):
            return False, "bad_target"

        ref_txt = _lookup_ref_text(rec, by_path, by_slice)
        if ref_txt is not None and not is_recognizable_ref(ref_txt):
            return False, "bad_ref_text"

        if check_audio:
            mix_p = rec.get("mix_audio") or rec.get("audio_path") or rec.get("audio_filepath")
            if not mix_p or not check_audio_slice_audible(
                str(mix_p),
                start_sec=rec.get("start"),
                end_sec=rec.get("end"),
                channel=rec.get("channel"),
                is_ref=False,
            ):
                return False, "silent_mix"

            ref_p = rec.get("ref_audio")
            if ref_p and not check_audio_slice_audible(
                str(ref_p),
                start_sec=rec.get("ref_start"),
                end_sec=rec.get("ref_end"),
                channel=rec.get("ref_channel"),
                is_ref=True,
            ):
                return False, "silent_ref"

        return True, "ok"

    kept_rows: List[Dict[str, Any]] = []
    reasons: Dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for rec, (ok, reason) in zip(rows, ex.map(_keep_one, rows, chunksize=64)):
            reasons[reason] = reasons.get(reason, 0) + 1
            if ok:
                if rec.get("ref_text") is None:
                    rt = _lookup_ref_text(rec, by_path, by_slice)
                    if rt is not None:
                        rec = dict(rec)
                        rec["ref_text"] = rt
                kept_rows.append(rec)

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Filter] {raw_manifest.name}: kept {len(kept_rows)} / {len(rows)} "
        f"({100.0 * len(kept_rows) / max(len(rows), 1):.1f}%) | breakdown={reasons} -> {out_manifest}"
    )
    return {str(r["id"]) for r in kept_rows}


def rescore_run(
    src_run_dir: Path,
    dst_run_dir: Path,
    kept_ids: Set[str],
    *,
    num_badcases: int = 100,
) -> None:
    src_summary_path = src_run_dir / "eval_summary.json"
    src_results_path = src_run_dir / "eval_results.jsonl"
    if not src_summary_path.is_file() or not src_results_path.is_file():
        print(f"[WARN] Missing eval outputs in {src_run_dir}, skipping rescore.")
        return

    old_summary = json.loads(src_summary_path.read_text(encoding="utf-8"))
    metric_name = str(old_summary.get("metric_name", "ts_wer")).lower()
    normalizer = str(old_summary.get("text_normalizer", "default"))
    metric = METRIC_REGISTRY.build(metric_name, normalizer=normalizer)

    kept_records: List[Dict[str, Any]] = []
    with src_results_path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            if str(rec.get("id")) in kept_ids:
                kept_records.append(rec)

    kept_records.sort(key=lambda r: str(r["id"]))
    preds = [str(r.get("prediction", "")) for r in kept_records]
    refs = [str(r.get("reference", "")) for r in kept_records]
    metric_scores = metric.compute(preds, refs)

    error_counts: Dict[str, int] = {}
    for rec in kept_records:
        rec["sample_score"] = float(metric.score_sample(str(rec.get("prediction", "")), str(rec.get("reference", ""))))
        err_type = metric.classify_sample(str(rec.get("prediction", "")), str(rec.get("reference", "")))
        if err_type is not None:
            rec["error_type"] = err_type
            error_counts[err_type] = error_counts.get(err_type, 0) + 1

    total_audio_sec = sum(float(r.get("duration", 0.0)) for r in kept_records)
    avg_rtf = sum(float(r.get("rtf", 0.0)) for r in kept_records) / max(len(kept_records), 1)
    # Preserve original effective system RTF (measured on full run)
    effective_rtf = float(old_summary.get("effective_system_rtf", 0.0))

    new_summary: Dict[str, Any] = {
        "metric_name": metric_name,
        "text_normalizer": normalizer,
        "num_samples": len(kept_records),
        "total_audio_seconds": total_audio_sec,
        "wall_time_seconds": float(old_summary.get("wall_time_seconds", 0.0)),
        "avg_sample_rtf": avg_rtf,
        "effective_system_rtf": effective_rtf,
        "metrics": metric_scores,
        "rescored_from": str(src_run_dir),
    }
    if error_counts:
        new_summary["error_breakdown"] = dict(sorted(error_counts.items()))

    subgroup_key: Optional[str] = None
    for candidate_key in ("scenario", "subset", "snr_db"):
        if any(candidate_key in (r.get("metadata") or {}) for r in kept_records):
            subgroup_key = candidate_key
            break
    if subgroup_key is not None:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for rec in kept_records:
            val = (rec.get("metadata") or {}).get(subgroup_key, "unknown")
            grouped.setdefault(str(val), []).append(rec)
        if len(grouped) > 1:
            new_summary["subgroup_by"] = subgroup_key
            new_summary["subgroup_metrics"] = {
                grp_name: {
                    "num_samples": len(grp_recs),
                    **metric.compute(
                        [str(r.get("prediction", "")) for r in grp_recs],
                        [str(r.get("reference", "")) for r in grp_recs],
                    ),
                }
                for grp_name, grp_recs in sorted(grouped.items())
            }

    dst_run_dir.mkdir(parents=True, exist_ok=True)
    with (dst_run_dir / "eval_results.jsonl").open("w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    badcases = metric.select_badcases(kept_records, num_badcases) if num_badcases > 0 else []
    if badcases is None:
        badcases = sorted(kept_records, key=lambda r: r["sample_score"], reverse=not metric.higher_is_better)[
            :num_badcases
        ]
    with (dst_run_dir / "badcases.jsonl").open("w", encoding="utf-8") as f:
        for rec in badcases:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    (dst_run_dir / "eval_summary.json").write_text(
        json.dumps(new_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    prim = metric.primary_key
    print(
        f"  [Rescore] {src_run_dir.name} -> {dst_run_dir.name} (N={len(kept_records)}): "
        f"{prim}={metric_scores.get(prim, 0.0):.2f}%, "
        f"FRR={metric_scores.get('frr_percent', 0.0):.2f}%, "
        f"RR={metric_scores.get('rr_percent', 0.0):.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter bad samples from raw eval manifest and 0-GPU rescore existing runs.")
    parser.add_argument("--raw_manifest", type=str, required=True)
    parser.add_argument("--out_manifest", type=str, required=True)
    parser.add_argument(
        "--extra_text_manifests",
        nargs="*",
        default=[],
        help="Optional extra JSONL manifests to help look up ref_text by audio path/start.",
    )
    parser.add_argument(
        "--rescore_runs",
        nargs="*",
        default=[],
        help="Pairs of 'src_run_dir:dst_run_dir' to filter and rescore in 0-GPU mode.",
    )
    parser.add_argument("--skip_audio", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--num_badcases", type=int, default=100)
    args = parser.parse_args()

    kept_ids = filter_manifest(
        Path(args.raw_manifest),
        Path(args.out_manifest),
        extra_text_manifests=[Path(p) for p in args.extra_text_manifests],
        check_audio=not args.skip_audio,
        workers=args.workers,
    )
    for spec in args.rescore_runs:
        if ":" not in spec:
            raise ValueError(f"Expected 'src_dir:dst_dir' in --rescore_runs, got: {spec}")
        src_s, dst_s = spec.split(":", 1)
        rescore_run(Path(src_s), Path(dst_s), kept_ids, num_badcases=args.num_badcases)


if __name__ == "__main__":
    main()
