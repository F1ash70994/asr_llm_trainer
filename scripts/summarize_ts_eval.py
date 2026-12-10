#!/usr/bin/env python3
"""Aggregate TS-ASR ``eval_summary.json`` files into a Markdown comparison report.

Optionally refreshes ``sample_score``, ``error_type``, ``error_breakdown``, and balanced
``badcases.jsonl`` on already-finished evaluation runs without re-running GPU inference
(``--refresh_badcases``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.core.metrics  # noqa: F401
from src.core.registry import METRIC_REGISTRY


def _fmt_pct(metrics: Dict[str, Any], key: str) -> str:
    val = metrics.get(key)
    if val is None:
        return "-"
    return f"{float(val):.2f}%"


def refresh_eval_run(summary_path: Path, *, num_badcases: int = 100) -> None:
    """Recompute TS-ASR ``sample_score``, ``error_type``, ``error_breakdown``, and ``badcases.jsonl`` in place."""
    run_dir = summary_path.parent
    results_path = run_dir / "eval_results.jsonl"
    if not results_path.is_file():
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metric_name = str(summary.get("metric_name", "ts_wer")).lower()
    normalizer = str(summary.get("text_normalizer", "default"))
    metric = METRIC_REGISTRY.build(metric_name, normalizer=normalizer)

    records: List[Dict[str, Any]] = []
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    error_counts: Dict[str, int] = {}
    for rec in records:
        rec["sample_score"] = float(metric.score_sample(rec.get("prediction", ""), rec.get("reference", "")))
        err_type = metric.classify_sample(rec.get("prediction", ""), rec.get("reference", ""))
        if err_type is not None:
            rec["error_type"] = err_type
            error_counts[err_type] = error_counts.get(err_type, 0) + 1

    with results_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    custom_badcases = metric.select_badcases(records, num_badcases) if num_badcases > 0 else []
    if custom_badcases is not None:
        badcases = custom_badcases
    else:
        reverse_sort = not metric.higher_is_better
        badcases = sorted(records, key=lambda r: r["sample_score"], reverse=reverse_sort)[:num_badcases]

    badcase_path = run_dir / "badcases.jsonl"
    with badcase_path.open("w", encoding="utf-8") as f:
        for rec in badcases:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if error_counts:
        summary["error_breakdown"] = dict(sorted(error_counts.items()))
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def build_markdown_report(summary_paths: List[Path]) -> str:
    rows_overall: List[str] = [
        "| Run | Metric | TS-ERR (%) ↓ | Non-empty ERR (%) ↓ | FRR (%) ↓ | RR (%) ↑ | RTF |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows_breakdown: List[str] = [
        "| Run | `ok` | `high_error` | `false_rejection` | `false_alarm` | `minor_error` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    has_breakdown = False
    subgroup_sections: List[str] = []

    for path in summary_paths:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        run_name = path.parent.name
        mname = str(data.get("metric_name", "ts_wer")).lower()
        unit = "cer" if "cer" in mname else "wer"
        m = data.get("metrics", {})
        rtf = float(data.get("effective_system_rtf", 0.0))

        rows_overall.append(
            f"| `{run_name}` | `{mname}` | {_fmt_pct(m, f'ts_{unit}_percent')} "
            f"| {_fmt_pct(m, f'non_empty_{unit}_percent')} "
            f"| {_fmt_pct(m, 'frr_percent')} | {_fmt_pct(m, 'rr_percent')} | {rtf:.4f} |"
        )

        eb = data.get("error_breakdown")
        if isinstance(eb, dict) and eb:
            has_breakdown = True
            rows_breakdown.append(
                f"| `{run_name}` | {eb.get('ok', 0)} | {eb.get('high_error', 0)} "
                f"| {eb.get('false_rejection', 0)} | {eb.get('false_alarm', 0)} | {eb.get('minor_error', 0)} |"
            )

        subgroups = data.get("subgroup_metrics")
        if subgroups:
            lines = [
                f"\n### `{run_name}` — Subgroup Breakdown (`{data.get('subgroup_by', 'scenario')}`)",
                "",
                "| Scenario | N | TS-ERR (%) ↓ | Non-empty ERR (%) ↓ | FRR (%) ↓ | RR (%) ↑ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
            for grp, gm in subgroups.items():
                lines.append(
                    f"| `{grp}` | {int(gm.get('num_samples', 0))} "
                    f"| {_fmt_pct(gm, f'ts_{unit}_percent')} "
                    f"| {_fmt_pct(gm, f'non_empty_{unit}_percent')} "
                    f"| {_fmt_pct(gm, 'frr_percent')} | {_fmt_pct(gm, 'rr_percent')} |"
                )
            subgroup_sections.append("\n".join(lines))

    report = ["# TS-ASR Baseline Evaluation Summary", "", "## Overall Metrics", ""]
    report.extend(rows_overall)
    if has_breakdown:
        report.extend(["", "## Error Type Breakdown (Sample Counts)", ""])
        report.extend(rows_breakdown)
    report.extend(subgroup_sections)
    return "\n".join(report) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize TS-ASR eval_summary.json files into Markdown.")
    parser.add_argument(
        "--eval_root",
        type=str,
        default="outputs/ts_baselines",
        help="Root directory containing per-run subdirectories with eval_summary.json.",
    )
    parser.add_argument(
        "--output_md",
        type=str,
        default=None,
        help="Optional output Markdown path (defaults to <eval_root>/baseline_report.md).",
    )
    parser.add_argument(
        "--refresh_badcases",
        action="store_true",
        help="Re-score existing eval_results.jsonl and regenerate balanced badcases.jsonl + error_breakdown.",
    )
    parser.add_argument(
        "--num_badcases",
        type=int,
        default=100,
        help="Number of badcases to write when --refresh_badcases is enabled.",
    )
    args = parser.parse_args()

    root = Path(args.eval_root)
    summaries = sorted(root.glob("**/eval_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No eval_summary.json files found under {root}")

    if args.refresh_badcases:
        for s_path in summaries:
            refresh_eval_run(s_path, num_badcases=args.num_badcases)

    md = build_markdown_report(summaries)
    out_path = Path(args.output_md) if args.output_md else (root / "baseline_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
