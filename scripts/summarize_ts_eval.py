#!/usr/bin/env python3
"""Aggregate multiple TS-ASR ``eval_summary.json`` files into a Markdown comparison report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _fmt_pct(metrics: Dict[str, Any], key: str) -> str:
    val = metrics.get(key)
    if val is None:
        return "-"
    return f"{float(val):.2f}%"


def build_markdown_report(summary_paths: List[Path]) -> str:
    rows_overall: List[str] = [
        "| Run | Metric | TS-ERR (%) ↓ | Non-empty ERR (%) ↓ | FRR (%) ↓ | RR (%) ↑ | RTF |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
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
    args = parser.parse_args()

    root = Path(args.eval_root)
    summaries = sorted(root.glob("**/eval_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No eval_summary.json files found under {root}")

    md = build_markdown_report(summaries)
    out_path = Path(args.output_md) if args.output_md else (root / "baseline_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
