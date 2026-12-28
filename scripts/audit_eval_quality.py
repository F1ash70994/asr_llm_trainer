#!/usr/bin/env python3
"""Audit TS-ASR evaluation manifests for unrecognizable text or silent/unusable mix/ref audio.

Scans every specified JSONL manifest (using a thread pool for O(1) disk slice energy checks)
and reports:
  - Total records
  - Positive records with unrecognizable target text (empty / pure punctuation / 1-char fillers
    like ``嗯。`` / ``啊。`` / ``对。`` / ``Mm-hmm.`` / ``Yeah.``)
  - Records with missing or silent ``mix_audio``
  - Records with missing or silent ``ref_audio`` (plus unrecognizable ``ref_text`` when present)

Usage:
    python scripts/audit_eval_quality.py \
      --manifests data/paper_eval/*.jsonl data/real_ts_train/aishell4_test.jsonl data/ts_eval_*/all_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.eval_quality import (
    check_audio_slice_audible,
    is_recognizable_ref,
    is_recognizable_target,
)


def _check_record(rec: Dict[str, Any], *, check_audio: bool) -> Tuple[bool, bool, bool, bool]:
    """Return ``(bad_target_text, silent_mix, bad_ref_text, silent_ref)``."""
    is_neg = bool(rec.get("is_negative", False))
    target = str(rec.get("target") if rec.get("target") is not None else rec.get("text", "")).strip()
    bad_target_text = (not is_neg) and (not is_recognizable_target(target))

    ref_text = rec.get("ref_text")
    bad_ref_text = (ref_text is not None) and (not is_recognizable_ref(str(ref_text)))

    silent_mix = False
    silent_ref = False
    if check_audio:
        mix_path = rec.get("mix_audio") or rec.get("audio_path") or rec.get("audio_filepath")
        if mix_path:
            silent_mix = not check_audio_slice_audible(
                str(mix_path),
                start_sec=rec.get("start"),
                end_sec=rec.get("end"),
                channel=rec.get("channel"),
                is_ref=False,
            )
        else:
            silent_mix = True

        ref_path = rec.get("ref_audio")
        if ref_path:
            silent_ref = not check_audio_slice_audible(
                str(ref_path),
                start_sec=rec.get("ref_start"),
                end_sec=rec.get("ref_end"),
                channel=rec.get("ref_channel"),
                is_ref=True,
            )
    return bad_target_text, silent_mix, bad_ref_text, silent_ref


def audit_manifest(path: Path, *, check_audio: bool = True, workers: int = 16) -> Dict[str, Any]:
    rows = [json.loads(ln) for ln in path.open("r", encoding="utf-8") if ln.strip()]
    n = len(rows)
    if n == 0:
        return {"name": str(path), "total": 0, "bad_target": 0, "silent_mix": 0, "bad_ref_text": 0, "silent_ref": 0, "any_bad": 0}

    bad_target = 0
    silent_mix = 0
    bad_ref_text = 0
    silent_ref = 0
    any_bad = 0

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for bt, sm, brt, sr in ex.map(lambda r: _check_record(r, check_audio=check_audio), rows, chunksize=64):
            bad_target += int(bt)
            silent_mix += int(sm)
            bad_ref_text += int(brt)
            silent_ref += int(sr)
            any_bad += int(bt or sm or brt or sr)

    return {
        "name": str(path),
        "total": n,
        "bad_target": bad_target,
        "silent_mix": silent_mix,
        "bad_ref_text": bad_ref_text,
        "silent_ref": silent_ref,
        "any_bad": any_bad,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit TS-ASR evaluation manifests for text & audio quality.")
    parser.add_argument("--manifests", nargs="+", required=True, help="JSONL manifest paths to audit.")
    parser.add_argument("--skip_audio", action="store_true", help="Only audit text recognizability (no disk audio reads).")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    paths = [Path(p) for p in args.manifests if Path(p).is_file()]
    if not paths:
        print("No valid manifest files found.")
        sys.exit(1)

    print("| Manifest | Total | Bad Target Text | Silent Mix | Bad Ref Text | Silent Ref | Any Bad (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for p in sorted(paths):
        res = audit_manifest(p, check_audio=not args.skip_audio, workers=args.workers)
        pct = (100.0 * res["any_bad"] / res["total"]) if res["total"] > 0 else 0.0
        print(
            f"| `{res['name']}` | {res['total']} | {res['bad_target']} | {res['silent_mix']} | "
            f"{res['bad_ref_text']} | {res['silent_ref']} | {res['any_bad']} ({pct:.2f}%) |"
        )


if __name__ == "__main__":
    main()
