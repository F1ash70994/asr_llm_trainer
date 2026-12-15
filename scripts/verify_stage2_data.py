#!/usr/bin/env python3
"""Pre-flight verification script for Stage 2 TS-ASR data paths, formats, and real audio decoding.

Checks:
    1. Stage 1 init checkpoint & pretrained Whisper / Qwen3 model directories.
    2. Existence of every manifest, HF dataset, text_override, and MUSAN noise directory in data_cfg.
    3. Full dataset instantiation (MixtureAudioDataset -> Track A real multi-speaker + Track B dynamic mix).
    4. Real sample decoding & feature/segment_id sanity checks across both tracks and validation set.

Usage:
    python scripts/verify_stage2_data.py \
      --whisper_path /mnt/yanshuchang/lizhou/models/whisper-large-v3 \
      --qwen_path /mnt/yanshuchang/lizhou/models/Qwen3-8B
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.core.paths import model_path
from src.data import AudioProcessor, build_dataset


def _check_path(label: str, path_str: str, *, expect_dir: bool = False) -> bool:
    p = Path(path_str)
    ok = p.is_dir() if expect_dir else p.exists()
    status = "OK" if ok else "MISSING"
    print(f"  [{status:7s}] {label}: {p}")
    return ok


def _collect_paths_from_spec(spec: dict[str, Any], prefix: str = "") -> List[Tuple[str, str, bool]]:
    checks: List[Tuple[str, str, bool]] = []
    name = str(spec.get("name", ""))
    if name in {"mixture", "mix"}:
        for i, child in enumerate(spec.get("datasets", [])):
            checks.extend(_collect_paths_from_spec(dict(child), prefix=f"{prefix}track[{i}]({child.get('name')})."))
        return checks

    if spec.get("manifest_path"):
        checks.append((f"{prefix}manifest_path", str(spec["manifest_path"]), False))
    if spec.get("path"):
        checks.append((f"{prefix}path", str(spec["path"]), False))
    if spec.get("noise_dir"):
        nd = spec["noise_dir"]
        dirs = [nd] if isinstance(nd, str) else list(nd)
        for j, d in enumerate(dirs):
            checks.append((f"{prefix}noise_dir[{j}]", str(d), True))
    for k, src in enumerate(spec.get("sources", [])):
        tag = src.get("alias") or f"src{k}"
        if src.get("manifest_path"):
            checks.append((f"{prefix}{tag}.manifest_path", str(src["manifest_path"]), False))
        if src.get("path"):
            checks.append((f"{prefix}{tag}.path", str(src["path"]), False))
        if src.get("text_override_path"):
            checks.append((f"{prefix}{tag}.text_override_path", str(src["text_override_path"]), False))
    return checks


def _inspect_samples(ds: Any, title: str, num_samples: int = 3) -> None:
    print(f"\n--- Decoding {num_samples} sample(s) from {title} (len={len(ds)}) ---")
    if len(ds) == 0:
        raise RuntimeError(f"Dataset '{title}' is empty!")
    step = max(1, len(ds) // max(num_samples, 1))
    for i in range(min(num_samples, len(ds))):
        idx = (i * step) % len(ds)
        s = ds[idx]
        feats = s.audio_features
        seg = s.audio_segment_ids
        if feats is None or feats.numel() == 0:
            raise RuntimeError(f"[{title}][idx={idx}] Empty audio_features!")
        if not torch.isfinite(feats).all():
            raise RuntimeError(f"[{title}][idx={idx}] Non-finite values in audio_features!")
        if feats.shape[0] > 3000:
            raise RuntimeError(f"[{title}][idx={idx}] Exceeds Whisper 30s cap: T={feats.shape[0]} > 3000!")
        ref_t = int((seg == 0).sum().item()) if seg is not None else 0
        mix_t = int((seg == 1).sum().item()) if seg is not None else feats.shape[0]
        target_preview = (s.target[:48] + "...") if len(s.target) > 48 else s.target
        print(
            f"  [OK] idx={idx:<7d} id={s.id[:36]:<36s} dur={s.duration:5.2f}s "
            f"feat={tuple(feats.shape)} ref_T={ref_t:3d} mix_T={mix_t:4d} "
            f"target={target_preview!r}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-flight check for Stage 2 TS-ASR datasets and paths.")
    parser.add_argument("--model_cfg", type=str, default="configs/model/whisper_qwen3_8b_ts.yaml")
    parser.add_argument("--data_cfg", type=str, default="configs/data/ts_stage2_pilot.yaml")
    parser.add_argument("--train_cfg", type=str, default="configs/train/ts_stage2_ts_asr.yaml")
    parser.add_argument("--whisper_path", type=str, default=model_path("whisper-large-v3"))
    parser.add_argument("--qwen_path", type=str, default=model_path("Qwen3-8B"))
    parser.add_argument("--samples_per_track", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(
        base_cfg="configs/base.yaml" if Path("configs/base.yaml").is_file() else None,
        model_cfg=args.model_cfg,
        data_cfg=args.data_cfg,
        train_cfg=args.train_cfg,
    )

    print("=" * 72)
    print("[1/3] Checking model, Stage 1 checkpoint, and data paths")
    print("=" * 72)
    all_ok = True
    all_ok &= _check_path("Whisper Encoder", args.whisper_path, expect_dir=True)
    all_ok &= _check_path("Qwen3-8B LLM", args.qwen_path, expect_dir=True)
    init_ckpt = cfg.get("train", {}).get("init_from_checkpoint")
    if init_ckpt:
        all_ok &= _check_path("Stage 1 init_from_checkpoint", str(init_ckpt), expect_dir=True)
        adaptor_st = Path(str(init_ckpt)) / "adaptor.safetensors"
        adaptor_pt = Path(str(init_ckpt)) / "adaptor.pt"
        if not (adaptor_st.is_file() or adaptor_pt.is_file()):
            print(f"  [MISSING] adaptor weights inside {init_ckpt}")
            all_ok = False
        else:
            print(f"  [OK     ] Stage 1 adaptor weights found in {init_ckpt}")

    for label, path_str, is_dir in _collect_paths_from_spec(dict(cfg["data"]["train"]), prefix="train."):
        all_ok &= _check_path(label, path_str, expect_dir=is_dir)
    if cfg["data"].get("val"):
        for label, path_str, is_dir in _collect_paths_from_spec(dict(cfg["data"]["val"]), prefix="val."):
            all_ok &= _check_path(label, path_str, expect_dir=is_dir)

    if not all_ok:
        print("\n[ERROR] Some required paths are missing (see [MISSING] above). Fix before launching Stage 2!")
        sys.exit(1)

    print("\n" + "=" * 72)
    print("[2/3] Building full Stage 2 train & val datasets (format + index check)")
    print("=" * 72)
    processor = AudioProcessor.from_config(cfg.get("audio", {}))
    default_prompt = cfg.get("prompt", {}).get("default_user_prompt")
    train_ds = build_dataset(cfg["data"]["train"], processor=processor, is_training=True, default_prompt=default_prompt)
    durs = train_ds.get_durations()
    print(f"  Train total: {len(train_ds):,} indexed items | {sum(durs) / 3600.0:.2f} effective hours/epoch")
    if hasattr(train_ds, "sub_datasets"):
        for i, sub in enumerate(train_ds.sub_datasets):
            sd = sub.get_durations()
            print(f"    - Track {i} ({type(sub).__name__}): {len(sub):,} unique items ({sum(sd) / 3600.0:.2f} raw hours)")

    val_ds = build_dataset(cfg["data"]["val"], processor=processor, is_training=False, default_prompt=default_prompt)
    print(f"  Val total:   {len(val_ds):,} items | {sum(val_ds.get_durations()) / 3600.0:.2f} hours")

    print("\n" + "=" * 72)
    print("[3/3] End-to-end audio decoding, mixing, tar-seek, and segment_id check")
    print("=" * 72)
    if hasattr(train_ds, "sub_datasets"):
        for i, sub in enumerate(train_ds.sub_datasets):
            _inspect_samples(sub, f"Track {i} ({type(sub).__name__})", num_samples=args.samples_per_track)
    else:
        _inspect_samples(train_ds, "Train Dataset", num_samples=args.samples_per_track)
    _inspect_samples(val_ds, "Val Dataset", num_samples=2)

    print("\n" + "=" * 72)
    print("ALL STAGE 2 PRE-FLIGHT CHECKS PASSED! Ready to launch Stage 2 training.")
    print("=" * 72)


if __name__ == "__main__":
    main()
