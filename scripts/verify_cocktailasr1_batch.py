#!/usr/bin/env python3
"""Verify serial vs batched parity and speedup for Xiaomi-CocktailASR-1.

Runs the exact same subset of samples (with identical Python ``random.seed`` so official
``MicAsrFeatureExtractor`` crops the exact same ref segment) through both:
  1. Official serial ``CocktailASR1Predictor`` (``model(mix, ref, cot=...)``)
  2. Batched ``CocktailASR1BatchPredictor`` (batched Qwen3 ``generate``)

Example:
    python scripts/verify_cocktailasr1_batch.py \
      --model_id /mnt/yanshuchang/lizhou/models/Xiaomi-CocktailASR-1 \
      --manifest data/real_ts_train/aishell4_test.jsonl \
      --num_samples 32 --batch_size 16 --cot
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.core.metrics import TargetSpeakerCERMetric, TargetSpeakerWERMetric
from src.core.paths import model_path
from src.data.datasets.ts_asr_dataset import CocktailTSASRDataset
from src.data.processor import AudioProcessor
from src.inference.external_baselines import CocktailASR1BatchPredictor, CocktailASR1Predictor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify CocktailASR-1 serial vs batched parity & speedup.")
    p.add_argument("--model_id", type=str, default=model_path("Xiaomi-CocktailASR-1"))
    p.add_argument("--manifest", type=str, default="data/real_ts_train/aishell4_test.jsonl")
    p.add_argument("--num_samples", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--cot", action="store_true")
    p.add_argument("--lang", type=str, choices=["zh", "en"], default="zh")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load model ONCE and share it across both wrappers to save VRAM and load time.
    serial_pred = CocktailASR1Predictor(
        model_id=args.model_id,
        device=device,
        dtype=args.dtype,
        cot=args.cot,
    )
    batch_pred = CocktailASR1BatchPredictor.__new__(CocktailASR1BatchPredictor)
    batch_pred.model_id = serial_pred.model_id
    batch_pred.device = serial_pred.device
    batch_pred.dtype = serial_pred.dtype
    batch_pred.processor = serial_pred.processor
    batch_pred.cot = serial_pred.cot
    batch_pred.device_map = serial_pred.device_map
    batch_pred.model = serial_pred.model

    ds = CocktailTSASRDataset(
        processor=AudioProcessor(sample_rate=16000, feature_type="waveform"),
        manifest_path=args.manifest,
        skip_feature_extraction=True,
        is_training=False,
    )
    n = min(args.num_samples, len(ds))
    # Sort by duration just like DistributedSortedEvalSampler
    indices = sorted(range(n), key=lambda i: float(ds.records[i].duration))
    samples = [ds[i] for i in indices]
    refs = [s.target for s in samples]

    # Warmup 1 sample so CUDA kernels & tokenizer are initialized
    _ = serial_pred.predict_batch(samples[:1])

    # 1. Official serial baseline
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    serial_res = serial_pred.predict_batch(samples)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    serial_sec = time.perf_counter() - t0

    # 2. Batched predictor (reset identical seed!)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    batch_res = []
    for start in range(0, len(samples), args.batch_size):
        batch_res.extend(batch_pred.predict_batch(samples[start : start + args.batch_size]))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    batch_sec = time.perf_counter() - t1

    exact_clean = sum(a.text == b.text for a, b in zip(serial_res, batch_res))
    exact_raw = sum(a.raw_text == b.raw_text for a, b in zip(serial_res, batch_res))

    metric = (
        TargetSpeakerCERMetric(normalizer="whisper_zh")
        if args.lang == "zh"
        else TargetSpeakerWERMetric(normalizer="whisper_en")
    )
    m_serial = metric.compute([r.text for r in serial_res], refs)
    m_batch = metric.compute([r.text for r in batch_res], refs)
    key = "ts_cer" if args.lang == "zh" else "ts_wer"

    print("=" * 72)
    print(f"Samples: {len(samples)} | batch_size: {args.batch_size} | cot: {args.cot}")
    print(f"Serial time : {serial_sec:.2f}s ({len(samples)/max(serial_sec,1e-6):.2f} samples/s)")
    print(f"Batch  time : {batch_sec:.2f}s ({len(samples)/max(batch_sec,1e-6):.2f} samples/s)")
    print(f"Speedup     : {serial_sec / max(batch_sec, 1e-6):.2f}x")
    print(f"Exact match : clean={exact_clean}/{len(samples)}, raw={exact_raw}/{len(samples)}")
    print(f"Serial {key}: {m_serial[key]*100:.2f}% | RR={m_serial['rr']*100:.2f}% | FRR={m_serial['frr']*100:.2f}%")
    print(f"Batch  {key}: {m_batch[key]*100:.2f}% | RR={m_batch['rr']*100:.2f}% | FRR={m_batch['frr']*100:.2f}%")
    print("=" * 72)

    mismatches = [(a, b) for a, b in zip(serial_res, batch_res) if a.text != b.text]
    for a, b in mismatches[:5]:
        print(f"[DIFF] id={a.id}")
        print(f"  serial: {a.text!r}")
        print(f"  batch : {b.text!r}")


if __name__ == "__main__":
    main()
