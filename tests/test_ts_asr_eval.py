"""Unit tests for Target-Speaker ASR metrics, dataset concatenation, SIR mixing, and subgroup evaluation."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import List, Sequence

import numpy as np
import soundfile as sf
import torch

from scripts.prepare_ts_eval import UtteranceItem, build_ts_eval_suite, mix_at_sir
from src.core.metrics import TargetSpeakerCERMetric, TargetSpeakerWERMetric
from src.data import build_dataset
from src.data.datasets.base import AudioSample
from src.data.datasets.ts_asr_dataset import concat_reference_and_mixture
from src.data.processor import AudioProcessor
from src.evaluation.evaluator import DistributedEvaluator
from src.inference.predictor import PredictionResult
from src.inference.prompt_builder import strip_thinking


def test_strip_thinking_unwraps_answer_tags() -> None:
    cot_pos = "<think> Speaker1 similarity is 4 >= 3. </think> <answer>hello world</answer>"
    assert strip_thinking(cot_pos) == "hello world"

    cot_neg = "<think> Similarity 1 < 3, no target speaker. </think> <answer></answer>"
    assert strip_thinking(cot_neg) == ""

    plain = "regular transcription without tags"
    assert strip_thinking(plain) == plain


def test_ts_wer_and_ts_cer_metrics() -> None:
    metric = TargetSpeakerWERMetric(normalizer="default")
    # 2 positive samples (1 exact, 1 false rejection) + 2 negative samples (1 rejected, 1 false alarm)
    preds = ["hello world", "", "", "wrong speech"]
    refs = ["hello world", "good morning", "", ""]
    res = metric.compute(preds, refs)

    assert math.isclose(res["frr"], 0.5, rel_tol=1e-6)
    assert math.isclose(res["rr"], 0.5, rel_tol=1e-6)
    assert math.isclose(res["far"], 0.5, rel_tol=1e-6)
    assert math.isclose(res["non_empty_wer"], 0.0, rel_tol=1e-6)
    assert math.isclose(res["ts_wer"], 0.5, rel_tol=1e-6)  # 2 deletions / 4 ref words
    assert math.isclose(res["overall_wer"], 1.0, rel_tol=1e-6)  # (2 del + 2 neg ins) / 4 ref words

    cer_metric = TargetSpeakerCERMetric(normalizer="default")
    cer_res = cer_metric.compute(["你好世界", ""], ["你好世界", ""])
    assert math.isclose(cer_res["ts_cer"], 0.0, rel_tol=1e-6)
    assert math.isclose(cer_res["rr"], 1.0, rel_tol=1e-6)
    assert math.isclose(cer_res["frr"], 0.0, rel_tol=1e-6)


def test_concat_reference_and_mixture_exact_shape_and_silence() -> None:
    sr = 16000
    ref = torch.ones(int(5.5 * sr), dtype=torch.float32)  # 5.5s -> cropped to 4.0s
    mix = torch.full((int(2.0 * sr),), 0.5, dtype=torch.float32)

    combined, ref_used = concat_reference_and_mixture(
        ref, mix, sample_rate=sr, silence_sec=1.0, ref_max_sec=4.0, is_training=False
    )
    assert math.isclose(ref_used, 4.0, rel_tol=1e-5)
    assert combined.numel() == int((4.0 + 1.0 + 2.0) * sr)
    # Middle 1.0s must be strictly zero silence
    assert torch.all(combined[int(4.0 * sr) : int(5.0 * sr)] == 0.0)
    assert torch.allclose(combined[int(5.0 * sr) :], mix)


def test_mix_at_sir_negative_db_ratio() -> None:
    rng = random.Random(123)
    t = np.linspace(0, 2.0, 32000, dtype=np.float32)
    target = 0.2 * np.sin(2 * np.pi * 440 * t)
    interf = 0.2 * np.sin(2 * np.pi * 660 * t)

    mixed = mix_at_sir(target, [interf], sir_db=-5.0, rng=rng, random_offset=False)
    recovered_interf = mixed - target
    actual_sir = 20.0 * math.log10(
        math.sqrt(float(np.mean(target**2))) / math.sqrt(float(np.mean(recovered_interf**2)))
    )
    assert math.isclose(actual_sir, -5.0, abs_tol=0.05)


class _DummyTSPredictor:
    def predict_batch(self, samples: Sequence[AudioSample], **_: object) -> List[PredictionResult]:
        outs: List[PredictionResult] = []
        for s in samples:
            is_neg = bool((s.metadata or {}).get("is_negative", False))
            pred_text = "" if is_neg else s.target
            outs.append(
                PredictionResult(
                    id=s.id,
                    text=pred_text,
                    raw_text=pred_text,
                    audio_duration_sec=s.duration,
                    infer_time_sec=0.01,
                    rtf=0.01 / max(s.duration, 1e-6),
                    prompt=s.prompt,
                    audio_path=s.audio_path,
                )
            )
        return outs


def test_ts_asr_dataset_and_subgroup_evaluation(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), dtype=np.float32)
    src_dir = tmp_path / "src_wavs"
    src_dir.mkdir()

    utterances: List[UtteranceItem] = []
    for spk_idx in range(3):
        for u_idx in range(2):
            wav_p = src_dir / f"spk{spk_idx}_u{u_idx}.wav"
            wav = 0.15 * np.sin(2 * np.pi * (300 + 80 * spk_idx + 20 * u_idx) * t)
            sf.write(str(wav_p), wav, sr)
            utterances.append(
                UtteranceItem(
                    id=f"spk{spk_idx}_u{u_idx}",
                    speaker_id=f"spk{spk_idx}",
                    audio_path=str(wav_p),
                    text=f"hello speaker {spk_idx} line {u_idx}",
                    duration=1.5,
                )
            )

    processor = AudioProcessor(sample_rate=sr, feature_type="fbank", n_mels=80)
    manifests = build_ts_eval_suite(
        utterances,
        tmp_path / "eval_suite",
        processor=processor,
        num_samples_per_scenario=2,
        snr_list=(0.0, -5.0),
        num_speakers_list=(2,),
        seed=7,
    )

    ds_concat = build_dataset(
        {"name": "ts_asr", "manifest_path": str(manifests["all_eval"]), "concat_mode": "concat"},
        processor=processor,
        is_training=False,
    )
    sample0 = ds_concat[0]
    assert sample0.audio_features.dim() == 2
    assert sample0.duration > 3.5  # 1.5s ref + 1.0s silence + 1.5s mix

    ds_mix_only = build_dataset(
        {"name": "ts_asr", "manifest_path": str(manifests["all_eval"]), "concat_mode": "mix_only"},
        processor=processor,
        is_training=False,
    )
    assert ds_mix_only[0].duration < 2.0

    eval_out = tmp_path / "eval_out"
    evaluator = DistributedEvaluator(
        predictor=_DummyTSPredictor(),  # type: ignore[arg-type]
        dataset=ds_concat,
        metric_name="ts_wer",
        text_normalizer="default",
        output_dir=eval_out,
        batch_size=4,
        num_workers=0,
    )
    summary = evaluator.evaluate()

    assert math.isclose(summary["metrics"]["ts_wer"], 0.0, rel_tol=1e-6)
    assert math.isclose(summary["metrics"]["rr"], 1.0, rel_tol=1e-6)
    assert math.isclose(summary["metrics"]["frr"], 0.0, rel_tol=1e-6)
    assert summary["subgroup_by"] == "scenario"
    assert set(summary["subgroup_metrics"].keys()) == {
        "single_speaker",
        "negative",
        "mix_2spk_0db",
        "mix_2spk_neg5db",
    }
    assert (eval_out / "eval_summary.json").is_file()
    assert (eval_out / "eval_results.jsonl").is_file()
