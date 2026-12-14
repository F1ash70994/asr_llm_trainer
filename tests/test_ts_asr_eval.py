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
from scripts.summarize_ts_eval import refresh_eval_run
from src.core.metrics import CERMetric, TargetSpeakerCERMetric, TargetSpeakerWERMetric, WERMetric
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
    assert summary["error_breakdown"] == {"ok": 8}


def test_ts_asr_score_classification_balanced_badcases_and_general_asr_isolation(tmp_path: Path) -> None:
    # 1. General ASR metrics (WER / CER) must remain completely unaffected (no custom hooks)
    wer = WERMetric(normalizer="default")
    cer = CERMetric(normalizer="default")
    assert wer.classify_sample("hello", "hello") is None
    assert cer.classify_sample("你好", "你好") is None
    assert wer.select_badcases([{"sample_score": 0.5}], 10) is None
    assert cer.select_badcases([{"sample_score": 0.5}], 10) is None

    # 2. TS-ASR metric: scale-aligned score_sample + 5-way classification
    ts_cer = TargetSpeakerCERMetric(normalizer="default")
    assert ts_cer.score_sample("吸引和鼓励社会资金参与公共交通基础设施建设", "") == 1.0
    assert ts_cer.score_sample("", "") == 0.0
    assert ts_cer.classify_sample("你好世界", "你好世界") == "ok"
    assert ts_cer.classify_sample("", "") == "ok"
    assert ts_cer.classify_sample("旁人说了一大段话", "") == "false_alarm"
    assert ts_cer.classify_sample("", "机主说话了") == "false_rejection"
    assert ts_cer.classify_sample("完全串成别人的话", "今天天气不错") == "high_error"
    assert ts_cer.classify_sample("今天天气挺错", "今天天气不错") == "minor_error"

    # 3. Balanced badcase selection prevents false_alarm from crowding out positive failures
    records = []
    for i in range(10):
        records.append(
            {
                "id": f"neg_{i}",
                "prediction": "这是一段很长的旁人误触发文本" * 2,
                "reference": "",
                "sample_score": 1.0,
                "error_type": "false_alarm",
            }
        )
    records.append(
        {
            "id": "pos_high",
            "prediction": "完全串人了",
            "reference": "机主原话",
            "sample_score": 1.25,
            "error_type": "high_error",
        }
    )
    records.append(
        {
            "id": "pos_fr",
            "prediction": "",
            "reference": "机主说话被误拒",
            "sample_score": 1.0,
            "error_type": "false_rejection",
        }
    )
    records.append(
        {
            "id": "pos_minor",
            "prediction": "今天天气挺错",
            "reference": "今天天气不错",
            "sample_score": 1.0 / 6.0,
            "error_type": "minor_error",
        }
    )

    selected = ts_cer.select_badcases(records, limit=6)
    selected_types = {r["error_type"] for r in selected}
    # All 4 error types must appear in Top-6 rather than being flooded by 6 false_alarms
    assert selected_types == {"high_error", "false_rejection", "false_alarm", "minor_error"}
    assert selected[0]["id"] == "pos_high"
    assert selected[1]["id"] == "pos_fr"

    # 4. Offline refresh on existing eval_results.jsonl without re-running GPU inference
    run_dir = tmp_path / "zh_run"
    run_dir.mkdir()
    summary_p = run_dir / "eval_summary.json"
    summary_p.write_text(
        json.dumps({"metric_name": "ts_cer", "text_normalizer": "default", "metrics": {}}),
        encoding="utf-8",
    )
    with (run_dir / "eval_results.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            old_rec = {k: v for k, v in r.items() if k != "error_type"}
            if old_rec["reference"] == "":
                old_rec["sample_score"] = 24.0  # legacy unnormalized score
            f.write(json.dumps(old_rec, ensure_ascii=False) + "\n")

    refresh_eval_run(summary_p, num_badcases=6)
    refreshed_summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert refreshed_summary["error_breakdown"] == {
        "false_alarm": 10,
        "false_rejection": 1,
        "high_error": 1,
        "minor_error": 1,
    }
    refreshed_badcases = [
        json.loads(line) for line in (run_dir / "badcases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert refreshed_badcases[0]["error_type"] == "high_error"
    assert all(r["sample_score"] <= 1.25 for r in refreshed_badcases)


def test_listen_demo_concat_ref_silence_mix(tmp_path: Path) -> None:
    import io
    from scripts.listen_demo import EvalRunManager, MultiAudioResolver

    sr = 16000
    ref_wav = tmp_path / "ref.wav"
    mix_wav = tmp_path / "mix.wav"
    sf.write(str(ref_wav), np.full(int(1.5 * sr), 0.2, dtype=np.float32), sr)
    sf.write(str(mix_wav), np.full(int(2.0 * sr), 0.4, dtype=np.float32), sr)

    run_dir = tmp_path / "outputs" / "zh_ts_run"
    run_dir.mkdir(parents=True)
    rec = {
        "id": "mix_001",
        "prediction": "你好",
        "reference": "你好",
        "sample_score": 0.0,
        "duration": 2.0,
        "audio_path": str(mix_wav),
        "metadata": {
            "ref_audio_path": str(ref_wav),
            "mix_audio_path": str(mix_wav),
            "scenario": "mix_2spk_neg10db",
        },
    }
    (run_dir / "eval_results.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    mgr = EvalRunManager(
        outputs_dir=tmp_path / "outputs",
        audio_resolver=MultiAudioResolver(),
    )

    concat_bytes, mime, fname = mgr.get_audio_bytes("mix_001", run_id="zh_ts_run", audio_mode="concat")
    assert mime == "audio/wav"
    assert fname.endswith("_ref_1s_mix.wav")
    arr, out_sr = sf.read(io.BytesIO(concat_bytes), dtype="float32")
    assert out_sr == sr
    assert len(arr) == int((1.5 + 1.0 + 2.0) * sr)
    # Middle 1.0s silence must be silent
    assert np.all(np.abs(arr[int(1.5 * sr) + 10 : int(2.5 * sr) - 10]) < 1e-4)

    ref_bytes, _, _ = mgr.get_audio_bytes("mix_001", run_id="zh_ts_run", audio_mode="ref")
    ref_arr, _ = sf.read(io.BytesIO(ref_bytes), dtype="float32")
    assert len(ref_arr) == int(1.5 * sr)

    mix_bytes, _, _ = mgr.get_audio_bytes("mix_001", run_id="zh_ts_run", audio_mode="mix")
    mix_arr, _ = sf.read(io.BytesIO(mix_bytes), dtype="float32")
    assert len(mix_arr) == int(2.0 * sr)


def test_cocktailasr1_batch_predictor_layout_and_oom_split(tmp_path: Path) -> None:
    """Verify left-padded audio_token layout, embed_hook scatter, and OOM auto-halving."""
    from types import SimpleNamespace
    import torch.nn as nn

    from src.inference.external_baselines import CocktailASR1BatchPredictor

    sr = 16000
    d_model = 8
    audio_tok = 99
    pad_tok = 0
    eos_toks = [1, 0]
    prompt_tokens = [10, 11, 12]

    # Write 3 WAVs of distinct lengths (with timestamps to test _materialize_audio_path too)
    wav_paths = []
    for idx, dur in enumerate((1.0, 2.0, 1.5)):
        p = tmp_path / f"clip_{idx}.wav"
        val = float(idx + 1) * 0.1
        sf.write(str(p), np.full(int(dur * sr), val, dtype=np.float32), sr)
        wav_paths.append(str(p))

    class _FakeAudioEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, audio: torch.Tensor, d2v2_mask: torch.Tensor):
            # 1 frame per 4000 samples so distinct wav lengths yield distinct token counts
            t_frames = max(1, audio.shape[1] // 4000)
            tag = float(audio.abs().mean().item())
            embeds = torch.full((1, t_frames, d_model), tag, dtype=audio.dtype, device=audio.device)
            lens = torch.tensor([t_frames], dtype=torch.long, device=audio.device)
            return embeds, lens

    class _FakeFeatureExtractor:
        def prepare_audio(self, target: str, ref: str) -> torch.Tensor:
            t_arr, _ = sf.read(target, dtype="float32")
            r_arr, _ = sf.read(ref, dtype="float32")
            return torch.from_numpy(np.concatenate([r_arr, t_arr]).astype(np.float32))

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return list(prompt_tokens)

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            vals = [int(x) for x in ids.tolist() if not (skip_special_tokens and int(x) in {pad_tok, *eos_toks})]
            return "tok_" + "_".join(str(v) for v in vals)

    class _FakeMicAsrModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                audio_token_index=audio_tok,
                pad_token_id=pad_tok,
                eos_token_ids=eos_toks,
                repetition_penalty=1.1,
                max_new_tokens=256,
                max_new_tokens_cot=512,
                prompt_standard="std",
                prompt_cot="cot",
                prompt_prefix="<|im_end|>",
            )
            self.audio_encoder = _FakeAudioEncoder()
            self.model = SimpleNamespace(embed_tokens=nn.Embedding(128, d_model))
            self._feature_extractor = _FakeFeatureExtractor()
            self.tokenizer = _FakeTokenizer()
            self.captured_calls: List[dict] = []
            self.fail_once_bsz: int = 0

        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        def generate(self, *, input_ids, attention_mask, **kwargs):
            bsz, max_len = input_ids.shape
            if self.fail_once_bsz and bsz >= self.fail_once_bsz:
                self.fail_once_bsz = 0
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            # Invoke embed_tokens on full prefill input_ids to fire the registered forward hook
            prefill_embeds = self.model.embed_tokens(input_ids)
            # Also simulate 1-token decode step (hook must NOT touch length-1 inputs)
            _ = self.model.embed_tokens(torch.full((bsz, 1), audio_tok, dtype=torch.long))
            self.captured_calls.append(
                {
                    "input_ids": input_ids.clone(),
                    "attention_mask": attention_mask.clone(),
                    "prefill_embeds": prefill_embeds.clone(),
                    "kwargs": dict(kwargs),
                }
            )
            # Encode each row's non-padded audio length as the generated token ID
            gen_toks = []
            for i in range(bsz):
                valid_len = int(attention_mask[i].sum().item())
                gen_toks.append([20 + valid_len, eos_toks[0]])
            gen_t = torch.tensor(gen_toks, dtype=torch.long)
            return torch.cat([input_ids, gen_t], dim=1)

    fake_model = _FakeMicAsrModel()
    predictor = CocktailASR1BatchPredictor.__new__(CocktailASR1BatchPredictor)
    predictor.model = fake_model
    predictor.device = torch.device("cpu")
    predictor.dtype = torch.float32
    predictor.device_map = None
    predictor.cot = True
    predictor.processor = AudioProcessor(sample_rate=sr, feature_type="waveform")

    samples = [
        AudioSample(
            id=f"s{i}",
            audio_features=torch.zeros(1),
            duration=1.0 + i * 0.5,
            prompt="p",
            target="t",
            audio_path=wav_paths[i],
            metadata={"mix_audio_path": wav_paths[i], "ref_audio_path": wav_paths[0]},
        )
        for i in range(3)
    ]

    results = predictor.predict_batch(samples)
    assert len(results) == 3
    assert len(fake_model.captured_calls) == 1
    call = fake_model.captured_calls[0]
    ids = call["input_ids"]
    mask = call["attention_mask"]
    embeds = call["prefill_embeds"]

    # 1. Uses official CoT max_new_tokens=512 & repetition_penalty=1.1
    assert call["kwargs"]["max_new_tokens"] == 512
    assert math.isclose(call["kwargs"]["repetition_penalty"], 1.1)

    # 2. Left-padding uses audio_tok (NOT pad_tok=0) so repetition_penalty set matches serial path
    assert not (ids == pad_tok).any()
    for i in range(3):
        n_pad = int((mask[i] == 0).sum().item())
        # Left pad positions must be zeroed in embeds and have audio_tok in input_ids
        if n_pad > 0:
            assert torch.all(ids[i, :n_pad] == audio_tok)
            assert torch.all(embeds[i, :n_pad] == 0.0)
        # Prompt tokens sit right-aligned at the end of every row
        assert ids[i, -len(prompt_tokens) :].tolist() == prompt_tokens
        # Audio frames immediately precede prompt and carry non-zero encoder embeddings
        n_aud = int(mask[i].sum().item()) - len(prompt_tokens)
        assert n_aud > 0
        assert torch.all(ids[i, n_pad : n_pad + n_aud] == audio_tok)
        assert embeds[i, n_pad : n_pad + n_aud].abs().mean().item() > 0.0

    # 3. OOM fallback automatically splits the batch in half and returns identical outputs
    fake_model.fail_once_bsz = 3
    results_oom = predictor.predict_batch(samples)
    assert [r.text for r in results_oom] == [r.text for r in results]
