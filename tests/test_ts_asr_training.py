"""Comprehensive unit tests for 4-stage Segment-Embedding TS-ASR training (Stages 1-4 & GRPO)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from scripts.generate_cot_data import (
    SpeakerSimilarityScorer,
    build_cot_dataset,
    quantize_similarity_1_to_5,
)
from scripts.prepare_ts_eval import UtteranceItem
from src.data import AudioLLMCollator, AudioProcessor, build_dataset
from src.data.datasets.base import AudioSample
from src.data.datasets.ts_asr_dataset import (
    COCKTAIL_COT_PROMPT,
    COCKTAIL_STANDARD_PROMPT,
    concat_features_with_segment_ids,
)
from src.inference.prompt_builder import PromptBuilder
from src.models.adaptors.frame_stack_mlp import FrameStackMLPAdaptor
from src.models.audio_llm import AudioLLM
from src.models.encoders.whisper import WhisperAudioEncoder
from src.trainer.grpo_engine import GRPOTrainerEngine, TSASRRewardFunction
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


def _make_tiny_whisper_encoder(*, use_segment_embedding: bool = True, pad_to_30s: bool = False) -> WhisperAudioEncoder:
    return WhisperAudioEncoder(
        pretrained_path=None,
        model_config={
            "num_mel_bins": 16,
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "decoder_layers": 1,
            "decoder_attention_heads": 4,
            "decoder_ffn_dim": 64,
            "max_source_positions": 200,
        },
        pad_to_30s=pad_to_30s,
        use_segment_embedding=use_segment_embedding,
    )


def test_whisper_segment_embedding_zero_init_grad_and_freeze() -> None:
    enc = _make_tiny_whisper_encoder(use_segment_embedding=True, pad_to_30s=False)
    assert enc.supports_segment_embedding
    assert enc.segment_embedding is not None
    assert torch.all(enc.segment_embedding.weight == 0.0)
    assert enc.drop_ref_output is False

    # Use ODD ref/mix lengths (31 ref + 49 mix = 80) to verify zero stride-2 boundary misalignment
    mel = torch.randn(2, 80, 16)
    lens = torch.tensor([80, 60], dtype=torch.long)
    seg_ids = torch.ones((2, 80), dtype=torch.long)
    seg_ids[0, :31] = 0  # Sample 0: 31 ref -> 16 frames, 49 mix -> 25 frames => total 41
    seg_ids[1, :21] = 0  # Sample 1: 21 ref -> 11 frames, 39 mix -> 20 frames => total 31

    enc.eval()
    # Stage-1 zero-init parity: pure single-speaker (all seg_id=1) matches no-seg_ids bit-for-bit
    with torch.no_grad():
        out_no_seg, fl_no = enc(mel, lens)
        out_all_one, fl_one = enc(mel, lens, audio_segment_ids=torch.ones_like(seg_ids))
    assert torch.equal(fl_no, fl_one)
    assert torch.allclose(out_no_seg, out_all_one, atol=1e-5)

    # Step 1 verification: separate conv frontend produces exact (t_ref + t_mix) lengths with zero bleed
    with torch.no_grad():
        out_sep, fl_sep = enc(mel, lens, audio_segment_ids=seg_ids)
    assert fl_sep.tolist() == [41, 31]
    assert out_sep.shape == (2, 41, 32)

    # Verify conv frontend isolation directly: modifying ref_mel never alters h_mix at conv output
    mel_ref_mutated = mel.clone()
    mel_ref_mutated[0, :31, :] += 50.0
    with torch.no_grad():
        h_mix_orig = enc._run_conv_frontend(mel[0:1, 31:80, :].transpose(1, 2))
        h_mix_after = enc._run_conv_frontend(mel_ref_mutated[0:1, 31:80, :].transpose(1, 2))
    assert torch.equal(h_mix_orig, h_mix_after)

    # Step 2-4 verification: non-constant segment embeddings change outputs and receive gradients
    with torch.no_grad():
        torch.manual_seed(0)
        enc.segment_embedding.weight.copy_(torch.randn_like(enc.segment_embedding.weight))

    enc.train()
    out_a, _ = enc(mel, lens, audio_segment_ids=seg_ids)
    out_b, _ = enc(mel, lens, audio_segment_ids=torch.ones_like(seg_ids))
    assert out_a.shape[1] == 41 and out_b.shape[1] == 40
    assert not torch.allclose(out_a[:, :40, :], out_b, atol=1e-4)

    out_a.sum().backward()
    assert enc.segment_embedding.weight.grad is not None
    assert float(enc.segment_embedding.weight.grad.abs().sum().item()) > 0.0

    # Step 5 optional switch verification: drop_ref_output=True slices off t_ref cleanly
    enc.eval()
    with torch.no_grad():
        enc.drop_ref_output = False
        full_out, full_lens = enc(mel, lens, audio_segment_ids=seg_ids)
        enc.drop_ref_output = True
        dropped_out, dropped_lens = enc(mel, lens, audio_segment_ids=seg_ids)
        enc.drop_ref_output = False
    assert full_lens.tolist() == [41, 31]
    assert dropped_lens.tolist() == [25, 20]
    assert torch.allclose(dropped_out[0, :25], full_out[0, 16:41], atol=1e-5)
    assert torch.allclose(dropped_out[1, :20], full_out[1, 11:31], atol=1e-5)

    # Verify AudioLLM freeze policy: frozen in Stage 1, unfrozen under partial/full unfreeze in Stage 2
    adaptor = FrameStackMLPAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=64)
    llm = make_tiny_qwen3_llm(MockQwen3Tokenizer(vocab_size=256), hidden_size=64)
    model = AudioLLM(
        enc,
        adaptor,
        llm,
        freeze_cfg={"encoder": True, "encoder_unfreeze_last_n": 0, "adaptor": False, "llm": True, "llm_lora": True},
    )
    assert not enc.segment_embedding.weight.requires_grad

    model.apply_freeze_policy(
        {"encoder": True, "encoder_unfreeze_last_n": 1, "adaptor": False, "llm": True, "llm_lora": True}
    )
    assert enc.segment_embedding.weight.requires_grad


def test_collator_and_audio_llm_forward_with_segment_ids() -> None:
    enc = _make_tiny_whisper_encoder(use_segment_embedding=True, pad_to_30s=False)
    adaptor = FrameStackMLPAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=64)
    llm = make_tiny_qwen3_llm(MockQwen3Tokenizer(vocab_size=512), hidden_size=64)
    model = AudioLLM(
        enc,
        adaptor,
        llm,
        freeze_cfg={"encoder": False, "adaptor": False, "llm": False, "llm_lora": True},
    )

    pb = PromptBuilder(tokenizer=llm.tokenizer, template_type="qwen3", enable_thinking=False)
    collator = AudioLLMCollator(prompt_builder=pb, pad_token_id=llm.pad_token_id, mode="train")

    ref_f = torch.randn(20, 16)
    mix_f = torch.randn(40, 16)
    comb_f, seg_ids = concat_features_with_segment_ids(ref_f, mix_f)
    assert comb_f.shape == (60, 16)
    assert int((seg_ids == 0).sum().item()) == 20
    assert int((seg_ids == 1).sum().item()) == 40

    s_pos = AudioSample(
        id="pos",
        audio_features=comb_f,
        duration=0.6,
        prompt=COCKTAIL_STANDARD_PROMPT,
        target="hello world",
        audio_segment_ids=seg_ids,
    )
    s_neg = AudioSample(
        id="neg",
        audio_features=comb_f[:50],
        duration=0.5,
        prompt=COCKTAIL_STANDARD_PROMPT,
        target="",  # Negative sample -> only <|im_end|> supervised
        audio_segment_ids=seg_ids[:50],
    )
    s_single = AudioSample(
        id="single",
        audio_features=torch.randn(30, 16),
        duration=0.3,
        prompt="Transcribe.",
        target="hi",
        audio_segment_ids=None,  # Mixed batch with standard single-speaker sample
    )

    batch = collator([s_pos, s_neg, s_single])
    assert "audio_segment_ids" in batch
    assert batch["audio_segment_ids"].shape == (3, 60)
    assert torch.all(batch["audio_segment_ids"][2] == 1)  # Single-speaker defaults to seg_id=1

    out = model(
        audio_inputs=batch["audio_inputs"],
        audio_lens=batch["audio_lens"],
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        audio_segment_ids=batch["audio_segment_ids"],
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert enc.segment_embedding is not None
    assert enc.segment_embedding.weight.grad is not None


def test_dynamic_ts_asr_dataset_and_cot_generation(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), dtype=np.float32)
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()

    manifest = tmp_path / "train.jsonl"
    utterances: List[UtteranceItem] = []
    with manifest.open("w", encoding="utf-8") as f:
        for spk in range(4):
            for u in range(3):
                wp = wav_dir / f"spk{spk}_u{u}.wav"
                wav = 0.2 * np.sin(2 * np.pi * (250 + 60 * spk + 10 * u) * t)
                sf.write(str(wp), wav, sr)
                row = {
                    "id": f"spk{spk}_u{u}",
                    "speaker_id": f"spk{spk}",
                    "audio_path": str(wp),
                    "text": f"speaker {spk} says {u}",
                    "duration": 1.5,
                }
                f.write(json.dumps(row) + "\n")
                utterances.append(
                    UtteranceItem(
                        id=row["id"],
                        speaker_id=row["speaker_id"],
                        audio_path=str(wp),
                        text=row["text"],
                        duration=1.5,
                    )
                )

    processor = AudioProcessor(sample_rate=sr, feature_type="whisper_mel", n_mels=16)
    ds = build_dataset(
        {
            "name": "ts_asr_dynamic",
            "concat_mode": "segment",
            "ref_min_sec": 1.0,
            "ref_max_sec": 1.5,
            "single_prob": 0.34,
            "multi_prob": 0.33,
            "neg_prob": 0.33,
            "sir_min_db": -10.0,
            "sir_max_db": 5.0,
            "sources": [{"format": "jsonl", "manifest_path": str(manifest), "weight": 2.0}],
        },
        processor=processor,
        is_training=True,
    )
    assert len(ds) == 24
    seen_types = set()
    for i in range(len(ds)):
        s = ds[i]
        assert s.audio_segment_ids is not None
        assert s.audio_segment_ids.shape[0] == s.audio_features.shape[0]
        assert int((s.audio_segment_ids == 0).sum().item()) > 0
        assert int((s.audio_segment_ids == 1).sum().item()) > 0
        seen_types.add(s.metadata["sample_type"])
        if s.metadata["is_negative"]:
            assert s.target == ""
    assert seen_types == {"single", "multi", "negative"}

    # Verify epoch change regenerates mixtures
    s_ep0 = ds[0]
    ds.set_epoch(1)
    s_ep1 = ds[0]
    assert s_ep0.id != s_ep1.id

    # Verify Stage-3 CoT data generator & segment-mode loading
    assert quantize_similarity_1_to_5(0.0) == 1
    assert quantize_similarity_1_to_5(0.99) == 5
    scorer = SpeakerSimilarityScorer(backend="fbank_fallback")
    cot_manifest = build_cot_dataset(
        utterances,
        tmp_path / "cot_out",
        processor=AudioProcessor(sample_rate=sr, feature_type="waveform"),
        scorer=scorer,
        num_samples=12,
        mix_standard_ratio=0.5,
        seed=99,
    )
    cot_ds = build_dataset(
        {"name": "ts_asr", "manifest_path": str(cot_manifest), "concat_mode": "segment"},
        processor=processor,
        is_training=False,
    )
    assert len(cot_ds) == 12
    assert any("<think>" in cot_ds[i].target and "<answer>" in cot_ds[i].target for i in range(len(cot_ds)))
    assert cot_ds[0].audio_segment_ids is not None


def test_grpo_reward_and_single_step(tmp_path: Path) -> None:
    reward_fn = TSASRRewardFunction(language="auto")
    assert math.isclose(reward_fn.score("hello world", "hello world"), 1.0, rel_tol=1e-5)
    assert math.isclose(reward_fn.score("", "hello world"), -0.5, rel_tol=1e-5)  # false rejection
    assert math.isclose(reward_fn.score("", ""), 1.0, rel_tol=1e-5)  # correct rejection
    assert reward_fn.score("random words", "") < -0.8  # false alarm
    assert math.isclose(
        reward_fn.score("<think>ok</think> <answer>你好世界</answer>", "你好世界", expect_cot=True),
        1.2,
        rel_tol=1e-5,
    )
    assert reward_fn.score("你好世界", "你好世界", expect_cot=True) < 0.6  # missing CoT tags penalized

    # End-to-end 1-step GRPO smoke test on tiny AudioLLM
    enc = _make_tiny_whisper_encoder(use_segment_embedding=True, pad_to_30s=False)
    adaptor = FrameStackMLPAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=64)
    llm = make_tiny_qwen3_llm(MockQwen3Tokenizer(vocab_size=256), hidden_size=64)
    model = AudioLLM(
        enc,
        adaptor,
        llm,
        freeze_cfg={"encoder": True, "adaptor": True, "llm": False, "llm_lora": True},
    )
    pb = PromptBuilder(tokenizer=llm.tokenizer, template_type="qwen3", enable_thinking=False)

    ref_f, mix_f = torch.randn(20, 16), torch.randn(24, 16)
    comb_f, seg_ids = concat_features_with_segment_ids(ref_f, mix_f)
    sample = AudioSample(
        id="grpo_0",
        audio_features=comb_f,
        duration=0.44,
        prompt=COCKTAIL_STANDARD_PROMPT,
        target="hello",
        audio_segment_ids=seg_ids,
    )
    loader = [[sample], [sample]]  # simple iterable of 1-sample batches
    cfg = {
        "train": {
            "output_dir": str(tmp_path / "grpo_ckpt"),
            "max_steps": 1,
            "grad_accum_steps": 1,
            "lr": 1e-4,
            "precision": "fp32",
            "save_interval_steps": 0,
        },
        "grpo": {
            "num_generations": 2,
            "max_new_tokens": 6,
            "temperature": 1.0,
            "kl_beta": 0.04,
            "error_only_skip": False,
        },
        "logging": {"log_interval": 1},
    }
    engine = GRPOTrainerEngine(
        model=model,
        prompt_builder=pb,
        train_loader=loader,  # type: ignore[arg-type]
        cfg=cfg,
        device=torch.device("cpu"),
    )
    stats = engine.train()
    assert stats["global_step"] == 1
    assert (tmp_path / "grpo_ckpt" / "final" / "metadata.json").is_file()


def test_librispeech_pc_text_override_map_and_hf_dataset(tmp_path: Path) -> None:
    from src.data.datasets.hf_dataset import HuggingFaceAudioDataset
    from src.data.text_override import load_text_override_map

    pc_dir = tmp_path / "librispeech_pc"
    pc_dir.mkdir()
    # OpenSLR 145 NeMo manifest format: audio_filepath + restored punctuation/capitalization text
    (pc_dir / "train-clean-100.json").write_text(
        json.dumps(
            {
                "audio_filepath": "/data/LibriSpeech/train-clean-100/374/180298/374-180298-0000.wav",
                "text": "Chapter sixteen. I might have told you of the beginning.",
                "duration": 5.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    override_map = load_text_override_map(pc_dir)
    assert override_map["374-180298-0000"] == "Chapter sixteen. I might have told you of the beginning."

    class _FakeHF:
        column_names = ["id", "audio", "text"]

        def __init__(self) -> None:
            wav = np.zeros(16000, dtype=np.float32)
            self._rows = [
                {"id": "374-180298-0000", "audio": {"array": wav, "sampling_rate": 16000}, "text": "CHAPTER SIXTEEN I MIGHT HAVE TOLD YOU OF THE BEGINNING"},
                {"id": "999-000000-0001", "audio": {"array": wav, "sampling_rate": 16000}, "text": "UNMATCHED ALL CAPS"},
            ]

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, str):
                return [r[key] for r in self._rows]
            return self._rows[key]

    proc = AudioProcessor(sample_rate=16000, feature_type="fbank", n_mels=16)
    ds = HuggingFaceAudioDataset(
        processor=proc,
        hf_dataset=_FakeHF(),
        text_override_path=str(pc_dir),
        drop_unmatched_text_override=True,
    )
    assert len(ds) == 1
    assert ds[0].target == "Chapter sixteen. I might have told you of the beginning."
    # Verify real duration from LibriSpeech-PC is propagated into sampler durations (instead of fake 5.0s)
    assert math.isclose(ds.get_durations()[0], 5.0, rel_tol=1e-5)


def test_label_only_ce_exact_loss_and_gradient_parity() -> None:
    """Verify Label-Only CrossEntropy matches full-sequence HF CrossEntropy in both loss and gradients."""
    torch.manual_seed(123)
    tok = MockQwen3Tokenizer(vocab_size=256)
    llm = make_tiny_qwen3_llm(tok, hidden_size=64, num_hidden_layers=2)
    llm.model.eval()

    bsz, seq_len, hidden = 2, 24, 64
    base_embeds = torch.randn(bsz, seq_len, hidden)
    attn_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    # Mask first 18 positions (simulating audio + prompt tokens = -100), supervise only last 6 tokens
    labels = torch.full((bsz, seq_len), -100, dtype=torch.long)
    labels[:, 18:] = torch.randint(10, 200, (bsz, 6))

    # 1. Full-sequence HF CE
    e_full = base_embeds.clone().requires_grad_(True)
    llm.model.zero_grad()
    out_full = llm(inputs_embeds=e_full, attention_mask=attn_mask, labels=labels, return_full_logits=True)
    out_full.loss.backward()
    grad_full = e_full.grad.detach().clone()

    # 2. Label-Only CE (only projects the 12 valid tokens instead of all 48!)
    e_fast = base_embeds.clone().requires_grad_(True)
    llm.model.zero_grad()
    out_fast = llm(inputs_embeds=e_fast, attention_mask=attn_mask, labels=labels)
    assert out_fast.logits.shape == (12, 256)  # 2 * 6 valid positions only
    out_fast.loss.backward()
    grad_fast = e_fast.grad.detach().clone()

    assert torch.allclose(out_fast.loss, out_full.loss, atol=1e-5)
    assert torch.allclose(grad_fast, grad_full, atol=1e-5)


def test_dynamic_dataset_short_utt_concat(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), dtype=np.float32)
    manifest = tmp_path / "zh_short.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for spk in ("14_3466", "14_3467"):
            for u in range(4):
                wp = tmp_path / f"{spk}_{u}.wav"
                sf.write(str(wp), 0.1 * np.sin(2 * np.pi * 300 * t), sr)
                f.write(
                    json.dumps(
                        {
                            "id": f"{spk}_{u}",
                            "audio_path": str(wp),
                            "text": f"句子{u}。",
                            "duration": 1.5,
                            "speaker_id": spk,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    proc = AudioProcessor(sample_rate=sr, feature_type="whisper_mel", n_mels=16)
    ds = build_dataset(
        {
            "name": "ts_asr_dynamic",
            "concat_mode": "segment",
            "ref_min_sec": 1.0,
            "ref_max_sec": 1.5,
            "single_prob": 1.0,
            "multi_prob": 0.0,
            "neg_prob": 0.0,
            "concat_short_utts_prob": 1.0,
            "short_utt_threshold_sec": 6.0,
            "sources": [{"format": "jsonl", "manifest_path": str(manifest)}],
        },
        processor=proc,
        is_training=True,
    )
    sample = ds[0]
    # Concatenating 2-3 short 1.5s utterances + ref(1-1.5s) yields > 4.0s and multiple "。"
    assert sample.duration > 4.0
    assert sample.target.count("。") >= 2


def test_read_hf_column_avoids_per_row_lazy_indexing() -> None:
    """Verify read_hf_column extracts datasets>=4.0 lazy Column in one bulk call (never col[idx])."""
    from src.data.hf_utils import read_hf_column

    class _LazyV4Column:
        def __init__(self, values: list[str]) -> None:
            self._values = values
            self.per_item_calls = 0

        def to_list(self) -> list[str]:
            return list(self._values)

        def __getitem__(self, idx: Any) -> Any:
            if isinstance(idx, int):
                self.per_item_calls += 1
                raise AssertionError("Slow per-row Column[idx] access should never happen!")
            return self._values[idx]

    class _FakeArrowArray:
        def __init__(self, values: list[str]) -> None:
            self._values = values

        def to_pylist(self) -> list[str]:
            return list(self._values)

    class _FakeArrowTable:
        def __init__(self, cols: dict[str, list[str]]) -> None:
            self._cols = cols

        def column(self, name: str) -> _FakeArrowArray:
            return _FakeArrowArray(self._cols[name])

    # Case 1: Full HF Dataset (_indices is None) -> direct PyArrow zero-overhead read
    class _FullHF:
        _indices = None
        data = _FakeArrowTable({"id": ["u1", "u2", "u3"]})

        def __getitem__(self, key: str) -> Any:
            raise AssertionError("Should read directly from Arrow table when _indices is None")

    assert read_hf_column(_FullHF(), "id") == ["u1", "u2", "u3"]

    # Case 2: Sliced HF Dataset (_indices is not None) -> bulk Column.to_list()
    lazy_col = _LazyV4Column(["u1", "u3"])

    class _SelectedHF:
        _indices = [0, 2]
        data = _FakeArrowTable({"id": ["u1", "u2", "u3"]})

        def __getitem__(self, key: str) -> Any:
            assert key == "id"
            return lazy_col

    assert read_hf_column(_SelectedHF(), "id") == ["u1", "u3"]
    assert lazy_col.per_item_calls == 0


def test_jsonl_tar_offset_and_mixture_max_hours(tmp_path: Path) -> None:
    """Verify JsonlAudioDataset zero-unpack tar byte-offset seek + MixtureAudioDataset max_hours cap."""
    import tarfile

    sr = 16000
    wav_np = (0.1 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr, dtype=np.float32))).astype(np.float32)
    tar_path = tmp_path / "emilia_en_0000.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i in range(6):
            w = tmp_path / f"utt_{i}.wav"
            sf.write(str(w), wav_np, sr)
            tf.add(w, arcname=f"utt_{i}.wav")

    manifest_path = tmp_path / "emilia_en.jsonl"
    with tarfile.open(tar_path, "r:") as tf, manifest_path.open("w", encoding="utf-8") as mf:
        for i, m in enumerate(tf.getmembers()):
            mf.write(
                json.dumps(
                    {
                        "id": f"EN_{i:04d}",
                        "tar_path": str(tar_path),
                        "tar_offset": int(m.offset_data),
                        "tar_size": int(m.size),
                        "text": f"Hello world number {i}.",
                        "duration": 1.0,
                    }
                )
                + "\n"
            )

    proc = AudioProcessor(sample_rate=sr, feature_type="fbank", n_mels=16)
    mix = build_dataset(
        {
            "name": "mixture",
            "seed": 42,
            "datasets": [
                {
                    "name": "jsonl",
                    "manifest_path": str(manifest_path),
                    "weight": 1.0,
                    "max_hours": 3.0 / 3600.0,  # Cap at exactly 3 seconds (3 out of 6 utterances)
                }
            ],
        },
        processor=proc,
        is_training=True,
    )
    assert len(mix) == 3
    sample = mix[0]
    assert sample.audio_features.ndim == 2
    assert sample.target.startswith("Hello world number ")


def test_prepare_real_ts_data_and_zero_copy_slicing(tmp_path: Path) -> None:
    """Verify real multi-speaker windowing (AISHELL-4/RAMC/AliMeeting) + zero-copy ref/mix slicing."""
    from scripts.prepare_real_ts_data import (
        build_real_ts_records,
        load_jsonl_sessions,
        parse_textgrid,
        write_jsonl,
    )

    sr = 16000
    # Create a 20s 2-channel meeting WAV
    t = np.linspace(0, 20.0, int(20.0 * sr), dtype=np.float32)
    stereo = np.stack([0.1 * np.sin(2 * np.pi * 220 * t), 0.1 * np.sin(2 * np.pi * 440 * t)], axis=1)
    meeting_wav = tmp_path / "meeting_01.wav"
    sf.write(str(meeting_wav), stereo, sr)

    # Create JSONL session manifest: spkA & spkB overlap in [0.5, 6.0], each has solo clean utterance later
    raw_manifest = tmp_path / "raw_session.jsonl"
    raw_utts = [
        {"id": "u0", "audio_path": str(meeting_wav), "start": 0.5, "end": 4.5, "speaker_id": "spkA", "session_id": "S1", "text": "大家好今天开会。"},
        {"id": "u1", "audio_path": str(meeting_wav), "start": 2.5, "end": 6.0, "speaker_id": "spkB", "session_id": "S1", "text": "收到我补充一下。"},
        {"id": "u2", "audio_path": str(meeting_wav), "start": 10.0, "end": 12.5, "speaker_id": "spkA", "session_id": "S1", "text": "这是干净独白甲。"},
        {"id": "u3", "audio_path": str(meeting_wav), "start": 13.5, "end": 16.0, "speaker_id": "spkB", "session_id": "S1", "text": "这是干净独白乙。"},
        {"id": "u4", "audio_path": str(meeting_wav), "start": 17.0, "end": 19.5, "speaker_id": "spkC", "session_id": "S1", "text": "这是沉默参与者丙。"},
    ]
    with raw_manifest.open("w", encoding="utf-8") as f:
        for r in raw_utts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sessions = load_jsonl_sessions(raw_manifest, dataset_tag="test_real", num_channels=2)
    records, stats = build_real_ts_records(
        sessions,
        dataset_tag="test_real",
        min_ref_sec=1.5,
        min_window_sec=2.0,
        target_window_sec=8.0,
        max_window_sec=10.0,
        neg_ratio=1.0,
        keep_single_ratio=1.0,
        seed=42,
    )
    assert stats.get("real_overlap", 0) >= 2
    assert stats.get("real_negative", 0) >= 1

    # Verify zero leakage: ref window must never overlap mix window
    for rec in records:
        if not rec["is_negative"]:
            assert rec["ref_end"] <= rec["start"] or rec["ref_start"] >= rec["end"]

    out_jsonl = tmp_path / "real_ts.jsonl"
    write_jsonl(out_jsonl, records)

    proc = AudioProcessor(sample_rate=sr, feature_type="whisper_mel", n_mels=16)
    ds = build_dataset(
        {"name": "ts_asr", "manifest_path": str(out_jsonl), "concat_mode": "segment", "ref_max_sec": 3.0},
        processor=proc,
        is_training=True,
    )
    assert len(ds) == len(records)
    sample = ds[0]
    assert sample.audio_segment_ids is not None
    assert (sample.audio_segment_ids == 0).sum() > 0
    assert (sample.audio_segment_ids == 1).sum() > 0

    # Also verify Praat TextGrid parser used for AliMeeting
    tg = tmp_path / "sample.TextGrid"
    tg.write_text(
        'File type = "ooTextFile"\nObject class = "TextGrid"\n'
        'item [1]:\n    class = "IntervalTier"\n    name = "SPK0001"\n'
        '    intervals [1]:\n        xmin = 1.0\n        xmax = 3.5\n        text = "测试句子"\n',
        encoding="utf-8",
    )
    parsed = parse_textgrid(tg)
    assert parsed == [("SPK0001", 1.0, 3.5, "测试句子")]


def test_index_emilia_tars_and_tar_seek_dynamic_dataset(tmp_path: Path) -> None:
    """Verify zero-unpack tar byte-offset indexing + tar seek + multi-dir MUSAN noise + Mixture set_epoch."""
    import io
    import tarfile

    from scripts.index_emilia_tars import index_language_split

    sr = 16000
    t = np.linspace(0, 2.0, int(2.0 * sr), dtype=np.float32)

    tar_dir = tmp_path / "ZH"
    tar_dir.mkdir()
    tar_path = tar_dir / "ZH-B000000.tar"
    with tarfile.open(tar_path, "w") as tf:
        items = [
            ("ZH_B0_S0_W0", "ZH_B0_S0", "你好世界第一句。", 2.0, 3.5),
            ("ZH_B0_S0_W1", "ZH_B0_S0", "你好世界第二句。", 2.0, 3.5),
            ("ZH_B0_S1_W0", "ZH_B0_S1", "另一个人第一句。", 2.0, 3.4),
            ("ZH_B0_S1_W1", "ZH_B0_S1", "另一个人第二句。", 2.0, 3.4),
            ("ZH_B0_S2_W0", "ZH_B0_S2", "单条说话人应过滤。", 2.0, 3.6),
            ("ZH_B0_S1_W2", "ZH_B0_S1", "低质噪声音频应过滤。", 2.0, 1.8),
        ]
        for uid, spk, txt, dur, dnsmos in items:
            buf = io.BytesIO()
            sf.write(buf, 0.1 * np.sin(2 * np.pi * 300 * t), sr, format="WAV")
            wav_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{uid}.wav")
            ti.size = len(wav_bytes)
            tf.addfile(ti, io.BytesIO(wav_bytes))

            meta_bytes = json.dumps(
                {"id": uid, "speaker": spk, "text": txt, "duration": dur, "dnsmos": dnsmos, "language": "zh"},
                ensure_ascii=False,
            ).encode("utf-8")
            mi = tarfile.TarInfo(name=f"{uid}.json")
            mi.size = len(meta_bytes)
            tf.addfile(mi, io.BytesIO(meta_bytes))

    idx_jsonl = tmp_path / "emilia_zh.jsonl"
    summary = index_language_split(
        tar_dir,
        output_path=idx_jsonl,
        max_tars=1,
        min_duration=1.0,
        max_duration=25.0,
        min_dnsmos=3.0,
        min_utts_per_speaker=2,
        workers=1,
    )
    # 4 kept (S0 x2, S1 x2); S2 dropped as singleton; S1_W2 dropped by dnsmos<3.0
    assert summary["kept_records"] == 4
    assert summary["kept_speakers"] == 2

    # Create multi-dir noise pool (simulating musan/noise + musan/music)
    n1 = tmp_path / "musan_noise"
    n2 = tmp_path / "musan_music"
    n1.mkdir()
    n2.mkdir()
    sf.write(str(n1 / "n1.wav"), 0.02 * np.random.randn(2 * sr).astype(np.float32), sr)
    sf.write(str(n2 / "m1.wav"), 0.02 * np.random.randn(2 * sr).astype(np.float32), sr)

    proc = AudioProcessor(sample_rate=sr, feature_type="whisper_mel", n_mels=16)
    mix_ds = build_dataset(
        {
            "name": "mixture",
            "datasets": [
                {
                    "name": "ts_asr_dynamic",
                    "weight": 1.0,
                    "concat_mode": "segment",
                    "ref_min_sec": 1.0,
                    "ref_max_sec": 1.5,
                    "noise_dir": [str(n1), str(n2)],
                    "noise_prob": 1.0,
                    "sources": [{"format": "jsonl", "manifest_path": str(idx_jsonl)}],
                }
            ],
        },
        processor=proc,
        is_training=True,
    )
    assert len(mix_ds) == 4
    mix_ds.set_epoch(2)
    sample = mix_ds[0]
    assert sample.audio_segment_ids is not None
    assert (sample.audio_segment_ids == 0).sum() > 0
    assert (sample.audio_segment_ids == 1).sum() > 0


def test_checkpoint_save_dtype_bf16_preserves_live_fp32_master_weights(tmp_path: Path) -> None:
    """Verify save_dtype='bf16' writes BF16 tensors to disk without mutating live FP32 params."""
    from src.trainer.checkpoint import CheckpointManager, _load_tensor_dict

    tok = MockQwen3Tokenizer(vocab_size=128)
    enc = _make_tiny_whisper_encoder(use_segment_embedding=True)
    llm = make_tiny_qwen3_llm(tok, hidden_size=32, num_hidden_layers=1)
    adaptor = FrameStackMLPAdaptor(in_dim=32, out_dim=32, downsample_rate=2, hidden_dim=32)
    model = AudioLLM(
        encoder=enc,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg={"encoder": False, "adaptor": False, "llm": True, "llm_lora": True},
    )
    # Keep trainable params explicitly FP32 (matching fp32_master_weights=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    class _DummyParallel:
        is_fsdp = False
        is_deepspeed = False
        raw_model = model
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        scaler = None

    # 1. save_dtype="bf16" -> saved files are BF16, live weights remain FP32
    mgr_bf16 = CheckpointManager(tmp_path / "bf16_run", save_optimizer_state=False, save_dtype="bf16")
    ckpt_bf16 = mgr_bf16.save(_DummyParallel(), global_step=10, epoch=0)
    saved_adaptor = _load_tensor_dict(ckpt_bf16 / "adaptor.safetensors")
    saved_enc = _load_tensor_dict(ckpt_bf16 / "encoder_trainable.safetensors")
    assert all(t.dtype == torch.bfloat16 for t in saved_adaptor.values() if t.is_floating_point())
    assert all(t.dtype == torch.bfloat16 for t in saved_enc.values() if t.is_floating_point())
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

    # 2. Default save_dtype=None (ordinary ASR) -> preserves original FP32 dtype unchanged
    mgr_default = CheckpointManager(tmp_path / "default_run", save_optimizer_state=False)
    ckpt_default = mgr_default.save(_DummyParallel(), global_step=10, epoch=0)
    saved_default = _load_tensor_dict(ckpt_default / "adaptor.safetensors")
    assert all(t.dtype == torch.float32 for t in saved_default.values() if t.is_floating_point())


def test_mix_waveforms_inserts_shorter_target_inside_longer_interferer() -> None:
    """When interferer is longer than target, keep interferer canvas and insert target at random offset."""
    import random

    from src.data.audio_mixing import mix_waveforms_at_sir, waveform_rms

    sr = 16000
    t_tgt = np.linspace(0, 2.0, 2 * sr, dtype=np.float32)
    t_int = np.linspace(0, 6.0, 6 * sr, dtype=np.float32)
    target = 0.05 * np.sin(2 * np.pi * 250 * t_tgt)
    interferer = 0.05 * np.sin(2 * np.pi * 700 * t_int)

    # Without max_length: output preserves full 6s interferer canvas (not clipped to 2s!)
    mixed = mix_waveforms_at_sir(target, [interferer], sir_db=-10.0, rng=random.Random(7))
    assert len(mixed) == len(interferer)

    # Check leading/trailing interferer energy is present and SIR on active target is ~ -10 dB
    # (interferer RMS should be ~3.16x target RMS -> ~0.158 * 0.707)
    tgt_rms = waveform_rms(target)
    expected_interf_rms = tgt_rms / (10.0 ** (-10.0 / 20.0))
    # Overall mixed RMS is dominated by interferer across full 6s; should be close to expected_interf_rms
    assert abs(waveform_rms(mixed) - expected_interf_rms) / expected_interf_rms < 0.15

    # With max_length cap (e.g. 4s): canvas is capped at 4s while keeping full 2s target intact
    mixed_capped = mix_waveforms_at_sir(
        target, [interferer], sir_db=0.0, rng=random.Random(7), max_length=4 * sr
    )
    assert len(mixed_capped) == 4 * sr


def test_all_reduce_tensor_supports_min_op(monkeypatch: Any) -> None:
    """Verify all_reduce_tensor accepts op='min' (used for pre-backward finite-loss sync)."""
    from src.core import dist_utils

    seen_ops: list[Any] = []
    monkeypatch.setattr(dist_utils, "is_dist_initialized", lambda: True)
    monkeypatch.setattr(dist_utils, "get_world_size", lambda: 2)

    def _fake_all_reduce(t: torch.Tensor, op: Any = None) -> None:
        seen_ops.append(op)
        t.fill_(0.0)

    monkeypatch.setattr(dist_utils.dist, "all_reduce", _fake_all_reduce)
    flag = torch.tensor([1.0], dtype=torch.float32)
    out = dist_utils.all_reduce_tensor(flag, op="min")
    assert seen_ops == [dist_utils.dist.ReduceOp.MIN]
    assert float(out.item()) == 0.0


def test_sampler_exact_resume_skip_batches() -> None:
    """Verify index-level skip_batches yields exact remaining suffix and resets on next epoch."""
    from src.data.sampler import DistributedLengthGroupedSampler

    durations = [2.0 + (i % 7) for i in range(40)]
    sampler = DistributedLengthGroupedSampler(
        durations,
        max_audio_seconds_per_batch=15.0,
        max_batch_size=4,
        num_replicas=2,
        rank=0,
        shuffle=True,
        seed=42,
    )
    sampler.set_epoch(0)
    full_epoch0 = list(sampler)
    assert len(full_epoch0) >= 4

    # Simulate resuming after 2 batches in Epoch 0
    sampler.set_epoch(0)
    sampler.set_skip_batches(2)
    assert len(sampler) == len(full_epoch0) - 2
    resumed_epoch0 = list(sampler)
    assert resumed_epoch0 == full_epoch0[2:]

    # Next epoch resets skip_batches automatically
    sampler.set_epoch(1)
    epoch1_first = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) == epoch1_first
    assert len(epoch1_first) == len(full_epoch0)


def test_ts_asr_get_durations_no_ref_double_count(tmp_path: Path) -> None:
    """Verify CocktailTSASRDataset.get_durations avoids double-adding ref_max_sec on combined manifests."""
    manifest = tmp_path / "mixed_durations.jsonl"
    rows = [
        # 1. Exact slice bounds (AliMeeting / AISHELL-4): mix=10.0s, ref=2.5s -> 12.5s
        {
            "id": "slice_bounds",
            "mix_audio": "/tmp/a.wav",
            "ref_audio": "/tmp/r.wav",
            "start": 10.0,
            "end": 20.0,
            "ref_start": 1.0,
            "ref_end": 3.5,
            "duration": 12.5,
            "target": "hi",
        },
        # 2. Combined-duration AMI blob (already includes ref): 5.5s -> 5.5s (NOT 9.5s!)
        {
            "id": "ami_blob",
            "mix_audio": "/tmp/ami.blob",
            "ref_audio": "/tmp/ami.blob",
            "mix_blob_offset": 0,
            "mix_blob_size": 100,
            "ref_blob_offset": 100,
            "ref_blob_size": 100,
            "source": "ami_sdm",
            "duration": 5.5,
            "target": "yeah",
        },
        # 3. Explicit duration_includes_ref=True: 8.0s -> 8.0s
        {
            "id": "explicit_combined",
            "mix_audio": "/tmp/b.wav",
            "ref_audio": "/tmp/r2.wav",
            "duration": 8.0,
            "duration_includes_ref": True,
            "target": "ok",
        },
        # 4. Eval mix-only manifest (no ref included in duration): 6.0s + 4.0s ref_max_sec -> 10.0s
        {
            "id": "eval_mix_only",
            "mix_audio": "/tmp/c.wav",
            "ref_audio": "/tmp/r3.wav",
            "duration": 6.0,
            "target": "hello",
        },
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    processor = AudioProcessor(sample_rate=16000, feature_type="whisper_mel", n_mels=16)
    ds = build_dataset(
        {
            "name": "ts_asr",
            "manifest_path": str(manifest),
            "concat_mode": "segment",
            "ref_max_sec": 4.0,
            "max_total_duration": 29.5,
        },
        processor=processor,
        is_training=True,
    )
    assert ds.get_durations() == [12.5, 5.5, 8.0, 10.0]


def test_eval_quality_text_and_waveform_filters() -> None:
    """Verify unrecognizable filler/1-char text and silent waveforms are rejected for TS-ASR eval."""
    from src.data.eval_quality import (
        check_waveform_audible,
        is_recognizable_ref,
        is_recognizable_target,
    )

    # Unrecognizable Chinese/English fillers, 1-char grunts, punctuation-only
    for bad in ("", "。", "...", "<sil>", "嗯。", "啊。", "对。", "嗯嗯。", "哦哦。", "Mm-hmm.", "Yeah.", "Um uh.", "OK"):
        assert not is_recognizable_target(bad), f"Expected target rejected: {bad!r}"
        assert not is_recognizable_ref(bad), f"Expected ref rejected: {bad!r}"

    # Valid short targets (>=2 zh chars / >=2 en words) pass target, but ref requires richer speech
    assert is_recognizable_target("好的。")
    assert is_recognizable_target("我觉得行。")
    assert not is_recognizable_ref("好的。")
    assert is_recognizable_ref("我觉得这个方案挺好的。")
    assert is_recognizable_target("Let's start.")
    assert not is_recognizable_ref("Let's start.")
    assert is_recognizable_ref("Let's start the meeting right now.")

    # Waveform audibility checks
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    assert not check_waveform_audible(silence, sample_rate=sr)
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    speech_like = 0.05 * np.sin(2 * np.pi * 440.0 * t)
    assert check_waveform_audible(speech_like, sample_rate=sr)
