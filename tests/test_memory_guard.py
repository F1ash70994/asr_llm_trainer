"""Unit tests for GPU memory-safety utilities, LoRA AMP patch, micro-batch splitting, and duration bounds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from src.core.constants import IGNORE_INDEX
from src.data import AudioLLMCollator, AudioProcessor, build_dataset
from src.data.datasets.base import AudioSample
from src.data.datasets.ts_asr_dataset import COCKTAIL_STANDARD_PROMPT, concat_features_with_segment_ids
from src.data.datasets.ts_asr_dynamic_dataset import DynamicCocktailTSASRDataset
from src.inference.prompt_builder import PromptBuilder
from src.models.adaptors.frame_stack_mlp import FrameStackMLPAdaptor
from src.models.audio_llm import AudioLLM
from src.models.encoders.whisper import WhisperAudioEncoder
from src.trainer.engine import TrainerEngine
from src.trainer.memory_guard import (
    estimate_batch_merged_tokens,
    patch_peft_lora_amp_forward,
    split_batch_by_token_budget,
)
from src.trainer.parallel_wrapper import ParallelEngine
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


class _MockPeftLoraLinear(nn.Module):
    """Minimal stand-in reproducing PEFT lora.Linear.forward FP32 input-cast behavior."""

    def __init__(self, in_features: int, out_features: int, r: int = 4) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False).to(torch.bfloat16)
        self.base_layer.weight.requires_grad = False
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, r, bias=False).float()})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_features, bias=False).float()})
        nn.init.normal_(self.lora_B["default"].weight, std=0.05)
        self.lora_dropout = nn.ModuleDict({"default": nn.Identity()})
        self.scaling = {"default": 2.0}
        self.active_adapters = ["default"]
        self.disable_adapters = False
        self.merged = False
        self.use_dora = {"default": False}
        self.orig_calls = 0

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self.orig_calls += 1
        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype
        for active_adapter in self.active_adapters:
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            x_cast = x.to(lora_A.weight.dtype)
            result = result + lora_B(lora_A(dropout(x_cast))) * scaling
        return result.to(torch_result_dtype)


def test_patch_peft_lora_amp_forward_avoids_fp32_cast_and_preserves_gradients(monkeypatch: Any) -> None:
    torch.manual_seed(0)
    mod = _MockPeftLoraLinear(16, 16, r=4)
    seen_dropout_dtypes: list[torch.dtype] = []

    class _DtypeSpy(nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            seen_dropout_dtypes.append(inp.dtype)
            return inp

    mod.lora_dropout["default"] = _DtypeSpy()

    # Patch is idempotent
    assert patch_peft_lora_amp_forward(mod) == 1
    assert patch_peft_lora_amp_forward(mod) == 0

    # On CPU (no CUDA autocast), delegates cleanly to original forward
    x_bf16 = torch.randn(2, 6, 16, dtype=torch.bfloat16)
    ref_out = mod(x_bf16)
    assert mod.orig_calls == 1
    assert seen_dropout_dtypes[-1] == torch.float32

    # Simulate CUDA autocast(bf16) active: dropout input must stay BF16, no FP32 upcast!
    # Also simulate autocast inside F.linear by temporarily wrapping lora_A/lora_B forward to cast weight to bf16
    orig_a_fwd = mod.lora_A["default"].forward
    orig_b_fwd = mod.lora_B["default"].forward

    def _amp_linear_a(inp: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(inp, mod.lora_A["default"].weight.to(inp.dtype))

    def _amp_linear_b(inp: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(inp, mod.lora_B["default"].weight.to(inp.dtype))

    monkeypatch.setattr(mod.lora_A["default"], "forward", _amp_linear_a)
    monkeypatch.setattr(mod.lora_B["default"], "forward", _amp_linear_b)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type="cuda": True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type="cuda": torch.bfloat16)

    seen_dropout_dtypes.clear()
    amp_out = mod(x_bf16)
    assert mod.orig_calls == 1  # Original FP32-casting forward was bypassed
    assert seen_dropout_dtypes == [torch.bfloat16]
    assert amp_out.dtype == torch.bfloat16
    assert torch.allclose(amp_out.float(), ref_out.float(), atol=5e-2)

    # FP32 master weights still receive exact FP32 gradients
    amp_out.float().sum().backward()
    assert mod.lora_A["default"].weight.dtype == torch.float32
    assert mod.lora_A["default"].weight.grad is not None
    assert mod.lora_A["default"].weight.grad.dtype == torch.float32

    # Restore patched linears
    monkeypatch.setattr(mod.lora_A["default"], "forward", orig_a_fwd)
    monkeypatch.setattr(mod.lora_B["default"], "forward", orig_b_fwd)


def _make_tiny_audio_llm() -> tuple[AudioLLM, AudioLLMCollator]:
    enc = WhisperAudioEncoder(
        pretrained_path=None,
        model_config={
            "num_mel_bins": 16,
            "d_model": 32,
            "encoder_layers": 1,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "decoder_layers": 1,
            "decoder_attention_heads": 4,
            "decoder_ffn_dim": 64,
            "max_source_positions": 200,
        },
        pad_to_30s=False,
        use_segment_embedding=True,
    )
    adaptor = FrameStackMLPAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=64, dropout=0.0)
    llm = make_tiny_qwen3_llm(MockQwen3Tokenizer(vocab_size=256), hidden_size=64, num_hidden_layers=1)
    model = AudioLLM(
        enc,
        adaptor,
        llm,
        freeze_cfg={"encoder": False, "adaptor": False, "llm": False, "llm_lora": True},
    )
    model.eval()  # deterministic (no dropout) for exact gradient parity test
    pb = PromptBuilder(tokenizer=llm.tokenizer, template_type="qwen3", enable_thinking=False)
    collator = AudioLLMCollator(prompt_builder=pb, pad_token_id=llm.pad_token_id, mode="train")
    return model, collator


def test_split_batch_by_token_budget_exact_gradient_parity() -> None:
    torch.manual_seed(42)
    model, collator = _make_tiny_audio_llm()

    samples = []
    specs = [
        (24, "hi"),
        (28, "hello world"),
        (80, "this is a much longer transcript with many more words to trigger splitting"),
        (32, "ok"),
    ]
    for idx, (n_frames, target) in enumerate(specs):
        ref_f = torch.randn(10, 16)
        mix_f = torch.randn(n_frames, 16)
        comb, seg_ids = concat_features_with_segment_ids(ref_f, mix_f)
        samples.append(
            AudioSample(
                id=f"s{idx}",
                audio_features=comb,
                duration=float(n_frames + 10) / 100.0,
                prompt=COCKTAIL_STANDARD_PROMPT,
                target=target,
                audio_segment_ids=seg_ids,
            )
        )

    batch = collator(samples)
    full_tokens = estimate_batch_merged_tokens(batch, audio_downsample_factor=4)
    assert full_tokens > 0

    # Under budget -> fast-path returns single batch unchanged
    unsplit = split_batch_by_token_budget(
        batch, max_tokens_per_micro_batch=full_tokens + 10, audio_downsample_factor=4
    )
    assert len(unsplit) == 1 and unsplit[0][1] == 1.0

    # Tight budget -> splits into multiple trimmed sub-batches whose weights sum to 1.0
    sub_batches = split_batch_by_token_budget(
        batch, max_tokens_per_micro_batch=full_tokens // 2, audio_downsample_factor=4
    )
    assert len(sub_batches) >= 2
    assert abs(sum(w for _, w in sub_batches) - 1.0) < 1e-6
    # Verify shorter sub-batch had its audio/text dimensions trimmed
    assert any(sb["audio_inputs"].shape[1] < batch["audio_inputs"].shape[1] for sb, _ in sub_batches)

    # Full-batch reference gradients
    model.zero_grad()
    out_full = model(
        audio_inputs=batch["audio_inputs"],
        audio_lens=batch["audio_lens"],
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        audio_segment_ids=batch["audio_segment_ids"],
    )
    out_full.loss.backward()
    ref_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    # Sub-batched gradients must match full-batch gradients identically
    model.zero_grad()
    split_loss = 0.0
    for sb, w in sub_batches:
        out_sub = model(
            audio_inputs=sb["audio_inputs"],
            audio_lens=sb["audio_lens"],
            input_ids=sb["input_ids"],
            attention_mask=sb["attention_mask"],
            labels=sb["labels"],
            audio_segment_ids=sb["audio_segment_ids"],
        )
        split_loss += float(out_sub.loss.detach().item()) * w
        (out_sub.loss * w).backward()

    assert abs(split_loss - float(out_full.loss.detach().item())) < 1e-4
    for name, ref_g in ref_grads.items():
        cur_g = dict(model.named_parameters())[name].grad
        assert cur_g is not None
        assert torch.allclose(cur_g, ref_g, atol=1e-4, rtol=1e-3), f"Grad mismatch on {name}"


def test_trainer_engine_auto_splits_oversized_batch(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model, collator = _make_tiny_audio_llm()
    samples = []
    for idx in range(4):
        comb, seg_ids = concat_features_with_segment_ids(torch.randn(10, 16), torch.randn(20 + idx * 10, 16))
        samples.append(
            AudioSample(
                id=f"tr_{idx}",
                audio_features=comb,
                duration=0.4,
                prompt=COCKTAIL_STANDARD_PROMPT,
                target="hello world " * (idx + 1),
                audio_segment_ids=seg_ids,
            )
        )
    batch = collator(samples)
    loader = [batch, batch]

    cfg = {
        "train": {
            "output_dir": str(tmp_path / "ckpt"),
            "max_epochs": 1,
            "max_steps": 1,
            "grad_accum_steps": 2,
            "precision": "fp32",
            "lr": 1e-4,
            "save_interval_steps": 0,
            "eval_interval_steps": 0,
            "max_tokens_per_micro_batch": 60,  # Force auto-splitting on this tiny batch
        },
        "parallel": {"backend": "none"},
        "logging": {"log_interval": 1, "tensorboard_dir": None},
    }
    parallel = ParallelEngine(model, cfg, total_steps=2, device=torch.device("cpu"))
    engine = TrainerEngine(
        parallel_engine=parallel,
        train_loader=loader,  # type: ignore[arg-type]
        cfg=cfg,
    )
    summary = engine.train()
    assert summary["global_step"] == 1
    assert engine._split_log_count >= 1


def test_ts_asr_dataset_durations_and_negative_expansion_bound(tmp_path: Path) -> None:
    sr = 16000
    wav_short = tmp_path / "short.wav"
    wav_long = tmp_path / "long.wav"
    sf.write(str(wav_short), 0.1 * np.ones(int(2.0 * sr), dtype=np.float32), sr)
    sf.write(str(wav_long), 0.1 * np.ones(int(20.0 * sr), dtype=np.float32), sr)

    # 1. CocktailTSASRDataset.get_durations includes ref_max_sec and handles missing duration safely
    real_manifest = tmp_path / "real.jsonl"
    rows = [
        {"id": "r0", "mix_audio": str(wav_short), "ref_audio": str(wav_short), "target": "hi", "duration": 2.0},
        {"id": "r1", "mix_audio": str(wav_short), "ref_audio": str(wav_short), "target": "hi", "duration": 0.0},
    ]
    real_manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    proc = AudioProcessor(sample_rate=sr, feature_type="whisper_mel", n_mels=16)
    ds = build_dataset(
        {"name": "ts_asr", "manifest_path": str(real_manifest), "concat_mode": "segment", "ref_max_sec": 4.0},
        processor=proc,
        is_training=True,
    )
    durs = ds.get_durations()
    assert durs[0] == 6.0  # 2.0s mix + 4.0s ref
    assert durs[1] == 14.0  # 10.0s fallback + 4.0s ref (never collapses to 0.1s)

    # 2. DynamicCocktailTSASRDataset bounds negative-sample interferer canvas expansion
    base_wav = torch.zeros(int(2.0 * sr))
    bounded = DynamicCocktailTSASRDataset._compute_sample_max_mix_samples(base_wav, sr, max_mix_sec=25.5)
    assert bounded == int(6.0 * sr)  # max(2*1.5, 2+4) = 6.0s, never 25.5s!
