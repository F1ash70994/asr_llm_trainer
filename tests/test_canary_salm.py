"""Unit tests for NVIDIA Canary-Qwen-2.5B (NeMo SALM) adapter: baseline eval & continual fine-tuning."""

from __future__ import annotations

import importlib.util
import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data import AudioProcessor, JsonlAudioDataset
from src.evaluation.evaluator import DistributedEvaluator
from src.inference.predictor import AudioLLMPredictor
from src.inference.prompt_builder import PromptBuilder
from src.models.canary_salm import (
    CanarySALMAdaptor,
    CanarySALMEncoder,
    CanarySALMLLM,
    build_canary_salm_audio_llm,
)
from src.models.encoders.conformer import ConformerEncoder
from src.trainer.checkpoint import CheckpointManager, load_incremental_weights
from src.trainer.optimizer import build_optimizer, get_module_learning_rates
from src.trainer.parallel_wrapper import ParallelEngine
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


class _MockNeMoPreprocessor(nn.Module):
    """Mimics NeMo AudioToMelSpectrogramPreprocessor: [B, T_wav] -> ([B, 80, T_mel], mel_lens)."""

    def __init__(self, n_mels: int = 80, hop: int = 160) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.hop = hop

    def forward(self, input_signal: torch.Tensor, length: torch.Tensor):
        b, t_wav = input_signal.shape
        t_mel = max(1, t_wav // self.hop)
        # Deterministic projection of waveform chunks into [B, n_mels, T_mel]
        trimmed = input_signal[:, : t_mel * self.hop].view(b, t_mel, self.hop)
        energy = trimmed.abs().mean(dim=-1, keepdim=True)  # [B, T_mel, 1]
        mel = energy.expand(b, t_mel, self.n_mels).transpose(1, 2).contiguous()
        mel_lens = (length // self.hop).clamp(min=1, max=t_mel)
        return mel, mel_lens


class _MockNeMoFastConformer(nn.Module):
    """Mimics NeMo ConformerEncoder: expects [B, D_in, T], returns ([B, D_out, T_enc], enc_lens)."""

    def __init__(self, d_in: int = 80, d_model: int = 32, num_layers: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self._inner = ConformerEncoder(
            backend="builtin",
            input_feat_dim=d_in,
            output_dim=d_model,
            subsampling_factor=8,  # 8x = 12.5Hz like Canary FastConformer
            num_layers=num_layers,
            num_heads=4,
            ffn_dim=64,
            conv_kernel_size=7,
        )
        self.layers = self._inner.layers
        self.final_norm = self._inner.final_norm

    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor):
        # NeMo passes [B, D_in, T] and returns [B, D_model, T_enc]
        feats, feat_lens = self._inner(audio_signal.transpose(1, 2), length)
        return feats.transpose(1, 2).contiguous(), feat_lens


class _MockNeMoIdentityConnector(nn.Module):
    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor):
        return audio_signal, length


class _MockNeMoTokenizerWrapper:
    def __init__(self, hf_tok: MockQwen3Tokenizer) -> None:
        self.tokenizer = hf_tok


class _MockNeMoPerception(nn.Module):
    def __init__(self, enc_dim: int = 32, llm_dim: int = 64) -> None:
        super().__init__()
        self.preprocessor = _MockNeMoPreprocessor(n_mels=80, hop=160)
        self.spec_augmentation = None
        self.encoder = _MockNeMoFastConformer(d_in=80, d_model=enc_dim, num_layers=4)
        self.modality_adapter = _MockNeMoIdentityConnector()
        self.proj = nn.Linear(enc_dim, llm_dim)


class _MockSALM(nn.Module):
    def __init__(self, tokenizer: MockQwen3Tokenizer, llm_module: nn.Module) -> None:
        super().__init__()
        self.perception = _MockNeMoPerception(enc_dim=32, llm_dim=64)
        self.llm = llm_module
        self.tokenizer = _MockNeMoTokenizerWrapper(tokenizer)
        self.audio_locator_tag = "<|audioplaceholder|>"


def _write_wav(path: Path, duration_sec: float, sr: int = 16000) -> None:
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


def test_canary_salm_prompt_suffix_and_baseline_evaluation(
    mock_tokenizer: MockQwen3Tokenizer, tmp_path: Path
) -> None:
    """Verify Canary-Qwen-2.5B suffix prompt parity + baseline EN WER & ZH CER evaluation."""
    tiny_qwen = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    salm = _MockSALM(mock_tokenizer, tiny_qwen.model)

    cfg = {
        "model": {
            "type": "canary_salm",
            "pretrained_path": "nvidia/canary-qwen-2.5b",
            "torch_dtype": "float32",
            "frame_rate": 12.5,
            "enable_thinking": False,
        },
        "freeze": {"encoder": True, "adaptor": True, "llm": True, "llm_lora": False},
    }
    model = build_canary_salm_audio_llm(cfg, salm_model=salm)
    assert isinstance(model.encoder, CanarySALMEncoder)
    assert isinstance(model.adaptor, CanarySALMAdaptor)
    assert isinstance(model.llm, CanarySALMLLM)
    assert model.encoder.input_type == "waveform"
    assert model.encoder.frame_rate == 12.5

    # Verify Canary exact suffix prompt layout (zero system prompt, <audio> after instruction, non-thinking)
    builder = PromptBuilder(
        model.llm.tokenizer,
        template_type="qwen3",
        system_prompt="",
        default_audio_position="suffix",
        enable_thinking=False,
    )
    prefix = builder.format_prompt_prefix("Transcribe the following:")
    assert prefix == "<|im_start|>user\nTranscribe the following: <audio><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    # NeMo <|audioplaceholder|> tag is normalized automatically
    prefix_nemo = builder.format_prompt_prefix("Transcribe the following: <|audioplaceholder|>")
    assert prefix_nemo == prefix

    # Prepare tiny English & Chinese eval sets
    wav_en = tmp_path / "en.wav"
    wav_zh = tmp_path / "zh.wav"
    _write_wav(wav_en, 0.8)
    _write_wav(wav_zh, 1.0)

    en_manifest = tmp_path / "en_eval.jsonl"
    zh_manifest = tmp_path / "zh_eval.jsonl"
    en_manifest.write_text(
        json.dumps({"id": "en_0", "audio_path": str(wav_en), "duration": 0.8, "target": "hello world"}) + "\n",
        encoding="utf-8",
    )
    zh_manifest.write_text(
        json.dumps({"id": "zh_0", "audio_path": str(wav_zh), "duration": 1.0, "target": "你好世界"}) + "\n",
        encoding="utf-8",
    )

    processor = AudioProcessor(sample_rate=16000, feature_type="waveform")
    predictor = AudioLLMPredictor(model, processor, builder, device=torch.device("cpu"))

    en_ds = JsonlAudioDataset(
        processor=processor,
        manifest_path=en_manifest,
        default_prompt="Transcribe the following: <audio>",
        is_training=False,
    )
    zh_ds = JsonlAudioDataset(
        processor=processor,
        manifest_path=zh_manifest,
        default_prompt="Transcribe the following: <audio>",
        is_training=False,
    )

    en_summary = DistributedEvaluator(
        predictor, en_ds, metric_name="wer", output_dir=tmp_path / "eval_en", batch_size=1, num_workers=0, generation_kwargs={"max_new_tokens": 4}
    ).evaluate()
    zh_summary = DistributedEvaluator(
        predictor, zh_ds, metric_name="cer", output_dir=tmp_path / "eval_zh", batch_size=1, num_workers=0, generation_kwargs={"max_new_tokens": 4}
    ).evaluate()

    assert en_summary["num_samples"] == 1 and "wer" in en_summary["metrics"]
    assert zh_summary["num_samples"] == 1 and "cer" in zh_summary["metrics"]


def test_canary_salm_continual_unfreeze_and_incremental_checkpoint(
    mock_tokenizer: MockQwen3Tokenizer, tmp_path: Path
) -> None:
    """Verify partial FastConformer unfreeze (last 2 blocks) + differential LRs + incremental checkpoint reload."""
    torch.manual_seed(0)
    tiny_qwen = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    salm = _MockSALM(mock_tokenizer, tiny_qwen.model)

    cfg = {
        "model": {
            "type": "canary_salm",
            "pretrained_path": "nvidia/canary-qwen-2.5b",
            "torch_dtype": "float32",
            "frame_rate": 12.5,
        },
        "freeze": {
            "encoder": True,
            "encoder_unfreeze_last_n": 2,
            "adaptor": False,
            "llm": True,
            "llm_lora": False,
        },
        "train": {
            "lr": 1e-5,
            "lr_encoder": 5e-6,
            "lr_adaptor": 3e-5,
            "precision": "fp32",
            "grad_accum_steps": 1,
        },
        "parallel": {"backend": "none"},
    }
    model = build_canary_salm_audio_llm(cfg, salm_model=salm)
    model.train(True)

    # First 2 FastConformer layers frozen + eval; top 2 trainable + train; adaptor trainable; LLM frozen + eval
    assert all(not p.requires_grad for p in model.encoder.encoder.layers[0].parameters())
    assert model.encoder.encoder.layers[0].training is False
    assert all(p.requires_grad for p in model.encoder.encoder.layers[3].parameters())
    assert model.encoder.encoder.layers[3].training is True
    assert all(p.requires_grad for p in model.adaptor.parameters())
    assert all(not p.requires_grad for p in model.llm.parameters())
    assert model.llm.training is False

    opt = build_optimizer(model, cfg["train"])
    assert get_module_learning_rates(opt) == {"adaptor": 3e-5, "encoder": 5e-6}

    # Forward + backward on 16kHz raw waveform
    builder = PromptBuilder(
        model.llm.tokenizer, template_type="qwen3", system_prompt="", default_audio_position="suffix"
    )
    ex = builder.build_training_example("Transcribe the following:", "hello")
    input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    labels = torch.tensor([ex["labels"]], dtype=torch.long)
    wav = torch.randn(1, 16000)
    wav_len = torch.tensor([16000], dtype=torch.long)

    out = model(wav, wav_len, input_ids, attn_mask, labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert any(p.grad is not None for p in model.encoder.encoder.layers[3].parameters())
    assert all(p.grad is None for p in model.encoder.encoder.layers[0].parameters())

    # Save incremental checkpoint -> contains adaptor + unfrozen encoder subset only
    engine = ParallelEngine(model, cfg, total_steps=5, device=torch.device("cpu"))
    ckpt_dir = CheckpointManager(tmp_path / "canary_ckpts").save(engine, cfg=cfg, global_step=1, epoch=0)
    assert (ckpt_dir / "adaptor.safetensors").is_file()
    assert (ckpt_dir / "encoder_trainable.safetensors").is_file()
    assert not (ckpt_dir / "llm_trainable.safetensors").exists()

    # Hot-reload into corrupted model -> restores exact outputs
    model.eval()
    with torch.no_grad():
        logits_before = model(wav, wav_len, input_ids, attn_mask).logits.clone()
        for p in model.adaptor.parameters():
            p.zero_()
    load_incremental_weights(model, ckpt_dir)
    with torch.no_grad():
        logits_after = model(wav, wav_len, input_ids, attn_mask).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("peft") is None, reason="peft not installed in this env")
def test_canary_salm_preserves_existing_english_lora_on_continual_ft(
    mock_tokenizer: MockQwen3Tokenizer, tmp_path: Path
) -> None:
    """Verify Canary-Qwen-2.5B's existing pretrained PEFT LoRA is preserved (never wiped) during continual FT."""
    from peft import LoraConfig, TaskType, get_peft_model

    tiny_qwen = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    peft_llm = get_peft_model(
        tiny_qwen.model,
        LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
    )
    # Stamp recognizable non-zero values into Canary's pretrained LoRA B weights
    with torch.no_grad():
        for name, p in peft_llm.named_parameters():
            if "lora_B" in name:
                p.fill_(0.1234)

    salm = _MockSALM(mock_tokenizer, peft_llm)
    cfg = {
        "model": {"type": "canary_salm", "torch_dtype": "float32"},
        "freeze": {"encoder": True, "encoder_unfreeze_last_n": 1, "adaptor": False, "llm": True, "llm_lora": True},
        "lora": {"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]},
        "train": {"lr_encoder": 5e-6, "lr_adaptor": 3e-5, "lr_llm": 1e-5, "precision": "fp32", "grad_accum_steps": 1},
        "parallel": {"backend": "none"},
    }
    model = build_canary_salm_audio_llm(cfg, salm_model=salm)

    # Existing LoRA weights MUST still equal 0.1234 AND have requires_grad=True!
    lora_b_params = [p for n, p in model.llm.named_parameters() if "lora_B" in n]
    assert len(lora_b_params) > 0
    for p in lora_b_params:
        assert p.requires_grad is True
        assert torch.allclose(p, torch.full_like(p, 0.1234))

    # Base Qwen3 weights MUST stay frozen!
    base_params = [p for n, p in model.llm.named_parameters() if "lora_" not in n]
    assert all(not p.requires_grad for p in base_params)

    engine = ParallelEngine(model, cfg, total_steps=5, device=torch.device("cpu"))
    assert engine.get_learning_rates() == {"adaptor": 3e-5, "encoder": 5e-6, "llm": 1e-5}
    ckpt_dir = CheckpointManager(tmp_path / "canary_lora_ckpt").save(engine, cfg=cfg, global_step=1, epoch=0)
    assert (ckpt_dir / "lora_adapter").is_dir()
    assert (ckpt_dir / "adaptor.safetensors").is_file()
    assert (ckpt_dir / "encoder_trainable.safetensors").is_file()
