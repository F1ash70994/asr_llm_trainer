"""Unit tests for the 3-layer freeze protection policy, partial unfreezing, LoRA, and optimizer isolation."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from src.inference.prompt_builder import IGNORE_INDEX, PromptBuilder
from src.models.adaptors import ConvSubsamplerAdaptor
from src.models.audio_llm import AudioLLM
from src.models.encoders import ConformerEncoder
from src.trainer.optimizer import build_optimizer, get_module_learning_rates
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


def _build_test_model(
    tokenizer: MockQwen3Tokenizer,
    freeze_cfg: dict,
    lora_cfg: dict | None = None,
) -> AudioLLM:
    encoder = ConformerEncoder(
        backend="builtin",
        input_feat_dim=80,
        output_dim=32,
        subsampling_factor=4,
        num_layers=4,
        num_heads=4,
        ffn_dim=64,
        conv_kernel_size=7,
    )
    adaptor = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
    llm = make_tiny_qwen3_llm(tokenizer, hidden_size=64, num_hidden_layers=2)
    return AudioLLM(
        encoder=encoder,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg=freeze_cfg,
        lora_cfg=lora_cfg,
    )


def test_stage1_freeze_eval_lock_bn_invariance_and_nograd(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify Stage 1 (Adaptor only): requires_grad, train() locks encoder/LLM in eval, BN stats invariant, no_grad."""
    model = _build_test_model(
        mock_tokenizer,
        freeze_cfg={
            "encoder": True,
            "encoder_unfreeze_last_n": 0,
            "adaptor": False,
            "llm": True,
            "llm_lora": False,
        },
    )

    # Layer 1: requires_grad check
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.adaptor.parameters())
    assert all(not p.requires_grad for p in model.llm.parameters())

    # Layer 2: calling model.train(True) MUST keep frozen encoder & LLM locked in eval()!
    model.train(True)
    assert model.training is True
    assert model.encoder.training is False
    assert model.adaptor.training is True
    assert model.llm.training is False

    # Verify BatchNorm running statistics inside frozen Conformer do NOT drift on forward!
    bn_modules = [m for m in model.encoder.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    assert len(bn_modules) > 0
    bn_before = [(m.running_mean.clone(), m.running_var.clone()) for m in bn_modules]

    # Layer 3: verify encoder forward runs under torch.no_grad() (output has no grad_fn)
    captured_grad_flags: list[bool] = []

    def _hook(_mod, _inp, output):
        feats = output[0]
        captured_grad_flags.append(feats.requires_grad)

    handle = model.encoder.register_forward_hook(_hook)
    try:
        audio_inputs = torch.randn(2, 80, 80) * 5.0 + 3.0  # shifted distribution to expose BN drift
        audio_lens = torch.tensor([80, 64], dtype=torch.long)
        aud_embeds, _ = model.encode_audio(audio_inputs, audio_lens)
    finally:
        handle.remove()

    assert captured_grad_flags == [False], "Frozen encoder output must not track autograd graph!"
    assert aud_embeds.requires_grad is True, "Trainable adaptor output must track gradients!"

    for m, (mean_before, var_before) in zip(bn_modules, bn_before):
        assert torch.equal(m.running_mean, mean_before), "Frozen encoder BatchNorm running_mean drifted!"
        assert torch.equal(m.running_var, var_before), "Frozen encoder BatchNorm running_var drifted!"

    # Layer 4: Optimizer excludes all frozen parameters and sets adaptor LR
    opt = build_optimizer(model, {"lr": 1e-4, "lr_adaptor": 3e-4, "weight_decay": 0.01})
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    adaptor_param_ids = {id(p) for p in model.adaptor.parameters()}
    assert opt_param_ids == adaptor_param_ids
    assert get_module_learning_rates(opt) == {"adaptor": 3e-4}


def test_stage3_partial_encoder_unfreeze_last_n(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify encoder_unfreeze_last_n=2 unfreezes ONLY top 2 blocks + final norm while locking lower blocks in eval."""
    model = _build_test_model(
        mock_tokenizer,
        freeze_cfg={
            "encoder": True,
            "encoder_unfreeze_last_n": 2,
            "adaptor": False,
            "llm": False,
            "llm_lora": False,
        },
    )
    model.train(True)

    # Subsampling & first 2 Conformer layers must stay frozen AND in eval mode!
    assert all(not p.requires_grad for p in model.encoder.subsampling.parameters())
    assert model.encoder.subsampling.training is False
    for idx in (0, 1):
        assert all(not p.requires_grad for p in model.encoder.layers[idx].parameters())
        assert model.encoder.layers[idx].training is False

    # Last 2 Conformer layers + final_norm must be trainable AND in train mode!
    for idx in (2, 3):
        assert all(p.requires_grad for p in model.encoder.layers[idx].parameters())
        assert model.encoder.layers[idx].training is True
    assert all(p.requires_grad for p in model.encoder.final_norm.parameters())

    # Differential LR optimizer assigns distinct LRs to encoder, adaptor, and llm
    opt = build_optimizer(
        model,
        {
            "lr": 1e-4,
            "lr_encoder": 5e-6,
            "lr_adaptor": 2e-5,
            "lr_llm": 1e-5,
            "weight_decay": 0.01,
        },
    )
    lrs = get_module_learning_rates(opt)
    assert lrs == {"encoder": 5e-6, "adaptor": 2e-5, "llm": 1e-5}

    # Forward + backward updates ONLY unfrozen encoder blocks, adaptor, and llm
    builder = PromptBuilder(mock_tokenizer, template_type="qwen3", enable_thinking=False)
    ex = builder.build_training_example("Transcribe.", "ok")
    input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    labels = torch.tensor([ex["labels"]], dtype=torch.long)

    out = model(torch.randn(1, 64, 80), torch.tensor([64]), input_ids, attn_mask, labels)
    assert out.loss is not None
    out.loss.backward()

    assert all(p.grad is None for p in model.encoder.subsampling.parameters())
    assert all(p.grad is None for p in model.encoder.layers[0].parameters())
    assert any(p.grad is not None for p in model.encoder.layers[3].parameters())
    assert any(p.grad is not None for p in model.adaptor.parameters())


@pytest.mark.skipif(importlib.util.find_spec("peft") is None, reason="peft not installed in this env")
def test_stage2_lora_injection_and_incremental_save_reload(
    mock_tokenizer: MockQwen3Tokenizer, tmp_path
) -> None:
    """Verify Stage 2 PEFT LoRA freeze policy, differential LRs, and incremental LoRA checkpointing."""
    from src.trainer.checkpoint import CheckpointManager, load_incremental_weights
    from src.trainer.parallel_wrapper import ParallelEngine

    lora_cfg = {
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"],
    }
    model = _build_test_model(
        mock_tokenizer,
        freeze_cfg={"encoder": True, "adaptor": False, "llm": True, "llm_lora": True},
        lora_cfg=lora_cfg,
    )
    assert model.llm.is_lora_enabled is True
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.adaptor.parameters())

    llm_trainable_names = [n for n, p in model.llm.named_parameters() if p.requires_grad]
    assert len(llm_trainable_names) > 0
    assert all("lora_" in n for n in llm_trainable_names)

    cfg = {
        "train": {"lr_adaptor": 1e-4, "lr_llm": 2e-5, "precision": "fp32", "grad_accum_steps": 1},
        "parallel": {"backend": "none"},
    }
    engine = ParallelEngine(model, cfg, total_steps=5, device=torch.device("cpu"))
    assert engine.get_learning_rates() == {"adaptor": 1e-4, "llm": 2e-5}

    ckpt_mgr = CheckpointManager(tmp_path / "stage2_ckpts")
    ckpt_dir = ckpt_mgr.save(engine, cfg=cfg, global_step=1, epoch=0)
    assert (ckpt_dir / "lora_adapter").is_dir()
    assert (ckpt_dir / "adaptor.safetensors").is_file() or (ckpt_dir / "adaptor.pt").is_file()

    # Reload into a fresh non-LoRA base AudioLLM (simulating AudioLLMPredictor.from_checkpoint)
    fresh = _build_test_model(
        mock_tokenizer,
        freeze_cfg={"encoder": True, "adaptor": True, "llm": True, "llm_lora": False},
    )
    loaded = load_incremental_weights(fresh, ckpt_dir)
    assert "adaptor" in loaded and "lora_adapter" in loaded
    assert fresh.llm.is_lora_enabled is True
