"""Unit tests for Encoder + Adaptor + LLM tensor alignment, batched generation, and checkpoint reload."""

from __future__ import annotations

from pathlib import Path

import torch

from src.inference.prompt_builder import AUDIO_TOKEN_INDEX, IGNORE_INDEX, PromptBuilder
from src.models.adaptors import ConvSubsamplerAdaptor, FrameStackMLPAdaptor, QFormerAdaptor
from src.models.audio_llm import AudioLLM
from src.models.encoders import (
    BEATsAudioEncoder,
    ConformerEncoder,
    WavLMHubertEncoder,
    WhisperAudioEncoder,
)
from src.trainer.checkpoint import CheckpointManager, load_incremental_weights
from src.trainer.parallel_wrapper import ParallelEngine
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


def _make_prompt_tensors(
    tokenizer: MockQwen3Tokenizer,
    prompts: list[str],
    targets: list[str],
    *,
    enable_thinking: bool = False,
):
    builder = PromptBuilder(tokenizer, template_type="qwen3", enable_thinking=enable_thinking)
    id_seqs, lab_seqs = [], []
    for p, t in zip(prompts, targets):
        ex = builder.build_training_example(p, t)
        id_seqs.append(ex["input_ids"])
        lab_seqs.append(ex["labels"])
    max_len = max(len(x) for x in id_seqs)
    input_ids = torch.full((len(id_seqs), max_len), tokenizer.pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((len(id_seqs), max_len), dtype=torch.long)
    labels = torch.full((len(id_seqs), max_len), IGNORE_INDEX, dtype=torch.long)
    for i, (ids, labs) in enumerate(zip(id_seqs, lab_seqs)):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, : len(ids)] = 1
        labels[i, : len(labs)] = torch.tensor(labs, dtype=torch.long)
    return input_ids, attn_mask, labels


def test_conformer_conv_subsampler_qwen3_10s_exact_alignment(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify exact Section 3.3 pipeline dimensions: 1000 Fbank -> 250 Conformer -> 125 Adaptor -> Qwen3."""
    encoder = ConformerEncoder(
        backend="builtin",
        input_feat_dim=80,
        output_dim=32,
        subsampling_factor=4,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
        conv_kernel_size=7,
    )
    adaptor = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    model = AudioLLM(
        encoder=encoder,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg={"encoder": True, "adaptor": False, "llm": True, "llm_lora": False},
    )

    # 10s audio at 100Hz Fbank = 1000 frames
    audio_inputs = torch.randn(1, 1000, 80)
    audio_lens = torch.tensor([1000], dtype=torch.long)

    enc_feats, feat_lens = model.encoder(audio_inputs, audio_lens)
    assert enc_feats.shape == (1, 250, 32)
    assert feat_lens.tolist() == [250]
    assert encoder.frame_rate == 25.0

    aud_embeds, embed_lens = model.adaptor(enc_feats, feat_lens)
    assert aud_embeds.shape == (1, 125, 64)
    assert embed_lens.tolist() == [125]

    input_ids, attn_mask, labels = _make_prompt_tensors(
        mock_tokenizer, ["Transcribe audio."], ["hello world"]
    )
    text_len = int(attn_mask.sum().item())

    out = model(
        audio_inputs=audio_inputs,
        audio_lens=audio_lens,
        input_ids=input_ids,
        attention_mask=attn_mask,
        labels=labels,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    # Exact merged length: L_text - 1 (<audio> slot) + 125 audio tokens
    assert out.merged_seq_len == text_len - 1 + 125
    assert out.num_audio_tokens == 125

    out.loss.backward()
    assert any(p.grad is not None for p in model.adaptor.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())


def test_whisper_frame_stack_mlp_qwen3_alignment(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify Whisper (50Hz, 30s pad + valid slice) + FrameStackMLP (4x -> 12.5Hz) + Qwen3."""
    encoder = WhisperAudioEncoder(
        pretrained_path=None,
        model_config={
            "num_mel_bins": 80,
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "decoder_layers": 1,
            "decoder_attention_heads": 4,
            "decoder_ffn_dim": 64,
            "max_source_positions": 150,  # 300 input mel frames max
            "vocab_size": 128,
        },
        pad_to_30s=True,
    )
    adaptor = FrameStackMLPAdaptor(
        in_dim=32,
        out_dim=64,
        downsample_rate=4,
        hidden_dim=64,
        activation="swiglu",
    )
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    model = AudioLLM(
        encoder=encoder,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg={"encoder": True, "adaptor": False, "llm": True, "llm_lora": False},
    )

    # Variable lengths: 160 frames (80 after 2x -> 20 after 4x) and 80 frames (40 after 2x -> 10 after 4x)
    audio_inputs = torch.randn(2, 160, 80)
    audio_lens = torch.tensor([160, 80], dtype=torch.long)

    aud_embeds, embed_lens = model.encode_audio(audio_inputs, audio_lens)
    assert aud_embeds.shape == (2, 20, 64)
    assert embed_lens.tolist() == [20, 10]

    input_ids, attn_mask, labels = _make_prompt_tensors(
        mock_tokenizer, ["Transcribe.", "Transcribe."], ["cat", "dog"]
    )
    out = model(audio_inputs, audio_lens, input_ids, attn_mask, labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.num_audio_tokens == 30


def test_wavlm_qformer_global_and_windowed_alignment(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify WavLM raw waveform encoder + Q-Former (both global fixed-length and windowed)."""
    wavlm_cfg = {
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "conv_dim": (16, 16, 16, 16, 16, 16, 16),
        "conv_stride": (5, 2, 2, 2, 2, 2, 2),
        "conv_kernel": (10, 3, 3, 3, 3, 2, 2),
        "num_conv_pos_embeddings": 16,
        "num_conv_pos_embedding_groups": 4,
        "feat_extract_norm": "group",
    }
    encoder = WavLMHubertEncoder(
        pretrained_path=None,
        model_type="wavlm",
        model_config=wavlm_cfg,
        use_weighted_layer_sum=True,
    )
    # 1. Global fixed-length Q-Former (always outputs num_queries=8 regardless of duration)
    qformer_global = QFormerAdaptor(
        in_dim=32, out_dim=64, hidden_dim=32, num_queries=8, num_layers=1, num_heads=4, window_frames=0
    )
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    model = AudioLLM(encoder=encoder, adaptor=qformer_global, llm=llm)

    waveforms = torch.randn(2, 16000)  # 1s at 16kHz
    wav_lens = torch.tensor([16000, 8000], dtype=torch.long)
    aud_embeds, embed_lens = model.encode_audio(waveforms, wav_lens)
    assert aud_embeds.shape == (2, 8, 64)
    assert embed_lens.tolist() == [8, 8]

    # 2. Windowed Q-Former
    qformer_win = QFormerAdaptor(
        in_dim=32, out_dim=64, hidden_dim=32, num_queries=4, num_layers=1, num_heads=4, window_frames=20
    )
    enc_feats, feat_lens = encoder(waveforms, wav_lens)
    win_embeds, win_lens = qformer_win(enc_feats, feat_lens)
    assert win_embeds.shape[0] == 2 and win_embeds.shape[2] == 64
    assert win_lens[0] >= win_lens[1]
    assert int(win_lens[0].item()) % 4 == 0


def test_beats_encoder_alignment(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify BEATs 128-dim Fbank patch encoder -> 50Hz output -> Adaptor -> LLM."""
    encoder = BEATsAudioEncoder(
        input_feat_dim=128,
        output_dim=32,
        time_patch_size=2,
        freq_patch_size=16,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
    )
    adaptor = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    model = AudioLLM(encoder=encoder, adaptor=adaptor, llm=llm)

    fbank = torch.randn(2, 100, 128)
    lens = torch.tensor([100, 60], dtype=torch.long)
    enc_feats, feat_lens = encoder(fbank, lens)
    assert enc_feats.shape == (2, 50, 32)
    assert feat_lens.tolist() == [50, 30]
    assert encoder.frame_rate == 50.0

    input_ids, attn_mask, labels = _make_prompt_tensors(
        mock_tokenizer, ["Describe sound.", "Describe sound."], ["dog bark", "music"]
    )
    out = model(fbank, lens, input_ids, attn_mask, labels)
    assert out.loss is not None and torch.isfinite(out.loss)


def test_left_padding_batched_generate_and_incremental_checkpoint_reload(
    mock_tokenizer: MockQwen3Tokenizer, tmp_path: Path
) -> None:
    """Verify batched Left-Padding generation and bit-identical incremental checkpoint hot-reload."""
    torch.manual_seed(0)
    encoder = ConformerEncoder(
        backend="builtin",
        input_feat_dim=80,
        output_dim=32,
        subsampling_factor=4,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
        conv_kernel_size=7,
    )
    adaptor = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    model = AudioLLM(
        encoder=encoder,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg={"encoder": True, "adaptor": False, "llm": True, "llm_lora": False},
    )

    # Save incremental checkpoint (only adaptor weights should be saved!)
    cfg = {
        "train": {"lr": 1e-3, "precision": "fp32", "grad_accum_steps": 1},
        "parallel": {"backend": "none"},
    }
    engine = ParallelEngine(model, cfg, total_steps=10, device=torch.device("cpu"))
    ckpt_mgr = CheckpointManager(tmp_path / "ckpts", save_optimizer_state=True)
    ckpt_dir = ckpt_mgr.save(engine, cfg=cfg, global_step=5, epoch=1)

    assert (ckpt_dir / "adaptor.safetensors").is_file() or (ckpt_dir / "adaptor.pt").is_file()
    assert not (ckpt_dir / "encoder_trainable.safetensors").exists()
    assert not (ckpt_dir / "llm_trainable.safetensors").exists()

    # Check batched left-padding generate produces outputs for variable-length audio & prompts
    builder = PromptBuilder(mock_tokenizer, template_type="qwen3", enable_thinking=False)
    p1 = builder.build_inference_prompt("Short prompt")
    p2 = builder.build_inference_prompt("A significantly longer user prompt for audio")
    max_t = max(len(p1), len(p2))
    input_ids = torch.full((2, max_t), mock_tokenizer.pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((2, max_t), dtype=torch.long)
    for i, seq in enumerate((p1, p2)):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, : len(seq)] = 1

    audio_inputs = torch.randn(2, 120, 80)
    audio_lens = torch.tensor([120, 48], dtype=torch.long)

    model.eval()
    # Confirm left-padding alignment inside _merge_audio_and_text_embeddings
    aud_embeds, embed_lens = model.encode_audio(audio_inputs, audio_lens)
    merged_emb, merged_mask, _ = model._merge_audio_and_text_embeddings(
        input_ids, attn_mask, aud_embeds, embed_lens, labels=None, padding_side="left"
    )
    # Rightmost token MUST be valid (attention_mask == 1) for every batch item under left-padding!
    assert (merged_mask[:, -1] == 1).all()
    assert merged_emb.shape[:2] == merged_mask.shape

    gen_before = model.generate(
        audio_inputs, audio_lens, input_ids, attn_mask, max_new_tokens=6, do_sample=False
    )
    assert gen_before.shape[0] == 2
    assert gen_before.shape[1] >= 1

    # Corrupt adaptor weights, then hot-reload incremental checkpoint -> bit-identical forward & generate!
    with torch.no_grad():
        for p in model.adaptor.parameters():
            p.zero_()
    load_incremental_weights(model, ckpt_dir, strict=True)
    gen_after = model.generate(
        audio_inputs, audio_lens, input_ids, attn_mask, max_new_tokens=6, do_sample=False
    )
    assert torch.equal(gen_before, gen_after)
