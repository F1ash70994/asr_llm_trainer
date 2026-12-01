"""Unit tests for <audio> placeholder replacement, -100 label masking, Qwen3 thinking mode, and sampler."""

from __future__ import annotations

import torch

from src.data.collator import AudioLLMCollator
from src.data.datasets.base import AudioSample
from src.data.sampler import DistributedLengthGroupedSampler, DistributedSortedEvalSampler
from src.inference.prompt_builder import (
    AUDIO_TOKEN_INDEX,
    IGNORE_INDEX,
    PromptBuilder,
    strip_thinking,
)
from src.models.adaptors import ConvSubsamplerAdaptor
from src.models.audio_llm import AudioLLM
from src.models.encoders import ConformerEncoder
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


def test_prompt_builder_train_inference_parity_and_masking(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify training prefix matches inference prompt 100% and only assistant target + <|im_end|> is unmasked."""
    for enable_thinking in (False, True):
        builder = PromptBuilder(
            mock_tokenizer,
            template_type="qwen3",
            system_prompt="You are an ASR engine.",
            enable_thinking=enable_thinking,
        )
        prompt = "Transcribe the audio."
        target = "hello world"

        train_ex = builder.build_training_example(prompt, target)
        infer_ids = builder.build_inference_prompt(prompt)

        prefix_len = train_ex["prefix_len"][0]
        input_ids = train_ex["input_ids"]
        labels = train_ex["labels"]

        # 1. Exact train/inference prefix parity
        assert input_ids[:prefix_len] == infer_ids
        assert AUDIO_TOKEN_INDEX in infer_ids
        assert infer_ids.count(AUDIO_TOKEN_INDEX) == 1

        # 2. All system, user, <audio>, and assistant header tokens MUST be -100
        assert all(v == IGNORE_INDEX for v in labels[:prefix_len])

        # 3. Unmasked target tokens must decode to exact target and end with <|im_end|>
        unmasked_ids = [v for v in labels if v != IGNORE_INDEX]
        assert unmasked_ids == input_ids[prefix_len:]
        assert unmasked_ids[-1] == mock_tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert mock_tokenizer.decode(unmasked_ids, skip_special_tokens=True) == target

        # 4. Qwen3 non-thinking mode must inject empty <think>\n\n</think>\n\n inside the masked prefix
        prefix_str = builder.format_prompt_prefix(prompt)
        if not enable_thinking:
            assert "<think>\n\n</think>\n\n" in prefix_str
        else:
            assert "<think>\n\n</think>\n\n" not in prefix_str


def test_strip_thinking_helper() -> None:
    assert strip_thinking("<think>some reasoning\nstep 2</think>\n\nFinal Answer") == "Final Answer"
    assert strip_thinking("Plain transcription") == "Plain transcription"
    assert strip_thinking("<think>unterminated reasoning") == ""


def test_collator_and_audio_llm_label_expansion_mask(mock_tokenizer: MockQwen3Tokenizer) -> None:
    """Verify right-padding and audio-frame expansion place -100 on EVERY non-target timestep."""
    builder = PromptBuilder(mock_tokenizer, template_type="qwen3", enable_thinking=False)
    collator = AudioLLMCollator(builder, pad_token_id=mock_tokenizer.pad_token_id, mode="train")

    samples = [
        AudioSample(
            id="utt_1",
            audio_features=torch.randn(80, 80),  # 80 frames -> 20 Conformer -> 10 Adaptor
            duration=0.8,
            prompt="Transcribe.",
            target="abc",
        ),
        AudioSample(
            id="utt_2",
            audio_features=torch.randn(160, 80),  # 160 frames -> 40 Conformer -> 20 Adaptor
            duration=1.6,
            prompt="Transcribe this longer clip.",
            target="hello world",
        ),
    ]
    batch = collator(samples)

    assert batch["audio_inputs"].shape == (2, 160, 80)
    assert batch["audio_lens"].tolist() == [80, 160]
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape

    # Padding positions in collator must be IGNORE_INDEX
    pad_positions = batch["attention_mask"] == 0
    assert (batch["labels"][pad_positions] == IGNORE_INDEX).all()

    # Now run multimodal embedding & label merging inside AudioLLM
    encoder = ConformerEncoder(
        backend="builtin",
        input_feat_dim=80,
        output_dim=32,
        subsampling_factor=4,
        num_layers=1,
        num_heads=4,
        ffn_dim=64,
        conv_kernel_size=7,
    )
    adaptor = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=1)
    model = AudioLLM(encoder=encoder, adaptor=adaptor, llm=llm)

    aud_embeds, embed_lens = model.encode_audio(batch["audio_inputs"], batch["audio_lens"])
    assert embed_lens.tolist() == [10, 20]

    merged_embeds, merged_mask, merged_labels = model._merge_audio_and_text_embeddings(
        batch["input_ids"],
        batch["attention_mask"],
        aud_embeds,
        embed_lens,
        labels=batch["labels"],
        padding_side="right",
    )
    assert merged_labels is not None
    assert merged_embeds.shape[:2] == merged_mask.shape == merged_labels.shape

    for i, expected_target in enumerate(("abc", "hello world")):
        # Every padded position must be -100
        assert (merged_labels[i][merged_mask[i] == 0] == IGNORE_INDEX).all()
        # Exact count of unmasked tokens equals target tokens + <|im_end|>
        unmasked = merged_labels[i][merged_labels[i] != IGNORE_INDEX].tolist()
        assert mock_tokenizer.decode(unmasked, skip_special_tokens=True) == expected_target
        assert unmasked[-1] == mock_tokenizer.convert_tokens_to_ids("<|im_end|>")

        # Verify length expanded by (embed_lens[i] - 1) relative to text valid length
        text_valid_len = int(batch["attention_mask"][i].sum().item())
        merged_valid_len = int(merged_mask[i].sum().item())
        assert merged_valid_len == text_valid_len - 1 + int(embed_lens[i].item())


def test_distributed_length_grouped_sampler_budget_and_balance() -> None:
    """Verify dynamic duration budget, identical step counts across ranks, and epoch determinism."""
    durations = [1.0 + (i % 20) * 1.2 for i in range(200)]
    max_sec = 30.0
    world_size = 4

    samplers = [
        DistributedLengthGroupedSampler(
            durations=durations,
            max_audio_seconds_per_batch=max_sec,
            max_batch_size=16,
            num_replicas=world_size,
            rank=r,
            shuffle=True,
            seed=123,
            drop_last=True,
        )
        for r in range(world_size)
    ]

    # All ranks MUST have the exact same number of batches (zero DDP hang risk)
    lengths = [len(s) for s in samplers]
    assert len(set(lengths)) == 1 and lengths[0] > 0

    rank_batches = [list(s) for s in samplers]
    for r in range(world_size):
        for batch in rank_batches[r]:
            assert 1 <= len(batch) <= 16
            padded_cost = len(batch) * max(durations[idx] for idx in batch)
            if len(batch) > 1:
                assert padded_cost <= max_sec + 1e-6

    # Epoch change produces different ordering, same epoch reproduces exact ordering
    samplers[0].set_epoch(1)
    epoch1 = list(samplers[0])
    samplers[0].set_epoch(0)
    epoch0_repeat = list(samplers[0])
    assert epoch0_repeat == rank_batches[0]
    assert epoch1 != rank_batches[0]


def test_distributed_sorted_eval_sampler_no_duplicates() -> None:
    """Verify eval sampler covers 100% of samples across ranks with zero duplication and sorted order."""
    durations = [8.0, 2.0, 15.0, 1.5, 4.0, 11.0, 3.0, 6.0, 9.5, 2.5, 5.0]
    world_size = 3
    all_seen = []
    for r in range(world_size):
        s = DistributedSortedEvalSampler(durations, num_replicas=world_size, rank=r)
        idxs = list(s)
        # Durations within each rank must be non-decreasing
        rank_durs = [durations[i] for i in idxs]
        assert rank_durs == sorted(rank_durs)
        all_seen.extend(idxs)

    assert sorted(all_seen) == list(range(len(durations)))
