"""Shared offline test fixtures: deterministic Qwen3-like tokenizer & tiny model factories."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pytest

from src.models.llms.qwen3 import Qwen3LLM


class MockQwen3Tokenizer:
    """Deterministic lightweight tokenizer mimicking Qwen3 special tokens without network downloads."""

    SPECIAL_TOKENS = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<unk>": 5,
    }

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.unk_token_id = 5
        self.eos_token = "<|im_end|>"
        self.pad_token = "<|endoftext|>"

        self._token_to_id: Dict[str, int] = dict(self.SPECIAL_TOKENS)
        self._id_to_token: Dict[int, str] = {v: k for k, v in self._token_to_id.items()}
        self._next_id = max(self._token_to_id.values()) + 1

        # Pre-register basic ASCII + whitespace tokens for deterministic round-trip encode/decode
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,!?:;-_'\"/":
            self._register_token(ch)

        escaped = sorted(self.SPECIAL_TOKENS.keys(), key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(t) for t in escaped) + ")")

    def _register_token(self, tok: str) -> int:
        if tok not in self._token_to_id:
            tid = self._next_id
            if tid >= self.vocab_size:
                return self.unk_token_id
            self._token_to_id[tok] = tid
            self._id_to_token[tid] = tok
            self._next_id += 1
        return self._token_to_id[tok]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._token_to_id.get(token, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.SPECIAL_TOKENS:
                ids.append(self.SPECIAL_TOKENS[part])
            else:
                for ch in part:
                    ids.append(self._register_token(ch))
        return ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        special_ids = set(self.SPECIAL_TOKENS.values())
        chars: List[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in special_ids:
                continue
            chars.append(self._id_to_token.get(int(tid), ""))
        return "".join(chars)


@pytest.fixture
def mock_tokenizer() -> MockQwen3Tokenizer:
    return MockQwen3Tokenizer(vocab_size=512)


def make_tiny_qwen3_llm(
    tokenizer: MockQwen3Tokenizer,
    *,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    enable_thinking: bool = False,
) -> Qwen3LLM:
    """Build a genuine tiny Qwen3/Qwen2 CausalLM offline on CPU for fast unit testing."""
    cfg: Dict[str, Any] = {
        "vocab_size": tokenizer.vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 512,
        "tie_word_embeddings": True,
    }
    return Qwen3LLM(
        pretrained_path=None,
        model_config=cfg,
        tokenizer=tokenizer,
        attn_implementation="eager",
        torch_dtype="float32",
        enable_thinking=enable_thinking,
    )
