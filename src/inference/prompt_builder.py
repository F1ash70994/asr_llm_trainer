"""Unified PromptBuilder ensuring 100% template and tokenization parity across training, inference, and eval."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.core.constants import AUDIO_TOKEN_INDEX, IGNORE_INDEX

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks and unwrap ``<answer>...</answer>`` if present."""
    cleaned = text
    if "<think>" in cleaned:
        cleaned = _THINK_BLOCK_RE.sub("", cleaned)
        # Handle truncated generation where <think> was opened but never closed.
        if "<think>" in cleaned and "</think>" not in cleaned:
            cleaned = cleaned.split("<think>", 1)[0]
    ans_match = _ANSWER_BLOCK_RE.search(cleaned)
    if ans_match is not None:
        cleaned = ans_match.group(1)
    return cleaned.strip()


class PromptBuilder:
    """Builds identical ChatML / Qwen3 / HF chat prompts for training, inference, and evaluation.

    Uses a sentinel token ID (``AUDIO_TOKEN_INDEX = -200``) at every ``<audio>`` placeholder
    so the base LLM vocabulary and embedding tables never need resizing.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        template_type: str = "qwen3",
        system_prompt: Optional[str] = "You are a helpful audio assistant.",
        audio_placeholder: str = "<audio>",
        enable_thinking: bool = False,
        default_audio_position: str = "prefix",
    ) -> None:
        self.tokenizer = tokenizer
        self.template_type = template_type.lower()
        self.system_prompt = system_prompt
        self.audio_placeholder = audio_placeholder
        self.enable_thinking = bool(enable_thinking)
        self.default_audio_position = default_audio_position.lower()

        if self.template_type not in {"qwen3", "chatml", "hf"}:
            raise ValueError(
                f"Unsupported template_type '{template_type}'. Expected 'qwen3', 'chatml', or 'hf'."
            )
        if self.default_audio_position not in {"prefix", "suffix"}:
            raise ValueError(
                f"Unsupported default_audio_position '{default_audio_position}'. "
                "Expected 'prefix' or 'suffix'."
            )

        self._eos_token_id = self._resolve_eos_token_id()

    def _resolve_eos_token_id(self) -> Optional[int]:
        if self.template_type in {"qwen3", "chatml"}:
            im_end_id = self._lookup_single_token("<|im_end|>")
            if im_end_id is not None:
                return im_end_id
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_id, (list, tuple)):
            return int(eos_id[0]) if eos_id else None
        return int(eos_id) if eos_id is not None else None

    def _lookup_single_token(self, token_str: str) -> Optional[int]:
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            tok_id = self.tokenizer.convert_tokens_to_ids(token_str)
            unk_id = getattr(self.tokenizer, "unk_token_id", None)
            if isinstance(tok_id, int) and tok_id >= 0 and tok_id != unk_id:
                return tok_id
        return None

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._eos_token_id

    def _ensure_audio_placeholder(self, user_prompt: str, include_audio: bool) -> str:
        text = (user_prompt or "").strip()
        # Normalize NeMo SALM locator tag (<|audioplaceholder|>) to our canonical placeholder
        if "<|audioplaceholder|>" in text and self.audio_placeholder != "<|audioplaceholder|>":
            text = text.replace("<|audioplaceholder|>", self.audio_placeholder)
        if not include_audio:
            return text
        if self.audio_placeholder in text:
            return text
        if not text:
            return self.audio_placeholder
        if self.default_audio_position == "suffix":
            return f"{text} {self.audio_placeholder}"
        return f"{self.audio_placeholder}\n{text}"

    def _format_chatml_prefix(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        include_audio: bool = True,
    ) -> str:
        sys_msg = self.system_prompt if system_prompt is None else system_prompt
        parts: List[str] = []

        if sys_msg:
            parts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>\n")

        if history:
            for hist_user, hist_assistant in history:
                parts.append(f"<|im_start|>user\n{hist_user}<|im_end|>\n")
                parts.append(f"<|im_start|>assistant\n{hist_assistant}<|im_end|>\n")

        user_content = self._ensure_audio_placeholder(user_prompt, include_audio=include_audio)
        parts.append(f"<|im_start|>user\n{user_content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")

        # Qwen3 non-thinking mode explicitly injects an empty <think> block so the model
        # skips chain-of-thought tokens and directly outputs the answer/transcription.
        if self.template_type == "qwen3" and not self.enable_thinking:
            parts.append("<think>\n\n</think>\n\n")

        return "".join(parts)

    def _format_hf_prefix(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        include_audio: bool = True,
    ) -> str:
        if not hasattr(self.tokenizer, "apply_chat_template") or not getattr(
            self.tokenizer, "chat_template", None
        ):
            return self._format_chatml_prefix(
                user_prompt,
                system_prompt=system_prompt,
                history=history,
                include_audio=include_audio,
            )

        sys_msg = self.system_prompt if system_prompt is None else system_prompt
        messages: List[Dict[str, str]] = []
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        if history:
            for hist_user, hist_assistant in history:
                messages.append({"role": "user", "content": hist_user})
                messages.append({"role": "assistant", "content": hist_assistant})
        user_content = self._ensure_audio_placeholder(user_prompt, include_audio=include_audio)
        messages.append({"role": "user", "content": user_content})

        try:
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            )
        except TypeError:
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    def format_prompt_prefix(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        include_audio: bool = True,
    ) -> str:
        """Render the exact text prefix immediately preceding assistant generation."""
        if self.template_type == "hf":
            return self._format_hf_prefix(
                user_prompt,
                system_prompt=system_prompt,
                history=history,
                include_audio=include_audio,
            )
        return self._format_chatml_prefix(
            user_prompt,
            system_prompt=system_prompt,
            history=history,
            include_audio=include_audio,
        )

    def encode_text_with_audio_placeholder(self, text: str) -> List[int]:
        """Tokenize ``text`` while replacing every ``<audio>`` with ``AUDIO_TOKEN_INDEX``."""
        if self.audio_placeholder not in text:
            return list(self.tokenizer.encode(text, add_special_tokens=False))

        chunks = text.split(self.audio_placeholder)
        token_ids: List[int] = []
        for idx, chunk in enumerate(chunks):
            if chunk:
                token_ids.extend(self.tokenizer.encode(chunk, add_special_tokens=False))
            if idx < len(chunks) - 1:
                token_ids.append(AUDIO_TOKEN_INDEX)
        return token_ids

    def encode_target(self, target: str) -> List[int]:
        """Tokenize assistant target response and append exact end-of-turn stop token."""
        target_ids = list(self.tokenizer.encode(target, add_special_tokens=False))
        if self.template_type in {"qwen3", "chatml"}:
            im_end_id = self._lookup_single_token("<|im_end|>")
            if im_end_id is not None:
                target_ids.append(im_end_id)
                return target_ids
        if self._eos_token_id is not None:
            target_ids.append(self._eos_token_id)
        return target_ids

    def build_training_example(
        self,
        prompt: str,
        target: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        include_audio: bool = True,
    ) -> Dict[str, List[int]]:
        """Build training ``input_ids`` and ``labels`` with exact ``-100`` masking.

        All System, User, ``<audio>``, and Assistant prefix (including Qwen3 empty ``<think>``
        tags) tokens are masked with ``IGNORE_INDEX (-100)``. Only the assistant response and
        its end-of-turn token receive loss supervision.
        """
        prefix_text = self.format_prompt_prefix(
            prompt,
            system_prompt=system_prompt,
            history=history,
            include_audio=include_audio,
        )
        prefix_ids = self.encode_text_with_audio_placeholder(prefix_text)
        target_ids = self.encode_target(target)

        input_ids = prefix_ids + target_ids
        labels = [IGNORE_INDEX] * len(prefix_ids) + list(target_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "prefix_len": [len(prefix_ids)],
        }

    def build_inference_prompt(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[Tuple[str, str]]] = None,
        include_audio: bool = True,
    ) -> List[int]:
        """Build inference ``input_ids`` matching the exact training prompt prefix."""
        prefix_text = self.format_prompt_prefix(
            prompt,
            system_prompt=system_prompt,
            history=history,
            include_audio=include_audio,
        )
        return self.encode_text_with_audio_placeholder(prefix_text)
