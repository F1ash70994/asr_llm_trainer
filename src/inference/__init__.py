"""Unified inference engine exports (lazy predictor import keeps data <-> inference acyclic)."""

from __future__ import annotations

from typing import Any

from src.inference.prompt_builder import (
    AUDIO_TOKEN_INDEX,
    IGNORE_INDEX,
    PromptBuilder,
    strip_thinking,
)

__all__ = [
    "AUDIO_TOKEN_INDEX",
    "AudioLLMPredictor",
    "IGNORE_INDEX",
    "PredictionResult",
    "PromptBuilder",
    "strip_thinking",
]


def __getattr__(name: str) -> Any:
    if name in {"AudioLLMPredictor", "PredictionResult"}:
        from src.inference import predictor

        return getattr(predictor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
