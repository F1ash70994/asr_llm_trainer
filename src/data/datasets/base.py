"""Decoupled audio dataset abstractions: lightweight AudioRecord + unified preprocessing pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

from src.data.processor import AudioProcessor, AudioSource


@dataclass
class AudioRecord:
    """Format-agnostic lightweight metadata record produced by dataset readers prior to decoding."""

    id: str
    audio: Optional[AudioSource]
    duration: float = 0.0
    prompt: Optional[str] = None
    target: str = ""
    system_prompt: Optional[str] = None
    audio_path: Optional[str] = None
    sample_rate: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioSample:
    """Canonical decoded & feature-extracted sample passed into AudioLLMCollator / AudioLLMPredictor."""

    id: str
    audio_features: torch.Tensor
    duration: float
    prompt: str
    target: str = ""
    system_prompt: Optional[str] = None
    audio_path: Optional[str] = None
    include_audio: bool = True
    audio_segment_ids: Optional[torch.Tensor] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAudioDataset(Dataset, ABC):
    """Abstract base dataset decoupling format parsing from unified audio preprocessing & filtering.

    Subclasses only need to parse their specific storage format into ``AudioRecord`` objects;
    duration bounds checking, default prompt fallback, and ``AudioProcessor`` execution are all
    centralized here.
    """

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        default_prompt: str = "Transcribe the audio accurately.",
        default_system_prompt: Optional[str] = None,
        min_duration: float = 0.0,
        max_duration: Optional[float] = None,
        is_training: bool = True,
    ) -> None:
        super().__init__()
        self.processor = processor
        self.default_prompt = default_prompt
        self.default_system_prompt = default_system_prompt
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration) if max_duration is not None else None
        self.is_training = bool(is_training)

    def _within_duration_bounds(self, duration: float) -> bool:
        if duration <= 0.0:
            return True
        if duration < self.min_duration:
            return False
        if self.max_duration is not None and duration > self.max_duration:
            return False
        return True

    def record_to_sample(self, record: AudioRecord) -> AudioSample:
        """Convert a format-agnostic ``AudioRecord`` into a feature-ready ``AudioSample``."""
        prompt = record.prompt if record.prompt else self.default_prompt
        sys_prompt = (
            record.system_prompt
            if record.system_prompt is not None
            else self.default_system_prompt
        )

        if record.audio is None:
            empty_feat = (
                torch.zeros(1, dtype=torch.float32)
                if self.processor.feature_type == "waveform"
                else torch.zeros(1, self.processor.n_mels, dtype=torch.float32)
            )
            return AudioSample(
                id=record.id,
                audio_features=empty_feat,
                duration=0.0,
                prompt=prompt,
                target=record.target,
                system_prompt=sys_prompt,
                audio_path=None,
                include_audio=False,
                metadata=record.metadata,
            )

        meta = record.metadata or {}
        start_sec = meta.get("start")
        end_sec = meta.get("end")
        channel = meta.get("channel")
        feats, decoded_duration = self.processor.process(
            record.audio,
            sample_rate=record.sample_rate,
            is_training=self.is_training,
            start_sec=float(start_sec) if start_sec is not None else None,
            end_sec=float(end_sec) if end_sec is not None else None,
            channel=int(channel) if channel is not None else None,
        )
        duration = float(record.duration) if record.duration > 0.0 else decoded_duration
        return AudioSample(
            id=record.id,
            audio_features=feats,
            duration=duration,
            prompt=prompt,
            target=record.target,
            system_prompt=sys_prompt,
            audio_path=record.audio_path,
            include_audio=True,
            metadata=record.metadata,
        )

    @abstractmethod
    def __len__(self) -> int:
        """Number of valid samples in the dataset."""

    @abstractmethod
    def __getitem__(self, index: int) -> AudioSample:
        """Load and preprocess the sample at ``index``."""

    @abstractmethod
    def get_durations(self) -> List[float]:
        """Return duration (in seconds) for every item without decoding audio waveforms."""


class RecordAudioDataset(BaseAudioDataset):
    """Concrete map-style dataset backed by an in-memory list of lightweight ``AudioRecord`` items."""

    def __init__(
        self,
        records: Optional[List[AudioRecord]] = None,
        **base_kwargs: Any,
    ) -> None:
        super().__init__(**base_kwargs)
        self.records: List[AudioRecord] = []
        self._durations: List[float] = []
        if records:
            self._set_records(records)

    def _set_records(self, records: List[AudioRecord]) -> int:
        filtered: List[AudioRecord] = []
        durations: List[float] = []
        skipped = 0
        for rec in records:
            if not self._within_duration_bounds(rec.duration):
                skipped += 1
                continue
            filtered.append(rec)
            durations.append(float(rec.duration) if rec.duration > 0.0 else 1.0)
        self.records = filtered
        self._durations = durations
        return skipped

    def __len__(self) -> int:
        return len(self.records)

    def get_durations(self) -> List[float]:
        return list(self._durations)

    def __getitem__(self, index: int) -> AudioSample:
        return self.record_to_sample(self.records[index])
