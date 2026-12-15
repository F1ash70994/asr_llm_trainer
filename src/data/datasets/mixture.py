"""Cross-format weighted mixture dataset combining heterogeneous sources (HF + JSONL + Kaldi + CSV)."""

from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioSample, BaseAudioDataset
from src.data.processor import AudioProcessor

logger = logging.getLogger(__name__)


@DATASET_REGISTRY.register("mixture", aliases=["mix"])
class MixtureAudioDataset(BaseAudioDataset):
    """Combines any number of heterogeneous registered datasets with per-source sampling weights.

    Enables continual learning with cross-format replay (e.g., 75% local Chinese JSONL/Kaldi +
    25% HuggingFace English LibriSpeech) while preserving a unified ``get_durations()`` vector
    for ``DistributedLengthGroupedSampler``.

    Example YAML::

        data:
          train:
            name: "mixture"
            seed: 42
            datasets:
              - name: "jsonl"
                weight: 1.0
                manifest_path: "data/zh_asr_train.jsonl"
                default_prompt: "Transcribe the following: <audio>"
              - name: "huggingface"
                weight: 0.3
                path: "openslr/librispeech_asr"
                subset: "clean"
                split: "train.100"
                default_prompt: "Transcribe the following: <audio>"
    """

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        datasets: Sequence[Mapping[str, Any]],
        seed: int = 42,
        default_prompt: str = "Transcribe the audio accurately.",
        default_system_prompt: Optional[str] = None,
        min_duration: float = 0.0,
        max_duration: Optional[float] = None,
        is_training: bool = True,
    ) -> None:
        super().__init__(
            processor=processor,
            default_prompt=default_prompt,
            default_system_prompt=default_system_prompt,
            min_duration=min_duration,
            max_duration=max_duration,
            is_training=is_training,
        )
        if not datasets:
            raise ValueError("MixtureAudioDataset requires a non-empty 'datasets' list.")

        self.sub_datasets: List[BaseAudioDataset] = []
        self._index_map: List[Tuple[int, int]] = []
        self._durations: List[float] = []
        rng = random.Random(int(seed))

        for ds_idx, spec in enumerate(datasets):
            spec_dict = dict(spec)
            weight = float(spec_dict.pop("weight", 1.0))
            max_hours_raw = spec_dict.pop("max_hours", None)
            max_hours = float(max_hours_raw) if max_hours_raw is not None else None
            if weight <= 0 or (max_hours is not None and max_hours <= 0):
                continue

            # Inherit global defaults unless overridden by child spec
            spec_dict.setdefault("default_prompt", default_prompt)
            if default_system_prompt is not None:
                spec_dict.setdefault("default_system_prompt", default_system_prompt)
            spec_dict.setdefault("min_duration", min_duration)
            if max_duration is not None:
                spec_dict.setdefault("max_duration", max_duration)

            child = DATASET_REGISTRY.build(
                spec_dict,
                processor=processor,
                is_training=is_training,
            )
            if not isinstance(child, BaseAudioDataset):
                raise TypeError(
                    f"MixtureAudioDataset child #{ds_idx} must inherit BaseAudioDataset "
                    f"(got {type(child).__name__})."
                )
            child_durs = child.get_durations()
            n_child = len(child)
            if n_child == 0:
                continue

            child_slot = len(self.sub_datasets)
            self.sub_datasets.append(child)

            selected_indices: List[int] = []
            if max_hours is not None:
                # Deterministic random sampling capped by cumulative audio hours
                target_sec = max_hours * 3600.0
                perm = list(range(n_child))
                rng.shuffle(perm)
                acc_sec = 0.0
                for local_i in perm:
                    d_i = float(child_durs[local_i])
                    if selected_indices and acc_sec + d_i > target_sec:
                        break
                    selected_indices.append(local_i)
                    acc_sec += d_i
                logger.info(
                    "Mixture child #%d capped to max_hours=%.2fh -> selected %d / %d samples (%.2fh).",
                    ds_idx,
                    max_hours,
                    len(selected_indices),
                    n_child,
                    acc_sec / 3600.0,
                )
            else:
                int_repeats = int(math.floor(weight))
                frac = weight - int_repeats
                for _ in range(int_repeats):
                    selected_indices.extend(range(n_child))
                if frac > 0:
                    take = max(1, int(round(n_child * frac)))
                    perm = list(range(n_child))
                    rng.shuffle(perm)
                    selected_indices.extend(perm[:take])

            for local_i in selected_indices:
                self._index_map.append((child_slot, local_i))
                self._durations.append(float(child_durs[local_i]))

        logger.info(
            "Loaded MixtureAudioDataset combining %d sub-datasets -> %d total samples (%.2f hours).",
            len(self.sub_datasets),
            len(self._index_map),
            sum(self._durations) / 3600.0,
        )

    def set_epoch(self, epoch: int) -> None:
        for child in self.sub_datasets:
            if hasattr(child, "set_epoch"):
                child.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self._index_map)

    def get_durations(self) -> List[float]:
        return list(self._durations)

    def __getitem__(self, index: int) -> AudioSample:
        child_slot, local_idx = self._index_map[index]
        return self.sub_datasets[child_slot][local_idx]
