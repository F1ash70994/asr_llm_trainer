"""WebDataset sequential .tar shard loader reusing canonical AudioRecord & AudioProcessor."""

from __future__ import annotations

import glob
import json
import logging
import random
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from torch.utils.data import IterableDataset, get_worker_info

from src.core.dist_utils import get_rank, get_world_size
from src.core.registry import DATASET_REGISTRY
from src.data.datasets.base import AudioRecord, AudioSample
from src.data.processor import AudioProcessor

logger = logging.getLogger(__name__)

_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".pcm"}


def expand_shard_urls(urls: Union[str, Sequence[str]]) -> List[str]:
    """Expand glob patterns or brace ranges (e.g. ``shards/train-{0000..0099}.tar``) into shard paths."""
    raw_list = [urls] if isinstance(urls, str) else list(urls)
    resolved: List[str] = []
    for pattern in raw_list:
        if "{" in pattern and ".." in pattern and "}" in pattern:
            prefix, rest = pattern.split("{", 1)
            body, suffix = rest.split("}", 1)
            start_str, end_str = body.split("..", 1)
            width = len(start_str) if start_str.startswith("0") else 0
            for idx in range(int(start_str), int(end_str) + 1):
                num_str = f"{idx:0{width}d}" if width else str(idx)
                candidate = f"{prefix}{num_str}{suffix}"
                if Path(candidate).exists() or candidate.startswith(("http://", "https://", "pipe:")):
                    resolved.append(candidate)
        else:
            matched = sorted(glob.glob(pattern))
            if matched:
                resolved.extend(matched)
            elif Path(pattern).exists() or pattern.startswith(("http://", "https://", "pipe:")):
                resolved.append(pattern)
    return resolved


@DATASET_REGISTRY.register("webdataset")
class WebDatasetAudioDataset(IterableDataset):
    """Sequential `.tar` shard streaming dataset with distributed shard splitting and length bucketing."""

    def __init__(
        self,
        *,
        processor: AudioProcessor,
        shards: Union[str, Sequence[str]],
        field_map: Optional[Mapping[str, str]] = None,
        default_prompt: str = "Transcribe the audio accurately.",
        default_system_prompt: Optional[str] = None,
        min_duration: float = 0.0,
        max_duration: Optional[float] = None,
        shuffle_shards: bool = True,
        sort_buffer_size: int = 256,
        seed: int = 42,
        is_training: bool = True,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.processor = processor
        self.shard_paths = expand_shard_urls(shards)
        if not self.shard_paths:
            raise FileNotFoundError(f"No WebDataset shards matched: {shards}")

        self.field_map = dict(field_map or {})
        self.default_prompt = default_prompt
        self.default_system_prompt = default_system_prompt
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration) if max_duration is not None else None
        self.shuffle_shards = bool(shuffle_shards)
        self.sort_buffer_size = max(1, int(sort_buffer_size))
        self.seed = int(seed)
        self.is_training = bool(is_training)
        self._rank_override = rank
        self._world_size_override = world_size
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _select_shards_for_worker(self) -> List[str]:
        rank = get_rank() if self._rank_override is None else self._rank_override
        world_size = get_world_size() if self._world_size_override is None else self._world_size_override

        shards = list(self.shard_paths)
        if self.shuffle_shards and self.is_training:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(shards)

        if len(shards) < world_size:
            repeats = (world_size + len(shards) - 1) // len(shards)
            shards = (shards * repeats)[:world_size]

        rank_shards = shards[rank::world_size]
        worker = get_worker_info()
        if worker is not None and worker.num_workers > 1:
            return rank_shards[worker.id :: worker.num_workers]
        return rank_shards

    def _iter_tar_samples(self, shard_path: str) -> Iterator[Tuple[str, bytes, Dict[str, Any]]]:
        current_key: Optional[str] = None
        current_audio: Optional[bytes] = None
        current_meta: Dict[str, Any] = {}

        def _flush() -> Optional[Tuple[str, bytes, Dict[str, Any]]]:
            if current_key is not None and current_audio is not None:
                return (current_key, current_audio, current_meta)
            return None

        with tarfile.open(shard_path, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                p = Path(name)
                ext = p.suffix.lower()
                key = str(p.with_suffix(""))

                if current_key is not None and key != current_key:
                    ready = _flush()
                    if ready is not None:
                        yield ready
                    current_audio = None
                    current_meta = {}
                current_key = key

                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read()

                if ext in _AUDIO_EXTENSIONS:
                    current_audio = raw
                elif ext == ".json":
                    current_meta.update(json.loads(raw.decode("utf-8")))
                elif ext == ".txt":
                    current_meta.setdefault("target", raw.decode("utf-8").strip())

            ready = _flush()
            if ready is not None:
                yield ready

    def _build_sample(self, key: str, audio_bytes: bytes, meta: Dict[str, Any]) -> Optional[AudioSample]:
        dur_key = self.field_map.get("duration", "duration")
        target_key = self.field_map.get("target", "target")
        prompt_key = self.field_map.get("prompt", "prompt")

        meta_dur = float(meta.get(dur_key, 0.0) or 0.0)
        if meta_dur > 0.0:
            if meta_dur < self.min_duration:
                return None
            if self.max_duration is not None and meta_dur > self.max_duration:
                return None

        feats, decoded_duration = self.processor.process(audio_bytes, is_training=self.is_training)
        duration = meta_dur if meta_dur > 0.0 else decoded_duration
        if duration < self.min_duration:
            return None
        if self.max_duration is not None and duration > self.max_duration:
            return None

        rec = AudioRecord(
            id=str(meta.get(self.field_map.get("id", "id"), key)),
            audio=audio_bytes,
            duration=duration,
            prompt=str(meta.get(prompt_key) or self.default_prompt),
            target=str(meta.get(target_key, meta.get("text", ""))),
            system_prompt=meta.get("system_prompt", self.default_system_prompt),
            metadata=meta,
        )
        return AudioSample(
            id=rec.id,
            audio_features=feats,
            duration=rec.duration,
            prompt=rec.prompt or self.default_prompt,
            target=rec.target,
            system_prompt=rec.system_prompt,
            audio_path=None,
            include_audio=True,
            metadata=rec.metadata,
        )

    def __iter__(self) -> Iterator[AudioSample]:
        shards = self._select_shards_for_worker()
        buffer: List[AudioSample] = []

        for shard in shards:
            for key, audio_bytes, meta in self._iter_tar_samples(shard):
                sample = self._build_sample(key, audio_bytes, meta)
                if sample is None:
                    continue
                buffer.append(sample)
                if len(buffer) >= self.sort_buffer_size:
                    buffer.sort(key=lambda s: s.duration)
                    yield from buffer
                    buffer.clear()

        if buffer:
            buffer.sort(key=lambda s: s.duration)
            yield from buffer
            buffer.clear()
