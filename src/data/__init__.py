"""High-throughput audio data pipeline with unified build_dataset() / build_dataloader() entrypoints."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

from torch.utils.data import DataLoader, Dataset, IterableDataset

from src.core.dist_utils import get_device
from src.core.registry import DATASET_REGISTRY
from src.data.collator import AudioLLMCollator
from src.data.datasets import (
    AudioRecord,
    AudioSample,
    BaseAudioDataset,
    CocktailTSASRDataset,
    CsvAudioDataset,
    DynamicCocktailTSASRDataset,
    HuggingFaceAudioDataset,
    JsonlAudioDataset,
    KaldiAudioDataset,
    MixtureAudioDataset,
    RecordAudioDataset,
    WebDatasetAudioDataset,
    expand_shard_urls,
)
from src.data.processor import AudioProcessor, SpecAugment
from src.data.sampler import (
    DistributedLengthGroupedSampler,
    DistributedSortedEvalSampler,
    compute_total_optimizer_steps,
)


def infer_dataset_spec(
    source: Union[str, Path, Mapping[str, Any]],
    *,
    dataset_format: Optional[str] = None,
    subset: Optional[str] = None,
    split: Optional[str] = None,
    audio_root: str = "",
    default_prompt: Optional[str] = None,
    field_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Build a registry-ready dataset config dict from a CLI path/repo string or YAML mapping."""
    if isinstance(source, Mapping):
        spec = dict(source)
        if default_prompt and "default_prompt" not in spec:
            spec["default_prompt"] = default_prompt
        return spec

    raw = str(source)
    p = Path(raw)
    fmt = dataset_format.lower() if dataset_format else None

    if fmt is None:
        if p.is_dir() and (p / "wav.scp").is_file():
            fmt = "kaldi"
        elif p.suffix.lower() in {".csv", ".tsv"}:
            fmt = "csv"
        elif p.suffix.lower() in {".parquet", ".arrow"}:
            fmt = "huggingface"
        elif p.suffix.lower() == ".tar" or ".tar" in raw:
            fmt = "webdataset"
        elif p.is_file() or p.suffix.lower() in {".jsonl", ".json"}:
            fmt = "jsonl"
        else:
            # Non-file repo identifier (e.g. "openslr/librispeech_asr") -> HuggingFace Hub
            fmt = "huggingface"

    spec: Dict[str, Any] = {"name": fmt}
    if fmt == "kaldi":
        spec["data_dir"] = raw
        if audio_root:
            spec["audio_root"] = audio_root
    elif fmt in {"huggingface", "hf", "parquet"}:
        spec["path"] = raw
        if subset:
            spec["subset"] = subset
        if split:
            spec["split"] = split
    elif fmt == "webdataset":
        spec["shards"] = raw
    else:
        spec["manifest_path"] = raw
        if audio_root:
            spec["audio_root"] = audio_root

    if default_prompt:
        spec["default_prompt"] = default_prompt
    if field_map:
        spec["field_map"] = dict(field_map)
    return spec


def build_dataset(
    split_cfg: Mapping[str, Any],
    *,
    processor: AudioProcessor,
    is_training: bool = True,
    default_prompt: Optional[str] = None,
    default_system_prompt: Optional[str] = None,
) -> Dataset:
    """Instantiate any registered dataset format (jsonl, huggingface, kaldi, csv, webdataset, mixture)."""
    cfg = dict(split_cfg)
    if default_prompt and "default_prompt" not in cfg:
        cfg["default_prompt"] = default_prompt
    if default_system_prompt is not None and "default_system_prompt" not in cfg:
        cfg["default_system_prompt"] = default_system_prompt
    return DATASET_REGISTRY.build(cfg, processor=processor, is_training=is_training)


def build_dataloader(
    dataset: Dataset,
    *,
    cfg: Mapping[str, Any],
    collator: Optional[Callable[..., Any]] = None,
    is_training: bool = True,
    batch_size: Optional[int] = None,
) -> Tuple[DataLoader, int]:
    """Assemble a PyTorch DataLoader with length-grouped dynamic batching (train) or sorted eval sharding."""
    dl_cfg = cfg.get("dataloader", {})
    num_workers = int(dl_cfg.get("num_workers", 4))
    pin_memory = bool(dl_cfg.get("pin_memory", True)) and get_device().type == "cuda"
    persistent_workers = bool(dl_cfg.get("persistent_workers", False)) and is_training and num_workers > 0
    prefetch_factor = int(dl_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None

    dl_common: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    if collator is not None:
        dl_common["collate_fn"] = collator
    if prefetch_factor is not None:
        dl_common["prefetch_factor"] = prefetch_factor

    if isinstance(dataset, IterableDataset):
        bs = int(batch_size or cfg.get("data", {}).get("sampler", {}).get("max_batch_size", 16))
        loader = DataLoader(dataset, batch_size=bs, **dl_common)
        est_batches = int(cfg.get("train", {}).get("max_steps", 1000)) * int(
            cfg.get("train", {}).get("grad_accum_steps", 1)
        )
        return loader, max(1, est_batches)

    if is_training:
        sampler_cfg = cfg.get("data", {}).get("sampler", {})
        durations = dataset.get_durations() if hasattr(dataset, "get_durations") else [1.0] * len(dataset)  # type: ignore[arg-type]
        batch_sampler = DistributedLengthGroupedSampler(
            durations=durations,
            max_audio_seconds_per_batch=float(sampler_cfg.get("max_audio_seconds_per_batch", 120.0)),
            max_batch_size=sampler_cfg.get("max_batch_size"),
            min_batch_size=int(sampler_cfg.get("min_batch_size", 1)),
            shuffle=True,
            seed=int(cfg.get("seed", 42)),
            mega_batch_mult=int(sampler_cfg.get("mega_batch_mult", 50)),
            drop_last=bool(sampler_cfg.get("drop_last", True)),
        )
        loader = DataLoader(dataset, batch_sampler=batch_sampler, **dl_common)
        return loader, len(batch_sampler)

    durations = dataset.get_durations() if hasattr(dataset, "get_durations") else [1.0] * len(dataset)  # type: ignore[arg-type]
    eval_sampler = DistributedSortedEvalSampler(durations)
    eval_bs = int(batch_size or cfg.get("evaluation", {}).get("batch_size", 16))
    loader = DataLoader(dataset, batch_size=eval_bs, sampler=eval_sampler, **dl_common)
    return loader, len(loader)


__all__ = [
    "AudioLLMCollator",
    "AudioProcessor",
    "AudioRecord",
    "AudioSample",
    "BaseAudioDataset",
    "CsvAudioDataset",
    "DistributedLengthGroupedSampler",
    "DistributedSortedEvalSampler",
    "HuggingFaceAudioDataset",
    "JsonlAudioDataset",
    "KaldiAudioDataset",
    "MixtureAudioDataset",
    "RecordAudioDataset",
    "SpecAugment",
    "WebDatasetAudioDataset",
    "build_dataloader",
    "build_dataset",
    "compute_total_optimizer_steps",
    "expand_shard_urls",
    "infer_dataset_spec",
]
