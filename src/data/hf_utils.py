"""Unified HuggingFace datasets / save_to_disk / Parquet / Arrow loader with zero-codec audio handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union


def read_hf_column(ds: Any, col_name: str) -> List[Any]:
    """Materialize a column from an HF Dataset (or mock) as a plain Python list in one bulk read.

    In ``datasets>=4.0``, ``ds[col_name]`` returns a lazy ``datasets.Column`` whose per-item
    ``col[idx]`` indexing performs an Arrow slice per row (turning 150k rows into several minutes).
    Reading directly via PyArrow ``ds.data.column(col_name).to_pylist()`` (or bulk ``to_list()`` /
    ``col[:]``) extracts all rows in C++ in ~20ms.
    """
    if getattr(ds, "_indices", None) is None:
        data = getattr(ds, "data", None)
        if data is not None and hasattr(data, "column"):
            try:
                return data.column(col_name).to_pylist()
            except Exception:
                pass

    col = ds[col_name]
    if isinstance(col, list):
        return col
    if hasattr(col, "to_list"):
        return list(col.to_list())
    if hasattr(col, "to_pylist"):
        return list(col.to_pylist())
    try:
        sliced = col[:]
        if isinstance(sliced, list):
            return sliced
    except Exception:
        pass
    return list(col)


def disable_hf_audio_decoding(ds: Any) -> Any:
    """Disable HF datasets' built-in Audio decoder (avoids requiring torchcodec on datasets>=4.0).

    ``AudioProcessor`` natively decodes ``{"bytes": ..., "path": ...}`` via soundfile/torchaudio.
    """
    features = getattr(ds, "features", None)
    if not features or not hasattr(ds, "cast_column"):
        return ds
    try:
        import datasets

        for col_name, feat in list(features.items()):
            if isinstance(feat, datasets.Audio):
                ds = ds.cast_column(col_name, datasets.Audio(decode=False))
    except Exception:
        pass
    return ds


def load_hf_audio_table(
    *,
    path: Optional[str],
    subset: Optional[str] = None,
    split: str = "train",
    data_files: Optional[Union[str, Sequence[str], Mapping[str, Any]]] = None,
    load_from_disk: bool = False,
    trust_remote_code: bool = False,
    auto_concat_sharded_split: bool = True,
) -> Any:
    """Load a HuggingFace Hub dataset, ``save_to_disk`` Arrow folder, or local Parquet/Arrow files.

    Automatically handles:
        - ``save_to_disk`` folders (auto-detected via ``dataset_dict.json`` / ``dataset_info.json``)
        - ``split="train.100+train.360"`` syntax on ``DatasetDict``
        - Optional fallback concatenating ``train*`` splits when ``split="train"`` is sharded
        - Disabling HF's built-in ``Audio`` decoder so ``AudioProcessor`` handles decoding cleanly
    """
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "Loading HuggingFace datasets requires `datasets`. Install via `pip install datasets`."
        ) from exc

    local_p = Path(path) if path else None
    is_arrow_dir = bool(
        local_p is not None
        and local_p.is_dir()
        and ((local_p / "dataset_dict.json").is_file() or (local_p / "dataset_info.json").is_file())
    )

    if load_from_disk or is_arrow_dir:
        if not path:
            raise ValueError("load_from_disk=True requires 'path'.")
        loaded = datasets.load_from_disk(path)
        if isinstance(loaded, datasets.DatasetDict):
            if "+" in split:
                parts = [loaded[s.strip()] for s in split.split("+") if s.strip() in loaded]
                if not parts:
                    raise KeyError(f"None of splits '{split}' found in {path}; available: {list(loaded.keys())}")
                ds = datasets.concatenate_datasets(parts)
            elif split in loaded:
                ds = loaded[split]
            elif auto_concat_sharded_split:
                matched = [k for k in sorted(loaded.keys()) if k.startswith(split)]
                if not matched:
                    raise KeyError(f"Split '{split}' not found in {path}; available: {list(loaded.keys())}")
                ds = datasets.concatenate_datasets([loaded[k] for k in matched])
            else:
                raise KeyError(f"Split '{split}' not found in {path}; available: {list(loaded.keys())}")
        else:
            ds = loaded
        return disable_hf_audio_decoding(ds)

    if path is None and data_files is None:
        raise ValueError("load_hf_audio_table requires 'path' or 'data_files'.")

    resolved_path = path
    resolved_files = data_files
    if resolved_path and Path(resolved_path).suffix.lower() in {".parquet", ".arrow"}:
        resolved_files = resolved_path
        resolved_path = "parquet" if Path(resolved_path).suffix.lower() == ".parquet" else "arrow"

    kwargs: Dict[str, Any] = {"split": split}
    if subset:
        kwargs["name"] = subset
    if resolved_files is not None:
        kwargs["data_files"] = resolved_files
    if trust_remote_code:
        kwargs["trust_remote_code"] = True

    try:
        ds = datasets.load_dataset(resolved_path or "parquet", **kwargs)
    except ValueError:
        if not auto_concat_sharded_split:
            raise
        fallback_kwargs = {k: v for k, v in kwargs.items() if k != "split"}
        all_ds = datasets.load_dataset(resolved_path or "parquet", **fallback_kwargs)
        if isinstance(all_ds, datasets.DatasetDict):
            matched = [k for k in sorted(all_ds.keys()) if k.startswith(split)]
            if not matched:
                raise
            ds = datasets.concatenate_datasets([all_ds[k] for k in matched])
        else:
            ds = all_ds

    return disable_hf_audio_decoding(ds)
