"""Centralized path configuration for data, models, and isolated caches.

Single source of truth: ``configs/paths.yaml`` (overrideable via environment variables
``ASR_LLM_ROOT_DIR`` / ``ASR_LLM_DATA_ROOT`` / ``ASR_LLM_MODELS_ROOT`` / ``ASR_LLM_CACHE_ROOT``
or per-run config overrides ``paths.root_dir=...``).

All YAML configs may use ``${ROOT_DIR}``, ``${DATA_ROOT}``, ``${MODELS_ROOT}``, and
``${CACHE_ROOT}``, which ``src.core.config.load_config()`` expands automatically.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG_FILE = PROJECT_ROOT / "configs" / "paths.yaml"
FALLBACK_ROOT_DIR = Path("/mnt/yanshuchang/lizhou")


def _load_paths_yaml(config_path: Optional[Path] = None) -> Dict[str, Optional[str]]:
    path = config_path or PATHS_CONFIG_FILE
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected mapping in {path}, got {type(data)}")
    return {
        k: (str(v).strip() if v is not None and str(v).strip() else None)
        for k, v in data.items()
        if k in {"root_dir", "data_root", "models_root", "cache_root"}
    }


def _clean_opt(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def resolve_paths(
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    config_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """Resolve ``root_dir``, ``data_root``, ``models_root``, and ``cache_root``.

    Precedence (highest -> lowest):
        1. ``overrides`` dict (e.g. ``--override paths.root_dir=...``)
        2. Environment variables (``ASR_LLM_ROOT_DIR``, ``ASR_LLM_DATA_ROOT``, ...)
        3. ``configs/paths.yaml``
        4. Fallback default (``/mnt/yanshuchang/lizhou``)
    """
    file_cfg = _load_paths_yaml(config_path)
    ov = overrides or {}

    root_str = (
        _clean_opt(ov.get("root_dir"))
        or _clean_opt(os.environ.get("ASR_LLM_ROOT_DIR"))
        or file_cfg.get("root_dir")
        or str(FALLBACK_ROOT_DIR)
    )
    root_dir = Path(root_str)

    def _derive(key: str, env_key: str, default_subdir: str) -> Path:
        explicit = (
            _clean_opt(ov.get(key))
            or _clean_opt(os.environ.get(env_key))
            or file_cfg.get(key)
        )
        return Path(explicit) if explicit else (root_dir / default_subdir)

    return {
        "root_dir": root_dir,
        "data_root": _derive("data_root", "ASR_LLM_DATA_ROOT", "data"),
        "models_root": _derive("models_root", "ASR_LLM_MODELS_ROOT", "models"),
        "cache_root": _derive("cache_root", "ASR_LLM_CACHE_ROOT", "cache"),
    }


def get_root_dir() -> Path:
    return resolve_paths()["root_dir"]


def get_data_root() -> Path:
    return resolve_paths()["data_root"]


def get_models_root() -> Path:
    return resolve_paths()["models_root"]


def get_cache_root() -> Path:
    return resolve_paths()["cache_root"]


def data_path(*parts: Union[str, Path]) -> str:
    """Build a path string under the configured ``data_root``."""
    return str(get_data_root().joinpath(*parts))


def model_path(*parts: Union[str, Path]) -> str:
    """Build a path string under the configured ``models_root``."""
    return str(get_models_root().joinpath(*parts))


def cache_path(*parts: Union[str, Path]) -> str:
    """Build a path string under the configured ``cache_root``."""
    return str(get_cache_root().joinpath(*parts))


def expand_path_placeholders(
    obj: Any,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
    config_path: Optional[Path] = None,
) -> Any:
    """Recursively expand ``${ROOT_DIR}``, ``${DATA_ROOT}``, ``${MODELS_ROOT}``, ``${CACHE_ROOT}``."""
    resolved = resolve_paths(overrides=overrides, config_path=config_path)
    replacements = {
        "${ROOT_DIR}": str(resolved["root_dir"]),
        "${DATA_ROOT}": str(resolved["data_root"]),
        "${MODELS_ROOT}": str(resolved["models_root"]),
        "${CACHE_ROOT}": str(resolved["cache_root"]),
    }

    def _walk(val: Any) -> Any:
        if isinstance(val, str):
            if "${" not in val:
                return val
            out = val
            for token, target in replacements.items():
                if token in out:
                    out = out.replace(token, target)
            return out
        if isinstance(val, dict):
            return {k: _walk(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_walk(item) for item in val]
        if isinstance(val, tuple):
            return tuple(_walk(item) for item in val)
        return val

    return _walk(obj)


def _is_under_shared_root_home(path_str: str) -> bool:
    """Return True if ``path_str`` points inside ``/root`` (shared container home)."""
    try:
        p = Path(path_str).expanduser().resolve()
        return p == Path("/root") or Path("/root") in p.parents
    except Exception:
        return path_str.rstrip("/") == "/root" or path_str.startswith("/root/")


def configure_isolated_cache_env(
    cache_root: Optional[Path] = None,
    *,
    force: bool = False,
    create_dirs: bool = False,
) -> Dict[str, str]:
    """Isolate HuggingFace and XDG caches under ``cache_root`` so shared ``/root`` is never touched."""
    base = Path(cache_root) if cache_root is not None else get_cache_root()
    hf_home = base / "huggingface"
    targets: Dict[str, Path] = {
        "HF_HOME": hf_home,
        "HF_HUB_CACHE": hf_home / "hub",
        "HUGGINGFACE_HUB_CACHE": hf_home / "hub",
        "HF_DATASETS_CACHE": base / "hf_datasets",
        "HF_MODULES_CACHE": hf_home / "modules",
        "HF_XET_CACHE": hf_home / "xet",
        "XDG_CACHE_HOME": base / "xdg",
    }
    effective: Dict[str, str] = {}
    for key, default_path in targets.items():
        cur = os.environ.get(key)
        if force or not cur or _is_under_shared_root_home(cur):
            os.environ[key] = str(default_path)
        effective[key] = os.environ[key]
        if create_dirs:
            Path(effective[key]).mkdir(parents=True, exist_ok=True)
    return effective


if __name__ == "__main__":
    paths = resolve_paths()
    if len(sys.argv) == 2 and sys.argv[1] in paths:
        print(paths[sys.argv[1]])
    else:
        for k, v in paths.items():
            print(f"{k.upper()}={v}")
