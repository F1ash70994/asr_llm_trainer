"""Hierarchical YAML configuration loading, merging, CLI override parsing, and validation."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

import yaml

from src.core.paths import expand_path_placeholders

logger = logging.getLogger(__name__)


class ConfigDict(dict):
    """Recursive dictionary supporting both dot-attribute and key-item access."""

    def __init__(self, data: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> None:
        super().__init__()
        if data:
            for k, v in data.items():
                self[k] = self._wrap(v)
        for k, v in kwargs.items():
            self[k] = self._wrap(v)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, ConfigDict):
            return value
        if isinstance(value, Mapping):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"ConfigDict has no attribute '{key}'") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)

    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError as exc:
            raise AttributeError(f"ConfigDict has no attribute '{key}'") from exc

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, self._wrap(value))

    def to_dict(self) -> Dict[str, Any]:
        """Convert recursively to plain Python dicts/lists for clean serialization."""

        def _unwrap(obj: Any) -> Any:
            if isinstance(obj, Mapping):
                return {k: _unwrap(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_unwrap(item) for item in obj]
            return obj

        return _unwrap(self)

    def clone(self) -> "ConfigDict":
        return ConfigDict(copy.deepcopy(self.to_dict()))

    def save_yaml(self, path: Union[str, Path]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.to_dict(),
                f,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
            )


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` onto a deep copy of ``base``."""
    result: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML file and return a dict (empty dict for empty YAML files)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {file_path} must contain a YAML mapping, got {type(data)}")
    return data


def _set_nested(target: Dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid empty override key: '{dotted_key}'")
    cursor = target
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def parse_cli_overrides(overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Parse CLI dot-notation overrides such as ``['freeze.encoder=false', 'train.lr_adaptor=1e-4']``."""
    parsed: Dict[str, Any] = {}
    if not overrides:
        return parsed
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format 'key.subkey=value'.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        # Use YAML safe_load so bools, ints, floats, nulls, lists are typed automatically.
        val = yaml.safe_load(raw_val)
        _set_nested(parsed, key, val)
    return parsed


def load_config(
    *,
    base_cfg: Optional[Union[str, Path]] = None,
    model_cfg: Optional[Union[str, Path]] = None,
    data_cfg: Optional[Union[str, Path]] = None,
    train_cfg: Optional[Union[str, Path]] = None,
    parallel_cfg: Optional[Union[str, Path]] = None,
    extra_cfgs: Optional[List[Union[str, Path]]] = None,
    overrides: Optional[Iterable[str]] = None,
    validate: bool = True,
) -> ConfigDict:
    """Load and merge layered YAML configs in deterministic precedence order.

    Precedence (lowest -> highest):
        base_cfg -> model_cfg -> data_cfg -> train_cfg -> parallel_cfg -> extra_cfgs -> CLI overrides
    """
    merged: Dict[str, Any] = {}

    cfg_chain: List[Optional[Union[str, Path]]] = [
        base_cfg,
        model_cfg,
        data_cfg,
        train_cfg,
        parallel_cfg,
    ]
    if extra_cfgs:
        cfg_chain.extend(extra_cfgs)

    for cfg_path in cfg_chain:
        if cfg_path is not None:
            merged = deep_merge(merged, load_yaml(cfg_path))

    cli_dict = parse_cli_overrides(overrides)
    if cli_dict:
        merged = deep_merge(merged, cli_dict)

    paths_override = merged.get("paths") if isinstance(merged.get("paths"), Mapping) else None
    merged = expand_path_placeholders(merged, overrides=paths_override)

    config = ConfigDict(merged)
    if validate:
        validate_config(config)
    return config


def validate_config(cfg: ConfigDict) -> None:
    """Validate structural integrity and cross-module invariants of a merged config."""
    # Validate model dimensions when model section is present
    model = cfg.get("model")
    if isinstance(model, Mapping):
        encoder = model.get("encoder")
        adaptor = model.get("adaptor")
        if isinstance(encoder, Mapping) and isinstance(adaptor, Mapping):
            enc_out = encoder.get("output_dim")
            adp_in = adaptor.get("in_dim")
            if enc_out is not None and adp_in is not None and int(enc_out) != int(adp_in):
                raise ValueError(
                    f"Dimension mismatch: model.encoder.output_dim ({enc_out}) != "
                    f"model.adaptor.in_dim ({adp_in})."
                )

    # Validate freeze policy consistency
    freeze = cfg.get("freeze")
    if isinstance(freeze, Mapping):
        freeze_encoder = bool(freeze.get("encoder", False))
        unfreeze_last_n = int(freeze.get("encoder_unfreeze_last_n", 0))
        if unfreeze_last_n < 0:
            raise ValueError(
                f"freeze.encoder_unfreeze_last_n must be >= 0, got {unfreeze_last_n}"
            )
        if not freeze_encoder and unfreeze_last_n > 0:
            logger.warning(
                "freeze.encoder is False while encoder_unfreeze_last_n=%d; "
                "all encoder parameters will remain trainable.",
                unfreeze_last_n,
            )

        freeze_llm = bool(freeze.get("llm", True))
        freeze_llm_lora = bool(freeze.get("llm_lora", True))
        if not freeze_llm and not freeze_llm_lora:
            logger.warning(
                "Both freeze.llm=False and freeze.llm_lora=False are set. "
                "PEFT LoRA injection will freeze base LLM weights and train LoRA adapters only."
            )

    # Validate parallel backend
    parallel = cfg.get("parallel")
    if isinstance(parallel, Mapping):
        backend = str(parallel.get("backend", "ddp")).lower()
        valid_backends = {"none", "single", "ddp", "deepspeed", "fsdp"}
        if backend not in valid_backends:
            raise ValueError(
                f"Unsupported parallel.backend='{backend}'. Must be one of {sorted(valid_backends)}."
            )

    # Validate training hyperparameters if present
    train = cfg.get("train")
    if isinstance(train, Mapping):
        grad_accum = int(train.get("grad_accum_steps", 1))
        if grad_accum < 1:
            raise ValueError(f"train.grad_accum_steps must be >= 1, got {grad_accum}")
        precision = str(train.get("precision", "bf16")).lower()
        if precision not in {"bf16", "fp16", "fp32"}:
            raise ValueError(f"Unsupported train.precision='{precision}'. Use bf16, fp16, or fp32.")

    # Validate evaluation text normalizer if present
    evaluation = cfg.get("evaluation")
    if isinstance(evaluation, Mapping) and evaluation.get("text_normalizer") is not None:
        from src.core.metrics import resolve_text_normalizer_name

        resolve_text_normalizer_name(
            str(evaluation["text_normalizer"]),
            metric_name=str(evaluation.get("metric", "wer")),
        )
