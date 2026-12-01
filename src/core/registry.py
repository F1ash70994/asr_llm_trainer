"""Global component registry for hot-swappable Audio-LLM modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

T = TypeVar("T")


class Registry:
    """Named component registry supporting decorator registration and config-driven instantiation."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: Dict[str, Type[Any]] = {}

    @property
    def name(self) -> str:
        return self._name

    def register(
        self,
        name: Optional[str] = None,
        *,
        aliases: Optional[List[str]] = None,
        force: bool = False,
    ) -> Callable[[Type[T]], Type[T]]:
        """Register a class under ``name`` (defaults to ``cls.__name__``)."""

        def decorator(cls: Type[T]) -> Type[T]:
            keys = [name or cls.__name__]
            if aliases:
                keys.extend(aliases)
            for key in keys:
                if not force and key in self._registry and self._registry[key] is not cls:
                    raise KeyError(
                        f"Component '{key}' is already registered in {self._name} registry "
                        f"as {self._registry[key].__name__}."
                    )
                self._registry[key] = cls
            return cls

        return decorator

    def get(self, name: str) -> Type[Any]:
        """Look up a registered class by name."""
        if name not in self._registry:
            available = ", ".join(sorted(self._registry.keys())) or "<empty>"
            raise KeyError(
                f"Unknown component '{name}' in {self._name} registry. "
                f"Available components: [{available}]"
            )
        return self._registry[name]

    def build(self, cfg: Mapping[str, Any] | str, **extra_kwargs: Any) -> Any:
        """Instantiate a registered component from a config dict or component name."""
        if isinstance(cfg, str):
            name = cfg
            params: Dict[str, Any] = dict(extra_kwargs)
        elif isinstance(cfg, Mapping):
            if "name" not in cfg:
                raise ValueError(
                    f"Config passed to {self._name}.build() must include a 'name' key. "
                    f"Got keys: {list(cfg.keys())}"
                )
            name = str(cfg["name"])
            params = {k: v for k, v in cfg.items() if k != "name"}
            params.update(extra_kwargs)
        else:
            raise TypeError(
                f"{self._name}.build() expects a mapping or string name, got {type(cfg).__name__}"
            )

        cls = self.get(name)
        return cls(**params)

    def list(self) -> List[str]:
        """Return sorted list of registered component names."""
        return sorted(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __len__(self) -> int:
        return len(self._registry)

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, items={self.list()})"


ENCODER_REGISTRY = Registry("encoder")
ADAPTOR_REGISTRY = Registry("adaptor")
LLM_REGISTRY = Registry("llm")
DATASET_REGISTRY = Registry("dataset")
METRIC_REGISTRY = Registry("metric")
