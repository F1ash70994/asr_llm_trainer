"""Core infrastructure layer: registry, configuration, distributed utils, logging, and metrics."""

from src.core.config import ConfigDict, load_config, parse_cli_overrides, validate_config
from src.core.constants import AUDIO_TOKEN_INDEX, IGNORE_INDEX
from src.core.dist_utils import (
    all_gather_object,
    all_reduce_scalar,
    all_reduce_tensor,
    barrier,
    cleanup_distributed,
    configure_cuda_backend,
    get_device,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed,
    is_dist_initialized,
    is_main_process,
    main_process_first,
    set_seed,
)
from src.core.logger import MetricTracker, TensorBoardLogger, setup_logging
from src.core.registry import (
    ADAPTOR_REGISTRY,
    DATASET_REGISTRY,
    ENCODER_REGISTRY,
    LLM_REGISTRY,
    METRIC_REGISTRY,
    Registry,
)

__all__ = [
    "ADAPTOR_REGISTRY",
    "ConfigDict",
    "DATASET_REGISTRY",
    "ENCODER_REGISTRY",
    "LLM_REGISTRY",
    "METRIC_REGISTRY",
    "MetricTracker",
    "Registry",
    "TensorBoardLogger",
    "all_gather_object",
    "all_reduce_scalar",
    "all_reduce_tensor",
    "barrier",
    "cleanup_distributed",
    "configure_cuda_backend",
    "get_device",
    "get_local_rank",
    "get_rank",
    "get_world_size",
    "init_distributed",
    "is_dist_initialized",
    "is_main_process",
    "load_config",
    "main_process_first",
    "parse_cli_overrides",
    "set_seed",
    "setup_logging",
    "validate_config",
]
