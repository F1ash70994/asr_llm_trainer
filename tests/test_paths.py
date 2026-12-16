"""Unit tests for centralized root-path configuration and YAML placeholder expansion."""

from __future__ import annotations

from pathlib import Path

from src.core.config import load_config
from src.core.paths import (
    configure_isolated_cache_env,
    expand_path_placeholders,
    resolve_paths,
)


def test_resolve_paths_default_and_precedence(monkeypatch, tmp_path: Path) -> None:
    for var in ("ASR_LLM_ROOT_DIR", "ASR_LLM_DATA_ROOT", "ASR_LLM_MODELS_ROOT", "ASR_LLM_CACHE_ROOT"):
        monkeypatch.delenv(var, raising=False)

    # 1. Default reads configs/paths.yaml -> /mnt/yanshuchang/lizhou
    p = resolve_paths()
    assert p["root_dir"] == Path("/mnt/yanshuchang/lizhou")
    assert p["data_root"] == Path("/mnt/yanshuchang/lizhou/data")
    assert p["models_root"] == Path("/mnt/yanshuchang/lizhou/models")
    assert p["cache_root"] == Path("/mnt/yanshuchang/lizhou/cache")

    # 2. Custom paths.yaml overrides default
    custom_yaml = tmp_path / "paths.yaml"
    custom_yaml.write_text('root_dir: "/mnt/disk2/alice"\nmodels_root: "/shared/models"\n', encoding="utf-8")
    p_yaml = resolve_paths(config_path=custom_yaml)
    assert p_yaml["root_dir"] == Path("/mnt/disk2/alice")
    assert p_yaml["data_root"] == Path("/mnt/disk2/alice/data")
    assert p_yaml["models_root"] == Path("/shared/models")
    assert p_yaml["cache_root"] == Path("/mnt/disk2/alice/cache")

    # 3. Environment variable overrides paths.yaml
    monkeypatch.setenv("ASR_LLM_ROOT_DIR", "/mnt/env_root")
    p_env = resolve_paths(config_path=custom_yaml)
    assert p_env["root_dir"] == Path("/mnt/env_root")
    assert p_env["data_root"] == Path("/mnt/env_root/data")
    assert p_env["models_root"] == Path("/shared/models")

    # 4. Explicit override beats environment variable
    p_ov = resolve_paths(
        overrides={"root_dir": "/mnt/cli_root", "models_root": "/mnt/cli_models"},
        config_path=custom_yaml,
    )
    assert p_ov["root_dir"] == Path("/mnt/cli_root")
    assert p_ov["data_root"] == Path("/mnt/cli_root/data")
    assert p_ov["models_root"] == Path("/mnt/cli_models")


def test_load_config_expands_data_root_placeholders(monkeypatch) -> None:
    for var in ("ASR_LLM_ROOT_DIR", "ASR_LLM_DATA_ROOT", "ASR_LLM_MODELS_ROOT", "ASR_LLM_CACHE_ROOT"):
        monkeypatch.delenv(var, raising=False)

    # Default resolution on Stage 2 pilot config
    cfg = load_config(data_cfg="configs/data/ts_stage2_pilot.yaml", validate=False)
    dyn = cfg.data.train.datasets[1]
    assert dyn.noise_dir == [
        "/mnt/yanshuchang/lizhou/data/musan/musan/noise",
        "/mnt/yanshuchang/lizhou/data/musan/musan/music",
    ]
    assert dyn.sources[0].manifest_path == "/mnt/yanshuchang/lizhou/data/MagicData/manifests/train_punc.jsonl"
    assert dyn.sources[3].manifest_path == "/mnt/yanshuchang/lizhou/data/librispeech_pc/manifests/train_clean_100.jsonl"
    assert dyn.sources[4].manifest_path == "/mnt/yanshuchang/lizhou/data/librispeech_pc/manifests/train_clean_360.jsonl"

    # CLI override paths.root_dir re-roots every placeholder in the YAML
    cfg_override = load_config(
        data_cfg="configs/data/ts_stage1_pilot.yaml",
        overrides=["paths.root_dir=/mnt/other_disk/user_b"],
        validate=False,
    )
    assert cfg_override.data.train.datasets[0].manifest_path == "/mnt/other_disk/user_b/data/MagicData/manifests/train_punc.jsonl"
    assert cfg_override.data.val.manifest_path == "/mnt/other_disk/user_b/data/AISHELL-1_full/manifests/dev_punc.jsonl"

    # Unknown placeholders remain untouched
    sample = {"keep": "${UNKNOWN_VAR}/foo", "expand": "${MODELS_ROOT}/Qwen3-8B"}
    out = expand_path_placeholders(sample, overrides={"root_dir": "/mnt/x"})
    assert out["keep"] == "${UNKNOWN_VAR}/foo"
    assert out["expand"] == "/mnt/x/models/Qwen3-8B"


def test_configure_isolated_cache_env_avoids_shared_root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HOME", "/root/.cache/huggingface")
    monkeypatch.setenv("HF_DATASETS_CACHE", "/mnt/custom/hf_ds")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    eff = configure_isolated_cache_env(tmp_path / "cache", force=False, create_dirs=False)
    # /root/* and unset are redirected; custom non-/root is preserved unless force=True
    assert eff["HF_HOME"] == str(tmp_path / "cache" / "huggingface")
    assert eff["HF_DATASETS_CACHE"] == "/mnt/custom/hf_ds"
    assert eff["XDG_CACHE_HOME"] == str(tmp_path / "cache" / "xdg")

    eff_force = configure_isolated_cache_env(tmp_path / "cache2", force=True, create_dirs=False)
    assert eff_force["HF_DATASETS_CACHE"] == str(tmp_path / "cache2" / "hf_datasets")
