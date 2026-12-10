"""Incremental checkpoint saving (trainable weights only) and hot-reload / resume manager."""

from __future__ import annotations

import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import numpy as np
import torch

from src.core.config import ConfigDict
from src.core.dist_utils import barrier, is_main_process
from src.core.utils import resolve_torch_dtype
from src.models.audio_llm import AudioLLM

logger = logging.getLogger(__name__)


def _to_plain_json_types(obj: Any) -> Any:
    """Recursively convert OmegaConf (ListConfig/DictConfig) & Path objects into plain Python types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    type_name = type(obj).__name__
    if type_name == "DictConfig" or isinstance(obj, Mapping):
        return {str(k): _to_plain_json_types(v) for k, v in obj.items()}
    if type_name == "ListConfig" or isinstance(obj, (list, tuple)):
        return [_to_plain_json_types(v) for v in obj]
    if isinstance(obj, set):
        return {_to_plain_json_types(v) for v in obj}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _sanitize_peft_configs(peft_model: Any) -> None:
    """Normalize OmegaConf objects (from NeMo SALM) inside ``peft_config`` so ``json.dumps`` succeeds."""
    peft_configs = getattr(peft_model, "peft_config", None)
    if not isinstance(peft_configs, Mapping):
        return
    for adapter_cfg in peft_configs.values():
        if not hasattr(adapter_cfg, "__dict__"):
            continue
        for attr, val in list(vars(adapter_cfg).items()):
            type_name = type(val).__name__
            if type_name in {"ListConfig", "DictConfig"} or isinstance(val, (list, tuple, dict, set, Path)):
                try:
                    setattr(adapter_cfg, attr, _to_plain_json_types(val))
                except Exception:
                    pass


def _cast_state_dict(
    state: Dict[str, torch.Tensor],
    save_dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        t = v.detach().cpu()
        if save_dtype is not None and t.is_floating_point():
            t = t.to(dtype=save_dtype)
        out[k] = t.contiguous()
    return out


def _save_tensor_dict(
    state: Dict[str, torch.Tensor],
    path: Path,
    *,
    save_dtype: Optional[torch.dtype] = None,
) -> None:
    cpu_state = _cast_state_dict(state, save_dtype=save_dtype)
    try:
        from safetensors.torch import save_file

        save_file(cpu_state, str(path))
    except ImportError:
        torch.save(cpu_state, str(path.with_suffix(".pt")))


def _cast_saved_lora_weights(lora_dir: Path, save_dtype: torch.dtype) -> None:
    """Cast PEFT-saved LoRA weights on disk to ``save_dtype`` without mutating live FP32 master weights."""
    st_path = lora_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file, save_file

        state = load_file(str(st_path), device="cpu")
        save_file(_cast_state_dict(state, save_dtype=save_dtype), str(st_path))
        return
    bin_path = lora_dir / "adapter_model.bin"
    if bin_path.is_file():
        state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        torch.save(_cast_state_dict(state, save_dtype=save_dtype), str(bin_path))


def _load_tensor_dict(path: Path) -> Dict[str, torch.Tensor]:
    if path.is_file():
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(path), device="cpu")
        return torch.load(str(path), map_location="cpu", weights_only=True)
    pt_fallback = path.with_suffix(".pt")
    if pt_fallback.is_file():
        return torch.load(str(pt_fallback), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"Weight file not found: {path}")


def _extract_trainable_state_dict(
    module: torch.nn.Module,
    full_state: Optional[Dict[str, torch.Tensor]] = None,
    prefix: str = "",
) -> Dict[str, torch.Tensor]:
    """Filter state_dict down to parameters with ``requires_grad=True`` (plus buffers if any param trainable)."""
    trainable_keys = {name for name, p in module.named_parameters() if p.requires_grad}
    if not trainable_keys:
        return {}

    if full_state is not None:
        extracted: Dict[str, torch.Tensor] = {}
        for k, v in full_state.items():
            if prefix and not k.startswith(prefix):
                continue
            local_key = k[len(prefix) :] if prefix else k
            if local_key in trainable_keys or local_key in dict(module.named_buffers()):
                extracted[local_key] = v
        return extracted

    mod_state = module.state_dict()
    buffer_keys = set(dict(module.named_buffers()).keys())
    return {
        k: v
        for k, v in mod_state.items()
        if k in trainable_keys or k in buffer_keys
    }


def load_incremental_weights(
    model: AudioLLM,
    ckpt_dir: Union[str, Path],
    *,
    strict: bool = False,
) -> Dict[str, int]:
    """Hot-load incremental checkpoint weights (adaptor, LoRA, unfrozen encoder/LLM) into ``AudioLLM``."""
    ckpt_path = Path(ckpt_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    loaded_counts: Dict[str, int] = {}

    # 1. Adaptor weights
    adaptor_file = ckpt_path / "adaptor.safetensors"
    if adaptor_file.is_file() or adaptor_file.with_suffix(".pt").is_file():
        state = _load_tensor_dict(adaptor_file)
        missing, unexpected = model.adaptor.load_state_dict(state, strict=strict)
        loaded_counts["adaptor"] = len(state)
        logger.info(
            "Loaded adaptor weights (%d tensors, missing=%d, unexpected=%d) from %s",
            len(state),
            len(missing),
            len(unexpected),
            ckpt_path,
        )

    # 2. LLM LoRA adapter
    lora_dir = ckpt_path / "lora_adapter"
    if lora_dir.is_dir():
        if hasattr(model.llm, "load_lora_weights"):
            model.llm.load_lora_weights(str(lora_dir))
            loaded_counts["lora_adapter"] = 1
        else:
            logger.warning("Found lora_adapter/ in %s, but LLM does not implement load_lora_weights.", ckpt_path)

    # 3. Unfrozen LLM weights (non-LoRA full/partial FT)
    llm_file = ckpt_path / "llm_trainable.safetensors"
    if llm_file.is_file() or llm_file.with_suffix(".pt").is_file():
        state = _load_tensor_dict(llm_file)
        missing, unexpected = model.llm.load_state_dict(state, strict=False)
        loaded_counts["llm_trainable"] = len(state)
        logger.info(
            "Loaded llm_trainable weights (%d tensors, unexpected=%d) from %s",
            len(state),
            len(unexpected),
            ckpt_path,
        )

    # 4. Unfrozen Encoder weights (full or partial last-N blocks)
    enc_file = ckpt_path / "encoder_trainable.safetensors"
    if enc_file.is_file() or enc_file.with_suffix(".pt").is_file():
        state = _load_tensor_dict(enc_file)
        missing, unexpected = model.encoder.load_state_dict(state, strict=False)
        loaded_counts["encoder_trainable"] = len(state)
        logger.info(
            "Loaded encoder_trainable weights (%d tensors, unexpected=%d) from %s",
            len(state),
            len(unexpected),
            ckpt_path,
        )

    if not loaded_counts:
        logger.warning("No incremental weight files found inside checkpoint directory: %s", ckpt_path)
    return loaded_counts


class CheckpointManager:
    """Manages incremental weight persistence, best-model tracking, rotation, and crash resume."""

    def __init__(
        self,
        output_dir: Union[str, Path],
        *,
        save_total_limit: int = 3,
        save_optimizer_state: bool = True,
        save_dtype: Optional[Union[str, torch.dtype]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.save_total_limit = max(0, int(save_total_limit))
        self.save_optimizer_state = bool(save_optimizer_state)
        self.save_dtype: Optional[torch.dtype] = (
            resolve_torch_dtype(save_dtype) if save_dtype not in (None, "", "auto") else None
        )
        self._saved_step_dirs: List[Path] = []

        if is_main_process():
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def _gather_full_state_if_fsdp(self, parallel_engine: Any) -> Optional[Dict[str, torch.Tensor]]:
        if not parallel_engine.is_fsdp:
            return None
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            FullyShardedDataParallel as FSDP,
            StateDictType,
        )

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(parallel_engine.model, StateDictType.FULL_STATE_DICT, cfg):
            return parallel_engine.model.state_dict()

    def save(
        self,
        parallel_engine: Any,
        *,
        cfg: Optional[Mapping[str, Any]] = None,
        global_step: int,
        epoch: int,
        batches_in_epoch: Optional[int] = None,
        best_val_loss: Optional[float] = None,
        tag: Optional[str] = None,
        is_best: bool = False,
    ) -> Path:
        """Persist incremental trainable weights (+ optional optimizer state) to disk."""
        dir_name = tag or f"step_{global_step:07d}"
        ckpt_dir = self.output_dir / dir_name

        # FSDP requires all ranks to participate in collective state_dict gathering
        full_state = self._gather_full_state_if_fsdp(parallel_engine)
        raw_model: AudioLLM = parallel_engine.raw_model

        if is_main_process():
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            saved_components: List[str] = []

            # 1. Adaptor
            adaptor_state = _extract_trainable_state_dict(
                raw_model.adaptor, full_state=full_state, prefix="adaptor."
            )
            if adaptor_state:
                _save_tensor_dict(
                    adaptor_state, ckpt_dir / "adaptor.safetensors", save_dtype=self.save_dtype
                )
                saved_components.append("adaptor")

            # 2. LLM (LoRA adapter vs non-LoRA trainable weights)
            if raw_model.llm.is_lora_enabled:
                lora_dir = ckpt_dir / "lora_adapter"
                _sanitize_peft_configs(raw_model.llm.model)
                try:
                    raw_model.llm.model.save_pretrained(
                        str(lora_dir),
                        save_embedding_layers=False,
                    )
                except TypeError:
                    raw_model.llm.model.save_pretrained(str(lora_dir))
                if self.save_dtype is not None:
                    _cast_saved_lora_weights(lora_dir, self.save_dtype)
                saved_components.append("lora_adapter")
            else:
                llm_state = _extract_trainable_state_dict(
                    raw_model.llm, full_state=full_state, prefix="llm."
                )
                if llm_state:
                    _save_tensor_dict(
                        llm_state, ckpt_dir / "llm_trainable.safetensors", save_dtype=self.save_dtype
                    )
                    saved_components.append("llm_trainable")

            # 3. Encoder trainable subset (empty when encoder is frozen)
            enc_state = _extract_trainable_state_dict(
                raw_model.encoder, full_state=full_state, prefix="encoder."
            )
            if enc_state:
                _save_tensor_dict(
                    enc_state, ckpt_dir / "encoder_trainable.safetensors", save_dtype=self.save_dtype
                )
                saved_components.append("encoder_trainable")

            # 3b. Carry forward frozen incremental weights from init_from_checkpoint
            # (e.g. Stage 1 unfroze encoder, Stage 2 froze encoder -> checkpoint must stay self-contained!)
            init_from = (cfg or {}).get("train", {}).get("init_from_checkpoint") if isinstance(cfg, Mapping) else None
            if init_from:
                init_dir = Path(str(init_from))
                if init_dir.is_dir():
                    for comp_name, fname in (
                        ("adaptor", "adaptor.safetensors"),
                        ("encoder_trainable", "encoder_trainable.safetensors"),
                        ("llm_trainable", "llm_trainable.safetensors"),
                    ):
                        if comp_name in saved_components:
                            continue
                        for cand_name in (fname, fname.replace(".safetensors", ".pt")):
                            src_file = init_dir / cand_name
                            if src_file.is_file():
                                shutil.copy2(src_file, ckpt_dir / cand_name)
                                saved_components.append(f"{comp_name}(inherited)")
                                break

            # 4. Resolved config + metadata
            if cfg is not None:
                ConfigDict(cfg).save_yaml(ckpt_dir / "config.yaml")

            metadata = {
                "global_step": int(global_step),
                "epoch": int(epoch),
                "batches_in_epoch": int(batches_in_epoch) if batches_in_epoch is not None else None,
                "best_val_loss": best_val_loss,
                "saved_components": saved_components,
                "freeze_cfg": raw_model.freeze_cfg,
                "param_summary": raw_model.get_trainable_param_summary(),
            }
            with (ckpt_dir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            # 5. Optional trainer state for seamless resume (non-DeepSpeed)
            if self.save_optimizer_state and not parallel_engine.is_deepspeed and not parallel_engine.is_fsdp:
                trainer_state = {
                    "global_step": int(global_step),
                    "epoch": int(epoch),
                    "batches_in_epoch": int(batches_in_epoch) if batches_in_epoch is not None else None,
                    "best_val_loss": best_val_loss,
                    "optimizer": parallel_engine.optimizer.state_dict(),
                    "scheduler": parallel_engine.scheduler.state_dict(),
                    "scaler": parallel_engine.scaler.state_dict() if parallel_engine.scaler else None,
                    "rng_python": random.getstate(),
                    "rng_numpy": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                }
                if torch.cuda.is_available():
                    # Capture current rank's GPU RNG only; get_rng_state_all() touches peer GPUs
                    # and can deadlock with NCCL barrier() on other DDP ranks.
                    trainer_state["rng_cuda"] = torch.cuda.get_rng_state()
                torch.save(trainer_state, ckpt_dir / "trainer_state.pt")

            # Maintain `best/` snapshot without affecting rotation
            if is_best:
                best_dir = self.output_dir / "best"
                if best_dir.exists():
                    shutil.rmtree(best_dir)
                shutil.copytree(ckpt_dir, best_dir)
                logger.info("Updated best checkpoint at %s (step=%d)", best_dir, global_step)

            # Rotate old periodic checkpoints
            if tag is None:
                self._saved_step_dirs.append(ckpt_dir)
                if self.save_total_limit > 0 and len(self._saved_step_dirs) > self.save_total_limit:
                    stale = self._saved_step_dirs.pop(0)
                    if stale.exists() and stale != ckpt_dir:
                        shutil.rmtree(stale)
                        logger.info("Removed stale checkpoint: %s", stale)

            total_mb = sum(
                p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file()
            ) / (1024.0 * 1024.0)
            logger.info(
                "Saved incremental checkpoint %s (components=%s, size=%.2f MB).",
                ckpt_dir,
                saved_components,
                total_mb,
            )

        # DeepSpeed saves its sharded ZeRO state across all ranks
        if self.save_optimizer_state and parallel_engine.is_deepspeed:
            parallel_engine.ds_engine.save_checkpoint(str(ckpt_dir / "deepspeed_state"), tag=dir_name)

        barrier()
        return ckpt_dir

    @staticmethod
    def load_trainer_state(
        ckpt_dir: Union[str, Path],
        parallel_engine: Any,
    ) -> Dict[str, Any]:
        """Restore optimizer, scheduler, scaler, RNG state, and step counters for resuming."""
        ckpt_path = Path(ckpt_dir)
        state_file = ckpt_path / "trainer_state.pt"
        if parallel_engine.is_deepspeed:
            ds_dir = ckpt_path / "deepspeed_state"
            if ds_dir.is_dir():
                parallel_engine.ds_engine.load_checkpoint(str(ds_dir))
            meta_path = ckpt_path / "metadata.json"
            return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        if not state_file.is_file():
            logger.warning("trainer_state.pt not found in %s; resuming weights only.", ckpt_path)
            meta_path = ckpt_path / "metadata.json"
            return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        state = torch.load(str(state_file), map_location="cpu", weights_only=False)
        parallel_engine.optimizer.load_state_dict(state["optimizer"])
        parallel_engine.scheduler.load_state_dict(state["scheduler"])
        if parallel_engine.scaler is not None and state.get("scaler") is not None:
            parallel_engine.scaler.load_state_dict(state["scaler"])

        if "rng_python" in state:
            random.setstate(state["rng_python"])
        if "rng_numpy" in state:
            np.random.set_state(state["rng_numpy"])
        if "rng_torch" in state:
            torch.set_rng_state(state["rng_torch"])
        if torch.cuda.is_available() and "rng_cuda" in state:
            try:
                rng_cuda = state["rng_cuda"]
                if isinstance(rng_cuda, (list, tuple)):
                    local_idx = torch.cuda.current_device()
                    torch.cuda.set_rng_state(rng_cuda[local_idx] if local_idx < len(rng_cuda) else rng_cuda[0])
                else:
                    torch.cuda.set_rng_state(rng_cuda)
            except Exception:
                pass

        logger.info(
            "Restored trainer state from %s (global_step=%d, epoch=%d).",
            ckpt_path,
            int(state.get("global_step", 0)),
            int(state.get("epoch", 0)),
        )
        return {
            "global_step": int(state.get("global_step", 0)),
            "epoch": int(state.get("epoch", 0)),
            "batches_in_epoch": state.get("batches_in_epoch"),
            "best_val_loss": state.get("best_val_loss"),
        }
