#!/usr/bin/env python3
"""Batch Chinese punctuation restoration for JSONL ASR manifests (train.jsonl -> train_punc.jsonl).

Supports two backends:
  1. ``funasr`` (default, recommended): Alibaba FunASR ``ct-punc`` model (blazing fast on GPU,
     strictly inserts punctuation without altering characters).
  2. ``qwen`` (fully offline fallback): Local Qwen3 Instruct model (e.g. Qwen3-1.7B) with a
     strict character-preservation check (if any non-punctuation character changes, safely falls
     back to original text + "。").

Example (single GPU with FunASR ct-punc):
    CUDA_VISIBLE_DEVICES=2 python scripts/add_zh_punctuation.py \
      --inputs \
        /mnt/yanshuchang/lizhou/data/AISHELL-1_full/manifests/dev.jsonl \
        /mnt/yanshuchang/lizhou/data/AISHELL-1_full/manifests/train.jsonl \
        /mnt/yanshuchang/lizhou/data/MagicData/manifests/train.jsonl \
      --backend funasr --device cuda:0 --batch_size 128

Example (fully offline with local Qwen3-1.7B on GPU 2):
    CUDA_VISIBLE_DEVICES=2 python scripts/add_zh_punctuation.py \
      --inputs /mnt/yanshuchang/lizhou/data/AISHELL-1_full/manifests/dev.jsonl \
      --backend qwen --model_path /mnt/yanshuchang/lizhou/models/Qwen3_1_7B \
      --device cuda:0 --batch_size 128
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_ZH_PUNC_RE = re.compile(r"[，。？！、；：,.?!;:\s\"'“”‘’（）()《》<>—…\-]+")
_HAS_PUNC_RE = re.compile(r"[，。？！、；：,.?!;:]")


def _strip_punc_and_space(text: str) -> str:
    return _ZH_PUNC_RE.sub("", text).lower()


def _default_output_path(input_path: Path) -> Path:
    stem = input_path.stem
    if stem.endswith("_punc"):
        return input_path.with_name(f"{stem}.jsonl")
    return input_path.with_name(f"{stem}_punc{input_path.suffix}")


class _FunASRPuncBackend:
    """Alibaba FunASR ct-punc punctuation restoration backend."""

    def __init__(self, model_name: str = "ct-punc", device: str = "cuda:0") -> None:
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ImportError(
                "FunASR backend requires `funasr` (`pip install -U funasr modelscope`). "
                "Alternatively pass `--backend qwen --model_path <local_qwen_dir>` for offline mode."
            ) from exc

        logger.info("Loading FunASR punctuation model '%s' on %s ...", model_name, device)
        hub = "hf" if (Path(model_name).is_dir() or model_name.startswith("funasr/")) else "ms"
        self.model = AutoModel(model=model_name, hub=hub, device=device, disable_update=True)

    def punctuate_batch(self, texts: Sequence[str]) -> List[str]:
        outputs: List[str] = []
        # FunASR ct-punc defaults to batch_size=1 unless explicitly passed to generate().
        for extra_kwargs in ({"batch_size": len(texts)}, {}):
            try:
                res = self.model.generate(input=list(texts), disable_pbar=True, **extra_kwargs)
                if isinstance(res, list) and len(res) == len(texts):
                    for raw, item in zip(texts, res):
                        cand = str(item.get("text", "") if isinstance(item, dict) else item).strip()
                        outputs.append(cand if cand else raw)
                    return outputs
            except Exception:
                continue

        for raw in texts:
            if not raw.strip():
                outputs.append(raw)
                continue
            res = self.model.generate(input=raw, disable_pbar=True)
            if isinstance(res, list) and res:
                cand = str(res[0].get("text", "") if isinstance(res[0], dict) else res[0]).strip()
            else:
                cand = raw
            outputs.append(cand if cand else raw)
        return outputs


class _QwenPuncBackend:
    """Offline local Qwen3 punctuation restorer with strict character-preservation guard."""

    _SYS_PROMPT = (
        "你是中文语音转写标点恢复助手。请只为输入的中文语音转写文本添加恰当的中文标点符号"
        "（，。？！、），严禁增删、修改或翻译任何原有文字，直接输出结果文本，不要解释。"
    )

    def __init__(self, model_path: str, device: str = "cuda:0") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading local Qwen punctuation model from %s on %s ...", model_path, device)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        self._torch = torch
        self.fallback_count = 0

    def _build_prompt(self, text: str) -> str:
        messages = [
            {"role": "system", "content": self._SYS_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def punctuate_batch(self, texts: Sequence[str]) -> List[str]:
        prompts = [self._build_prompt(t) for t in texts]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        max_in_len = int(enc["input_ids"].shape[1])
        max_new = max(32, min(256, max(len(t) for t in texts) + 32))
        with self._torch.inference_mode():
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = gen[:, max_in_len:]
        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        results: List[str] = []
        for raw, cand in zip(texts, decoded):
            cand = cand.strip().splitlines()[0].strip() if cand.strip() else ""
            if cand and _strip_punc_and_space(cand) == _strip_punc_and_space(raw):
                results.append(cand)
            else:
                self.fallback_count += 1
                results.append(raw if _HAS_PUNC_RE.search(raw) else (raw.rstrip() + "。"))
        return results


def _build_backend(backend_name: str, model_path: Optional[str], device: str) -> Any:
    if backend_name == "funasr":
        return _FunASRPuncBackend(model_name=model_path or "ct-punc", device=device)
    if not model_path:
        raise ValueError("--backend qwen requires --model_path pointing to a local Qwen model directory.")
    return _QwenPuncBackend(model_path=model_path, device=device)


def _process_records_to_file(
    records: Sequence[Dict[str, Any]],
    output_path: Path,
    backend: Any,
    *,
    label: str,
    text_field: str = "text",
    batch_size: int = 128,
    mode: str = "w",
    offset: int = 0,
    grand_total: Optional[int] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    processed = 0
    total_here = len(records)
    denom = grand_total if grand_total is not None else total_here

    with output_path.open(mode, encoding="utf-8") as out_f:
        for start in range(0, total_here, batch_size):
            chunk = records[start : start + batch_size]
            raw_texts = [str(r.get(text_field, "")).strip() for r in chunk]

            to_run_idx: List[int] = []
            to_run_texts: List[str] = []
            final_texts = list(raw_texts)
            for idx, txt in enumerate(raw_texts):
                if txt and not _HAS_PUNC_RE.search(txt):
                    to_run_idx.append(idx)
                    to_run_texts.append(txt)

            if to_run_texts:
                punc_outs = backend.punctuate_batch(to_run_texts)
                for idx, ptxt in zip(to_run_idx, punc_outs):
                    final_texts[idx] = ptxt

            for rec, ptxt in zip(chunk, final_texts):
                out_rec = dict(rec)
                out_rec[text_field] = ptxt
                out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            out_f.flush()

            processed += len(chunk)
            if processed % max(batch_size * 20, 2000) < batch_size or processed >= total_here:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                rate = processed / elapsed
                eta = (total_here - processed) / max(rate, 1e-6)
                logger.info(
                    "  [%s] %d / %d (%.1f%%) | %.1f utts/s | ETA %.1fs",
                    label,
                    offset + processed,
                    denom,
                    100.0 * (offset + processed) / max(denom, 1),
                    rate,
                    eta,
                )

    if hasattr(backend, "fallback_count") and backend.fallback_count > 0:
        logger.info("  [%s] Strict-preservation fallbacks: %d", label, backend.fallback_count)


def _shard_worker(
    shard_idx: int,
    device: str,
    records: List[Dict[str, Any]],
    part_path: str,
    backend_name: str,
    model_path: Optional[str],
    text_field: str,
    batch_size: int,
    input_name: str,
) -> None:
    backend = _build_backend(backend_name, model_path, device)
    _process_records_to_file(
        records,
        Path(part_path),
        backend,
        label=f"{input_name}@{device}",
        text_field=text_field,
        batch_size=batch_size,
        mode="w",
    )


def process_manifest(
    input_path: Path,
    output_path: Path,
    *,
    devices: Sequence[str],
    backend_name: str,
    model_path: Optional[str],
    shared_backend: Any = None,
    text_field: str = "text",
    batch_size: int = 128,
    overwrite: bool = False,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input manifest not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        records: List[Dict[str, Any]] = [json.loads(line) for line in f if line.strip()]

    done_count = 0
    mode = "w"
    if output_path.is_file() and not overwrite:
        with output_path.open("r", encoding="utf-8") as f:
            done_count = sum(1 for line in f if line.strip())
        if done_count >= len(records):
            logger.info("Skipping %s (already complete: %d records at %s).", input_path.name, done_count, output_path)
            return
        if done_count > 0:
            logger.info("Resuming %s from line %d / %d -> %s", input_path.name, done_count, len(records), output_path)
            mode = "a"

    remaining = records[done_count:]
    logger.info(
        "Punctuating %s (%d remaining / %d total) on %s -> %s",
        input_path,
        len(remaining),
        len(records),
        list(devices),
        output_path,
    )

    if len(devices) <= 1 or len(remaining) < len(devices):
        backend = shared_backend or _build_backend(backend_name, model_path, devices[0])
        _process_records_to_file(
            remaining,
            output_path,
            backend,
            label=input_path.name,
            text_field=text_field,
            batch_size=batch_size,
            mode=mode,
            offset=done_count,
            grand_total=len(records),
        )
        logger.info("Finished %s -> %s", input_path, output_path)
        return

    # Multi-GPU sharded parallel execution with exact-order auto-merge
    num_shards = len(devices)
    shard_size = (len(remaining) + num_shards - 1) // num_shards
    ctx = mp.get_context("spawn")
    procs: List[Any] = []
    part_paths: List[Path] = []

    for s_idx, dev in enumerate(devices):
        lo = s_idx * shard_size
        hi = min(len(remaining), lo + shard_size)
        if lo >= hi:
            continue
        part_p = output_path.with_name(f"{output_path.name}.part{s_idx}")
        part_paths.append(part_p)
        p = ctx.Process(
            target=_shard_worker,
            args=(
                s_idx,
                dev,
                remaining[lo:hi],
                str(part_p),
                backend_name,
                model_path,
                text_field,
                batch_size,
                input_path.name,
            ),
        )
        p.start()
        procs.append(p)

    failed = []
    for s_idx, p in enumerate(procs):
        p.join()
        if p.exitcode != 0:
            failed.append((s_idx, p.exitcode))
    if failed:
        raise RuntimeError(f"Multi-GPU punctuation worker(s) failed: {failed}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(mode, encoding="utf-8") as out_f:
        for part_p in part_paths:
            with part_p.open("r", encoding="utf-8") as pf:
                for line in pf:
                    out_f.write(line)
            part_p.unlink(missing_ok=True)

    logger.info("Merged %d shards -> %s (%d total records)", len(part_paths), output_path, len(records))


def _parse_devices(device: str, devices: Optional[Sequence[str]]) -> List[str]:
    if devices:
        raw = [d.strip() for item in devices for d in item.split(",") if d.strip()]
    else:
        raw = [d.strip() for d in device.split(",") if d.strip()]
    return raw or ["cuda:0"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restore Chinese punctuation on JSONL manifests.")
    parser.add_argument("--inputs", nargs="+", required=True, help="One or more input JSONL manifests.")
    parser.add_argument(
        "--outputs",
        nargs="*",
        default=None,
        help="Optional output paths matching --inputs (defaults to <stem>_punc.jsonl next to input).",
    )
    parser.add_argument("--backend", choices=["funasr", "qwen"], default="funasr")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="FunASR model name/path (default: 'ct-punc') or local Qwen model directory (for --backend qwen).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Single device or comma-separated devices (e.g. 'cuda:0,cuda:1').",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Multiple devices for parallel sharding of large manifests (e.g. --devices cuda:0 cuda:1).",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--text_field", type=str, default="text")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output instead of resuming.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_paths = [Path(p) for p in args.inputs]
    if args.outputs:
        if len(args.outputs) != len(in_paths):
            raise ValueError("--outputs must have the same length as --inputs.")
        out_paths = [Path(p) for p in args.outputs]
    else:
        out_paths = [_default_output_path(p) for p in in_paths]

    devices = _parse_devices(args.device, args.devices)
    shared_backend = (
        _build_backend(args.backend, args.model_path, devices[0]) if len(devices) <= 1 else None
    )

    for inp, outp in zip(in_paths, out_paths):
        process_manifest(
            inp,
            outp,
            devices=devices,
            backend_name=args.backend,
            model_path=args.model_path,
            shared_backend=shared_backend,
            text_field=args.text_field,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
