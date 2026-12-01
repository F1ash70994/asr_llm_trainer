#!/usr/bin/env python3
"""Single-audio inference CLI & interactive multi-turn Audio QA demo.

Example:
    python scripts/infer_demo.py \\
      --model_cfg configs/model/conformer_qwen3_1.7b.yaml \\
      --ckpt checkpoints/stage1_step5000/ \\
      --audio assets/test_zh.wav \\
      --prompt "请将这段语音准确转录为中文。"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.core.dist_utils import configure_cuda_backend
from src.core.logger import setup_logging
from src.inference.predictor import AudioLLMPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-audio Audio-LLM inference demo.")
    parser.add_argument("--base_cfg", type=str, default="configs/base.yaml")
    parser.add_argument("--model_cfg", type=str, required=True, help="Model architecture YAML.")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Incremental checkpoint directory (adaptor + optional LoRA).",
    )
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file (.wav/.flac/.mp3).")
    parser.add_argument(
        "--prompt",
        type=str,
        default="请将这段语音准确转录为文本。",
        help="User instruction prompt.",
    )
    parser.add_argument("--system_prompt", type=str, default=None, help="Optional system prompt override.")
    parser.add_argument("--interactive", action="store_true", help="Enter interactive multi-turn QA loop.")
    parser.add_argument(
        "--enable_thinking",
        type=str,
        choices=["true", "false"],
        default=None,
        help="Explicitly override Qwen3 thinking mode.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--override", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(rank=0)
    configure_cuda_backend(tf32=True, cudnn_benchmark=False)

    cfg = load_config(
        base_cfg=args.base_cfg if Path(args.base_cfg).is_file() else None,
        model_cfg=args.model_cfg,
        overrides=args.override,
    )
    thinking_override: Optional[bool] = (
        None if args.enable_thinking is None else (args.enable_thinking == "true")
    )

    predictor = AudioLLMPredictor.from_checkpoint(
        cfg=cfg,
        ckpt_dir=args.ckpt,
        device=args.device,
        enable_thinking=thinking_override,
    )

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
    }

    if not args.interactive:
        res = predictor.predict_single(
            audio_source=args.audio,
            prompt=args.prompt,
            system_prompt=args.system_prompt,
            **gen_kwargs,
        )
        print("=" * 72)
        print(f"Audio      : {args.audio} ({res.audio_duration_sec:.2f}s)")
        print(f"Prompt     : {args.prompt}")
        print(f"Latency    : {res.infer_time_sec:.3f}s  |  RTF: {res.rtf:.4f}")
        print("-" * 72)
        print(f"Prediction : {res.text}")
        print("=" * 72)
        return

    print(f"Interactive Audio QA started for: {args.audio}")
    print("Type your question (or 'reset' to clear history, 'quit'/'exit' to stop).")
    history: List[Tuple[str, str]] = []
    cur_audio = args.audio

    while True:
        try:
            user_input = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive demo.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            break
        if user_input.lower() == "reset":
            history.clear()
            print("[History cleared]")
            continue
        if user_input.startswith("/audio "):
            cur_audio = user_input[len("/audio ") :].strip()
            history.clear()
            print(f"[Switched audio to: {cur_audio}]")
            continue

        res = predictor.predict_single(
            audio_source=cur_audio,
            prompt=user_input,
            system_prompt=args.system_prompt,
            history=history,
            **gen_kwargs,
        )
        print(f"Assistant> {res.text}")
        print(
            f"  [audio={res.audio_duration_sec:.2f}s | time={res.infer_time_sec:.3f}s | RTF={res.rtf:.4f}]"
        )
        history.append((user_input, res.text))


if __name__ == "__main__":
    main()
