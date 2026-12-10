"""Standalone Group Relative Policy Optimization (GRPO) engine for AudioLLM Stage-4 RL refinement.

Completely decoupled from ``TrainerEngine`` so existing SFT pipelines remain untouched.
Key features:
    - Samples ``G`` rollouts per audio prompt with ``audio_segment_ids`` preserved.
    - Rule-based composite TS-ASR reward (WER/CER accuracy + negative-sample rejection + CoT format check).
    - Error-only filtering: skips zero-variance groups (all rollouts identical reward) to focus compute
      on hard/ambiguous samples.
    - Zero-overhead reference policy via PEFT ``disable_adapter()`` (no duplicate 8B model in VRAM!).
    - DeepSeekMath-style clipped GRPO objective + unbiased Schulman KL penalty.
"""

from __future__ import annotations

import copy
import logging
import re
from contextlib import nullcontext
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.core.constants import IGNORE_INDEX
from src.core.dist_utils import get_device, is_main_process
from src.core.logger import TensorBoardLogger
from src.core.metrics import TargetSpeakerCERMetric, TargetSpeakerWERMetric
from src.inference.prompt_builder import PromptBuilder, strip_thinking
from src.models.audio_llm import AudioLLM
from src.trainer.checkpoint import CheckpointManager, load_incremental_weights
from src.trainer.optimizer import build_optimizer, build_scheduler

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_COT_VALID_RE = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", flags=re.DOTALL)


class TSASRRewardFunction:
    """Rule-based composite reward for Target-Speaker ASR (positive accuracy, rejection, CoT format)."""

    def __init__(self, language: str = "auto") -> None:
        self.language = language.lower()
        self._wer = TargetSpeakerWERMetric(normalizer="default")
        self._cer = TargetSpeakerCERMetric(normalizer="default")

    def score(
        self,
        raw_prediction: str,
        reference: str,
        *,
        expect_cot: bool = False,
    ) -> float:
        fmt_bonus = 0.0
        if expect_cot:
            fmt_bonus = 0.2 if _COT_VALID_RE.search(raw_prediction) else -0.5

        cleaned_pred = strip_thinking(raw_prediction)
        cleaned_ref = strip_thinking(reference)

        use_cer = (
            self.language == "cer"
            or (self.language == "auto" and bool(_CJK_RE.search(cleaned_ref or cleaned_pred)))
        )
        metric = self._cer if use_cer else self._wer
        ref_toks = metric._tokenize(cleaned_ref)
        hyp_toks = metric._tokenize(cleaned_pred)

        # Negative sample (target speaker absent)
        if not ref_toks:
            if not hyp_toks:
                return 1.0 + fmt_bonus
            # Penalize false alarms proportionally to hallucinated length (capped at -1.5)
            return -min(1.5, 0.8 + 0.05 * len(hyp_toks)) + fmt_bonus

        # Positive sample (target speaker present)
        if not hyp_toks:
            # Explicit false-rejection penalty to prevent over-conservative silence
            return -0.5 + fmt_bonus

        err_rate = metric.score_sample(cleaned_pred, cleaned_ref)
        acc_reward = max(-0.5, 1.0 - min(1.5, err_rate))
        return acc_reward + fmt_bonus


def _compute_completion_token_logprobs(
    model: AudioLLM,
    *,
    audio_inputs: torch.Tensor,
    audio_lens: torch.Tensor,
    audio_segment_ids: Optional[torch.Tensor],
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities ``[N, T_comp]`` strictly over generated completion tokens."""
    n = completion_ids.shape[0]
    p_len = prompt_ids.shape[1]
    c_len = completion_ids.shape[1]

    full_ids = torch.cat([prompt_ids, completion_ids], dim=1)  # [N, p_len + c_len]
    full_mask = torch.cat(
        [torch.ones((n, p_len), dtype=torch.long, device=prompt_ids.device), completion_mask.long()],
        dim=1,
    )

    audio_embeds, embed_lens = model.encode_audio(
        audio_inputs, audio_lens, audio_segment_ids=audio_segment_ids
    )
    effective_embed_lens = torch.where(audio_lens > 0, embed_lens, torch.zeros_like(embed_lens))

    merged_embeds, merged_mask, _ = model._merge_audio_and_text_embeddings(
        input_ids=full_ids,
        attention_mask=full_mask,
        audio_embeds=audio_embeds,
        embed_lens=effective_embed_lens,
        labels=None,
        padding_side="right",
    )

    outputs = model.llm(inputs_embeds=merged_embeds, attention_mask=merged_mask)
    logits = outputs.logits  # [N, L_merged, V]

    # For each sequence i, completion occupies the last c_len valid positions of merged_embeds
    token_logprobs = torch.zeros((n, c_len), dtype=torch.float32, device=logits.device)
    for i in range(n):
        valid_total = int(merged_mask[i].sum().item())
        valid_comp = int(completion_mask[i].sum().item())
        if valid_comp <= 0 or valid_total <= valid_comp:
            continue
        # Logit at position (start - 1) predicts token at position start
        comp_start = valid_total - valid_comp
        comp_logits = logits[i, comp_start - 1 : valid_total - 1, :].float()  # [valid_comp, V]
        log_probs = F.log_softmax(comp_logits, dim=-1)
        tgt_toks = completion_ids[i, :valid_comp].unsqueeze(-1)
        gathered = log_probs.gather(-1, tgt_toks).squeeze(-1)
        token_logprobs[i, :valid_comp] = gathered

    return token_logprobs


class GRPOTrainerEngine:
    """Group Relative Policy Optimization (GRPO) trainer for AudioLLM."""

    def __init__(
        self,
        *,
        model: AudioLLM,
        prompt_builder: PromptBuilder,
        train_loader: DataLoader,
        cfg: Mapping[str, Any],
        device: Optional[torch.device] = None,
        tb_logger: Optional[TensorBoardLogger] = None,
        ckpt_manager: Optional[CheckpointManager] = None,
    ) -> None:
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.prompt_builder = prompt_builder
        self.train_loader = train_loader
        self.cfg = cfg

        self.train_cfg = cfg.get("train", {})
        self.grpo_cfg = cfg.get("grpo", {})
        self.log_cfg = cfg.get("logging", {})

        self.max_steps = int(self.train_cfg.get("max_steps", 500))
        self.grad_accum_steps = max(1, int(self.train_cfg.get("grad_accum_steps", 4)))
        self.max_grad_norm = float(self.train_cfg.get("max_grad_norm", 1.0))
        self.log_interval = max(1, int(self.log_cfg.get("log_interval", 10)))
        self.save_interval_steps = int(self.train_cfg.get("save_interval_steps", 200))

        self.num_generations = max(2, int(self.grpo_cfg.get("num_generations", 4)))
        self.max_new_tokens = int(self.grpo_cfg.get("max_new_tokens", 256))
        self.temperature = float(self.grpo_cfg.get("temperature", 0.8))
        self.top_p = float(self.grpo_cfg.get("top_p", 0.95))
        self.clip_eps = float(self.grpo_cfg.get("clip_eps", 0.2))
        self.kl_beta = float(self.grpo_cfg.get("kl_beta", 0.04))
        self.error_only_skip = bool(self.grpo_cfg.get("error_only_skip", True))

        self.reward_fn = TSASRRewardFunction(language=str(self.grpo_cfg.get("reward_language", "auto")))
        self.precision = str(self.train_cfg.get("precision", "bf16")).lower()

        init_ckpt = self.train_cfg.get("init_from_checkpoint")
        if init_ckpt:
            load_incremental_weights(self.model, init_ckpt)

        # Build frozen reference snapshot only when LLM does not have PEFT disable_adapter()
        self._has_peft_disable = hasattr(self.model.llm.model, "disable_adapter")
        self._ref_model: Optional[AudioLLM] = None
        if not self._has_peft_disable and self.kl_beta > 0:
            self._ref_model = copy.deepcopy(self.model).to(self.device).eval()
            for p in self._ref_model.parameters():
                p.requires_grad = False

        self.optimizer = build_optimizer(self.model, self.train_cfg)
        self.scheduler = build_scheduler(self.optimizer, self.train_cfg, total_steps=max(1, self.max_steps))

        self.tb_logger = tb_logger or TensorBoardLogger(
            log_dir=self.log_cfg.get("tensorboard_dir"),
            enabled=self.log_cfg.get("tensorboard_dir") is not None,
        )
        self.ckpt_manager = ckpt_manager or CheckpointManager(
            output_dir=self.train_cfg.get("output_dir", "checkpoints/ts_stage4_grpo"),
            save_total_limit=int(self.train_cfg.get("save_total_limit", 3)),
            save_optimizer_state=False,
            save_dtype=self.train_cfg.get("save_dtype"),
        )
        self.global_step = 0

    def _autocast(self) -> Any:
        if self.device.type != "cuda" or self.precision == "fp32":
            return nullcontext()
        dtype = torch.bfloat16 if self.precision in {"bf16", "bfloat16"} else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype)

    def _compute_ref_logprobs(
        self,
        *,
        audio_inputs: torch.Tensor,
        audio_lens: torch.Tensor,
        audio_segment_ids: Optional[torch.Tensor],
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad(), self._autocast():
            if self._has_peft_disable:
                with self.model.llm.model.disable_adapter():
                    return _compute_completion_token_logprobs(
                        self.model,
                        audio_inputs=audio_inputs,
                        audio_lens=audio_lens,
                        audio_segment_ids=audio_segment_ids,
                        prompt_ids=prompt_ids,
                        completion_ids=completion_ids,
                        completion_mask=completion_mask,
                    )
            ref_mod = self._ref_model if self._ref_model is not None else self.model
            return _compute_completion_token_logprobs(
                ref_mod,
                audio_inputs=audio_inputs,
                audio_lens=audio_lens,
                audio_segment_ids=audio_segment_ids,
                prompt_ids=prompt_ids,
                completion_ids=completion_ids,
                completion_mask=completion_mask,
            )

    def _save_checkpoint(self, *, tag: Optional[str] = None) -> None:
        # Lightweight wrapper matching CheckpointManager.save's parallel_engine duck-type interface
        class _Shim:
            is_fsdp = False
            is_deepspeed = False

            def __init__(self, m: AudioLLM, opt: Any, sch: Any) -> None:
                self.raw_model = m
                self.model = m
                self.optimizer = opt
                self.scheduler = sch
                self.scaler = None

        self.ckpt_manager.save(
            _Shim(self.model, self.optimizer, self.scheduler),
            cfg=self.cfg,
            global_step=self.global_step,
            epoch=0,
            tag=tag,
        )

    def train(self) -> Dict[str, Any]:
        """Run GRPO RL training loop over the dataloader until ``max_steps``."""
        if is_main_process():
            logger.info("\n%s", self.model.format_param_summary())
            logger.info(
                "Starting GRPO RL: max_steps=%d, G=%d, kl_beta=%.3f, error_only=%s",
                self.max_steps,
                self.num_generations,
                self.kl_beta,
                self.error_only_skip,
            )

        eos_id = self.prompt_builder.eos_token_id
        pad_id = self.model.llm.pad_token_id
        tokenizer = self.model.llm.tokenizer

        self.optimizer.zero_grad()
        accum_count = 0
        skipped_groups = 0
        last_reward = 0.0
        last_loss = 0.0

        epoch = 0
        while self.global_step < self.max_steps:
            dataset = getattr(self.train_loader, "dataset", None)
            if dataset is not None and hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)
            epoch += 1

            for samples in self.train_loader:
                if self.global_step >= self.max_steps:
                    break

                # Process one prompt group (expanded to G rollouts) per micro-step for clean memory bounds
                for sample in samples:
                    if self.global_step >= self.max_steps:
                        break

                    g = self.num_generations
                    prompt_tokens = self.prompt_builder.build_inference_prompt(
                        prompt=sample.prompt,
                        system_prompt=sample.system_prompt,
                        include_audio=sample.include_audio,
                    )
                    prompt_ids_1 = torch.tensor([prompt_tokens], dtype=torch.long, device=self.device)
                    prompt_ids_g = prompt_ids_1.repeat(g, 1)
                    prompt_mask_g = torch.ones_like(prompt_ids_g)

                    aud_1 = sample.audio_features.unsqueeze(0).to(self.device)
                    aud_g = aud_1.repeat(g, *([1] * (aud_1.dim() - 1)))
                    aud_len_g = torch.full((g,), int(sample.audio_features.shape[0]), dtype=torch.long, device=self.device)
                    seg_g = (
                        sample.audio_segment_ids.unsqueeze(0).to(self.device).repeat(g, 1)
                        if sample.audio_segment_ids is not None
                        else None
                    )

                    # 1. Sample G rollouts in eval mode
                    self.model.eval()
                    with torch.inference_mode(), self._autocast():
                        gen_ids = self.model.generate(
                            audio_inputs=aud_g,
                            audio_lens=aud_len_g,
                            input_ids=prompt_ids_g,
                            attention_mask=prompt_mask_g,
                            audio_segment_ids=seg_g,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=True,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            use_cache=True,
                        )
                    if gen_ids.shape[1] == 0:
                        continue

                    # Clone out of inference_mode so tensors participate in autograd
                    comp_ids = gen_ids.clone()
                    comp_mask = torch.ones_like(comp_ids, dtype=torch.float32)
                    if eos_id is not None:
                        for i in range(g):
                            eos_pos = (comp_ids[i] == eos_id).nonzero(as_tuple=False)
                            if eos_pos.numel() > 0:
                                first_eos = int(eos_pos[0].item())
                                if first_eos + 1 < comp_ids.shape[1]:
                                    comp_mask[i, first_eos + 1 :] = 0.0
                    comp_mask = comp_mask * (comp_ids != pad_id).float()

                    # 2. Score rollouts with rule-based TS-ASR reward
                    expect_cot = "<think>" in sample.prompt or "<answer>" in sample.prompt
                    rewards_list: List[float] = []
                    for i in range(g):
                        valid_len = int(comp_mask[i].sum().item())
                        raw_txt = tokenizer.decode(
                            comp_ids[i, :valid_len].tolist(), skip_special_tokens=True
                        ).strip()
                        r = self.reward_fn.score(raw_txt, sample.target, expect_cot=expect_cot)
                        rewards_list.append(r)

                    rewards = torch.tensor(rewards_list, dtype=torch.float32, device=self.device)
                    r_std = rewards.std(unbiased=False)
                    if self.error_only_skip and float(r_std.item()) < 1e-6:
                        skipped_groups += 1
                        continue

                    advantages = (rewards - rewards.mean()) / (r_std + 1e-6)  # [G]
                    last_reward = float(rewards.mean().item())

                    # 3. Reference log-probs (frozen adapter-disabled policy)
                    ref_logprobs = (
                        self._compute_ref_logprobs(
                            audio_inputs=aud_g,
                            audio_lens=aud_len_g,
                            audio_segment_ids=seg_g,
                            prompt_ids=prompt_ids_g,
                            completion_ids=comp_ids,
                            completion_mask=comp_mask,
                        )
                        if self.kl_beta > 0
                        else None
                    )

                    # 4. Policy forward + GRPO clipped surrogate + Schulman KL
                    self.model.train()
                    with self._autocast():
                        cur_logprobs = _compute_completion_token_logprobs(
                            self.model,
                            audio_inputs=aud_g,
                            audio_lens=aud_len_g,
                            audio_segment_ids=seg_g,
                            prompt_ids=prompt_ids_g,
                            completion_ids=comp_ids,
                            completion_mask=comp_mask,
                        )

                    old_logprobs = cur_logprobs.detach()
                    ratio = torch.exp(cur_logprobs - old_logprobs)
                    adv_col = advantages.unsqueeze(1)
                    surr1 = ratio * adv_col
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_col
                    per_tok_loss = -torch.minimum(surr1, surr2)

                    if ref_logprobs is not None and self.kl_beta > 0:
                        log_diff = (ref_logprobs - cur_logprobs).clamp(-20.0, 20.0)
                        kl_per_tok = torch.exp(log_diff) - log_diff - 1.0
                        per_tok_loss = per_tok_loss + self.kl_beta * kl_per_tok

                    denom = comp_mask.sum().clamp(min=1.0)
                    loss = (per_tok_loss * comp_mask).sum() / denom
                    (loss / self.grad_accum_steps).backward()

                    last_loss = float(loss.detach().item())
                    accum_count += 1

                    if accum_count >= self.grad_accum_steps:
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in self.model.parameters() if p.requires_grad],
                                self.max_grad_norm,
                            ).item()
                        )
                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad()
                        accum_count = 0
                        self.global_step += 1

                        if self.global_step % self.log_interval == 0 and is_main_process():
                            logger.info(
                                "[GRPO] Step %5d/%d | loss=%.4f | reward=%.3f | gnorm=%.3f | skipped=%d",
                                self.global_step,
                                self.max_steps,
                                last_loss,
                                last_reward,
                                grad_norm,
                                skipped_groups,
                            )
                            self.tb_logger.log_val_metrics(
                                self.global_step,
                                {"grpo_loss": last_loss, "grpo_reward": last_reward},
                            )

                        if self.save_interval_steps > 0 and self.global_step % self.save_interval_steps == 0:
                            self._save_checkpoint()

        self._save_checkpoint(tag="final")
        self.tb_logger.close()
        return {
            "global_step": self.global_step,
            "last_loss": last_loss,
            "last_reward": last_reward,
            "skipped_groups": skipped_groups,
        }
