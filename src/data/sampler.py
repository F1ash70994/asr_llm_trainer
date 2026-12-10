"""Distributed length-grouped dynamic-duration batch sampler and sorted evaluation sampler."""

from __future__ import annotations

import math
import random
from typing import Iterator, List, Optional, Sequence

from torch.utils.data import Sampler

from src.core.dist_utils import get_rank, get_world_size


class DistributedLengthGroupedSampler(Sampler[List[int]]):
    """Dynamic duration-budget batch sampler minimizing padding waste and multi-GPU stragglers.

    Algorithm:
        1. Groups sample indices into randomized mega-batches and sorts each mega-batch by audio
           duration so neighboring utterances have nearly identical lengths.
        2. Packs consecutive indices into dynamic batches such that:
               ``len(batch) * max(duration in batch) <= max_audio_seconds_per_batch``
           (accurately bounding padded GPU compute/memory cost per micro-step).
        3. Groups every ``world_size`` consecutive duration-matched batches into a *super-batch*
           so that at any given global step, all GPUs receive batches from the same length bucket,
           dramatically reducing NCCL synchronization straggler waiting.
        4. Deterministically shuffles super-batches per epoch (``set_epoch``) and yields this
           rank's slice. Every rank is guaranteed to receive the exact same number of batches.
    """

    def __init__(
        self,
        durations: Sequence[float],
        *,
        max_audio_seconds_per_batch: float = 120.0,
        max_batch_size: Optional[int] = None,
        min_batch_size: int = 1,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
        mega_batch_mult: int = 50,
        drop_last: bool = True,
    ) -> None:
        if max_audio_seconds_per_batch <= 0:
            raise ValueError("max_audio_seconds_per_batch must be > 0.")
        if min_batch_size < 1:
            raise ValueError("min_batch_size must be >= 1.")

        self.durations = [max(float(d), 0.1) for d in durations]
        self.max_audio_seconds_per_batch = float(max_audio_seconds_per_batch)
        self.max_batch_size = int(max_batch_size) if max_batch_size is not None else None
        self.min_batch_size = int(min_batch_size)
        self.num_replicas = get_world_size() if num_replicas is None else int(num_replicas)
        self.rank = get_rank() if rank is None else int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.mega_batch_mult = max(1, int(mega_batch_mult))
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._skip_batches = 0

        self._rank_batches: List[List[int]] = []
        self._rebuild_batches()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._skip_batches = 0
        self._rebuild_batches()

    def set_skip_batches(self, skip_batches: int) -> None:
        """Skip the first ``skip_batches`` batches in the current epoch (O(1) index-level resume)."""
        self._skip_batches = max(0, min(int(skip_batches), len(self._rank_batches)))

    def _pack_sorted_indices(self, sorted_indices: List[int]) -> List[List[int]]:
        batches: List[List[int]] = []
        current_batch: List[int] = []
        current_max_dur = 0.0

        for idx in sorted_indices:
            dur = self.durations[idx]
            prospective_len = len(current_batch) + 1
            prospective_max = max(current_max_dur, dur)
            exceeds_budget = (
                prospective_len * prospective_max > self.max_audio_seconds_per_batch
                and len(current_batch) >= self.min_batch_size
            )
            exceeds_bs = (
                self.max_batch_size is not None
                and len(current_batch) >= self.max_batch_size
            )

            if current_batch and (exceeds_budget or exceeds_bs):
                batches.append(current_batch)
                current_batch = [idx]
                current_max_dur = dur
            else:
                current_batch.append(idx)
                current_max_dur = prospective_max

        if current_batch:
            batches.append(current_batch)
        return batches

    def _rebuild_batches(self) -> None:
        n = len(self.durations)
        if n == 0:
            self._rank_batches = []
            return

        rng = random.Random(self.seed + self.epoch)
        indices = list(range(n))

        if self.shuffle:
            rng.shuffle(indices)
            # Estimate average samples per batch to size mega-batches
            avg_dur = sum(self.durations) / n
            est_bs = max(1, int(self.max_audio_seconds_per_batch / max(avg_dur, 0.1)))
            if self.max_batch_size is not None:
                est_bs = min(est_bs, self.max_batch_size)
            mega_size = max(est_bs * self.num_replicas * self.mega_batch_mult, self.num_replicas * 4)

            all_batches: List[List[int]] = []
            for start in range(0, n, mega_size):
                chunk = indices[start : start + mega_size]
                chunk.sort(key=lambda i: self.durations[i])
                all_batches.extend(self._pack_sorted_indices(chunk))
        else:
            indices.sort(key=lambda i: self.durations[i])
            all_batches = self._pack_sorted_indices(indices)

        # Group every world_size consecutive length-matched batches into a super-batch
        # so all ranks step through matched duration buckets simultaneously.
        w = self.num_replicas
        num_full_super = len(all_batches) // w
        super_batches: List[List[List[int]]] = [
            all_batches[i * w : (i + 1) * w] for i in range(num_full_super)
        ]

        remainder = all_batches[num_full_super * w :]
        if remainder and (not self.drop_last or num_full_super == 0):
            # Pad remainder evenly with copies of existing batches so every rank has identical length
            while len(remainder) < w:
                remainder.append(remainder[len(remainder) % len(all_batches)])
            super_batches.append(remainder[:w])

        if self.shuffle:
            rng.shuffle(super_batches)
            for sb in super_batches:
                rng.shuffle(sb)

        self._rank_batches = [sb[self.rank] for sb in super_batches]

    def __iter__(self) -> Iterator[List[int]]:
        if self._skip_batches > 0:
            return iter(self._rank_batches[self._skip_batches :])
        return iter(self._rank_batches)

    def __len__(self) -> int:
        return max(0, len(self._rank_batches) - self._skip_batches)


class DistributedSortedEvalSampler(Sampler[int]):
    """Deterministic duration-sorted sampler for distributed evaluation.

    Sorts samples by duration so batched generation has minimal padding waste, then assigns
    contiguous or strided shards across ranks without duplicating any samples.
    """

    def __init__(
        self,
        durations: Sequence[float],
        *,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
    ) -> None:
        self.num_replicas = get_world_size() if num_replicas is None else int(num_replicas)
        self.rank = get_rank() if rank is None else int(rank)

        sorted_indices = sorted(range(len(durations)), key=lambda i: float(durations[i]))
        # Strided assignment keeps duration distribution balanced across all ranks
        # while maintaining sorted order within each rank.
        self._indices = sorted_indices[self.rank :: self.num_replicas]

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def compute_total_optimizer_steps(
    num_batches_per_epoch: int,
    *,
    max_epochs: int,
    grad_accum_steps: int,
    max_steps: int = -1,
) -> int:
    """Compute total optimizer update steps for LR scheduler initialization."""
    if max_steps > 0:
        return int(max_steps)
    steps_per_epoch = max(1, math.ceil(num_batches_per_epoch / max(grad_accum_steps, 1)))
    return steps_per_epoch * max(max_epochs, 1)
