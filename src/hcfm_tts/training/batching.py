from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler


class FrameBudgetBatchSampler(Sampler[list[int]]):
    """Pack local DDP batches under a padded latent-frame budget.

    The budget is ``batch_size * max(sequence_length)`` because that is the
    padded sequence shape consumed by the model. ``max_samples`` adds an
    independent cap. Every rank builds the same number of batches so DDP ranks
    stay synchronized; ranks with fewer packed batches split some batches.
    """

    def __init__(
        self,
        sequence_lengths: Sequence[int],
        frame_budget: int,
        max_samples: int,
        *,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
    ) -> None:
        if not sequence_lengths:
            raise ValueError("Frame-budget sampler needs at least one sequence length.")
        if any(int(length) < 1 for length in sequence_lengths):
            raise ValueError("Cached sequence lengths must all be positive.")
        if frame_budget < 1 or max_samples < 1:
            raise ValueError("frame_budget and max_samples must both be positive.")
        if num_replicas < 1 or not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas).")

        self.lengths = tuple(int(length) for length in sequence_lengths)
        self.frame_budget = int(frame_budget)
        self.max_samples = int(max_samples)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[int]] | None = None

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch != self.epoch:
            self.epoch = epoch
            self._cached_epoch = None
            self._cached_batches = None

    def _rank_indices(self, order: list[int], rank: int) -> Iterator[int]:
        per_rank = math.ceil(len(order) / self.num_replicas)
        total = per_rank * self.num_replicas
        for global_position in range(rank, total, self.num_replicas):
            yield order[global_position % len(order)]

    def _pack(self, indices: Iterator[int]) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        current_max = 0
        for index in indices:
            length = self.lengths[index]
            next_max = max(current_max, length)
            over_budget = current and (len(current) + 1) * next_max > self.frame_budget
            at_sample_cap = len(current) >= self.max_samples
            if over_budget or at_sample_cap:
                batches.append(current)
                current = []
                current_max = 0
            current.append(index)
            current_max = max(current_max, length)
        if current:
            batches.append(current)
        return batches

    def _build(self) -> list[list[int]]:
        if self._cached_batches is not None and self._cached_epoch == self.epoch:
            return self._cached_batches

        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.lengths), generator=generator).tolist()
        # Shuffle membership, then sort short windows by length to reduce
        # padding while still mixing the full dataset across epochs.
        bucket_size = max(256, self.num_replicas * self.max_samples * 20)
        for bucket_index, start in enumerate(range(0, len(order), bucket_size)):
            end = min(start + bucket_size, len(order))
            bucket = sorted(order[start:end], key=self.lengths.__getitem__)
            if bucket_index % 2:
                bucket.reverse()
            order[start:end] = bucket
        per_rank = math.ceil(len(order) / self.num_replicas)
        total = per_rank * self.num_replicas

        # Count each rank's packed batches without materializing every rank's
        # Python batch lists. DistributedSampler-style padding equalizes items.
        counts = [0] * self.num_replicas
        current_counts = [0] * self.num_replicas
        current_maxes = [0] * self.num_replicas
        for global_position in range(total):
            rank = global_position % self.num_replicas
            index = order[global_position % len(order)]
            length = self.lengths[index]
            next_max = max(current_maxes[rank], length)
            over_budget = (
                current_counts[rank] > 0
                and (current_counts[rank] + 1) * next_max > self.frame_budget
            )
            at_sample_cap = current_counts[rank] >= self.max_samples
            if over_budget or at_sample_cap:
                counts[rank] += 1
                current_counts[rank] = 0
                current_maxes[rank] = 0
            current_counts[rank] += 1
            current_maxes[rank] = max(current_maxes[rank], length)
        for rank in range(self.num_replicas):
            if current_counts[rank]:
                counts[rank] += 1

        target_batches = max(counts)
        local_batches = self._pack(self._rank_indices(order, self.rank))
        # A rank can have fewer batches when its shard has shorter sequences.
        # Split existing batches (which lowers padded memory) to keep DDP steps
        # aligned without dropping samples or adding repeated examples.
        while len(local_batches) < target_batches:
            split_at = max(
                (i for i, batch in enumerate(local_batches) if len(batch) > 1),
                key=lambda i: len(local_batches[i]),
                default=None,
            )
            if split_at is None:
                raise RuntimeError("Could not balance frame-budget batches across DDP ranks.")
            batch = local_batches[split_at]
            middle = len(batch) // 2
            local_batches[split_at:split_at + 1] = [batch[:middle], batch[middle:]]

        self._cached_epoch = self.epoch
        self._cached_batches = local_batches
        return local_batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._build()

    def __len__(self) -> int:
        return len(self._build())
