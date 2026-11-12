# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default training ``DataLoader`` of the core ``Trainer``: the trainer's seeded epoch order, sharded by rank."""
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import math
import os
from typing import Any

from torch.utils.data import DataLoader, Sampler


@dataclass(frozen=True)
class Batch:
    """One forward pass's input: the pack's sample (one sample, or a collated batch) and how many samples it holds."""

    sample: Any
    size: int


def process_rank() -> tuple[int, int]:
    """``(rank, world size)`` of this process from the launcher's environment (torchrun), else ``(0, 1)``."""
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


class EpochOrderSampler(Sampler):
    """The sample order of the running epoch (``order(count, epoch)``), this rank's share (every ``world``-th sample
    from ``rank``). ``epoch()`` is read when an epoch's iteration starts, so a resumed run continues the same order.
    """

    def __init__(self, order: Callable[[int, int], Sequence[int]], count: int, epoch: Callable[[], int],
                 rank: int = 0, world: int = 1) -> None:
        self.order, self.count, self.epoch, self.rank, self.world = order, count, epoch, rank, world

    def __iter__(self) -> Iterator[int]:
        """This rank's indices of the running epoch's order."""
        return iter(list(self.order(self.count, self.epoch()))[self.rank::self.world])

    def __len__(self) -> int:
        """Samples this rank visits per epoch."""
        return math.ceil((self.count - self.rank) / self.world)


class Collate:
    """Wrap a pass's samples in a ``Batch``: one sample as itself (``single``), else the pack's collation."""

    def __init__(self, collate: Callable[[Sequence[Any]], Any], single: bool) -> None:
        self.collate, self.single = collate, single

    def __call__(self, samples: Sequence[Any]) -> Batch:
        """One pass's ``Batch``."""
        return Batch(samples[0] if self.single else self.collate(samples), len(samples))


def training_loader(dataset: Any, batch_size: int, order: Callable[[int, int], Sequence[int]],
                    epoch: Callable[[], int], collate: Callable[[Sequence[Any]], Any]) -> DataLoader:
    """Batches of ``batch_size`` samples in the epoch's order, in this process (no loader workers)."""
    rank, world = process_rank()
    sampler = EpochOrderSampler(order, len(dataset), epoch, rank, world)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=Collate(collate, batch_size == 1))


__all__ = ["Batch", "Collate", "EpochOrderSampler", "process_rank", "training_loader"]
