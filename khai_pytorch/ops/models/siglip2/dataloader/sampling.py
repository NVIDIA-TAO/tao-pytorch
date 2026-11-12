# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic global batches partitioned across ranks without padded duplicate pairs."""
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Any

import torch


class PairBatchSampler:
    """Construct global caption-aware batches, then partition each batch across ranks."""

    def __init__(self, rows: Sequence[dict[str, Any]], settings: dict[str, Any]) -> None:
        """Keep row metadata and explicit batch/rank/seed controls."""
        self.rows, self.settings = rows, settings
        self.epoch = 0

    def batches(self) -> list[list[int]]:
        """Build one reproducible epoch, balancing query types only when requested."""
        options = self.settings
        rng = random.Random(options["seed"] + self.epoch)
        order = list(range(len(self.rows)))
        if options["balance_query_types"]:
            groups = defaultdict(list)
            for index, row in enumerate(self.rows):
                groups[row.get("query_type", "easy")].append(index)
            keys = sorted(groups)
            order = [rng.choice(groups[keys[index % len(keys)]]) for index in order]
        rng.shuffle(order)
        size = options["batch_size"] * options["world_size"]
        batches = []
        if not options["unique_caption_per_batch"]:
            batches = [order[start:start + size] for start in range(0, len(order), size)]
            order = []
        while order:
            batch, deferred, captions = [], [], set()
            for index in order:
                caption = self.rows[index]["caption"]
                repeated = options["unique_caption_per_batch"] and caption in captions
                if len(batch) == size or repeated:
                    deferred.append(index)
                else:
                    batch.append(index)
                    captions.add(caption)
            batches.append(batch)
            order = deferred
        if batches and len(batches[-1]) < options["world_size"]:
            if len(batches) == 1 or options["unique_caption_per_batch"]:
                raise ValueError("Too few distinct pairs to give every distributed rank a nonempty batch")
            batches[-2].extend(batches.pop())
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        """Yield this rank's portion of each global batch."""
        for batch in self.batches():
            yield batch[self.settings["rank"]::self.settings["world_size"]]

    def __len__(self) -> int:
        """Number of synchronized training steps in the current epoch."""
        return len(self.batches())


class ReproducibleDataset:
    """Seed each sample independently of worker scheduling and recovery position."""

    def __init__(self, dataset: Any, seed: int) -> None:
        """Retain the input dataset and its experiment seed."""
        self.dataset, self.seed, self.epoch = dataset, seed, 0

    def __len__(self) -> int:
        """Number of selected input samples."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        """Restore ambient RNG after reproducible per-sample augmentation."""
        python_rng = random.getstate()
        try:
            with torch.random.fork_rng(devices=[]):
                seed = self.seed + self.epoch * len(self) + index
                torch.random.default_generator.manual_seed(seed)
                random.seed(seed)
                return self.dataset[index]
        finally:
            random.setstate(python_rng)
