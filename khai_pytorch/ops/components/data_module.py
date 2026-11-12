# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DataModule: how a model turns annotation rows into inputs (and training targets).

One instance per pack. Subclasses implement ``load_sample``; the base supplies
manifest reading, path safety and a map-style dataset that works with plain
iteration or ``torch.utils.data.DataLoader``. The annotation-row file helpers
(``child``, ``read_rows``, ``read_jsonl``, ``write_jsonl``) stay with the op
service — ``khai.op.components.data``.
"""
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.op.components.base import Component, UnsupportedOperation
from khai.op.components.data import child, read_rows

Row = Mapping[str, Any]


class SampleDataset:
    """Map-style dataset over rows: ``dataset[i]`` is ``load(rows[i])``."""

    def __init__(self, rows: Iterable[Row], load: Callable[[Row], Any]) -> None:
        self.rows, self.load = list(rows), load

    def __len__(self) -> int:
        """The number of rows."""
        return len(self.rows)

    def __getitem__(self, index: int) -> Any:
        """The loaded sample of row ``index``."""
        return self.load(self.rows[index])


class DataModule(Component):
    """Subclass and implement ``load_sample`` (inference: must not require annotations) and, when training needs
    targets or augmentation, ``load_training_sample``.
    """

    def read(self, manifest: str | Path) -> list[dict[str, Any]]:
        """The annotation rows of ``manifest`` (a JSON-lines file); an empty one raises ValueError."""
        return read_rows(manifest)

    def image_path(self, row: Row, image_root: str | Path) -> Path:
        """The image file a row names, inside ``image_root``."""
        return child(image_root, row["file_name"])

    def load_sample(self, row: Row, image_root: str | Path) -> Any:
        """Model inputs for one row, for inference: it must not read the row's annotations."""
        raise UnsupportedOperation(f"{self.model_id} does not implement DataModule.load_sample")

    def load_training_sample(self, row: Row, image_root: str | Path) -> Any:
        """Model inputs and training target for one row; by default the inference inputs."""
        return self.load_sample(row, image_root)

    def dataset(self, rows: Iterable[Row], image_root: str | Path) -> SampleDataset:
        """A map-style dataset of ``load_sample`` over ``rows``."""
        return SampleDataset(rows, partial(self.load_sample, image_root=Path(image_root)))

    def training_dataset(self, rows: Iterable[Row], image_root: str | Path) -> SampleDataset:
        """A map-style dataset of ``load_training_sample`` over ``rows``."""
        return SampleDataset(rows, partial(self.load_training_sample, image_root=Path(image_root)))

    def collate(self, samples: Sequence[Any]) -> Any:
        """Combine samples into one batch (``Trainer.batch_size() > 1``); default: PyTorch's collation."""
        return load("torch.utils.data:default_collate")(samples)
