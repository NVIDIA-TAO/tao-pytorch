# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the calibration of a checkpoint and of an export share: which samples it takes and how it is recorded."""
from collections.abc import Iterable, Mapping
import random
from typing import Any

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

TOOL = "modelopt"


def picked(rows: Iterable[Any], count: int, seed: int | None) -> list[Any]:
    """``count`` of ``rows`` (all when there are fewer): a ``seed``-ed random pick, else the first ones."""
    rows = list(rows)
    if len(rows) <= count:
        return rows
    return random.Random(seed).sample(rows, count) if seed is not None else rows[:count]


def algorithm_options(params: Mapping[str, Any]) -> dict[str, Any]:
    """The calibration algorithm and its options, as ``export.json`` records them."""
    return {"algorithm": params["algorithm"],
            **{key: params[key] for key in ("percentile", "alpha", "seed") if params.get(key) is not None}}


def invalid(message: str) -> ValidationError:
    """The error of a request or param the method does not take."""
    return ValidationError(ErrorCode.INVALID_ARGUMENTS.value, message)


__all__ = ["TOOL", "algorithm_options", "invalid", "picked"]
