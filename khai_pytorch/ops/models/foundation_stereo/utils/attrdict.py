# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A read-only mapping with attribute access: the network code reads its settings as ``args.hidden_dims``."""
from collections.abc import Mapping
from typing import Any


class AttrDict(dict):
    """A dict whose keys are also attributes; nested mappings (and mappings in lists) become ``AttrDict`` too."""

    def __init__(self, values: Mapping[str, Any] = ()) -> None:
        super().__init__({key: _wrap(value) for key, value in dict(values).items()})

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _wrap(value: Any) -> Any:
    """``value`` with every mapping inside it as an ``AttrDict``."""
    if isinstance(value, Mapping):
        return AttrDict(value)
    if isinstance(value, (list, tuple)):
        return [_wrap(item) for item in value]
    return value
