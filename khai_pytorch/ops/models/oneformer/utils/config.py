# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attribute access over the pack's JSON configuration, as TAO's ported code reads it (``cfg.model.one_former.x``)."""


class AttrDict(dict):
    """A dict whose nested dicts (and lists of dicts) are reachable as attributes; missing keys raise AttributeError."""

    def __init__(self, value=(), **kwargs):
        super().__init__()
        for key, item in dict(value, **kwargs).items():
            self[key] = wrap(item)

    def __getattr__(self, name):
        """The item ``name``; AttributeError if it is missing."""
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        """Set the item ``name``, wrapped so nested dicts are attributes too."""
        self[name] = wrap(value)


def wrap(value):
    """``value`` with its dicts, also those inside lists, as ``AttrDict``."""
    if isinstance(value, AttrDict):
        return value
    if isinstance(value, dict):
        return AttrDict(value)
    if isinstance(value, list):
        return [wrap(item) for item in value]
    return value
