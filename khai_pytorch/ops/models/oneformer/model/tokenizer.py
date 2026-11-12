# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLIP BPE token ids for OneFormer's task and text inputs, from a local tokenizer folder (``vocab.json``,
``merges.txt``; the Hugging Face OneFormer repositories ship both).

Padding: ``zero`` (default) pads with 0 like the original OneFormer and Hugging Face, which public checkpoints
were trained with; ``eos`` reproduces TAO, whose tokenizer pads with the end-of-text id 49407, for checkpoints
trained by TAO. The task MLP reads the ids as numbers, so the mode must match the checkpoint.
"""
import functools

import torch
from transformers import CLIPTokenizer


@functools.lru_cache(maxsize=4)
def _tokenizer(path):
    """The ``CLIPTokenizer`` of the local folder ``path``, loaded once per path."""
    return CLIPTokenizer.from_pretrained(path)


class Tokenizer:
    """Cached CLIP token ids from the local tokenizer folder ``path``, padded per ``padding`` (``zero`` or ``eos``);
    ValueError when ``path`` is empty or ``padding`` is another value.
    """

    def __init__(self, path, padding="zero"):
        if not path:
            raise ValueError("OneFormer needs config 'tokenizer': a local CLIP tokenizer folder (scripts/setup.py writes it)")
        if padding not in ("zero", "eos"):
            raise ValueError("tokenizer padding must be 'zero' or 'eos'")
        self.path, self.padding = str(path), padding
        self._cache = {}

    def __call__(self, text, length):
        """(length,) int64 token ids for ``text``, truncated or padded to ``length``; a copy of the cached ids."""
        key = (text, length)
        if key not in self._cache:
            encoded = _tokenizer(self.path)(text, padding="max_length", truncation=True, max_length=length, return_tensors="pt")
            ids = encoded.input_ids[0]
            if self.padding == "zero":
                ids = ids * encoded.attention_mask[0]
            self._cache[key] = ids
        return self._cache[key].clone()

    def batch(self, texts, length):
        """(len(texts), length) int64 token ids, one row per text."""
        return torch.stack([self(text, length) for text in texts])
