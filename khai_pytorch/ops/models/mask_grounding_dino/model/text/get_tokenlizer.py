# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local text assets; download is an explicit setup action, never a job side effect."""
from transformers import AutoTokenizer, BertModel


def get_tokenlizer(path):
    """The Hugging Face tokenizer in the local folder ``path`` (no download)."""
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def get_pretrained_language_model(path):
    """The BERT model in the local folder ``path`` (no download)."""
    return BertModel.from_pretrained(path, local_files_only=True)
