# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in model packs: one directory per model family holding its code. Each pack's identity and
operations are khai metadata in ``khai_pytorch/config/models/<folder>/catalog.yaml``; defaults and
configuration schemas live beside it in the same folder.

``backbones/`` holds the backbones packs share (not listed in khai, so it is never discovered as a pack). Folders
starting with ``_`` are templates and are never discovered.
"""
