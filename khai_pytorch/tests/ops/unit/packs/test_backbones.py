# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared backbones: one copy in models/backbones, never discovered as a pack, part of every binding's identity."""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("needs torch (runs in the GPU image)")

import torch

from khai.op.loader import discover, shared_sources
from khai_pytorch.ops.models.backbones.swin import VARIANTS
from khai_pytorch.ops.plugin import BACKBONES, PLUGIN

SHARED = {path.name for path in BACKBONES.glob("*.py") if path.name != "__init__.py"}


class BackboneTests(unittest.TestCase):
    def test_backbones_are_shared_not_copied_into_packs(self):
        self.assertNotIn("backbones", {path.name for path in discover().values()})
        self.assertIn(BACKBONES, shared_sources())
        copies = [str(path.relative_to(PLUGIN.packs_root)) for path in PLUGIN.packs_root.rglob("*.py")
                  if BACKBONES not in path.parents and path.name in SHARED]
        self.assertEqual(copies, [])

    def test_swin_variants_build_feature_pyramids(self):
        body = VARIANTS["swin_tiny_224_1k"](out_indices=[1, 2, 3], activation_checkpoint=False).eval()
        with torch.no_grad():
            features = body.forward_feature_pyramid(torch.zeros(1, 3, 64, 64))
        self.assertEqual([tuple(v.shape[1:]) for v in features.values()], [(192, 8, 8), (384, 4, 4), (768, 2, 2)])


if __name__ == "__main__":
    unittest.main()
