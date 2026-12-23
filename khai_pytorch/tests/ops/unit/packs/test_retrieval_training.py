# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""embedding.retrieval.v1's shared fine-tuning objective (``tasks.embedding.retrieval.training``): the supervised
contrastive loss, the identity-grouped sample order, the two-view batch and the trained blocks."""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("needs torch (runs in the GPU image)")
import math

import torch
from khai_pytorch.ops.objectives.embedding_retrieval import (
    collate_views,
    identity_order,
    last_blocks,
    supcon_loss,
)


class SupConLossTests(unittest.TestCase):
    def test_views_of_one_identity_close_together_and_apart_from_others_cost_less(self):
        labels = torch.tensor([0, 1, 0, 1])                        # two images, two views each
        apart = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        mixed = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        self.assertLess(supcon_loss(apart, labels, 0.1), supcon_loss(mixed, labels, 0.1))

    def test_the_loss_is_the_mean_negative_log_probability_of_the_positives(self):
        embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1, 0, 1])
        positive, negative = math.exp(1.0), 2 * math.exp(0.0)     # temperature 1: cos 1 to its pair, 0 to the others
        self.assertAlmostEqual(supcon_loss(embeddings, labels, 1.0).item(), -math.log(positive / (positive + negative)), 5)

    def test_a_view_without_a_positive_is_refused(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            supcon_loss(torch.eye(3), torch.tensor([0, 1, 2]), 0.1)


class OrderTests(unittest.TestCase):
    def test_images_of_one_identity_stay_together_up_to_the_group_size(self):
        identities = ["a", "b", "a", "c", "a", "b", "a"]
        order = identity_order(identities, 2, seed=3)
        self.assertEqual(sorted(order), list(range(len(identities))))
        groups = [order[start:start + 2] for start in range(0, len(order), 2)]
        self.assertTrue(any(len({identities[i] for i in group}) == 1 and len(group) == 2 for group in groups))
        self.assertEqual(identity_order(identities, 2, seed=3), order)              # seeded
        self.assertNotEqual(identity_order(identities, 2, seed=4), order)

    def test_the_trained_blocks_are_the_last_ones_and_too_many_are_refused(self):
        blocks = ["b0", "b1", "b2"]
        self.assertEqual((last_blocks(blocks, 2), last_blocks(blocks, 0)), (["b1", "b2"], []))
        with self.assertRaisesRegex(ValueError, "3 blocks"):
            last_blocks(blocks, 4)


class BatchTests(unittest.TestCase):
    def test_a_batch_holds_every_first_view_then_every_second_and_their_identity_labels(self):
        samples = [{"views": [torch.full((1,), 1.0), torch.full((1,), 2.0)], "identity": "a"},
                   {"views": [torch.full((1,), 3.0), torch.full((1,), 4.0)], "identity": "b"},
                   {"views": [torch.full((1,), 5.0), torch.full((1,), 6.0)], "identity": "a"}]
        batch = collate_views(samples, torch.stack)
        self.assertEqual(batch["views"].flatten().tolist(), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0])
        self.assertEqual(batch["labels"].tolist(), [0, 1, 0, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
