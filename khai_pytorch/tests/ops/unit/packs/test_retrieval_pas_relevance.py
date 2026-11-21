# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""embedding.retrieval.v1 on PAS rows: relevance follows the PAS metadata (attributes plus accessories), not the identity.

PAS text queries name only some attributes (a negative value is a wildcard) and some accessories; a gallery image is
relevant when every named attribute equals the image's and every named accessory is among the image's. Rows without that
metadata keep the identity rule.
"""
import unittest

import numpy as np

from khai.op import tasks
from khai.op.components import ScoringContext
from support import resolved

SCORED = ScoringContext(resolved=resolved())  # the decision values a Job carries (scoring.retrieval)

GALLERY = [
    # identity, attributes, accessories, embedding
    ("g0", "z", [1, 2], [5], [0.8, 0.6]),
    ("g1", "x", [1, 3], [], [1.0, 0.0]),
    ("g2", "y", [4, 2], [5, 6], [0.0, 1.0]),
]
QUERIES = [
    # identity, text attributes (negative: wildcard), text accessories, embedding
    ("q0", "x", [1, -1], [5], [1.0, 0.0]),
    ("q1", "x", [-1, 2], [], [0.0, 1.0]),
]


def pas_rows():
    rows, vectors = [], []
    for sample_id, identity, attributes, accessories, vector in GALLERY:
        rows.append({"sample_id": sample_id, "file_name": f"{sample_id}.jpg", "identity": identity, "role": "gallery",
                     "image_attr_values": attributes, "image_accessory_ids": accessories,
                     "text_attr_values": [-1, -1], "text_accessory_ids": []})
        vectors.append(vector)
    for sample_id, identity, attributes, accessories, vector in QUERIES:
        rows.append({"sample_id": sample_id, "file_name": "g0.jpg", "identity": identity, "role": "query",
                     "image_attr_values": [9, 9], "image_accessory_ids": [],
                     "text_attr_values": attributes, "text_accessory_ids": accessories})
        vectors.append(vector)
    return rows, [{"embedding": vector} for vector in vectors]


class PasRelevanceTests(unittest.TestCase):
    def setUp(self):
        self.retrieval = tasks.get("embedding.retrieval.v1")

    def test_a_query_is_scored_against_the_images_its_pas_metadata_matches(self):
        rows, predictions = pas_rows()
        measurements = self.retrieval.score_all(rows, predictions, SCORED)
        q0, q1 = measurements[3], measurements[4]
        # q0 names attribute 1 and accessory 5: only g0 qualifies (g1 shares its identity but lacks accessory 5).
        # Ranking by cosine: g1, g0, g2 -> the only relevant image is second.
        self.assertTrue(q0["evaluable"])
        self.assertAlmostEqual(q0["average_precision"], 0.5)
        self.assertFalse(q0["recall_at_1"])
        # q1 names attribute 2: g0 and g2 qualify (its identity "x" would pick g1). Ranking: g2, g0, g1.
        self.assertAlmostEqual(q1["average_precision"], 1.0)
        self.assertTrue(q1["recall_at_1"])
        self.assertFalse(measurements[0]["evaluable"])  # a gallery-only row is not a query

    def test_the_metrics_average_the_pas_scored_queries(self):
        rows, predictions = pas_rows()
        metrics = self.retrieval.metrics(self.retrieval.score_all(rows, predictions, SCORED))
        self.assertAlmostEqual(metrics["retrieval_map"], np.mean([0.5, 1.0]))
        self.assertAlmostEqual(metrics["recall_at_1"], 0.5)

    def test_a_query_without_pas_metadata_keeps_the_identity_rule(self):
        rows, predictions = pas_rows()
        del rows[3]["text_attr_values"]  # q0 carries no PAS metadata: its relevant image is g1 (identity "x")
        measurements = self.retrieval.score_all(rows, predictions, SCORED)
        self.assertAlmostEqual(measurements[3]["average_precision"], 1.0)
        self.assertTrue(measurements[3]["recall_at_1"])


if __name__ == "__main__":
    unittest.main()
