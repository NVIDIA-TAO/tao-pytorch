# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``embedding.retrieval.v1`` scoring option ``trace_depth``: a measurement also names the ranking when asked, and is
unchanged when not."""
import unittest

from khai.op import tasks
from khai.op.context import ScoringContext
from support import resolved

RETRIEVAL = tasks.get("embedding.retrieval.v1")
SCORED = ScoringContext(resolved=resolved())            # the decision values a Job carries (scoring.retrieval)
KEYS = {"sample_id", "identity", "evaluable", "average_precision", "recall_at_1", "recall_at_5", "margin", "nearest_identity"}


def identity_dataset():
    rows = [{"sample_id": s, "file_name": f"{s}.jpg", "identity": i} for s, i in (("a", 1), ("b", 1), ("c", 2), ("d", 2))]
    vectors = {"a": [1, 0], "b": [0.9, 0.2], "c": [0, 1], "d": [0.2, 0.9]}
    return rows, [{"embedding": vectors[row["sample_id"]]} for row in rows]


def pas_dataset():
    gallery = [{"sample_id": f"g{i}", "role": "gallery", "file_name": f"g{i}.jpg", "identity": f"id{i}", "image_attr_values": a,
                "image_accessory_ids": []} for i, a in enumerate(([1, 1], [2, 1], [1, 2], [2, 2]))]
    query = {"sample_id": "q", "role": "query", "file_name": "q.jpg", "identity": "id3", "text_attr_values": [2, 2],
             "text_accessory_ids": []}
    vectors = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.9, 0.1, 0, 0.4]]   # the query is nearest g0, wrong
    return gallery + [query], [{"embedding": v} for v in vectors]


def scored(rows, predictions, depth):
    options = RETRIEVAL.options({"trace_depth": depth})
    return RETRIEVAL.score_all(rows, predictions, ScoringContext(options=options, resolved=resolved()))


class RankingTraceTests(unittest.TestCase):
    def test_without_the_option_a_measurement_is_exactly_what_it_was(self):
        rows, predictions = identity_dataset()
        for context in (SCORED, ScoringContext(options=RETRIEVAL.options(None), resolved=resolved())):
            for measurement in RETRIEVAL.score_all(rows, predictions, context):
                self.assertEqual(set(measurement), KEYS)

    def test_the_ranking_is_named_nearest_first_and_relevant_items_in_ranking_order(self):
        rows, predictions = identity_dataset()
        measurement = scored(rows, predictions, 3)[0]            # query a: nearest b (same identity), then d, then c
        self.assertEqual(measurement["top_ids"], ["b", "d", "c"])
        self.assertEqual(measurement["gt_ids"], ["b"])           # b is the only item of identity 1 besides a itself
        self.assertEqual({k: v for k, v in measurement.items() if k in KEYS},
                        {k: v for k, v in RETRIEVAL.score_all(rows, predictions, SCORED)[0].items()})

    def test_the_depth_limits_both_lists(self):
        rows, predictions = identity_dataset()
        self.assertEqual(scored(rows, predictions, 1)[2]["top_ids"], ["d"])
        self.assertEqual(len(scored(rows, predictions, 2)[0]["top_ids"]), 2)

    def test_pas_attribute_relevance_names_the_best_ranked_correct_answer_of_a_failed_query(self):
        rows, predictions = pas_dataset()
        query = scored(rows, predictions, 4)[-1]
        self.assertFalse(query["recall_at_1"])
        self.assertEqual(query["top_ids"][0], "g0")              # the model's first choice violates the query
        self.assertEqual(query["gt_ids"], ["g3"])                # g3 alone carries both requested attributes

    def test_rows_that_are_not_evaluable_carry_no_ranking(self):
        rows, predictions = pas_dataset()
        for measurement in scored(rows, predictions, 4)[:-1]:    # gallery-only rows
            self.assertEqual(measurement, {"sample_id": measurement["sample_id"], "identity": measurement["identity"],
                                           "evaluable": False})

    def test_a_negative_or_non_integer_depth_is_refused(self):
        for bad in (-1, 1.5, "3"):
            with self.assertRaises(ValueError):
                RETRIEVAL.options({"trace_depth": bad})


if __name__ == "__main__":
    unittest.main()
