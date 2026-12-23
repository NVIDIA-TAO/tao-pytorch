# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The published scorer bundle scores byte-identically to the installed scorers.

``khai.op.scorer_bundle.build_bundle`` packs this stack's ``khai_pytorch.scoring`` package into the
``khai/scorer-bundle@1`` document describe publishes; ``load_scorer`` imports a scorer from it in
memory (``khai_bundle_<sha256[:16]>``). This suite scores the same fixture rows with both — the
bundle scorer and ``khai_pytorch.scoring``'s — and asserts identical measurements and metrics for
boxes, semantic segmentation and retrieval, and that the installed package's bundle digest is the
one describe publishes.
"""

import unittest

import numpy as np
from khai.core.cv.schema.scorers import scorer_bundle_digest
from khai.op import scorer_bundle, tasks
from khai.op.components import ScoringContext
from khai_pytorch.scoring import SCORERS
from support import resolved

RESOLVED = SCORED = BUNDLE = SHA = None


def setUpModule():
    """Build the bundle once (``plugins.active()``'s registered scorers) and resolve the Job's
    decision values, like ``test_tasks``."""
    global RESOLVED, SCORED, BUNDLE, SHA
    RESOLVED = resolved()
    SCORED = ScoringContext(resolved=RESOLVED)
    bundles = scorer_bundle.build_bundle("khai_pytorch.scoring")
    BUNDLE = bundles["khai_pytorch.scoring"]
    SHA = scorer_bundle_digest(BUNDLE)


def bundled_scorer(task_id):
    """The bundle's ``Scorer`` for ``task_id``, constructed on the installed contract."""
    cls = scorer_bundle.load_scorer(BUNDLE, SHA, task_id)
    return cls(tasks.get(task_id).contract)


def installed_scorer(task_id):
    return SCORERS[task_id](tasks.get(task_id).contract)


class ParityTests(unittest.TestCase):
    def test_the_installed_package_builds_the_published_digest(self):
        self.assertEqual(scorer_bundle.installed_digest(), SHA)
        self.assertEqual(set(BUNDLE.entries), set(SCORERS))
        for task_id, entry in BUNDLE.entries.items():
            cls = SCORERS[task_id]
            self.assertEqual(
                entry, f"{cls.__module__.removeprefix('khai_pytorch.scoring.')}:{cls.__qualname__}")

    def test_boxes_score_identically_from_the_bundle(self):
        rows = [{"image_id": 1, "file_name": "x",
                 "annotations": [{"class_id": 1, "box": [0, 0, 10, 10]},
                                 {"class_id": 2, "box": [20, 20, 30, 30]}]},
                {"image_id": 2, "file_name": "y",
                 "annotations": [{"class_id": 1, "box": [5, 5, 10, 10]}]}]
        predictions = [{"boxes": [{"class_id": 1, "box": [0, 0, 10, 10], "score": .9},
                                  {"class_id": 2, "box": [20, 20, 29, 29], "score": .8}]},
                       {"boxes": [{"class_id": 1, "box": [30, 30, 35, 35], "score": .7}]}]
        expected = installed_scorer("detection.boxes.v1").score_all(rows, predictions, SCORED)
        got = bundled_scorer("detection.boxes.v1").score_all(rows, predictions, SCORED)
        self.assertEqual(got, expected)
        for scorer in (installed_scorer, bundled_scorer):
            self.assertEqual(
                scorer("detection.boxes.v1").metrics(got, SCORED),
                installed_scorer("detection.boxes.v1").metrics(expected, SCORED))

    def test_semantic_scores_identically_from_the_bundle(self):
        target = np.array([[1, 1, 0], [1, 0, 0]])
        predicted = np.array([[1, 0, 0], [1, 1, 0]])
        rows = [{"sample_id": "s", "file_name": "x", "target": target.tolist()}]
        predictions = [{"mask": predicted.tolist()}]
        context = ScoringContext(options={"class_ids": [0, 1, 2], "ignore_index": 255},
                                 resolved=RESOLVED)
        expected = installed_scorer("segmentation.semantic.v1").score_all(rows, predictions, context)
        got = bundled_scorer("segmentation.semantic.v1").score_all(rows, predictions, context)
        self.assertEqual(got, expected)
        self.assertEqual(
            bundled_scorer("segmentation.semantic.v1").metrics(got, context),
            installed_scorer("segmentation.semantic.v1").metrics(expected, context))

    def test_retrieval_scores_identically_from_the_bundle(self):
        rng = np.random.default_rng(3)
        rows = [{"sample_id": f"s{i}", "file_name": "x", "identity": i % 3} for i in range(9)]
        rows.append({"sample_id": "g", "file_name": "x", "identity": 9, "role": "gallery"})
        embeddings = [rng.normal(size=4) + (row["identity"] if row["identity"] < 3 else 0)
                      for row in rows]
        predictions = [{"embedding": e.tolist()} for e in embeddings]
        expected = installed_scorer("embedding.retrieval.v1").score_all(rows, predictions, SCORED)
        got = bundled_scorer("embedding.retrieval.v1").score_all(rows, predictions, SCORED)
        self.assertEqual(got, expected)
        self.assertEqual(
            bundled_scorer("embedding.retrieval.v1").metrics(got, SCORED),
            installed_scorer("embedding.retrieval.v1").metrics(expected, SCORED))
