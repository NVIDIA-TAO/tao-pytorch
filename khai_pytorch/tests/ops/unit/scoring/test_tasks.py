# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task scoring for every task profile — the ``khai_pytorch.scoring`` scorers the model stack
registers, reached through ``tasks.get(...)``'s lazy ``scorer``.

Scoring is checked against independent references: pycocotools' COCOeval for box AP. (The tasks'
gap analyzers are the data gear's — their tests live in tao-data-services; the contract/codec
tests stayed in tao-khai.)
"""
import unittest

import numpy as np
from khai.core.errors import ValidationError
from khai.op import tasks
from khai.op.components import ScoringContext
from khai.op.tasks.codecs import encode_rle
from khai_pytorch.scoring.common import (
    average_precision,
    box_area,
    box_crowd_overlap,
    box_iou,
    fraction,
    mask_crowd_overlap,
    mask_iou,
    mean,
    presence_accuracies,
)
from support import resolved

RESOLVED = SCORED = None


def setUpModule():
    """Resolve the Job's decision values when the module's tests run, not at import: resolving them
    activates the stack plug-ins (``registry.contracts``), and an import-time call would fill the
    configuration declarations while pytest is still collecting the other suites."""
    global RESOLVED, SCORED
    RESOLVED = resolved()                                # the decision values a host puts into every Job
    SCORED = ScoringContext(resolved=RESOLVED)           # scoring under the Job's protocol (COCO), profile options


class SegmentationTests(unittest.TestCase):
    def test_panoptic_matches_segments_by_class_and_ignores_void(self):
        tmap = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 0, 0], [3, 3, 0, 0]])
        pmap = np.array([[1, 1, 2, 2], [1, 5, 2, 2], [4, 4, 0, 0], [4, 4, 6, 6]])
        target = {"map": tmap.tolist(), "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 2, "class_id": 2, "isthing": False},
                                                    {"id": 3, "class_id": 1, "isthing": True}]}
        predicted = {"map": pmap, "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 2, "class_id": 2, "isthing": False},
                                               {"id": 4, "class_id": 3, "isthing": True}, {"id": 5, "class_id": 1, "isthing": True},
                                               {"id": 6, "class_id": 2, "isthing": False}]}
        panoptic = tasks.get("segmentation.panoptic.v1")
        m = panoptic.score({"image_id": 7, "file_name": "x", "target": target}, predicted)
        # Class 1: one match (IoU 3/4), a stray segment and a missed one; class 2 exact; class 3 a wrong-class
        # segment; segment 6 lies on void and is ignored.
        self.assertEqual(sum(c["fp"] for c in m["per_class"].values()), 2)
        self.assertEqual(sum(c["fn"] for c in m["per_class"].values()), 1)
        self.assertAlmostEqual(m["pq"], (.75 + 1.0) / (2 + 2 / 2 + 1 / 2))  # Per image: pooled over classes.
        metrics = panoptic.metrics([m])
        self.assertAlmostEqual(metrics["pq"], np.mean([.75 / 2, 1.0, 0.0]))  # Dataset: mean over classes.
        self.assertTrue(0 <= metrics["pq"] <= metrics["sq"] <= 1)

    def test_semantic_scores_present_classes_and_aggregates_over_the_dataset(self):
        rng = np.random.default_rng(1)
        semantic = tasks.get("segmentation.semantic.v1")
        options = {"class_ids": [0, 1, 2], "ignore_index": 255}
        rows, predictions, measurements = [], [], []
        for i in range(3):
            target = rng.integers(0, 3, (6, 7))
            target[0, 0] = 255
            predicted = np.where(rng.random((6, 7)) < .7, target, rng.integers(0, 3, (6, 7)))
            rows.append({"sample_id": f"s{i}", "file_name": "x", "target": target.tolist()})
            predictions.append({"mask": predicted})
            measurements.append(semantic.score(rows[-1], predictions[-1], ScoringContext(options=options)))
            valid = target != 255
            unions = [((target == c) | (predicted == c))[valid].sum() for c in range(3)]
            ious = [((target == c) & (predicted == c))[valid].sum() / u for c, u in enumerate(unions) if u]
            self.assertAlmostEqual(measurements[-1]["mean_iou"], np.mean(ious))
            self.assertAlmostEqual(measurements[-1]["pixel_accuracy"], (target == predicted)[valid].mean())
        totals = {c: [0, 0] for c in "012"}
        for m in measurements:
            for label, c in m["class_counts"].items():
                totals[label][0] += c["intersection"]
                totals[label][1] += c["union"]
        self.assertAlmostEqual(semantic.metrics(measurements, ScoringContext(options=options))["miou"], np.mean([i / u for i, u in totals.values()]))

    def test_instance_masks_use_coco_matching_with_crowds_ignored(self):
        instance = tasks.get("segmentation.instance.v1")
        a, b, crowd = np.zeros((10, 10), bool), np.zeros((10, 10), bool), np.zeros((10, 10), bool)
        a[0:4, 0:4], b[6:10, 6:10], crowd[0:4, 6:10] = True, True, True
        row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "mask": encode_rle(a)}, {"class_id": 1, "mask": encode_rle(b)},
                                                                {"class_id": 1, "mask": encode_rle(crowd), "iscrowd": True}]}
        near_a = a.copy()
        near_a[4, 0:4] = True  # IoU 16/20 = 0.8
        prediction = {"instances": [{"class_id": 1, "score": .9, "mask": near_a}, {"class_id": 1, "score": .8, "mask": crowd},
                                    {"class_id": 2, "score": .7, "mask": b}]}
        m = instance.score(row, prediction, SCORED)
        self.assertEqual([p["outcomes"][0] for p in m["predictions"]], [1, -1, 0])  # Match, crowd-ignored, wrong class.
        self.assertEqual(m["num_targets"], 2)
        metrics = instance.metrics([m], SCORED)
        self.assertAlmostEqual(metrics["mask_map_50"], 0.5, places=2)  # One of two class-1 objects found at precision 1.


class DetectionTests(unittest.TestCase):
    def test_grounding_scores_correctness_and_presence_accuracies(self):
        grounding = tasks.get("detection.grounding.v1")
        rows = [{"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the car", "regions": [{"bbox": [0, 0, 10, 10]}]}},
                {"image_id": 2, "file_name": "x", "grounding": {"expression_id": 0, "expression": "a dog", "regions": []}},
                {"image_id": 3, "file_name": "x", "grounding": {"expression_id": 0, "expression": "the bus", "regions": [{"bbox": [0, 0, 10, 10]}]}}]
        predictions = [{"boxes": [{"box": [1, 1, 10, 10], "score": .9}], "no_target": False},
                       {"boxes": [{"box": [0, 0, 5, 5], "score": .8}], "no_target": False},
                       {"boxes": [{"box": [20, 20, 30, 30], "score": .9}], "no_target": False}]
        measurements = grounding.score_all(rows, predictions, SCORED)
        self.assertEqual([m["correct"] for m in measurements], [True, False, False])
        metrics = grounding.metrics(measurements, SCORED)
        self.assertAlmostEqual(metrics["accuracy_50"], 1 / 3)
        self.assertEqual((metrics["target_accuracy"], metrics["no_target_accuracy"]), (1.0, 0.0))


class DepthTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.target = rng.uniform(1, 30, (8, 9))
        self.predicted = self.target * rng.uniform(.8, 1.25, (8, 9))
        self.row = {"image_id": 1, "file_name": "x", "target": self.target.tolist(), "scene": "street"}

    def test_relative_depth_aligns_inverse_depth_by_scale_and_shift(self):
        relative = tasks.get("depth.relative.v1")
        m = relative.score(self.row, {"depth": self.predicted})
        inverse = 1 / self.predicted.ravel()
        scale, shift = np.linalg.lstsq(np.stack([inverse, np.ones_like(inverse)], 1), 1 / self.target.ravel(), rcond=None)[0]
        aligned = 1 / (scale * inverse + shift)
        self.assertAlmostEqual(m["aligned_abs_rel"], np.mean(np.abs(aligned - self.target.ravel()) / self.target.ravel()))
        exact = 1 / (3.0 / self.target + 0.2)  # A scale and shift of the true inverse depth.
        self.assertAlmostEqual(relative.score(self.row, {"depth": exact})["aligned_abs_rel"], 0.0, places=9)
        self.assertTrue(relative.score(self.row, {"depth": np.ones_like(self.target)})["alignment_failed"])

    def test_stereo_aggregates_pixel_errors(self):
        stereo = tasks.get("depth.stereo.v1")
        row = {**self.row, "right_file_name": "y"}
        metrics = stereo.metrics([stereo.score(row, {"disparity": self.predicted})])
        error = np.abs(self.predicted - self.target)
        expected = {"epe": error.mean(), "d1": np.mean((error > 3) & (error > .05 * self.target)),
                    "bad_1px": np.mean(error > 1), "bad_3px": np.mean(error > 3)}
        for key, value in expected.items():
            self.assertAlmostEqual(metrics[key], value)

    def test_metric_depth_uses_the_standard_errors(self):
        m = tasks.get("depth.metric.v1").score(self.row, {"depth": self.predicted})
        t, p = self.target, self.predicted
        expected = {"abs_rel": np.mean(np.abs(p - t) / t), "rmse": np.sqrt(np.mean((p - t) ** 2)),
                    "delta1": np.mean(np.maximum(p / t, t / p) < 1.25)}
        for key, value in expected.items():
            self.assertAlmostEqual(m[key], value)
        broken = self.predicted.copy()
        broken[0, 0] = np.nan
        self.assertGreater(tasks.get("depth.metric.v1").score(self.row, {"depth": broken})["invalid_fraction"], 0)


class RetrievalTests(unittest.TestCase):
    def test_retrieval_ranks_the_whole_gallery_per_query(self):
        rng = np.random.default_rng(5)
        rows = [{"sample_id": f"s{i}", "file_name": "x", "identity": i % 3} for i in range(9)]
        rows.append({"sample_id": "g", "file_name": "x", "identity": 9, "role": "gallery"})
        embeddings = [rng.normal(size=4) + (row["identity"] if row["identity"] < 3 else 0) for row in rows]
        retrieval = tasks.get("embedding.retrieval.v1")
        measurements = retrieval.score_all(rows, [{"embedding": e} for e in embeddings], SCORED)
        unit = [e / np.linalg.norm(e) for e in embeddings]
        for i, m in enumerate(measurements[:9]):
            ranked = sorted((j for j in range(10) if j != i), key=lambda j: -float(unit[j] @ unit[i]))
            hits = np.array([rows[j]["identity"] == rows[i]["identity"] for j in ranked])
            precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
            self.assertAlmostEqual(m["average_precision"], precision[hits].mean())
            self.assertEqual(int(m["recall_at_1"]), int(hits[0]))
        self.assertFalse(measurements[9]["evaluable"])  # Gallery-only row.
        metrics = retrieval.metrics(measurements)
        self.assertAlmostEqual(metrics["retrieval_map"], np.mean([m["average_precision"] for m in measurements[:9]]))
        with self.assertRaisesRegex(ValueError, "whole gallery"):
            retrieval.score(rows[0], {"embedding": embeddings[0]})


class CommonMathTests(unittest.TestCase):
    def test_box_overlaps(self):
        self.assertAlmostEqual(box_iou([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 7)
        self.assertAlmostEqual(box_crowd_overlap([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 4)  # Share of the first box.
        self.assertEqual(box_iou([0, 0, 1, 1], [5, 5, 6, 6]), 0.0)
        for degenerate in ([0, 0, 0, 1], [0, 0, 1], [0, 0, np.inf, 1]):
            with self.subTest(box=degenerate), self.assertRaisesRegex(ValueError, "nondegenerate"):
                box_iou(degenerate, [0, 0, 1, 1])
        self.assertEqual((box_area([0, 0, 2, 3]), box_area([2, 0, 0, 3])), (6, 0))

    def test_mask_overlaps_of_empty_masks_are_zero(self):
        empty, square = np.zeros((2, 2), bool), np.ones((2, 2), bool)
        self.assertEqual((mask_iou(empty, empty), mask_crowd_overlap(empty, square)), (0.0, 0.0))
        self.assertEqual(mask_crowd_overlap(np.eye(2, dtype=bool), square), 1.0)
        with self.assertRaisesRegex(ValueError, "one resolution"):
            mask_iou(empty, np.zeros((3, 3), bool))

    def test_average_precision_edges(self):
        points = RESOLVED.coco().recall_points
        self.assertIsNone(average_precision([(0.9, 1)], 0, points))
        self.assertEqual(average_precision([(0.9, -1)], 1, points), 0.0)           # Only ignored predictions.
        self.assertEqual(average_precision([(0.9, 1), (0.1, 0)], 1, points), 1.0)  # A late false positive does not lower AP.
        self.assertAlmostEqual(average_precision([(0.9, 0), (0.1, 1)], 1, points), 0.5)

    def test_coco_scoring_uses_the_jobs_protocol_and_fails_without_one(self):
        """The COCO protocol is the Job's (``scoring.coco``): another protocol scores differently, none fails typed."""
        boxes = tasks.get("detection.boxes.v1")
        row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "box": [0, 0, 10, 10]}]}
        prediction = {"boxes": [{"class_id": 1, "box": [0, 0, 10, 8], "score": .9}]}            # IoU 0.8
        strict = resolved({"packs": {"scoring": {"coco": {"iou_thresholds": [0.9]}}}})
        loose, tight = boxes.score(row, prediction, SCORED), boxes.score(row, prediction, ScoringContext(resolved=strict))
        self.assertEqual((loose["predictions"][0]["outcomes"][0], tight["predictions"][0]["outcomes"]), (1, [0]))
        self.assertEqual(boxes.metrics([tight], ScoringContext(resolved=strict))["bbox_map"], 0.0)
        for call in (lambda: boxes.score(row, prediction), lambda: boxes.metrics([loose])):
            with self.assertRaises(ValidationError) as caught:
                call()
            self.assertEqual(caught.exception.code, "invalid_arguments")
            self.assertIn("scoring.coco", str(caught.exception))

    def test_fraction_and_mean_of_nothing_are_zero(self):
        self.assertEqual((fraction(3, 0), fraction(1, 4), mean([]), mean([1, 2])), (0.0, 0.25, 0.0, 1.5))

    def test_presence_accuracies_omit_a_side_without_expressions(self):
        self.assertEqual(presence_accuracies([{"gt_nt": False, "pred_nt": False}, {"gt_nt": False, "pred_nt": True}]), {"target": 0.5})
        self.assertEqual(presence_accuracies([{"gt_nt": True, "pred_nt": True}]), {"no_target": 1.0})
        self.assertEqual(presence_accuracies([]), {})


class ScoringBoundaryTests(unittest.TestCase):
    def test_depth_needs_valid_aligned_pixels_inside_the_range(self):
        depth = tasks.get("depth.metric.v1")
        target = np.array([[1.0, 2.0], [30.0, np.nan]])
        row = {"image_id": 1, "file_name": "x", "target": target.tolist()}
        clipped = depth.score(row, {"depth": target}, ScoringContext(options={"max_value": 10}))
        self.assertEqual((clipped["valid_pixels"], clipped["abs_rel"]), (2, 0.0))
        failures = (({"depth": np.ones((3, 3))}, {}, "equal-size"),
                    ({"depth": target}, {"min_value": 100}, "valid pixels"),
                    ({"depth": target}, {"valid_mask": [[2, 0], [0, 0]]}, "binary raster"))
        for prediction, extra, message in failures:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                depth.score({**row, **({"valid_mask": extra["valid_mask"]} if "valid_mask" in extra else {})}, prediction, ScoringContext(options={k: v for k, v in extra.items() if k != "valid_mask"}))

    def test_stereo_scores_unusable_disparities_as_penalized_outliers(self):
        stereo = tasks.get("depth.stereo.v1")
        target = np.full((2, 2), 10.0)
        predicted = target.copy()
        predicted[0, 0] = np.nan
        m = stereo.score({"image_id": 1, "file_name": "x", "right_file_name": "y", "target": target.tolist()}, {"disparity": predicted}, ScoringContext(options={"invalid_error": 50}))
        self.assertEqual((m["invalid_count"], m["epe_sum"], m["d1_count"], m["bad_1px_count"], m["bad_3px_count"]), (1, 50.0, 1, 1, 1))

    def test_panoptic_rejects_segments_that_do_not_cover_the_map_and_scores_an_empty_image_as_perfect(self):
        panoptic = tasks.get("segmentation.panoptic.v1")
        empty = {"map": [[0, 0]], "segments": []}
        self.assertEqual(panoptic.score({"image_id": 1, "file_name": "x", "target": empty}, empty)["pq"], 1.0)
        with self.assertRaisesRegex(ValueError, "uniquely cover"):
            panoptic.score({"image_id": 1, "file_name": "x", "target": {"map": [[1, 0]], "segments": []}}, empty)

    def test_panoptic_prediction_mostly_on_a_crowd_target_is_not_a_false_positive(self):
        target = {"map": [[1, 1, 2, 2]], "segments": [{"id": 1, "class_id": 1, "isthing": True},
                                                    {"id": 2, "class_id": 1, "isthing": True, "iscrowd": True}]}
        predicted = {"map": [[1, 1, 3, 3]], "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 3, "class_id": 1, "isthing": True}]}
        m = tasks.get("segmentation.panoptic.v1").score({"image_id": 1, "file_name": "x", "target": target}, predicted)
        self.assertEqual(m["per_class"], {"1": {"tp": 1, "fp": 0, "fn": 0, "iou_sum": 1.0}})

    def test_retrieval_rejects_duplicate_ids_zero_embeddings_and_datasets_without_queries(self):
        retrieval = tasks.get("embedding.retrieval.v1")
        rows = [{"sample_id": "a", "file_name": "x", "identity": 1}, {"sample_id": "b", "file_name": "x", "identity": 1}]
        with self.assertRaisesRegex(ValueError, "unique"):
            retrieval.score_all([rows[0], rows[0]], [{"embedding": [1, 0]}] * 2, SCORED)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            retrieval.score_all(rows, [{"embedding": [1, 0]}, {"embedding": [0, 0]}], SCORED)
        alone = retrieval.score_all([rows[0]], [{"embedding": [1, 0]}], SCORED)
        self.assertEqual(alone, [{"sample_id": "a", "identity": "1", "evaluable": False}])
        with self.assertRaisesRegex(ValueError, "No query"):
            retrieval.metrics(alone)
        with self.assertRaisesRegex(ValueError, "scoring.retrieval"):   # the block size is the Job's, never a default
            retrieval.score_all(rows, [{"embedding": [1, 0]}, {"embedding": [0, 1]}])

    def test_grounding_no_target_decisions(self):
        grounding = tasks.get("detection.grounding.v1")
        row = {"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "nothing", "regions": []}}
        m = grounding.score(row, {"boxes": [{"box": [0, 0, 1, 1], "score": .9}], "no_target": True}, SCORED)
        self.assertEqual((m["gt_nt"], m["pred_nt"], m["top1_iou"], m["correct"]), (True, True, 0.0, True))


if __name__ == "__main__":
    unittest.main()
