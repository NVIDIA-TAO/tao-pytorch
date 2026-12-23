# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.panoptic.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from khai.op.api import Record, Scorer, ScoringContext, load_array, task_profile_of

from khai_pytorch.scoring.common import mean

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/segmentation/panoptic.yaml

MATCH_IOU = TASK_PROFILE.protocol_params["match_iou"]   # a match needs IoU above this, which makes every match unique
MAX_IGNORED_SHARE = TASK_PROFILE.protocol_params["max_ignored_share"]   # an unmatched segment mostly on void or crowd pixels is not a false positive


def _empty_counts() -> dict[str, Any]:
    """One class's zeroed counts: matched (tp), spurious (fp), missed (fn) segments and the matched IoU sum."""
    return {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0}


@dataclass(frozen=True)
class _SegmentMaps:
    """One image's target and predicted segment-id rasters and the void id."""

    target: np.ndarray
    predicted: np.ndarray
    void: int

    def check(self, target_segments: Sequence[Record], predicted_segments: Sequence[Record]) -> None:
        """Raise ValueError unless both maps are equal-size 2-D rasters whose listed segment ids are unique, never
        void, and exactly the ids of their non-void pixels.
        """
        if self.target.shape != self.predicted.shape or self.target.ndim != 2:
            raise ValueError("Panoptic maps must be equal-size 2-D segment-id rasters")
        for raster, segments in ((self.target, target_segments), (self.predicted, predicted_segments)):
            ids = [s["id"] for s in segments]
            if len(set(ids)) != len(ids) or self.void in ids or set(np.unique(raster).tolist()) - {self.void} != set(ids):
                raise ValueError("Panoptic segment ids must uniquely cover all non-void pixels")

    def match(self, targets: Sequence[Record], predictions: Sequence[Record]) -> tuple[dict[int, float], set[int]]:
        """Matches of ``targets`` to unused predictions of the same class and kind: target id -> IoU, and the matched
        prediction ids. Void pixels a prediction covers do not count in the union.
        """
        matches, used = {}, set()
        for t in targets:
            target_mask = self.target == t["id"]
            for p in predictions:
                if p["class_id"] != t["class_id"] or p["isthing"] != t["isthing"] or p["id"] in used:
                    continue
                predicted_mask = self.predicted == p["id"]
                union = int((target_mask | predicted_mask).sum()) - int((predicted_mask & (self.target == self.void)).sum())
                iou = float((target_mask & predicted_mask).sum() / union) if union else 0.0
                if iou > MATCH_IOU:
                    matches[t["id"]] = iou
                    used.add(p["id"])
                    break
        return matches, used

    def ignored_share(self, predicted_id: int, crowd_ids: Sequence[int]) -> float:
        """Share of a predicted segment on void pixels or on the given crowd target segments."""
        predicted_mask = self.predicted == predicted_id
        ignored = (self.target == self.void) | np.isin(self.target, crowd_ids)
        return (predicted_mask & ignored).sum() / predicted_mask.sum()


def _class_counts(maps: _SegmentMaps, targets: Sequence[Record], predictions: Sequence[Record]) -> dict[str, dict[str, Any]]:
    """Per class: matched segments (tp) and their summed IoU, missed targets (fn) and spurious predictions (fp)."""
    per_class = {}

    def counts(label: Any) -> dict[str, Any]:
        return per_class.setdefault(str(label), _empty_counts())
    regular = [t for t in targets if not t.get("iscrowd")]
    matches, used = maps.match(regular, predictions)
    for t in regular:
        if t["id"] in matches:
            counts(t["class_id"])["tp"] += 1
            counts(t["class_id"])["iou_sum"] += matches[t["id"]]
    for t in regular:
        if t["id"] not in matches:
            counts(t["class_id"])["fn"] += 1
    for p in predictions:
        if p["id"] in used:
            continue
        crowds = [t["id"] for t in targets if t.get("iscrowd") and t["class_id"] == p["class_id"]]
        if maps.ignored_share(p["id"], crowds) <= MAX_IGNORED_SHARE:
            counts(p["class_id"])["fp"] += 1
    return per_class


class PanopticSegmentationScorer(Scorer):
    """segmentation.panoptic.v1: per-class segment matching per image; PQ, SQ and RQ averaged over the classes."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image's per-class matches (tp, fp, fn, summed IoU), its PQ and its target classes and segment types."""
        root, options = context.root, context.options
        void = self.options(options)["void_id"]
        target = row["target"]
        maps = _SegmentMaps(load_array(target["map"], root), load_array(prediction["map"], root), void)
        maps.check(target["segments"], prediction["segments"])
        per_class = _class_counts(maps, target["segments"], prediction["segments"])
        tp = sum(c["tp"] for c in per_class.values())
        denominator = tp + 0.5 * sum(c["fp"] + c["fn"] for c in per_class.values())
        regular = [t for t in target["segments"] if not t.get("iscrowd")]
        return {"sample_id": self.sample_id(row), "per_class": per_class,
                "pq": sum(c["iou_sum"] for c in per_class.values()) / denominator if denominator else 1.0,
                "target_classes": sorted({str(t["class_id"]) for t in regular}),
                "target_types": sorted({"thing" if t["isthing"] else "stuff" for t in regular})}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``pq``, ``sq`` and ``rq``: per-class counts summed over the images, then averaged over the classes."""
        totals = {}
        for m in measurements:
            for label, c in m["per_class"].items():
                total = totals.setdefault(label, _empty_counts())
                for key in total:
                    total[key] += c[key]
        pq, sq, rq = [], [], []
        for c in totals.values():
            denominator = c["tp"] + 0.5 * c["fp"] + 0.5 * c["fn"]
            if denominator:
                pq.append(c["iou_sum"] / denominator)
                sq.append(c["iou_sum"] / c["tp"] if c["tp"] else 0.0)
                rq.append(c["tp"] / denominator)
        return {"pq": mean(pq), "sq": mean(sq), "rq": mean(rq)}
