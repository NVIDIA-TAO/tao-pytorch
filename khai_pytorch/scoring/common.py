# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scorer layer's math: boxes and masks, COCO-style matching and dataset metrics.

The COCO protocol (IoU thresholds, recall points, size bins) is the Job's (``scoring.coco``: ``resolved.Coco``,
resolved by the host); matching and AP take it explicitly. Everything khai-side comes through ``khai.op.api``.
"""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from khai.op.api import COCO, Coco, Record, missing


# --- Overlaps ---------------------------------------------------------------------
def _box_areas(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Intersection, area of ``a`` and area of ``b`` for two xyxy boxes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a, b]).all() or np.any(a[2:] <= a[:2]) or np.any(b[2:] <= b[:2]):
        raise ValueError("Boxes must be finite nondegenerate xyxy coordinates")
    intersection = float(np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod())
    return intersection, float((a[2:] - a[:2]).prod()), float((b[2:] - b[:2]).prod())


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two xyxy boxes."""
    intersection, area_a, area_b = _box_areas(a, b)
    return intersection / (area_a + area_b - intersection)


def box_crowd_overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Share of box ``a`` inside box ``b``: COCO's overlap of a prediction with a crowd target."""
    intersection, area_a, _ = _box_areas(a, b)
    return intersection / area_a


def box_area(box: Sequence[float]) -> float:
    """Area of an xyxy box (0 when degenerate)."""
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def _mask_intersection(a: np.ndarray, b: np.ndarray) -> float:
    """Pixels set in both masks; raises ValueError unless they share one resolution."""
    if a.shape != b.shape:
        raise ValueError("Instance masks must share one resolution")
    return float((a & b).sum())


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks (0 when both are empty)."""
    intersection = _mask_intersection(a, b)
    return fraction(intersection, float((a | b).sum()))


def mask_crowd_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Share of mask ``a`` inside mask ``b``: COCO's overlap of a prediction with a crowd target (0 when ``a`` is empty)."""
    intersection = _mask_intersection(a, b)
    return fraction(intersection, float(a.sum()))


def fraction(part: float, whole: float) -> float:
    """``part / whole``, or 0 when ``whole`` is 0."""
    return part / whole if whole else 0.0


def mean(values: Iterable[float]) -> float:
    """Mean of ``values``, or 0 when there are none."""
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def mean_metrics(measurements: Sequence[Record], keys: Sequence[str]) -> dict[str, float]:
    """Each of ``keys`` averaged over the per-image measurements."""
    return {key: float(np.mean([m[key] for m in measurements])) for key in keys}


# --- Matching ---------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectMatcher:
    """COCO-style matching of one image's scored predictions to its targets, under the Job's COCO protocol
    (``coco``; ``under`` sets it: a matcher without one fails the Job).

    ``iou(prediction, target)`` scores a regular target and ``crowd_overlap(prediction, target)`` an ``iscrowd``
    one. With ``area`` (target -> pixels), non-crowd targets are also counted per COCO size. ``key`` names the class.
    """

    iou: Callable[[Record, Record], float]
    crowd_overlap: Callable[[Record, Record], float]
    area: Callable[[Record], float] | None = None
    key: str = "class_id"
    coco: Coco | None = None

    def under(self, coco: Coco) -> "ObjectMatcher":
        """This matcher under the COCO protocol ``coco``."""
        return replace(self, coco=coco)

    @property
    def protocol(self) -> Coco:
        """The COCO protocol this matcher runs under; a matcher without one fails the Job (``scoring.coco`` missing)."""
        if self.coco is None:
            raise missing(f"scoring.{COCO}")
        return self.coco

    def _same_class(self, prediction: Record, target: Record) -> bool:
        return prediction.get(self.key) == target.get(self.key)

    def match(self, predictions: Sequence[Record], targets: Sequence[Record]) -> tuple[list[list[int]], list[float]]:
        """Greedy matching at each of the protocol's IoU thresholds; ``predictions`` must be sorted by descending score.

        Each prediction takes the best still-unmatched non-crowd target of its class above the threshold; an
        unmatched prediction overlapping a crowd target of its class is ignored. Returns, per prediction, its
        outcome per threshold (1 TP, 0 FP, -1 ignored) and the IoU of its match at the lowest threshold.
        """
        thresholds = self.protocol.iou_thresholds
        regular = [t for t in targets if not t.get("iscrowd")]
        crowds = [t for t in targets if t.get("iscrowd")]
        table = [[self.iou(p, t) if self._same_class(p, t) else -1.0 for t in regular] for p in predictions]
        crowd_table = [[self.crowd_overlap(p, c) if self._same_class(p, c) else -1.0 for c in crowds] for p in predictions]
        outcomes = [[0] * len(thresholds) for _ in predictions]
        best_iou = [0.0] * len(predictions)
        for column, threshold in enumerate(thresholds):
            used = set()
            for row in range(len(predictions)):
                candidates = [(iou, index) for index, iou in enumerate(table[row]) if index not in used and iou >= threshold]
                if candidates:
                    iou, index = max(candidates)
                    used.add(index)
                    outcomes[row][column] = 1
                    if column == 0:
                        best_iou[row] = iou
                elif any(iou >= threshold for iou in crowd_table[row]):
                    outcomes[row][column] = -1
        return outcomes, best_iou

    def measure(self, sample_id: str, predictions: Sequence[Record], targets: Sequence[Record]) -> dict[str, Any]:
        """Per-image detection record: every prediction's score, IoU of its match and outcome per COCO threshold.

        An unmatched prediction is ``class_confused`` when it overlaps a target of another class at the protocol's
        match IoU (its first threshold).
        """
        _check_scores(predictions)
        ordered = sorted(predictions, key=lambda p: -p["score"])
        outcomes, ious = self.match(ordered, targets)
        regular = [t for t in targets if not t.get("iscrowd")]
        per_class = {}
        for t in regular:
            per_class[str(t[self.key])] = per_class.get(str(t[self.key]), 0) + 1
        measurement = {"sample_id": sample_id, "targets_per_class": per_class, "num_targets": sum(per_class.values()),
                       "predictions": [{"class_id": p[self.key], "score": float(p["score"]), "iou": iou, "outcomes": o,
                                        "class_confused": o[0] == 0 and self._confused(p, regular)}
                                       for p, o, iou in zip(ordered, outcomes, ious)]}
        if self.area is not None:
            measurement["targets_per_size"] = self._targets_per_size(regular)
        return measurement

    def _confused(self, prediction: Record, regular: Sequence[Record]) -> bool:
        """Whether ``prediction`` overlaps a target of another class at the protocol's match IoU."""
        match_iou = self.protocol.match_iou
        return any(t.get(self.key) != prediction.get(self.key) and self.iou(prediction, t) >= match_iou for t in regular)

    def _targets_per_size(self, regular: Sequence[Record]) -> dict[str, int]:
        """The non-crowd targets counted per size bin of the protocol (every bin present)."""
        sizes = {name: 0 for name, _ in self.protocol.area_ranges}
        for target in regular:
            sizes[self.protocol.object_size(self.area(target))] += 1
        return sizes


def _check_scores(predictions: Iterable[Record]) -> None:
    """Raise ValueError unless every prediction's ``score`` is a number in [0, 1]."""
    for p in predictions:
        if not isinstance(p.get("score"), (int, float)) or not 0 <= p["score"] <= 1:
            raise ValueError("Prediction scores must be probabilities")


def _on_boxes(overlap: Callable[[Sequence[float], Sequence[float]], float]) -> Callable[[Record, Record], float]:
    """An object overlap from a box overlap: compares the objects' ``box`` fields."""
    return lambda prediction, target: overlap(prediction["box"], target["box"])


BOX_MATCHER = ObjectMatcher(iou=_on_boxes(box_iou), crowd_overlap=_on_boxes(box_crowd_overlap))
SIZED_BOX_MATCHER = replace(BOX_MATCHER, area=lambda target: box_area(target["box"]))


# --- Detection metrics ------------------------------------------------------------
def average_precision(scored: Iterable[tuple[float, int]], positives: int, recall_points: int) -> float | None:
    """COCO interpolated AP at ``recall_points`` recall levels from ``[(score, outcome)]`` (outcome 1 TP, 0 FP,
    -1 ignored); None without positives.
    """
    if positives <= 0:
        return None
    kept = sorted(((score, outcome) for score, outcome in scored if outcome >= 0), key=lambda pair: -pair[0])
    if not kept:
        return 0.0
    tp = np.cumsum([outcome for _, outcome in kept])
    fp = np.cumsum([1 - outcome for _, outcome in kept])
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, recall_points)
    indices = np.searchsorted(recall, points, side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in indices]))


def detection_metrics(measurements: Iterable[Record], prefix: str, coco: Coco) -> dict[str, float]:
    """``{prefix}_map`` (mean over the protocol's IoU thresholds, 0.50:0.95 in COCO) and ``{prefix}_map_50`` (its first
    threshold) from per-image matching records.
    """
    positives, scored = {}, {}
    for m in measurements:
        for label, count in m["targets_per_class"].items():
            positives[label] = positives.get(label, 0) + count
        for p in m["predictions"]:
            scored.setdefault(str(p["class_id"]), []).append((p["score"], p["outcomes"]))
    per_threshold = []
    for column in range(len(coco.iou_thresholds)):
        values = [average_precision([(s, o[column]) for s, o in scored.get(label, [])], count, coco.recall_points)
                  for label, count in positives.items() if count > 0]
        per_threshold.append(float(np.mean(values)) if values else 0.0)
    return {f"{prefix}_map": float(np.mean(per_threshold)), f"{prefix}_map_50": per_threshold[0]}


def presence_accuracies(measurements: Sequence[Record]) -> dict[str, float]:
    """How often the target-presence decision (``pred_nt``) is right, split by ground truth (``gt_nt``).

    ``target``: expressions with a target predicted to have one; ``no_target``: expressions without a target predicted
    to have none. A side with no expressions is omitted.
    """
    present = [m for m in measurements if not m["gt_nt"]]
    absent = [m for m in measurements if m["gt_nt"]]
    values = {}
    if present:
        values["target"] = sum(not m["pred_nt"] for m in present) / len(present)
    if absent:
        values["no_target"] = sum(m["pred_nt"] for m in absent) / len(absent)
    return values
