# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.semantic.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
from khai.op.api import Record, Scorer, ScoringContext, load_array, task_profile_of

from khai_pytorch.scoring.common import mean

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/segmentation/semantic.yaml


def _main_confusion(wrong: np.ndarray, classes: Sequence[int]) -> dict[str, int] | None:
    """The evaluated class most of a target class's wrongly predicted pixels (``wrong``) went to, if any."""
    wrong = wrong[np.isin(wrong, classes)]
    if not wrong.size:
        return None
    values, pixels = np.unique(wrong, return_counts=True)
    return {"class": int(values[pixels.argmax()]), "pixels": int(pixels.max())}


class SemanticSegmentationScorer(Scorer):
    """segmentation.semantic.v1: per-class pixel IoU over the evaluated classes; mIoU and pixel accuracy."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image's per-class intersection / union counts, main confusions, mean IoU and pixel accuracy (ignored
        pixels excluded).
        """
        root, options = context.root, context.options
        options = self.options(options)
        classes, ignore = options["class_ids"], options["ignore_index"]
        if ignore in classes:
            raise ValueError("ignore_index must not be an evaluated class id")
        target = load_array(row["target"], root)
        predicted = load_array(prediction["mask"], root)
        if target.ndim != 2 or target.shape != predicted.shape:
            raise ValueError("Semantic target and prediction must be equal-size 2-D class rasters")
        valid = target != ignore
        if not valid.any() or not np.isin(target[valid], classes).all():
            raise ValueError("Semantic targets need valid pixels with labels in the class vocabulary")
        counts, ious, confusions = {}, [], {}
        for label in classes:
            t, p = (target == label) & valid, (predicted == label) & valid
            intersection, union = int((t & p).sum()), int((t | p).sum())
            if union:
                counts[str(label)] = {"intersection": intersection, "union": union, "target": int(t.sum())}
                ious.append(intersection / union)
            confusion = _main_confusion(predicted[t & ~p], classes)
            if confusion:
                confusions[str(label)] = confusion
        correct = int((target[valid] == predicted[valid]).sum())
        return {"sample_id": self.sample_id(row), "class_counts": counts, "confusions": confusions, "mean_iou": mean(ious),
                "valid_pixels": int(valid.sum()), "correct_pixels": correct, "pixel_accuracy": correct / int(valid.sum())}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``miou`` (per-class counts summed over the images) and ``pixel_accuracy`` over all valid pixels."""
        totals = {}
        for m in measurements:
            for label, c in m["class_counts"].items():
                total = totals.setdefault(label, [0, 0])
                total[0] += c["intersection"]
                total[1] += c["union"]
        ious = [i / u for i, u in totals.values() if u]
        return {"miou": mean(ious),
                "pixel_accuracy": sum(m["correct_pixels"] for m in measurements) / sum(m["valid_pixels"] for m in measurements)}
