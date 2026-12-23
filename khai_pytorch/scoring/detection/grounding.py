# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""detection.grounding.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

from khai.op.api import (
    Record,
    Scorer,
    ScoringContext,
    expression_sample_id,
    task_profile_of,
    top_box,
)

from khai_pytorch.scoring.common import (
    BOX_MATCHER,
    box_iou,
    detection_metrics,
    presence_accuracies,
)

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/detection/grounding.yaml

ACCURACY_IOU = TASK_PROFILE.protocol_params["accuracy_iou"]   # accuracy_50: the top box must reach this IoU with a referred region


class PhraseGroundingScorer(Scorer):
    """detection.grounding.v1: per expression, the top box's accuracy, the presence decision and box matching."""
    def sample_id(self, row: Record) -> str:
        """``<image_id>:<expression_id>:<sent_id>`` for an expression row, else the row's own sample id."""
        return expression_sample_id(row, self.id)

    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """The class-agnostic matching record plus the top box's hit at ``ACCURACY_IOU``."""
        regions = [{"class_id": 0, "box": r["bbox"]} for r in row["grounding"]["regions"]]
        boxes = [{"class_id": 0, "box": b["box"], "score": b["score"]} for b in prediction.get("boxes", [])]
        matching = BOX_MATCHER.under(context.resolved.coco()).measure(self.sample_id(row), boxes, regions)
        no_target = not regions
        predicted_no_target = bool(prediction.get("no_target")) or not boxes
        top = top_box(prediction)
        top1_iou = max((box_iou(top["box"], r["box"]) for r in regions), default=0.0) if top else 0.0
        correct = no_target == predicted_no_target and (no_target or top1_iou >= ACCURACY_IOU)
        return {**matching, "gt_nt": no_target, "pred_nt": predicted_no_target, "top1_iou": top1_iou, "correct": correct}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``accuracy_50``, ``grounding_map_50`` and the presence accuracies ``target_accuracy`` /
        ``no_target_accuracy`` (each when its side occurs).
        """
        values = {"accuracy_50": sum(m["correct"] for m in measurements) / len(measurements),
                  "grounding_map_50": detection_metrics(measurements, "grounding", context.resolved.coco())["grounding_map_50"]}
        return {**values, **{f"{side}_accuracy": value for side, value in presence_accuracies(measurements).items()}}
