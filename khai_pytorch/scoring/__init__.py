# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task scorers (DESIGN §7e): the shared evaluation every model of a task is measured with.

One ``Scorer`` subclass per task profile — ``score`` per sample, ``metrics`` per dataset — moved
out of ``khai.op.tasks`` into the model gear, the only image that scores. A scorer reaches khai
only through ``khai.op.api`` and the shared math of ``common.py``; the model plug-in registers
``SCORERS`` under ``plugins.registries().scorers`` and a ``Task`` resolves its scorer from there.
"""
from khai_pytorch.scoring.depth.metric import MetricDepthScorer
from khai_pytorch.scoring.depth.relative import RelativeDepthScorer
from khai_pytorch.scoring.depth.stereo import StereoDepthScorer
from khai_pytorch.scoring.detection.boxes import BoxDetectionScorer
from khai_pytorch.scoring.detection.grounding import PhraseGroundingScorer
from khai_pytorch.scoring.embedding.retrieval import RetrievalScorer
from khai_pytorch.scoring.segmentation.instance import InstanceSegmentationScorer
from khai_pytorch.scoring.segmentation.panoptic import PanopticSegmentationScorer
from khai_pytorch.scoring.segmentation.referring import ReferringSegmentationScorer
from khai_pytorch.scoring.segmentation.semantic import SemanticSegmentationScorer

SCORERS = {
    "segmentation.semantic.v1": SemanticSegmentationScorer,
    "segmentation.referring.v1": ReferringSegmentationScorer,
    "segmentation.instance.v1": InstanceSegmentationScorer,
    "segmentation.panoptic.v1": PanopticSegmentationScorer,
    "detection.boxes.v1": BoxDetectionScorer,
    "detection.grounding.v1": PhraseGroundingScorer,
    "depth.metric.v1": MetricDepthScorer,
    "depth.relative.v1": RelativeDepthScorer,
    "depth.stereo.v1": StereoDepthScorer,
    "embedding.retrieval.v1": RetrievalScorer,
}
