# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The request and result contracts of the components this repository's image runs for the model
gear: the student search and the Pareto pick (decisions), distillation, student scoring and
quantization (Jobs). tao-khai holds none of them: ``gear/components.yaml`` carries their JSON
Schemas to the host (``scripts/make_components.py`` generates it from ``CONTRACTS``),
and the ops read the classes here.

Two contracts these components share with others stay tao-khai's
(``khai.core.cv.schema.components``): ``GearRequest``, the open request of a component whose
request is not typed yet, and ``DeploymentCheck``, the result of a ``measure`` Job, which the
deploy image's compiled-engine measure Job also returns. Checkpoint timing has the separate
``checkpoint.measure`` identity here. The base operations' contracts also live here; their nested
``AnalysisRequest`` and ``Selection`` stay shared because the data image reads and writes them.

A kind is the display text of a component (``ComponentDescriptor.kind``); tao-khai lists only its
own kinds.
"""

from pathlib import Path
from typing import Any, Literal

from khai.core.cv.api import Document, Object, OpenDocument, OverrideSpec, Ref, Text, Versioned
from khai.core.cv.api import AnalysisRequest, DeploymentCheck, Exported, GearRequest, Ids, Selection
from khai.core.cv.api import CALIBRATED_PRECISIONS, Calibration
from khai.core.cv.api import Exclusions, SampleIdentity
from khai.core.cv.api import json_schema
from khai.core.cv.api import Precision, QuantizedPrecision, Role
from pydantic import ConfigDict, Field, model_validator

# A mutable default below is deliberate (noqa RUF012): pydantic copies it per instance, and the
# JSON Schema carries the default, which a default factory would drop.
CHECKPOINT_MEASURER = "checkpoint-measurer"
STUDENT_SEARCHER = "student-searcher"
DISTILLER = "distiller"
STUDENT_EVALUATOR = "student-evaluator"
PARETO_SELECTOR = "pareto-selector"
QUANTIZER = "quantizer"


class PredictRequest(Versioned):
    """The ``inferencer`` request: predict with a checkpoint on a dataset."""

    checkpoint: Ref
    dataset: Ref
    scoring: Object | None = None
    round: int | None = None  # the DEFT round; the analysis request carries it as ``iteration``


class PredictResult(Versioned):
    """The ``inferencer`` result: the predictions and the analyzer request built from them."""

    analysis_request: AnalysisRequest
    predictions: Ref
    assets: list[Ref]
    provenance: Object


class EvaluateRequest(Versioned):
    """The ``evaluator`` request: score a checkpoint on the proxy or the benchmark dataset."""

    checkpoint: Ref
    dataset: Ref
    dataset_role: Literal[Role.PROXY.value, Role.BENCHMARK.value]
    scoring: Object | None = None
    round: int | None = None  # the DEFT round; the proxy's analysis request carries it as ``iteration``


class EvaluationResult(Versioned):
    """The ``evaluator`` result: the task's metrics under its protocol, with the predictions and the model's
    embedding of each row (``embeddings``: always present, null when the model's predictions are not embeddings).
    On the proxy it also carries the gap analyzer's request (records by reference: its context's dataset and
    predictions), so a round analyzes and mines from this evaluation without scoring the proxy again.
    """

    metrics: dict[str, float]
    protocol: str
    predictions: Ref
    assets: list[Ref]
    provenance: Object
    analysis_request: AnalysisRequest | None = None
    embeddings: Ref | None


_ONE_TRAINING_SOURCE = {
    "oneOf": [
        {"required": ["training"], "not": {"anyOf": [{"required": ["pool"]}, {"required": ["selection"]}]}},
        {"required": ["pool", "selection"], "not": {"required": ["training"]}},
    ]
}


class TrainRequest(Versioned):
    """The ``trainer`` request: train from ``checkpoint``, validating on ``validation``. Its data is either
    ``pool`` + ``selection`` (DEFT: a mined selection) or ``training`` (the train workflow), never both and
    never neither; the published JSON Schema says the same (``oneOf``).
    """

    model_config = ConfigDict(json_schema_extra=_ONE_TRAINING_SOURCE)

    checkpoint: Ref
    validation: Ref
    pool: Ref | None = None
    selection: Selection | None = None
    training: Ref | None = None
    epochs: int | None = Field(None, ge=1)
    hyperparameters: Object | None = None
    overrides: dict[str, OverrideSpec] | None = None  # pack slots replaced for this Job

    @model_validator(mode="after")
    def _one_training_source(self) -> "TrainRequest":
        """``training``, or ``pool`` together with ``selection``; ``ValueError`` for anything else."""
        selected = self.pool is not None and self.selection is not None
        partial = (self.pool is None) != (self.selection is None)
        if partial or selected == (self.training is not None):
            raise ValueError("give either training, or pool together with selection")
        return self


class TrainResult(Versioned):
    """The ``trainer`` result: the trained checkpoint and the sample ids it trained on, and the trainer's
    own files it kept (``artifacts``: file name -> reference, such as its training log and resume state).
    """

    checkpoint: Ref
    trained_sample_ids: Ids
    provenance: Object
    artifacts: dict[Text, Ref] = {}


class ExportRequest(Versioned):
    """The ``exporter`` request (a binding's ``export.<model>``): export ``checkpoint`` (quantized or not) as
    ONNX graphs with ``export.json`` (``khai.export.v1``). ``precision``, when given, is the precision the
    exported graphs must carry; a checkpoint at another one is refused.
    """

    checkpoint: Ref
    precision: Precision | None = None  # the deployment's when the model exports at it


BASE_CONTRACTS = {
    "predict": (PredictRequest, PredictResult),
    "infer": (PredictRequest, PredictResult),
    "evaluate": (EvaluateRequest, EvaluationResult),
    "train": (TrainRequest, TrainResult),
    "export": (ExportRequest, Exported),
}


class StudentEntry(OpenDocument):
    """One student in a model-gear result, by ``id``."""

    id: Text


class StudentProposal(OpenDocument):
    """The ``student-searcher`` result: the students to try."""

    students: list[StudentEntry]


class Distilled(OpenDocument):
    """The ``distiller`` result: the distilled ``students``, or the one distilled ``student``."""

    students: list[StudentEntry] | None = None
    student: Ref | None = None


class StudentScores(OpenDocument):
    """The ``student-evaluator`` result: each student's scores."""

    scores: list[StudentEntry]


class ParetoChoice(OpenDocument):
    """The ``pareto-selector`` result: the front, whether it still improves, the chosen student and whether
    its guards hold.
    """

    front: list
    improved: bool
    chosen: str | None = None
    student: Object | None = None
    guards_hold: bool | None = None


class QuantizeRequest(Versioned):
    """The ``quantizer`` request: quantize ``checkpoint`` of the bound model (``model``, ``pack`` and its
    ``config``, so the worker can load it) to ``precision`` with the resolved quantize method (the Job's
    options), calibrating INT8 / FP8 on ``calibration`` (a dataset of role ``calibration_role``).
    """

    model: Text
    pack: str  # the pack directory, or "" for the image's built-in pack of ``model``
    config: Object = {}  # noqa: RUF012
    checkpoint: Ref
    precision: QuantizedPrecision
    calibration: Ref | None = None
    calibration_role: Role | None = None

    @model_validator(mode="after")
    def _calibration(self) -> "QuantizeRequest":
        """INT8 / FP8 name their calibration dataset and its role; FP16 names neither."""
        calibrated = self.precision in CALIBRATED_PRECISIONS
        given = self.calibration is not None and self.calibration_role is not None
        if calibrated and not given:
            raise ValueError(f"{self.precision} quantization needs calibration and calibration_role")
        if not calibrated and (self.calibration is not None or self.calibration_role is not None):
            raise ValueError(f"{self.precision} quantization is not calibrated")
        return self


class Quantized(Versioned):
    """The ``quantizer`` result: the quantized checkpoint (weights with the quantizer state,
    ``ArtifactSchema.QUANTIZED_CHECKPOINT``), how it was quantized and the modules left unquantized.
    """

    checkpoint: Ref
    precision: QuantizedPrecision
    method: Text  # the quantize method that produced it, by the name its image registered
    excluded: list[Text] = []  # noqa: RUF012  (module-name patterns left unquantized)
    calibration: Calibration | None = None
    provenance: Object

    @model_validator(mode="after")
    def _calibrated(self) -> "Quantized":
        """INT8 / FP8 report their calibration; FP16 has none."""
        if (self.precision in CALIBRATED_PRECISIONS) != (self.calibration is not None):
            raise ValueError("calibration is reported exactly for int8 / fp8")
        return self


# kind -> its (request, result) classes
CONTRACTS = {
    CHECKPOINT_MEASURER: (GearRequest, DeploymentCheck),
    STUDENT_SEARCHER: (GearRequest, StudentProposal),
    DISTILLER: (GearRequest, Distilled),
    STUDENT_EVALUATOR: (GearRequest, StudentScores),
    PARETO_SELECTOR: (GearRequest, ParetoChoice),
    QUANTIZER: (QuantizeRequest, Quantized),
}


def schemas(kind: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(request, result) JSON Schemas of a kind of ``CONTRACTS`` (fresh copies); ``ValueError``
    naming a kind that has no contract here.
    """
    if kind not in CONTRACTS:
        raise ValueError(f"No contract for component kind {kind!r}; the kinds are {sorted(CONTRACTS)}")
    request, result = CONTRACTS[kind]
    return json_schema(request), json_schema(result)


class ImageSample(Document):
    """One locally staged image and view paths, resolved before worker invocation."""

    identity: SampleIdentity
    path: Path
    views: tuple[Path, ...] = ()


class ImageMiningRequest(Versioned):
    """Staged pool and explicitly selected failure seeds; no automatic failure discovery."""

    schema_version: Literal[1] = 1
    pool: list[ImageSample]
    failure_queries: list[ImageSample]
    exclusions: Exclusions = Field(default_factory=Exclusions)
