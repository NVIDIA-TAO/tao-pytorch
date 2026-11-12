# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS prompt evidence, keeping independent captions and exclusive attributes distinct."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from khai_pytorch.config.models.siglip2.mining import (
    SigLIP2PromptBank,
    SigLIP2PromptGroup,
)
from khai.core.cv.schema.mining import PredictionEvidence, PredictionSemantics, identity

from khai_data_services.ops.methods.mining.uncertainty import PredictionGroup, score_predictions
from khai_data_services.ops.methods.mining.utils import unit_rows


class ImageEncoder(Protocol):
    """An injected image model with an explicit, fixed embedding identity."""

    embedding_space: str

    def encode_images(
        self, paths: Sequence[Path], check_cancelled: Callable[[], None]
    ) -> np.ndarray:
        """Return image embeddings in input order, checking for cancellation."""
        ...


class DualEncoder(ImageEncoder, Protocol):
    """Image/text model with learned SigLIP pair-logit parameters."""

    model_id: str
    logit_scale: float
    logit_bias: float

    def encode_texts(
        self, texts: Sequence[str], check_cancelled: Callable[[], None]
    ) -> np.ndarray:
        """Return text embeddings in input order, checking for cancellation."""
        ...


@dataclass(frozen=True)
class PredictionFeatures:
    """Image embeddings [samples, dimensions] and optional [views, samples, dimensions]."""

    values: np.ndarray
    views: np.ndarray | None = None


def _concept_logits(logits: np.ndarray, indices: Sequence[Sequence[int]]) -> np.ndarray:
    """Collapse synonymous prompts on the last axis for either base or view logits."""
    return np.stack([logits[..., columns].max(axis=-1) for columns in indices], axis=-1)


@dataclass(frozen=True)
class _ScoredGroup:
    group: SigLIP2PromptGroup
    logits: np.ndarray
    signals: Mapping[str, np.ndarray]

    def diagnostics(self, sample_index: int) -> dict[str, Any]:
        names = tuple(self.group.concepts)
        logits = self.logits[sample_index]
        return {
            "semantics": PredictionSemantics(self.group.semantics).value,
            "highest_scoring_concept": names[int(logits.argmax())],
            "concept_logits": {
                name: float(value) for name, value in zip(names, logits, strict=True)
            },
            **{name: float(values[sample_index]) for name, values in self.signals.items()},
        }


class PasPromptScorer:
    """Turn measured SigLIP pair logits into auditable, uncalibrated acquisition evidence."""

    def __init__(self, encoder: DualEncoder, bank: SigLIP2PromptBank) -> None:
        identity(encoder.model_id, "prediction model_id")
        identity(encoder.embedding_space, "prediction embedding_space")
        if (
            not np.isfinite([encoder.logit_scale, encoder.logit_bias]).all() or
            encoder.logit_scale <= 0
        ):
            raise ValueError("Encoder logit scale must be positive and scale/bias finite")
        self.encoder = encoder
        self.bank = bank.model_copy(deep=True)
        prompts = set()
        for group in bank.groups:
            for phrases in group.concepts.values():
                prompts.update(phrases)
        self.prompts = tuple(sorted(prompts))
        self._text_vectors: np.ndarray | None = None
        prompt_index = {text: index for index, text in enumerate(self.prompts)}
        self._concept_indices = {
            group.name: [
                [prompt_index[text] for text in prompts] for prompts in group.concepts.values()
            ]
            for group in bank.groups
        }
        self.context_id = self._context_id()

    def _context_id(self) -> str:
        encoder = self.encoder
        bank = self.bank
        policy = bank.uncertainty
        context = {
            "algorithm": "pas-concept-max-group-max.v1",
            "embedding_space": encoder.embedding_space,
            "logit_scale": encoder.logit_scale,
            "logit_bias": encoder.logit_bias,
            "temperature": policy.temperature,
            "weights": [policy.entropy_weight, policy.margin_weight, policy.disagreement_weight],
            "views": bank.view_names,
            "groups": [
                {
                    "name": group.name,
                    "semantics": PredictionSemantics(group.semantics).value,
                    "concepts": dict(group.concepts),
                }
                for group in bank.groups
            ],
        }
        return "sha256:" + hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()

    def _load_text_vectors(self, check: Callable[[], None]) -> np.ndarray:
        if self._text_vectors is None:
            check()
            vectors = unit_rows(self.encoder.encode_texts(self.prompts, check))
            if len(vectors) != len(self.prompts):
                raise ValueError("Text encoder returned the wrong number of rows")
            self._text_vectors = vectors
        return self._text_vectors

    def _logits(self, features: np.ndarray, text_vectors: np.ndarray) -> np.ndarray:
        if features.shape[-1] != text_vectors.shape[-1]:
            raise ValueError("Image and text embedding dimensions differ")
        similarities = np.clip(features @ text_vectors.T, -1, 1)
        return self.encoder.logit_scale * similarities + self.encoder.logit_bias

    def _view_logits(
        self, features: PredictionFeatures, text_vectors: np.ndarray, check: Callable[[], None]
    ) -> np.ndarray | None:
        if not self.bank.view_names:
            if features.views is not None:
                raise ValueError(
                    "View embeddings require explicit view identities in the prompt bank"
                )
            return None
        measured = np.asarray(features.views)
        if measured.shape != (len(self.bank.view_names), *features.values.shape):
            raise ValueError(
                "Measured view embeddings must match the bank and sample/dimension axes"
            )
        logits = []
        for view in measured:
            check()
            logits.append(self._logits(unit_rows(view), text_vectors))
        return np.stack(logits)

    def _score_group(
        self, group: SigLIP2PromptGroup, logits: np.ndarray, view_logits: np.ndarray | None
    ) -> _ScoredGroup:
        indices = self._concept_indices[group.name]
        concepts = _concept_logits(logits, indices)
        views = None if view_logits is None else _concept_logits(view_logits, indices)
        prediction = PredictionGroup(logits=concepts, semantics=group.semantics, view_logits=views)
        signals = score_predictions(prediction, self.bank.uncertainty)
        return _ScoredGroup(group=group, logits=concepts, signals=signals)

    def score(
        self, features: PredictionFeatures, check_cancelled: Callable[[], None] | None = None
    ) -> tuple[PredictionEvidence, ...]:
        """Score one bounded image batch; caller retains sample ordering and view identities."""
        check = check_cancelled or (lambda: None)
        check()
        values = unit_rows(features.values)
        text_vectors = self._load_text_vectors(check)
        logits = self._logits(values, text_vectors)
        views = self._view_logits(PredictionFeatures(values, features.views), text_vectors, check)
        predictions = []
        aggregate = np.zeros(len(values))
        for group in self.bank.groups:
            check()
            prediction = self._score_group(group, logits, views)
            predictions.append(prediction)
            aggregate = np.maximum(aggregate, prediction.signals["uncertainty"])
        return tuple(
            PredictionEvidence(
                uncertainty=float(score),
                model_id=self.encoder.model_id,
                context_id=self.context_id,
                diagnostics={
                    prediction.group.name: prediction.diagnostics(index)
                    for prediction in predictions
                },
            )
            for index, score in enumerate(aggregate)
        )
