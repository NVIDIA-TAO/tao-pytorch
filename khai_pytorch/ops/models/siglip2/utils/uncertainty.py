# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-independent predictive uncertainty for exclusive and independent outcomes.

SigLIP pair logits are independent match scores. A softmax is justified only
inside a caller-declared mutually exclusive attribute group. Neither score is
a calibrated probability of model error. Multiple views can expose instability.

This is the scoring half of hybrid mining: it runs with the model, and its result travels to the
selection as ``PredictionEvidence`` in the mining scores (``khai.op.mining``). ``unit_rows``
normalizes the embedding matrices the scores are computed from.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from khai_pytorch.config.common.scoring import PredictionSemantics, UncertaintyPolicy


def unit_rows(matrix: ArrayLike) -> np.ndarray:
    """Validate and normalize a matrix of embeddings, preserving an empty sample axis."""
    if np.iscomplexobj(matrix):
        raise ValueError("Complex embeddings are unsupported")
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("Expected an embedding matrix with a nonempty feature axis")
    if not len(values):
        return values
    scales = np.max(np.abs(values), axis=1, keepdims=True)
    if not np.isfinite(values).all() or (scales == 0).any():
        raise ValueError("Embeddings must be finite, nonempty, nonzero vectors")
    scaled = values / scales
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


@dataclass(frozen=True)
class PredictionGroup:
    """Scores [samples, concepts], optionally [views, samples, concepts]."""

    logits: np.ndarray
    semantics: PredictionSemantics
    view_logits: np.ndarray | None = None


def distribution_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Compute entropy along the last axis, treating zero probability as zero contribution."""
    terms = np.zeros_like(probabilities)
    np.log(probabilities, out=terms, where=probabilities > 0)
    return -np.sum(probabilities * terms, axis=-1)


def prediction_probabilities(logits: np.ndarray, semantics: PredictionSemantics) -> np.ndarray:
    """Convert logits to exclusive softmax or independent sigmoid probabilities."""
    if semantics == PredictionSemantics.EXCLUSIVE:
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return weights / weights.sum(axis=-1, keepdims=True)
    return np.exp(-np.logaddexp(0, -logits))


def uncertainty_signals(
    probabilities: np.ndarray, semantics: PredictionSemantics
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized entropy and margin ambiguity for the declared semantics."""
    if semantics == PredictionSemantics.EXCLUSIVE:
        entropy = distribution_entropy(probabilities) / math.log(probabilities.shape[-1])
        top = np.partition(probabilities, -2, axis=-1)[..., -2:]
        return entropy, 1 - (top[..., 1] - top[..., 0])
    binary = np.stack((probabilities, 1 - probabilities), axis=-1)
    entropy = distribution_entropy(binary) / math.log(2)
    return entropy.max(axis=-1), (1 - np.abs(2 * probabilities - 1)).max(axis=-1)


def scale_logits(logits: np.ndarray, temperature: float, label: str) -> np.ndarray:
    """Apply the configured temperature and reject nonfinite scaled logits."""
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = logits / temperature
    if not np.isfinite(scaled).all():
        raise ValueError(f"temperature produces nonfinite {label}")
    return scaled


def view_disagreement(group: PredictionGroup, policy: UncertaintyPolicy) -> np.ndarray:
    """Measure normalized Jensen-Shannon disagreement across supplied prediction views."""
    if group.view_logits is None:
        if policy.disagreement_weight > 0:
            raise ValueError("A positive disagreement weight requires measured view_logits")
        return np.zeros(len(group.logits))
    views = np.asarray(group.view_logits, dtype=np.float64)
    if (
        views.ndim != 3 or
        views.shape[1:] != group.logits.shape or
        views.shape[0] < 2 or
        not np.isfinite(views).all()
    ):
        raise ValueError(
            "view_logits must contain at least two finite views with matching sample/concept axes"
        )
    scaled = scale_logits(views, policy.temperature, "view logits")
    probabilities = prediction_probabilities(scaled, group.semantics)
    if group.semantics == PredictionSemantics.INDEPENDENT:
        probabilities = np.stack((probabilities, 1 - probabilities), axis=-1)
    disagreement = distribution_entropy(probabilities.mean(axis=0)) - distribution_entropy(probabilities).mean(axis=0)
    disagreement /= math.log(probabilities.shape[-1])
    if group.semantics == PredictionSemantics.INDEPENDENT:
        disagreement = disagreement.max(axis=-1)
    return np.clip(disagreement, 0, 1)


def score_predictions(group: PredictionGroup, policy: UncertaintyPolicy) -> dict[str, np.ndarray]:
    """Return per-sample entropy, margin ambiguity, view disagreement and weighted score."""
    semantics = PredictionSemantics(group.semantics)
    logits = np.asarray(group.logits, dtype=np.float64)
    minimum = 2 if semantics == PredictionSemantics.EXCLUSIVE else 1
    if logits.ndim != 2 or logits.shape[1] < minimum or not np.isfinite(logits).all():
        raise ValueError("logits must be a finite [samples, concepts] matrix with enough concepts")
    scaled = scale_logits(logits, policy.temperature, "scaled logits")
    probabilities = prediction_probabilities(scaled, semantics)
    entropy, margin = uncertainty_signals(probabilities, semantics)
    validated = PredictionGroup(logits=logits, semantics=semantics, view_logits=group.view_logits)
    disagreement = view_disagreement(validated, policy)
    score = (
        policy.entropy_weight * entropy +
        policy.margin_weight * margin +
        policy.disagreement_weight * disagreement
    )
    return {
        "uncertainty": np.clip(score, 0, 1),
        "entropy": np.clip(entropy, 0, 1),
        "margin_ambiguity": np.clip(margin, 0, 1),
        "view_disagreement": disagreement,
    }
