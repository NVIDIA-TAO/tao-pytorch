# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Uncertainty measures respect independent captions and measured-view requirements."""

import numpy as np
import pytest
from khai.op.vectors import unit
from khai_pytorch.config.common.scoring import PredictionSemantics, UncertaintyPolicy
from khai_pytorch.ops.models.siglip2.utils.uncertainty import (
    PredictionGroup,
    score_predictions,
    unit_rows,
)


@pytest.mark.parametrize(
    "semantics, logits",
    [
        (PredictionSemantics.EXCLUSIVE, [[0, 0], [1000, -1000]]),
        (PredictionSemantics.INDEPENDENT, [[0, 0], [1000, 1000]]),
    ],
)
def test_ambiguity_and_confidence_extremes(semantics, logits):
    scores = score_predictions(
        PredictionGroup(logits, semantics), UncertaintyPolicy(temperature=1, entropy_weight=0.5, margin_weight=0.5, disagreement_weight=0)
    )
    np.testing.assert_allclose(scores["uncertainty"], [1, 0])
    assert np.isfinite(scores["entropy"]).all()


@pytest.mark.parametrize("semantics", list(PredictionSemantics))
def test_disagreement_requires_measurements_and_exposes_view_instability(semantics):
    policy = UncertaintyPolicy(temperature=1, entropy_weight=0, margin_weight=0, disagreement_weight=1)
    views = np.array([[[1000, -1000]], [[-1000, 1000]]])
    group = PredictionGroup(views[0], semantics, views)
    np.testing.assert_allclose(score_predictions(group, policy)["uncertainty"], [1])
    stable = PredictionGroup(views[0], semantics, np.repeat(views[:1], 2, axis=0))
    np.testing.assert_allclose(score_predictions(stable, policy)["uncertainty"], [0])
    with pytest.raises(ValueError, match="measured"):
        score_predictions(PredictionGroup(views[0], semantics), policy)


@pytest.mark.parametrize("logits", [[[1]], [[float("nan"), 1]], [1, 2]])
def test_invalid_exclusive_logits(logits):
    with pytest.raises(ValueError):
        score_predictions(
            PredictionGroup(logits, PredictionSemantics.EXCLUSIVE), UncertaintyPolicy(temperature=1, entropy_weight=1, margin_weight=0, disagreement_weight=0)
        )


def test_temperature_changes_evidence_and_invalid_weights_fail():
    group = PredictionGroup([[5, 0]], PredictionSemantics.EXCLUSIVE)
    cold = score_predictions(group, UncertaintyPolicy(temperature=1, entropy_weight=1, margin_weight=0, disagreement_weight=0))["uncertainty"]
    warm = score_predictions(group, UncertaintyPolicy(temperature=10, entropy_weight=1, margin_weight=0, disagreement_weight=0))["uncertainty"]
    assert cold[0] < warm[0]
    for args in [(0, 1, 0, 0), (1, 1, 1, 0), (1, -1, 2, 0)]:
        with pytest.raises(ValueError):
            UncertaintyPolicy(**dict(zip(("temperature", "entropy_weight", "margin_weight", "disagreement_weight"), args)))


def test_exclusive_margin_uses_two_largest_probabilities_in_any_concept_order():
    logits = np.array([[2, -5, 3, 1], [1, 3, -5, 2], [1, 1, 1, 1]])
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    ranked = np.sort(probabilities, axis=1)
    scores = score_predictions(PredictionGroup(logits, PredictionSemantics.EXCLUSIVE),
                               UncertaintyPolicy(temperature=1, entropy_weight=0, margin_weight=1, disagreement_weight=0))
    np.testing.assert_allclose(scores["uncertainty"], 1 - (ranked[:, -1] - ranked[:, -2]))


def test_matrix_normalization_preserves_extremes_and_empty_batches():
    vectors = [[1e308, -1e308], [1e-300, 0], [3, 4]]
    np.testing.assert_allclose(unit_rows(vectors), [unit(row) for row in vectors])
    assert unit_rows(np.empty((0, 8))).shape == (0, 8)


@pytest.mark.parametrize("matrix", [[[0, 0]], [[1, np.inf]], [[np.nan, 1]], [[1j, 1]], [1, 2], [[]]])
def test_matrix_normalization_rejects_invalid_features(matrix):
    with pytest.raises(ValueError):
        unit_rows(matrix)
