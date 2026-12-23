# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prompt semantics and the local image-to-scores composition boundary."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from khai.core.cv.schema.mining import Exclusions, HybridMiningParams, SampleIdentity
from khai_pytorch.config.common.scoring import PredictionSemantics, UncertaintyPolicy
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptBank as PromptBank
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptGroup as PromptGroup
from khai_pytorch.contracts import ImageMiningRequest, ImageSample
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import (
    PasPromptScorer,
    PredictionFeatures,
)

pytest.importorskip("torch")
pytest.importorskip("transformers")
from khai_pytorch.ops.models.siglip2.scripts.mining import ScoringRequest, SigLIP2Miner


class Encoder:
    model_id = "model"
    embedding_space = "space"
    logit_scale = 10.0
    logit_bias = -5.0

    def __init__(self):
        self.images = {
            "failure": [1, 0],
            "near": [1, 0.1],
            "hidden": [1, 1],
            "red-view": [1, 0],
            "blue-view": [0, 1],
        }
        self.calls = []
        self.text_calls = []

    def encode_images(self, paths, check):
        check()
        self.calls.extend(str(path) for path in paths)
        return np.array([self.images[str(path)] for path in paths])

    def encode_texts(self, texts, check):
        check()
        self.text_calls.append(tuple(texts))
        return np.array([[1, 0] if text.startswith("red") else [0, 1] for text in texts])


def bank(**changes):
    values = dict(
        groups=[
            PromptGroup(name="color", concepts={"red": ["red"], "blue": ["blue"]}, semantics=PredictionSemantics.EXCLUSIVE)
        ],
        uncertainty=UncertaintyPolicy(temperature=1, entropy_weight=0.5, margin_weight=0.5, disagreement_weight=0),
        view_names=(),
    )
    return PromptBank(**(values | changes))


def row(name):
    return ImageSample(identity=SampleIdentity(sample_id=name), path=Path(name))


def policy():
    return HybridMiningParams(
        max_samples=2,
        neighbors_per_query=2,
        candidate_multiplier=4,
        min_similarity=0.8,
        hard_min_similarity=0.8,
        similarity_step=0.1,
        duplicate_similarity=0.9999,
        exploration_fraction=0.5,
        diversity_weight=0.0,
        chunk_size=1,
    )


def scored(miner, images, settings=None):
    """The model half: the batch a ``score`` Job writes as mining scores."""
    return miner.score(ScoringRequest(images, settings or policy()))


def evidence(batch):
    """The scored pool samples' prediction evidence by sample id."""
    return {sample.identity.sample_id: sample.evidence for sample in batch.candidates}


def test_prompt_synonyms_collapse_and_duplicate_prompts_do_not_change_scores():
    group = PromptGroup(
        name="color", concepts={"red": ["red", "red"], "blue": ["blue"]}, semantics=PredictionSemantics.EXCLUSIVE
    )
    first = PasPromptScorer(Encoder(), bank())
    second = PasPromptScorer(Encoder(), bank(groups=[group]))
    features = PredictionFeatures(np.array([[1, 0], [1, 1]]))
    assert first.context_id == second.context_id
    assert first.score(features) == second.score(features)
    evidence = first.score(features)
    assert evidence[0].uncertainty < 0.01
    assert evidence[1].uncertainty == pytest.approx(1)
    assert evidence[1].diagnostics["color"]["semantics"] == "exclusive"


def test_context_changes_with_model_preprocessing_prompts_and_temperature():
    original = PasPromptScorer(Encoder(), bank()).context_id
    encoder = Encoder()
    encoder.embedding_space = "other-preprocessing"
    assert PasPromptScorer(encoder, bank()).context_id != original
    assert (
        PasPromptScorer(Encoder(), bank(uncertainty=UncertaintyPolicy(temperature=2, entropy_weight=0.5, margin_weight=0.5, disagreement_weight=0))).context_id
        != original
    )
    changed = PromptGroup(
        name="color", concepts={"red": ["red shirt"], "blue": ["blue"]}, semantics=PredictionSemantics.EXCLUSIVE
    )
    assert PasPromptScorer(Encoder(), bank(groups=[changed])).context_id != original


def test_measured_views_contribute_instability_and_require_exact_view_axes():
    scorer = PasPromptScorer(
        Encoder(),
        bank(uncertainty=UncertaintyPolicy(temperature=1, entropy_weight=0, margin_weight=0, disagreement_weight=1), view_names=("red-crop-v1", "blue-crop-v1")),
    )
    features = PredictionFeatures(np.array([[1, 0]]), np.array([[[1, 0]], [[0, 1]]]))
    assert scorer.score(features)[0].uncertainty > 0.99
    with pytest.raises(ValueError, match="Measured view"):
        scorer.score(PredictionFeatures(features.values))
    with pytest.raises(ValueError, match="view identities"):
        PasPromptScorer(Encoder(), bank()).score(features)


def test_pipeline_skips_excluded_files_reuses_compatible_embeddings_and_keeps_evidence():
    encoder = Encoder()
    miner = SigLIP2Miner(encoder, PasPromptScorer(encoder, bank()))
    request = ImageMiningRequest(
        pool=[row("near"), row("hidden"), row("missing-heldout")],
        failure_queries=[row("failure")],
        exclusions=Exclusions(sample_ids=frozenset(["missing-heldout"])),
    )
    batch = scored(miner, request)
    assert [sample.identity.sample_id for sample in batch.candidates] == ["hidden", "near"]
    assert batch.exclusions == request.exclusions
    assert [sample.identity.sample_id for sample in batch.queries] == ["failure"]
    assert sorted(encoder.calls) == ["failure", "hidden", "near"]
    assert evidence(batch)["hidden"].diagnostics["color"]["uncertainty"] == pytest.approx(1)
    assert evidence(batch)["hidden"].uncertainty > evidence(batch)["near"].uncertainty


def test_separate_retrieval_and_prediction_encoders_and_measured_image_views():
    retrieval, prediction = Encoder(), Encoder()
    prediction.embedding_space = "fine-tuned-prediction"
    scorer = PasPromptScorer(
        prediction,
        bank(view_names=("crop-one-v1", "crop-two-v1"), uncertainty=UncertaintyPolicy(temperature=1, entropy_weight=0, margin_weight=0, disagreement_weight=1)),
    )
    rows = [
        row(name).model_copy(update={"views": (Path("red-view"), Path("blue-view"))})
        for name in ["near", "hidden"]
    ]
    batch = scored(SigLIP2Miner(retrieval, scorer), ImageMiningRequest(pool=rows, failure_queries=[row("failure")]))
    assert len(batch.candidates) == 2 and all(evidence(batch).values())
    assert batch.embedding_space == retrieval.embedding_space
    assert sorted(retrieval.calls) == ["failure", "hidden", "near"]
    assert prediction.calls.count("red-view") == 2
    assert prediction.calls.count("blue-view") == 2
    assert "failure" not in prediction.calls


def test_pipeline_cancellation_propagates_before_reading_images():
    encoder = Encoder()

    def cancel():
        raise InterruptedError("stop")

    with pytest.raises(InterruptedError):
        SigLIP2Miner(encoder, PasPromptScorer(encoder, bank())).score(
            ScoringRequest(ImageMiningRequest(pool=[row("near")], failure_queries=[]), policy()), cancel
        )
    assert encoder.calls == []


@pytest.mark.parametrize(
    "concepts", [{}, {"a": ["same"], "b": ["same"]}, {"a": "caption", "b": ["b"]}]
)
def test_invalid_prompt_groups_rejected(concepts):
    with pytest.raises(ValueError):
        PromptGroup(name="attribute", concepts=concepts, semantics=PredictionSemantics.EXCLUSIVE)


def test_prompt_scoring_needs_no_gpu_framework_or_host_runtime():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import PasPromptScorer
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert 'khai.harness' not in sys.modules
""",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_scoring_reuses_text_embeddings_without_mixing_sample_or_view_axes():
    encoder = Encoder()
    scorer = PasPromptScorer(
        encoder, bank(view_names=("left", "right"), uncertainty=UncertaintyPolicy(temperature=1, entropy_weight=0.3, margin_weight=0.3, disagreement_weight=0.4))
    )
    values = np.array([[1, 0], [0, 1], [1, 1]])
    views = np.stack([values, values[::-1]])
    together = scorer.score(PredictionFeatures(values, views))
    separately = tuple(
        scorer.score(PredictionFeatures(values[index : index + 1], views[:, index : index + 1]))[0]
        for index in range(len(values))
    )
    assert together == separately
    assert len(encoder.text_calls) == 1
    assert [item.diagnostics["color"]["highest_scoring_concept"] for item in together] == [
        "red",
        "blue",
        "blue",
    ]


def test_synonyms_keep_one_maximum_logit_per_concept(monkeypatch):
    encoder = Encoder()
    vectors = {"red": [1, 0], "red alternative": [0.6, 0.8], "blue": [0, 1]}
    monkeypatch.setattr(
        encoder, "encode_texts", lambda texts, check: np.array([vectors[text] for text in texts])
    )
    group = PromptGroup(
        name="color",
        concepts={"red": ["red", "red alternative"], "blue": ["blue"]},
        semantics=PredictionSemantics.EXCLUSIVE,
    )
    scorer = PasPromptScorer(encoder, bank(groups=[group]))
    evidence = scorer.score(PredictionFeatures(np.array([[1, 0], [0, 1], [0.6, 0.8]])))
    logits = [item.diagnostics["color"]["concept_logits"] for item in evidence]
    expected = [
        {"blue": -5.0, "red": 5.0},
        {"blue": 5.0, "red": 3.0},
        {"blue": 3.0, "red": 5.0},
    ]
    for actual, reference in zip(logits, expected, strict=True):
        assert actual == pytest.approx(reference, abs=1e-12)


@pytest.mark.parametrize(
    "shape, message", [((1, 2), "number of rows"), ((2, 3), "dimensions differ")]
)
def test_scorer_rejects_incompatible_text_encoder_output(monkeypatch, shape, message):
    encoder = Encoder()
    monkeypatch.setattr(encoder, "encode_texts", lambda texts, check: np.ones(shape))
    with pytest.raises(ValueError, match=message):
        PasPromptScorer(encoder, bank()).score(PredictionFeatures(np.ones((1, 2))))


def test_pipeline_rejects_incomplete_image_batches(monkeypatch):
    encoder = Encoder()
    monkeypatch.setattr(encoder, "encode_images", lambda paths, check: np.empty((0, 2)))
    miner = SigLIP2Miner(encoder, PasPromptScorer(encoder, bank()))
    with pytest.raises(ValueError, match="invalid batch shape"):
        scored(miner, ImageMiningRequest(pool=[row("near")], failure_queries=[]))


def test_pipeline_rejects_missing_declared_views():
    encoder = Encoder()
    scorer = PasPromptScorer(encoder, bank(view_names=("left", "right")))
    with pytest.raises(ValueError, match="declared views"):
        scored(SigLIP2Miner(encoder, scorer), ImageMiningRequest(pool=[row("near")], failure_queries=[]))


def test_pipeline_cannot_silently_drop_samples_without_prediction_evidence(monkeypatch):
    encoder = Encoder()
    scorer = PasPromptScorer(encoder, bank())
    monkeypatch.setattr(scorer, "score", lambda features, check: ())
    with pytest.raises(ValueError, match="shorter"):
        scored(SigLIP2Miner(encoder, scorer), ImageMiningRequest(pool=[row("near")], failure_queries=[]))


def test_retrieval_only_skips_all_prediction_and_prompt_work():
    """No scorer or view embeddings are needed when exploration is explicitly disabled."""
    encoder = Encoder()
    settings = HybridMiningParams.parse({**policy().model_dump(mode="json"), "exploration_fraction": 0.})
    batch = scored(
        SigLIP2Miner(encoder), ImageMiningRequest(pool=[row("near")], failure_queries=[row("failure")]), settings
    )
    assert [sample.identity.sample_id for sample in batch.candidates] == ["near"]
    assert encoder.text_calls == []
    assert evidence(batch) == {"near": None}
    assert (batch.prediction_model_id, batch.evidence_context_id) == (None, None)
    with pytest.raises(ValueError, match="explicit prompt bank"):
        scored(SigLIP2Miner(encoder), ImageMiningRequest(pool=[row("near")], failure_queries=[]))


def test_scorer_keeps_a_snapshot_of_prompt_configuration():
    """Caller edits cannot invalidate the scoring-context digest after construction."""
    prompts = bank()
    scorer = PasPromptScorer(Encoder(), prompts)
    before = scorer.score(PredictionFeatures(np.array([[1, 0]])))
    prompts.groups[0].concepts["red"].append("red changed")
    assert scorer.score(PredictionFeatures(np.array([[1, 0]]))) == before
