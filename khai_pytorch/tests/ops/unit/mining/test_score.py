# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``score`` writes the mining scores a model-free ``select`` reads: the shared reader accepts them unchanged."""
import json
from pathlib import Path

import numpy as np
import pytest
from khai.core.cv.schema.mining import (
    Exclusions,
    HybridMiningParams,
    MiningScores,
    SampleIdentity,
)
from khai_pytorch.config.common.scoring import PredictionSemantics, UncertaintyPolicy
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptBank as PromptBank
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptGroup as PromptGroup
from khai_pytorch.contracts import ImageMiningRequest, ImageSample

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from khai.op import plugins
from khai.op.cli import main
from khai.op.components.base import UnsupportedOperation
from khai.op.loader import discover, load_manifest
from khai.op.mining import ScoreFiles, read_scores, write_scores
from khai_pytorch.ops.names import StackOperation
from khai_pytorch.ops.models.siglip2.scripts.mining import ScoringRequest, SigLIP2Miner
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import PasPromptScorer
from khai_pytorch.ops.pack import ModelPack
from PIL import Image
from siglip2_support import single_thread, staged_model  # noqa: F401
from support import hybrid_values, mining_values

IMAGES = {"failure": [1, 0], "near": [1, 0.1], "hidden": [1, 1], "far": [0, 1]}


class UnitEncoder:
    """A toy dual encoder that returns float32 unit rows, as the SigLIP2 mining encoder does."""

    model_id = "model"
    embedding_space = "space"
    logit_scale = 10.0
    logit_bias = -5.0

    @staticmethod
    def _unit(rows):
        values = np.asarray(rows, dtype=np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    def encode_images(self, paths, check):
        check()
        return self._unit([IMAGES[str(path)] for path in paths])

    def encode_texts(self, texts, check):
        check()
        return self._unit([[1, 0] if text.startswith("red") else [0, 1] for text in texts])


class DoubleEncoder(UnitEncoder):
    """The same encoder returning float64 rows: values the float32 file form would change."""

    @staticmethod
    def _unit(rows):
        return np.asarray(rows, dtype=np.float64)


def bank():
    return PromptBank(
        groups=[PromptGroup(name="color", concepts={"red": ["red"], "blue": ["blue"]},
                            semantics=PredictionSemantics.EXCLUSIVE)],
        uncertainty=UncertaintyPolicy(temperature=1, entropy_weight=0.5, margin_weight=0.5, disagreement_weight=0),
        view_names=(),
    )


def policy(**changes):
    values = {"max_samples": 2, "neighbors_per_query": 2, "candidate_multiplier": 4, "min_similarity": 0.8,
              "hard_min_similarity": 0.8, "similarity_step": 0.1, "duplicate_similarity": 0.9999,
              "exploration_fraction": 0.5, "diversity_weight": 0.0, "chunk_size": 1}
    return HybridMiningParams(**(values | changes))


def row(name):
    return ImageSample(identity=SampleIdentity(sample_id=name), path=Path(name))


def staged_request():
    return ImageMiningRequest(pool=[row("near"), row("hidden"), row("far")], failure_queries=[row("failure")],
                              exclusions=Exclusions(sample_ids=frozenset({"far"})))


def toy_batch(encoder, settings):
    scorer = PasPromptScorer(encoder, bank()) if settings.exploration_fraction > 0 else None
    return SigLIP2Miner(encoder, scorer).score(ScoringRequest(staged_request(), settings))


@pytest.mark.parametrize("exploration_fraction", [0.5, 0.0])
def test_score_writes_a_file_the_reader_accepts(tmp_path, exploration_fraction):
    """The toy encoder's batch survives its file form bit for bit."""
    settings = policy(exploration_fraction=exploration_fraction)
    batch = toy_batch(UnitEncoder(), settings)
    files = ScoreFiles.inside(tmp_path)
    write_scores(batch, files)
    loaded = read_scores(files)
    MiningScores.check(json.loads(files.document.read_text()))
    assert [sample.identity.sample_id for sample in loaded.candidates] == ["hidden", "near"]
    assert [sample.identity.sample_id for sample in loaded.queries] == ["failure"]
    assert loaded.exclusions == Exclusions(sample_ids=frozenset({"far"}))
    assert (loaded.embedding_space, loaded.prediction_model_id, loaded.evidence_context_id) == (
        batch.embedding_space, batch.prediction_model_id, batch.evidence_context_id)
    assert (loaded.prediction_model_id is None) == (exploration_fraction == 0)
    for before, after in zip((*batch.candidates, *batch.queries), (*loaded.candidates, *loaded.queries), strict=True):
        assert after.embedding.dtype == np.float32
        assert after.embedding.tobytes() == before.embedding.tobytes()
        assert after.evidence == before.evidence
        assert (after.identity, after.embedding_space) == (before.identity, before.embedding_space)


def test_scores_that_are_not_float32_are_refused_not_rounded(tmp_path):
    batch = toy_batch(DoubleEncoder(), policy())
    with pytest.raises(ValueError, match="float32 embedding vectors; hidden is float64"):
        write_scores(batch, ScoreFiles.inside(tmp_path))


def test_a_pack_without_a_scorer_does_not_implement_score():
    with pytest.raises(UnsupportedOperation, match="plain does not implement score"):
        ModelPack({"id": "plain"}, ".", {}).score(None)


# A tiny random model's cosines are anywhere in [-1, 1]: retrieve from far, then explore.
HYBRID_MINING = hybrid_values(exploration_fraction=0.5, max_samples=4, min_similarity=-.9, hard_min_similarity=-1.,
                              duplicate_similarity=1.)
KNN_MINING = mining_values("knn_embedding", {"top_k": 10, "max_samples": 100, "similarity_threshold": 0.3,
                                             "chunk_size": 512})


@pytest.fixture
def staged_job(staged_model, tmp_path):  # noqa: F811  (the imported fixture, requested by name)
    """Proxy and pool rows over random images, the staged configuration with a prompt bank and the shared
    command-line arguments of ``score``: ``(arguments, pool rows)``."""
    pack = discover()["siglip2-pas"]
    rng = np.random.default_rng(11)
    proxy, pool = [], []
    for index in range(10):
        name = f"{index}.png"
        Image.fromarray(rng.integers(0, 256, (12, 8, 3), dtype=np.uint8)).save(tmp_path / name)
        (proxy if index < 4 else pool).append({"sample_id": str(index), "file_name": name, "identity": str(index % 2)})
    prompts = PromptBank(
        groups=[PromptGroup(name="color", concepts={"red": ["red shirt"], "blue": ["blue shirt"]},
                            semantics=PredictionSemantics.EXCLUSIVE)],
        uncertainty=UncertaintyPolicy(temperature=1., entropy_weight=.5, margin_weight=.5, disagreement_weight=0.),
        view_names=(),
    )
    settings = {**staged_model.configuration(), "scoring": {"prompts": prompts.model_dump(mode="json")}}
    files = {name: tmp_path / f"{name}.json" for name in ("proxy", "pool", "config", "values", "exclude")}
    files["proxy"].write_text("".join(json.dumps(item) + "\n" for item in proxy))
    files["pool"].write_text("".join(json.dumps(item) + "\n" for item in pool))
    files["config"].write_text(json.dumps(settings))
    files["values"].write_text(json.dumps(HYBRID_MINING))
    files["exclude"].write_text(json.dumps(["9"]))
    arguments = ["--pack", str(pack), "--checkpoint", str(staged_model.checkpoint),
                 "--data", str(files["proxy"]), "--images", str(tmp_path), "--pool", str(files["pool"]),
                 "--pool-images", str(tmp_path), "--config", str(files["config"]), "--values", str(files["values"]),
                 "--exclude", str(files["exclude"])]
    return arguments, pool


def queries_file(tmp_path, sample_ids):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(sample_ids))
    return path


def test_score_writes_the_scores_of_the_unexcluded_pool_for_the_failure_seeds(staged_job, tmp_path, capsys):
    """``khai-op score`` on the staged model: the scores document and its two matrices, every unexcluded pool
    row scored with evidence (the policy explores) and the named proxy rows as the failure queries."""
    arguments, pool = staged_job
    queries = queries_file(tmp_path, ["0", "2"])
    assert main(["score", *arguments, "--queries", str(queries), "--output", str(tmp_path / "scored")]) == 0
    result = json.loads((tmp_path / "scored" / "result.json").read_text())
    assert (result["operation"], result["scores"], result["count"]) == ("score", "mining_scores.json", 5)
    scores = read_scores(ScoreFiles.inside(tmp_path / "scored"))
    assert result["embedding_space"] == scores.embedding_space
    assert [sample.identity.sample_id for sample in scores.candidates] == ["4", "5", "6", "7", "8"]
    assert [sample.identity.sample_id for sample in scores.queries] == ["0", "2"]
    assert scores.exclusions == Exclusions(sample_ids=frozenset({"9"})) and len(pool) == 6
    assert all(sample.evidence.model_id == scores.prediction_model_id for sample in scores.candidates)
    assert all(sample.embedding.dtype == np.float32 for sample in (*scores.candidates, *scores.queries))
    capsys.readouterr()


def test_score_refuses_unknown_seeds_and_another_method(staged_job, tmp_path, capsys):
    arguments, _ = staged_job
    with pytest.raises(ValueError, match="absent from the proxy dataset"):
        main(["score", *arguments, "--queries", str(queries_file(tmp_path, ["not-a-proxy-row"])),
              "--output", str(tmp_path / "unknown")])
    values = arguments[arguments.index("--values") + 1]
    Path(values).write_text(json.dumps(KNN_MINING))
    with pytest.raises(ValueError, match="the Job's mining method is knn_embedding"):
        main(["score", *arguments, "--queries", str(queries_file(tmp_path, ["0"])), "--output", str(tmp_path / "knn")])
    assert not (tmp_path / "knn" / "mining_scores.json").exists()
    capsys.readouterr()


def test_score_is_the_model_stacks_operation_on_the_packs_that_declare_it():
    """The model plug-in offers ``score`` and ``embed``; the SigLIP2 packs declare ``score``, every pack ``embed``."""
    model = next(plugin for plugin in plugins.active() if plugin.name == "model")
    flows = plugins.registries().flows
    assert {StackOperation.SCORE, StackOperation.EMBED} <= model.operations and {StackOperation.SCORE, StackOperation.EMBED} <= set(flows)
    declared = {name: load_manifest(pack)["operations"] for name, pack in discover().items()}
    assert sorted(name for name, operations in declared.items() if "score" in operations) == ["siglip2", "siglip2-pas"]
    assert all("embed" in operations for operations in declared.values())
