# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mining adapters use the same staged models, configs and inference as the worker."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from khai.core.cv.schema.mining import HybridMiningParams, SampleIdentity
from khai_pytorch.config.common.scoring import PredictionSemantics, UncertaintyPolicy
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptBank as PromptBank
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptGroup as PromptGroup
from khai_pytorch.contracts import ImageMiningRequest, ImageSample
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import (
    PasPromptScorer,
    PredictionFeatures,
)

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from khai.op.cli import main
from khai.op.loader import discover, load_entry, load_manifest, merge, pack_config
from khai.op.mining import ScoreFiles, read_scores
from khai_pytorch.ops.models.siglip2.scripts.mining import (
    ScoringRequest,
    SigLIP2Miner,
    SigLIP2MiningEncoder,
)
from PIL import Image
from siglip2_support import legacy_checkpoint, single_thread, staged_model  # noqa: F401
from support import hybrid_values


def configured_pack(staged, model_id="siglip2-pas", overrides=None):
    """Resolve a real registered recipe with staged assets and small CPU batches."""
    directory = discover()[model_id]
    manifest = load_manifest(directory)
    config = pack_config(manifest, {
        "device": "cpu", "dtype": "float32",
        "model": {"variant": staged.version, "snapshot": str(staged.root),
                  "image_size": 8, "text_max_length": 8, "canonicalize_text": True},
        "inference": {"batch_size": 2},
    })
    config = pack_config(manifest, merge(config, overrides or {}))
    return load_entry(directory, manifest)(manifest, directory, config)


def compare_features(staged, model_id, device):
    """Compare mining and independent HF features with matching devices and batch shapes."""
    pack = configured_pack(staged, model_id, {"device": device})
    encoder = SigLIP2MiningEncoder(pack, staged.checkpoint)
    reference = staged.model.to(device)
    path = staged.root / "sample.png"
    with Image.fromarray(np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)) as image:
        image.save(path)
        inputs = staged.processor.image_processor(images=[image], return_tensors="pt").to(device)
    texts = ["red shirt", "blue shirt", "RED_SHIRT!"]
    with torch.inference_mode():
        reference_images = torch.nn.functional.normalize(reference.get_image_features(**inputs), dim=-1).cpu().numpy()
        tokens = staged.processor.tokenizer(["red shirt", "blue shirt", "red shirt"], padding="max_length",
                                            max_length=8, truncation=True, return_tensors="pt",
                                            return_token_type_ids=False).to(device)
        # TF32 kernel rounding can differ with batch shape, even on the same GPU.
        batch_size = pack.config["inference"]["batch_size"]
        reference_texts = []
        for start in range(0, len(texts), batch_size):
            batch = {key: value[start:start + batch_size] for key, value in tokens.items()}
            features = reference.get_text_features(**batch)
            reference_texts.append(torch.nn.functional.normalize(features, dim=-1))
        reference_texts = torch.cat(reference_texts).cpu().numpy()
    images = encoder.encode_images([path], lambda: None)
    encoded_texts = encoder.encode_texts(texts, lambda: None)
    np.testing.assert_allclose(images, reference_images, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(encoded_texts, reference_texts, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(images[0], pack.predict({"file_name": path.name}, path.parent)["embedding"], atol=2e-5)
    np.testing.assert_allclose(encoded_texts[2], pack.predict({"text": texts[2]}, Path("."))["embedding"], atol=2e-5)
    assert encoder.logit_scale == pytest.approx(math.exp(1.2))
    assert encoder.logit_bias == -3
    assert encoder.encode_images([], lambda: None).shape == (0, 8)
    assert encoder.encode_texts([], lambda: None).shape == (0, 8)
    assert images.dtype == encoded_texts.dtype == np.float32


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2-pas"])
def test_registered_encoders_match_hugging_face_and_worker(staged_model, model_id):
    compare_features(staged_model, model_id, "cpu")


@pytest.mark.gpu
@pytest.mark.parametrize("allow_tf32", [False, True])
def test_cuda_encoder_matches_reference(staged_model, monkeypatch, allow_tf32):
    """GPU parity holds with either precision policy; backend flags are restored afterward."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU unavailable")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", allow_tf32)
    compare_features(staged_model, "siglip2-pas", "cuda:0")


def test_legacy_lora_and_logit_overrides_use_worker_configuration(staged_model, legacy_checkpoint):
    source, reference = legacy_checkpoint
    pack = configured_pack(staged_model, overrides={"model": {"lora": source.lora}})
    encoder = SigLIP2MiningEncoder(pack, source.path)
    tokens = staged_model.processor.tokenizer(["red shirt"], padding="max_length", max_length=8,
                                             truncation=True, return_tensors="pt", return_token_type_ids=False)
    with torch.inference_mode():
        expected = torch.nn.functional.normalize(reference.get_text_features(**tokens), dim=-1).numpy()
    np.testing.assert_allclose(encoder.encode_texts(["red shirt"], lambda: None), expected, atol=2e-6)
    same = SigLIP2MiningEncoder(configured_pack(staged_model, overrides={"model": {"lora": source.lora}}), source.path)
    assert same.embedding_space == encoder.embedding_space
    changed = SigLIP2MiningEncoder(configured_pack(staged_model, overrides={
        "model": {"lora": source.lora, "init_logit_scale": 2.0}}), source.path)
    assert changed.model_id != encoder.model_id
    assert changed.logit_scale == pytest.approx(math.exp(2.0))
    altered_lora = {tower: {**options, "alpha": options["alpha"] * 2} for tower, options in source.lora.items()}
    altered = SigLIP2MiningEncoder(configured_pack(staged_model, overrides={"model": {"lora": altered_lora}}), source.path)
    assert altered.model_id != encoder.model_id


def test_mining_preserves_shared_validation_and_preprocessing_identity(staged_model):
    encoder = SigLIP2MiningEncoder(configured_pack(staged_model), staged_model.checkpoint)
    with pytest.raises(ValueError, match="canonicalization"):
        encoder.encode_texts(["!!!"], lambda: None)
    with pytest.raises(ValueError, match="nonempty"):
        encoder.encode_texts([""], lambda: None)
    with pytest.raises(ValueError, match="inference.batch_size|inference/batch_size"):
        configured_pack(staged_model, overrides={"inference": {"batch_size": 0}})
    pack = configured_pack(staged_model, overrides={"model": {"text_max_length": 9}})
    with pytest.raises(ValueError, match="capacity"):
        SigLIP2MiningEncoder(pack, staged_model.root / "missing.pt")
    changed = SigLIP2MiningEncoder(configured_pack(staged_model, overrides={
        "model": {"canonicalize_text": False}}), staged_model.checkpoint)
    assert changed.model_id == encoder.model_id
    assert changed.embedding_space != encoder.embedding_space


def test_batches_are_bounded_and_cancellation_stops_before_next_forward(staged_model, monkeypatch):
    pack = configured_pack(staged_model)
    encoder = SigLIP2MiningEncoder(pack, staged_model.checkpoint)
    batches = []
    forward = pack.inferencer.forward
    def record(inputs):
        batches.append(inputs["input_ids"].shape[0])
        return forward(inputs)
    monkeypatch.setattr(pack.inferencer, "forward", record)
    encoder.encode_texts(["red shirt"] * 5, lambda: None)
    assert batches == [2, 2, 1]
    batches.clear()
    def cancel():
        if batches:
            raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError, match="cancelled"):
        encoder.encode_texts(["red shirt"] * 5, cancel)
    assert batches == [2]


def test_real_image_scores_carry_the_measured_uncertainty_of_every_sample(staged_model, tmp_path):
    encoder = SigLIP2MiningEncoder(configured_pack(staged_model), staged_model.checkpoint)
    rows = []
    for key, color in [("a", (255, 0, 0)), ("b", (0, 0, 255))]:
        path = tmp_path / f"{key}.png"
        with Image.new("RGB", (8, 8), color) as image:
            image.save(path)
        rows.append(ImageSample(identity=SampleIdentity(sample_id=key), path=path))
    bank = PromptBank(groups=[PromptGroup(name="color", concepts={"red": ["red shirt"], "blue": ["blue shirt"]},
                                  semantics=PredictionSemantics.EXCLUSIVE)], uncertainty=UncertaintyPolicy(temperature=1, entropy_weight=.5, margin_weight=.5, disagreement_weight=0), view_names=())
    scorer = PasPromptScorer(encoder, bank)
    evidence = scorer.score(PredictionFeatures(encoder.encode_images([row.path for row in rows], lambda: None)))
    policy = HybridMiningParams(max_samples=1, neighbors_per_query=1, candidate_multiplier=1, min_similarity=.8, hard_min_similarity=.6, similarity_step=.1, duplicate_similarity=.9999, exploration_fraction=1., diversity_weight=0., chunk_size=2)
    batch = SigLIP2Miner(encoder, scorer).score(ScoringRequest(ImageMiningRequest(pool=rows, failure_queries=[]), policy))
    assert [sample.identity.sample_id for sample in batch.candidates] == ["a", "b"]
    assert [sample.evidence for sample in batch.candidates] == list(evidence)
    assert evidence[0].uncertainty != evidence[1].uncertainty
    assert (batch.prediction_model_id, batch.evidence_context_id) == (encoder.model_id, scorer.context_id)


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2-pas"])
def test_score_cli_writes_scores_and_evidence(staged_model, tmp_path, capsys, model_id):
    """Real tiny fixed/NaFlex models exercise native scoring, shared params and the score files."""
    proxy, pool = [], []
    rng = np.random.default_rng(7)
    for index in range(10):
        name = f"{index}.png"
        Image.fromarray(rng.integers(0, 256, (12, 8, 3), dtype=np.uint8)).save(tmp_path / name)
        row = {"sample_id": str(index), "file_name": name, "identity": str(index % 2)}
        (proxy if index < 4 else pool).append(row)
    data, candidates, config, values, queries = [tmp_path / name for name in
                                               ("proxy.jsonl", "pool.jsonl", "config.json", "values.json", "queries.json")]
    data.write_text("".join(json.dumps(row) + "\n" for row in proxy))
    candidates.write_text("".join(json.dumps(row) + "\n" for row in pool))
    queries.write_text(json.dumps(["1", "3"]))
    settings = staged_model.configuration()
    settings["model_name"] = model_id
    prompts = PromptBank(
        groups=[PromptGroup(name="color", concepts={"red": ["red shirt"], "blue": ["blue shirt"]},
                            semantics=PredictionSemantics.EXCLUSIVE)],
        uncertainty=UncertaintyPolicy(temperature=1., entropy_weight=.5, margin_weight=.5,
                                      disagreement_weight=0.), view_names=(),
    )
    settings["scoring"] = {"prompts": prompts.model_dump(mode="json")}
    config.write_text(json.dumps(settings))
    values.write_text(json.dumps(hybrid_values(exploration_fraction=1., max_samples=2, duplicate_similarity=1.)))
    args = ["score", "--model", model_id, "--checkpoint", str(staged_model.checkpoint),
            "--data", str(data), "--images", str(tmp_path), "--pool", str(candidates),
            "--pool-images", str(tmp_path), "--config", str(config), "--values", str(values),
            "--queries", str(queries), "--top-k", "1", "--max-samples", "2", "--similarity-threshold", "0.85"]
    output = tmp_path / "scored"
    assert main([*args, "--output", str(output)]) == 0
    result = json.loads((output / "result.json").read_text())
    scores = read_scores(ScoreFiles.inside(output))
    assert (result["count"], result["scores"]) == (6, "mining_scores.json")
    assert [sample.identity.sample_id for sample in scores.queries] == ["1", "3"]
    assert all(sample.evidence.context_id == scores.evidence_context_id for sample in scores.candidates)
    assert all("color" in sample.evidence.diagnostics for sample in scores.candidates)
    settings["scoring"]["prompts"] = None
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="config.scoring.prompts"):
        main([*args, "--output", str(tmp_path / "missing-prompts")])
    assert not (tmp_path / "missing-prompts" / "mining_scores.json").exists()
    capsys.readouterr()


@pytest.mark.parametrize("row", [
    {"file_name": "../outside.png"},
    {"file_name": "image.png", "mining_views": ["../outside.png"]},
])
def test_mining_images_and_views_cannot_escape_staged_root(staged_model, tmp_path, row):
    """The model adapter rejects escaping paths before any image or view is opened."""
    pack = configured_pack(staged_model)
    with pytest.raises(ValueError, match="escapes its staged image root"):
        pack.embedder._mining_sample({"sample_id": "candidate", **row}, tmp_path)


# Hybrid params for text seeds: a tiny random model's cosines are anywhere in [-1, 1].
TEXT_SEED_MINING = hybrid_values(exploration_fraction=0., max_samples=3, min_similarity=-.9, hard_min_similarity=-1.,
                                 duplicate_similarity=1.)


def paired_retrieval_rows(root):
    """Paired PAS-style rows over random images in ``root``: a proxy of six gallery images (three identities) and one
    caption query per identity, two identities sharing a caption (so at least one query misses), and six pool rows.
    """
    rng = np.random.default_rng(3)
    captions = ["red shirt", "blue shirt", "red shirt"]
    proxy, pool = [], []
    for index in range(12):
        name = f"{index}.png"
        Image.fromarray(rng.integers(0, 256, (12, 8, 3), dtype=np.uint8)).save(Path(root) / name)
        if index < 6:
            identity = index % 3
            proxy.append({"sample_id": f"g{index}", "file_name": name, "caption": captions[identity],
                          "identity": str(identity), "role": "gallery"})
            if index < 3:
                proxy.append({"sample_id": f"q{index}", "file_name": name, "caption": captions[identity],
                              "identity": str(identity), "role": "query"})
        else:
            pool.append({"sample_id": f"p{index}", "file_name": name, "caption": "shirt", "identity": "x"})
    return proxy, pool


def test_a_paired_query_row_is_embedded_from_its_caption(staged_model, tmp_path):
    """A ``role: query`` row with a caption is a text query; gallery and role-less rows stay images."""
    pack = configured_pack(staged_model)
    with Image.new("RGB", (8, 8), (255, 0, 0)) as image:
        image.save(tmp_path / "a.png")
    paired = {"sample_id": "q", "file_name": "a.png", "caption": "red shirt", "identity": "o"}
    text = pack.data.load_sample({"text": "red shirt"}, tmp_path)
    query = pack.data.load_sample({**paired, "role": "query"}, tmp_path)
    assert set(query) == set(text) and all(torch.equal(query[key], text[key]) for key in text)
    for role in ({"role": "gallery"}, {"role": "both"}, {}):
        assert "pixel_values" in pack.data.load_sample({**paired, **role}, tmp_path)


def test_score_seeds_failing_caption_queries_as_text(staged_model, tmp_path, capsys):
    """Failing paired query rows become text seeds (their captions) in the model's joint space: two queries
    with one caption over different images get one embedding, and the pool rows stay images.
    """
    proxy, pool = paired_retrieval_rows(tmp_path)
    data, candidates, config, values, queries = [tmp_path / name for name in
                                               ("proxy.jsonl", "pool.jsonl", "config.json", "values.json", "queries.json")]
    data.write_text("".join(json.dumps(row) + "\n" for row in proxy))
    candidates.write_text("".join(json.dumps(row) + "\n" for row in pool))
    config.write_text(json.dumps(staged_model.configuration()))
    values.write_text(json.dumps(TEXT_SEED_MINING))
    queries.write_text(json.dumps(["q0", "q1", "q2"]))
    output = tmp_path / "scored"
    assert main(["score", "--model", "siglip2-pas", "--checkpoint", str(staged_model.checkpoint),
                 "--data", str(data), "--images", str(tmp_path), "--pool", str(candidates),
                 "--pool-images", str(tmp_path), "--config", str(config), "--values", str(values),
                 "--queries", str(queries), "--output", str(output)]) == 0
    scores = read_scores(ScoreFiles.inside(output))
    seeds = {sample.identity.sample_id: sample.embedding for sample in scores.queries}
    assert sorted(seeds) == ["q0", "q1", "q2"]
    assert np.allclose(seeds["q0"], seeds["q2"], atol=1e-6) and not np.allclose(seeds["q0"], seeds["q1"], atol=1e-3)
    assert [sample.identity.sample_id for sample in scores.candidates] == sorted(row["sample_id"] for row in pool)
    assert all(sample.evidence is None for sample in scores.candidates)   # the policy does not explore
    capsys.readouterr()
