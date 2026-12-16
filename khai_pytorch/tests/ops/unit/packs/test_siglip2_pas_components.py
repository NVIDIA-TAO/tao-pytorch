# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS worker-template compatibility against the shared core configuration contracts."""
import copy
import json

import numpy as np
from PIL import Image
import pytest
import torch

from khai.op import tasks
from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.components.trainer import Trainer
from khai.op.flows import open_pack
from khai.op.loader import discover, load_manifest, pack_config
from khai_pytorch.ops.components.trainer import TrainingJob
from khai.op.progress import Cancelled, Pace, Progress, active
from khai.op.vectors import unit
from khai_pytorch.ops.models.siglip2.dataloader.dataset import canonicalize_caption
from khai_pytorch.ops.models.siglip2.pack import SigLIP2Pack
from khai_pytorch.ops.models.siglip2_pas.pack import SigLIP2PasPack
from khai_pytorch.ops.models.siglip2.scripts.train import SigLIP2Trainer
from khai_pytorch.ops.models.siglip2.utils.lora import LoRALinear
from support import resolved
from siglip2_support import legacy_checkpoint, single_thread, staged_model  # noqa: F401


@pytest.fixture
def pack(staged_model):
    manifest = load_manifest(discover()["siglip2-pas"])
    instance = SigLIP2PasPack(manifest, staged_model.root, pack_config(manifest, staged_model.configuration()))
    instance.load(staged_model.checkpoint)
    return instance


@pytest.fixture
def rows(tmp_path):
    pairs = []
    for index in range(5):
        color = "red" if index % 2 == 0 else "blue"
        Image.new("RGB", (12, 8), color).save(tmp_path / f"{index}.png")
        pairs.append({"sample_id": str(index), "file_name": f"{index}.png", "caption": f"{color} shirt",
                      "image_attr_values": [index % 2], "text_attr_values": [index % 2],
                      "image_accessory_ids": [index + 1], "text_accessory_ids": []})
    return pairs


def test_annotation_free_predictions_and_template_components(pack, rows, tmp_path):
    for component in (pack.data, pack.inferencer, pack.evaluator, pack.trainer, pack.data_enhancer):
        assert type(component).__module__.startswith("khai_pytorch.ops.models.siglip2.")
    assert type(pack.gap_analyzer) is tasks.get(pack.manifest["tasks"][0]).gap_analyzer   # the task's analyzer, not a pack script
    image = pack.predict({"file_name": rows[0]["file_name"]}, tmp_path)["embedding"]
    text = pack.predict({"text": "red shirt"}, tmp_path)["embedding"]
    assert image.shape == text.shape == (8,)
    assert image.dtype == text.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(image), 1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(text), 1, atol=1e-6)
    assert type(pack.evaluator).evaluate is Evaluator.evaluate
    assert isinstance(pack.trainer, Trainer)
    assert pack.gap_analyzer is not None
    assert pack.data_enhancer.embedding_space().endswith(".image_text.v2")
    np.testing.assert_array_equal(pack.data_enhancer.embed_one({"text": "red shirt"}, tmp_path), text)


def test_embed_encodes_each_image_and_text_once_in_loader_batches(pack, rows, tmp_path, monkeypatch):
    Image.new("RGB", (20, 6), "green").save(tmp_path / rows[1]["file_name"])   # NaFlex batches mixed shapes
    pool = [{"sample_id": f"{row['sample_id']}.{caption}", "file_name": row["file_name"], "caption": f"shirt {caption}"}
            for caption in range(3) for row in rows]                             # three caption rows per image
    queries = [{"sample_id": "q1", "text": "red shirt"}, {"sample_id": "q2", "text": "blue shirt"},
               {"sample_id": "q3", "file_name": rows[0]["file_name"], "caption": "red shirt", "role": "query"}]
    pack.config["inference"].update(batch_size=2, num_workers=2)
    batches = []
    for name in ("encode_image", "encode_text"):
        def encode(inputs, name=name, encode=getattr(pack.model, name)):
            batches.append((name, len(next(iter(inputs.values())))))
            return encode(inputs)
        monkeypatch.setattr(pack.model, name, encode)
    vectors = pack.data_enhancer.embed(pool + queries, tmp_path)
    assert batches == [("encode_image", 2), ("encode_image", 2), ("encode_image", 1), ("encode_text", 2)]
    assert list(vectors) == [row["sample_id"] for row in pool + queries]
    for row in pool + queries:                                                   # the vectors of one row at a time
        np.testing.assert_allclose(vectors[row["sample_id"]], unit(pack.data_enhancer.embed_one(row, tmp_path)),
                                   atol=1e-6)
    (tmp_path / "cancel").touch()
    batches.clear()
    with active(Progress(tmp_path, Pace(every_s=0, poll_s=0))), pytest.raises(Cancelled):
        pack.data_enhancer.embed(pool, tmp_path)
    assert batches == []


def test_shared_retrieval_scoring_preserves_identity_relevance(pack, rows, tmp_path):
    queries = [{"sample_id": "q", "text": "red shirt", "identity": "red", "role": "query"},
               {"sample_id": "r", "file_name": rows[0]["file_name"], "identity": "red", "role": "gallery"},
               {"sample_id": "b", "file_name": rows[1]["file_name"], "identity": "blue", "role": "gallery"}]
    pack.resolved = resolved()  # the decision values a Job carries (scoring.retrieval)
    result = pack.evaluator.evaluate(queries, tmp_path)
    expected = pack.evaluator.task.score_all(queries, pack.evaluator.predictions(queries, tmp_path),
                                             pack.evaluator.scoring_context(tmp_path))
    assert result["measurements"] == expected
    assert set(result["metrics"]) == {"retrieval_map", "recall_at_1", "recall_at_5"}
    assert result["measurements"][0]["evaluable"]
    assert not result["measurements"][1]["evaluable"]


def test_naflex_processor_settings_and_caption_normalization(pack, rows, tmp_path):
    assert canonicalize_caption("  RED_shirt,  BLUE! ") == "red shirt blue"
    if pack.model.backbone.is_dynamic:
        sample = pack.data.load_sample(rows[0], tmp_path)
        assert sample["pixel_values"].shape == (1, 16, 48)
        assert sample["spatial_shapes"].shape == (1, 2)
    first = pack.data.load_sample({"text": "RED_shirt!"}, tmp_path)
    second = pack.data.load_sample({"text": "red shirt"}, tmp_path)
    torch.testing.assert_close(first["input_ids"], second["input_ids"])
    assert first["input_ids"].shape == (1, 8)


@pytest.mark.parametrize("row", [{}, {"text": "red", "file_name": "0.png"}, {"text": ""},
                                 {"text": "!!!"}, {"text": 123}, {"file_name": "../escape.png"}])
def test_inference_rejects_ambiguous_or_invalid_inputs(pack, tmp_path, row):
    with pytest.raises(ValueError):
        pack.predict(row, tmp_path)


def test_paired_metadata_collation_and_validation(pack, rows, tmp_path):
    pack.config["train"]["siglip_loss_mask_mode"] = "attribute_plus_accessory_match_ignore"
    rows[1]["image_accessory_ids"] = [2, 3]
    samples = [pack.data.load_training_sample(row, tmp_path) for row in rows[:2]]
    batch = pack.data.collate(samples)
    assert batch.images["pixel_values"].shape[0] == 2
    assert batch.texts["input_ids"].shape == (2, 8)
    assert batch.metadata.image_accessories.tolist() == [[1, 0], [2, 3]]
    assert batch.metadata.text_accessories.shape == (2, 0)
    rows[0]["text_accessory_ids"] = [999]
    with pytest.raises(ValueError, match="incompatible"):
        pack.data.load_training_sample(rows[0], tmp_path)
    rows[0]["text_accessory_ids"] = [-1]
    with pytest.raises(ValueError, match="nonnegative"):
        pack.data.load_training_sample(rows[0], tmp_path)
    rows[0]["text_accessory_ids"] = [True]
    with pytest.raises(ValueError, match="integer"):
        pack.data.load_training_sample(rows[0], tmp_path)
    with pytest.raises(ValueError, match="empty"):
        pack.data.collate([])


def test_augmentation_can_be_switched_off(pack, rows, tmp_path):
    """``dataset.augmentation.enabled: false`` (siglip2-pas's lora preset) feeds training images to the processor as
    is: every load of a row gives the processor's own pixels."""
    pack.config["dataset"]["augmentation"]["enabled"] = False
    with Image.open(tmp_path / rows[0]["file_name"]) as image:
        expected = pack.data.processor.image_processor(images=image.convert("RGB"), return_tensors="pt")
    for _ in range(2):
        sample = pack.data.load_training_sample(rows[0], tmp_path)
        assert torch.equal(sample.images["pixel_values"], expected["pixel_values"])


def _plain_augmentation(pack, **options):
    """Training augmentation with the colour jitter and grayscale steps neutralised, then ``options`` applied."""
    pack.config["dataset"]["augmentation"].update(
        {"enabled": True, "color_jitter": [0.0, 0.0, 0.0, 0.0, 0.0], "grayscale": 0.0, **options})


def test_crop_off_keeps_the_full_frame_and_flip_mirrors_it(pack, rows, tmp_path):
    """``crop: false`` leaves only the processor's resize; ``horizontal_flip: 1`` mirrors the frame before it."""
    with Image.open(tmp_path / rows[0]["file_name"]) as image:
        frame = image.convert("RGB")
    plain = pack.data.processor.image_processor(images=frame, return_tensors="pt")["pixel_values"]
    mirrored = pack.data.processor.image_processor(images=frame.transpose(Image.FLIP_LEFT_RIGHT), return_tensors="pt")["pixel_values"]
    _plain_augmentation(pack, crop=False, horizontal_flip=0.0)
    assert torch.equal(pack.data.load_training_sample(rows[0], tmp_path).images["pixel_values"], plain)
    _plain_augmentation(pack, crop=False, horizontal_flip=1.0)
    assert torch.equal(pack.data.load_training_sample(rows[0], tmp_path).images["pixel_values"], mirrored)


def test_lr_pulse_multiplies_the_schedule_for_its_steps_only():
    """The pulse scales the cosine multiplier on [start_step, start_step + steps) and nowhere else."""
    from types import SimpleNamespace

    def multiplier(pulse):
        optim = {"warmup_steps": 0, "scheduler": "cosine", "lr_pulse": pulse}
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        return SigLIP2Trainer.build_scheduler(SimpleNamespace(config={"train": {"optim": optim}}), optimizer, 1000).lr_lambdas[0]

    plain, pulsed = multiplier(None), multiplier({"start_step": 100, "steps": 20, "factor": 20.0})
    for step in (0, 99, 120, 500, 999):
        assert pulsed(step) == plain(step)
    for step in (100, 110, 119):
        assert pulsed(step) == pytest.approx(20.0 * plain(step))


def test_an_lr_pulse_inside_the_warmup_multiplies_the_warmup_too():
    """A pulse starting before the warmup ends scales the warmup multiplier on its steps (the config's contract:
    a multiplier on top of the schedule from start_step)."""
    from types import SimpleNamespace

    def multiplier(pulse):
        optim = {"warmup_steps": 50, "scheduler": "cosine", "lr_pulse": pulse}
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        return SigLIP2Trainer.build_scheduler(SimpleNamespace(config={"train": {"optim": optim}}), optimizer, 1000).lr_lambdas[0]

    plain, pulsed = multiplier(None), multiplier({"start_step": 40, "steps": 20, "factor": 2.0})
    for step in (0, 39, 60, 500):
        assert pulsed(step) == plain(step)
    for step in (40, 49, 50, 59):
        assert pulsed(step) == pytest.approx(2.0 * plain(step))
    assert plain(49) == pytest.approx(1.0)


@pytest.mark.parametrize("loss", ["siglip", "metadata_masked", "accessory_masked"])
def test_shared_training_freezes_vision_and_roundtrips_checkpoint(pack, rows, loss):
    """Full fine-tuning (no LoRA, as the full_finetune preset) of the text tower with the vision tower frozen."""
    tmp_path = pack.pack_dir.parent
    pack.config["peft"]["enabled"] = False
    pack.config["model"]["freeze_vision_encoder"] = True
    pack.config["train"]["siglip_loss_mask_mode"] = {"siglip": "none", "metadata_masked": "attribute_match_ignore",
        "accessory_masked": "attribute_plus_accessory_match_ignore"}[loss]
    pack.config["train"]["grad_checkpointing"] = True
    before = copy.deepcopy(pack.model.inner.state_dict())
    output = tmp_path / "training"
    output.mkdir()
    with active(Progress(output, Pace(every_s=0, poll_s=0))):
        checkpoint = pack.train(TrainingJob(rows, tmp_path, output))
    after = pack.model.inner.state_dict()
    for key in before:
        if key.startswith("vision_model."):
            torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
    assert any(not torch.equal(before[key], after[key]) for key in before if key.startswith("text_model."))
    assert not torch.equal(after["logit_scale"], before["logit_scale"])
    assert not pack.model.inner.vision_model.training
    log = json.loads((output / "training.json").read_text())
    assert len(log) == 2 and all(np.isfinite(entry["loss"]) for entry in log)
    progress = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert [entry["step"] for entry in progress] == [1, 2, 3, 1, 2, 3]   # passes done of each epoch
    assert all(entry["metrics"]["loss"] > 0 for entry in progress)
    pack.model.eval()
    prediction = pack.predict({"text": "red shirt"}, tmp_path)
    pack.load(checkpoint)
    np.testing.assert_array_equal(pack.predict({"text": "red shirt"}, tmp_path)["embedding"], prediction["embedding"])
    legacy = SigLIP2Pack(pack.manifest, pack.pack_dir, pack.config)
    legacy.load(checkpoint)
    vector = legacy.predict({"file_name": rows[0]["file_name"]}, tmp_path)["embedding"]
    np.testing.assert_allclose(vector / np.linalg.norm(vector),
                               pack.predict({"file_name": rows[0]["file_name"]}, tmp_path)["embedding"], atol=1e-6)


def test_cancellation_and_nonfinite_loss_do_not_publish_checkpoint(pack, rows, tmp_path, staged_model):
    output = tmp_path / "cancelled"
    output.mkdir()
    (output / "cancel").touch()
    with active(Progress(output, Pace(every_s=0, poll_s=0))), pytest.raises(Cancelled):
        pack.train(TrainingJob(rows, tmp_path, output))
    assert not (output / pack.trainer.checkpoint_name).exists()
    pack.load(staged_model.checkpoint)   # as the next Job's own pack: the cancelled one already holds LoRA adapters

    class NonfiniteTrainer(SigLIP2Trainer):
        def training_step(self, sample):
            return self.model.inner.logit_scale.sum() * float("nan")

    with pytest.raises(ValueError, match="nonfinite"):
        NonfiniteTrainer(pack).fit(TrainingJob(rows, tmp_path, output))
    assert not (output / pack.trainer.checkpoint_name).exists()


ATTENTION_PROJECTIONS = {f"encoder.layers.0.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "out_proj")}


def adapters(model):
    """Each tower's LoRA-wrapped projections, by their path in the tower."""
    return {tower: {path: module for path, module in getattr(model, tower + "_model").named_modules()
                    if isinstance(module, LoRALinear)} for tower in ("vision", "text")}


def train_lora(pack, rows, root):
    """Train ``pack`` on ``rows`` and return the published checkpoint and the per-epoch log."""
    output = root / "lora"
    output.mkdir()
    with active(Progress(output, Pace(every_s=0, poll_s=0))):
        checkpoint = pack.train(TrainingJob(rows, root, output))
    return checkpoint, json.loads((output / "training.json").read_text())


@pytest.mark.parametrize("adapted", [("vision", "text"), ("vision",), ("text",)])
def test_default_lora_trains_only_adapters_and_publishes_merged_weights(pack, rows, adapted):
    """The default preset's LoRA: adapters on the attention projections of each adapted tower and the logit
    calibration train, every original weight stays as loaded, and the published checkpoint holds merged weights
    that encode exactly as the adapted model does."""
    root = pack.pack_dir.parent
    for tower in {"vision", "text"} - set(adapted):
        pack.config["peft"][tower]["mode"] = "frozen"
    before = copy.deepcopy(pack.model.inner.state_dict())
    checkpoint, log = train_lora(pack, rows, root)
    model = pack.model.inner
    for tower, wrapped in adapters(model).items():
        assert set(wrapped) == (ATTENTION_PROJECTIONS if tower in adapted else set())
        assert all(module.lora_B.abs().sum() > 0 for module in wrapped.values())   # lora_B starts at zero
    after = {key.replace(".original.", "."): value for key, value in model.state_dict().items() if "lora_" not in key}
    assert after.keys() == before.keys()
    for key in before:
        if not key.startswith("logit_"):
            torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
    assert not torch.equal(after["logit_scale"], before["logit_scale"])
    assert len(log) == 2 and all(np.isfinite(entry["loss"]) for entry in log)

    state = torch.load(checkpoint, weights_only=True)["state_dict"]
    assert state.keys() == before.keys()                                      # merged: no adapter tensors left
    pack.model.eval()
    inputs = [{"text": "red shirt"}, {"file_name": rows[0]["file_name"]}]
    expected = [pack.predict(row, root)["embedding"] for row in inputs]
    published = SigLIP2PasPack(pack.manifest, pack.pack_dir, pack.config)
    published.load(checkpoint)
    assert adapters(published.model.inner) == {"vision": {}, "text": {}}
    for row, vector in zip(inputs, expected):
        np.testing.assert_allclose(published.predict(row, root)["embedding"], vector, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 training needs CUDA")
def test_default_lora_trains_in_fp16_on_cuda(staged_model, rows, tmp_path):
    """The default preset's fp16 is mixed precision on CUDA: the weights and adapters stay fp32 and train, and the
    merged checkpoint loads and encodes on the CPU."""
    manifest = load_manifest(discover()["siglip2-pas"])
    config = staged_model.configuration()
    config["device"] = "cuda:0"
    config["train"].update(precision="fp16", num_epochs=4)
    pack = SigLIP2PasPack(manifest, staged_model.root, pack_config(manifest, config))
    pack.load(staged_model.checkpoint)
    checkpoint, log = train_lora(pack, rows, tmp_path)
    wrapped = [module for tower in adapters(pack.model.inner).values() for module in tower.values()]
    assert len(wrapped) == 2 * len(ATTENTION_PROJECTIONS)
    assert all(module.lora_B.dtype == torch.float32 and module.lora_B.abs().sum() > 0 for module in wrapped)
    assert len(log) == 4 and all(np.isfinite(entry["loss"]) for entry in log)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    assert all(value.dtype == torch.float32 and torch.isfinite(value).all()
               for value in state.values() if value.is_floating_point())
    cpu = SigLIP2PasPack(manifest, staged_model.root, pack_config(manifest, staged_model.configuration()))
    cpu.load(checkpoint)
    vector = cpu.predict({"text": "red shirt"}, tmp_path)["embedding"]
    np.testing.assert_allclose(np.linalg.norm(vector), 1, atol=1e-6)


def test_training_rejects_fp16_on_cpu(pack):
    pack.config["train"]["precision"] = "fp16"
    with pytest.raises(ValueError, match="fp16 training requires CUDA"):
        pack.trainer.setup()


@pytest.mark.parametrize("trained", ["vision", "logits"])
def test_training_can_freeze_text_and_train_only_selected_parameters(pack, rows, trained):
    root = pack.pack_dir.parent
    options = pack.config["train"]
    options.update({"num_epochs": 1, "accumulation_steps": 1})
    pack.config["peft"]["enabled"] = False   # whole towers train or freeze; LoRA picks its towers by peft.<tower>.mode
    pack.config["model"].update(freeze_vision_encoder=trained != "vision", freeze_text_encoder=True)
    pack.config["peft"]["train_logit_calibration"] = trained == "logits"
    before = copy.deepcopy(pack.model.inner.state_dict())
    output = root / "selected-parameters"
    output.mkdir()
    pack.train(TrainingJob(rows[:2], root, output))
    after = pack.model.inner.state_dict()
    for key in before:
        if key.startswith("text_model.") or (trained == "logits" and key.startswith("vision_model.")):
            torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
    prefix = "vision_model." if trained == "vision" else "logit_"
    assert any(not torch.equal(after[key], before[key]) for key in before if key.startswith(prefix))
    assert not pack.model.inner.text_model.training


def test_text_length_cannot_exceed_architecture(pack, staged_model):
    pack.config["model"]["text_max_length"] = 9
    with pytest.raises(ValueError, match="architecture's capacity"):
        pack.load(staged_model.checkpoint)


def test_preflight_checks_local_assets_without_building_weights(staged_model):
    pack = SigLIP2PasPack({"id": "siglip2_pas", "tasks": ["embedding.retrieval.v1"]},
                         staged_model.root, staged_model.configuration())
    assert pack.selfcheck()["blockers"] == []
    assert pack.model is None
    pack.config["model"]["text_max_length"] = 9
    assert "architecture's capacity" in pack.selfcheck()["blockers"][0]
    pack.config["model"]["snapshot"] = str(staged_model.root / "missing")
    assert "does not exist" in pack.selfcheck()["blockers"][0]


def test_preflight_rejects_incomplete_tokenizer_assets(staged_model):
    (staged_model.root / "tokenizer.json").unlink()
    pack = SigLIP2PasPack({"id": "siglip2_pas", "tasks": ["embedding.retrieval.v1"]},
                         staged_model.root, staged_model.configuration())
    assert pack.selfcheck()["blockers"]
    assert pack.model is None


@pytest.mark.parametrize("change", [
    {"text": {"max_length": True, "canonicalize": False}},
    {"device": "mps"}, {"dtype": "fp32"}, {"unknown": 1},
])
def test_shared_configuration_is_checked_before_checkpoint_access(staged_model, change):
    config = {**staged_model.configuration(), **change}
    job = {"contract_version": 1, "model": "siglip2-pas", "operation": "evaluate",
           "pack": str(discover()["siglip2-pas"]), "config": config,
           "checkpoint": str(staged_model.root / "nonexistent-checkpoint.pth"), "output": str(staged_model.root / "out")}
    with pytest.raises(ValueError, match="Invalid siglip2-pas configuration"):
        open_pack(job)


def test_inference_uses_inherited_defaults_without_training_side_effects(staged_model):
    config = staged_model.configuration()
    pack = SigLIP2PasPack({"id": "siglip2_pas", "tasks": ["embedding.retrieval.v1"]}, staged_model.root, config)
    pack.load(staged_model.checkpoint)
    before = copy.deepcopy(pack.model.inner.state_dict())
    assert pack.predict({"text": "red shirt"}, staged_model.root)["embedding"].shape == (8,)
    for name, value in pack.model.inner.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_pack_loads_lora_settings_and_reloads_a_merged_training_checkpoint(pack, legacy_checkpoint, tmp_path):
    source, _ = legacy_checkpoint
    pack.config["model"]["lora"] = source.lora
    pack.load(source.path)
    expected = pack.predict({"text": "red shirt"}, tmp_path)["embedding"]
    saved = tmp_path / "merged.pth"
    pack.trainer.save_checkpoint(saved)
    pack.load(saved)
    np.testing.assert_array_equal(pack.predict({"text": "red shirt"}, tmp_path)["embedding"], expected)


def test_image_only_training_embeddings_match_the_backbone(staged_model):
    legacy = SigLIP2Pack({"id": "siglip2", "tasks": ["embedding.retrieval.v1"]},
                        staged_model.root, staged_model.configuration())
    legacy.load(staged_model.checkpoint)
    inputs = staged_model.processor.image_processor(
        images=[Image.new("RGB", (12, 8), "red"), Image.new("RGB", (8, 12), "blue")], return_tensors="pt")
    expected = torch.nn.functional.normalize(staged_model.model.get_image_features(**inputs), dim=-1)
    actual = legacy.model.encode_image(inputs)
    torch.testing.assert_close(actual, expected)
    actual[:, 0].sum().backward()
    gradient = legacy.model.inner.vision_model.embeddings.patch_embedding.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
