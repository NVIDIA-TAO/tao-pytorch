# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-only parity and strict boundaries; these tests require no pending khai CV contracts."""

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from siglip2_support import single_thread, staged_model  # noqa: F401
from torch.nn import functional

from khai.op.loader import model_manifests, pack_config
from khai_pytorch.ops.models.siglip2.utils.checkpoint import read_state_dict
from khai_pytorch.ops.models.siglip2.utils.experiment import architecture
from khai_pytorch.ops.models.siglip2.utils.snapshot import release
from khai_pytorch.ops.models.siglip2.model.dual_encoder import build_dual_encoder
from khai_pytorch.ops.models.siglip2.model.loss import (
    PairMetadata,
    accessory_matches,
    attribute_matches,
    paired_siglip_loss,
)
from khai_pytorch.ops.models.siglip2.utils.dual_checkpoint import convert_pas_state


def test_dual_embeddings_and_logits_match_hugging_face(staged_model):
    model = build_dual_encoder(staged_model.version, staged_model.root, staged_model.checkpoint).eval()
    images = staged_model.processor.image_processor(images=[Image.new("RGB", (12, 8), "red"),
                                                            Image.new("RGB", (8, 12), "blue")], return_tensors="pt")
    texts = staged_model.processor.tokenizer(["red shirt", "blue shirt"], padding="max_length", max_length=8,
                                             truncation=True, return_tensors="pt")
    with torch.inference_mode():
        expected_images = functional.normalize(staged_model.model.get_image_features(**images), dim=-1)
        expected_texts = functional.normalize(staged_model.model.get_text_features(**texts), dim=-1)
        torch.testing.assert_close(model.encode_image(images), expected_images)
        torch.testing.assert_close(model.encode_text(texts), expected_texts)
        torch.testing.assert_close(model(images, texts), expected_images @ expected_texts.T * torch.tensor(1.2).exp() - 3)
    assert model.to_inputs(texts)["input_ids"].dtype == torch.long


@pytest.mark.parametrize("prefix", ["model.backbone.inner.", "backbone.inner."])
def test_tao_checkpoint_uses_trained_outer_logits(staged_model, prefix):
    state = {prefix + key: value for key, value in staged_model.model.state_dict().items()}
    outer = "model." if prefix.startswith("model.") else ""
    state.update({outer + "logit_scale": torch.tensor(2.0), outer + "logit_bias": torch.tensor(-4.0)})
    path = staged_model.root / "tao.ckpt"
    torch.save({"state_dict": state, "epoch": 5}, path)
    model = build_dual_encoder(staged_model.version, staged_model.root, path)
    assert model.inner.logit_scale.shape == (1,)
    assert model.inner.logit_scale.item() == 2.0
    assert model.inner.logit_bias.item() == -4.0
    for key, value in staged_model.model.state_dict().items():
        if not key.startswith("logit_"):
            torch.testing.assert_close(model.inner.state_dict()[key], value)


@pytest.mark.parametrize("mutation", ["missing", "unexpected", "shape"])
def test_incomplete_or_wrong_weights_fail_strictly(staged_model, mutation):
    state = dict(staged_model.model.state_dict())
    key = "text_model.embeddings.token_embedding.weight"
    if mutation == "missing":
        del state[key]
    elif mutation == "unexpected":
        state["unexpected"] = torch.tensor(1)
    else:
        state[key] = torch.zeros(1)
    path = staged_model.root / "bad.pt"
    torch.save(state, path)
    with pytest.raises(RuntimeError):
        build_dual_encoder(staged_model.version, staged_model.root, path)


@pytest.mark.parametrize("state", [
    {"backbone.inner.weight": torch.ones(1)},
    {"model.backbone.inner.weight": torch.ones(1), "alien": torch.ones(1)},
    {"lora_A.weight": torch.ones(1)},
    {"vision.base_layer.weight": torch.ones(1)},
    {"backbone.inner.weight": torch.ones(1), "logit_scale": torch.tensor(float("nan")), "logit_bias": torch.ones(1)},
])
def test_unsupported_tao_exports_fail_clearly(state):
    with pytest.raises(ValueError):
        convert_pas_state(state)


def test_versioned_and_safetensors_checkpoints(tmp_path):
    path = tmp_path / "checkpoint.bin"
    save_file({"weight": torch.ones(1)}, path)
    assert read_state_dict(path)["weight"].item() == 1
    torch.save({"khai_siglip2_checkpoint_version": 1, "state_dict": {"weight": torch.ones(1)}}, path)
    assert read_state_dict(path)["weight"].item() == 1
    for version in (2, True, "1"):
        torch.save({"khai_siglip2_checkpoint_version": version, "state_dict": {"weight": torch.ones(1)}}, path)
        with pytest.raises(ValueError, match="version"):
            read_state_dict(path)
    torch.save({"state_dict": {"weight": "invalid"}}, path)
    with pytest.raises(ValueError, match="tensor state dict"):
        read_state_dict(path)


def test_query_wildcards_and_accessory_subsets():
    images = torch.tensor([[1, 2], [1, -1], [3, 2]])
    texts = torch.tensor([[1, -1], [-1, 2], [-1, -1]])
    assert attribute_matches(images, texts).tolist() == [[True, True, False], [True, False, True], [True, True, True]]
    images = torch.tensor([[2, 3, 0], [2, 0, 0], [0, 0, 0]])
    texts = torch.tensor([[2, 3], [2, 0], [0, 0]])
    assert accessory_matches(images, texts).tolist() == [[True, False, False], [True, True, False], [True, True, True]]
    assert accessory_matches(torch.empty(2, 0, dtype=torch.long), torch.empty(3, 0, dtype=torch.long)).all()


@pytest.mark.parametrize("kind", ["siglip", "metadata_masked", "accessory_masked"])
def test_loss_and_gradients_match_explicit_pair_reference(kind):
    logits = torch.tensor([[1.0, -2.0, 0.5], [-1.0, 2.0, 0.25], [0.1, 0.2, 3.0]], requires_grad=True)
    attributes = torch.tensor([[1], [1], [2]])
    accessories = torch.tensor([[3], [4], [0]])
    metadata = PairMetadata(attributes, attributes, accessories, accessories)
    ignored = {(0, 1), (1, 0)} if kind == "metadata_masked" else set()
    terms = [functional.softplus(-logits[i, j] if i == j else logits[i, j])
             for i in range(3) for j in range(3) if (i, j) not in ignored]
    expected = torch.stack(terms).sum() / 3
    actual = paired_siglip_loss(logits, metadata, kind)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                               torch.autograd.grad(expected, logits)[0])


def test_all_wildcard_queries_only_train_positive_diagonal():
    logits = torch.zeros(2, 2, requires_grad=True)
    metadata = PairMetadata(torch.tensor([[1], [2]]), torch.full((2, 1), -1))
    loss = paired_siglip_loss(logits, metadata, "metadata_masked")
    torch.testing.assert_close(loss, torch.tensor(2.0).log())
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.0], [0.0, -0.25]]))


def test_asymmetric_query_wildcards_mask_the_correct_logit_axis():
    logits = torch.zeros(2, 2, requires_grad=True)
    metadata = PairMetadata(torch.tensor([[1], [2]]), torch.tensor([[-1], [2]]))
    loss = paired_siglip_loss(logits, metadata, "metadata_masked")
    torch.testing.assert_close(loss, 1.5 * torch.tensor(2.0).log())
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.25], [0.0, -0.25]]))


def test_invalid_loss_metadata_is_rejected():
    with pytest.raises(ValueError, match="square"):
        paired_siglip_loss(torch.zeros(2, 3), None, "siglip")
    with pytest.raises(ValueError, match="requires aligned"):
        paired_siglip_loss(torch.zeros(2, 2), None, "metadata_masked")
    mismatch = PairMetadata(torch.tensor([[1], [2]]), torch.tensor([[2], [1]]))
    with pytest.raises(ValueError, match="paired image"):
        paired_siglip_loss(torch.zeros(2, 2), mismatch, "metadata_masked")
    with pytest.raises(ValueError, match="both image and text"):
        mismatch.compatibility("accessory_masked")
    with pytest.raises(ValueError, match="width"):
        attribute_matches(torch.zeros(2, 1), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="nonnegative"):
        accessory_matches(torch.tensor([[-1]]), torch.tensor([[1]]))


def test_local_snapshot_and_naflex_requirements(staged_model):
    with pytest.raises(ValueError, match="staged snapshot"):
        build_dual_encoder(staged_model.version, staged_model.root / "missing", staged_model.checkpoint)
    wrong_version = "siglip2-base-patch16-224" if "naflex" in staged_model.version else "siglip2-so400m-patch16-naflex"
    with pytest.raises(ValueError, match="architecture"):
        build_dual_encoder(wrong_version, staged_model.root, staged_model.checkpoint)
    if "naflex" in staged_model.version:
        model = build_dual_encoder(staged_model.version, staged_model.root, staged_model.checkpoint)
        with pytest.raises(ValueError, match="spatial_shapes"):
            model.encode_image({"pixel_values": torch.zeros(1, 16, 48)})


def test_fixed_release_image_size_must_match_the_staged_snapshot(staged_model):
    """The worker checks model.image_size against the staged architecture, not the variant id."""
    config = staged_model.configuration()
    architecture(config)
    config["model"]["image_size"] = 16
    if release(staged_model.version).is_dynamic:
        architecture(config)
    else:
        with pytest.raises(ValueError, match="vision_config.image_size"):
            architecture(config)


def test_release_records_come_from_core():
    """Release ids resolve through core's SIGLIP2_VARIANTS."""
    assert release("siglip2-g-384").hf_repo == "google/siglip2-giant-opt-patch16-384"
    with pytest.raises(ValueError, match="Unknown SigLIP2 version"):
        release("nope")


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2_pas"])
@pytest.mark.parametrize("change", [
    {"num_epochs": 0}, {"num_gpus": True}, {"grad_clip_norm": -1},
    {"optim": {"vision_lr": float("nan")}}, {"optim": {"betas": [0.9, 1.0]}},
    {"loss_type": "unsupported"}, {"pa_loss_weight": 1},
])
def test_training_config_rejects_invalid_values(model_id, change):
    """Core-owned constraints reject invalid current fields before either worker loads weights."""
    with pytest.raises(ValueError):
        pack_config(model_manifests()[model_id], {"train": change})


def test_text_config_requires_explicit_valid_values():
    """The generated model schema rejects invalid text settings."""
    manifest = model_manifests()["siglip2_pas"]
    for value in ({"text_max_length": 0}, {"text_max_length": True}, {"canonicalize_text": "yes"}):
        with pytest.raises(ValueError):
            pack_config(manifest, {"model": value})


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device and CUDA-enabled torch")
def test_cuda_forward_backward(staged_model):
    model = build_dual_encoder(staged_model.version, staged_model.root, staged_model.checkpoint).cuda()
    images = staged_model.processor.image_processor(images=Image.new("RGB", (8, 12), "red"), return_tensors="pt")
    texts = staged_model.processor.tokenizer("red shirt", padding="max_length", max_length=8, return_tensors="pt")
    logits = model(images, texts)
    loss = paired_siglip_loss(logits, None, "siglip")
    loss.backward()
    assert logits.is_cuda and torch.isfinite(loss)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
