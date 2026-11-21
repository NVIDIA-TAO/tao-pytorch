# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regressions for the SO400M legacy TAO checkpoint layout and explicit LoRA merging."""

import pytest
import torch
from PIL import Image
from siglip2_support import legacy_checkpoint, single_thread, staged_model  # noqa: F401
from torch.nn import functional

from khai.op.loader import model_manifests, pack_config
from khai_pytorch.ops.models.siglip2.utils.checkpoint import read_state_dict
from khai_pytorch.ops.models.siglip2.model.dual_encoder import build_dual_encoder
from khai_pytorch.ops.models.siglip2.utils.dual_checkpoint import convert_pas_state
from khai_pytorch.ops.models.siglip2.utils.lora import merge_lora


def validated_lora(values):
    """Validate adapter configuration through the normal catalog loader, over defaults without adapters (the
    PAS defaults carry the catalog checkpoint's, which would fill in what ``values`` leaves out)."""
    manifest = model_manifests()["siglip2_pas"]
    manifest["defaults"]["model"]["lora"] = None
    return pack_config(manifest, {"model": {"lora": values}})["model"]["lora"]


def test_legacy_lora_embeddings_and_logits_match_unmerged_forward(staged_model, legacy_checkpoint):
    source, reference = legacy_checkpoint
    before = reference.vision_model.encoder.layers[0].self_attn.q_proj.original.weight.detach().clone()
    model = build_dual_encoder(staged_model.version, staged_model.root, source).eval()
    images = staged_model.processor.image_processor(images=Image.new("RGB", (12, 8), "red"), return_tensors="pt")
    texts = staged_model.processor.tokenizer("red shirt", padding="max_length", max_length=8, return_tensors="pt")
    with torch.inference_mode():
        image_vectors = functional.normalize(reference.get_image_features(**images), dim=-1)
        text_vectors = functional.normalize(reference.get_text_features(**texts), dim=-1)
        torch.testing.assert_close(model.encode_image(images), image_vectors, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(model.encode_text(texts), text_vectors, atol=2e-6, rtol=1e-5)
        logits = reference.logit_scale.exp() * image_vectors @ text_vectors.T + reference.logit_bias
        torch.testing.assert_close(model(images, texts), logits, atol=2e-6, rtol=1e-5)
    assert model.inner.logit_scale.shape == model.inner.logit_bias.shape == (1,)
    assert not torch.equal(model.inner.vision_model.encoder.layers[0].self_attn.q_proj.weight, before)
    torch.testing.assert_close(reference.vision_model.encoder.layers[0].self_attn.q_proj.original.weight, before)


def test_legacy_adapters_require_explicit_settings(legacy_checkpoint):
    source, _ = legacy_checkpoint
    with pytest.raises(ValueError, match="explicit model.lora"):
        convert_pas_state(read_state_dict(source.path))
    assert validated_lora(source.lora) == source.lora


def test_legacy_full_model_uses_inner_logits(staged_model):
    state = {"model.backbone.inner." + key: value for key, value in staged_model.model.state_dict().items()}
    state["model.backbone.mask"] = torch.ones(1, 1, dtype=torch.int32)
    for name in ("logit_scale", "logit_bias"):
        state["model.backbone.inner." + name] = state["model.backbone.inner." + name].reshape(())
    converted = convert_pas_state(state)
    assert set(converted) == set(staged_model.model.state_dict())
    for name in ("logit_scale", "logit_bias"):
        torch.testing.assert_close(converted[name], staged_model.model.state_dict()[name])
    state["model.logit_scale"] = torch.tensor(7.0)
    with pytest.raises(ValueError, match="both trained outer"):
        convert_pas_state(state)
    state["model.logit_bias"] = torch.tensor(-8.0)
    converted = convert_pas_state(state)
    assert converted["logit_scale"].item() == 7.0 and converted["logit_bias"].item() == -8.0


@pytest.mark.parametrize("mask", [torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1), torch.ones(2, dtype=torch.int32)])
def test_only_the_known_constant_backbone_mask_can_be_removed(staged_model, mask):
    state = {"backbone.inner." + key: value for key, value in staged_model.model.state_dict().items()}
    state["backbone.mask"] = mask
    with pytest.raises(ValueError, match="constant int32"):
        convert_pas_state(state)


@pytest.fixture
def adapter_state():
    """One non-square linear adapter to expose accidental transposes and rank assumptions."""
    return {"vision_model.layer.original.weight": torch.ones(3, 4),
            "vision_model.layer.original.bias": torch.ones(3),
            "vision_model.layer.lora_A": torch.full((2, 4), 0.5),
            "vision_model.layer.lora_B": torch.full((3, 2), 0.25)}


def test_merge_preserves_dtype_bias_and_source(adapter_state):
    state = {key: tensor.half() for key, tensor in adapter_state.items()}
    settings = {"vision": {"rank": 2, "alpha": 8}}
    converted = merge_lora(state, settings)
    assert set(converted) == {"vision_model.layer.weight", "vision_model.layer.bias"}
    torch.testing.assert_close(converted["vision_model.layer.weight"], torch.full((3, 4), 2.0, dtype=torch.float16))
    torch.testing.assert_close(converted["vision_model.layer.bias"], state["vision_model.layer.original.bias"])
    assert state["vision_model.layer.original.weight"].eq(1).all()
    assert set(state) == set(adapter_state)


@pytest.mark.parametrize("change", ["missing_a", "missing_b", "missing_weight", "bad_shape", "nonfinite", "mixed"])
def test_incomplete_or_ambiguous_adapters_are_rejected(adapter_state, change):
    prefix = "vision_model.layer."
    if change.startswith("missing"):
        suffix = {"missing_a": "lora_A", "missing_b": "lora_B", "missing_weight": "original.weight"}[change]
        del adapter_state[prefix + suffix]
    elif change == "bad_shape":
        adapter_state[prefix + "lora_B"] = torch.ones(3, 3)
    elif change == "nonfinite":
        adapter_state[prefix + "lora_B"].fill_(float("nan"))
    else:
        adapter_state[prefix + "weight"] = torch.zeros(3, 4)
    with pytest.raises(ValueError):
        merge_lora(adapter_state, {"vision": {"rank": 2, "alpha": 8}})


def test_wrong_rank_and_tower_settings_are_rejected(adapter_state):
    with pytest.raises(ValueError, match="rank"):
        merge_lora(adapter_state, {"vision": {"rank": 3, "alpha": 8}})
    with pytest.raises(ValueError, match="tower settings"):
        merge_lora(adapter_state, {"text": {"rank": 2, "alpha": 8}})
    with pytest.raises(ValueError, match="tower settings"):
        merge_lora(adapter_state, {"vision": {"rank": 2, "alpha": 8}, "text": {"rank": 2, "alpha": 8}})


@pytest.mark.parametrize("values", [{}, {"unexpected": {}}, {"vision": {"rank": 0, "alpha": 8}},
                                    {"text": {"rank": 2, "alpha": float("nan")}},
                                    {"text": {"rank": True, "alpha": 8}},
                                    {"text": {"rank": 2, "alpha": True}}])
def test_lora_settings_do_not_guess_or_coerce(values):
    with pytest.raises(ValueError):
        validated_lora(values)
    assert validated_lora(None) is None


def test_single_tower_lora_settings_roundtrip():
    settings = {"vision": {"rank": 2, "alpha": 8}}
    assert validated_lora(settings) == {"vision": {"rank": 2, "alpha": 8}, "text": None}
    assert settings == {"vision": {"rank": 2, "alpha": 8}}


@pytest.mark.parametrize("values", [{"vision": []}, {"text": "rank=2"}, {"vision": None}])
def test_lora_settings_reject_missing_or_invalid_tower_options(values):
    with pytest.raises(ValueError):
        validated_lora(values)
