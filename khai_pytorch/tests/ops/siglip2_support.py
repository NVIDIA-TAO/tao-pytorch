# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny local Hugging Face models for SigLIP2 parity and worker-component tests."""
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Siglip2Config, Siglip2ImageProcessor, Siglip2Model, Siglip2Processor, SiglipConfig, SiglipImageProcessor, SiglipModel, SiglipProcessor
from dataclasses import dataclass
import copy
from pathlib import Path
from typing import Any

import pytest
import torch

import khai_pytorch
from khai_pytorch.ops.models.siglip2.utils.dual_checkpoint import PasCheckpoint
from khai.core.cv.config import load_model

SIGLIP2_PACK_DIR = Path(khai_pytorch.__file__).parent / "ops" / "models" / "siglip2"  # the installed pack folder, independent of the working directory


@dataclass
class StagedModel:
    """A staged architecture/tokenizer/checkpoint and its independent Hugging Face reference."""

    root: Path
    checkpoint: Path
    model: Any
    processor: Any
    version: str

    def configuration(self) -> dict[str, Any]:
        """siglip2-pas's default (LoRA) preset sized for this one-layer model on the CPU: LoRA on the last (only)
        block of both towers at rank 2 (the preset's alpha/rank of 2), no adapter dropout, fp32 (fp16 needs
        CUDA), tiny batches and learning rates large enough to move the weights in a few steps."""
        lora = {"num_last_blocks": 1, "rank": 2, "alpha": 4, "dropout": 0.0}
        return load_model("siglip2-pas", {
            "device": "cpu", "model": {"variant": self.version, "snapshot": str(self.root),
                "image_size": 8, "text_max_length": 8, "canonicalize_text": True, "lora": None},
            "task_options": {"trace_depth": 0},
            "dataset": {"train": {"batch_size": 2, "num_workers": 0}, "val": {"num_workers": 0}},
            "train": {"num_epochs": 2, "seed": 7, "accumulation_steps": 2, "precision": "fp32",
                "optim": {"vision_lr": 0.001, "text_lr": 0.001, "logit_lr": 0.001,
                          "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8, "warmup_steps": 1}},
            "peft": {"vision": lora, "text": lora},
        })


@pytest.fixture(autouse=True)
def single_thread():
    """Keep tiny CPU networks fast without changing the surrounding test environment."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=["fixed", "naflex"])
def staged_model(tmp_path, request):
    """Stage both supported Hugging Face architecture families without downloads."""
    common = {"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2}
    text = {**common, "vocab_size": 8, "max_position_embeddings": 8, "pad_token_id": 0, "eos_token_id": 2}
    tokenizer = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "red": 3, "blue": 4, "shirt": 5},
                                          unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]",
                                       eos_token="[EOS]", model_input_names=["input_ids", "attention_mask"])
    with torch.random.fork_rng():
        torch.manual_seed(7)
        if request.param == "fixed":
            model = SiglipModel(SiglipConfig(text_config=text, vision_config={**common, "image_size": 8, "patch_size": 4}))
            processor = SiglipProcessor(SiglipImageProcessor(size={"height": 8, "width": 8}), tokenizer)
            version = "siglip2-base-patch16-224"
        else:
            model = Siglip2Model(Siglip2Config(text_config=text, vision_config={**common, "patch_size": 4, "num_patches": 16}))
            processor = Siglip2Processor(Siglip2ImageProcessor(patch_size=4, max_num_patches=16), tokenizer)
            version = "siglip2-so400m-patch16-naflex"
    model.eval()
    with torch.no_grad():
        model.logit_scale.fill_(1.2)
        model.logit_bias.fill_(-3.0)
    root = tmp_path / "snapshot"
    model.config.save_pretrained(root)
    processor.save_pretrained(root)
    checkpoint = root / "weights.pt"
    torch.save(model.state_dict(), checkpoint)
    return StagedModel(root, checkpoint, model, processor, version)


class ReferenceLora(torch.nn.Module):
    """Independent unmerged forward reference, including dropout that must be disabled for inference."""

    def __init__(self, original, options):
        """Keep separate low-rank tensors for an independent merge reference."""
        super().__init__()
        self.original = original
        self.lora_A = torch.nn.Parameter(torch.randn(options["rank"], original.in_features) * 0.1)
        self.lora_B = torch.nn.Parameter(torch.randn(original.out_features, options["rank"]) * 0.1)
        self.dropout = torch.nn.Dropout(0.2)
        self.scaling = options["alpha"] / options["rank"]

    def forward(self, inputs):
        """Apply the base linear and the separate low-rank residual."""
        return self.original(inputs) + self.scaling * (self.dropout(inputs) @ self.lora_A.T @ self.lora_B.T)


@pytest.fixture
def legacy_checkpoint(staged_model):
    """Old TAO layout: two LoRA towers, scalar inner logits, and the constant backbone mask."""
    reference = copy.deepcopy(staged_model.model)
    settings = {"vision": {"rank": 2, "alpha": 6}, "text": {"rank": 3, "alpha": 1.5}}
    with torch.random.fork_rng():
        torch.manual_seed(11)
        for name in ("vision", "text"):
            tower = getattr(reference, name + "_model")
            for layer in tower.encoder.layers:
                for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    original = getattr(layer.self_attn, projection)
                    setattr(layer.self_attn, projection, ReferenceLora(original, settings[name]))
    reference.eval()
    state = {"model.backbone.inner." + key: value for key, value in reference.state_dict().items()}
    for key in ("logit_scale", "logit_bias"):
        state["model.backbone.inner." + key] = state["model.backbone.inner." + key].reshape(())
    state["model.backbone.mask"] = torch.ones(1, 1, dtype=torch.int32)
    path = staged_model.root / "legacy-lora.pth"
    torch.save({"state_dict": state, "epoch": 2, "optimizer_states": []}, path)
    return PasCheckpoint(path, settings), reference
