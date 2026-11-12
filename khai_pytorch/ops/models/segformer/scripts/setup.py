# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch a public Hugging Face SegFormer and convert it to TAO's layout for this pack.

    python -m khai_pytorch.ops.models.segformer.scripts.setup --repo nvidia/segformer-b0-finetuned-ade-512-512 --output .khai/models/segformer-b0-ade

Writes ``model.pth`` (TAO keys) and ``config.json``: the pack configuration that reproduces
the Hugging Face model (ImageNet normalization, LayerNorm eps 1e-5, its class count).
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import torch

from khai_pytorch.ops.models.segformer.utils.checkpoint import read_state_dict

# MiT variant by (encoder widths, depths), as in models/backbones/mit.py; Hugging Face configs name both.
VARIANTS = {((32, 64, 160, 256), (2, 2, 2, 2)): "mit_b0", ((64, 128, 320, 512), (2, 2, 2, 2)): "mit_b1",
            ((64, 128, 320, 512), (3, 4, 6, 3)): "mit_b2", ((64, 128, 320, 512), (3, 4, 18, 3)): "mit_b3",
            ((64, 128, 320, 512), (3, 8, 27, 3)): "mit_b4", ((64, 128, 320, 512), (3, 6, 40, 3)): "mit_b5"}


def variant(hf):
    """The MiT variant of a Hugging Face SegFormer config, by its encoder widths and depths (``ValueError`` when
    none matches).
    """
    key = (tuple(hf["hidden_sizes"]), tuple(hf["depths"]))
    if key not in VARIANTS:
        raise ValueError(f"Hugging Face SegFormer widths/depths {key} match no MiT variant")
    return VARIANTS[key]


def main(argv=None):
    """Download ``--repo``; write its weights in TAO's layout (``model.pth``) and ``config.json`` into ``--output``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="nvidia/segformer-b0-finetuned-ade-512-512")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source = Path(snapshot_download(args.repo, allow_patterns=["*.json", "*.safetensors", "*.bin"]))
    hf = json.loads((source / "config.json").read_text())
    weights = source / "model.safetensors" if (source / "model.safetensors").is_file() else source / "pytorch_model.bin"
    backbone = variant(hf)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": read_state_dict(weights), "khai_model": "segformer", "source": args.repo}, args.output / "model.pth")
    classes = len(hf.get("id2label", {})) or 150
    config = {"model": {"backbone": backbone, "embed_dim": hf["decoder_hidden_size"], "layer_norm_eps": 1e-5},
              "num_classes": classes, "img_size": 512, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
              "task_options": {"class_ids": list(range(classes)), "ignore_index": 255}}
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps({"checkpoint": str(args.output / "model.pth"), "config": str(args.output / "config.json"),
                      "classes": classes, "source": args.repo}, indent=2))


if __name__ == "__main__":
    main()
