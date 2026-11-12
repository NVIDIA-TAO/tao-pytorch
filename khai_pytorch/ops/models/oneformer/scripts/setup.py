# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch a released OneFormer (Swin) and prepare it for this pack.

    python -m khai_pytorch.ops.models.oneformer.scripts.setup --repo shi-labs/oneformer_ade20k_swin_tiny --output .khai/models/oneformer-swin-t-ade

The SHI Labs repositories on Hugging Face ship the original OneFormer checkpoint (``*.pth``, TAO's module names)
beside the transformers export, plus the CLIP tokenizer files. This writes:

- ``model.pth``: the original weights as a plain ``{"state_dict", "criterion", "khai_model", "source"}`` file (read
  with ``weights_only``);
- ``tokenizer/``: the CLIP tokenizer files;
- ``config.json``: the pack configuration for that checkpoint (architecture and class names from the repository's
  ``config.json``, test sizes from its processor, ``tokenizer`` = the ``tokenizer/`` folder).
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import torch

from khai_pytorch.ops.models.oneformer.utils.checkpoint import read_state_dict


def pack_config(hf, processor, tokenizer):
    """The pack configuration of a release: architecture, classes and class names from its ``config.json`` (``hf``),
    normalization and test sizes from its ``processor`` config, and the ``tokenizer`` folder.
    """
    swin = hf["backbone_config"]
    size = processor.get("size", {})
    names = [hf["id2label"][str(i)] for i in range(len(hf["id2label"]))] if hf.get("id2label") else None
    return {
        "model": {
            "backbone": {"name": "D2SwinTransformer", "swin": {
                "pretrain_img_size": swin.get("image_size", 224), "patch_size": swin.get("patch_size", 4),
                "embed_dim": swin["embed_dim"], "depths": swin["depths"], "num_heads": swin["num_heads"],
                "window_size": swin["window_size"], "mlp_ratio": swin.get("mlp_ratio", 4.0), "qkv_bias": swin.get("qkv_bias", True),
                "drop_path_rate": swin.get("drop_path_rate", 0.3), "ape": swin.get("use_absolute_embeddings", False)}},
            "sem_seg_head": {"convs_dim": hf["conv_dim"], "mask_dim": hf["mask_dim"], "norm": hf["norm"],
                             "common_stride": hf["common_stride"], "transformer_enc_layers": hf["encoder_layers"],
                             "num_classes": hf["num_classes"]},
            "one_former": {"hidden_dim": hf["hidden_dim"], "nheads": hf["num_attention_heads"], "dim_feedforward": hf["dim_feedforward"],
                           "dec_layers": hf["decoder_layers"], "class_dec_layers": hf["query_dec_layers"],
                           "pre_norm": hf["pre_norm"], "enforce_input_proj": hf["enforce_input_proj"],
                           "num_object_queries": hf["num_queries"], "dropout": hf["dropout"], "use_task_norm": hf["use_task_norm"],
                           "class_weight": hf["class_weight"], "mask_weight": hf["mask_weight"], "dice_weight": hf["dice_weight"],
                           "contrastive_weight": hf["contrastive_weight"], "no_object_weight": hf["no_object_weight"],
                           "contrastive_temperature": hf["contrastive_temperature"], "train_num_points": hf["train_num_points"],
                           "oversample_ratio": hf["oversample_ratio"], "importance_sample_ratio": hf["importance_sample_ratio"]},
            "text_encoder": {"context_length": hf["text_encoder_context_length"], "width": hf["text_encoder_width"],
                             "num_layers": hf["text_encoder_num_layers"], "vocab_size": hf["text_encoder_vocab_size"],
                             "proj_num_layers": hf["text_encoder_proj_layers"], "n_ctx": hf["text_encoder_n_ctx"]}},
        "dataset": {"task_seq_len": hf["task_seq_len"], "max_seq_len": hf["max_seq_len"],
                    "pixel_mean": processor.get("image_mean", [0.485, 0.456, 0.406]),
                    "pixel_std": processor.get("image_std", [0.229, 0.224, 0.225]),
                    "test_min_size": size.get("shortest_edge", 512), "test_max_size": size.get("longest_edge", 2048)},
        "tokenizer": str(tokenizer), "task_padding": "zero", "class_names": names,
        "task_options": {"class_ids": list(range(hf["num_classes"])), "ignore_index": hf.get("ignore_value", 255)},
    }


def main(argv=None):
    """Download ``--repo``; write its original weights, CLIP tokenizer and pack configuration into ``--output``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="shi-labs/oneformer_ade20k_swin_tiny")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source = Path(snapshot_download(args.repo, allow_patterns=["*.json", "*.txt", "*.pth"]))
    originals = sorted(source.glob("*.pth"))
    if len(originals) != 1:
        raise SystemExit(f"Expected one original OneFormer .pth in {args.repo}, found {[p.name for p in originals]}")
    hf = json.loads((source / "config.json").read_text())
    if hf.get("backbone_config", {}).get("model_type") not in (None, "swin"):
        raise SystemExit("Only Swin-backbone OneFormer releases are ported (DiNAT needs the compiled NATTEN kernels)")
    processor = json.loads((source / "preprocessor_config.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = args.output / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    for name in ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"):
        if (source / name).is_file():
            (tokenizer / name).write_bytes((source / name).read_bytes())
    state, criterion = read_state_dict(originals[0])
    torch.save({"state_dict": state, "criterion": criterion, "khai_model": "oneformer", "source": f"{args.repo}/{originals[0].name}"},
               args.output / "model.pth")
    config = pack_config(hf, processor, tokenizer.resolve())
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps({"checkpoint": str(args.output / "model.pth"), "config": str(args.output / "config.json"),
                      "classes": hf["num_classes"], "source": args.repo}, indent=2))


if __name__ == "__main__":
    main()
