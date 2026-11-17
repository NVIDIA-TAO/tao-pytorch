# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a complete SigLIP2/PAS YAML experiment using staged local assets (TAO-style; ``khai-op`` runs the same flows).

Training on several GPUs launches its ranks through the core trainer (``khai_pytorch.ops.lightning.launch``).
"""
import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from khai_pytorch.ops.components.trainer import TrainingJob
from khai.op.loader import load_entry, load_manifest, pack_config
from khai_pytorch.ops.plugin import PLUGIN
from khai_pytorch.ops.models.siglip2.dataloader.experiments import read_images, read_pairs
from khai_pytorch.ops.models.siglip2.scripts.export import export_onnx, generate_engine
from khai_pytorch.ops.models.siglip2.scripts.retrieval import evaluate_pairs, infer_images
from khai_pytorch.ops.models.siglip2.utils.experiment import required_path


def _output(config: dict[str, Any], operation: str, requested: Path | None) -> Path:
    """Resolve an explicitly configured operation output directory."""
    value = requested or config[operation]["results_dir"] or config["results_dir"]
    if not value or str(value) == "???":
        raise ValueError("Set --output or results_dir for this operation")
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Load inherited defaults/YAML and execute one operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["train", "evaluate", "inference", "export", "gen_trt_engine"])
    # siglip2-pas is khai's built-in model; base siglip2 resolves only where its configuration is
    # declared (this repository's tests), until it moves to khai.
    parser.add_argument("--model", choices=["siglip2-pas", "siglip2"], default="siglip2-pas")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    text = args.config.read_text()
    raw = json.loads(text) if args.config.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("Experiment configuration must be a YAML object")
    pack_dir = PLUGIN.packs_root / args.model.replace("-", "_")
    manifest = load_manifest(pack_dir)
    config = pack_config(manifest, raw)
    if args.operation == "gen_trt_engine":
        print(json.dumps({"engine": str(generate_engine(config))}))
        return
    options = config[args.operation]
    if args.operation in {"evaluate", "inference"}:
        if options["num_gpus"] != 1 or options["num_nodes"] != 1:
            raise ValueError("Standalone evaluation/inference currently supports one device on one node")
        if len(options["gpu_ids"]) != 1:
            raise ValueError("Standalone evaluation/inference requires one GPU index")
        if config["device"] == "cuda":
            config["device"] = f"cuda:{options['gpu_ids'][0]}"
        if options["trt_engine"] is not None:
            raise ValueError("TensorRT inference is not implemented; use a PyTorch checkpoint")
    checkpoint = args.checkpoint or options.get("checkpoint") or config["train"]["pretrained_model_path"]
    checkpoint = required_path(str(checkpoint) if checkpoint else None, "checkpoint")
    pack = load_entry(pack_dir, manifest)(manifest, pack_dir, config)
    output = _output(config, args.operation, args.output)
    if args.operation == "train":
        data = read_pairs(config["dataset"]["train"]["datasets"])
        job = TrainingJob(data.rows, data.image_root, output)
    pack.prepare(args.operation)
    pack.load(checkpoint)
    if args.operation == "train":
        result = {"checkpoint": str(pack.train(job))}
    elif args.operation == "export":
        result = {"onnx": [str(path) for path in export_onnx(pack, output)]}
    else:
        if args.operation == "evaluate":
            result = evaluate_pairs(pack, read_pairs(options["datasets"]), options)
        else:
            result = infer_images(pack, read_images(options["datasets"]), options)
        (output / (args.operation + ".json")).write_text(json.dumps(result, allow_nan=False))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
