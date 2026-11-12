# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# TAO LoRALinear merge adapted to plain state dictionaries; see ../NOTICE.
"""Merge TAO's original/lora_A/lora_B linear layers using explicitly supplied training settings."""
from collections.abc import Mapping

import torch


def _merge_layer(state: Mapping[str, torch.Tensor], prefix: str, settings: Mapping[str, int | float]) -> torch.Tensor:
    """Validate and merge one TAO linear adapter at its original rank and scale."""
    names = tuple(prefix + suffix for suffix in ("original.weight", "lora_A", "lora_B"))
    if any(name not in state for name in names):
        raise ValueError(f"Incomplete TAO LoRA layer: {prefix}")
    weight, down, up = (state[name] for name in names)
    if any(value.ndim != 2 or not value.is_floating_point() for value in (weight, down, up)):
        raise ValueError(f"LoRA weights must be floating-point matrices: {prefix}")
    if down.shape != (settings["rank"], weight.shape[1]) or up.shape != (weight.shape[0], settings["rank"]):
        raise ValueError(f"LoRA rank or matrix shapes disagree with the training settings: {prefix}")
    if prefix + "weight" in state or prefix + "bias" in state:
        raise ValueError(f"LoRA checkpoint mixes merged and unmerged weights: {prefix}")
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    merged = (weight.to(dtype) + (settings["alpha"] / settings["rank"]) * (up.to(dtype) @ down.to(dtype))).to(weight.dtype)
    if not torch.isfinite(merged).all():
        raise ValueError(f"LoRA merge produced nonfinite weights: {prefix}")
    return merged


def merge_lora(state: Mapping[str, torch.Tensor], settings: Mapping[str, Mapping[str, int | float] | None] | None) -> dict[str, torch.Tensor]:
    """Fold TAO adapters into new base tensors; never mutate the source or discard unrecognized adapters."""
    prefixes = sorted(key.removesuffix("lora_A") for key in state if key.endswith(".lora_A"))
    if prefixes and settings is None:
        raise ValueError("TAO LoRA weights require explicit model.lora rank and alpha settings from training")
    if prefixes and settings is not None:
        used = {prefix.partition(".")[0].removesuffix("_model") for prefix in prefixes}
        configured = {tower for tower in ("vision", "text") if settings.get(tower) is not None}
        if used != configured:
            raise ValueError("LoRA tower settings must match exactly the adapters in the checkpoint")
    merged = dict(state)
    for prefix in prefixes:
        merged[prefix + "weight"] = _merge_layer(state, prefix, settings[prefix.partition(".")[0].removesuffix("_model")])
        for suffix in ("original.weight", "lora_A", "lora_B"):
            del merged[prefix + suffix]
        if prefix + "original.bias" in merged:
            merged[prefix + "bias"] = merged.pop(prefix + "original.bias")
    leftover = [key for key in merged if "lora_" in key or ".original." in key or ".base_layer." in key]
    if leftover:
        raise ValueError(f"Unsupported or incomplete LoRA tensors: {leftover[:5]}")
    return merged


class LoRALinear(torch.nn.Module):
    """Trainable low-rank residual using TAO's original/lora_A/lora_B state layout."""

    def __init__(self, original: torch.nn.Linear, settings: Mapping[str, int | float]) -> None:
        """Freeze the original projection and initialize a zero-output adapter."""
        super().__init__()
        self.original = original.requires_grad_(False)
        self.rank = int(settings["rank"])
        self.scaling = settings["alpha"] / self.rank
        self.dropout = torch.nn.Dropout(settings["dropout"])
        self.lora_A = torch.nn.Parameter(original.weight.new_empty(self.rank, original.in_features))
        self.lora_B = torch.nn.Parameter(original.weight.new_zeros(original.out_features, self.rank))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Add the scaled adapter residual to the frozen projection."""
        return self.original(inputs) + self.scaling * (self.dropout(inputs) @ self.lora_A.T @ self.lora_B.T)


def configure_training(model: torch.nn.Module, config: Mapping) -> None:
    """Apply tower freezing/full tuning/LoRA before constructing the optimizer."""
    options = config["peft"]
    for name in ("vision", "text"):
        tower = getattr(model, name + "_model")
        frozen = config["model"]["freeze_" + name + "_encoder"]
        if not options["enabled"]:
            tower.requires_grad_(not frozen)
            continue
        settings = options[name]
        mode = settings["mode"]
        if settings["enabled"] is not None and settings["enabled"] != (mode != "frozen"):
            raise ValueError(f"peft.{name}.enabled disagrees with its mode")
        if frozen and mode != "frozen":
            raise ValueError(f"model.freeze_{name}_encoder conflicts with peft.{name}.mode")
        tower.requires_grad_(False)
        if mode == "frozen":
            continue
        layers = tower.encoder.layers
        count = settings["num_last_blocks"]
        if count > len(layers):
            raise ValueError(f"peft.{name}.num_last_blocks exceeds the tower depth")
        selected = layers[-count:] if count else layers
        if mode == "full":
            for layer in selected:
                layer.requires_grad_(True)
            continue
        targets = set(settings["target_modules"])
        found = set()
        for layer in selected:
            for path, module in list(layer.named_modules()):
                if isinstance(module, torch.nn.Linear) and path.rpartition(".")[2] in targets:
                    parent_path, _, attr = path.rpartition(".")
                    parent = layer.get_submodule(parent_path) if parent_path else layer
                    setattr(parent, attr, LoRALinear(module, settings))
                    found.add(attr)
        if not targets or found != targets:
            raise ValueError(f"peft.{name}.target_modules did not match projections: {sorted(targets - found)}")
    for name in ("logit_scale", "logit_bias"):
        getattr(model, name).requires_grad_(options["train_logit_calibration"])
    if config["train"]["grad_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Training configuration freezes every model parameter")
