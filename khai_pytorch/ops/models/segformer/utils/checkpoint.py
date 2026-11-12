# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer checkpoint keys: TAO/mmseg/NVlabs translation (from TAO's utils/checkpoint.py) and Hugging Face conversion."""
import re

import torch

from khai_pytorch.ops import checkpoints
WRAPPERS = ("module.", "_orig_mod.", "model.")


def translate(key):
    """TAO SegFormer key translation: strip wrappers; mmseg ``decode_head`` -> ``decoder``; fuse conv/bn indices."""
    while True:
        prefix = next((p for p in WRAPPERS if key.startswith(p)), None)
        if prefix is None:
            break
        key = key[len(prefix):]
    if key.startswith("decode_head."):
        key = "decoder." + key[len("decode_head."):]
    return key.replace(".linear_fuse.conv.", ".linear_fuse.0.").replace(".linear_fuse.bn.", ".linear_fuse.1.")


def read_state_dict(path):
    """A plain tensor state dict from safetensors, or a torch file holding one (optionally under state_dict/model)."""
    value = checkpoints.load(path)
    state = value.get("state_dict", value.get("model", value)) if isinstance(value, dict) else None
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("A SegFormer checkpoint must hold a non-empty tensor state dict")
    if any(k.startswith("segformer.") for k in state):
        state = from_huggingface(state)
    return {translate(k): v for k, v in state.items()}


def load(model, path, mode="strict"):
    """Load ``path`` into ``model``. ``strict``: exact keys and shapes; ``compatible``: TAO's shape-compatible subset."""
    state = read_state_dict(path)
    target = model.state_dict()
    if mode == "strict":
        model.load_state_dict(state, strict=True)
        return {"loaded": len(state), "kept_initialized": 0}
    loaded = {k: v for k, v in state.items() if k in target and target[k].shape == v.shape}
    if not loaded:
        raise ValueError("No checkpoint tensor matches this SegFormer configuration")
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "kept_initialized": len(set(target) - set(loaded))}


def from_huggingface(state):
    """Hugging Face ``SegformerForSemanticSegmentation`` / ``SegformerModel`` weights -> TAO SegFormer keys."""
    out, kv = {}, {}
    for key, value in state.items():
        k = key[len("segformer."):] if key.startswith("segformer.") else key
        m = re.match(r"encoder\.patch_embeddings\.(\d)\.(proj|layer_norm)\.(weight|bias)$", k)
        if m:
            out[f"backbone.patch_embed{int(m[1]) + 1}.{'proj' if m[2] == 'proj' else 'norm'}.{m[3]}"] = value
            continue
        m = re.match(r"encoder\.layer_norm\.(\d)\.(weight|bias)$", k)
        if m:
            out[f"backbone.norm{int(m[1]) + 1}.{m[2]}"] = value
            continue
        m = re.match(r"encoder\.block\.(\d)\.(\d+)\.(.+)$", k)
        if m:
            stage, index, rest = int(m[1]) + 1, m[2], m[3]
            prefix = f"backbone.block{stage}.{index}."
            names = {"layer_norm_1": "norm1", "layer_norm_2": "norm2", "attention.self.query": "attn.q",
                     "attention.self.sr": "attn.sr", "attention.self.layer_norm": "attn.norm",
                     "attention.output.dense": "attn.proj", "mlp.dense1": "mlp.fc1", "mlp.dwconv.dwconv": "mlp.dwconv.dwconv",
                     "mlp.dense2": "mlp.fc2"}
            module, param = rest.rsplit(".", 1)
            if module in ("attention.self.key", "attention.self.value"):
                kv.setdefault((prefix, param), {})[module.rsplit(".", 1)[1]] = value
                continue
            out[prefix + names[module] + "." + param] = value
            continue
        m = re.match(r"decode_head\.linear_c\.(\d)\.proj\.(weight|bias)$", k)
        if m:
            out[f"decoder.linear_c{int(m[1]) + 1}.proj.{m[2]}"] = value
            continue
        m = re.match(r"decode_head\.linear_fuse\.weight$", k)
        if m:
            out["decoder.linear_fuse.0.weight"] = value
            out["decoder.linear_fuse.0.bias"] = torch.zeros(value.shape[0], dtype=value.dtype)  # HF fuse has no bias.
            continue
        m = re.match(r"decode_head\.batch_norm\.(.+)$", k)
        if m:
            out[f"decoder.linear_fuse.1.{m[1]}"] = value
            continue
        m = re.match(r"decode_head\.classifier\.(weight|bias)$", k)
        if m:
            out[f"decoder.linear_pred.{m[1]}"] = value
            continue
        raise ValueError(f"Unrecognized Hugging Face SegFormer key: {key}")
    for (prefix, param), parts in kv.items():
        out[f"{prefix}attn.kv.{param}"] = torch.cat([parts["key"], parts["value"]], dim=0)  # TAO fuses key/value.
    return out
