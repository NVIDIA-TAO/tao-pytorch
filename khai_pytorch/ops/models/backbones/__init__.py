# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backbones shared by the model packs, copied from NVIDIA TAO PyTorch ``cv/backbone_v2`` (Apache-2.0).

    backbone_base.py         BackboneBase (TAO)                      used by swin
    swin.py, swin_utils.py   Swin Transformer; named VARIANTS        mask_grounding_dino, oneformer
    mit.py                   Mix Transformer mit_b0..mit_b5          segformer
    dino_v3.py               DINOv3 ViT (timm)                       dinov3
    siglip2.py               SigLIP2 vision tower (Hugging Face)     siglip2
    depth_anything_v2/       Depth Anything V2 (DINOv2 ViT + DPT)    foundation_stereo
    edgenext.py              EdgeNeXt encoder (stem, stages)         foundation_stereo

Networks only: packs keep their model-specific adapters and load their own weights. Not a pack (no
manifest), so ``discover()`` skips it; bindings hash it with the pack through
``khai.op.loader.shared_sources()``.
"""
