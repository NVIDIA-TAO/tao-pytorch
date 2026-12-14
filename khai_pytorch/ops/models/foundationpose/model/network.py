# SPDX-License-Identifier: LicenseRef-NVIDIA-FoundationPose
# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Release-compatible RGB+XYZ refiner and multi-candidate scorer for FoundationPose v1.

The module names below form part of the released checkpoint format.
The original FoundationPose license accompanies this package.
"""
import math

import torch
from torch import nn


class _ConvBNReLU(nn.Module):
    """Convolution followed by batch normalization and ReLU."""

    def __init__(self, in_channels, out_channels, kernel, stride):
        """Build the convolution with the requested channel counts, kernel and stride."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel, stride, padding=kernel // 2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features):
        """Return the rectified feature maps."""
        return self.net(features)


class _ResidualBlock(nn.Module):
    """Two 3-by-3 convolutions with an identity skip connection."""

    def __init__(self, channels):
        """Build two normalized convolutions that preserve the feature map shape."""
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, features):
        """Add the residual to the input features and apply ReLU."""
        hidden = self.relu(self.bn1(self.conv1(features)))
        return self.relu(self.bn2(self.conv2(hidden)) + features)


class _Position(nn.Module):
    """Fixed sinusoidal position encoding for flattened spatial tokens."""

    def __init__(self):
        """Register 512-dimensional embeddings for the first 400 positions."""
        super().__init__()
        positions = torch.arange(400, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, 512, 2, dtype=torch.float32) * (-math.log(10000) / 512))
        pe = torch.zeros(1, 400, 512)
        pe[0, :, 0::2] = (positions * frequencies).sin()
        pe[0, :, 1::2] = (positions * frequencies).cos()
        self.register_buffer("pe", pe)

    def forward(self, tokens):
        """Add the positional embedding for each spatial token."""
        if tokens.shape[1] > self.pe.shape[1]:
            raise ValueError("The released positional embedding supports at most 400 spatial tokens")
        return tokens + self.pe[:, :tokens.shape[1]]


def _encoders():
    """Build the shared RGB+XYZ encoder and the encoder for concatenated pair features."""
    shared = nn.Sequential(
        _ConvBNReLU(6, 64, 7, 2),
        _ConvBNReLU(64, 128, 3, 2),
        _ResidualBlock(128),
        _ResidualBlock(128),
    )
    fused = nn.Sequential(
        _ResidualBlock(256),
        _ResidualBlock(256),
        _ConvBNReLU(256, 512, 3, 2),
        _ResidualBlock(512),
        _ResidualBlock(512),
    )
    return shared, fused


def _pair_tokens(rendered, observed, shared, fused, position):
    """Encode each rendered and observed crop pair as a sequence of spatial tokens."""
    if rendered.ndim != 4 or rendered.shape != observed.shape or rendered.shape[1] != 6:
        raise ValueError("Expected matching [N,6,H,W] rendered and observed RGB+XYZ tensors")
    if rendered.shape[0] == 0:
        raise ValueError("At least one rendered/observed pair is required")
    render_features, scene_features = shared(torch.cat((rendered, observed))).chunk(2)
    features = fused(torch.cat((render_features, scene_features), dim=1))
    return position(features.flatten(2).transpose(1, 2))


def _delta_head():
    """Build a transformer head that predicts a three-component update per token."""
    return nn.Sequential(
        nn.TransformerEncoderLayer(512, nhead=4, dim_feedforward=512, batch_first=True),
        nn.Linear(512, 3),
    )


class RefineNet(nn.Module):
    """Predict radius-normalized translation and a raw normalized rotation vector."""

    def __init__(self):
        """Build the crop encoders and separate translation and rotation heads."""
        super().__init__()
        self.encodeA, self.encodeAB = _encoders()
        self.pos_embed = _Position()
        self.trans_head = _delta_head()
        self.rot_head = _delta_head()

    def forward(self, rendered, observed):
        """Return translation and rotation updates averaged over each pair's spatial tokens."""
        tokens = _pair_tokens(rendered, observed, self.encodeA, self.encodeAB, self.pos_embed)
        return {"trans": self.trans_head(tokens).mean(dim=1), "rot": self.rot_head(tokens).mean(dim=1)}


class ScoreNetMultiPair(nn.Module):
    """Rank L consecutive candidates per object with spatial and candidate attention."""

    def __init__(self):
        """Build the crop encoders, spatial and candidate attention, and scoring layer."""
        super().__init__()
        self.encoderA, self.encoderAB = _encoders()
        self.att = nn.MultiheadAttention(512, 4, batch_first=True)
        self.att_cross = nn.MultiheadAttention(512, 4, batch_first=True)
        self.pos_embed = _Position()
        self.linear = nn.Linear(512, 1)

    def extract_feat(self, rendered, observed):
        """Pool spatial attention outputs into one descriptor per rendered and observed pair."""
        tokens = _pair_tokens(rendered, observed, self.encoderA, self.encoderAB, self.pos_embed)
        attended, _ = self.att(tokens, tokens, tokens)
        return attended.mean(dim=1)

    def forward(self, rendered, observed, L):
        """Return per-object candidate logits of shape (objects, L) under the score_logit key."""
        if L < 1 or rendered.shape[0] % L:
            raise ValueError("Each object must have exactly L consecutive candidates")
        descriptor = self.extract_feat(rendered, observed).reshape(-1, L, 512)
        ranked, _ = self.att_cross(descriptor, descriptor, descriptor)
        return {"score_logit": self.linear(ranked).squeeze(-1)}


def load_release_weights(model, checkpoint):
    """Strictly load the original raw state dict or its 'model' entry on CPU."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    return model
