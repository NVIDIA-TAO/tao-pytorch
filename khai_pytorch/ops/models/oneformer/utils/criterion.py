# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/oneformer/utils/criterion.py), Apache-2.0.
# Changes: single process (no distributed gather); device-agnostic; relative imports.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OneFormer's training loss: Hungarian-matched classification, point-sampled mask and dice losses, and the
query-text contrastive loss.
"""

import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from khai_pytorch.ops.models.oneformer.utils.point_features import (
    point_sample,
    get_uncertain_point_coords_with_randomness,
)


def pad_masks(masks):
    """Per-image (N_i, H_i, W_i) target masks zero-padded into one (B, N_max, H_max, W_max) tensor.

    Replaces TAO's ``nested_tensor_from_tensor_list(masks).decompose()[0]``.
    """
    n, h, w = (max(m.shape[i] for m in masks) for i in range(3))
    out = masks[0].new_zeros((len(masks), n, h, w))
    for target, mask in zip(out, masks):
        target[: mask.shape[0], : mask.shape[1], : mask.shape[2]].copy_(mask)
    return out


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """Dice loss of matched mask logits ``inputs`` (N, P) against binary ``targets`` (N, P), summed over the masks
    and divided by ``num_masks``.
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(dice_loss)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """Binary cross-entropy of matched mask logits ``inputs`` (N, P) against ``targets`` (N, P), averaged per mask,
    summed and divided by ``num_masks``.
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.mean(1)
    return loss.sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(sigmoid_ce_loss)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """Uncertainty of (R, 1, ...) mask ``logits``: minus their absolute value, so logits nearest 0 score highest."""
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


class SetCriterion(nn.Module):
    """OneFormer's set loss: the Hungarian assignment between targets and predictions (``matcher``), then the
    ``losses`` it lists (``labels``, ``masks``, ``contrastive``) on the matched pairs; the caller weighs them with
    ``weight_dict``.
    """

    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        eos_coef,
        losses,
        num_points,
        oversample_ratio,
        importance_sample_ratio,
        contrast_temperature=None,
    ):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            num_points, oversample_ratio, importance_sample_ratio: PointRend sampling of the points the mask losses
                compare (``get_uncertain_point_coords_with_randomness``)
            contrast_temperature: initial temperature of the learned ``logit_scale``; without one there is no
                ``logit_scale`` and ``contrastive`` cannot run
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)
        self.cross_entropy = nn.CrossEntropyLoss()

        # pointwise mask loss parameters
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.contrast_temperature = contrast_temperature
        if self.contrast_temperature is not None:
            self.logit_scale = nn.Parameter(
                torch.ones([]) * np.log(1 / contrast_temperature)
            )

    def loss_contrastive(self, outputs, targets, indices, num_masks):
        """``loss_contrastive``: symmetric cross-entropy between each image's flattened ``contrastive_logits`` and its
        ``texts``, both L2-normalized and scaled by ``logit_scale`` (at most 100); the other images in the batch are
        the negatives.
        """
        assert "contrastive_logits" in outputs
        assert "texts" in outputs

        def safe_normalize(v, dim=-1, epsilon=1e-8):
            """Helper function to prevent division by zero during normalization."""
            norm = torch.linalg.norm(v, ord=2, dim=dim, keepdim=True)
            return v / (norm + epsilon)

        image_x = outputs["contrastive_logits"].float()
        batch_size = image_x.shape[0]
        labels = torch.arange(batch_size, dtype=torch.long, device=image_x.device)  # Single process: local batch.
        text_x = outputs["texts"]

        # [B, C]
        image_x = safe_normalize(image_x.flatten(1))
        text_x = safe_normalize(text_x.flatten(1))

        logits_per_img = image_x @ text_x.t()
        logits_per_text = text_x @ image_x.t()

        logit_scale = torch.clamp(self.logit_scale.exp(), max=100)
        loss_img = self.cross_entropy(logits_per_img * logit_scale, labels)
        loss_text = self.cross_entropy(logits_per_text * logit_scale, labels)
        loss_contrastive = loss_img + loss_text
        losses = {"loss_contrastive": loss_contrastive}
        return losses

    def loss_labels(self, outputs, targets, indices, num_masks):
        """``loss_ce``: cross-entropy of ``pred_logits`` against the matched targets' ``labels``, unmatched queries
        labelled no-object with weight ``eos_coef``, divided by the summed weights.
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )
        target_classes[idx] = target_classes_o
        ce_weight = torch.full(
            src_logits.shape[:2],
            self.eos_coef,
            dtype=torch.float32,
            device=src_logits.device,
        )
        ce_weight[idx] = torch.tensor(1.0).to(target_classes.device)

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            self.empty_weight,
            reduction="none",
        )
        loss_ce = loss_ce.sum(1) / ce_weight.sum()
        loss_ce = loss_ce.sum()
        losses = {"loss_ce": loss_ce}
        return losses

    def loss_masks(self, outputs, targets, indices, num_masks):
        """``loss_mask`` (sigmoid cross-entropy) and ``loss_dice`` of the matched ``pred_masks`` against the
        targets' ``masks`` at ``num_points`` points per mask, ``importance_sample_ratio`` of them where the
        prediction is most uncertain.
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks = pad_masks(masks)
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses

    def _get_src_permutation_idx(self, indices):
        """(batch indices, query indices) of every matched prediction, for advanced indexing."""
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        """(batch indices, target indices) of every matched target, for advanced indexing."""
        batch_idx = torch.cat(
            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]
        )
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        """The loss dict of ``loss`` (``labels``, ``masks`` or ``contrastive``); AssertionError for another name."""
        loss_map = {
            "labels": self.loss_labels,
            "masks": self.loss_masks,
            "contrastive": self.loss_contrastive,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def forward(self, outputs, targets):
        """Unweighted losses by name for the model's ``outputs`` and per-image ``targets`` (``labels``, ``masks``): the
        final outputs' losses, plus ``<name>_<i>`` for each ``aux_outputs`` entry (contrastive excluded). The mask
        losses are divided by the batch's number of target masks (at least 1).
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)
        # The number of target masks in the batch, for normalization.
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = max(float(num_masks), 1.0)  # Single process: no all-reduce over workers.

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == "contrastive":
                        continue
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_masks
                    )
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def __repr__(self):
        """Return string representation of the criterion."""
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
