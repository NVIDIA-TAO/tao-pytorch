# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted model postprocessing; see NOTICE.
"""Mask Grounding DINO post-processing: the top-scoring queries' boxes and masks at the original image size."""
import torch
from torch import nn
from torch.nn import functional as F
from khai_pytorch.ops.models.mask_grounding_dino.utils import box_ops


def get_valid_mask(union_mask_logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5):
    """Per image, a (N,) bool tensor: which predicted masks lie mostly inside ReLA's union mask.

    ``masks`` (B, N, H, W) are mask logits, positive inside. ``union_mask_logits`` (B, 2, h, w) is foreground where
    channel 1 wins, resized to the masks. A mask is kept when more than ``threshold`` of its area is foreground.
    """
    bsz, channels, _, _ = union_mask_logits.shape
    assert channels == 2, f"Expected 2 channels, got {channels}"
    _, h, w = masks.shape[1:]

    preds = union_mask_logits.argmax(dim=1, keepdim=True).float()
    preds_up = F.interpolate(preds, size=(h, w), mode="bilinear", align_corners=False)
    preds_bin = (preds_up.sigmoid() > 0.5).float()

    keep_mask = []
    for b in range(bsz):
        pred_mask = preds_bin[b]  # (1, H, W)
        gt_masks = masks.sigmoid().gt(0.5).float()[b]  # (N, H, W)
        inter = (pred_mask * gt_masks).flatten(1).sum(1)
        area = gt_masks.flatten(1).sum(1) + 1e-6
        ratio = inter / area
        keep_mask.append(ratio > threshold)

    return keep_mask


class PostProcess(nn.Module):
    """Convert model outputs into COCO-style predictions."""

    def __init__(self, num_select: int = 100, has_mask: bool = True) -> None:
        """Keep the ``num_select`` best (query, token) pairs; ``has_mask`` adds their masks."""
        super().__init__()
        self.num_select = num_select
        self.has_mask = has_mask

    @torch.no_grad()
    def forward(
        self,
        outputs,
        target_sizes,
        image_names,
        input_sizes=None,
        label_positive_map=None,
        text_threshold: float = 0.0,
        ioi_threshold: float = 0.5,
    ):
        """Model ``outputs`` -> ``(results, no_targets)``: per image the top ``num_select`` (query, token) pairs.

        Scores are token sigmoids (mapped to labels by ``label_positive_map`` when given). Each result holds
        ``scores``, ``labels`` (token or label index), ``boxes`` (xyxy pixels of ``target_sizes``, the original
        (height, width)), ``text_mask`` (tokens above ``text_threshold``), ``image_names``, ``image_size`` and, with
        masks, ``masks`` (probabilities at original size). ``input_sizes`` are the resized (height, width) before
        padding, where masks are cropped; without it no masks are returned and ``has_mask`` stays off for later
        calls. With ``ioi_threshold`` > 0 and ReLA outputs, results keep only masks inside the union mask
        (``get_valid_mask``). ``no_targets`` is (B,), 1 for "nothing matches", or None without ReLA.
        """
        img_h, img_w = target_sizes.unbind(1)
        device = outputs["pred_logits"].device

        if input_sizes is not None:
            inp_h, inp_w = input_sizes.unbind(1)
        else:
            self.has_mask = False

        num_select = self.num_select
        out_logits, out_bbox = outputs["pred_logits"], outputs["pred_boxes"]

        prob_to_token = out_logits.sigmoid()

        if label_positive_map is not None:
            prob = prob_to_token @ label_positive_map.T
        else:
            prob = prob_to_token

        topk_values, topk_indexes = torch.topk(prob.view(prob.shape[0], -1), num_select, dim=1)
        scores = topk_values
        topk_boxes = torch.div(topk_indexes, prob.shape[2], rounding_mode="trunc")
        labels = topk_indexes % prob.shape[2]

        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))

        text_masks = prob_to_token > text_threshold
        _, _, vocab_size = text_masks.shape
        topk_boxes_expanded = topk_boxes.unsqueeze(-1).expand(-1, -1, vocab_size)
        text_masks = torch.gather(text_masks, 1, topk_boxes_expanded)

        masks = []
        valid_masks = None

        if "no_targets" in outputs:
            if outputs["no_targets"].shape[-1] == 2:
                no_targets = torch.argmax(outputs["no_targets"], dim=-1)
            else:
                no_targets = (outputs["no_targets"].sigmoid() > 0.5).long()
        else:
            no_targets = None

        if self.has_mask:
            pred_masks = outputs["pred_masks"].squeeze(2).to(device)
            bsz, _, mh, mw = pred_masks.shape
            topk_mask_idx = (
                topk_boxes.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, mh, mw).to(torch.int64)
            )
            pred_masks = torch.gather(pred_masks, 1, topk_mask_idx)
            if ioi_threshold > 0 and "union_mask_logits" in outputs:
                valid_masks = get_valid_mask(outputs["union_mask_logits"], pred_masks, threshold=ioi_threshold)
            for i in range(bsz):
                h, w = inp_h[i].item(), inp_w[i].item()
                resized_mask = F.interpolate(pred_masks[i:i + 1], size=(mh * 4, mw * 4),
                                             mode="bilinear", align_corners=False)
                resized_mask = resized_mask[:, :, :h, :w]
                resized_mask = F.interpolate(resized_mask, size=(img_h[i].item(), img_w[i].item()),
                                             mode="bilinear", align_corners=False)
                masks.append(resized_mask.sigmoid()[0])

        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes.device)
        boxes = boxes * scale_fct[:, None, :]

        if self.has_mask:
            if valid_masks is not None:
                results = [
                    {
                        "text_mask": t[vm],
                        "scores": s[vm],
                        "labels": l[vm],
                        "boxes": b[vm],
                        "masks": m[vm],
                        "image_names": n,
                        "image_size": i,
                    }
                    for t, s, l, b, vm, m, n, i in zip(
                        text_masks, scores, labels, boxes,
                        valid_masks, masks, image_names, target_sizes
                    )
                ]
            else:
                results = [
                    {
                        "text_mask": t,
                        "scores": s,
                        "labels": l,
                        "boxes": b,
                        "masks": m,
                        "image_names": n,
                        "image_size": i,
                    }
                    for t, s, l, b, m, n, i in zip(
                        text_masks, scores, labels, boxes,
                        masks, image_names, target_sizes
                    )
                ]
        else:
            results = [
                {
                    "text_mask": t,
                    "scores": s,
                    "labels": l,
                    "boxes": b,
                    "image_names": n,
                    "image_size": i,
                }
                for t, s, l, b, n, i in zip(
                    text_masks, scores, labels, boxes, image_names, target_sizes
                )
            ]

        return results, no_targets
