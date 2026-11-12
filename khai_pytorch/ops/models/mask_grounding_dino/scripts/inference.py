# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO inference: one referring expression -> mask and no-target decision.

    khai-op inference --model mask-grounding-dino --checkpoint model.pth --data rows.jsonl --images images/ --output out/

Rows need ``file_name`` and ``grounding.expression``; annotations are not required.
Writes ``predictions.jsonl`` with each expression's no-target decision and RLE mask.
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.scripts import inference_cli
from khai_pytorch.ops.models.mask_grounding_dino.model import forward, postprocessor

PACK = Path(__file__).resolve().parents[1]


class MgdInferencer(Inferencer):
    """Preprocessing comes from ``MgdDataModule``; the thresholds (``score_threshold``, ``mask_threshold``,
    ``ioi_threshold``) are this model's post-processing.
    """

    def __init__(self, pack):
        super().__init__(pack)
        self._processor = None

    @property
    def processor(self):
        """The model's post-processor (``model.interface.postprocessor``), built on first use."""
        if self._processor is None:
            self._processor = postprocessor(self.model, self.config)
        return self._processor

    def context(self):
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs):
        """The network's outputs for the sample's image and expression (``model.interface.forward``, not training)."""
        tensor, target, _, _ = inputs
        return forward(self.model, tensor, target, False)[0]

    def postprocess(self, outputs, inputs, row):
        """``{"mask", "no_target"}``: the union of the masks the post-processor keeps (``ioi_threshold``) that score
        above ``score_threshold``, binarized at ``mask_threshold`` at the original resolution (``None`` when none is
        kept), and the no-target head's decision.
        """
        _, target, _, _ = inputs
        config = self.config
        prediction, no_targets = self.processor(outputs, target['orig_size'][None], [row['file_name']],
                                                input_sizes=target['size'][None], ioi_threshold=config['ioi_threshold'])
        masks = prediction[0]['masks']
        keep = prediction[0]['scores'] > config['score_threshold']
        selected = masks[keep] > config['mask_threshold']
        predicted = selected.any(0).cpu().numpy() if selected.shape[0] else None
        return {'mask': predicted, 'no_target': bool(no_targets[0].item()) if no_targets is not None else False}


def main(argv=None):
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == '__main__':
    main()
