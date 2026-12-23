# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare real DDP gradients with independent single-process contrastive objectives."""
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import torch
from khai.core.cv.config import load_model
from khai.op import plugins
from khai_pytorch.ops.models.siglip2.model.distributed import batch_weight
from khai_pytorch.ops.models.siglip2.model.loss import PairMetadata
from khai_pytorch.ops.models.siglip2.model.objective import Features, contrastive_loss
from torch import distributed, nn
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel


class Encoders(nn.Module):
    """Small independently parameterized towers and trainable calibration."""

    def __init__(self) -> None:
        """Create tiny towers with trainable similarity calibration."""
        super().__init__()
        self.image = nn.Linear(4, 3)
        self.text = nn.Linear(4, 3)
        self.scale = nn.Parameter(torch.tensor(0.7))
        self.bias = nn.Parameter(torch.tensor(-0.4))

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return normalized image/text features and calibration scalars."""
        return (functional.normalize(self.image(values), dim=-1),
                functional.normalize(self.text(values.flip(1)), dim=-1), self.scale.exp(), self.bias)


def reference_loss(features, attributes, options):
    """Direct matrix loss independent of the worker's loss/masking implementation."""
    images, texts, scale, bias = features
    logits = scale * (images @ texts.T) + bias
    identity = torch.eye(len(images), dtype=torch.bool)
    if options['loss_type'] == 'clip':
        labels = torch.arange(len(images))
        return (functional.cross_entropy(logits, labels) + functional.cross_entropy(logits.T, labels)) / 2
    labels = identity.float() * 2 - 1
    weights = torch.ones_like(logits)
    compatible = (attributes[:, None] == attributes[None, :]) & ~identity
    mode = options['siglip_loss_mask_mode']
    if mode.endswith('ignore'):
        weights[compatible] = 0
    elif mode.endswith('positive'):
        labels[compatible] = 1
        for column in range(len(images)):
            count = compatible[:, column].sum().clamp_min(1)
            weights[compatible[:, column], column] = options['compatible_positive_weight'] / count
    return -(functional.logsigmoid(labels * logits) * weights).sum() / len(images)


def main():
    """Run uneven 3/2-sample ranks through global and local loss modes."""
    torch.set_num_threads(1)
    plugins.registries()   # a spawned rank installs no test declarations: activate the plug-ins like a worker

    distributed.init_process_group('gloo')
    try:
        rank = int(os.environ['RANK'])
        torch.manual_seed(17)
        inputs = torch.randn(5, 4)
        attributes = torch.tensor([1, 1, 2, 2, 1])
        cases = []
        for implementation in ('gather', 'local'):
            for loss, mask in [('clip', 'none'), ('siglip', 'none'), ('siglip', 'attribute_match_ignore'),
                               ('siglip', 'attribute_match_positive')]:
                model = Encoders()
                reference = deepcopy(model)
                actual = DistributedDataParallel(model)
                options = load_model('siglip2-pas')['train']
                options.update(loss_type=loss, siglip_loss_mask_mode=mask, siglip_loss_dist_impl=implementation,
                               compatible_positive_weight=0.7, compatible_positive_normalization='per_query')
                metadata = PairMetadata(attributes[rank::2, None], attributes[rank::2, None])
                features = Features(*actual(inputs[rank::2]))
                value = contrastive_loss(features, metadata, options)
                if implementation == 'local':
                    value = value * batch_weight(len(features.images), features.images.device)
                    expected = sum(reference_loss(reference(inputs[index::2]), attributes[index::2], options)
                                   * len(inputs[index::2]) / len(inputs) for index in (0, 1))
                else:
                    expected = reference_loss(reference(inputs), attributes, options)
                value.backward()
                expected.backward()
                for name, parameter in model.named_parameters():
                    torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, rtol=1e-5, atol=1e-6)
                cases.append(f'{implementation}/{loss}/{mask}')
        if rank == 0:
            Path(sys.argv[1]).write_text(json.dumps(cases))
    finally:
        distributed.destroy_process_group()


if __name__ == '__main__':
    main()
