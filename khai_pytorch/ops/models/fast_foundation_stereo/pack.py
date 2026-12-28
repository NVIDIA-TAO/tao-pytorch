# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast FoundationStereo uses FoundationStereo's worker components with its own network and experiment defaults."""
from khai_pytorch.ops.models.foundation_stereo.pack import FoundationStereoPack


class FastFoundationStereoPack(FoundationStereoPack):
    """Independent registration sharing the FoundationStereo execution implementation; it builds the distilled
    network and reads the released research checkpoints.
    """

    network = "fast_foundation_stereo"
