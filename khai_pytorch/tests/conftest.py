# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declare this repository's model configurations for every suite.

khai has only the configuration of siglip2-pas itself. The model stack's plug-in brings the ones under
``khai_pytorch/config/models`` to the image; the suites declare them for the whole session, because the
configuration suites run without that plug-in. A subprocess that a test starts gets them from the plug-in.
"""

import contextlib

from khai.core.cv.config import installed
from khai_pytorch.config import CONFIG

_DECLARED = contextlib.ExitStack()
_DECLARED.enter_context(installed(CONFIG))


def pytest_unconfigure(config):
    """Drop the session's declaration."""
    _DECLARED.close()
