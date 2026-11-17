# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declare this repository's model configurations for every suite.

khai reads only its built-in model configuration (siglip2-pas); the configurations under
``khai_pytorch/config/models`` are not published until they move to khai, so the suites declare
them for the whole session. A subprocess a test starts declares them itself.
"""

import contextlib

from khai.core.cv.config import installed
from khai_pytorch.config import CONFIG

_DECLARED = contextlib.ExitStack()
_DECLARED.enter_context(installed(CONFIG))


def pytest_unconfigure(config):
    """Drop the session's declaration."""
    _DECLARED.close()
