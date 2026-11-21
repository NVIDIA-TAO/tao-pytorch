# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a module as ``__main__`` with this repository's model configurations declared::

    python declared.py MODULE [ARGS...]

khai builds in only siglip2-pas, and the suites' conftest declares the other configurations (base siglip2,
mask-grounding-dino ...) in the test process only, so a process a test starts (``khai.op.cli``, a torchrun rank) runs
through this script.
"""
import runpy
import sys

from khai.core.cv.config import installed
from khai_pytorch.config import CONFIG

if __name__ == "__main__":
    with installed(CONFIG):
        runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
