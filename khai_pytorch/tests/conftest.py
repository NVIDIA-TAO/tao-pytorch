# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declare this repository's model configurations for every suite.

The worker reads them through the model plug-in's ``config_package`` (``ops/plugin.py``); the
suites load the plug-ins the way production does — ``plugins.reset`` then ``plugins.active``,
which pushes the plug-in's ``ConfigSpec`` — rather than installing a second declaration of the
same models package (two declarations of one model is a duplicate id). A subprocess a test starts
declares them itself.
"""

import pytest

from khai.op import plugins


def pytest_configure(config):
    """Load the stack plug-ins for the session: their ``config_package`` declarations join
    ``specs()`` before collection (module-level reads need them)."""
    plugins.reset()
    plugins.active()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Reload before every test: a test that resets the plug-ins must not leave the session
    without the declarations."""
    plugins.reset()
    plugins.active()


def pytest_unconfigure(config):
    """Drop the plug-ins' declarations and caches."""
    plugins.reset()
