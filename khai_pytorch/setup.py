# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package discovery for the ``khai_pytorch`` distribution; every other setting is in pyproject.toml.

This folder is both the project root and the import package ``khai_pytorch``, so its packages are
found here and published under the ``khai_pytorch.`` prefix. Tests, docs, docker, the skills' data
and the agent-skill links are not packages, and this script is not a module of the package.
"""

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

NOT_PACKAGED = ["tests", "tests.*", "docs", "docs.*", "docker", "docker.*", "skills", "skills.*",
                "build", "build.*"]


class BuildPyWithoutSetupScript(build_py):
    """Build the package modules, leaving out this setup script (it sits in the package folder)."""

    def find_package_modules(self, package, package_dir):
        return [module for module in super().find_package_modules(package, package_dir)
                if (module[0], module[1]) != ("khai_pytorch", "setup")]


setup(
    package_dir={"khai_pytorch": "."},
    packages=["khai_pytorch", *(f"khai_pytorch.{name}"
              for name in find_packages(where=".", exclude=NOT_PACKAGED))],
    cmdclass={"build_py": BuildPyWithoutSetupScript},
)
