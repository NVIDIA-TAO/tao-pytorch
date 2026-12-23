# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's task profiles (kind ``khai/task-contract@1``): one
``<category>/<name>.yaml`` ``TaskProfile`` document per task the stack's scorers and packs serve.
Declared through the plug-in's ``tasks_package``; ``khai.core.cv.catalog.reader`` reads them,
``khai.op.tasks`` builds each task's ``TaskContract``/``TaskCodec``/``Task`` from them, and a Job's
``task_contract`` re-installs the same document by digest (``khai.op.tasks.install``).
"""
