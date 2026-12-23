# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``measure`` method params: how latency and memory are measured on this stack's GPU (shapes only;
values: the method's declared ``defaults``). The TensorRT measures belong to the deploy stack.
"""

from khai.core.cv.api import Document, Positive


class LocalGpu(Document):
    """Timing on the operation container's GPU: untimed warm-up runs, then the average of the timed runs."""

    warmup_runs: Positive  # untimed runs first
    timed_runs: Positive  # runs averaged
