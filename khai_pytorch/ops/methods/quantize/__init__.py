# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""quantize: (checkpoint, calibration data, precision) → quantized checkpoint. The fit ladder's rungs, cheapest first.

Methods (one file each, registered by name; one per ``vocab.FitAction`` rung):

* ``ptq_fp16``         FP16 export.  (skeleton)
* ``ptq_int8``         Post-training INT8 quantization, calibrated on the proxy role (ModelOpt).  (skeleton)
* ``mixed_precision``  INT8 with sensitive layers kept in FP16.  (skeleton)
* ``qkd``              Quantization-aware distillation.  (skeleton)
"""
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod
from khai_pytorch.ops.methods.quantize.mixed_precision import MixedPrecision
from khai_pytorch.ops.methods.quantize.ptq_fp16 import PtqFp16
from khai_pytorch.ops.methods.quantize.ptq_int8 import PtqInt8
from khai_pytorch.ops.methods.quantize.qkd import Qkd

__all__ = ["MixedPrecision", "PtqFp16", "PtqInt8", "Qkd", "QuantizeMethod"]
