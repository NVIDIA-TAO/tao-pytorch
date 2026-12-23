# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""quantize: (checkpoint, calibration data, precision) → quantized checkpoint. The fit ladder's rungs, cheapest first.

Methods (one file each, registered by name; one per rung of the fit ladder, ``gear/names.FitAction``):

* ``ptq_fp16``         Cast to FP16 (``keep_fp32`` modules stay in FP32).
* ``ptq_int8``         Post-training INT8 fake quantization (ModelOpt), calibrated on the calibration role.
* ``mixed_precision``  INT8 with the ``keep_fp16`` layers left in floating point (no sensitivity search yet).
* ``qkd``              Quantization-aware distillation.  (skeleton)

``QuantizeMethod.run`` (``base.py``) is the Job they share: load, calibrate, quantize in place, save a quantized
checkpoint (``khai_pytorch.ops.quantization``) that ``ModelPack.load`` restores for evaluate and export.
"""
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod
from khai_pytorch.ops.methods.quantize.mixed_precision import MixedPrecision
from khai_pytorch.ops.methods.quantize.ptq_fp16 import PtqFp16
from khai_pytorch.ops.methods.quantize.ptq_int8 import PtqInt8
from khai_pytorch.ops.methods.quantize.qkd import Qkd

__all__ = ["MixedPrecision", "PtqFp16", "PtqInt8", "Qkd", "QuantizeMethod"]
