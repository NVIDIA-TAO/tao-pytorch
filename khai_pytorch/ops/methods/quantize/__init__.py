# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""quantize: (checkpoint or export, calibration data) → the same, quantized.

Methods (one file each, registered by name):

* ``ptq``  Post-training quantization at a precision per layer: FP32, FP16, INT8 or FP8 (ModelOpt).
* ``qkd``  Quantization-aware distillation.  (skeleton)

The rungs of the fit ladder (``vocab.FitAction``) are ``ptq`` params: ``precision`` fp16, ``precision`` int8, and
``precision`` int8 with ``layers`` kept in fp16.

``QuantizeMethod.run`` (``base.py``) is the Job they share: load, calibrate, quantize in place, save a quantized
checkpoint (``khai_pytorch.ops.quantization``) that ``ModelPack.load`` restores for evaluate and export.
"""
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod
from khai_pytorch.ops.methods.quantize.ptq import Ptq
from khai_pytorch.ops.methods.quantize.qkd import Qkd

__all__ = ["Ptq", "Qkd", "QuantizeMethod"]
