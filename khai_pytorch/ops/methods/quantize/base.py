# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The quantize interface every quantize method implements, and the Job run they share.

``QuantizeMethod.run`` checks the request (``khai.core.cv.schema.components.QuantizeRequest``), loads the bound model's
checkpoint, writes the calibration dataset (INT8 / FP8) into the Job's workspace, lets the method change the loaded
model in place (``quantize``), saves it as a quantized checkpoint (``khai_pytorch.ops.quantization``) and returns the
``Quantized`` result. A request with an export instead goes to the method's ``quantize_export``.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema.components import Quantized, QuantizeRequest
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import ArtifactSchema, Module
from khai.op.registry import Method

from khai_pytorch.ops import quantization as checkpoints
from khai_pytorch.ops.layer_precisions import LayerPrecisions
from khai_pytorch.ops.methods.packs import DatasetRequest, Samples, open_pack, samples
from khai_pytorch.ops.pack import ModelPack

CALIBRATION_DIRECTORY = "calibration"


@dataclass(frozen=True)
class Quantizing:
    """What a method quantizes: the loaded pack (its ``model`` changed in place) and the calibration samples (None
    for a method without calibration).
    """

    pack: ModelPack
    calibration: Samples | None


class QuantizeMethod(Method):
    """(checkpoint or export, calibration data) → the same, quantized. Subclasses implement ``quantize`` (a checkpoint)
    and ``quantize_export``.
    """

    module = Module.QUANTIZE

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``Quantized`` result of quantizing the request's checkpoint or export: the quantized checkpoint, or the
        new graphs and ``export.json``, stored in the Job, how it was quantized and its provenance. ValueError
        outside a Job or for a checkpoint that is already quantized.
        """
        if context is None:
            raise ValueError(f"quantize.{self.name} runs inside a Job: it reads the checkpoint and calibration there")
        QuantizeRequest.check(request, "quantize request")
        if request.get("exported") is not None:
            return self.quantize_export(request, context)
        pack = open_pack(request)
        pack.load(context.artifacts.path(request["checkpoint"]))
        if pack.quantization is not None:
            raise ValueError("The checkpoint is already quantized; quantize its floating-point model")
        how = self.quantize(Quantizing(pack, self._calibration_samples(request, context, pack)))
        record = {"precision": LayerPrecisions.recorded(how).lowest.value, "method": self.name, **how}
        if record.get("calibration") is not None:
            record["calibration"] = {"dataset": request["calibration"]["sha256"], "role": request["calibration_role"],
                                     **record["calibration"]}
        path = checkpoints.save(pack.model, context.workspace / OutputFile.QUANTIZED_CHECKPOINT.value, record)
        reference = context.artifacts.put_file(path, ArtifactSchema.QUANTIZED_CHECKPOINT)
        provenance = {key: record[key] for key in ("tool", "tool_version", "explicit", "per_channel_weights")
                      if key in record}
        result = {"schema_version": 1, "checkpoint": reference, "precision": record["precision"],
                  "method": record["method"], "default_precision": record["default_precision"],
                  "layers": record["layers"], "excluded": record["excluded"], "calibration": record.get("calibration"),
                  "provenance": {**provenance, "source": request["checkpoint"]}}
        return dict(Quantized.check(result, "quantize result"))

    def quantize(self, quantizing: Quantizing) -> dict[str, Any]:
        """Quantize ``quantizing.pack.model`` in place; return how: ``tool``, ``tool_version``, ``explicit`` (Q/DQ
        nodes on export), ``default_precision`` and ``layers``, the module patterns left without quantizers all the same
        (``excluded``), ``calibration`` (samples, algorithm and its options) or None.
        """
        raise NotImplementedError

    def quantize_export(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``Quantized`` result of quantizing the ONNX graphs of the request's export."""
        raise NotImplementedError

    @staticmethod
    def _calibration_samples(request: Mapping[str, Any], context: Any, pack: ModelPack) -> Samples | None:
        """The request's calibration dataset written into the Job's workspace, or None when it names none."""
        if request.get("calibration") is None:
            return None
        dataset = DatasetRequest(request["calibration"], request["calibration_role"], CALIBRATION_DIRECTORY)
        return samples(context, dataset, pack.manifest["data_format"])


__all__ = ["QuantizeMethod", "Quantizing"]
