# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-training INT8 quantization with ModelOpt fake quantization, calibrated on the calibration role.

Weights are quantized per output channel (``per_channel_weights``) and activations per tensor; the model keeps its
floating-point weights with quantizers around them, so ``evaluate`` scores the INT8 behaviour and ``export`` writes
QuantizeLinear / DequantizeLinear nodes (explicit quantization) for an engine builder. ``other_precision`` is what the
layers without them run at in the exported graphs (FP16 by default); ``evaluate`` still runs them in FP32.

``include`` quantizes only the modules it matches. An export's ONNX graphs are quantized with ``onnx_int8``, on samples
of their input tensors; the patterns then name nodes, and ``include`` takes the ones with weights among its matches.

Calibration runs the pack's own prediction (``ModelPack.predict``) over ``calibration_samples`` rows (a seeded random
pick when ``seed`` is set, else the first rows). ``algorithm`` picks the activation ranges: ``max``; ``smoothquant``
(``alpha``); or a histogram method (``entropy``, ``percentile`` with ``percentile``, ``mse``). Modules matching the
pack's ``quantize_exclude`` or the ``exclude`` param are not quantized, nor are modules the calibration never runs
(e.g. ``nn.MultiheadAttention``'s ``out_proj``, whose weight the attention function reads directly): their quantizers
have no range, so they are disabled and the modules join ``excluded``.
"""
from collections.abc import Callable, Iterable, Mapping
import random
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.export import ExportMetadata
from khai.core.cv.vocab import CalibrationAlgorithm, ErrorCode, Hook, Method, QuantizedPrecision
from khai.core.errors import ValidationError
from khai.op.registry import register
from khai_pytorch.ops.methods.packs import Samples
from khai_pytorch.ops.methods.quantize import onnx_int8
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod, Quantizing
from khai_pytorch.ops.methods.quantize.graphs import GraphPlan, GraphWork
from khai_pytorch.ops.quantization import matches

TOOL = "modelopt"
INT8_BITS = 8
PER_CHANNEL_AXIS = 0
TRANSPOSED_AXIS = 1   # a transposed convolution's weight is (inputs, outputs, ...): its output channels are axis 1
TRANSPOSED_CLASSES = ("nn.ConvTranspose1d", "nn.ConvTranspose2d", "nn.ConvTranspose3d")
WEIGHT_QUANTIZER, INPUT_QUANTIZER = "*weight_quantizer", "*input_quantizer"
HISTOGRAM_ALGORITHMS = frozenset({CalibrationAlgorithm.ENTROPY, CalibrationAlgorithm.PERCENTILE,
                                  CalibrationAlgorithm.MSE})
# Modules ModelOpt can wrap that INT8 deployment keeps in floating point.
NOT_QUANTIZED_CLASSES = ("nn.BatchNorm1d", "nn.BatchNorm2d", "nn.BatchNorm3d", "nn.LeakyReLU", "nn.Embedding")

ForwardLoop = Callable[[Any], None]


def quant_config(params: Mapping[str, Any], exclude: Iterable[str]) -> dict[str, Any]:
    """The ModelOpt quantization config of ``params``: INT8 weights and activations (of the ``include`` modules, or of
    every module), ``exclude`` module patterns and the classes in ``NOT_QUANTIZED_CLASSES`` disabled; ``algorithm``
    None for a histogram method (calibrated by ``calibrate_histogram``).
    """
    algorithm = CalibrationAlgorithm(params["algorithm"])
    activations = {"num_bits": INT8_BITS, "axis": None}
    if algorithm in HISTOGRAM_ALGORITHMS:
        activations["calibrator"] = "histogram"
    weights = {"num_bits": INT8_BITS, "axis": PER_CHANNEL_AXIS if params["per_channel_weights"] else None}
    included = [f"{pattern}." for pattern in params.get("include") or ()] or [""]
    transposed = {f"{name}{WEIGHT_QUANTIZER}": {**weights, "axis": TRANSPOSED_AXIS} for name in included}
    # ModelOpt's flat-dict form (pattern -> attributes, later keys win): the only one the pinned 0.41 accepts; newer
    # releases still read it (with a DeprecationWarning) alongside their list form.
    quant_cfg = {"*": {"enable": False},
                 **{f"{name}{WEIGHT_QUANTIZER}": weights for name in included},
                 **{f"{name}{INPUT_QUANTIZER}": activations for name in included},
                 **({name: transposed for name in TRANSPOSED_CLASSES} if params["per_channel_weights"] else {}),
                 **{name: {"*": {"enable": False}} for name in NOT_QUANTIZED_CLASSES},
                 **{f"{pattern}.*": {"enable": False} for pattern in exclude}}
    return {"quant_cfg": quant_cfg, "algorithm": _algorithm(algorithm, params.get("alpha"))}


def _algorithm(algorithm: CalibrationAlgorithm, alpha: float | None) -> Any:
    """ModelOpt's calibration algorithm for ``algorithm`` (None: histogram methods calibrate afterwards)."""
    if algorithm in HISTOGRAM_ALGORITHMS:
        return None
    if algorithm == CalibrationAlgorithm.SMOOTHQUANT:
        return {"method": algorithm.value, **({"alpha": alpha} if alpha is not None else {})}
    return algorithm.value


def calibrate_histogram(model: Any, forward_loop: ForwardLoop, params: Mapping[str, Any]) -> None:
    """Collect statistics over ``forward_loop``, then set each enabled quantizer's range: histogram ones with the
    params' method (``percentile`` for the percentile method), the others (weights) by their max. A quantizer the
    calibration never ran (e.g. ``nn.MultiheadAttention``'s ``out_proj``) is left without a range, for
    ``disable_uncalibrated``.
    """
    histogram_calibrator = load("modelopt.torch.quantization.calib:HistogramCalibrator")
    enable_stats_collection = load("modelopt.torch.quantization.model_calib:enable_stats_collection")
    tensor_quantizer = load("modelopt.torch.quantization.nn:TensorQuantizer")
    method = params["algorithm"]
    options = {"percentile": params["percentile"]} if method == CalibrationAlgorithm.PERCENTILE else {}
    enable_stats_collection(model)
    forward_loop(model)
    for quantizer in model.modules():
        if not isinstance(quantizer, tensor_quantizer) or quantizer._disabled:
            continue
        arguments = (method,) if isinstance(quantizer._calibrator, histogram_calibrator) else ()
        amax = quantizer._calibrator.compute_amax(*arguments, **(options if arguments else {}))
        quantizer.disable_calib()
        if amax is None:   # never ran: no range
            continue
        quantizer.amax = amax
        quantizer.enable_quant()


def disable_uncalibrated(model: Any) -> list[str]:
    """Disable every enabled quantizer the calibration left without a range; the names of their modules."""
    tensor_quantizer = load("modelopt.torch.quantization.nn:TensorQuantizer")
    modules = []
    for name, quantizer in model.named_modules():
        if isinstance(quantizer, tensor_quantizer) and quantizer.is_enabled and quantizer.amax is None:
            quantizer.disable()
            modules.append(name.rpartition(".")[0])
    return sorted(set(modules))


def calibration_rows(calibration: Samples, count: int, seed: int | None) -> list[Mapping[str, Any]]:
    """``count`` rows of ``calibration`` (``picked``)."""
    return picked(calibration.rows, count, seed)


def picked(rows: Iterable[Any], count: int, seed: int | None) -> list[Any]:
    """``count`` of ``rows`` (all when there are fewer): a ``seed``-ed random pick, else the first ones."""
    rows = list(rows)
    if len(rows) <= count:
        return rows
    return random.Random(seed).sample(rows, count) if seed is not None else rows[:count]


@register(Method.PTQ_INT8)
class PtqInt8(QuantizeMethod):
    """Post-training INT8 quantization (ModelOpt), calibrated on the calibration role."""

    requires = (Hook.EXPORT,)
    precision = QuantizedPrecision.INT8

    def kept(self) -> dict[str, list[str]]:
        """The name patterns left unquantized, by the param that gives them."""
        return {"exclude": list(self.params["exclude"])}

    def excluded(self, quantizing: Quantizing) -> list[str]:
        """The module patterns left unquantized: the pack's, then the params'."""
        return [*quantizing.pack.quantize_exclude, *(pattern for given in self.kept().values() for pattern in given)]

    def quantize(self, quantizing: Quantizing) -> dict[str, Any]:
        """Insert INT8 quantizers into the loaded model and calibrate them on the calibration rows."""
        modelopt, mtq = load("modelopt"), load("modelopt.torch.quantization")
        if quantizing.calibration is None:
            raise ValueError(f"quantize.{self.name} needs calibration data")
        pack, params = quantizing.pack, self.params
        if params["keep_fp32"]:
            raise _invalid("keep_fp32 names ONNX nodes: export the quantized checkpoint with other_precision fp32, "
                           "then run ptq_fp16 with keep_fp32 on the export")
        excluded, included = self.excluded(quantizing), list(params["include"])
        _check_included(pack.model, included)
        rows = calibration_rows(quantizing.calibration, params["calibration_samples"], params.get("seed"))
        if not rows:
            raise ValueError("The calibration dataset has no rows")
        images = quantizing.calibration.images

        def forward_loop(_: Any) -> None:
            for row in rows:
                pack.predict(row, images)

        config = quant_config(params, excluded)
        mtq.quantize(pack.model, config, forward_loop if config["algorithm"] is not None else None)
        if config["algorithm"] is None:
            calibrate_histogram(pack.model, forward_loop, params)
        excluded += disable_uncalibrated(pack.model)
        return {"tool": TOOL, "tool_version": modelopt.__version__, "explicit": True,
                "per_channel_weights": params["per_channel_weights"], "included": included, "excluded": excluded,
                "other_precision": params["other_precision"],
                "calibration": {"samples": len(rows), **self._algorithm_options()}}

    def _algorithm_options(self) -> dict[str, Any]:
        """The calibration algorithm and its options, as ``export.json`` records them."""
        params = self.params
        return {"algorithm": params["algorithm"],
                **{key: params[key] for key in ("percentile", "alpha", "seed") if params.get(key) is not None}}

    def pick(self, given: list[Any]) -> list[Any]:
        """``calibration_samples`` of the samples ``given`` (``picked``)."""
        return picked(given, self.params["calibration_samples"], self.params.get("seed"))

    def check_export(self, metadata: ExportMetadata) -> None:
        """An unquantized export, and options ModelOpt has for ONNX graphs."""
        if metadata.quantization is not None:
            raise _invalid(f"The export is quantized already ({metadata.quantization.precision}); quantize the "
                           "floating-point one")
        if self.params["algorithm"] not in onnx_int8.ALGORITHMS:
            raise _invalid(f"An export is calibrated with {' or '.join(onnx_int8.ALGORITHMS)}, not "
                           f"{self.params['algorithm']}")
        if not self.params["per_channel_weights"]:
            raise _invalid("An export's weights always have a scale per channel (per_channel_weights)")

    def graph_plan(self) -> GraphPlan:
        """INT8 for the ``include`` nodes (or those ModelOpt chooses), ``other_precision`` for the others."""
        params, kept = self.params, self.kept()
        include, keep_fp32 = list(params["include"]), list(params["keep_fp32"])
        record = {"precision": self.precision.value, "method": self.name, "tool": TOOL,
                  "tool_version": load("modelopt").__version__, "explicit": True, "per_channel_weights": True,
                  "included": include, "excluded": [pattern for given in kept.values() for pattern in given],
                  "other_precision": params["other_precision"], "keep_fp32": keep_fp32,
                  "calibration": self._algorithm_options()}
        return GraphPlan({"include": include, **kept, "keep_fp32": keep_fp32}, params["other_precision"], record,
                         keep_fp32)

    def quantize_graph(self, work: GraphWork) -> Any:
        """The graph with INT8 Q/DQ nodes, calibrated on its samples."""
        params = self.params
        excluded = [pattern for given in self.kept().values() for pattern in given]
        return onnx_int8.quantize_int8(work.source, work.target, work.samples, onnx_int8.Int8Options(
            params["algorithm"], work.device, tuple(params["include"]), tuple(excluded)))


def _check_included(model: Any, patterns: Iterable[str]) -> None:
    """``invalid_arguments`` naming each ``include`` pattern no module of ``model`` matches."""
    names = [name for name, _ in model.named_modules() if name]
    unmatched = [pattern for pattern in patterns if not any(matches(name, [pattern]) for name in names)]
    if unmatched:
        raise _invalid(f"No module of the model matches include {', '.join(map(repr, unmatched))}")


def _invalid(message: str) -> ValidationError:
    return ValidationError(ErrorCode.INVALID_ARGUMENTS.value, message)
