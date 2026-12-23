# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-training INT8 quantization with ModelOpt fake quantization, calibrated on the calibration role.

Weights are quantized per output channel (``per_channel_weights``) and activations per tensor; the model keeps its
floating-point weights with quantizers around them, so ``evaluate`` scores the INT8 behaviour and ``export`` writes
QuantizeLinear / DequantizeLinear nodes (explicit quantization) for an engine builder.

Calibration runs the pack's own prediction (``ModelPack.predict``) over ``calibration_samples`` rows (a seeded random
pick when ``seed`` is set, else the first rows). ``algorithm`` picks the activation ranges: ``max``; ``smoothquant``
(``alpha``); or a histogram method (``entropy``, ``percentile`` with ``percentile``, ``mse``). Modules matching the
pack's ``quantize_exclude`` or the ``exclude`` param are not quantized, nor are modules the calibration never runs
(e.g. ``nn.MultiheadAttention``'s ``out_proj``, whose weight the attention function reads directly): their quantizers
have no range, so they are disabled and the modules join ``excluded``.
"""
import random
from collections.abc import Callable, Iterable, Mapping
from typing import Any, ClassVar

from khai.core.cv.api import load
from khai.core.cv.api import CalibrationAlgorithm, Hook, QuantizedPrecision
from khai.op.api import register

from khai_pytorch.ops.methods.packs import Samples
from khai_pytorch.ops.methods.quantize import params
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod, Quantizing

TOOL = "modelopt"
INT8_BITS = 8
PER_CHANNEL_AXIS = 0
HISTOGRAM_ALGORITHMS = frozenset({CalibrationAlgorithm.ENTROPY, CalibrationAlgorithm.PERCENTILE,
                                  CalibrationAlgorithm.MSE})
# Modules ModelOpt can wrap that INT8 deployment keeps in floating point.
NOT_QUANTIZED_CLASSES = ("nn.BatchNorm1d", "nn.BatchNorm2d", "nn.BatchNorm3d", "nn.LeakyReLU", "nn.Embedding")

ForwardLoop = Callable[[Any], None]


def quant_config(params: Mapping[str, Any], exclude: Iterable[str]) -> dict[str, Any]:
    """The ModelOpt quantization config of ``params``: INT8 weights and activations, ``exclude`` module patterns and
    the classes in ``NOT_QUANTIZED_CLASSES`` disabled; ``algorithm`` None for a histogram method (calibrated by
    ``calibrate_histogram``).
    """
    algorithm = CalibrationAlgorithm(params["algorithm"])
    activations = {"num_bits": INT8_BITS, "axis": None}
    if algorithm in HISTOGRAM_ALGORITHMS:
        activations["calibrator"] = "histogram"
    weight_axis = PER_CHANNEL_AXIS if params["per_channel_weights"] else None
    # ModelOpt's flat-dict form (pattern -> attributes, later keys win): the only one the pinned 0.41 accepts; newer
    # releases still read it (with a DeprecationWarning) alongside their list form.
    quant_cfg = {"*": {"enable": False},
                 "*weight_quantizer": {"num_bits": INT8_BITS, "axis": weight_axis},
                 "*input_quantizer": activations,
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
    """``count`` rows of ``calibration`` (all when it has fewer): a ``seed``-ed random pick, else the first ones."""
    rows = list(calibration.rows)
    if len(rows) <= count:
        return rows
    return random.Random(seed).sample(rows, count) if seed is not None else rows[:count]


@register("ptq_int8")
class PtqInt8(QuantizeMethod):
    """Post-training INT8 quantization (ModelOpt), calibrated on the calibration role."""

    params_model = params.PtqInt8
    defaults: ClassVar[dict] = {"calibration_samples": 512, "algorithm": "max", "exclude": [], "per_channel_weights": True}

    requires = (Hook.EXPORT,)
    precision = QuantizedPrecision.INT8

    def excluded(self, quantizing: Quantizing) -> list[str]:
        """The module patterns left unquantized: the pack's, then the params'."""
        return [*quantizing.pack.quantize_exclude, *self.params["exclude"]]

    def quantize(self, quantizing: Quantizing) -> dict[str, Any]:
        """Insert INT8 quantizers into the loaded model and calibrate them on the calibration rows."""
        modelopt, mtq = load("modelopt"), load("modelopt.torch.quantization")
        if quantizing.calibration is None:
            raise ValueError(f"quantize.{self.name} needs calibration data")
        pack, params = quantizing.pack, self.params
        rows = calibration_rows(quantizing.calibration, params["calibration_samples"], params.get("seed"))
        if not rows:
            raise ValueError("The calibration dataset has no rows")
        images = quantizing.calibration.images

        def forward_loop(_: Any) -> None:
            for row in rows:
                pack.predict(row, images)

        excluded = self.excluded(quantizing)
        config = quant_config(params, excluded)
        mtq.quantize(pack.model, config, forward_loop if config["algorithm"] is not None else None)
        if config["algorithm"] is None:
            calibrate_histogram(pack.model, forward_loop, params)
        excluded += disable_uncalibrated(pack.model)
        calibration = {"samples": len(rows), "algorithm": params["algorithm"],
                       **{key: params[key] for key in ("percentile", "alpha", "seed") if params.get(key) is not None}}
        return {"tool": TOOL, "tool_version": modelopt.__version__, "explicit": True,
                "per_channel_weights": params["per_channel_weights"], "excluded": excluded, "calibration": calibration}
