# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""INT8 / FP8 quantizers in a PyTorch model with ModelOpt (fake quantization).

INT8 weights have a scale per output channel (``per_channel_weights``), FP8 weights one scale (ModelOpt exports no other
kind), activations one per tensor. The model keeps its floating-point weights with quantizers around them.
"""
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import CalibrationAlgorithm, QuantizedPrecision

from khai_pytorch.ops.layer_precisions import LayerPrecisions, matches

BITS = {QuantizedPrecision.INT8: 8, QuantizedPrecision.FP8: (4, 3)}   # FP8: exponent and mantissa bits (E4M3)
PER_CHANNEL_AXIS = 0
TRANSPOSED_AXIS = 1   # a transposed convolution's weight is (inputs, outputs, ...): its output channels are axis 1
WEIGHT_QUANTIZER, INPUT_QUANTIZER = "weight_quantizer", "input_quantizer"
DISABLED = {"enable": False}
HISTOGRAM_ALGORITHMS = frozenset({CalibrationAlgorithm.ENTROPY, CalibrationAlgorithm.PERCENTILE,
                                  CalibrationAlgorithm.MSE})
# Modules ModelOpt can wrap that INT8 deployment keeps in floating point.
NOT_QUANTIZED_CLASSES = ("nn.BatchNorm1d", "nn.BatchNorm2d", "nn.BatchNorm3d", "nn.LeakyReLU", "nn.Embedding")

ForwardLoop = Callable[[Any], None]


def quantize(model: Any, precisions: LayerPrecisions, exclude: Iterable[str], params: Mapping[str, Any],
             forward_loop: ForwardLoop) -> list[str]:
    """Put calibrated quantizers into ``model`` in place, except in modules matching ``exclude``. The modules asked for
    whose quantizers were left out because ``forward_loop`` never ran them.
    """
    config = quant_config(model, precisions, exclude, params)
    calibrated = config["algorithm"] is not None
    load("modelopt.torch.quantization:quantize")(model, config, forward_loop if calibrated else None)
    if not calibrated:
        calibrate_histogram(model, forward_loop, params)
    return disable_uncalibrated(model)


def quant_config(model: Any, precisions: LayerPrecisions, exclude: Iterable[str], params: Mapping[str, Any]
                 ) -> dict[str, Any]:
    """The ModelOpt quantization config that quantizes the modules of ``model`` that ``precisions`` asks for;
    ``algorithm`` None for a histogram method (calibrated by ``calibrate_histogram``).
    """
    algorithm = CalibrationAlgorithm(params["algorithm"])
    precision, exclude = precisions.lowest, tuple(exclude)
    per_channel = params["per_channel_weights"] and precision == QuantizedPrecision.INT8
    weights = {"num_bits": BITS[precision], "axis": PER_CHANNEL_AXIS if per_channel else None}
    activations = {"num_bits": BITS[precision], "axis": None,
                   **({"calibrator": "histogram"} if algorithm in HISTOGRAM_ALGORITHMS else {})}
    transposed = tuple(load(f"torch.nn:ConvTranspose{dimensions}d") for dimensions in (1, 2, 3))
    # ModelOpt's flat-dict form (pattern -> attributes, later keys win): the only one the pinned 0.41 accepts; newer
    # releases still read it (with a DeprecationWarning) alongside their list form.
    quant_cfg: dict[str, Any] = {"*": DISABLED}
    chosen: dict[str, bool] = {}
    for name, module in model.named_modules():   # parents first: a key only where a module differs from its parent
        chosen[name] = precisions.of_module(name) == precision and not matches(name, exclude)
        prefix = f"{name}." if name else ""
        if chosen[name] != (chosen[name.rpartition(".")[0]] if name else False):
            quant_cfg.update({f"{prefix}*{WEIGHT_QUANTIZER}": weights, f"{prefix}*{INPUT_QUANTIZER}": activations}
                             if chosen[name] else {f"{prefix}*": DISABLED})
        if chosen[name] and per_channel and isinstance(module, transposed):
            quant_cfg[f"{prefix}{WEIGHT_QUANTIZER}"] = {**weights, "axis": TRANSPOSED_AXIS}
    quant_cfg.update({name: {"*": DISABLED} for name in NOT_QUANTIZED_CLASSES})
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


def enabled(model: Any) -> bool:
    """Whether ``model`` has a quantizer that is used."""
    tensor_quantizer = load("modelopt.torch.quantization.nn:TensorQuantizer")
    return any(isinstance(module, tensor_quantizer) and module.is_enabled for module in model.modules())


__all__ = ["calibrate_histogram", "disable_uncalibrated", "enabled", "quant_config", "quantize"]
