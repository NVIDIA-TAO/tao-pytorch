# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The precision of each layer of a model, by its name: the ``ptq`` params (``precision``, ``layers``) or the record of
a quantized model (``default_precision``, ``layers``), read the same way.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

from khai.core.cv.schema.export import CALIBRATED_PRECISIONS, LayerPrecision, quantized_precision
from khai.core.cv.vocab import Precision, QuantizedPrecision

FLOATING = (Precision.FP16, Precision.FP32)


def matches(name: str, patterns: Iterable[str]) -> bool:
    """Whether module ``name`` or one of its parents matches one of the ``fnmatch`` ``patterns``."""
    parts = name.split(".")
    prefixes = [".".join(parts[:end]) for end in range(1, len(parts) + 1)]
    return any(fnmatchcase(prefix, pattern) for pattern in patterns for prefix in prefixes)


@dataclass(frozen=True)
class LayerPrecisions:
    """``default`` for every layer, except the ones ``layers`` matches: the last entry that does gives the precision."""

    default: Precision
    layers: tuple[LayerPrecision, ...] = ()

    @classmethod
    def of(cls, precision: str, layers: Iterable[Mapping[str, Any]] = ()) -> "LayerPrecisions":
        """The precisions of ``ptq`` params."""
        return cls(Precision(precision), tuple(LayerPrecision.parse(dict(layer)) for layer in layers))

    @classmethod
    def recorded(cls, quantization: Mapping[str, Any]) -> "LayerPrecisions":
        """The precisions of a ``Quantization`` record. KHAI 0.2 and earlier recorded no ``default_precision``: their
        ``excluded`` modules were the ones an FP16 cast kept in FP32.
        """
        if quantization.get("default_precision"):
            return cls.of(quantization["default_precision"], quantization.get("layers") or ())
        excluded = quantization.get("excluded")
        return cls.of(quantization["precision"], [{"match": excluded, "precision": Precision.FP32}] if excluded else [])

    @property
    def lowest(self) -> QuantizedPrecision:
        """INT8 or FP8 when a layer has it, else FP16."""
        return quantized_precision(self.default, self.layers)

    @property
    def calibrated(self) -> bool:
        """Whether layers get quantizers, whose ranges are calibrated."""
        return self.lowest in CALIBRATED_PRECISIONS

    @property
    def selective(self) -> bool:
        """Whether only the layers named get quantizers, not every one ModelOpt quantizes."""
        return self.calibrated and self.default in FLOATING

    @property
    def rest(self) -> Precision:
        """The floating-point precision of a layer asked to be INT8 / FP8 that gets no quantizer, and of what a
        quantized layer computes outside its quantizers.
        """
        return self.default if self.default in FLOATING else Precision.FP16

    @property
    def floating(self) -> set[Precision]:
        """The floating-point precisions the model's layers run at."""
        return {self.rest, *(Precision(layer.precision) for layer in self.layers if layer.precision in FLOATING)}

    @property
    def patterns(self) -> list[str]:
        """Every name pattern."""
        return [pattern for layer in self.layers for pattern in layer.match]

    @property
    def record(self) -> dict[str, Any]:
        """``default_precision`` and ``layers`` as a ``Quantization`` record has them."""
        return {"default_precision": self.default.value, "layers": [
            {"match": list(layer.match), "precision": Precision(layer.precision).value} for layer in self.layers]}

    def of_node(self, name: str) -> Precision:
        """The precision asked for the ONNX node ``name``."""
        return self._last(lambda patterns: any(fnmatchcase(name, pattern) for pattern in patterns))

    def of_module(self, name: str) -> Precision:
        """The precision asked for the module ``name``: a pattern that matches a parent matches its children."""
        return self._last(lambda patterns: matches(name, patterns))

    def _last(self, matched: Any) -> Precision:
        """The precision of the last entry whose patterns are ``matched``, else the default."""
        return next((Precision(layer.precision) for layer in reversed(self.layers) if matched(layer.match)),
                    self.default)


__all__ = ["FLOATING", "LayerPrecisions", "matches"]
