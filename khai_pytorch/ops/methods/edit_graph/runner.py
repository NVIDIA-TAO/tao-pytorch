# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The process a graph script runs in: ``python runner.py SCRIPT SOURCE TARGET ARGUMENTS``.

Loads the ONNX model in ``SOURCE``, calls the script's ``rewrite(model, **arguments)`` (``ARGUMENTS``: a JSON file) and
writes the model it returns (or changed in place) to ``TARGET``. It imports nothing of khai: the script gets a plain
Python process with the installed packages.
"""
import importlib.util
import json
import sys

import onnx

EMBEDDED_LIMIT_BYTES = 1_800_000_000  # protobuf holds at most 2 GiB: larger weights go beside the graph


def main(script: str, source: str, target: str, arguments: str) -> None:
    """Run the script on one graph; exits with the reason when it has no ``rewrite`` or returns no model."""
    spec = importlib.util.spec_from_file_location("rewrite", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules["rewrite"] = module
    spec.loader.exec_module(module)
    rewrite = getattr(module, "rewrite", None)
    if not callable(rewrite):
        raise SystemExit("the script has no rewrite(model) function")
    model = onnx.load(source)
    with open(arguments, encoding="utf-8") as file:
        returned = rewrite(model, **json.load(file))
    model = model if returned is None else returned
    if not isinstance(model, onnx.ModelProto):
        raise SystemExit(f"rewrite returned a {type(model).__name__}, not an onnx.ModelProto (or None for a model "
                         "changed in place)")
    large = sum(len(tensor.raw_data) for tensor in model.graph.initializer) > EMBEDDED_LIMIT_BYTES
    onnx.save_model(model, target, save_as_external_data=large)


if __name__ == "__main__":
    main(*sys.argv[1:])
