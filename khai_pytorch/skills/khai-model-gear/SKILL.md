---
name: khai-model-gear
description: Use when running or debugging the model gear's PyTorch-side ops (ONNX export, quantization, graph edits, distillation) - which KHAI step starts each op, where it runs, and what is not built yet.
---

# The model gear, ops of the PyTorch container

The model gear makes a given model fast enough for a device. The gear itself is KHAI's. This package holds only its ops
that run in the PyTorch container. KHAI starts each one as a Job, from a step card, and each is a command too:
`khai-op <name>`. There is no ready workflow file: an agent chooses the ops and their order.

| What | Where (tao-core) |
|---|---|
| What the gear does, and how an agent composes its ops | `khai/skills/model-gear/SKILL.md` |
| Each step: its card (`skill.yaml`) and its text (`SKILL.md`) | `khai/skills/model-gear/*/` |

The steps that build, run, measure and profile an engine start ops of the deploy container (tao-deploy, `khai_deploy`).

## The ops

`references/ops.yaml` lists the ops with their inputs, outputs and methods, and names the step cards that start each
one. `tests/gear/test_ops_yaml.py` keeps it equal to the cards.

| Op | What it does | Started by |
|---|---|---|
| `quantize` | Gives each layer of an export's ONNX graphs a precision (`ptq`): FP32, FP16, INT8 or FP8, the last two with calibration samples. It also takes a checkpoint. | `model-gear/quantize` |
| `edit_graph` | Changes the ONNX graphs of an export with a script, e.g. to put TensorRT plugin nodes in. | `model-gear/edit-graph` |
| `export` | Writes a checkpoint, quantized or not, as ONNX graphs with `export.json` (`khai.export.v1`). | `model-gear/export` |
| `distill` | Distills a teacher into students. | no step now, not built |

## Not built yet

| What | Behaviour |
|---|---|
| Methods `distill.logit_kd` and `quantize.qkd` | Registered skeletons in the model stack: the Job fails with `not_implemented`. |
| A search for a smaller student model | The methods in `ops/methods/nas/` are skeletons, and KHAI has no step for it. |

## Where the ops run

`quantize`, `edit_graph`, `export` and `distill` are operations of the `model` stack: they run in the PyTorch container (stacks
`model,data`).
