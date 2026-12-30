---
name: khai-model-gear
description: Use when running or debugging the model gear's PyTorch-side ops (quantization, ONNX export, distillation) - which KHAI step starts each op, where it runs, and what is not built yet.
---

# The model gear, ops of the PyTorch container

The model gear makes a small copy of the best model that meets the limits of its deployment: FP16 first, then INT8.
Each copy is scored, exported, built as an engine and measured. The gear itself is KHAI's. This package holds only
the ops that its steps start in the PyTorch container. A step is a step card in KHAI, and a gear is a workflow file
made of such steps:

| What | Where (tao-core) |
|---|---|
| What the gear does, and its ready workflow file | `khai/skills/model-gear/` |
| Each step: its card (`skill.yaml`) and its text (`SKILL.md`) | `khai/skills/model-gear/*/` |
| The rules that decide in the host (the next precision, the calibration data, whether a copy is good enough) | `khai/skills/model-gear/ladder/scripts/`, `khai/skills/model-gear/gear.py` |
| When a plan runs this gear | `khai/skills/next-gear/` |

Change a rule or the order of the steps there, not here. The steps `model-gear/compile` and `model-gear/measure` start ops of
the deploy container (tao-deploy, `khai_deploy`).

## The ops

`references/ops.yaml` lists the ops with their inputs, outputs and methods, and names the step cards that start each
one. `tests/gear/test_ops_yaml.py` keeps it equal to the cards.

| Op | What it does | Started by |
|---|---|---|
| `quantize` | Makes a quantized checkpoint (ModelOpt fake quantization) from a checkpoint: `ptq_fp16`, or `ptq_int8` with calibration data. | `model-gear/quantize` |
| `export` | Writes a checkpoint, quantized or not, as ONNX graphs with `export.json` (`khai.export.v1`). | `model-gear/export` |
| `distill` | Distills a teacher into students. | no step now, not built |

## Not built yet

| What | Behaviour |
|---|---|
| Methods `distill.logit_kd` and `quantize.qkd` | Registered skeletons in the model stack: the Job fails with `not_implemented`. |
| `quantize.mixed_precision` without `keep_fp16` | Finding the `sensitive_layers` on its own is not built: the Job fails with `not_implemented`. With `keep_fp16` the method works, but no step of KHAI chooses it. |
| A search for a smaller student model | The methods in `ops/methods/nas/` are skeletons, and KHAI has no step for it. |

## Where the ops run

`quantize`, `export` and `distill` are operations of the `model` stack: they run in the PyTorch container (stacks
`model,data`).
