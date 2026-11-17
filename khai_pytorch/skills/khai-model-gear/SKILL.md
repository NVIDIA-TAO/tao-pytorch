---
name: khai-model-gear
description: Use when running or debugging the model gear's PyTorch-side steps (fit ladder, student search, distillation, Pareto pick, quantization) - what each step does, what is decided, and what is not built yet.
---

# The model gear, PyTorch part

The model gear turns the teacher into a model that meets the deployment limits: first the fit ladder (FP16, INT8,
mixed precision, QKD), and when no rung fits, a student search with distillation. The rules of the steps whose ops
run on PyTorch are khai's (tao-khai `khai/harness/cv/runner/gears/model_gear/`); this package holds those ops. The
deployment steps (`check_deployment`, `measure_students`, `student_eval`, `compile`) are beside them in khai's
`model_gear/deploy.py`. A rule decides from numbers and metadata only.

## Workflow

One workflow, a configuration file in khai: `khai/core/cv/workflows/model_gear/compress.yaml`.

| Section | Steps (package) |
|---|---|
| gate | `fit` on the teacher (here) |
| baseline | `evaluate` (harness) |
| round, up to `search_rounds` | `search_student` (here) → `measure_students` (deploy) → `distill`, short (here) → `student_eval` (deploy) → `keep_pareto` (here) |
| final | `distill`, full (here) → `fit` on the student (here) → `compile` (deploy) → `student_eval` (deploy) |

Required settings: `deployment`, `search_space`. Optional: `search_rounds`, `candidates`, `strategy`, `patience`,
`distill_epochs`, `qkd`.

**`compress` does not build today**: its first step, `fit`, is not built, so building the workflow fails with
`not_implemented` naming `fit`. `measure_students` is not built either.

## Steps of this package

| Step | What it does | Runs | Component | Op | Stops the rounds when |
|---|---|---|---|---|---|
| `fit` | Takes a model down the fit ladder, cheapest rung first. | not built | none | none | not built |
| `search_student` | Proposes the round's students for the teacher in the configured search space, given the scores of earlier rounds. Checks the space's search method when the workflow is built. | in-process | `student.search` | none | never |
| `distill` | Distills the teacher into the students (short) or the chosen student (full) on the pool. | Job | `student.distill` | `distill` | never |
| `keep_pareto` | Keeps the Pareto-best students of the scores and the search history and picks one. | in-process | `student.pareto` | none | the front did not improve for `patience` rounds: `pareto_converged` |
| `quantize` | Quantizes the chosen student to a precision, calibrating on a dataset role. No predefined workflow uses it; its builder still sends the request the worker had before `QuantizeRequest` (see Not built yet). | Job | `student.quantize` | `quantize` | never |
| `export` | Exports a checkpoint (`of`; a quantized one with its Q/DQ nodes) as ONNX graphs with `export.json` (`khai.export.v1`); the `exported` slot reads the result. Used by the `quantize` workflow, which does not build until `fit` does. | Job | `export.<model>` (packs that declare `export`) | `export` | never |

## Decisions

Each decision point has a coded default. None of these rules parks a step to ask.

| Decision point | Decides | Coded default |
|---|---|---|
| `next_fit_action` | The next action after a measured rung of the fit ladder. | `recommend`: stop when the KPI and every limit hold; stop when FP16 misses the KPI; go to a student when INT8 misses latency or memory; otherwise the next rung the plan allows. |
| `student_precision` | The rung a student starts the ladder at. | `first_rung`: FP16, or QKD when the plan says so. |
| `search_space` | The candidates of a search space. | `catalog_candidates`: the pretrained variants of the teacher's family, from the model manifests. |
| `students` | The students proposed in a round. | `propose`: the `rule` strategy walks the candidates without repeating one. |
| `pareto_pick` | The student to keep. | `choose`: the guards first (latency, memory), then the KPI. |
| `student_shortfall` | The answer when no student fits. | `shortfall`. |

## What is asked

Nothing. The strategies that would hand a decision to an agent (`astra_enhanced`, `astra_direct`) are not built.

## Not built yet

| What | Behaviour |
|---|---|
| Step `fit` | Building a workflow that uses it fails with `not_implemented`: the fit ladder's rungs (`quantize.ptq_fp16` / `ptq_int8` / `mixed_precision` / `qkd`, measured on the target) need a fitter component. |
| Strategies `astra_enhanced`, `astra_direct` | Proposing with one fails with `not_implemented`. |
| Search methods `weight_sharing`, `agentic` | Experimental: refused without `experimental: true`, and not built. |
| Methods `distill.logit_kd` and `quantize.qkd` | Registered skeletons in the model stack: the Job fails with `not_implemented`. |
| `quantize.mixed_precision` without `keep_fp16` | Finding the `sensitive_layers` on its own is not built: the Job fails with `not_implemented`. |
| Step `quantize`'s request | The worker's `quantize.ptq_fp16` / `ptq_int8` / `mixed_precision` (ModelOpt fake quantization, a quantized checkpoint) read `QuantizeRequest` (`model`, `pack`, `config`, `checkpoint`, `precision`, `calibration`, `calibration_role`); the step builder still sends `student` / `calibration`, so the step's Job fails validation until the builder is updated with the fit ladder. |

## Where the ops run

`distill` and `quantize` are operations of the `model` stack: they run in the PyTorch container (stacks
`model,data`). `ops.yaml` lists the ops this package starts.
