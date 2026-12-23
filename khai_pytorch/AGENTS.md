# AGENTS.md — tao-pytorch (GitLab khai/tao-pytorch)

## Repository responsibility

Own the PyTorch part of the CV model gear's ops: the `khai.stacks` ops plug-in `khai_pytorch.ops` (the model stack's
packs, trainers, objectives, methods and built-in models) and `khai_pytorch.config` (the model
configurations and catalog entries the model plug-in publishes through its `config_package`; this
repository's suites declare the same `ConfigSpec` for the session). The model gear's decision
rules live in `khai_pytorch.gear.decisions` (the fit ladder and the student search), which the plug-in
registers and a `decide` Job runs; tao-khai carries no copy of these rules (what its own rules
gave before they left it is recorded in `tests/gear/fixtures/tao_core_rules.json`). This folder
is both the project root (the `khai-pytorch` distribution) and the import package `khai_pytorch`;
TAO's code (`nvidia_tao_pytorch/`, its tests, docker, docs and root files) is untouched and nothing
here imports `nvidia_tao_*`. Shared contracts live in tao-khai's `khai.core.cv`; the runner
framework in `khai.harness.cv`; the operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `config/` | the six model configurations (siglip2, siglip2-pas, dinov3, segformer, oneformer, mask-grounding-dino), `config/common/` building blocks and `catalog.yaml` entries, and `config/tasks/<category>/<name>.yaml` — the task-contract documents (`khai/task-contract@1`, schema `khai.core.cv.schema.tasks.TaskProfile`) the stack declares; models are published through `ops/plugin.py`'s `config_package`, tasks through its `tasks_package` (`tests/conftest.py` declares them for the suites) |
| `ops/` | the `khai.stacks` "model" plug-in: packs, trainers, methods, runs in the PyTorch container; `modules.py`: the names of the stack's modules (`nas`, `distill`, `quantize`; `measure` is tao-khai's base), which the methods' base classes declare and tao-khai does not list; `names.py`: the stack's operations as the wire and the manifests name them, and `runtime/`: the model pack's Job runtime (`PackModelSpec`, `PackBinding`, `ModelOperation`, `bind`), moved out of tao-khai's `khai.op.jobs` |
| `gear/` | the gear's declarations (`gear.yaml`, `steps.yaml`, `components.yaml`, `workflows/`) and `decisions/`: the rules, pure functions (JSON in, JSON out) with their input and output schemas; `decisions/layout/` lays out the steps a `build` list cannot say (`train`, `search_student`, `keep_pareto`, `quantize`, and `student_eval` of the deploy image); `decisions/result.py` (`model.result`) is the stage result a workflow names under `result:` (`compress`): which model the run delivers, read from the step results once the run has ended; `names.py`: the gear's own names tao-khai does not list (its stop causes, whose contract reasons `gear.yaml` `stops` declares, the fit ladder's actions, the search strategies) and `decisions/answers.py`: the models of its decision points' answers |
| `scoring/` | the task scorers (one `Scorer` subclass per task profile — `score` per sample, `metrics` per dataset): the shared evaluation every model of a task is measured by, moved out of `khai.op.tasks`; shared math in `scoring/common.py`. The plug-in registers `SCORERS` under `Registries.scorers` and a `Task` resolves its scorer from there; a scorer reaches khai only through `khai.op.api`. The plug-in's `scoring_package` names this package: `khai-op export-scorer` writes it as a portable `khai.scorer-bundle.v1` source bundle that describe publishes (`capabilities.scoring` / `scorer_bundles`) and the engine's `evaluate_predictions` Job stages and runs on any image whose `scorer_runtime` its `requires` satisfies |
| `contracts.py` | this image's component and base-operation contracts; `base_operations.py` declares the seven binding templates and the score/embed file-reference schemas. Shared nested `AnalysisRequest` and `Selection`, `GearRequest`, `Exported` and `DeploymentCheck` remain in core. Deploy's compiled-engine latency Job and this image's separate checkpoint timer write `DeploymentCheck`; model decisions read the result |
| `.agents/skills/khai-model-gear/` | the gear's SKILL.md and `references/ops.yaml` (agent-facing, not packaged) |
| `tests/` | `config/`, `gear/` (the declarations, the decisions, and ops.yaml against them), `ops/`, `integration/` suites and the cross-gear import check |
| `docker/` | the model container image (PyTorch base) |
| `docs/` | PACKS.md, training.md, model-configuration.md, siglip2-config.md |

## Import rules

Base operation components are declared here with `bound: binding`; the host must refuse an offered
manifest operation with no installed bound declaration. `scripts/make_components.py` also generates
`gear/schemas.yaml`, publishing `image-mining-request.v1` without making core import this package.
Keep public schema IDs, descriptions and constraints unchanged when moving a contract.

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_pytorch.config` | everywhere | `khai.core.cv`, plain libraries | `ops`, `khai.op`, `khai.harness`, other gears, torch, numpy | `khai-pytorch` | published through the plug-in's `config_package`; the suites install `CONFIG` |
| `khai_pytorch.ops` | the PyTorch container | `config`, `contracts`, `khai.core.cv`, `khai.op` | `khai.harness` (the gear rules), `khai_data_services`, `khai_deploy` | `khai-pytorch[ops]` | `khai.stacks` "model" |

| `khai_pytorch.scoring` | the PyTorch container | the standard library, numpy, jsonschema, `khai.op.api`, its own package | `khai.op` internals beyond `api`, `config`, `contracts`, `gear`, `khai.harness`, other gears, torch | `khai-pytorch[ops]` | `Registries.scorers` (filled by `ops/plugin.py`) |

| `khai_pytorch.contracts` | everywhere | `khai.core`, pydantic | `ops`, `gear`, `config`, `khai.op`, `khai.harness`, other gears | `khai-pytorch` | imported by `ops`, `gear` and the generator of `gear/components.yaml` |
| `khai_pytorch.gear.decisions` | the PyTorch container, in a `decide` Job | the standard library, `khai.core`, its own package, `khai_pytorch.contracts` | `khai.harness`, `khai.op`, `ops`, `config`, other gears, torch, numpy | `khai-pytorch` | `Registries.decisions` (filled by `ops/plugin.py`) |

- The plug-in declares its khai API majors as `khai_api={"op": <khai.op.api major>, "core": <khai.core.cv.api major>}` on the `StackPlugin` in `ops/plugin.py`; `plugins.active()` refuses a plug-in that declares none or the wrong majors — bump the declaration with the API the plug-in builds against.
- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- Keep tunable defaults out of module constants: deployment defaults live in `khai/core/cv/defaults.py`,
  model defaults/validation/YAML recipes in `config/models/<model>/` (shared building blocks in
  `config/common/`); the composition root passes overrides.
- Keep imports free of I/O and optional GPU initialization.
- Gears exchange files, not imports: `predict` saves the measurements gap analysis reads, `infer` the
  predictions pseudo-labelling reads, `embed` the embeddings (`khai.op.embeddings`) and `score` the mining
  scores (`khai.op.mining`) that the data stack's `mine` / `select` read. This stack runs without the data
  gear installed.
- `gear/components.yaml` is generated: change the tables of `scripts/make_components.py` (or a class of `contracts.py`) and run it.
  A docstring of a contract class travels as the schema's `description`: rewording one changes the document.
  A component is declared by the repository whose image runs it: this file also declares
  `checkpoint.measure` and `student.evaluate`, which run on checkpoints. The common
  `checkpoint_measure` step explicitly uses `measure.local_gpu`; deploy owns
  `student.check-deployment` (compiled engines only) and `student.compile`
  (`tests/gear/test_components.py`).

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` plus this project editable in `.venv`: the `khai` requirement is the Makefile's `KHAI_SPEC` — the editable sibling `-e $(TAO_KHAI)/khai[op]` (default `../tao-khai`) when its `pyproject.toml` is there, else `khai[op]@git+…tao-khai.git@$(KHAI_REF)` (`KHAI_REF ?= khai`); `KHAI_SPEC='dist/khai-<version>-py3-none-any.whl[op]'` installs a built wheel and `KHAI_INDEX_URL` adds `--extra-index-url`. `make dev-ops` builds `.venv-ops`
the same way with the ops extras; `make test` runs the ops.yaml/config
suites and the cross-gear guard, `make test-ops` the ops suites in `.venv-ops`; `make lint` runs
lint-imports; `make wheels` builds the wheels in place, from the checkouts (with uv, or `python3.12` and pip
when uv is missing); `make image` builds the container from the `dist/` wheels and fails unless every module
imports in it (`make image-check` checks an image alone; needs Docker).
