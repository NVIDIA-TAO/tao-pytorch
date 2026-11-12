# AGENTS.md — tao-pytorch (GitLab khai/tao-pytorch)

## Repository responsibility

Own the PyTorch part of the CV model gear: the `khai.gears` package `khai_pytorch.gear` (the model
gear's steps and decisions), the `khai.stacks` ops plug-in `khai_pytorch.ops` (the model stack's
packs, trainers, objectives, methods and built-in models) and `khai_pytorch.config` (the model
configurations and catalog entries, published through the `khai.config` entry point). This folder
is both the project root (the `khai-pytorch` distribution) and the import package `khai_pytorch`;
TAO's code (`nvidia_tao_pytorch/`, its tests, docker, docs and root files) is untouched and nothing
here imports `nvidia_tao_*`. Shared contracts live in tao-core's `khai.core.cv`; the runner
framework in `khai.harness.cv`; the operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `config/` | the six model configurations, `config/common/` building blocks and `catalog.yaml` entries; `khai.config` "pytorch" |
| `gear/` | the `khai.gears` "model_gear" package: steps and decisions, runs on the agent host |
| `ops/` | the `khai.stacks` "model" plug-in: packs, trainers, methods, runs in the PyTorch container |
| `skills/khai-model-gear/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `config/`, `gear/`, `ops/`, `integration/` suites and the cross-gear import check |
| `docker/` | the model+data container image (PyTorch base) |
| `docs/` | PACKS.md, training.md, model-configuration.md, siglip2-config.md |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_pytorch.config` | everywhere | `khai.core.cv`, plain libraries | `ops`, `gear`, `khai.op`, `khai.harness`, other gears, torch, numpy | `khai-pytorch` | `khai.config` "pytorch" |
| `khai_pytorch.gear` | the agent host | `config`, `khai.core.cv`, `khai.harness.cv.documents`, `khai.harness.cv.errors`, `khai.harness.cv.runner.engine` (and `.components`), `khai.harness.cv.registries.packaged`, `khai.harness.cv.runner.gears.common` | `ops`, `khai.op`, other gear packages, NumPy, PyTorch, PIL, SciPy, cv2 | `khai-pytorch[gear]` | `khai.gears` "model_gear" |
| `khai_pytorch.ops` | the PyTorch container | `config`, `khai.core.cv`, `khai.op`, the pinned `khai_data_services.ops` lines | `gear`, `khai.harness`, `khai_deploy` | `khai-pytorch[ops]` | `khai.stacks` "model" |

- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- Keep tunable defaults out of module constants: deployment defaults live in `khai/core/cv/defaults.py`,
  model defaults/validation/YAML recipes in `config/models/<model>/` (shared building blocks in
  `config/common/`); the composition root passes overrides.
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the sibling tao-khai checkout `$(TAO_CORE)` (default
`../../tao-khai`) plus this project editable in `.venv`; `make dev-ops` builds `.venv-ops` against
`$(TAO_DATA_SERVICES)` (default `../../tao-data-services`) too; `make test` runs the gear/config
suites and the cross-gear guard, `make test-ops` the ops suites in `.venv-ops`; `make lint` runs
lint-imports; `make image` builds the container from the `dist/` wheels (needs Docker).
