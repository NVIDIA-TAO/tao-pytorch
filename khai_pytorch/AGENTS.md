# AGENTS.md — tao-pytorch (GitHub NVIDIA-TAO/tao-pytorch)

## Repository responsibility

Own the PyTorch part of the CV model gear's ops: the `khai.stacks` ops plug-in `khai_pytorch.ops` (the model stack's
packs, trainers, objectives, methods and built-in models) and `khai_pytorch.config` (the model
configurations and catalog entries that khai does not have itself: it has only siglip2-pas. The plug-in
brings them to the image, and a host asks the image: `khai-op describe`). The model gear's steps and
decisions are khai's (tao-khai `khai/harness/cv/runner/gears/model_gear/`); change them there. This folder
is both the project root (the `khai-pytorch` distribution) and the import package `khai_pytorch`;
TAO's code (`nvidia_tao_pytorch/`, its tests, docker, docs and root files) is untouched and nothing
here imports `nvidia_tao_*`. Shared contracts live in tao-core's `khai.core.cv`; the runner
framework in `khai.harness.cv`; the operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `config/` | the model configurations that khai does not have itself (it has siglip2-pas), `config/common/` building blocks and `catalog.yaml` entries; `ops/plugin.py` brings them to the image, `tests/conftest.py` declares them for the suites |
| `ops/` | the `khai.stacks` "model" plug-in: packs, trainers, methods, runs in the PyTorch container |
| `skills/khai-model-gear/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `config/`, `gear/` (ops.yaml against khai's model gear builders), `ops/`, `integration/` suites and the cross-gear import check |
| `docker/` | the model+data container image (PyTorch base) |
| `docs/` | PACKS.md, training.md, model-configuration.md, siglip2-config.md |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_pytorch.config` | everywhere | `khai.core.cv`, plain libraries | `ops`, `khai.op`, `khai.harness`, other gears, torch, numpy | `khai-pytorch` | the plug-in's `config`; the suites install `CONFIG` |
| `khai_pytorch.ops` | the PyTorch container | `config`, `khai.core.cv`, `khai.op`, the pinned `khai_data_services.ops` lines | `khai.harness` (the gear rules), `khai_deploy` | `khai-pytorch[ops]` | `khai.stacks` "model" |

- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- Keep tunable defaults out of module constants: deployment defaults live in `khai/core/cv/defaults.py`,
  model defaults/validation/YAML recipes in `config/models/<model>/` (shared building blocks in
  `config/common/`); the composition root passes overrides.
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the `tao-core` submodule `$(TAO_CORE)` (default
`../tao-core`) plus this project editable in `.venv`; `make dev-ops` builds `.venv-ops` against
`$(TAO_DATA_SERVICES)` (default `../../tao-data-services`) too; `make test` runs the ops.yaml/config
suites and the cross-gear guard, `make test-ops` the ops suites in `.venv-ops`; `make lint` runs
lint-imports; `make wheels` builds the wheels in place, from the checkouts (with uv, or `python3.12` and pip
when uv is missing); `make image` builds the container from the `dist/` wheels and fails unless every module
imports in it (`make image-check` checks an image alone; needs Docker).

## Licences

- Every `.py` and `.sh` file starts with the SPDX header (`# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.` and `# SPDX-License-Identifier: Apache-2.0`), after any shebang. Files with their own third-party or full-text licence header keep it.
- Add a third-party dependency only if it is under Apache-2.0, MIT or BSD; ask before adding one under any other licence.
