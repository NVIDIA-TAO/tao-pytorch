# khai-pytorch

The PyTorch part of the KHAI model gear: its ops (the `model` stack plug-in of the operation
container — packs, trainers, objectives, methods and the built-in model packs). The model gear's
steps and decisions are khai's own: the step cards and the workflow file in `khai/skills/model-gear/`,
and `khai.harness.cv.model`, in tao-khai. The model
configurations that khai does not have itself (dinov3, foundationpose, segformer, oneformer,
mask-grounding-dino, siglip2) and their catalog entries live in `config/`. The image brings them:
`ops/plugin.py` names them, `khai-op describe` lists every model of the image with its whole
manifest, and a khai host can use a model once its site file names this image for it.
siglip2-pas is khai's built-in configuration
(`khai/core/cv/config/models/siglip2_pas/` in tao-khai); its pack stays in `ops/models/siglip2_pas/`.

- `ops/` runs in the PyTorch container: it may import `khai.core.cv`, `khai.op`, its `config` and —
  on the pinned lines only — `khai_data_services.ops`; never `khai.harness` (the gear rules).
- `config/` is shared contract code: it imports only `khai.core.cv` and plain libraries.

`lint-imports` keeps both contracts (see `pyproject.toml`); the exact `khai_data_services.ops`
import lines are pinned by `tests/test_no_cross_gear_imports.py`.

```text
khai_pytorch/
├── config/              the image's own model configurations + catalog entries
├── ops/                 plugin.py + packs/methods/models (khai.stacks "model")
├── skills/khai-model-gear/   SKILL.md + references/ops.yaml
├── skills/khai-foundationpose-finetune/   RGB-D fine-tuning recipe and native training job
├── docker/Dockerfile    the PyTorch container (khai-op ENTRYPOINT, KHAI_STACK=model,data)
└── tests/               config/ gear/ (ops.yaml vs khai's builders) ops/ integration/ + the cross-gear guard
```

tao-core is this repository's `tao-core` submodule, pinned to khai/tao-khai (`TAO_CORE`, default
`../tao-core`): run `git submodule update --init tao-core` in a fresh clone. tao-data-services is a
sibling checkout (`TAO_DATA_SERVICES`, default `../../tao-data-services`).

```bash
make dev          # editable khai[op] from $(TAO_CORE) plus this project (.venv)
make dev-ops      # the ops environment .venv-ops (khai[op], khai-data-services[ops], .[ops])
make test         # pytest tests/gear + tests/config + the cross-gear guard
make test-ops     # pytest tests/ops in .venv-ops
make lint         # lint-imports
make wheels       # build dist/*.whl in place (this repo, khai, khai-data-services),
                  # with uv or else python3.12 and pip
make image        # docker build khai-pytorch:dev from the wheels, then image-check it (needs Docker)
make image-check  # every module of the image must import in it (KHAI_PYTORCH_IMAGE, default khai-pytorch:dev)
```
