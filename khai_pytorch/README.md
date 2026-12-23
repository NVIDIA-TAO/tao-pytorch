# khai-pytorch

The PyTorch part of the KHAI model gear: its ops (the `model` stack plug-in of the operation
container — packs, trainers, objectives, methods and the built-in model packs), the gear's
declarations and rules (`gear/`: `gear.yaml`, `steps.yaml`, `components.yaml`, `workflows/` and
`decisions/`, which a `decide` Job runs) and the request and result classes of the components
this image runs (`contracts.py`). tao-khai carries no rule, contract class or name of this gear:
its modules (`ops/modules.py`), its component kinds and its own names (`gear/names.py`) are text
here. The model
configurations that have not moved to khai yet (dinov3, segformer, oneformer,
mask-grounding-dino, siglip2) and their catalog entries live in `config/`; they are not published,
so khai's catalog and the worker do not list them, and only this repository's suites declare them
(`tests/conftest.py`). siglip2-pas, the one model khai supports, is khai's built-in configuration
(`khai/core/cv/config/models/siglip2_pas/` in tao-khai); its pack stays in `ops/models/siglip2_pas/`.

- `ops/` runs in the PyTorch container: it may import `khai.core.cv`, `khai.op`, its `config` and
  `contracts`;
  never another gear's package and never `khai.harness` (the gear rules). What another stack needs
  from a model is a file: `predict` saves measurements, `infer` predictions, `embed` embeddings and
  `score` the mining scores.
- `config/` is shared contract code: it imports only `khai.core.cv` and plain libraries.
- `contracts.py` is read by the rules and by the ops: it imports `khai.core` and pydantic only.

`lint-imports` keeps both contracts (see `pyproject.toml`); `tests/test_no_cross_gear_imports.py`
checks that neither the package nor its suites import another gear.

```text
khai_pytorch/
├── config/              not-yet-moved model configurations + catalog entries (not published)
├── contracts.py         the request / result classes of the gear's components this image runs
├── gear/                gear.yaml, steps.yaml, components.yaml (generated), workflows/, decisions/, names.py
├── ops/                 plugin.py + modules.py + packs/methods/models (khai.stacks "model")
├── .agents/skills/khai-model-gear/   SKILL.md + references/ops.yaml
├── docker/Dockerfile    the PyTorch container (khai-op ENTRYPOINT, KHAI_STACK=model)
└── tests/               config/ gear/ (ops.yaml vs khai's builders) ops/ integration/ + the cross-gear guard
```

tao-khai is this repository's `tao-core` submodule, pinned to khai/tao-khai (`TAO_KHAI`, default
`../tao-khai`): run `git submodule update --init tao-core` in a fresh clone.

```bash
make dev          # khai[op] (KHAI_SPEC: editable $(TAO_KHAI)/khai when present, else the
                  #   git pin KHAI_REF, a wheel path, or KHAI_INDEX_URL) plus this project (.venv)
make dev-ops      # the ops environment .venv-ops (khai[op], .[ops])
make test         # pytest tests/gear + tests/config + the cross-gear guard
make test-ops     # pytest tests/ops in .venv-ops
make lint         # lint-imports
make wheels       # build dist/*.whl in place (this repo, khai), with uv or else python3.12 and pip
make image        # docker build khai-pytorch:dev from the wheels, then image-check it (needs Docker)
make image-check  # every module of the image must import in it (KHAI_PYTORCH_IMAGE, default khai-pytorch:dev)
```
