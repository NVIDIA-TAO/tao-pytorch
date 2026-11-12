# khai-pytorch

The PyTorch part of the KHAI model gear: its gear (the model gear's step builders and ladder/NAS
decisions for the host's workflow runner) and its ops (the `model` stack plug-in of the operation
container — packs, trainers, objectives, methods and the built-in model packs). The model
configurations and their catalog entries live in `config/` (published through the `khai.config`
entry point).

- `gear/` runs on the agent side: it may import `khai.core.cv`, its `config` and the allowed
  `khai.harness.cv` modules; never `ops`, `khai.op`, another gear package, NumPy, PyTorch, PIL,
  SciPy or cv2.
- `ops/` runs in the PyTorch container: it may import `khai.core.cv`, `khai.op`, its `config` and —
  on the pinned lines only — `khai_data_services.ops`; never `gear` or `khai.harness`.
- `config/` is shared contract code: it imports only `khai.core.cv` and plain libraries.

`lint-imports` keeps all three contracts (see `pyproject.toml`); the exact `khai_data_services.ops`
import lines are pinned by `tests/test_no_cross_gear_imports.py`.

```text
khai_pytorch/
├── config/              model configurations + catalog entries (khai.config "pytorch")
├── gear/                steps + decisions (khai.gears "model_gear")
├── ops/                 plugin.py + packs/methods/models (khai.stacks "model")
├── skills/khai-model-gear/   SKILL.md + references/ops.yaml
├── docker/Dockerfile    the PyTorch container (khai-op ENTRYPOINT, KHAI_STACK=model,data)
└── tests/               config/ gear/ ops/ integration/ + the cross-gear guard
```

tao-core is this repository's `tao-core` submodule, pinned to khai/tao-khai (`TAO_CORE`, default
`../tao-core`): run `git submodule update --init tao-core` in a fresh clone. tao-data-services is a
sibling checkout (`TAO_DATA_SERVICES`, default `../../tao-data-services`).

```bash
make dev      # editable khai[op] from $(TAO_CORE) plus this project (.venv)
make dev-ops  # the ops environment .venv-ops (khai[op], khai-data-services[ops], .[ops])
make test     # pytest tests/gear + tests/config + the cross-gear guard
make test-ops # pytest tests/ops in .venv-ops
make lint     # lint-imports
make wheels   # build dist/*.whl for the image (this repo, khai, khai-data-services)
make image    # docker build khai-pytorch:dev from the wheels (needs Docker)
```
