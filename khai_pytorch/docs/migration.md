# Where the code in `khai_pytorch/` came from

This folder is the KHAI part of this repository. TAO's own code is not changed, and neither side
imports the other. The code was moved and renamed from the repositories below; behaviour is unchanged.

| Folder | Holds | From |
|---|---|---|
| `config/` | The six model configurations, their catalog entries and building blocks; the tunable ranges | khai-core `cv/config/models/`, `cv/config/common/`, `cv/catalog/models/`; HPO branch khai-core `cf52c8a` |
| `ops/` | Model packs, trainers, objectives, distillation, NAS, quantization, measurement, the evaluator, the data module and the pack script commands (op side) | khai-cv `models/`, `model_gear/` (without compile), `core/lightning/`, `core/base.py`, `core/checkpoints.py`, `core/scripts.py`, the trainer, inferencer, exporter, evaluator and data components; HPO branch khai-cv `e703b8a` |
| `.agents/skills/khai-model-gear/` | The gear's skill and its list of ops | new |
| `tests/config/`, `tests/gear/test_ops_yaml.py`, `tests/ops/` | The configurations' tests, ops.yaml against khai's model gear builders, the ops' tests | the same repositories' tests |
| `docker/` | The PyTorch op image | khai-cv `Dockerfile`, on the PyTorch base |

Sources: khai-cv `120c0ee`, khai-harness `9be804b`, khai-core `e01007e`.

## Names

| Before | Now |
|---|---|
| `khai_cv` modules of this gear | `khai_pytorch.ops` |
| Shared code: `khai_core.cv`, `khai_harness.cv`, the op service of `khai_cv` | `khai.core.cv`, `khai.harness.cv`, `khai.op` (the `khai` distribution in tao-khai) |

The distribution is `khai-pytorch`. It is found through the `khai.stacks` entry point (op side). The
model gear's steps and decisions, once `khai_pytorch.gear`, moved back to khai
(`khai.harness.cv.runner.gears.model_gear`), so the host needs no install of this repository. Its
model configurations are not published: siglip2-pas moved to khai's built-in configuration, and the
others stay unpublished until they move too.

## Notes

- tao-khai is this repository's `tao-core` submodule, pinned to khai/tao-khai. Until `khai` is published
  as a package, `make dev`, `make wheels` and `make image` read it from there (`TAO_KHAI`, default `../tao-khai`).
- The image is `khai-pytorch:dev`. It installs wheels only.
- Neither the package nor its suites import another gear (`tests/test_no_cross_gear_imports.py` and the
  import contract hold it at zero), and the image carries the model stack only (`KHAI_STACK=model`). What the
  data stack needs from a model is a file: `predict` saves the per-sample measurements its `analyze` reads,
  `infer` the predictions its `pseudo_label` reads, `embed` the embeddings (`khai.op.embeddings`) and `score`
  the mining scores (`khai.op.mining`) its `mine` / `select` read. A pack's embedder is its own component
  (`ops/components/embedder.py`); gap analysis, neighbour and hybrid selection and pseudo-label selection are
  the data stack's.
