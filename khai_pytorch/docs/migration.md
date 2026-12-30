# Where the code in `khai_pytorch/` came from

This folder is the KHAI part of this repository. TAO's own code is not changed, and neither side
imports the other. The code was moved and renamed from the repositories below; behaviour is unchanged.

| Folder | Holds | From |
|---|---|---|
| `config/` | The six model configurations, their catalog entries and building blocks; the tunable ranges | khai-core `cv/config/models/`, `cv/config/common/`, `cv/catalog/models/`; HPO branch khai-core `cf52c8a` |
| `ops/` | Model packs, trainers, objectives, distillation, NAS, quantization, measurement, the evaluator, the data module and the pack script commands (op side) | khai-cv `models/`, `model_gear/` (without compile), `core/lightning/`, `core/base.py`, `core/checkpoints.py`, `core/scripts.py`, the trainer, inferencer, exporter, evaluator and data components; HPO branch khai-cv `e703b8a` |
| `skills/khai-model-gear/` | The gear's skill and its list of ops | new |
| `tests/config/`, `tests/gear/test_ops_yaml.py`, `tests/ops/` | The configurations' tests, ops.yaml against khai's model gear builders, the ops' tests | the same repositories' tests |
| `docker/` | The PyTorch op image | khai-cv `Dockerfile`, on the PyTorch base |

Sources: khai-cv `120c0ee`, khai-harness `9be804b`, khai-core `e01007e`.

## Names

| Before | Now |
|---|---|
| `khai_cv` modules of this gear | `khai_pytorch.ops` |
| Shared code: `khai_core.cv`, `khai_harness.cv`, the op service of `khai_cv` | `khai.core.cv`, `khai.harness.cv`, `khai.op` (the `khai` distribution in tao-core) |

The distribution is `khai-pytorch`. It is found through the `khai.stacks` entry point (op side). The
model gear's steps and decisions, once `khai_pytorch.gear`, moved back to khai
(`khai/skills/model-gear/*/`, `khai.harness.cv.model`), so the host needs no install of this repository. The
configuration of siglip2-pas moved to khai too. The other model configurations stay here, and the image
brings them: a khai host asks it which models it has (`khai-op describe`).

## Notes

- tao-core is this repository's `tao-core` submodule, pinned to khai/tao-khai. Until `khai` is published
  as a package, `make dev`, `make wheels` and `make image` read it from there (`TAO_CORE`, default `../tao-core`).
- The image is `khai-pytorch:dev`. It installs wheels only.
- The op side imports `khai_data_services.ops` in a fixed list of lines (the data enhancer and hybrid
  mining). The list is pinned by `tests/test_no_cross_gear_imports.py` and the import contract; it ends
  when `embed` is an op of this stack and hybrid mining reads embeddings from files.
