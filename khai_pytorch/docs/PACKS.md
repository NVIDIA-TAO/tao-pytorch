# Packs: models and tasks

For model and task contributors. A **pack** is one model family: a folder under `khai_pytorch/ops/models/` with its code and a `ModelPack` that builds the model and names its component subclasses. Everything else is shared: one flow per operation, one evaluation per task, and the `khai-op` command. Where packs sit in the repository: [components](components.md).

Built-in packs: `mask_grounding_dino` (`segmentation.referring.v1`), `segformer` and `oneformer` (`segmentation.semantic.v1`), `siglip2`, `siglip2-pas` and `dinov3` (`embedding.retrieval.v1`). `models/backbones/` holds shared backbones; `models/_template/` is the starting point for a new pack and is never discovered.

## Manifest

A built-in pack has selection metadata in `khai_pytorch/config/models/<folder>/catalog.yaml`
(shape `ModelMetadata`) and runtime configuration in `khai_pytorch/config/models/<folder>/`.
Python section files own defaults and validation; `experiment.yaml` supplies recipe overrides.
The worker API `khai.op.loader.model_manifests()` combines them into the existing `PackManifest`
shape, including `defaults` and `config_schema`. An external pack still carries the complete
manifest as `manifest.json`. The loader resolves and validates configuration before importing
model code. Keep tunable values in `khai_pytorch/config`; model execution stays in `khai_pytorch/ops`.

## Layout

Model implementations use the layout below; `tests/unit/packs/test_contract.py`
checks it and `khai-op selfcheck` reports layout issues. A built-in variant such
as `siglip2-pas` may reuse component directories and scripts from its registered
catalog `family` (`siglip2`). It keeps its own `pack.py`, `__init__.py`, README,
and applicable license files, without duplicate wrappers or empty directories.
Layout reuse is informational: the entry class explicitly inherits or names the
runtime components. External packs still need their own layout.

```
my_model/
  README.md          task, data, configuration, usage, checkpoints, provenance, limits
  manifest.json      only for a pack outside this repository
  pack.py            the ModelPack: names the component subclasses, implements build_model(checkpoint)
  __init__.py
  dataloader/        DataModule subclass: datasets, image loading, transforms, target encoding
  model/             network code (reuse models/backbones/ instead of copying)
  utils/             helpers shared by the folders above
  scripts/           one module per component: inference.py, evaluate.py, train.py, embed.py;
                     optional export.py (Exporter) and setup.py (asset download, checkpoint conversion)
  LICENSE, NOTICE    upstream license files when code is adapted
```

## Components (hooks)

`khai_pytorch.ops.components` has one base class per component (`khai.op.components` keeps the shared
`Component`/`ScoringContext` bases and the row-file helpers). The base owns what must behave the same for every model (sequencing, scoring, loop rules, artifact formats); a model overrides only what is specific to it. `pack.py` names its subclasses as `".module:Class"` strings, imported on first use.

| Component | A model implements | File |
|---|---|---|
| `DataModule` | `load_sample(row, image_root)` (inference: must not need annotations); optional `load_training_sample` for targets or augmentation | `dataloader/` |
| `Inferencer` | `forward`, `postprocess`; optional `context` (e.g. `torch.inference_mode`) | `scripts/inference.py` |
| `Evaluator` | optional `extra_metrics` (diagnostics); it cannot override the task's shared scoring | `scripts/evaluate.py` |
| `Trainer` | `build_optimizer`, `training_step(sample) -> loss`, `save_checkpoint`; optional `setup`, `default_epochs`, `batch_size`, `accumulation_steps`, `build_scheduler`, `clip_norm`, `precision`, `train_dataloader`, per-step hooks (`on_epoch_start`, `on_batch_start`, `on_optimizer_step`, `on_epoch_end` -> validation metrics), resume hooks (`training_state`, `load_training_state`, `check_resume`), process layout (`world_size`, `num_nodes`). The core runs them on PyTorch Lightning ([training](training.md)) | `scripts/train.py` |
| `Embedder` | `embed_one` (model features), so mining can select in the model's own space; optional `embedding_space` | `scripts/embed.py` |
| `Exporter` | `specs(model, target) -> [ExportSpec]` (graphs to trace); optional `prepare`, `sidecars`. An `ExportSpec` may carry `postprocess` — the `export.json` entries decoding graph outputs into the task's prediction fields (`khai.op.postprocess` steps or `in_graph`) — only where the pack's `Inferencer.postprocess` is exactly expressible in the vocabulary (siglip2's float cast is; the class-id remaps and score fusions of the segmentation packs are not, so those graphs carry none and engine accuracy is `postprocess_missing` for them) | `scripts/export.py` |

`ModelPack.selfcheck()` may add readiness facts and blockers (assets, licenses).

## Operations

In KHAI every operation is one Job: `khai-op run --job job.json --inputs DIR --outputs DIR` in the operation container ([decisions](decisions.md#harness-host-and-operation-container-one-job-per-operation)). `job.json` is an `OperationRequest` whose payload is a `PackJob` (`khai.core.cv.schema.packs`). The Job runs a runner component, a dataset service, or a flow a stack plug-in registers (`Registries.flows`: the model stack's `khai_pytorch.ops.flows` — `predict`, `evaluate`, `train`, `infer`, `export`, `embed`, `score`; the data stack's `analyze`, `mine`, `select` and `pseudo_label` are model-free services that read the files these flows save); any other operation is a gear's own name, valid when an image's describe document offers it (`khai.core.cv.vocab.Operation` lists only tao-khai's own). Training, inference, export and tracking: [training](training.md). Outputs: `result.json`, `operation.log`, `manifest.json` (every output file with its sha256).

The same flows run directly for any pack location, with the same arguments for every model:

```bash
khai-op train|evaluate|infer|inference|embed|score (--pack DIR | --model ID) \
    --checkpoint C --data rows.jsonl --images DIR --output OUT [--config cfg.json]   # see --help per command
khai-op export (--pack DIR | --model ID) --checkpoint C --output OUT [--config cfg.json]   # no data
khai-op list                                                                       # built-in packs
khai-op probe --requirements '{"device": "cuda", "modules": ["torch"]}'           # this interpreter
khai-op selfcheck (--pack DIR | --model ID) [--config cfg.json]                    # modules, device, pack import
```

## Add a model

1. Copy the template: `cp -r khai_pytorch/ops/models/_template khai_pytorch/ops/models/my_model` (folder names use underscores, manifest ids hyphens).
2. For a built-in pack, add `catalog.yaml`, typed configuration sections, `default_config.ExperimentConfig`, and `experiment.yaml` in `khai_pytorch/config/models/my_model/`: the model plug-in's `config_package` publishes them to khai's catalog and the worker. Delete the template's `manifest.json`. External packs keep their complete `manifest.json`. Add `embed` only when `Embedder.embed_one` is implemented.
3. Fill in every `TODO` of the layout and the README. For referring segmentation, a prediction is `{"mask": bool array (H, W) or None, "no_target": bool}`. Do not compute metrics in the model.
4. Check the environment: `khai-op list`, `khai-op selfcheck --pack khai_pytorch/ops/models/my_model`.
5. Bind it: a binding (the host's binding catalog in khai.harness, `khai.harness.cv.registries.bindings.BindingCatalog`, built by the composition root) names `id`, `model`, optionally `pack` (a directory; default the built-in pack), `config`, `options`, `timeout_seconds`, `operations`, `requirements`. No host code is needed. A binding's identity covers the pack's source files, its configuration, its manifest and the installed khai.op sources, so editing any of them invalidates it.
6. Test it on a tiny dataset (see `tests/unit/packs/test_contract.py`) and add the model's own tests under `tests/unit/packs/` (for example `test_mask_grounding_dino.py`).

## Add a task

A task is written once and shared by every model of it, so results are comparable.

1. Write the profile here, `khai_pytorch/config/tasks/<category>/<name>.yaml` (kind `khai/task-contract@1`, schema `khai.core.cv.schema.tasks.TaskProfile`): identity, annotation contract, metrics (direction, unit, bounds; the first is the KPI), protocol and its constants, scoring options schema. The model plug-in's `tasks_package` publishes it; a task of another image is staged per Job as a `task_contract` document.
2. Add the task in three layers, one per gear. In tao-khai `khai/op/tasks/<category>/<name>/`: the `TaskContract` and `TaskCodec` (and `TASK`, the façade) — row identities, assets, serialize and pseudo-labels. The scorer belongs to this repository: `khai_pytorch/scoring/<category>/<name>.py` — one `Scorer` subclass (`score` per sample, `metrics` per dataset; `score_all` for dataset-level scoring such as retrieval) added to `khai_pytorch/scoring/__init__.py`'s `SCORERS` (shared math in `khai_pytorch/scoring/common.py`). The gap analyzer belongs to the data gear (tao-data-services `ops/tasks/<category>/<name>/gap_analyzer.py`); it works from the saved measurement and the row alone.
3. `khai.op.tasks` builds its `Task` façade from the declared profile (a task id needing a codec override joins `khai.op`'s `_CODECS`); test scoring in `tests/ops/unit/scoring/` (ideally against an independent reference) and the analyzer in the data gear's tests.

The runner wraps every registered task in one generic adapter (`jobs/tasks.py`); nothing else is needed. Registered tasks: `khai.op.tasks.profiles()`.

**Fair comparison.** A model may change how it predicts and add diagnostic `extra_metrics`; it cannot redefine task metrics (`TypeError` when the class is defined). Scoring options (`scoring` in the request) are set once per plan and win over a pack's own `task_options`.

## Worker environment

```bash
pip install -e .                 # khai.op: core, task scoring (contracts are khai's)
pip install -e '.[mgd]'          # Mask Grounding DINO
pip install -e '.[vision]'       # SegFormer, OneFormer, SigLIP2, DINOv3
pip install -e '.[models]'       # every runnable model (the shared GPU image)
python -m khai_pytorch.ops.models.segformer.scripts.setup --output .khai/models/segformer-b0-ade   # likewise oneformer, siglip2, dinov3
python -m khai_pytorch.ops.models.mask_grounding_dino.scripts.setup --download-text
```

## Licensing

Model code adapted from upstream keeps its `LICENSE` and `NOTICE` files (`models/<m>/`, `models/backbones/`); they ship in the wheel (`pyproject.toml` package data). Keep them when changing or distributing model code.

## Reference results

Real-data checks with `khai-op evaluate` on an H100 (facts for these checkpoints and protocols):

| Pack | Checkpoint | Data | Result |
|---|---|---|---|
| `segformer` | `nvidia/segformer-b0-finetuned-ade-512-512` (converted) | ADE20K validation, second half (1000 images) | mIoU 0.361, pixel accuracy 0.773 |
| `oneformer` | `shi-labs/oneformer_ade20k_swin_tiny` | same | mIoU 0.490, pixel accuracy 0.829 |
| `siglip2` | `google/siglip2-base-patch16-224` | ADE20K validation scene retrieval (1540 images, 212 scenes) | mAP 0.477, R@1 0.621, R@5 0.835 |
| `dinov3` | `timm/vit_base_patch16_dinov3.lvd1689m` | same | mAP 0.480, R@1 0.576, R@5 0.805 |

Reference equivalence with the upstream implementations is tested in `tests/unit/packs/test_vision_packs.py` and `test_oneformer.py`.
