# TODO: Model name

TODO: one paragraph — what the model does, its architecture, and where it comes from.

## Task and data

- **Task profile:** TODO (e.g. `segmentation.referring.v1`); **data format:** TODO (e.g. `mgd.referring`).
- TODO: the fields each annotation row needs and any extra inputs (embeddings, prompts).

## Layout

| Path | Contents |
| --- | --- |
| `dataloader/` | TODO: `DataModule` subclass — data processing, dataset classes and transforms |
| `model/` | TODO: network code (group by role in subfolders when large: `backbone/`, `head/`, `loss/`, ...); import shared backbones from `models/backbones/` |
| `utils/` | TODO: helpers shared by the dataloader, model and scripts |
| `scripts/inference.py` | `Inferencer`: forward pass and post-processing; CLI |
| `scripts/evaluate.py` | `Evaluator`: shared task scoring plus TODO diagnostics; CLI |
| `scripts/train.py` | `Trainer`: TODO optimizer, per-sample loss, checkpoint format (the core runs them on PyTorch Lightning); CLI |
| `scripts/analyze.py` | `GapAnalyzer`: shared failures plus TODO slices; CLI |
| `scripts/enhance.py` | `DataEnhancer`: TODO embeddings; mining and pseudo-labeling; CLI |
| `scripts/export.py` | `Exporter`: TODO the graphs to export (`specs`); the core writes ONNX and `export.json`; CLI |
| `pack.py` | `ModelPack`: names the component subclasses and builds the model |
| `manifest.json` | Identity, operations, requirements, defaults and configuration schema |

## Configuration

| Setting | Default | Notes |
| --- | --- | --- |
| TODO | TODO | TODO |

## Usage

```bash
khai-op selfcheck --pack <this folder> --config config.json
khai-op evaluate  --pack <this folder> --checkpoint model.ckpt --data annotations.jsonl --images images/ --output eval/
khai-op train     --pack <this folder> --checkpoint model.ckpt --data annotations.jsonl --images images/ --output train/ --epochs 2
khai-op inference --pack <this folder> --checkpoint model.ckpt --data rows.jsonl --images images/ --output pred/
khai-op infer     --pack <this folder> --checkpoint model.ckpt --data rows.jsonl --images images/ --output infer/
khai-op export    --pack <this folder> --checkpoint train/model.pth --output export/
```

The worker has no decision values of its own: operations that need them (COCO scoring, gap analysis, mining,
pseudo-labels, embeddings) take the host-resolved values with `--values values.json` (`python -m khai.core.cv values > values.json`).

## Checkpoints

TODO: the expected checkpoint format, how it is loaded, and what training writes.

## Evaluation

Scored by the shared task scorer in `khai/op/tasks/<category>/<name>.py` (TODO: name the protocol and metric).

## Provenance and license

TODO: upstream source, commit, license, and what was changed. Keep upstream license files in this folder.

## Limitations

TODO: known gaps (hardware, determinism, unsupported inputs).
