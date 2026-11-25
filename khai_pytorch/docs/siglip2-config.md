# SigLIP2/PAS configuration

SigLIP2 and SigLIP2/PAS have separate catalog entries. Both use the
catalog/config layout: catalog YAML describes selection
facts, while Python configuration sections and a YAML recipe define execution.
siglip2-pas is khai's built-in model (the one model khai supports); siglip2's
configuration stays here and is not published — see `model-configuration.md` for the
layout and tao-khai's `khai/docs/core/cv-configuration.md` for the mechanism. khai
holds a copy of it in the same layout (`khai/core/cv/config/models/siglip2/`, with its
catalog entry and recipe), which khai does not enable.

| Model ID | Metadata | Configuration |
| --- | --- | --- |
| `siglip2` | `khai_pytorch/config/models/siglip2/catalog.yaml` (not published) | `khai_pytorch/config/models/siglip2` |
| `siglip2-pas` | tao-khai `khai/core/cv/config/models/siglip2_pas/catalog.yaml` | tao-khai `khai/core/cv/config/models/siglip2_pas` |

`siglip2/default_config.py` defines typed experiment sections inherited from
`common/common_config.py` (the shared building blocks of
`khai_pytorch/config/common/`). siglip2-pas's `default_config.py` inherits khai's copy of
those sections (`khai/core/cv/config/models/siglip2/` and `common/`) and specializes
metadata-aware training and validation defaults; `tests/config/test_cv_siglip2_config.py`
keeps the two copies (sections, catalog entry and recipe) identical until siglip2 moves
to khai. Each model has an `experiment.yaml` recipe. There are no parallel legacy section
files.

Resolution applies Python defaults, then the model's YAML recipe, then caller
overrides. Base Python defaults accept ordinary paired images and captions with
`siglip_loss_mask_mode: none`. The supplied SigLIP2 YAML deliberately selects a
larger model, eight GPUs, LoRA and PAS metadata matching. Inspect the resolved
configuration before launching; selecting `siglip2` alone does not disable
metadata settings explicitly present in that recipe.

```python
from khai.core.cv.config import load_model, model_schema

config = load_model("siglip2-pas", {
    "model": {"snapshot": "/khai/data/siglip2-snapshot", "canonicalize_text": False},
    "train": {"num_epochs": 2, "loss_type": "siglip"},
})
schema = model_schema("siglip2-pas")
```

The worker composes its manifest from catalog metadata and `model_recipe(model_id)`.
Model snapshots, checkpoints and data paths remain `null` until staged by the
caller. Successful schema validation does not establish readiness to execute.

The PAS default is `loss_type: siglip` with
`siglip_loss_mask_mode: attribute_plus_accessory_match_ignore`, full fine-tuning
(`peft.enabled: false`), learning rates 1e-6 (vision) and 1e-7 (text), weight decay
1e-4 and the SigLIP2 augmentation defaults: TAO's PAS training settings. Its data settings
require aligned attribute/accessory metadata. Ignore-mask and ordinary paired
modes are also represented by the schema. PA-loss fields are unresolved
placeholders set to `null`; active PA loss is not supported.

The schema includes distributed training, precision, augmentation, optimizer,
checkpoint, trainable LoRA, regularization, evaluation, inference and export
sections. These are configuration contracts, not benchmark-qualified recipes or
claims that every worker path has been validated. Runtime integration and GPU
validation remain separate work in the op service. NAS remains outside this change.

Legacy TAO adapters require explicit rank/alpha from their training recipe:

```yaml
model:
  lora:
    vision: {rank: 64, alpha: 128}
    text: {rank: 64, alpha: 128}
```

The example values are not inferred from weights. Validation requires at least
one configured tower; the op service checks the tensors and merges the adapters. These
checkpoint-reading parameters differ from `peft.vision` and `peft.text`, which
configure newly trained adapters. Loss implementations and checkpoint/embedding
format versions remain worker responsibilities.

The registered DEFT task remains `embedding.retrieval.v1` with the
`retrieval.identities` data contract. Pair/metadata experiment data is configured
under `dataset`; it does not introduce a new shared task contract.

## Configuration migration

The experiment schema is version 2. Earlier compact worker configuration keys
are rejected; use the new names and review model-specific behavior:

| Earlier key | Experiment key |
| --- | --- |
| `model.version` | `model.variant` |
| `text.max_length`, `text.canonicalize` | `model.text_max_length`, `model.canonicalize_text` |
| `train.epochs`, `train.accumulation` | `train.num_epochs`, `train.accumulation_steps` |
| `train.batch_size` | `dataset.train.batch_size` |
| `train.vision_lr`, `train.text_lr`, `train.logit_lr` | corresponding fields under `train.optim` |
| `train.clip_norm`, `train.gradient_checkpointing` | `train.grad_clip_norm`, `train.grad_checkpointing` |
| `seed` | `train.seed` (sampling also has `dataset.seed`) |

The old `train.loss` choices are replaced by `train.loss_type` and
`train.siglip_loss_mask_mode`; set their semantics explicitly. Warmup is expressed
in optimizer steps, not a fraction. Tower freezing/LoRA settings and evaluation
behavior also require explicit review. This is not an automatic migration.

Earlier development recipes also used names matching Python built-ins. Update
these keys in both SigLIP2 and PAS configs; the old keys are rejected:

| Earlier key | Current key |
| --- | --- |
| `model.type` | `model.variant` |
| `dataset.train.type` | `dataset.train.dataset_type` |
| `export.format` | `export.export_format` |

The values and `model.snapshot` are unchanged. The shared `ExportConfig` also
uses `export_format`. The op service's recovery reader adapts these names in existing
version-2 training checkpoints before comparing configurations; the original
checkpoint file is left unchanged.

Descriptions and `automl_enabled` annotations are exposed through `model_schema`.
Tuning candidacy is per-model: `SigLIP2TrainConfig`/`SigLIP2LoRATargetConfig`
redeclare shared neutral fields as `Tunable[...]` to mark them.
They are metadata, not YAML settings or an AutoML executor. See
`model-configuration.md` for eligibility and budget semantics.

`model.variant` selects a released variant from `SIGLIP2_VARIANTS` in
`siglip2/model.py` (the same ids as the catalog `variants` list). Each record
carries the release's Hugging Face repo, patch size and native resolution;
`is_dynamic` marks NaFlex releases that accept any size. For fixed-resolution
variants the worker checks `model.image_size` against the staged snapshot.
