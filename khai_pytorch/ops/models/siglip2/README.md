# SigLIP2 image/text operations

SigLIP2 provides normalized image and text embeddings, paired-caption fine-tuning,
and the standard KHAI DEFT components. `siglip2-pas` uses this same implementation
with its own metadata-aware configuration. Base SigLIP2 never imports the PAS pack.

`scripts.mining.SigLIP2MiningEncoder` provides batched image/text embeddings to the local
[hybrid mining strategies](../../../../docs/mining.md), using the shared checkpoint
loader, configuration and worker inference components. `scripts.enhance` dispatches native mining to KNN or hybrid from the resolved job.
Prompt config comes from core; retrieval-only hybrid mining skips prompt scoring.

## Structure and configuration

| Location | Responsibility |
| --- | --- |
| `pack.py` | Assemble DEFT components and load staged assets |
| `scripts/mining.py` | Batched mining adapter using this pack and its validated configuration |
| `dataloader/` | Image/text preprocessing, paired inputs, augmentation and batch sampling |
| `model/` | Shared backbone, dual encoder, contrastive objectives and distributed feature gathering |
| `scripts/` | DEFT operations and the standalone experiment CLI |
| `utils/` | Checkpoint conversion, LoRA, runtime checks, training recovery and process supervision |

Selection metadata lives in this repo's `config/models/*/catalog.yaml`. Python
defaults, field descriptions, validation schemas and YAML recipes live in
[`config/models/siglip2/`](../../../config/models/siglip2/)
(not published; siglip2-pas's live in tao-khai's `khai/core/cv/config/models/siglip2_pas/`),
inheriting `config/common/common_config.py`. The worker
consumes resolved dictionaries; it defines no competing settings classes or
release list. The worker loader applies schema defaults inside supplied dataset
entries as well as merging the model recipe.

The current SigLIP2 YAML is the supplied SO400m-256 experiment: it enables PAS
positives, LoRA and eight training devices. Selecting `siglip2` does not erase
those explicitly configured settings. For ordinary paired-caption training,
override them, for example:

```yaml
device: cuda
model:
  variant: siglip2-base-patch16-224
  snapshot: /staged/siglip2-base-patch16-224
  image_size: 224
  text_max_length: 64
train:
  num_gpus: 1
  gpu_ids: [0]
  num_epochs: 2
  precision: fp32
  siglip_loss_mask_mode: none
  checkpointer:
    enable_topk: false
    replace_periodic: false
dataset:
  train:
    datasets:
      - image_dir: /staged/train/images
        caption_dir: /staged/train/captions
    include_attribute_metadata: false
  val:
    datasets: []
    metadata_match_eval: false
evaluate:
  pas_ground_truth_mode: paired_caption
peft:
  enabled: false
```

Copy the complete experiment YAML for a production run and set its paths,
resource limits and scientific settings explicitly. Null paths are templates;
operations that need them fail until staged assets are supplied. The schema-2
experiment uses `model.variant`, `model.text_max_length`, `train.loss_type`,
`train.siglip_loss_mask_mode` and `train.optim`; the older `model.version`, `text`
and flat training configuration must be migrated.

For earlier development recipes, rename `model.type` to `model.variant`,
`dataset.train.type` to `dataset.train.dataset_type`, and `export.format` to
`export.export_format`. Values and `model.snapshot` are unchanged. These names
apply to both SigLIP2 and PAS; old keys are rejected in input configs.

## Assets and commands

Install the `vision` extra for model execution. It includes SentencePiece, which
the PAS catalog requires. The shared image's `models` extra includes `vision`.
Staging is explicit:

```bash
python -m khai_pytorch.ops.models.siglip2.scripts.setup   --version siglip2-base-patch16-224 --output /staged/siglip2-base-patch16-224
```

Setup prints the checkpoint and matching model overrides, including fixed image
size. Release ids, Hugging Face repos and native resolutions come from core's
`SIGLIP2_VARIANTS`; the worker checks `model.image_size` against the staged
snapshot for fixed-resolution releases. All other operations use local assets only. A snapshot must contain the
architecture, image processor and tokenizer files, and the checkpoint must contain
both towers. Fixed-resolution and NaFlex architectures are supported for PyTorch
inference/training; NaFlex retains the snapshot's patch masks and spatial shapes.

Use the standard operation CLI for DEFT-compatible jobs:

```bash
khai-op selfcheck --model siglip2-pas --config config.json
khai-op embed --model siglip2-pas --checkpoint model.safetensors   --data inputs.jsonl --images images/ --output embeddings/ --config config.json
```

`khai-op train`, `evaluate`, `analyze` and `mine` retain the shared component,
resolved-value and artifact contracts. Training receives only the supplied job
rows. Image-retrieval evaluation still uses `embedding.retrieval.v1` and
`retrieval.identities`: `sample_id`, `file_name`, `identity`, and optional
`role` (`query`, `gallery`, or `both`). Training additionally needs `caption`
and any metadata required by its configured loss. Image-only identity training
from the earlier SigLIP2 pack is replaced by paired image/text training.
A `role: query` row with a `caption` is embedded from its caption (a text query).

For complete YAML experiments, use the shared standalone entry point:

```bash
python -m khai_pytorch.ops.models.siglip2.scripts.experiment train   --model siglip2-pas --config experiment.yaml --checkpoint model.safetensors --output training/
python -m khai_pytorch.ops.models.siglip2.scripts.experiment evaluate   --model siglip2-pas --config experiment.yaml --checkpoint training/model.pth --output evaluation/
python -m khai_pytorch.ops.models.siglip2.scripts.experiment inference   --model siglip2-pas --config experiment.yaml --checkpoint training/model.pth --output predictions/
```

`siglip2-pas` (the default) is khai's built-in model. `--model siglip2` selects the base SigLIP2
defaults through the same entry point, but only where its configuration is declared (this
repository's tests): base siglip2 is not a khai model until its configuration moves to khai.
Standalone commands write local artifacts; they do not introduce new host-side
DEFT task or model-gear contracts.

Configured datasets read an explicit image list or discover images under
`image_dir`. Paired data uses matching caption files or aligned JSON/JSONL
records in `train_pairs_file` / `attribute_pairs_file`. Metadata and image-list
order must agree. Inference needs images only; optional `inference.text_file`
contains independent query lines and may have a different length from the gallery.
It returns image embeddings and, when queries are supplied, text embeddings and
cosine similarities. Standalone evaluation uses paired captions and computes mAP
and R@1/5/10 using paired-image or configured PAS relevance. External evaluation
text files are rejected because their ground-truth mapping is undefined.

## Training and checkpoints

Training runs on the shared PyTorch Lightning trainer (`khai_pytorch.ops.lightning`;
see [training](../../../../docs/training.md)). `SigLIP2Trainer` supplies AdamW with
separate tower/logit learning rates, warmup and cosine/linear/constant schedules,
the contrastive and teacher losses, caption-aware global batches, per-pass seeding,
retrieval validation and periodic/top-K weights; the core supplies accumulation,
clipping, FP32 / CUDA FP16 (loss scaling; a skipped step does not advance the
schedule) / BF16 mixed precision, DDP, resume and tracking. Towers may be frozen,
fully trained, or adapted with LoRA. Frozen towers remain in evaluation mode after
validation. Optional teacher regularization preserves initial embeddings and similarities.

DDP uses differentiable gathered negatives or rank-local losses, with explicit
handling of uneven rank batches. `train.num_gpus > 1` launches supervised
`torchrun` ranks under the operation (`khai_pytorch.ops.lightning.launch`); rank zero
relays its progress and the operation keeps its cancel. Multi-node execution
requires an external rendezvous. Accumulation averages microbatch objectives; it
does not combine their negative pools. A very small final distributed batch is
merged into the preceding batch to avoid duplicated training pairs. Weights &
Biases tracking (`wandb.enable`, `offline` by default) requires the `tracking`
extra; only rank zero tracks.

Training produces:

- `model.pth`: complete native weights, with trained LoRA adapters merged; checkpoint format 1.
- `resume.ckpt`: the core trainer's epoch-boundary training state (model, optimizer, schedule, loss scaler, epoch records, best checkpoints).
- `training.json`: per-epoch losses and validation metrics; configured periodic and top-K model checkpoints.
- `tracking/`: the W&B run when tracking is enabled (`tracking/run.json` names it).

Training resumes at an epoch boundary from `train.resume_training_checkpoint_path`
or, without one, from the output's own `resume.ckpt` (a re-run of a cancelled Job).
Keep the original initial checkpoint and scientific configuration: model, PEFT,
data, regularization and training settings must match, except output, checkpoint
policy, `num_epochs` and `log_every_n_steps`. Portable model weights start a new
fine-tuning run; they are not recovery files. Pre-Lightning `resume.pth` (recovery
format 2) files are refused. Cancellation and failures propagate without
publishing `model.pth`.

Full native safetensors or safe PyTorch state dictionaries and recognized TAO
exports load strictly. Unknown formats, incomplete logit pairs and shape mismatches
fail. Loading uses `weights_only=True`; there is no unsafe pickle fallback.
Legacy TAO LoRA weights require explicit `model.lora` rank/alpha values; active
training adapters are configured separately under `peft`. See the
[PAS guide](../siglip2_pas/README.md) for metadata and legacy checkpoint details.

Both modalities use the `siglip2.<variant>.image_text.v2` embedding space, with
checkpoint identity included in artifact provenance. Rebuild old embedding
artifacts before combining them with this space.

## Export and limits

```bash
khai-op export --model siglip2-pas --checkpoint training/model.pth --output export/ --config config.json   # the export flow
python -m khai_pytorch.ops.models.siglip2.scripts.experiment export   --config experiment.yaml --checkpoint training/model.pth --output export/
python -m khai_pytorch.ops.models.siglip2.scripts.experiment gen_trt_engine --config experiment.yaml
```

Export is an operation (`khai-op run` with operation `export`) through the shared
`Exporter`; `SigLIP2Exporter` names the graphs and sidecars. ONNX export requires
the optional `onnx` package (`export` extra). It writes `model.onnx` (or
`model_vision.onnx` and `model_text.onnx`), `model_processor/`, `model_config.json`
and `export.json` (`khai.export.v1`). Configure fixed image dimensions, the image input
(`export.image_input`: `float32` normalized pixels, or `uint8` resized pixels normalized in the graph),
combined or separate encoders, and static or dynamic batch size. CPU export is
selected before loading weights. Graphs include normalized features; combined
export also returns learned calibration. Processor assets and effective config
are retained beside the checked graphs. TensorRT generation requires an installed
TensorRT 10 `trtexec`, an ONNX file and explicit `gen_trt_engine.trt_engine` output;
it does not install tools. Failed builds remove partial engine output.

Not implemented: WebDataset, FSDP, NaFlex ONNX export, TensorRT inference, and
multi-device standalone evaluation/inference. PA-loss fields remain null until a
reference implementation is supplied; enabling that loss is rejected. New PAS
benchmark task registration and NAS remain separate follow-up work.

CPU tests cover real tiny fixed/NaFlex architectures, DEFT flows, checkpoint/LoRA
parity, cancellation/recovery, two-process Gloo training and gradient references,
ONNX Runtime output parity, and train/export/infer as `khai-op run` Jobs with
offline W&B. A `gpu` test trains two NCCL ranks in BF16 with rank-zero tracking.
These checks do not establish pretrained task quality, TensorRT execution or
multi-node qualification.

## Provenance

The implementation adapts NVIDIA TAO PyTorch's SigLIP2 and multimodal CLIP
components using Hugging Face architectures and Google model assets. See
`NOTICE` and `LICENSE` for attribution and Apache-2.0 terms.
