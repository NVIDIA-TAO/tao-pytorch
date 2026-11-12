# SegFormer

Semantic segmentation: assign one class to every pixel. A Mix Transformer (MiT
b0–b5) encoder produces a four-level feature pyramid; an all-MLP decoder fuses it
into class logits at 1/4 resolution, which are upsampled to the image. Ported
from TAO PyTorch's `cv/segformer` as single-device PyTorch: no TAO package,
Lightning trainer, Hydra configuration or mmseg.

## Task and data

- **Task profile:** `segmentation.semantic.v1`; **data format:** `semantic.class-mask`.
- One row per image: `file_name` and `target`, a class-id raster at the image's
  resolution (`{"path": "labels/x.png"}` relative to the dataset root, `.npy`, or an
  inline array). Optional `sample_id`/`image_id`.
- The class vocabulary and ignore value are task options:
  `task_options.class_ids` (dataset class id of output channel *i*) and
  `task_options.ignore_index` (default 255). Without `class_ids` the channels are
  `0 .. num_classes-1`. Targets holding ids outside `class_ids` and the ignore
  value are rejected rather than silently trained on.

## Layout

| Path | Contents |
| --- | --- |
| `dataloader/dataset.py` | `SegFormerDataModule`: bicubic squash-resize to `img_size` (as TAO), mean/std normalization, class id → channel mapping, TAO's training augmentation (flips, 90° rotations, random resized crop, scale-crop, blur, color jitter) |
| `models/backbones/mit.py` (shared) | MiT b0–b5 encoder (overlapping patch embedding, efficient self-attention with spatial reduction, Mix-FFN) |
| `model/segformer.py` | `SegFormer`: encoder + `TAOSegFormerHead` all-MLP decoder |
| `model/interface.py` | `build_network`, `load_network` (strict or shape-compatible), `class_ids` |
| `utils/checkpoint.py` | Key translation for TAO/mmseg/NVlabs checkpoints; Hugging Face `SegformerForSemanticSegmentation` → TAO conversion (fuses key/value into `attn.kv`) |
| `scripts/inference.py` | `SegFormerInferencer`: logits upsampled bilinearly to the original size, argmax, channel → class id; CLI |
| `scripts/evaluate.py` | `SegFormerEvaluator`: shared semantic scoring; CLI |
| `scripts/train.py` | `SegFormerTrainer`: TAO parameter groups (no decay for norms/biases/position embeddings, 10x decoder LR), AdamW/Adam/SGD, 1% linear warmup then linear decay (or step), pixel-averaged cross entropy ignoring 255; CLI |
| `scripts/analyze.py` | `SegFormerGapAnalyzer`: shared low-IoU failure analysis; CLI |
| `scripts/enhance.py` | `SegFormerDataEnhancer`: pooled MiT features (`segformer.<backbone>.mit-gap.v1`) for embedding and mining; CLI |
| `scripts/setup.py` | Downloads a Hugging Face SegFormer, writes `model.pth` (TAO keys) and the matching `config.json` |
| `pack.py` | `SegFormerPack`: names the components, seeds, builds and loads the network |
| `config/models/segformer/catalog.yaml` | Identity, operations and requirements; defaults and schema are in `config/models/segformer/` |

## Configuration

Defaults (`config/models/segformer/`) follow TAO's SegFormer experiment defaults:

| Setting | Default | Notes |
| --- | --- | --- |
| `model.backbone` | `mit_b0` | `mit_b0` … `mit_b5` |
| `model.embed_dim` | 256 | Decoder width (768 for b2–b5 releases) |
| `model.layer_norm_eps` | `null` | TAO's 1e-6; Hugging Face checkpoints were trained with 1e-5 (`setup.py` sets it) |
| `model.freeze_backbone` | `false` | |
| `num_classes` / `img_size` | 150 / 512 | Output channels; square input side |
| `mean` / `std` | 0.5 / 0.5 | TAO's default; Hugging Face releases use ImageNet statistics (`setup.py` sets them) |
| `checkpoint_loading` | `strict` | `compatible` loads matching tensors only (e.g. a new class count) and reports the rest |
| `train.epochs` / `batch_size` / `accumulation` | 10 / 4 / 1 | DEFT `epochs` overrides per experiment |
| `train.lr` / `weight_decay` / `optimizer` / `policy` | 6e-5 / 0.01 / `adamw` / `linear` | Decoder parameters train at 10x `lr` |
| `augmentation` | TAO defaults | Override any of `random_flip`, `random_rotate`, `random_color`, `with_scale_random_crop`, `with_random_blur`, `with_random_crop` |

## Usage

```bash
# A public ADE20K checkpoint converted to this pack (model.pth + config.json)
python -m khai_pytorch.ops.models.segformer.scripts.setup --repo nvidia/segformer-b0-finetuned-ade-512-512 --output .khai/models/segformer-b0-ade

M=khai_pytorch.ops.models.segformer.scripts
C=.khai/models/segformer-b0-ade
python -m $M.evaluate  --checkpoint $C/model.pth --config $C/config.json --data annotations.jsonl --images images/ --output eval/
python -m $M.train     --checkpoint $C/model.pth --config $C/config.json --data annotations.jsonl --images images/ --output train/ --epochs 2
python -m $M.inference --checkpoint $C/model.pth --config $C/config.json --data rows.jsonl        --images images/ --output pred/
```

`khai-op train|evaluate|inference|analyze|embed|mine --model segformer ...` covers every operation.

## Checkpoints

A tensor state dict (`.pth`/`.bin`, optionally under `state_dict`/`model`, or
`.safetensors`), read with `weights_only=True`. TAO, mmseg and NVlabs key styles
are translated (`module.`/`model.` prefixes, `decode_head` → `decoder`,
`linear_fuse.conv/bn`); Hugging Face exports are converted automatically.
Training writes `model.pth` with `{"state_dict", "khai_model": "segformer", "model_config"}`.

Verified against Hugging Face `transformers` on `nvidia/segformer-b0-finetuned-ade-512-512`:
the converted checkpoint loads strictly; logits match to 1.1e-5 with the release's
LayerNorm eps (1e-5); with TAO's eps (1e-6) the maximum difference is 4e-3 and
99.99% of pixels keep their class.

## Evaluation

Shared semantic scoring (`khai.op.task.segmentation.semantic`), protocol
`khai-semantic-miou.v1`: `miou` is the mean over evaluated classes of dataset IoU
(sum of intersections over sum of unions across all images, ignore pixels
excluded); `pixel_accuracy` is correct non-ignored pixels over non-ignored pixels.

## Provenance and license

Ported from NVIDIA TAO PyTorch (`nvidia_tao_pytorch/cv/segformer` and
`cv/backbone_v2/mit.py`), Apache-2.0; per-file headers record the changes. See
`LICENSE`. Pretrained weights carry their own licenses (the NVIDIA SegFormer
releases on Hugging Face use NVIDIA's SegFormer license; check it before use).

## Limitations

- Inference is single-scale on the squashed `img_size` square; there is no
  sliding-window or multi-scale test.
- Single device; no SyncBatchNorm or multi-GPU path.
- Only the MiT backbones are ported (TAO's ViT-adapter / C-RADIO variants are not).
