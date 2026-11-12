# OneFormer

Semantic segmentation with OneFormer: a Swin backbone, a multi-scale
deformable-attention pixel decoder and a task-conditioned masked transformer
decoder (150 queries, 10 layers). The task token ("the task is semantic")
selects semantic output. Ported from TAO PyTorch's `cv/oneformer` as
single-device, pure PyTorch: no TAO package, Lightning, Hydra, detectron2,
compiled deformable-attention kernel or NATTEN.

## Task and data

- **Task profile:** `segmentation.semantic.v1`; **data format:** `semantic.class-mask`.
- One row per image: `file_name` and `target`, a class-id raster at the image's resolution
  (`{"path": ...}` relative to the dataset root, `.npy`, or inline). Optional `sample_id`/`image_id`.
- `task_options.class_ids` maps output channels to dataset class ids (default `0..num_classes-1`);
  `task_options.ignore_index` is excluded from scoring and training. Raw ADE20K labels use
  `class_ids = [1..150]`, `ignore_index = 0`.
- `class_names` (one per channel) word the training-time text prompts ("a photo with a {name}").

## Layout

| Path | Contents |
| --- | --- |
| `dataloader/dataset.py` | `OneFormerDataModule`: test-protocol resize (shorter side 512, longer ≤ 2048, bilinear), ImageNet normalization, zero padding to 32; training crops with per-class binary masks, channel labels, task tokens and text prompts |
| `model/backbone/` | `D2SwinTransformer`: res2–res5 wrapper over the shared Swin Transformer (`models/backbones/swin.py`) |
| `model/pixel_decoder/` | `MSDeformAttnPixelDecoder`, `MSDeformAttn` with TAO's pure-PyTorch `grid_sample` sampling, detectron2-style `Conv2d`/`get_norm` |
| `model/transformer_decoder/` | Contrastive multi-scale masked transformer decoder, query transformer, sine position encodings, CLIP-style text encoder |
| `model/oneformer.py` | `OneFormerModel` (backbone, head, task MLP, text encoder) and `semantic_inference` |
| `model/tokenizer.py` | CLIP BPE ids for task and text inputs from a local tokenizer folder; zero or end-of-text padding |
| `model/interface.py` | `build_network`, `load_network` (strict or shape-compatible), `class_ids` |
| `utils/checkpoint.py` | Reads original OneFormer, TAO Lightning and KHAI checkpoints; refuses the Hugging Face layout |
| `utils/criterion.py`, `utils/matcher.py`, `utils/point_features.py` | Set criterion (CE, point-sampled BCE + dice, contrastive), Hungarian matcher, PointRend point sampling |
| `utils/config.py` | Attribute access over the JSON configuration (TAO's `cfg.model.*` reads) |
| `scripts/inference.py` | `OneFormerInferencer`: mask logits → padded size → crop → original size, class × mask probabilities, argmax, channel → class id; CLI |
| `scripts/evaluate.py` | `OneFormerEvaluator`: shared semantic scoring; CLI |
| `scripts/train.py` | `OneFormerTrainer`: TAO losses and parameter groups, gradient clipping and WarmupPoly schedule; CLI |
| `scripts/analyze.py` | `OneFormerGapAnalyzer`: shared low-IoU failure analysis; CLI |
| `scripts/enhance.py` | `OneFormerDataEnhancer`: pooled Swin `res5` features (`oneformer.swin-<dim>.res5-gap.v1`), mining; CLI |
| `scripts/setup.py` | Downloads a SHI Labs release, writes `model.pth`, `config.json` and the tokenizer folder |
| `pack.py` | `OneFormerPack`: components, seeding, full-float32 GPU math, tokenizer selfcheck |
| `config/models/oneformer/catalog.yaml` | Identity, operations and requirements; defaults and schema are in `config/models/oneformer/` |

## Configuration

Defaults (`config/models/oneformer/`) describe the released Swin-T ADE20K checkpoint; `scripts/setup.py`
writes the matching `config.json` for any Swin release from that checkpoint's own configuration.

| Setting | Default | Notes |
| --- | --- | --- |
| `model.backbone.swin.*` | Swin-T: 96, [2, 2, 6, 2], [3, 6, 12, 24], window 7 | Swin-L releases: 192, [2, 2, 18, 2], window 12 |
| `model.sem_seg_head.num_classes` | 150 | Output channels |
| `model.one_former.*` | 150 queries, 10 decoder layers, 2 query layers, hidden 256 | Loss weights: class 2, mask 5, dice 5, contrastive 0.5, no-object 0.1 |
| `model.text_encoder.*` | width 256, 6 layers, context 77, 16 prompt tokens | Used by the training-time contrastive loss only |
| `dataset.test_min_size` / `test_max_size` | 512 / 2048 | The release's test protocol |
| `dataset.train_crop_size`, `min_scale`, `max_scale` | 512, 0.5, 2.0 | Random shorter-side scale × crop size, then a square crop |
| `tokenizer` | (required) | Folder with `vocab.json` and `merges.txt` (`setup.py` copies the release's) |
| `task_padding` | `zero` | `zero` for original/Hugging Face weights; `eos` for TAO-trained checkpoints (TAO pads with 49407) |
| `train.lr` / `backbone_multiplier` / `weight_decay` | 1e-5 / 0.1 / 0.05 | TAO defaults; AdamW |
| `train.clip_norm` | 1.0 | Full-model gradient clipping (TAO's intended value) |
| `train.warmup_iters` / `warmup_factor` / `poly_power` | 0 / 0.001 / 0.9 | WarmupPoly per optimizer step; warmup off because DEFT runs are short |
| `train.epochs` / `batch_size` / `accumulation` | 10 / 2 / 1 | DEFT `epochs` overrides per experiment |

## Usage

```bash
python -m khai_pytorch.ops.models.oneformer.scripts.setup --repo shi-labs/oneformer_ade20k_swin_tiny --output .khai/models/oneformer-swin-t-ade

C=.khai/models/oneformer-swin-t-ade
khai-op evaluate --model oneformer --checkpoint $C/model.pth --config $C/config.json --data annotations.jsonl --images images/ --output eval/
khai-op train    --model oneformer --checkpoint $C/model.pth --config $C/config.json --data annotations.jsonl --images images/ --output train/ --epochs 2
```

## Checkpoints

- **Original OneFormer** (`{"model": ...}`, the `*.pth` in each SHI Labs Hugging Face repository) and
  **TAO** Lightning checkpoints (`model.*` keys plus `criterion.*`) share TAO's module names and load
  directly, read with `weights_only=True`. The criterion's learned `logit_scale` is kept for training.
- **KHAI** training writes `{"state_dict", "criterion", "khai_model": "oneformer", "model_config"}`.
- **Hugging Face transformers** exports use other names and are refused: use the original `.pth` from the same repository.
- Encrypted TAO checkpoints are not supported.

Verified against Hugging Face `transformers` (`OneFormerForUniversalSegmentation`) with the released Swin-T
ADE20K weights: the original checkpoint loads strictly, query class logits agree to 8e-6 and mask logits to
1.5e-4 (float32, CPU); on real ADE20K images, given the same input and post-processing, the semantic maps are
identical (100% of pixels). The Hugging Face post-processor combines classes and masks before upsampling and
does not pad; the pack follows the original OneFormer order instead (about 97.5% pixel agreement between the two).

## Evaluation

Shared semantic scoring (`khai.op.task.segmentation.semantic`), protocol `khai-semantic-miou.v1`:
dataset mIoU over evaluated classes and pixel accuracy, ignore pixels excluded.

## Provenance and license

Ported from NVIDIA TAO PyTorch (`cv/oneformer`, `cv/mask2former` pixel decoder and point sampling,
`cv/backbone_v2` Swin, `cv/deformable_detr` deformable attention), Apache-2.0; per-file headers record the
changes. See `LICENSE`. The released OneFormer weights are MIT-licensed by SHI Labs.

## Limitations

- Semantic task only: instance and panoptic post-processing, DiNAT and RADIO backbones, ONNX/TensorRT
  export and quantization are not ported.
- Deformable attention uses `grid_sample` (no fused kernel): slower than TAO's CUDA op, and its CUDA backward
  is nondeterministic.
- Training augmentation is scale, crop and flip; TAO's colour, blur, rotation and erasing augmentations and
  its COCO-panoptic input format are not ported. Single device, single process.
