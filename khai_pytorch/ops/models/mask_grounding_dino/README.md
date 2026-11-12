# Mask Grounding DINO

Referring-expression segmentation: given an image and a sentence such as "the
white truck on the far left", predict the mask of the object(s) it refers to, or
decide that nothing in the image matches. Swin-T image backbone, BERT text
encoder, Grounding DINO transformer, dynamic mask head and a ReLA no-target
head. Single-device PyTorch: no TAO package, Lightning trainer, external model
checkout or compiled attention extension.

## Task and data

- **Task profile:** `segmentation.referring.v1`; **data format:** `mgd.referring`.
- Each dataset role is a folder with `annotations.jsonl` and `images/`. One row is
  one expression: `image_id`, `file_name`, optional `width`/`height`, and
  `grounding` with integer `expression_id`/`sent_id`, the `expression`, and
  `regions` (COCO RLE `mask` at original resolution). An empty `regions` list
  means the expression has no target.
- For DEFT, proxy and mining rows also carry `embedding` and `embedding_space`.

## Layout

| Path | Contents |
| --- | --- |
| `dataloader/dataset.py` | `MgdDataModule`: image loading, longer-side resize to `image_size`, ImageNet normalization, padding to a multiple of 32 with a padding-mask channel, RLE decoding into training targets; `ReferringDataset` |
| `model/build.py` | `MaskGDINOModel`: builds the full network from `config["model"]` |
| `model/interface.py` | KHAI entry points: strict checkpoint loading, one forward step, output post-processor |
| `model/backbone/` | Masked feature-pyramid wrapper over the shared Swin (`models/backbones/swin.py`), sine position encodings |
| `model/transformer/` | Deformable encoder/decoder, multi-scale deformable attention (`grid_sample`), image-text fusion |
| `model/text/` | BERT wrapper, tokenizer, contrastive text-region classifier |
| `model/loss/` | Hungarian matcher and set criterion (labels, boxes, masks, ReLA) |
| `model/` (other) | Grounding DINO / Mask Grounding DINO heads, ReLA, denoising queries, mask head, post-processing |
| `utils/` | Box geometry, tensor helpers, text-token positive maps |
| `scripts/inference.py` | `MgdInferencer`: forward pass and post-processing thresholds into mask + no-target decision; CLI |
| `scripts/evaluate.py` | `MgdEvaluator`: shared scoring plus target-presence / no-target accuracy diagnostics; CLI |
| `scripts/train.py` | `MgdTrainer`: Hungarian matching + set criterion with TAO loss weights, AdamW (10x smaller backbone LR), clipping 0.1; CLI |
| `scripts/analyze.py` | `MgdGapAnalyzer`: shared referring failures plus an expression-length slice; CLI |
| `scripts/enhance.py` | `MgdDataEnhancer`: text embeddings from the model's BERT + `feat_map` (mean-pooled), mining, pseudo labels for committed masks; CLI |
| `scripts/setup.py` | Downloads BERT assets, writes the host binding, prints the selfcheck |
| `pack.py` | `MaskGroundingDinoPack`: names the component subclasses above and builds the model |
| `config/models/mask_grounding_dino/catalog.yaml` | Identity, operations and requirements; defaults and schema are in `config/models/mask_grounding_dino/` |

## Configuration

Defaults are in `config/models/mask_grounding_dino/` and match the TAO training configuration of the
`model_epoch_029_step_20642` checkpoint family:

| Setting | Default | Notes |
| --- | --- | --- |
| `model.num_queries` | 900 | Must match the checkpoint (`tgt_embed` shape) |
| `model.log_scale` | `null` | `"auto"` divides text-image logits by 16 and suppresses every prediction for this checkpoint |
| `model.backbone` | `swin_tiny_224_1k` | Swin-T, 256-dim, 6 encoder / 6 decoder layers |
| `model.text_encoder_type` | (required) | Local BERT folder written by `scripts/setup.py` |
| `image_size` | 800 | Longer side after resize |
| `score_threshold` / `mask_threshold` / `ioi_threshold` | 0.3 / 0.5 / 0.5 | Post-processing |
| `train_env.KHAI_DEFT_EPOCHS` | `"5"` | Overridden per experiment by DEFT `epochs` |
| `train_env.KHAI_DEFT_BATCH_SIZE` | `"8"` | Effective batch via gradient accumulation |
| `train_env.KHAI_DEFT_LEARNING_RATE` / `..._BACKBONE_...` | `"0.00008"` / `"0.000008"` | AdamW |

## Usage

```bash
# Worker environment and binding
pip install -e './khai.op[mgd]'
python -m khai_pytorch.ops.models.mask_grounding_dino.scripts.setup --download-text --write-bindings

# Standalone (the same flows and scoring KHAI uses); --config takes a binding config JSON
M=khai_pytorch.ops.models.mask_grounding_dino.scripts
python -m $M.evaluate  --checkpoint model.pth --data annotations.jsonl --images images/ --output eval/ --config config.json
python -m $M.train     --checkpoint model.pth --data annotations.jsonl --images images/ --output train/ --config config.json --epochs 2
python -m $M.inference --checkpoint model.pth --data rows.jsonl        --images images/ --output pred/ --config config.json
```

`khai-op train|evaluate|inference|analyze|embed|mine|pseudo_label --model mask-grounding-dino ...` covers every
operation, e.g. failure analysis and mining in the model's text-embedding space (`mask-grounding-dino.text.v1`):

```bash
khai-op analyze --model mask-grounding-dino --checkpoint model.pth --data proxy.jsonl --images proxy/images --output analyze/ --config config.json
khai-op mine    --model mask-grounding-dino --checkpoint model.pth --data proxy.jsonl --images proxy/images \
                --pool pool.jsonl --pool-images mining/images --top-k 5 --max-samples 100 --output mine/ --config config.json
```

## Checkpoints

A complete, unencrypted PyTorch state dict is required, loaded strictly with
`weights_only=True`. Checkpoints from the former Lightning wrapper may carry one
extra `model.` prefix, which is removed when every key has it. Full Lightning
training checkpoints (optimizer, RNG state) are rejected by the safe loader;
export the `state_dict` to a weights-only file first. Training writes
`model.pth` with `{"state_dict", "khai_model": "mask-grounding-dino", "model_config"}`.

## Evaluation

Scoring is shared by every referring-segmentation pack
(`khai.op.task.referring_segmentation`), protocol `khai-mgd-expression-iou.v1`:
per-expression intersection/union of the predicted mask union with the annotated
mask union, explicit no-target decisions (correct when both sides are empty), and
`mean_expression_iou` as their mean. It is not the aggregate percent cIoU of
other evaluators.

## Provenance and license

The Swin backbone, grounded transformer, dynamic mask head and ReLA components
were adapted from the supplied NVIDIA model implementation (snapshot based on
commit `472b9164b1c3cd21821a433abb8919bd0c7ca71b`, including local MGD changes).
Per-file copyright headers are retained; see `LICENSE` and `NOTICE` here and the
repository `THIRD_PARTY.md`. This is a maintained standalone port, not a claim
that KHAI invented the architecture.

## Limitations

- Deformable attention uses standard `grid_sample`: no custom CUDA kernel, so
  throughput differs from the fused original and CUDA backward is nondeterministic.
- Training uses one image per step with accumulation; there is no multi-GPU path.
- Accuracy depends on the checkpoint and data; the numbers above are configuration
  facts, not quality claims.
