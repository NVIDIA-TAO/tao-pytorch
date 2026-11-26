# SigLIP2/PAS

`siglip2-pas` is a separate catalog entry with PAS defaults, built on the shared
[SigLIP2 runtime](../siglip2/README.md). `SigLIP2PasPack` inherits the base worker's
components directly. This folder contains only the catalog entry point,
documentation, and license files. Preprocessing, model/loss code, checkpoint
utilities, and operation scripts live in `siglip2/`. Base SigLIP2 does not import
this package.

siglip2-pas is khai's built-in model: its selection metadata, inherited defaults,
schemas and YAML recipe live in tao-khai's `khai/core/cv/config/models/siglip2_pas/`
(`catalog.yaml`, `default_config.py`, `experiment.yaml`).
Use `--model siglip2-pas` with `khai-op` or the shared experiment CLI:

```bash
python -m khai_pytorch.ops.models.siglip2.scripts.experiment train   --model siglip2-pas --config experiment.yaml --checkpoint model.safetensors --output training/
```

The former `siglip2_pas.dataloader`, `.model`, `.utils`, and `.scripts` aliases
have been removed. Import shared implementations directly:

| Implementation | Module |
| --- | --- |
| Preprocessing | `khai_pytorch.ops.models.siglip2.dataloader.dataset` |
| Dual encoder | `khai_pytorch.ops.models.siglip2.model.dual_encoder` |
| Contrastive/PAS losses | `khai_pytorch.ops.models.siglip2.model.loss` |
| Checkpoint loading | `khai_pytorch.ops.models.siglip2.utils.dual_checkpoint` |
| LoRA merging | `khai_pytorch.ops.models.siglip2.utils.lora` |
| Training component | `khai_pytorch.ops.models.siglip2.scripts.train.SigLIP2Trainer` |

Replace PAS-specific module commands with `khai-op <operation> --model siglip2-pas`,
keeping the remaining arguments. For standalone experiments, use the shared
experiment command above. The registered model ID and its configuration are unchanged.

The base guide describes staging, DEFT integration, training, recovery, export and
validation limits. PAS changes the configuration and metadata interpretation;
it does not add host-side orchestration or NAS behavior.

## Paired metadata and losses

Training pairs `file_name` with `caption`. Attribute-aware modes also require
same-width integer `image_attr_values` and `text_attr_values`:

```json
{"file_name": "person.png", "caption": "red shirt", "image_attr_values": [2, 5], "text_attr_values": [2, -1]}
```

Normalize IDs against the same vocabulary before staging. Negative text attributes
are wildcards; negative image attributes do not match a specified query value.
The worker does not infer an ontology. Accessory-aware modes additionally require
`image_accessory_ids` and `text_accessory_ids`: positive vocabulary IDs with zero
reserved for padding. A query's required accessories must be a subset of the
image's accessories; an empty query list matches every image. Paired metadata
must describe a compatible image/caption pair.

`train.siglip_loss_mask_mode` selects the behavior:

| Mode | Compatible off-diagonal pairs |
| --- | --- |
| `none` | Remain negatives (ordinary SigLIP) |
| `attribute_match_ignore` | Excluded using scalar attributes |
| `attribute_plus_accessory_match_ignore` | Excluded using attributes and accessory subsets |
| `attribute_match_positive` | Promoted to weighted positives using attributes |
| `attribute_plus_accessory_match_positive` | Promoted using attributes and accessories |

Diagonal pairs remain positive. Logits are
`exp(logit_scale) * (image @ text.T) + logit_bias` for normalized embeddings.
Weighted negative-log-sigmoid terms are summed and divided by the image count.
`compatible_positive_normalization: per_query` distributes the configured weight
across promoted positives for each text query; `per_pair` applies it to every
promoted pair. As in TAO's masked SigLIP loss, a positive mode promotes only the
compatible pairs of a text query with evidence (a known attribute or, with
accessories, a required accessory); a query without any matches every image, so
its compatible pairs are excluded instead. `siglip_loss_dist_impl` selects
gathered or rank-local negatives. CLIP cross-entropy requires mask mode `none`,
and a positive mode requires `triplet_loss_weight: 0` (triplet loss treats
compatible pairs as negatives). Triplet loss and teacher regularization are
separately configured additions.

Standalone experiment evaluation supports `paired_caption`, `scalar_attributes`
and `scalar_plus_accessories` ground truth. Its outputs retain the
`val/pas/overall_mAP` and `R@1/5/10` metric names used by checkpoint selection.
The registered DEFT task remains identity retrieval; these standalone PAS metrics
do not establish a new host task or a qualified public benchmark.

## Legacy TAO checkpoint

The supplied `siglip_v2_v2.0.pth` uses fixed-resolution SO400m-256 and contains TAO
LoRA adapters. Its original recipe specifies rank 64 and alpha 128 in both towers.
Alpha cannot be inferred from tensor shapes. Configure the matching staged
snapshot and explicit merge settings:

```yaml
model:
  variant: siglip2-so400m-patch16-256
  snapshot: /staged/siglip2-so400m-patch16-256
  image_size: 256
  text_max_length: 64
  canonicalize_text: false
  lora:
    vision: {rank: 64, alpha: 128}
    text: {rank: 64, alpha: 128}
```

The loader merges `W + (alpha / rank) * (B @ A)` without modifying the source
checkpoint. It checks adapter coverage, shapes and finite values; unknown or
partial adapter layouts fail. Recognized outer TAO logit calibration overrides
stale inner values. Merge settings under `model.lora` are separate from new
training adapters under `peft`.

KHAI can fine-tune converted weights and resume its own versioned recovery files.
TAO optimizer/Lightning recovery state is not a KHAI recovery checkpoint.
Checkpoint conversion and synthetic numerical parity tests are compatibility
checks, not evidence of pretrained PAS quality. GPU, multi-node and production
benchmark qualification remain required.

See `NOTICE` and `LICENSE` for the TAO source attribution and licensing.
