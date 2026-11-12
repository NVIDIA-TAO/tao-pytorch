# DINOv3

Meta's DINOv3 self-supervised ViT (timm implementation) as an image encoder:
the embedding is the CLS token after the final norm, as TAO's `DinoV3Wrapper`
returns. KHAI uses it as an evaluated retrieval model, fine-tunes it for
retrieval in DEFT (`train`), and uses it as an **embedder** for DEFT's neighbour
selection. Ported from TAO PyTorch's
`cv/backbone_v2/dino_v3.py`, with TAO's checkpoint remapping
(`ssl/dinov3/utils/checkpoint_remap.py`) vendored without its unused timm → TAO direction.

## Task and data

- **Task profile:** `embedding.retrieval.v1`; **data format:** `retrieval.identities`.
- One row per image: `sample_id`, `file_name`, `identity` and optional `role`
  (`query`, `gallery`, `both`).
- Roles in the manifest: `model` and `embedder`.

## Layout

| Path | Contents |
| --- | --- |
| `dataloader/dataset.py` | `DINOv3DataModule`: the release's evaluation transform (shorter side → `image_size` bicubic, center crop, ImageNet normalization) |
| `model/encoder.py` | `build_encoder`: the shared DINOv3 backbone (`models/backbones/dino_v3.py`: `VARIANTS`, `DINOv3Encoder`, CLS token) with this pack's weights |
| `utils/checkpoint.py` | Reads timm or Hugging Face weights; TAO's timm-layout validation (raw SSL checkpoints refused) |
| `utils/checkpoint_remap.py` | TAO's converter: Hugging Face → TAO → timm, SwiGLU split for H+/7B, SSL export (`convert_ssl_to_timm`) |
| `scripts/inference.py` | `DINOv3Inferencer`: one image → `{"embedding"}`; CLI |
| `scripts/evaluate.py` | `DINOv3Evaluator`: shared retrieval scoring; CLI |
| `scripts/analyze.py` | `DINOv3GapAnalyzer`: shared retrieval failures; CLI |
| `scripts/enhance.py` | `DINOv3DataEnhancer`: embeddings in `dinov3.<arch>.<image_size>.cls.v1`, mining; CLI |
| `scripts/train.py` | `DINOv3Trainer`: the task's supervised contrastive fine-tuning (`tasks/embedding/retrieval/training.py`) of the last ViT blocks and the final norm; CLI |
| `scripts/setup.py` | Downloads weights (timm by default) and prints the checkpoint and configuration |
| `pack.py` | `DINOv3Pack`: device, dtype, encoder |
| `config/models/dinov3/catalog.yaml` | Identity, operations and requirements; defaults and schema are in `config/models/dinov3/` |

## Configuration

| Setting | Default | Notes |
| --- | --- | --- |
| `model.arch` | `vit_b` | `vit_s`, `vit_s_plus`, `vit_b`, `vit_l`, `vit_h_plus`, `vit_7b` (TAO's names) |
| `image_size` | 256 | The timm release's input size; any multiple of 16 (RoPE positions) |
| `dtype` | `float32` | `bfloat16` for H+/7B |
| `train` | see `config/models/dinov3/train.py` | Fine-tuning: `epochs`, `batch_size` (images; two views each), `lr`, `weight_decay`, `warmup_fraction`, `temperature`, `trainable_blocks`, `images_per_identity`, `augmentation` |

## Usage

```bash
# timm's copy of the release (DINOv3 License, not gated on Hugging Face)
python -m khai_pytorch.ops.models.dinov3.scripts.setup --arch vit_b --output .khai/models/dinov3-vitb16
# Or Meta's transformers export: accept the license on its model page, run `hf auth login` yourself, then
python -m khai_pytorch.ops.models.dinov3.scripts.setup --arch vit_b --source huggingface --output .khai/models/dinov3-vitb16-hf

khai-op evaluate --model dinov3 --checkpoint .khai/models/dinov3-vitb16/model.safetensors --data rows.jsonl --images images/ --output eval/
khai-op mine     --model dinov3 --checkpoint .khai/models/dinov3-vitb16/model.safetensors --data proxy.jsonl --images proxy/images \
                 --pool pool.jsonl --pool-images mining/images --top-k 5 --output mine/
```

## Checkpoints

- **timm layout** (`timm/vit_*_patch16_dinov3.lvd1689m`, or a backbone exported
  by TAO): loaded strictly after TAO's validation.
- **Hugging Face `DINOv3ViTModel`** (`facebook/dinov3-*`): converted on load —
  q/k/v fused into `qkv` (the release's q/v biases are zero; a nonzero one is
  refused, since timm's attention has none), layer scales and register tokens
  renamed, SwiGLU projections split for H+/7B.
- **Raw TAO SSL checkpoints** (teacher/student branches, `mask_token`): refused, as
  TAO refuses them. Export first with
  `checkpoint_remap.convert_ssl_to_timm(src, dst, source="teacher", timm_model_name=...)`.

Verified: on ADE20K images the pack's preprocessing and embeddings equal timm's
pretrained `vit_base_patch16_dinov3.lvd1689m` with its own transform exactly
(maximum difference 0, dimension 768); a Hugging Face-layout ViT-B converted on
load matches `DINOv3ViTModel.pooler_output` to 4e-6.

## Evaluation

Shared retrieval scoring (`khai.op.task.embedding.retrieval`), protocol
`khai-retrieval-cosine-map.v1`: `retrieval_map`, `recall_at_1`, `recall_at_5`.

## Provenance and license

Wrapper and checkpoint remapping from NVIDIA TAO PyTorch, Apache-2.0 (see
`LICENSE`); the architecture is timm's. DINOv3 weights are Meta's, under the
DINOv3 License (shipped as `LICENSE.md` with the weights): review it before use.

## Limitations

- Fine-tuning is image-to-image retrieval (supervised contrastive on identity
  labels, two augmented views per image); TAO's self-supervised distillation
  (`ssl/dinov3`) is not ported. Only the last `train.trainable_blocks` blocks and
  the final norm train, in the weights' dtype (`float32` by default; no mixed
  precision yet).
- One image per forward pass; the 7B variant needs a large GPU and `bfloat16`.
