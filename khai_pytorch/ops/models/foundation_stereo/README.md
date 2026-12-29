# FoundationStereo stereo depth

FoundationStereo predicts per-pixel disparity from a rectified left/right image pair. A ViT (Depth Anything V2) and
EdgeNeXt feature encoder feed a group-wise correlation and concatenation cost volume, a hourglass aggregator
produces an initial disparity, and a selective GRU refines it at 1/4 resolution. `fast-foundation-stereo` is the
distilled variant with its own catalog entry (see [fast_foundation_stereo](../fast_foundation_stereo/README.md));
it shares this implementation. Adapted from NVIDIA TAO PyTorch `cv/depth_net`.

## Task and data

- **Task profile:** `depth.stereo.v1`; **data format:** `stereo.disparity`.
- A row has `file_name` (the left image), `right_file_name`, and for scoring `target` (ground-truth disparity in
  pixels, inline or `{"path": ...}` to a `.npy`/image raster) with an optional binary `valid_mask`.
- The prediction is `{"disparity": float array (H, W)}` in pixels of the left image. The shared scorer in
  `khai/op/tasks/depth/stereo/evaluation.py` computes `epe`, `d1`, `bad_1px`, `bad_2px` and `bad_3px` over the valid
  pixels.

## Layout

| Path | Contents |
| --- | --- |
| `dataloader/` | `FoundationStereoDataModule`: reads the pair as RGB and normalizes it with `mean`/`std` |
| `model/` | `foundation_stereo/` and `fast_foundation_stereo/` networks, `loss.py`; backbones are shared (`models/backbones/depth_anything_v2/`, `models/backbones/edgenext.py`) |
| `utils/` | experiment validation and network construction, checkpoint readers, the released-FFS checkpoint remap |
| `scripts/inference.py` | `Inferencer`: pads the pair to multiples of 32, refines, crops back; CLI |
| `scripts/evaluate.py` | `Evaluator`: shared stereo scoring; CLI |
| `scripts/analyze.py` | gap analysis through the shared flow (the task's analyzer); CLI |
| `scripts/export.py` | `Exporter`: one fixed-resolution ONNX graph with a dynamic batch; CLI |
| `pack.py` | `FoundationStereoPack`: names the components and builds the network |

## Configuration

Defaults, validation and the recipe live in [`config/models/foundation_stereo/`](../../../config/models/foundation_stereo/).

| Setting | Default | Notes |
| --- | --- | --- |
| `model.encoder` | `vitl` | ViT size of the Depth Anything V2 encoder (`vits`, `vitb`, `vitl`) |
| `model.max_disparity` | 416 | cost-volume range in pixels; fixed by the released checkpoint |
| `model.valid_iters` | 22 | GRU iterations for inference; `inference.iters` overrides |
| `model.mixed_precision` | false | autocast in the feature and update blocks; needs `device: cuda` |
| `mean`, `std` | ImageNet | input normalization |
| `checkpoint_loading` | `strict` | `compatible` loads the shape-matching subset |
| `export.input_height`, `export.input_width` | 480, 736 | multiples of 32 |
| `export.batch_size` | -1 | dynamic batch; `export.image_input: uint8` normalizes inside the graph |

## Usage

```bash
khai-op selfcheck --pack khai_pytorch/ops/models/foundation_stereo --config config.json
khai-op inference --model foundation-stereo --checkpoint model.pth --data rows.jsonl --images images/ --output pred/
khai-op evaluate  --model foundation-stereo --checkpoint model.pth --data rows.jsonl --images images/ --output eval/
khai-op export    --model foundation-stereo --checkpoint model.pth --output export/
```

## Checkpoints

`checkpoint_loading: strict` reads a state dict (also under `state_dict`/`model`, with a Lightning `model.` or DDP
`module.` prefix) whose keys match the network exactly, as the TAO `depth_net` training writes it. The public
FoundationStereo release is not in this layout (its InstanceNorm layers carry affine parameters and running
statistics, and some convolutions are stored transposed) and needs conversion first.

## Evaluation

Scored by the shared task scorer `depth.stereo.v1` (EPE, D1, bad-1px, bad-2px, bad-3px over the valid pixels).

## Provenance and license

Adapted from NVIDIA TAO PyTorch (Apache-2.0); see `NOTICE` and `LICENSE`. Model weights remain subject to their own
licenses.

## Limitations

- Training is not built: `train` fails with `not_implemented`.
- The public FoundationStereo checkpoint needs a conversion step that this pack does not provide.
- `dynamic_hw` export from TAO is not carried over: the graph has a fixed resolution and a dynamic batch.
- ViT positional embeddings fix the resolution of an exported FoundationStereo graph.
