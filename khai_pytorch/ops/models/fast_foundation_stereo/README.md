# Fast FoundationStereo

`fast-foundation-stereo` is a separate catalog entry for the distilled FoundationStereo network, built on the shared
[FoundationStereo runtime](../foundation_stereo/README.md). `FastFoundationStereoPack` inherits the base worker's
components and changes the network (`fast_foundation_stereo`: an EdgeNeXt-only feature encoder, a single GRU level and
configurable layer widths) and the experiment defaults. This folder contains only the entry point, documentation and
license files; dataloader, model, utilities and operation scripts live in `foundation_stereo/`.

Its selection metadata and configuration live in
[`config/models/fast_foundation_stereo/`](../../../config/models/fast_foundation_stereo/). The recipe is the
distilled network of the released `bp2` checkpoint (`max_disparity: 192`, `valid_iters: 8`, one GRU level and the
widths the checkpoint fixes); changing the levels or widths breaks the key match. `valid_iters`, the number of GRU
updates, has no weights of its own: fewer updates make a faster engine from the same checkpoint.

```bash
khai-op inference --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth --data rows.jsonl --images images/ --output pred/
khai-op evaluate  --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth --data rows.jsonl --images images/ --output eval/
khai-op export    --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth --output export/
```

## Checkpoints

The released research checkpoint is a pickled `nn.Module`. `utils/ffs_checkpoint.py` reads it without the research
sources (their classes are stubbed), renames its keys to this network's and requires an exact match under
`checkpoint_loading: strict`. A checkpoint written by this repository's training loads as a plain state dict.

## A fast engine on a Jetson

The steps below take the `bp2` checkpoint at 480x640 to 32.3 ms on a Jetson AGX Thor. The commands run in two images:
`export`, `quantize` and `edit_graph` in the PyTorch one, the others in the deploy one, on the Jetson.

```bash
# config.json: {"model": {"valid_iters": 5},
#               "export": {"batch_size": 1, "input_height": 480, "input_width": 640, "opset_version": 17}}
khai-op export --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth \
  --config config.json --output export/

# INT8 for four layers of the cost aggregation, FP16 for the others; calibrated on 114 Middlebury 2014 pairs
khai-op quantize --exported export/ --samples calibration/ --param precision=fp16 --param calibration_samples=128 \
  --param layers='[{"precision": "int8", "match": ["/model/cost_agg/post16_to_8/out.0/conv/Conv",
    "/model/cost_agg/post16_to_8/out.2/conv1/conv1.0/Conv", "/model/cost_agg/post16_to_8/out.2/conv2/conv2.0/Conv",
    "/model/cost_agg/conv1_up/conv/ConvTranspose"]}]' --output int8/

khai-op edit_graph --exported int8/ --script plugins.py --output plugins/          # both scripts: see below
khai-op edit_graph --exported plugins/ --script pad_volume.py --output edited/

khai-op build_plugin --sources ffs_gwc_plugin.cu ffs_upsample_add_plugin.cu --output plugin/
khai-op compile --exported edited/ --plugins plugin/libplugins.so --param optimization_level=5 --output engine/
khai-op measure --compiled engine/ --output measure/
khai-op run_engine --compiled engine/ --samples scenes/ --output run/

# score the disparities as `evaluate` scores a checkpoint, and judge them against a reference: another run, or the
# checkpoint's evaluation. The gate is any metric of the task; without --gate it is bad_2px=0.002 (0.2 points)
khai-op evaluate --outputs run/ --task depth.stereo.v1 --data rows.jsonl --images images/ --reference eval/ \
  --gate bad_2px=0.002 --gate epe=0.01 --output score/
```

The scripts and the plugin sources are not part of this repository; `edit_graph` takes any script with a `rewrite`
function ([Edit graphs](../../../docs/training.md#edit-graphs)). These two do the following:

- `plugins.py` puts two TensorRT plugin nodes in: one computes the group-wise correlation volume from the two
  `proj_cmb` inputs, in place of the nodes that write it per disparity (48 disparities, 8 groups, normalized); the
  other does the trilinear `Resize` and `Add` at the end of `cost_agg/post8_to_4/upsample`.
- `pad_volume.py` widens the 28-channel volume between `corr_feature_att.1` and `cost_agg/post8_to_4/out.0` to 32
  channels with zero weights and biases, and cuts it back afterwards. TensorRT otherwise copies it to repack it.

Find the nodes by what they are connected to or by name, not by their order, which `quantize` changes.

Measured with the GPU at 1575 MHz and TensorRT 10.16 (`tensorrt:26.03-py3`), both scripts applied; the accuracy is on
14 Middlebury 2021 scenes, as the mean of the scenes (`evaluate` weighs every pixel alike: 0.3965 px and 2.15 % for the
engine with four layers in INT8):

| Engine | Latency | EPE | Pixels over 2 px |
|---|---|---|---|
| 8 updates, FP16 | 38.9 ms | 0.4024 px | 2.14 % |
| 5 updates, FP16 | 33.6 ms | 0.3972 px | 2.16 % |
| 5 updates, four layers in INT8 | 32.3 ms | 0.3999 px | 2.17 % |
| The same, `--param build_mode=strongly_typed` | 32.7 ms | 0.3999 px | 2.17 % |

## Differences from the upstream export

- Node names start with `/model/`, and the correlation volume is written per disparity (`ScatterND`), so scripts written
  for the upstream graph need changes. The outputs of the volumes are the same.
- The positional embedding of `cost_agg.post8_to_4` is FP32; the released checkpoint stores it rounded to FP16. The
  disparities differ by about 0.001 px on average for it.

## Limitations

- Training is not built: `train` fails with `not_implemented`.
- An exported graph has a fixed resolution and a dynamic batch.
