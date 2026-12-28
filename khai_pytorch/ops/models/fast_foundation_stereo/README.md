# Fast FoundationStereo

`fast-foundation-stereo` is a separate catalog entry for the distilled FoundationStereo network, built on the shared
[FoundationStereo runtime](../foundation_stereo/README.md). `FastFoundationStereoPack` inherits the base worker's
components and changes the network (`fast_foundation_stereo`: an EdgeNeXt-only feature encoder, a single GRU level and
configurable layer widths) and the experiment defaults. This folder contains only the entry point, documentation and
license files; dataloader, model, utilities and operation scripts live in `foundation_stereo/`.

Its selection metadata and configuration live in
[`config/models/fast_foundation_stereo/`](../../../config/models/fast_foundation_stereo/). The recipe is the
distilled network of the released `bp2` checkpoint (`max_disparity: 192`, `valid_iters: 8`, one GRU level and the
widths the checkpoint fixes); changing those fields breaks the key match.

```bash
khai-op inference --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth --data rows.jsonl --images images/ --output pred/
khai-op evaluate  --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth --data rows.jsonl --images images/ --output eval/
khai-op export    --model fast-foundation-stereo --checkpoint model_best_bp2_serialize.pth --output export/
```

## Checkpoints

The released research checkpoint is a pickled `nn.Module`. `utils/ffs_checkpoint.py` reads it without the research
sources (their classes are stubbed), renames its keys to this network's and requires an exact match under
`checkpoint_loading: strict`. A checkpoint written by this repository's training loads as a plain state dict.

## Limitations

- Training is not built: `train` fails with `not_implemented`.
- An exported graph has a fixed resolution and a dynamic batch.
