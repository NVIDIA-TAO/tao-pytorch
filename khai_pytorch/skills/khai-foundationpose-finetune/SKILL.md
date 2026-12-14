---
name: khai-foundationpose-finetune
description: Fine-tune the released FoundationPose v1 RGB-D refiner and scorer with the KHAI model worker. Use for preparing public BOP or synthetic CAD data, packing the NVIDIA weights, running or resuming training, validating the resulting pair, and checking fidelity to the author's recipe.
---

# Fine-tune FoundationPose v1

Use this workflow to adapt **both released RGB-D heads** on labeled, calibrated RGB-D observations and CAD meshes. The default job fine-tunes them jointly for five epochs. For a request requiring exact author parity, first read [Author recipe and evidence](references/author-recipe.md). The available author sources establish the networks and refiner loss. The released five-pose scorer training loop and joint fine-tuning configuration are missing from that archive.

## 1. Stage weights and data

Use a worker with the KHAI FoundationPose dependencies installed. See the [model pack README](../../ops/models/foundationpose/README.md) for the companion KHAI packages and the public GSO/Objaverse exporter. Use public or synthetic data for verification. The shell examples use Bash and `jq`.

Install the model worker from the repository root after making the matching KHAI core and data-services packages available.

```bash
python -m pip install -e './khai_pytorch[ops]'
```

The worker uses NumPy and PyTorch to reproduce the archived OpenCV 4.9 and Kornia 0.7.2 crop. Record the source worker versions when resuming a checkpoint. Earlier workers using Kornia 0.9.2 sampled depth on a different grid, so their training trajectory can change on resume.

Set `FP_WEIGHTS` to the directory containing the two released weight folders, and `WORK` to a new absolute work directory. Stage one BOP dataset under `$WORK/inputs/bop/`. It needs `models/models_info.json`, triangular `obj_XXXXXX.ply` models and calibrated scenes under `train_pbr/` with RGB, aligned depth, `scene_camera.json` and `scene_gt.json`. Mesh vertices, model diameters and object-to-camera translations use millimetres. Each camera record's `depth_scale` converts a stored depth value to millimetres.

```bash
export KHAI_STACK=model
MOD=khai_pytorch.ops.models.foundationpose
PACK=$(python -c 'from pathlib import Path; import khai_pytorch.ops.models.foundationpose as fp; print(Path(fp.__file__).resolve().parent)')
SKILL=$(python -c 'from pathlib import Path; import khai_pytorch; print(Path(khai_pytorch.__file__).resolve().parent / "skills/khai-foundationpose-finetune")')
INPUTS="${WORK:?set WORK}/inputs"
mkdir -p "$INPUTS"
python -m "$MOD.scripts.weights" pack \
  --refiner "${FP_WEIGHTS:?set FP_WEIGHTS}/2023-10-28-18-33-37/model_best.pth" \
  --scorer "$FP_WEIGHTS/2024-01-11-20-02-45/model_best.pth" \
  --output "$INPUTS/v1.pth"
```

Choose train and validation scenes from **different original scenes**. Multiple cameras or crops of one source scene belong together, even if an exporter assigns different scene IDs. For the first check, set `TRAIN_SCENE` and `VAL_SCENE` to two such numeric BOP IDs. Repeat `--scene` to include additional scenes when scaling up.

```bash
python -m "$MOD.dataloader.manifest" --root "$INPUTS/bop" --split train_pbr \
  --scene "${TRAIN_SCENE:?set TRAIN_SCENE}" --output "$INPUTS/train.jsonl"
python -m "$MOD.dataloader.manifest" --root "$INPUTS/bop" --split train_pbr \
  --scene "${VAL_SCENE:?set VAL_SCENE}" --output "$INPUTS/val.jsonl"
```

For separate train and validation exports, stage both complete datasets under `inputs/`, use the corresponding manifests, and set the job's `training.images`, `validation.images`, `config.dataset.split` and `config.dataset.validation_split` to their respective roots and split names.

## 2. Run a native training job

Start with a small one-epoch smoke run. Set `DEVICE=cuda` on a GPU worker or `DEVICE=cpu` for a small software-rendered check. For the full fine-tune, use `EPOCHS=5`, the full training manifest and a fresh `RUN_ID`. Each new run below starts from the staged release weights. Keep each job and its outputs together.

```bash
RUN="$WORK/${RUN_ID:?set a fresh RUN_ID}"
mkdir -p "$RUN"
jq --arg pack "$PACK" --arg run "$RUN_ID" --arg device "${DEVICE:-cuda}" \
   --argjson epochs "${EPOCHS:-1}" \
   '.run_id = $run | .idempotency_key = ($run + "-joint") |
    .payload.pack = $pack | .payload.epochs = $epochs |
    .payload.config.device = $device' \
   "$SKILL/assets/joint-job.json" > "$RUN/job.json"
jq '.payload.config' "$RUN/job.json" > "$RUN/config.json"
khai-op selfcheck --pack "$PACK" --config "$RUN/config.json" --output "$RUN/readiness.json"
jq -e '.ready' "$RUN/readiness.json" &&
  khai-op run --job "$RUN/job.json" --inputs "$INPUTS" --outputs "$RUN/outputs"
```

For GPU training check the selfcheck facts for `training_device: cuda` and `rasterizer: nvdiffrast`. A software renderer is useful for a small compatibility test. The job uses five refined pose candidates per object, Adam, and one object per batch. Both heads receive updates. To train an individual head, set `payload.config.train.stage` to `refiner` or `scorer` in a new request and use a distinct run and idempotency key.

## 3. Verify, resume and evaluate

- Check `outputs/result.json` for success and `outputs/training.json` for completed epochs and finite training loss. Read the held-out `refiner_loss`, `scorer_loss` and `ranking_pairs` together. When there are zero eligible pairs, the worker omits the scorer and combined validation losses. Use additional held-out observations to assess ranking.
- `outputs/model.pth` contains both heads at the last completed epoch. To resume the **same stage**, prepare a new run directory and idempotency key, copy the prior `outputs/resume.ckpt` into the new `outputs/` before launching, and raise `payload.epochs` to the desired **total**. Retain the initial checkpoint, manifests, data, seed, batch size and learning rates. For a stage change, stage the previous `model.pth` as the input pair and start with an empty output directory.
- An older `resume.ckpt` retains its original observation crops and frozen BatchNorm statistics. To apply the updated recipe to previously trained weights, use the older `model.pth` as the input checkpoint and start a fresh run. This starts a new optimizer.
- Compare the released pair and the fine-tuned pair on the same held-out public frames, with identical masks, depth, initialization and iterations. Set `inference.policy` to `v1` for both. Report a pose metric such as BOP recall alongside the validation losses. A passing smoke test establishes that the job runs. A held-out comparison measures whether fine-tuning helped.
- If the native v1 runtime needs separate files, run `python -m "$MOD.scripts.weights" unpack --checkpoint "$RUN/outputs/model.pth" --output "$RUN/native"` and use `refiner.pth` and `scorer.pth` with their respective released YAMLs.
