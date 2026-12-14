# FoundationPose v1 RGB-D training and inference

This pack fine-tunes the released FoundationPose heads and estimates object poses from calibrated RGB-D images, instance masks and CAD meshes. Both operations accept the same paired checkpoint. Training uses annotated poses. Inference reads sensor inputs and CAD metadata.

Follow the [FoundationPose fine-tuning skill](../../../skills/khai-foundationpose-finetune/SKILL.md) for a runnable public-data job, validation, checkpoint resume and a comparison with the author’s training recipe.

## Run a training job

From the repository root, install the worker with `python -m pip install -e './khai_pytorch[ops]'`. Make the matching KHAI core and data-services packages available to pip first. The [worker setup](../../../README.md) describes building their wheels from the companion checkouts. Use a CUDA-compatible PyTorch build for GPU training. The worker uses nvdiffrast when installed. It also provides a software renderer for small CPU checks or when the CUDA renderer is unavailable.

Set `FP_WEIGHTS` to the original v1 weights directory and `BOP_ROOT` to **one dataset** containing `models/` and `train_pbr/`. A training scene needs calibrated RGB, aligned depth, mesh geometry, and object-to-camera annotations. `--images` takes the dataset root, including its models. Use the training partition for fine-tuning, and reserve whole scenes or objects for validation and testing.

```bash
export KHAI_STACK=model
MOD=khai_pytorch.ops.models.foundationpose
PACK=$(python -c 'from pathlib import Path; import khai_pytorch.ops.models.foundationpose as fp; print(Path(fp.__file__).resolve().parent)')
mkdir -p fp-work
khai-op selfcheck --pack "$PACK"

python -m "$MOD.scripts.weights" pack \
  --refiner "$FP_WEIGHTS/2023-10-28-18-33-37/model_best.pth" \
  --scorer  "$FP_WEIGHTS/2024-01-11-20-02-45/model_best.pth" \
  --output fp-work/v1.pth

python -m "$MOD.dataloader.manifest" --root "$BOP_ROOT" \
  --split train_pbr --output fp-work/train.jsonl

khai-op train --pack "$PACK" --checkpoint fp-work/v1.pth \
  --images "$BOP_ROOT" --data fp-work/train.jsonl --output fp-work/joint --epochs 5
```

For a small trial, pass `--scene 0` (or another existing scene ID) to the manifest generator. For a GPU job, check that selfcheck reports `ready: true`, `training_device: cuda`, and `rasterizer: nvdiffrast`. A result of `software` means triangle visibility runs on the CPU. For an intentional CPU run, pass the same JSON config containing `{"device":"cpu"}` to selfcheck and train.

The default is joint training on CUDA with one object per optimizer step. To train a single head, pass `--config config.json`, for example:

```json
{"dataset": {"split": "train_pbr"}, "train": {"stage": "refiner", "batch_size": 2}}
```

Choose `refiner`, `scorer`, or `joint`. The other head stays in the output pair during independent training. Set `dataset.models_dir` for datasets with a separate CAD directory. Each epoch visits all manifest rows. To validate, supply the optional KHAI training Job's `validation: {"manifest": "...", "images": "..."}` with held-out rows. Set `dataset.validation_split` when the validation split has a different directory name. Validation uses fixed perturbations and reports the eligible scorer-pair count.

### Submit through a KHAI model worker

The same trainer accepts a native `khai-op run` JobRequest. Stage the complete BOP directory under `inputs/bop/`, the weight pair as `inputs/v1.pth`, and two disjoint manifests as `inputs/train.jsonl` and `inputs/val.jsonl`. The following example assumes both manifests address scenes under `bop/train_pbr/`. Run it in the worker environment with `PACK` set as above.

```bash
cat > job.json <<EOF
{
  "operation": "train", "payload_type": "khai.cv.op.v1",
  "plan_id": "fp-finetune", "project_id": "fp", "run_id": "public-bop",
  "step_id": "joint", "stage": "run", "idempotency_key": "public-bop-joint-1",
  "payload": {
    "contract_version": 1, "operation": "train", "model": "foundationpose",
    "pack": "$PACK", "checkpoint": "v1.pth", "output": ".", "epochs": 5,
    "training": {"manifest": "train.jsonl", "images": "bop"},
    "validation": {"manifest": "val.jsonl", "images": "bop"},
    "config": {"device": "cuda", "train": {"stage": "joint"}}
  }
}
EOF
khai-op run --job job.json --inputs inputs --outputs outputs
```

Read `outputs/result.json` for status and `outputs/training.json` for epoch metrics. The worker records the output files and hashes in `outputs/manifest.json`. Use a new idempotency key when changing a completed request. The pinned host catalog lacks a 6D pose task and BOP snapshot format. Use the explicit pack path and mount the complete BOP input for either operation. Selfcheck may list missing evaluation, analysis and enhancement scripts under `layout_issues`. These operations are outside the pack’s `train` and `infer` contract. Check `ready` and `blockers` for runtime availability.

### Use the public FoundationPose training release

If you have the prepared GSO/Objaverse indexes, observation and mesh shards, and original scene ZIPs, export selected clean views once with the offline helper below. Run it in the preparation environment with the `foundationposev2` release readers, NumPy, SciPy and Pillow. Its output is a self-contained BOP dataset.

```bash
python -m "$MOD.scripts.prepare_release" --reader-project "$FP_PREPARATION_REPO" \
  --root "$FP_TRAINING_ROOT" --dataset gso --split train --views 100 \
  --output fp-work/gso
khai-op train --pack "$PACK" --checkpoint fp-work/v1.pth \
  --images fp-work/gso --data fp-work/gso/annotations.jsonl --output fp-work/gso-run
```

The exporter preserves the preparation index's train/validation membership and bakes each instance scale into its mesh. Select `objaverse_path_tracing` to export Objaverse, or `--split val` for held-out views. For a separate validation export, point the validation Job input to that exported root and set `dataset.validation_split` to `val`.

### Checkpoints

KHAI writes `model.pth` (both heads), `resume.ckpt` (training state), and `training.json` (epoch metrics). Repeat the training command with the same output directory and a larger total epoch count to continue at an epoch boundary. For a new worker Job with a fresh output directory, copy the preceding `resume.ckpt` into that directory before launching, retain the original paired input checkpoint and data, and set the new total epoch count. This restores weights, Adam state and epoch records. To start a different stage, use the preceding `model.pth` as the checkpoint and an empty output directory.

```bash
python -m "$MOD.scripts.weights" unpack \
  --checkpoint fp-work/joint/model.pth --output fp-work/native
```

Use `native/refiner.pth` and `native/scorer.pth` with their respective released v1 YAML files. Both conversion directions check parameter names and shapes strictly.

## Run inference

Set up the worker, `PACK` and paired `fp-work/v1.pth` as above. Use a BOP root containing the CADs under `models/` and calibrated RGB-D scenes under the selected split. Each JSONL row identifies the object and image. Supply an aligned single-channel instance mask such as a saved SAM mask. Asset paths are relative to the BOP root. The input requires neither pose labels nor `scene_gt.json`.

```bash
echo '{"scene_id":2,"im_id":69,"obj_id":1,"mask_file":"test/000002/masks/000069.png"}' > fp-work/frames.jsonl
echo '{"dataset":{"split":"test"}}' > fp-work/infer.json
khai-op infer --pack "$PACK" --checkpoint fp-work/v1.pth \
  --images "$BOP_ROOT" --data fp-work/frames.jsonl --config fp-work/infer.json \
  --output fp-work/poses
```

Use your actual scene, image, model ID and mask path. For public BOP oracle-mask tests, `gt_id` can select the standard `mask_visib/<image>_<instance>.png`. BOP mesh coordinates and camera depth scales are converted to metres at load time. The native worker Job also accepts `operation: "infer"` with a `dataset` input containing `manifest` and `images`.

### How the fixes select a pose

| Step | Behavior |
|---|---|
| Register | Initialize translation from the instance mask and measured depth, refine the v1 orientation hypotheses, and rank them with the scorer. The learned heads consume filtered depth. |
| Fit and re-rank | Group similar candidates and test their CAD surfaces against the **raw** measured depth. A point-to-plane correction must improve the fit and preserve silhouette agreement. Another candidate wins only with sufficient evidence. |
| Handle symmetry | Exact symmetry can give several equivalent transforms. Report a canonical representative on first registration and one near the previous pose during tracking. A CAD symmetry card can also identify physically different, similar-looking sides. Changing sides requires evidence from distinguishing pixels or appearance. |
| Report support | Registration reports depth agreement, usable depth coverage, and visible silhouette overlap. When fewer than four usable filtered depth pixels are available inside the mask, the result carries `status: "insufficient_depth"` and `accept: false`. |

`predictions.jsonl` contains one record per input row. `pose` is a 4×4 transform from the **original CAD frame into the OpenCV camera frame**, with translation in metres. `pose_v1` is the learned estimate before the corrections on that call. `accept` is a support flag, and `diagnostics` explains the decision. For a baseline over a whole sequence, run it separately with `inference.policy: "v1"`. On a fixed-policy track, the learned head starts the next frame from the previously selected pose.

### Tracking and configuration

Set `"inference":{"mode":"track"}` in the JSON config. Registration uses five refiner iterations by default and tracking uses three, matching the source replays. Supply the same explicit `track_id` for one physical instance, keep each scene together, and send frames in increasing image order for each track. Supply a mask on the first frame. Later frames may omit it. A row with `"recover":true` and a current mask requests a fresh registration. The running track is retained when the fresh pose fails the recovery comparison.

The default symmetry setting, `bop`, reads declared transforms from `models_info.json`. Objects with no declarations use the identity. Other choices are `none`, `auto` (learn exact symmetries from the observed candidates and CAD), and `cad` (examine geometry and appearance before inference). A row can supply a precomputed `card_file` relative to the dataset root. Use a declared axial symmetry when a tessellated CAD must represent a continuous surface of revolution. Stage switches and thresholds are available under `inference.fix_options`, for example `{"enable_icp":false}`.

Tracking checks depth periodically. Read `evidence_checked` and `needs_reregistration` alongside `accept` to distinguish a newly verified measurement from a track continuing between checks. The plain v1 policy returns `accept: null`. An inaccurate depth map can still yield an incorrect pose, especially when the distinguishing feature is visible primarily in RGB.

For repeated independent registrations of a **static** part observed by a fixed camera, the optional Python helper `inference.vote_static(poses, symmetry, pts, diameter, tolerance)` finds a consensus. It aligns symmetric representatives before averaging. Use points in the original CAD frame and lengths in metres.

## Training recipe and provenance

| Setting | Pack behavior |
|---|---|
| Inputs | Each candidate has two 160 × 160 RGB+XYZ crops, one rendered from the centered CAD mesh and one from the observation. Training reproduces OpenCV’s RGB and depth sampling with NumPy, maps the depth crop back to the camera grid, backprojects it and samples XYZ into the crop. The crop ratios are 1.2 for the refiner and 1.1 for the scorer. Camera XYZ is centered on the candidate and divided by the mesh radius. |
| Refiner | Perturb a labeled pose by up to 20° and ±2/2/5 cm in camera translation. If a translation draw places the center at or behind the 1 mm near plane, the sampler keeps the labeled translation. The author loss is component-wise translation MSE in radius units plus 0.1 times MSE on the raw normalized axis-angle vector. The pose decoder applies tanh when constructing a refined rotation. |
| Scorer | Score five candidates in one forward pass. Rank by corresponding-vertex ADD. Apply a hinge margin of 0.1 when one candidate has strictly smaller ADD and is within 10° of the annotated rotation. Exact ties contribute zero pairs. Independent scorer training samples a close candidate and wider negatives. |
| Joint | Refine five initial perturbations, re-render at the **updated** poses, then score them. Optimize the sum of refiner and ranking losses. Gradients from scorer inputs can reach the refiner. The discrete crop, visible triangle selection, and ranking labels are held fixed in backpropagation. |
| Optimizer | Adam, constant learning rates of `1e-6` (refiner) and `2e-6` (scorer). Each active head updates its BatchNorm parameters and running statistics. Inactive heads and validation use evaluation mode. |

The networks and the refiner objective follow the supplied NVIDIA code under `learning/models/` and `learning/training/loss.py`. The archived standalone scorer trainer is an older two-pose, scalar-depth implementation. For the released five-pose RGB-D scorer and coupled joint stage, this pack implements the paper’s ranking rule and uses the fine-tuning rates above. It implements the model-based CAD path. Ordinary ADD supervision uses the authored orientation. The BOP loader converts mesh and pose translations from mm to m and applies each frame's depth scale. The training path builds new pairs from raw frames, without needing the author's private pre-rendered pair shards.

See the [upstream FoundationPose release](https://github.com/NVlabs/FoundationPose) and the [upstream license](LICENSE).
