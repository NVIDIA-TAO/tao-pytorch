# Training, evaluation, inference, export and tracking

How a model trains on PyTorch Lightning, and how `train`, `evaluate`, `infer` and `export` run as operation Jobs. Component hooks: [PACKS.md](PACKS.md#components-hooks); where the code lives: [components](components.md).

## Operations

Every operation is one Job: `khai-op run --job job.json --inputs DIR --outputs DIR` ([decisions](decisions.md#harness-host-and-operation-container-one-job-per-operation)). The model's own operations:

| Operation | Needs | Writes into `--outputs` | `result.json` |
|---|---|---|---|
| `train` | `training` (+ optional `validation`) | `model.pth`, `training.json`, `resume.ckpt`, `tracking/` (when enabled), the model's periodic/best weights | `checkpoint`, `tracking` |
| `evaluate` | `dataset` (annotated) | `measurements.json` | `measurements`, `metrics` (the task's shared scoring) |
| `infer` | `dataset` (no annotations needed) | `predictions.jsonl`: each row's identity and its prediction in the task's format | `predictions`, `count` |
| `export` | the checkpoint | ONNX graph(s), `export.json`, the model's sidecars | `exported`, `export_metadata` |

`manifest.json` lists every output with its sha256 and schema: `model-checkpoint` (`model.pth`), `model-training-state` (`resume.ckpt`), `model-onnx` (`*.onnx`), `model-onnx-data` (`*.onnx.data`), `experiment-tracking` (`tracking/`), `json.v1`.

The same flows run without a container: `khai-op train|evaluate|infer|export (--pack DIR | --model ID) ...` (`export` reads no data). `khai-op evaluate --outputs RUN --task ID ...` is another form: it scores the outputs an engine run kept (`khai-op run_engine`) with the same scorer, without a pack, and judges them against `--reference` by `--gate METRIC=MAX_WORSE`.

**Synthetic rows.** A DEFT `train` request may also name `generated`: the synthetic sets the plan's `generate` steps made so far (khai's `GenerateResult`s). `TrainOp` adds their rows after the selection's (or the `training` snapshot's), moves their images beside the training data's (files, not links: training refuses an image that resolves outside its images folder; an image several captioned rows share moves once), and refuses a set that repeats a sample or an image of the training data, the validation set or another set; `trained_sample_ids` lists the synthetic ids too.

**`generate`.** The model stack also serves the `generate` operation (component `generate.synthetic`, module `synthetic`). Its method `zimage_t2i_v2` (`ops/methods/synthetic/`) turns the causes a round's failure router chose into a quota plan (`pas_quota_plan.py`) and runs the `pas-sdg` skill (`skills/pas-sdg/`) with the Job's services: the image generator and the PAS verifier of the gateway's `/model sdg` profile, and the DEFT VLM for the dress and cropped-jacket checks (without it those causes are left out). Each service gets only its own key, from the Job's environment. The accepted rows come back as a `training` snapshot (`retrieval.identities`) whose sample ids, identities and images carry the round's namespace, so every round's rows can train together. The run's person detector is NVIDIA TAO PeopleNet (`ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4`, an ONNX file run on onnxruntime's CPU): the host downloads it into the site's models store for a plan that can generate and passes its path in the method's `detector` param, so the image ships no detector weights and the run does not use the Job's GPU.

### Example: a train Job

`job.json` is a `JobRequest` (`khai.core.cv.container`) whose payload is a `PackJob` (`khai.core.cv.schema.packs`). Relative paths resolve against `--inputs` (checkpoint, datasets) and `--outputs` (`output` is always `"."`):

```json
{
  "operation": "train", "payload_type": "khai.cv.op.v1",
  "plan_id": "plan_1", "project_id": "project_1", "run_id": "run_1", "step_id": "train", "stage": "planning",
  "idempotency_key": "<64 hex chars>",
  "payload": {
    "contract_version": 1, "operation": "train", "model": "siglip2-pas", "pack": "siglip2-pas",
    "checkpoint": "model.pth", "output": ".",
    "training": {"manifest": "data/annotations.jsonl", "images": "data/images"},
    "config": {
      "train": {"num_epochs": 2, "num_gpus": 1, "gpu_ids": [0], "precision": "bf16", "log_every_n_steps": 10},
      "wandb": {"enable": true, "mode": "offline", "project": "khai-siglip2", "name": "pas-ft"}
    }
  }
}
```

An `export` Job carries no data; an `infer` Job carries `dataset` instead of `training`. `tests/integration/test_lightning_operations.py` runs `train -> infer -> export` this way for the template pack and for SigLIP2/PAS. Chaining Jobs means staging the previous Job's `model.pth` as the next Job's checkpoint input (the host's job; by hand when there is no host).

## Training on PyTorch Lightning

A pack writes the same `Trainer` hooks as before (`build_optimizer`, `training_step(sample) -> loss`, `save_checkpoint`, ...). `Trainer.fit` hands them to `khai_pytorch.ops.lightning`:

- `KhaiLightningModule` wraps the trainer: automatic optimization, an accumulation group's passes averaged (including a smaller last group), gradient clipping (`clip_norm`), a non-finite loss (and, when `finite_gradients_required()`, non-finite gradients) stops training, the LR scheduler steps after every optimizer step that really happened (an fp16 overflow skips it), each pass ticks the Job's progress (which may cancel it).
- `training.fit` builds `pl.Trainer` on the device the pack loaded the model on (`cpu` / `cuda:N`) with the trainer's `precision()` (`fp32`, `fp16`, `bf16` mixed precision), accumulation, clipping and epochs; the model returns to its device after training.
- The default loader is the trainer's seeded `order(count, epoch)` in `batch_size()` samples; a trainer may return its own (`train_dataloader`, e.g. SigLIP2's caption-aware global batches).
- Epoch metrics: the epoch's sample-weighted mean loss and `on_epoch_end`'s metrics (validation) become one `training.json` record, one `ModelPack.report_epoch` line and logger metrics (`train/epoch_loss`, `val/<metric>`); `train/loss` and `train/lr` per step every `train.log_every_n_steps`.
- `model.pth` is written by rank zero only after every epoch finished: a cancelled, failed or interrupted run never publishes one.

Settings come from the experiment's `train` section (`khai.core.cv.config.common.common_config.TrainConfig`: `checkpoint_interval`, `resume_training_checkpoint_path`, `log_every_n_steps`, ...) when the pack has one; a pack configured with flat settings trains with the defaults.

### Resume (epoch boundary)

`resume.ckpt` (Lightning's checkpoint plus a versioned KHAI section: model id, configuration, epoch records, schedule, optimizer-step count, the trainer's `training_state()`) is written at the end of every `train.checkpoint_interval`-th epoch. A run resumes at the next epoch from `train.resume_training_checkpoint_path`, or, without one, from the output's own `resume.ckpt`: re-running a cancelled Job (same idempotency key, same outputs) continues where it stopped. Resuming refuses another model's state, another KHAI state version and a configuration the trainer's `check_resume` rejects. A run cancelled or failed mid-epoch restarts that epoch. The published checkpoint stays `model.pth`.

### Several GPUs

`world_size() > 1` (SigLIP2: `train.num_gpus x train.num_nodes`) launches `torchrun` ranks under the Job's process (`launch` / `rank`). The Job's process frees its model, supervises the ranks (their output goes to `distributed.log`), relays rank zero's progress into `progress.jsonl` (it stays the only writer) and keeps the Job's cancel and deadline: `Cancelled` stops the whole process group. Each rank runs Lightning DDP (`nccl` on GPUs, `gloo` on CPU) on its `train.gpu_ids` device. Multi-node needs an external rendezvous and is refused.

## Experiment tracking (Weights & Biases)

The experiment's `wandb` section (`WandBConfig`) turns tracking on:

```json
"wandb": {"enable": true, "mode": "offline", "project": "khai", "name": "run-name", "group": "", "tags": ["training", "khai"]}
```

- Off unless `enable`; only rank zero tracks. Needs the `tracking` extra (`khai.op[tracking]`); enabling it without `wandb` fails before training.
- `mode: offline` (the default) writes the run under `tracking/wandb/` in the operation output; publish the output and sync it later with `wandb sync tracking/wandb/offline-run-*`. `online` needs `WANDB_API_KEY` in the worker's environment, put there by the credential provider; never put a key in a config, a Job or a log.
- The configuration a run records has every non-empty value under a secret-looking key (`key`, `token`, `password`, `secret`, `credential`) redacted.
- `tracking/run.json` (provider, mode, project, run id, URL when online) becomes `result.json`'s `tracking`. wandb's symlinks (some point outside the output) are removed after the run, so the manifest lists the run's own files.

## Evaluation and inference

`evaluate` and `infer` use the pack's `Evaluator.predictions` (one `Inferencer.predict` per row, ticking the Job's progress); `evaluate` scores them with the task's shared scorer, `infer` writes them with the task's `serialize`. Annotations are not read by `infer`.

## Export

`export` calls `ModelPack.export(output)` -> `Exporter.export`. The base owns: the export device (`export.on_cpu`, `export.gpu_id`; a pack's `prepare("export")` may load the weights straight onto it), an eval copy of the model (float32; float16 for an FP16-quantized checkpoint), `export.onnx_file` inside the output (default `model.onnx`), `torch.onnx.export` per graph (`export.opset_version`; a dynamic batch dimension when `export.batch_size` is -1; one `<graph>.data` external-data file for a graph over the protobuf limit), `onnx.checker` on every graph, an atomic move out of a temporary directory, no overwrite (`FileExistsError`) and `export.json`.

`export.json` is tao-core's `khai.export.v1` (`khai.core.cv.schema.export.ExportMetadata`), checked before it is written: per graph its typed inputs and outputs (dtype and shape from tracing, `batch` for the dynamic axis, a role such as `image` or `embedding`), the file's sha256 and size, its external data, the preprocessing of its inputs and the embedding spaces of its outputs; the sidecar files; `source` (the checkpoint's sha256); `quantization` (from a quantized checkpoint, else null); the producer's versions; `validation.onnx_checker`. A pack's `ExportSpec` names the graph (`name`), the tensor `roles`, the `preprocess` steps and the `embeddings`; the base fills in everything traced or hashed.

A quantized checkpoint (`ops/methods/quantize/`, `ops/quantization.py`) is loaded by `ModelPack.load` on the pack's `build_architecture`, so `evaluate` scores the quantized model and `export` writes its quantizers as QuantizeLinear / DequantizeLinear nodes (INT8 or FP8). ONNX Runtime matches the fake-quantized model only with graph optimizations off (`ORT_DISABLE_ALL`): its optimized CPU kernels run real INT8 arithmetic and differ. The layers without quantizers are cast to FP16 in the graph (unless the checkpoint was quantized with FP32 as its `precision`; the graph is then traced with opset 19 or later, the first with FP16 Q/DQ nodes); `evaluate` still runs them in FP32. The graph's inputs and outputs stay FP32.

## Quantize

`quantize.ptq` takes a checkpoint (above) or an export, and gives back the same kind of thing. For an export (`QuantizeRequest.exported`; `ops/methods/quantize/graphs.py`) the model's pack is not needed: the ONNX graphs are changed, keep their file names, inputs and outputs, and get a new `export.json` that names the export they were made from.

Its params give every layer a precision: `precision` for the model, `layers` for exceptions by name. The last entry that matches a layer wins.

| Wanted | Params |
|---|---|
| FP16 | `{"precision": "fp16"}` (the default) |
| INT8 (or FP8), the rest in FP16 | `{"precision": "int8"}` |
| Some layers in INT8 (or FP8), the rest in FP16 | `{"precision": "fp16", "layers": [{"match": ["/cost_agg/post16_to_8/*"], "precision": "int8"}]}` |
| INT8 but for the sensitive layers | `{"precision": "int8", "layers": [{"match": ["/head/*"], "precision": "fp16"}]}` |
| One of those layers in FP32 | another entry: `{"match": ["/head/out/Conv"], "precision": "fp32"}` |

- **Which layers.** `match` takes `fnmatch` patterns of ONNX node names (module names for a checkpoint); one that matches nothing fails the Job. An `int8` or `fp8` entry quantizes the convolutions, `Gemm` and `MatMul` among its matches; as `precision`, ModelOpt chooses. It leaves out convolutions with few channels (fewer than 16 for FP8) and, in FP8, transposed ones: a node given by its full name then fails the Job, one a pattern matches is logged.
- **INT8 or FP8.** A model has one of the two. FP8 needs a GPU that has it (Hopper, Blackwell, Thor; not A100). FP8 is calibrated with `max`.
- **Calibration samples.** `samples` are the graph's input tensors as `.npy` files, already resized and normalized: what `run_engine` takes. Use data the accuracy is not measured on. Calibration runs on `config.device` (`cuda` by default) and fails rather than fall back to the CPU. FP16 and FP32 take none.
- **What it did.** The result's `nodes` lists every quantized node with the largest absolute value of its activations and its weight's channel axis; check them before building an engine.
- **An export quantized already.** `precision: fp16` casts the layers of an INT8 or FP8 export that are still in FP32.
- **Limits.** For an export, `algorithm` is `max` or `entropy`, weights always have a scale per channel, and a graph with TensorRT plugin nodes cannot be calibrated: quantize it before the plugins are put in (FP16 takes one). A plugin that does not support FP16 needs its nodes in `fp32`. A checkpoint with INT8 or FP8 layers has one precision for all the others: quantize its export for FP16 and FP32 together.

As a command, in the image of the `model` stack:

```bash
khai-op quantize --exported export/ --output fp16/
khai-op quantize --exported export/ --samples samples/ --output int8/ \
    --param 'layers=[{"match": ["/cost_agg/post16_to_8/*"], "precision": "int8"}]'      # samples/<sample>/<input>.npy
khai-op quantize --checkpoint model.pth --model siglip2-pas --calibration calibration/ --param precision=int8 --output int8/
```

The first two write `export.json` and the graphs, which `khai-op compile --exported int8/` takes; the last writes `model.quantized.pth`. Each writes and prints `quantize.json`.

## Edit graphs

`edit_graph.python` (`GraphEditRequest`; `ops/methods/edit_graph/`) runs a Python script on the ONNX graphs of an export and gives back the export with the changed graphs and a new `export.json`. It is how a TensorRT plugin's node gets into a graph, and any other rewrite (padding, another activation, a resize in front).

```python
# rewrite.py: `rewrite` gets the loaded onnx.ModelProto; return a model, or change it in place
from onnx import helper

def rewrite(model, name="FastRelu"):
    [relu] = [node for node in model.graph.node if node.op_type == "Relu"]      # fails when the block is not there
    model.graph.node.remove(relu)
    model.graph.node.append(helper.make_node(name, relu.input, relu.output, "fast_relu", domain="trt.plugins"))
```

```bash
khai-op edit_graph --exported fp16/ --script rewrite.py --argument name=FastRelu --output edited/
khai-op compile --exported edited/ --plugins plugin/libplugins.so --output engine/
```

- **Order.** `export`, then `quantize`, then `edit_graph`: ONNX Runtime cannot calibrate a graph with plugin nodes. A script that runs on an FP16 graph meets its casts.
- **What the script need not do.** Sort the nodes, remove the ones left without use and their weights, or declare the plugins' operator set. The op also checks the graph with `onnx.checker`; a script that changes nothing fails.
- **Inputs and outputs** stay the same (names, types, shapes) unless `new_interface` (`--new-interface`) is set; `export.json` then gets the new ones, with the image size of its preprocessing.
- **Finding a block.** Assert what the script expects before it changes anything, and find blocks by what they are connected to: names differ between exporters (KHAI's start with `/model/`).
- **Checking the numbers.** With `samples` (`--samples`, the files `quantize` takes) every graph runs before and after, and the result has the largest and mean difference of each output; on the CPU, or `config.device`. A graph with plugin nodes cannot run there: compare the engines' outputs (`run_engine`).
- **What it did.** `graphs` has the number of nodes and operators before and after and the `plugin_nodes`, whose libraries `compile` needs; `edits` in `export.json` names every script by digest, with its arguments and the export it changed. What the script printed is `edit.log`.
- **The script's process** has the container's Python packages, none of the Job's environment variables (no credentials) and `timeout_s` (600) for each graph. It is not a sandbox: the container bounds what it can do.

A pack implements `specs(model, target)`; `sidecars(model, directory, target)` adds deployment files (SigLIP2: `model_processor/`, `model_config.json`). TensorRT engines stay with `_deploy/methods/compile` (and SigLIP2's standalone `gen_trt_engine`).

## Dependencies

| Extra | Brings | Needed for |
|---|---|---|
| `mgd`, `vision` | torch, `pytorch-lightning` 2.6 | training (every pack) |
| `tracking` | `wandb` | `wandb.enable` |
| `export` | `onnx`, `onnxruntime` | `export`, `edit_graph` |
| `quantize` | `nvidia-modelopt` | `quantize.ptq` with INT8 or FP8 layers, loading their checkpoints. For an export also `export`, and `onnxruntime-gpu` to calibrate on the GPU |

The GPU image installs `models` (all of them). Imports stay lazy: `khai_pytorch.ops.lightning` modules import Lightning only when a pack trains.

## Coming from TAO

| TAO (`nvidia_tao_pytorch`) | KHAI |
|---|---|
| `TAOLightningModule` + per-network `pl_*_model.py` | `KhaiLightningModule` wrapping the pack's `Trainer` hooks (no per-model LightningModule) |
| `initialize_train_experiment`, `results_dir` | `training.fit`; the Job's `--outputs` |
| `*_latest.pth` resume | `resume.ckpt`, epoch boundary, validated before use |
| `TAOStatusLogger` / `status.json` | `progress.jsonl`, `result.json`, `manifest.json` (with cancel and deadline) |
| `utils/mlops/wandb.py` | `_model/lightning/loggers.py` (offline by default, redacted config, no login in code) |
| `scripts/export.py` per network | `Exporter` base + the pack's `specs` |
| `gen_trt_engine` | `_deploy/methods/compile` |

## Limitations

- `evaluate` / `infer` predict one row at a time, on one device; a batched (`Trainer.predict`) path is future work.
- Every built-in model declares `infer`. Only SigLIP2/PAS and the template declare `export`; other packs refuse export Jobs until their catalog entry declares it and the pack implements `Exporter.specs`.
- Resume is epoch-boundary only; mid-epoch state is not kept.
- wandb also writes its own debug log under the user's cache directory (`~/.cache/wandb`), outside the output.
- GPU tests (`-m gpu`) cover the toy trainer in fp32/fp16/bf16 and SigLIP2 on two NCCL ranks in bf16; multi-node and TensorRT execution are not qualified.
