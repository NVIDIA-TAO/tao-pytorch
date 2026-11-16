# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared model experiment defaults, following TAO's common configuration sections.

Model packages inherit these classes and add their own fields. Paths may be unset
in a template; the operation must check required assets before execution. These
classes describe configuration only and do not initialize GPUs or integrations.
``automl`` is opt-in JSON Schema metadata carrying a tuning candidate's search
domain (``fields.Tunable``); it does not start a search. Unmarked fields are not
candidates.
"""

from typing import Any, Literal

from pydantic import Field

from khai_pytorch.config.common.choices import (
    CheckpointLoading,
    CheckpointMode,
    Device,
    ExportFormat,
    ImageChannels,
    IntervalUnit,
    ModelDtype,
    TrtDataType,
)
from khai_pytorch.config.common.fields import (
    Epochs,
    ImageSide,
    LearningRate,
    RGBMean,
    RGBStd,
    Seed,
    TrainBatchSize,
    TrtMaxBatchSize,
    WeightDecay,
)
from khai.core.cv.schema.common import Count, Document, Positive
from khai.core.cv.schema.export import ImageInput

BatchSize = Literal[-1] | Positive


class WandBConfig(Document):
    """Optional experiment tracking; disabled until explicitly enabled."""

    enable: bool = Field(default=False, description="Enable Weights & Biases experiment tracking.")
    mode: Literal["offline", "online"] = Field(
        default="offline",
        description="offline writes the run under the operation output's tracking/ directory (sync it later "
        "with `wandb sync`); online also needs WANDB_API_KEY in the worker environment, never in the config.",
    )
    project: str = Field(default="KHAI", description="Tracking project name.")
    entity: str | None = Field(
        default="", description="Tracking user or team; empty uses the account default."
    )
    group: str | None = Field(default="", description="Group related tracking runs.")
    tags: list[str] = Field(
        default_factory=lambda: ["training", "khai"], description="Labels for the tracking run."
    )
    reinit: bool = Field(default=False, description="Allow reinitializing tracking in the same process.")
    sync_tensorboard: bool = Field(
        default=False, description="Upload TensorBoard metrics to the tracking run."
    )
    save_code: bool = Field(default=False, description="Save source code with the tracking run.")
    name: str = Field(default="KHAI training experiment", description="Display name of the tracking run.")
    run_id: str = Field(default="", description="Tracking run identifier; empty creates a new identifier.")


class CuDNNConfig(Document):
    """Reproducibility and kernel-selection settings."""

    benchmark: bool = Field(default=False, description="Benchmark cuDNN kernels to select faster algorithms.")
    deterministic: bool = Field(default=True, description="Request deterministic cuDNN algorithms.")


class CheckpointerConfig(Document):
    """Periodic and optional metric-ranked checkpoint settings."""

    enable_topk: bool = Field(default=False, description="Keep checkpoints ranked by a validation metric.")
    replace_periodic: bool = Field(
        default=False, description="Use metric-ranked checkpoints instead of periodic history."
    )
    monitor: str | None = Field(default=None, description="Metric to monitor; null uses the model's default.")
    mode: CheckpointMode | None = Field(
        default=None, description="Whether lower or higher metric values are better."
    )
    save_top_k: Positive = Field(
        default=1, description="Maximum number of metric-ranked checkpoints to keep."
    )
    filename: str = Field(
        default="model_best_{epoch:03d}", description="Filename pattern for metric-ranked checkpoints."
    )
    dirpath: str | None = Field(
        default=None, description="Checkpoint directory; null uses the results directory."
    )
    auto_insert_metric_name: bool = Field(
        default=False, description="Include metric names when formatting checkpoint filenames."
    )


class TaskOptionsConfig(Document):
    """Task-scoped option bags validated by the worker against the task profile."""

    task_options: dict[str, Any] = Field(
        default_factory=dict,
        description="Scoring options for the bound task, validated by the worker against the task "
        "profile's options_schema (e.g. class_ids, ignore_index).",
    )
    gap_options: dict[str, Any] = Field(
        default_factory=dict,
        description="Overrides of the task profile's gap_analysis.options for gap analysis "
        "(e.g. minimum_iou).",
    )


class TrainConfig(Document):
    """Shared training defaults; optimizer and loss settings belong to each model."""

    num_gpus: Positive = Field(default=1, description="Number of GPUs per node for training.")
    gpu_ids: list[Count] = Field(
        default_factory=lambda: [0],
        min_length=1,
        description="Local GPU indices; length must match num_gpus.",
    )
    num_nodes: Positive = Field(default=1, description="Number of nodes participating in training.")
    seed: int = Field(default=1234, ge=-1, description="Random seed; -1 disables a fixed training seed.")
    cudnn: CuDNNConfig = Field(
        default_factory=CuDNNConfig, description="cuDNN performance and reproducibility settings."
    )
    num_epochs: Epochs = 10
    checkpoint_interval: Positive = Field(
        default=1, description="Number of checkpoint_interval_unit units between periodic saves."
    )
    checkpoint_interval_unit: IntervalUnit = Field(
        default=IntervalUnit.EPOCH, description="Unit that checkpoint_interval counts (epochs or steps)."
    )
    validation_interval: Positive = Field(default=1, description="Number of epochs between validation runs.")
    log_every_n_steps: Positive = Field(
        default=50, description="Optimizer steps between step-level metrics sent to the experiment loggers."
    )
    resume_training_checkpoint_path: str | None = Field(
        default=None, description="Training-state checkpoint to resume; null starts a new run."
    )
    results_dir: str | None = Field(default=None, description="Directory for training outputs.")
    checkpointer: CheckpointerConfig = Field(
        default_factory=CheckpointerConfig, description="Checkpoint selection and naming settings."
    )


class EvaluateConfig(Document):
    """Shared evaluation defaults; batch size -1 delegates to the model or engine."""

    num_gpus: Positive = Field(default=1, description="Number of GPUs per node for the operation.")
    gpu_ids: list[Count] = Field(
        default_factory=lambda: [0],
        min_length=1,
        description="Local GPU indices; length must match num_gpus.",
    )
    num_nodes: Positive = Field(default=1, description="Number of nodes participating in the operation.")
    checkpoint: str | None = Field(default=None, description="Model checkpoint to load for the operation.")
    trt_engine: str | None = Field(
        default=None,
        description="TensorRT engine path, for workers that support engine execution.",
    )
    results_dir: str | None = Field(default=None, description="Directory for operation outputs.")
    batch_size: BatchSize = Field(
        default=-1, description="Samples per batch; -1 uses the model or engine default."
    )


class InferenceConfig(EvaluateConfig):
    """Inference shares evaluation's device, checkpoint and batching defaults."""


class ExportConfig(Document):
    """Shared export defaults; models override input dimensions and supported formats."""

    results_dir: str | None = Field(default=None, description="Directory for exported model artifacts.")
    gpu_id: Count = Field(default=0, description="Local GPU index used for export.")
    checkpoint: str | None = Field(default=None, description="Model checkpoint to export.")
    onnx_file: str | None = Field(default=None, description="Output path for the ONNX model.")
    on_cpu: bool = Field(default=False, description="Run model export on the CPU.")
    input_channel: ImageChannels = Field(
        default=ImageChannels.RGB, description="Image input channels: 1 for grayscale or 3 for RGB."
    )
    input_width: ImageSide = Field(default=960, description="Input image width in pixels.")
    input_height: ImageSide = Field(default=544, description="Input image height in pixels.")
    opset_version: Positive = Field(default=17, description="ONNX operator-set version used for export.")
    batch_size: BatchSize = Field(
        default=-1, description="Exported batch size; -1 requests a dynamic batch dimension."
    )
    verbose: bool = Field(default=False, description="Enable detailed export logging.")
    export_format: ExportFormat = Field(
        default=ExportFormat.ONNX, description="Model export format, subject to worker support."
    )
    image_input: ImageInput = Field(
        default=ImageInput.FLOAT32,
        description=(
            "Image graph input: uint8 resized pixels normalized inside the graph, "
            "or float32 normalized outside it."
        ),
    )


class CalibrationConfig(Document):
    """Calibration inputs and sampling defaults for models that support quantization."""

    cal_image_dir: list[str] | None = Field(
        default=None, description="Image directories used for quantization calibration."
    )
    cal_cache_file: str | None = Field(default=None, description="Path for the generated calibration cache.")
    cal_batch_size: Positive = Field(default=1, description="Images per calibration batch.")
    cal_batches: Positive = Field(default=1, description="Number of calibration batches to process.")


class TrtConfig(Document):
    """TensorRT workspace and optimization-profile defaults."""

    workspace_size: Count = Field(default=1024, description="TensorRT workspace limit in megabytes.")
    min_batch_size: Positive = Field(
        default=1, description="Minimum batch size in the TensorRT optimization profile."
    )
    opt_batch_size: Positive = Field(default=1, description="Batch size TensorRT optimizes the engine for.")
    max_batch_size: TrtMaxBatchSize = 1
    data_type: TrtDataType = Field(default=TrtDataType.FP32, description="Engine floating-point precision.")
    layers_precision: list[str] = Field(
        default_factory=list, description="Per-layer precision overrides understood by the engine builder."
    )


class GenTrtEngineConfig(Document):
    """Engine-build inputs; models add their TensorRT settings as a typed section."""

    results_dir: str | None = Field(default=None, description="Directory for TensorRT engine-build outputs.")
    gpu_id: Count = Field(default=0, description="Local GPU index used to build the engine.")
    onnx_file: str | None = Field(default=None, description="Input ONNX model to convert to TensorRT.")
    trt_engine: str | None = Field(
        default=None, description="Output path for the serialized TensorRT engine."
    )
    timing_cache: str | None = Field(
        default=None, description="TensorRT tactic timing cache to read or update."
    )
    batch_size: BatchSize = Field(
        default=-1, description="Engine batch size; -1 uses dynamic batch profiles."
    )
    verbose: bool = Field(default=False, description="Enable detailed engine-build logging.")


class CommonExperimentConfig(Document):
    """Experiment-wide defaults; models compose their typed operation sections."""

    model_name: str | None = Field(default=None, description="Model identifier for the experiment.")
    encryption_key: str | None = Field(
        default=None, description="Checkpoint encryption key, for workers that support encryption."
    )
    results_dir: str | None = Field(
        default=None, description="Default output directory for experiment operations."
    )
    wandb: WandBConfig = Field(
        default_factory=WandBConfig, description="Optional Weights & Biases tracking settings."
    )


class CheckpointLoadingConfig(Document):
    """Checkpoint key-matching mode when loading weights."""

    checkpoint_loading: CheckpointLoading = Field(
        default=CheckpointLoading.STRICT,
        description="Checkpoint key-matching mode when loading weights.",
    )


class ModelDtypeConfig(Document):
    """Model weight precision."""

    dtype: ModelDtype = Field(default=ModelDtype.FLOAT32, description="Weight precision for model execution.")


class RuntimeConfig(TaskOptionsConfig):
    """Settings consumed by the existing single-device image-model workers."""

    device: Device = Field(default=Device.CUDA, description="Compute device used by the worker.")
    seed: Seed = 0


class ImageNormalizationConfig(Document):
    """ImageNet RGB normalization shared by image-encoder and grounding workers."""

    mean: RGBMean = Field(
        default=(0.485, 0.456, 0.406), description="RGB channel means used to normalize images."
    )
    std: RGBStd = Field(
        default=(0.229, 0.224, 0.225), description="Positive RGB channel standard deviations."
    )


class FineTuneConfig(Document):
    """Shared settings for workers using the existing epochs/lr/accumulation contract."""

    epochs: Epochs = 10
    batch_size: TrainBatchSize = 1
    accumulation: Positive = Field(default=1, description="Microbatches per optimizer update.")
    lr: LearningRate = 0.00001
    weight_decay: WeightDecay = 0.05
