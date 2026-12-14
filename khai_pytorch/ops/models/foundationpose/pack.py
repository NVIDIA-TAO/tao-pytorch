# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI model and training-data components for the released RGB-D heads."""
import torch

from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.models.foundationpose.dataloader import BOPDataset
from khai_pytorch.ops.models.foundationpose.dataloader.inference import load_frame
from khai_pytorch.ops.models.foundationpose.dataloader.rasterize import (
    _cuda_rasterizer,
    _visible_faces,
)
from khai_pytorch.ops.models.foundationpose.scripts.weights import load_pair
from khai_pytorch.ops.pack import ModelPack


class FoundationPoseDataModule(DataModule):
    """Read annotated BOP instances for training and measured RGB-D frames for inference."""

    def training_dataset(self, rows, image_root, *, validation=False):
        """Build the training or validation dataset for the configured split."""
        config = self.config["dataset"]
        split = config["split"]
        if validation:
            split = config.get("validation_split") or split
        return BOPDataset(image_root, split, models_dir=config["models_dir"], rows=rows)

    def load_sample(self, row, image_root):
        """Load the camera frame, mesh and optional mask for a prediction."""
        return load_frame(image_root, self.config["dataset"], row)

    def collate(self, samples):
        """Keep per-instance meshes and camera image sizes in a list."""
        return list(samples)


class FoundationPosePack(ModelPack):
    """Load paired RGB-D heads for pose training and inference."""

    data_module_class = FoundationPoseDataModule
    inferencer_class = "khai_pytorch.ops.models.foundationpose.scripts.inference:FoundationPoseInferencer"
    trainer_class = "khai_pytorch.ops.models.foundationpose.scripts.train:FoundationPoseTrainer"

    @staticmethod
    def serialize_prediction(row, prediction):
        """Preserve image and instance identity without copying input pose annotations."""
        identity = ("scene_id", "im_id", "obj_id", "gt_id", "track_id", "image_id", "file_name")
        return {**{key: row[key] for key in identity if key in row}, **prediction}

    def selfcheck(self):
        """Exercise the renderer on the resolved training device without loading weights or BOP data."""
        device = torch.device(self.config["device"])
        facts = {"training_device": str(device)}
        if device.type == "cuda" and not torch.cuda.is_available():
            return {"facts": facts, "blockers": ["FoundationPose is configured for CUDA, but CUDA is unavailable."]}
        try:
            triangle = torch.tensor([[[1., 1., 1.], [6., 1., 1.], [1., 6., 1.]]], device=device)
            faces = torch.tensor([[0, 1, 2]], device=device)
            native = device.type == "cuda" and _cuda_rasterizer(triangle.device) is not None
            facts["rasterizer"] = "nvdiffrast" if native else "software"
            if _visible_faces(triangle, faces, 8)[0, 2, 2].item() != 0:
                raise RuntimeError("the probe triangle was not visible at its interior sample")
        except (RuntimeError, ImportError, OSError) as error:
            return {"facts": facts, "blockers": [f"FoundationPose renderer failed on {device}: {error}"]}
        if device.type == "cuda":
            facts["cuda_ready"] = True
        return {"facts": facts, "blockers": []}

    def load(self, checkpoint):
        """Load the checkpoint and discard tracks that reference the previous heads."""
        super().load(checkpoint)
        self._components.pop("inferencer", None)

    def build_model(self, checkpoint):
        """Load the refiner and scorer on the configured device."""
        self.device = torch.device(self.config["device"])
        torch.manual_seed(self.config["seed"])
        return load_pair(checkpoint).to(self.device).eval()
