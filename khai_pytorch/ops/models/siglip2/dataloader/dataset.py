# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Caption canonicalization adapted from TAO; see ../NOTICE for source provenance.
"""Local image/text inference inputs and paired-caption batches for SigLIP2/PAS."""
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoProcessor

from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.models.siglip2.model.loss import PairMetadata
from khai_pytorch.ops.models.siglip2.utils.tensors import TensorInputs, concatenate_inputs

Row = Mapping[str, Any]
QUERY_ROLE = "query"   # a paired retrieval row with this role is embedded from its caption (a text query)


def query_text(row: Row) -> str | None:
    """The text a row is embedded from: its ``text``, or the ``caption`` of a paired ``role: query`` row; None for an
    image row.
    """
    if "text" in row:
        return row["text"]
    if row.get("role") == QUERY_ROLE and "caption" in row:
        return row["caption"]
    return None


@dataclass(frozen=True)
class PairedBatch:
    """Image and token processor outputs with optional PAS loss metadata."""

    images: TensorInputs
    texts: TensorInputs
    metadata: PairMetadata | None

    def pin_memory(self) -> "PairedBatch":
        """Pin custom batch tensors when the configured DataLoader requests pinned memory."""
        metadata = self.metadata
        if metadata is not None:
            values = (metadata.image_attributes, metadata.text_attributes, metadata.image_accessories, metadata.text_accessories)
            metadata = PairMetadata(*(None if value is None else value.pin_memory() for value in values))
        return PairedBatch({key: value.pin_memory() for key, value in self.images.items()},
                           {key: value.pin_memory() for key, value in self.texts.items()}, metadata)


def canonicalize_caption(text: str) -> str:
    """Match TAO's optional underscore replacement, punctuation removal and whitespace folding."""
    return " ".join(text.replace("_", " ").translate(str.maketrans("", "", string.punctuation)).lower().split())


def _integer_values(row: Row, name: str) -> torch.Tensor:
    """Read normalized integer metadata without coercing booleans or strings."""
    values = row[name]
    if not isinstance(values, list) or any(type(value) is not int for value in values):
        raise ValueError(f"{name} must be a list of normalized integer IDs")
    return torch.tensor([values], dtype=torch.long)


def _metadata(row: Row, kind: str) -> PairMetadata | None:
    """Validate paired attributes and build the configured negative-masking metadata."""
    if kind == "siglip":
        return None
    image_attributes = _integer_values(row, "image_attr_values")
    text_attributes = _integer_values(row, "text_attr_values")
    if image_attributes.numel() == 0:
        raise ValueError("Metadata masking requires at least one attribute")
    if kind == "accessory_masked":
        metadata = PairMetadata(image_attributes, text_attributes, _integer_values(row, "image_accessory_ids"),
                                _integer_values(row, "text_accessory_ids"))
    else:
        metadata = PairMetadata(image_attributes, text_attributes)
    if not metadata.compatibility(kind).all():
        raise ValueError("Caption metadata is incompatible with its paired image")
    return metadata


def _pad_accessories(values: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pad accessory ID lists with the reserved zero value for batching."""
    return torch.nn.utils.rnn.pad_sequence([value[0] for value in values], batch_first=True, padding_value=0)


def _collate_metadata(samples: Sequence[PairedBatch]) -> PairMetadata | None:
    """Combine compatible per-pair metadata into one training batch."""
    metadata = [sample.metadata for sample in samples]
    if all(item is None for item in metadata):
        return None
    if any(item is None for item in metadata):
        raise ValueError("All samples in a batch must use the same metadata mode")
    image_attributes = torch.cat([item.image_attributes for item in metadata])
    text_attributes = torch.cat([item.text_attributes for item in metadata])
    if all(item.image_accessories is None and item.text_accessories is None for item in metadata):
        return PairMetadata(image_attributes, text_attributes)
    if any(item.image_accessories is None or item.text_accessories is None for item in metadata):
        raise ValueError("Accessory mode requires both accessory arrays on every sample")
    return PairMetadata(image_attributes, text_attributes,
                        _pad_accessories([item.image_accessories for item in metadata]),
                        _pad_accessories([item.text_accessories for item in metadata]))


class SigLIP2DataModule(DataModule):
    """Preprocess staged images and captions without network access or label-dependent inference."""

    _processor = None

    @property
    def processor(self) -> Any:
        """Load the staged processor lazily, retaining saved NaFlex patch settings."""
        if self._processor is None:
            snapshot = Path(self.config["model"]["snapshot"])
            if not any((snapshot / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "spiece.model")):
                raise ValueError("SigLIP2 snapshot needs tokenizer.json or SentencePiece tokenizer.model/spiece.model")
            processor = AutoProcessor.from_pretrained(
                snapshot, local_files_only=True, use_fast=False)
            if not hasattr(processor, "image_processor") or not hasattr(processor, "tokenizer"):
                raise ValueError("SigLIP2 snapshot must include both an image processor and a tokenizer")
            self._processor = processor
        return self._processor

    def _image(self, row: Row, image_root: str | Path) -> TensorInputs:
        """Load an RGB image and prepare the staged processor tensors."""
        with Image.open(self.image_path(row, image_root)) as image:
            return dict(self.processor.image_processor(images=image.convert("RGB"), return_tensors="pt"))

    def _text(self, text: str) -> TensorInputs:
        """Apply the configured caption policy and tokenize to the explicit length."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A caption/query must be a nonempty string")
        settings = self.config["model"]
        text = canonicalize_caption(text) if settings["canonicalize_text"] else text
        if not text.strip():
            raise ValueError("Caption is empty after canonicalization")
        return dict(self.processor.tokenizer(text, padding="max_length", truncation=True,
                                             max_length=settings["text_max_length"], return_tensors="pt",
                                             return_token_type_ids=False))

    def load_sample(self, row: Row, image_root: str | Path) -> TensorInputs:
        """Encode exactly one modality: ``text`` for text queries, else the ``file_name`` image. A paired row whose
        ``role`` is ``query`` is a text query too: its ``caption`` (every gallery, ``both`` or role-less row stays
        its image).
        """
        if ("file_name" in row) == ("text" in row):
            raise ValueError("Inference rows require exactly one of file_name or text")
        text = query_text(row)
        return self._image(row, image_root) if text is None else self._text(text)

    def load_training_sample(self, row: Row, image_root: str | Path) -> PairedBatch:
        """Load a paired ``file_name``/``caption`` row and the configured loss's normalized metadata."""
        mode = self.config["train"]["siglip_loss_mask_mode"]
        kind = "accessory_masked" if "accessory" in mode else "metadata_masked"
        if mode == "none" and not self.config["dataset"]["train"]["include_attribute_metadata"]:
            kind = "siglip"
        metadata = _metadata(row, kind)
        options = self.config["dataset"]["augmentation"]
        jitter = options["color_jitter"]
        steps = []
        if options.get("crop", True):
            steps.append(transforms.RandomResizedCrop(self.config["model"]["image_size"], scale=tuple(options["scale"])))
        if options.get("horizontal_flip", 0.0) > 0:
            steps.append(transforms.RandomHorizontalFlip(p=options["horizontal_flip"]))
        augment = transforms.Compose([
            *steps,
            transforms.RandomApply([transforms.ColorJitter(*jitter[1:])], p=jitter[0]),
            transforms.RandomGrayscale(p=options["grayscale"]),
        ]) if options.get("enabled", True) else (lambda image: image)  # off: the processor's resize only, as TAO
        with Image.open(self.image_path(row, image_root)) as image:
            images = dict(self.processor.image_processor(images=augment(image.convert("RGB")), return_tensors="pt"))
        return PairedBatch(images, self._text(row["caption"]), metadata)

    def collate(self, samples: Sequence[PairedBatch]) -> PairedBatch:
        """Concatenate image/token tensors, stack attributes and zero-pad variable accessory lists."""
        if not samples:
            raise ValueError("Cannot collate an empty paired batch")
        return PairedBatch(concatenate_inputs([sample.images for sample in samples]),
                           concatenate_inputs([sample.texts for sample in samples]), _collate_metadata(samples))
