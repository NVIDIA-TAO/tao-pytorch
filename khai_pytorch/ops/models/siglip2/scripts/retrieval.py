# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched image/text inference and paired-caption or role-aware PAS retrieval evaluation."""
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader

from khai_pytorch.ops.models.siglip2.dataloader.experiments import PairDataset
from khai_pytorch.ops.models.siglip2.model.loss import accessory_matches, attribute_matches
from khai_pytorch.ops.models.siglip2.utils.experiment import required_path
from khai_pytorch.ops.models.siglip2.utils.tensors import concatenate_inputs


def encoded_batches(pack: Any, dataset: PairDataset, options: dict[str, Any]) -> Iterator[torch.Tensor]:
    """Encode an image or text dataset with the configured loader settings (``batch_size``, ``num_workers``): one
    float32 CPU tensor per batch, in row order.
    """
    pack.data.processor
    pack.model.eval()
    loader = DataLoader(pack.data.dataset(dataset.rows, dataset.image_root), batch_size=options["batch_size"],
                        num_workers=options["num_workers"], collate_fn=concatenate_inputs,
                        pin_memory=pack.config["dataset"]["pin_memory"])
    for batch in loader:
        with torch.inference_mode():
            encoded = pack.model.encode_image(batch) if "pixel_values" in batch else pack.model.encode_text(batch)
            encoded = encoded.float().cpu()
        yield encoded


def encode_rows(pack: Any, dataset: PairDataset, options: dict[str, Any]) -> torch.Tensor:
    """Encode a nonempty image or text dataset with the configured loader settings."""
    if not dataset.rows:
        raise ValueError("Embedding inputs must not be empty")
    return torch.cat(list(encoded_batches(pack, dataset, options)))


def embeddings(
    pack: Any, dataset: PairDataset, options: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, list[dict], list[dict]]:
    """Encode the declared gallery and queries; role-less paired rows participate in both."""
    gallery, queries = {}, []
    for row in dataset.rows:
        role = row.get("role", "both")
        if role not in ("gallery", "query", "both"):
            raise ValueError(f"Unsupported retrieval role: {role!r}")
        if role != "query":
            gallery[row["file_name"]] = row
        if role != "gallery":
            queries.append(row)
    if not gallery or not queries:
        raise ValueError("Retrieval validation requires a nonempty gallery and query set")
    captions = [row.get("text", row.get("caption")) for row in queries]
    if any(not isinstance(text, str) or not text.strip() for text in captions):
        raise ValueError("Every retrieval query requires a nonempty caption or text")
    image_rows = list(gallery.values())
    images = PairDataset([{"file_name": row["file_name"]} for row in image_rows], dataset.image_root)
    texts = PairDataset([{"text": text} for text in captions], dataset.image_root)
    return encode_rows(pack, images, options), encode_rows(pack, texts, options), image_rows, queries


def infer_images(pack: Any, dataset: PairDataset, options: dict[str, Any]) -> dict[str, Any]:
    """Return image embeddings and optional similarities to an independent list of text queries."""
    images = encode_rows(pack, dataset, options)
    result = {"images": [row["file_name"] for row in dataset.rows], "image_embeddings": images.tolist()}
    if options["text_file"] is not None:
        captions = required_path(options["text_file"], "inference.text_file").read_text().splitlines()
        if not captions or any(not caption.strip() for caption in captions):
            raise ValueError("inference.text_file must contain nonempty query lines")
        texts = encode_rows(pack, PairDataset([{"text": caption} for caption in captions], dataset.image_root), options)
        result.update(texts=captions, text_embeddings=texts.tolist(), similarities=(texts @ images.T).tolist())
    return result


def relevance(images: Sequence[dict], queries: Sequence[dict], mode: str) -> torch.Tensor:
    """Build text-by-image relevance without using model scores."""
    if mode == "paired_caption":
        return torch.tensor([[query["file_name"] == image["file_name"] for image in images] for query in queries])
    attributes = attribute_matches(torch.tensor([row["image_attr_values"] for row in images]),
                                   torch.tensor([row["text_attr_values"] for row in queries]))
    if mode == "scalar_attributes":
        return attributes
    if mode != "scalar_plus_accessories":
        raise ValueError(f"Unsupported retrieval ground truth: {mode}")
    image_ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(row["image_accessory_ids"], dtype=torch.long)
                                                for row in images], batch_first=True)
    query_ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(row["text_accessory_ids"], dtype=torch.long)
                                                for row in queries], batch_first=True)
    return attributes & accessory_matches(image_ids, query_ids)


def retrieval_metrics(similarities: torch.Tensor, matches: torch.Tensor) -> dict[str, float]:
    """Compute exact all-gallery mAP and recall; every query must have a positive."""
    if similarities.shape != matches.shape or not matches.any(dim=1).all():
        raise ValueError("Every retrieval query needs at least one relevant gallery image")
    order = similarities.argsort(dim=1, descending=True, stable=True)
    ranked = matches.gather(1, order)
    positions = torch.arange(1, ranked.shape[1] + 1)
    precision = ranked.cumsum(dim=1) / positions
    ap = (precision * ranked).sum(dim=1) / matches.sum(dim=1)
    metrics = {"mAP": ap.mean().item()}
    for k in (1, 5, 10):
        metrics[f"R@{k}"] = ranked[:, :k].any(dim=1).float().mean().item()
    return metrics


def evaluate_pairs(pack: Any, dataset: PairDataset, options: dict[str, Any]) -> dict[str, float]:
    """Evaluate text-to-image relevance using the configured PAS or paired-caption policy."""
    if options["text_file"] is not None:
        raise ValueError("Evaluation uses dataset queries; set evaluate.text_file to null. Independent queries use inference.")
    images, texts, rows, query_rows = embeddings(pack, dataset, options)
    totals = {}
    for start in range(0, len(texts), options["batch_size"]):
        queries = query_rows[start:start + options["batch_size"]]
        matches = relevance(rows, queries, options["pas_ground_truth_mode"])
        metrics = retrieval_metrics(texts[start:start + len(queries)] @ images.T, matches)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + len(queries) * value
    return {"val/pas/overall_" + key: value / len(texts) for key, value in totals.items()}
