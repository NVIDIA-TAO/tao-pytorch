# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2/PAS mining scores from staged images with injectable retrieval and prediction models.

This is the model half of hybrid mining: it encodes the failure seeds and the eligible pool and
scores pool-wide uncertainty, and returns the ``MiningBatch`` a ``score`` Job writes as mining
scores (``khai.op.mining``). The selection is the data stack's ``select``, which reads that file;
nothing here imports it. Job schemas, registration, artifact publication and iterative DEFT
decisions remain with their existing owners.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import PIL
import torch
import transformers
from khai.core.cv.api import HybridMiningParams, SampleIdentity
from khai.core.cv.api import digest, file_sha256
from khai.op.api import MiningBatch, MiningSample, eligible_ids

from khai_pytorch.contracts import ImageMiningRequest, ImageSample
from khai_pytorch.ops.models.siglip2.pack import SigLIP2Pack
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import (
    ImageEncoder,
    PasPromptScorer,
    PredictionFeatures,
)
from khai_pytorch.ops.models.siglip2.utils.tensors import concatenate_inputs


@dataclass(frozen=True)
class TextQuery:
    """A failing text query (a retrieval proxy row with ``text``): a failure seed in the joint image/text space."""

    identity: SampleIdentity
    text: str


@dataclass(frozen=True)
class ScoringRequest:
    """What one scoring round reads: the staged pool with its image failure seeds and exclusions, the mining
    policy (it decides whether uncertainty is scored and bounds each encode chunk) and the failure seeds given
    as text, encoded by the retrieval encoder's text tower in the same joint space.
    """

    images: ImageMiningRequest
    policy: HybridMiningParams
    text_queries: Sequence[TextQuery] = ()


def _encode_images(
    encoder: ImageEncoder, paths: Sequence[Path], check: Callable[[], None]
) -> np.ndarray:
    check()
    values = np.asarray(encoder.encode_images(paths, check))
    if values.ndim != 2 or len(values) != len(paths):
        raise ValueError("Image encoder returned an invalid batch shape")
    return values


def _batches(rows: Sequence[ImageSample], size: int) -> Iterator[Sequence[ImageSample]]:
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def _by_sample_id(rows: Sequence[ImageSample | TextQuery]) -> list[ImageSample | TextQuery]:
    """``rows`` in sample-id order: the order every encode and the written scores keep."""
    return sorted(rows, key=lambda row: row.identity.sample_id)


class SigLIP2Miner:
    """Encode eligible data and score pool-wide uncertainty under the explicit mining policy."""

    def __init__(self, retrieval_encoder: ImageEncoder, scorer: PasPromptScorer | None = None) -> None:
        self.retrieval_encoder = retrieval_encoder
        self.scorer = scorer

    def _encode_queries(
        self, rows: Sequence[ImageSample], check: Callable[[], None]
    ) -> list[MiningSample]:
        vectors = _encode_images(self.retrieval_encoder, [row.path for row in rows], check)
        return [
            MiningSample(
                identity=row.identity,
                embedding=vector,
                embedding_space=self.retrieval_encoder.embedding_space,
            )
            for row, vector in zip(rows, vectors, strict=True)
        ]

    def _encode_texts(
        self, rows: Sequence[TextQuery], check: Callable[[], None]
    ) -> list[MiningSample]:
        check()
        vectors = np.asarray(self.retrieval_encoder.encode_texts([row.text for row in rows], check))
        if vectors.ndim != 2 or len(vectors) != len(rows):
            raise ValueError("Text encoder returned an invalid batch shape")
        return [
            MiningSample(
                identity=row.identity,
                embedding=vector,
                embedding_space=self.retrieval_encoder.embedding_space,
            )
            for row, vector in zip(rows, vectors, strict=True)
        ]

    def _encode_views(
        self, rows: Sequence[ImageSample], check: Callable[[], None]
    ) -> np.ndarray | None:
        view_count = len(self.scorer.bank.view_names)
        if any(len(row.views) != view_count for row in rows):
            raise ValueError("Each candidate must supply exactly the prompt bank's declared views")
        if not view_count:
            return None
        views = []
        for index in range(view_count):
            paths = [row.views[index] for row in rows]
            views.append(_encode_images(self.scorer.encoder, paths, check))
        return np.stack(views)

    def _encode_candidates(
        self, rows: Sequence[ImageSample], check: Callable[[], None], explore: bool
    ) -> list[MiningSample]:
        paths = [row.path for row in rows]
        vectors = _encode_images(self.retrieval_encoder, paths, check)
        space = self.retrieval_encoder.embedding_space
        evidence = [None] * len(rows)
        if explore:
            prediction = vectors
            if space != self.scorer.encoder.embedding_space:
                prediction = _encode_images(self.scorer.encoder, paths, check)
            features = PredictionFeatures(values=prediction, views=self._encode_views(rows, check))
            evidence = self.scorer.score(features, check)
        return [
            MiningSample(
                identity=row.identity, embedding=vector, embedding_space=space, evidence=score
            )
            for row, vector, score in zip(rows, vectors, evidence, strict=True)
        ]

    def _encode_seeds(self, request: ScoringRequest, check: Callable[[], None]) -> list[MiningSample]:
        """The failure seeds as query samples: the images, then the texts, each group in sample-id order."""
        size = request.policy.chunk_size
        samples = []
        for chunk in _batches(_by_sample_id(request.images.failure_queries), size):
            samples.extend(self._encode_queries(chunk, check))
        for chunk in _batches(_by_sample_id(request.text_queries), size):
            samples.extend(self._encode_texts(chunk, check))
        return samples

    def score(self, request: ScoringRequest, check_cancelled: Callable[[], None] | None = None) -> MiningBatch:
        """Encode the failure seeds and the eligible pool in bounded inference batches and, when the policy
        explores, score every eligible pool sample's uncertainty: the batch a selection reads, embeddings in memory.
        """
        check = check_cancelled or (lambda: None)
        check()
        images, policy = request.images, request.policy
        explore = policy.exploration_fraction > 0
        if explore and self.scorer is None:
            raise ValueError("Uncertainty exploration requires an explicit prompt bank and scorer")
        eligible = eligible_ids(
            [row.identity for row in images.pool],
            [row.identity for row in (*images.failure_queries, *request.text_queries)],
            images.exclusions,
        )
        rows = _by_sample_id([row for row in images.pool if row.identity.sample_id in eligible])
        queries = self._encode_seeds(request, check)
        candidates = []
        for chunk in _batches(rows, policy.chunk_size):
            candidates.extend(self._encode_candidates(chunk, check, explore))
        return MiningBatch(
            candidates=candidates,
            queries=queries,
            embedding_space=self.retrieval_encoder.embedding_space,
            prediction_model_id=self.scorer.encoder.model_id if explore else None,
            evidence_context_id=self.scorer.context_id if explore else None,
            exclusions=images.exclusions,
        )


class SigLIP2MiningEncoder:
    """Adapt a configured SigLIP2 or PAS pack to the mining encoder protocol.

    Construct the pack with the catalog's validated configuration. This adapter
    loads its checkpoint; keep the pack, config and staged assets fixed during
    mining. Model settings and inference batch size come entirely from the pack.
    """

    def __init__(self, pack: SigLIP2Pack, checkpoint: str | Path) -> None:
        """Use the worker's checkpoint/LoRA loading and bind the effective inference identity."""
        if pack.model is None or getattr(pack, "checkpoint", None) != Path(checkpoint):
            pack.load(checkpoint)
        self.pack = pack
        options = pack.config["model"]
        self.batch_size = pack.config["inference"]["batch_size"]
        self.model_id = "sha256:" + digest({
            "checkpoint": file_sha256(checkpoint),
            "lora": options["lora"],
            "init_logit_scale": options["init_logit_scale"],
            "init_logit_bias": options["init_logit_bias"],
        })
        snapshot = Path(options["snapshot"])
        processor_files = {str(path.relative_to(snapshot)): file_sha256(path)
                           for path in sorted(snapshot.rglob("*"))
                           if path.is_file() and path.suffix in {".json", ".txt", ".model", ".jinja"}}
        preprocessing = digest({
            "files": processor_files,
            "variant": options["variant"],
            "text_max_length": options["text_max_length"],
            "canonicalize_text": options["canonicalize_text"],
            "dtype": pack.config["dtype"], "device": str(pack.device), "batch_size": self.batch_size,
            "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "Pillow": PIL.__version__,
                        "image_processor": type(pack.data.processor.image_processor).__name__},
        })
        self.embedding_space = f"siglip2:{self.model_id}:{preprocessing}"
        self.logit_scale = float(pack.model.inner.logit_scale.detach().float().exp().cpu())
        self.logit_bias = float(pack.model.inner.logit_bias.detach().float().cpu())
        if not np.isfinite([self.logit_scale, self.logit_bias]).all() or self.logit_scale <= 0:
            raise ValueError("Model logit scale/bias are invalid")

    def _encode(self, values: Sequence[str | Path], key: str, dimension: int,
                check_cancelled: Callable[[], None]) -> np.ndarray:
        """Reuse worker preprocessing and inference with bounded model batches."""
        outputs = []
        inferencer = self.pack.inferencer
        for start in range(0, len(values), self.batch_size):
            check_cancelled()
            samples = []
            for value in values[start:start + self.batch_size]:
                root = Path(".")
                if key == "file_name":
                    path = Path(value).expanduser().resolve()
                    value, root = path.name, path.parent
                samples.append(inferencer.preprocess({key: value}, root))
            with inferencer.context():
                features = inferencer.forward(concatenate_inputs(samples)).float()
                norms = features.norm(dim=-1, keepdim=True)
                if not torch.isfinite(features).all() or not torch.isfinite(norms).all() or (norms == 0).any():
                    raise ValueError("Model produced invalid embeddings")
                outputs.append((features / norms).cpu().numpy())
        return np.concatenate(outputs) if outputs else np.empty((0, dimension), np.float32)

    def encode_images(self, paths: Sequence[Path], check_cancelled: Callable[[], None]) -> np.ndarray:
        """Return normalized float32 CPU image embeddings in input order."""
        return self._encode(paths, "file_name", self.pack.model.inner.config.vision_config.hidden_size, check_cancelled)

    def encode_texts(self, texts: Sequence[str], check_cancelled: Callable[[], None]) -> np.ndarray:
        """Encode prompts using the worker's configured canonicalization and token length."""
        return self._encode(texts, "text", self.pack.model.inner.config.text_config.projection_size, check_cancelled)
