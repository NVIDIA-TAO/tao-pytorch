# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 as an embedder: image and text embeddings for KHAI's mining, and hybrid mining's scores.

The normalized joint space is ``siglip2.<version>.image_text.v2``. PAS uses the
same component; the checkpoint identity also determines embedding compatibility.

Usage:
    khai-op embed --model siglip2-pas --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/
    khai-op score --model siglip2-pas --checkpoint model.safetensors --data proxy.jsonl --images I \\
                  --pool pool.jsonl --pool-images P --queries failing.json --output out/ --values values.json
"""
import sys
from collections.abc import Iterator, Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any

from khai.core.cv.api import Exclusions, HybridMiningParams, SampleIdentity
from khai.op.api import MiningBatch

from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptBank
from khai_pytorch.contracts import ImageMiningRequest, ImageSample
from khai_pytorch.ops.names import StackOperation
from khai_pytorch.ops.components.embedder import Embedder
from khai_pytorch.ops.models.siglip2.dataloader.dataset import query_text
from khai_pytorch.ops.models.siglip2.dataloader.experiments import PairDataset
from khai_pytorch.ops.models.siglip2.scripts.mining import (
    ScoringRequest,
    SigLIP2Miner,
    SigLIP2MiningEncoder,
    TextQuery,
)
from khai_pytorch.ops.models.siglip2.scripts.retrieval import encoded_batches
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import PasPromptScorer
from khai_pytorch.ops.modules import Module
from khai_pytorch.ops.pack import ScoreRequest
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]
EMBEDDING_VERSION = 2
OPERATIONS = (StackOperation.EMBED, StackOperation.SCORE)
HYBRID_MINING = "hybrid_mining"   # the mining method whose scores ``score`` computes (the data stack selects with it)


class SigLIP2Embedder(Embedder):
    """Normalized SigLIP2 embeddings (the inferencer's predictions) and hybrid mining's scores."""

    embedding_name = "image_text"

    def embedding_space(self) -> str:
        """Name the release and normalized image/text embedding format."""
        return f"siglip2.{self.config['model']['variant']}.{self.embedding_name}.v{EMBEDDING_VERSION}"

    def embed_one(self, row: Mapping[str, Any], image_root: str | Path) -> Any:
        """One row's embedding from the pack's inferencer."""
        return self.pack.predict(row, image_root)["embedding"]

    def embed_key(self, row: Mapping[str, Any]) -> tuple[str, Any]:
        """A row's vector depends only on its image (``file_name``) or its query text: rows of one share it."""
        text = query_text(row)
        return ("image", row.get("file_name")) if text is None else ("text", text)

    def embed_many(self, rows: Sequence[Mapping[str, Any]], image_root: str | Path) -> Iterator[Any]:
        """The rows' embeddings in loader batches (``inference.batch_size``; ``inference.num_workers`` load and
        preprocess them in parallel), image and text rows apart, in row order.
        """
        for _, group in groupby(rows, key=lambda row: query_text(row) is None):
            dataset = PairDataset(list(group), Path(image_root))
            for batch in encoded_batches(self.pack, dataset, self.config["inference"]):
                yield from batch.numpy()

    def _mining_sample(self, row: Mapping[str, Any], root: str | Path) -> ImageSample:
        """Bind a row to staged files and explicit acquisition identities."""
        root = Path(root).expanduser().resolve()

        def path(name: str) -> Path:
            """Require every image/view to remain inside its staged image root."""
            if not isinstance(name, str) or not name:
                raise ValueError("Hybrid mining requires image file_name and explicit view filenames")
            resolved = (root / name).resolve()
            if not resolved.is_relative_to(root):
                raise ValueError("Mining image/view path escapes its staged image root")
            return resolved

        return ImageSample(
            identity=SampleIdentity(
                sample_id=self.task.sample_id(row),
                acquisition_unit_id=row.get("acquisition_unit_id"),
                content_sha256=row.get("content_sha256"),
            ),
            path=path(row.get("file_name")),
            views=tuple(path(name) for name in row.get("mining_views", ())),
        )

    def _text_query(self, row: Mapping[str, Any], text: str) -> TextQuery:
        """A failing text query row as a text failure seed (``text``: what the model embeds it from)."""
        return TextQuery(
            identity=SampleIdentity(
                sample_id=self.task.sample_id(row),
                acquisition_unit_id=row.get("acquisition_unit_id"),
                content_sha256=row.get("content_sha256"),
            ),
            text=text,
        )

    def score(self, request: ScoreRequest) -> MiningBatch:
        """Hybrid mining's model half through shared model inference: the failure seeds and the eligible pool
        embedded in one space and, when the policy explores, each pool row's prompt evidence. The seeds are the
        failing proxy rows: images, or text queries (``query_text``: a ``text`` row or a paired ``role: query``
        row's caption) encoded as text in the same space. ``ValueError`` unless the Job's mining method is
        ``hybrid_mining``.
        """
        choice = self.resolved.carried_method(Module.MINING)
        if choice.name != HYBRID_MINING:
            raise ValueError(f"score computes {HYBRID_MINING} scores; the Job's mining method is {choice.name}")
        policy = HybridMiningParams.parse(choice.with_params(request.policy).params)
        prompts = self.config["scoring"]["prompts"]
        if policy.exploration_fraction > 0 and prompts is None:
            raise ValueError("Hybrid exploration requires config.scoring.prompts")
        check = self.progress.check
        check()
        encoder = SigLIP2MiningEncoder(self.pack, self.pack.checkpoint)
        scorer = None
        if policy.exploration_fraction > 0:
            scorer = PasPromptScorer(encoder, SigLIP2PromptBank.parse(prompts))
        seeds, images = request.seeds.rows, request.seeds.images
        queries = [self._mining_sample(row, images) for row in seeds if query_text(row) is None]
        texts = [self._text_query(row, query_text(row)) for row in seeds if query_text(row) is not None]
        pool = [self._mining_sample(row, request.pool.images) for row in request.pool.rows]
        staged = ImageMiningRequest(pool=pool, failure_queries=queries,
                                    exclusions=Exclusions(sample_ids=frozenset(request.exclude)))
        return SigLIP2Miner(encoder, scorer).score(ScoringRequest(staged, policy, texts), check)


def main(argv: Sequence[str] | None = None) -> None:
    """Command line for ``embed`` or ``score`` (named first; KHAI's shared flow); prints the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in OPERATIONS:
        raise SystemExit("usage: embed.py {embed|score} [options]")
    operation_cli(PACK, argv[0], argv[1:])


if __name__ == "__main__":
    main()
