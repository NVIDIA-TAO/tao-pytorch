# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 image embeddings through the shared data-enhancer flow.

The normalized joint space is ``siglip2.<version>.image_text.v2``. PAS uses the
same component; the checkpoint identity also determines embedding compatibility.

Usage:
    khai-op embed --model siglip2-pas --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/
    khai-op mine  --model siglip2-pas --checkpoint model.safetensors --data proxy.jsonl --images I \\
                  --pool pool.jsonl --pool-images P --output out/ --values values.json
"""
import sys
from collections.abc import Iterator, Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any

from khai_pytorch.config.models.siglip2.mining import SigLIP2PromptBank
from khai.core.cv.schema.methods.mining import HybridMiningParams
from khai.core.cv.schema.mining import (
    Exclusions,
    ImageMiningRequest,
    ImageSample,
    SampleIdentity,
)
from khai.core.cv.vocab import Method, Module

from khai_data_services.ops.components.data_enhancer import DataEnhancer
from khai_data_services.ops.components.data_enhancer import MiningRequest
from khai_pytorch.ops.scripts import operation_cli
from khai_pytorch.ops.models.siglip2.dataloader.dataset import query_text
from khai_pytorch.ops.models.siglip2.dataloader.experiments import PairDataset
from khai_pytorch.ops.models.siglip2.scripts.mining import SigLIP2Miner, SigLIP2MiningEncoder, TextQuery
from khai_pytorch.ops.models.siglip2.scripts.retrieval import encoded_batches
from khai_pytorch.ops.models.siglip2.utils.mining_scoring import PasPromptScorer

PACK = Path(__file__).resolve().parents[1]
EMBEDDING_VERSION = 2


class SigLIP2DataEnhancer(DataEnhancer):
    """Normalized SigLIP2 embeddings (the inferencer's predictions) for KHAI mining."""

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

    def mine(self, request: MiningRequest) -> dict[str, Any]:
        """Run the explicitly selected KNN or hybrid strategy through shared model inference. Hybrid failure seeds
        are the request's seeds (the proxy rows routed to mining; else its report's failing rows): images, or text
        queries (``query_text``: a ``text`` row or a paired ``role: query`` row's caption) encoded as text in the same
        space.
        """
        choice = self.resolved.method(Module.MINING)
        if choice.name != Method.HYBRID_MINING:
            return super().mine(request)
        policy = HybridMiningParams.parse(choice.with_params(request.policy).params)
        prompts = self.config["mining"]["prompts"]
        if policy.exploration_fraction > 0 and prompts is None:
            raise ValueError("Hybrid exploration requires config.mining.prompts")
        check = self.progress.check
        check()
        encoder = SigLIP2MiningEncoder(self.pack, self.pack.checkpoint)
        scorer = None
        if policy.exploration_fraction > 0:
            scorer = PasPromptScorer(encoder, SigLIP2PromptBank.parse(prompts))
        failing = request.seed_ids(self.pack.gap_analyzer)
        seeds = [row for row in request.proxy.rows if self.task.sample_id(row) in failing]
        queries = [self._mining_sample(row, request.proxy.images) for row in seeds if query_text(row) is None]
        texts = [self._text_query(row, query_text(row)) for row in seeds if query_text(row) is not None]
        pool = [self._mining_sample(row, request.pool.images) for row in request.pool.rows]
        excluded = frozenset(request.exclude)
        result = SigLIP2Miner(encoder, scorer).mine(
            ImageMiningRequest(pool=pool, failure_queries=queries,
                               exclusions=Exclusions(sample_ids=excluded)),
            policy, check, texts,
        )
        by_id = {self.task.sample_id(row): row for row in request.pool.rows}
        return {
            **result.model_dump(mode="json"),
            "embedding_space": encoder.embedding_space,
            "query_sample_ids": sorted(failing),
            "excluded_sample_ids": sorted(excluded),
            "rows": [by_id[match.sample_id] for match in result.matches],
        }


def main(argv: Sequence[str] | None = None) -> None:
    """Command line for ``embed`` or ``mine`` (named first; KHAI's shared flow); prints the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in {"embed", "mine"}:
        raise SystemExit("usage: enhance.py {embed|mine} [options]")
    operation_cli(PACK, argv[0], argv[1:])


if __name__ == "__main__":
    main()
