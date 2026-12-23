# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""embedding.retrieval.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

A gallery item is relevant to a query when both have the same identity. PAS rows carry metadata instead (the query's
``text_attr_values`` and ``text_accessory_ids``, the image's ``image_attr_values`` and ``image_accessory_ids``): a query
whose row has ``text_attr_values``, scored against a gallery whose rows all have ``image_attr_values``, takes the PAS
relevance (``scalar_plus_accessories``): every non-negative query attribute equals the image's, and every positive
query accessory id is among the image's (zero pads). When every row names its source ``dataset`` and the gallery
carries PAS metadata, each query is ranked only against its own dataset's gallery, as TAO's PAS evaluation does (a
merged gallery would make the other datasets' images distractors, or positives when their attributes match). As in
TAO, a PAS caption asked by several query rows of one dataset and query type is one query: its first row is measured
against the images relevant to any of those rows' attributes, and the others are not evaluable (``duplicate_of``).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from khai.op.api import Record, Scorer, ScoringContext, task_profile_of

from khai_pytorch.scoring.common import mean

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/embedding/retrieval.yaml

DEFAULT_ROLE = TASK_PROFILE.protocol_params["default_role"]   # a row without a role is a query and a gallery item
GALLERY_ROLES = TASK_PROFILE.protocol_params["gallery_roles"]
RECALL_DEPTH = TASK_PROFILE.protocol_params["recall_depth"]   # recall_at_5: a relevant item among this many nearest neighbours
TRACE_DEPTH = "trace_depth"   # scoring option: how many ranked ids per query the measurement also carries (0: none)
DATASET = "dataset"   # a PAS row's source dataset: its queries rank only that dataset's gallery


def _role(row: Record) -> str:
    """A row's retrieval role (``query``, ``gallery`` or ``both``); ``DEFAULT_ROLE`` when it names none."""
    return row.get("role", DEFAULT_ROLE)


def _source_datasets(rows: Sequence[Record]) -> list[list[int]] | None:
    """The row indexes of each source dataset, in first-seen order, when every row names its ``dataset`` and every
    gallery row carries PAS metadata (``image_attr_values``); None otherwise (one gallery of every row).
    """
    if not rows or any(DATASET not in row for row in rows):
        return None
    if any(_role(row) in GALLERY_ROLES and "image_attr_values" not in row for row in rows):
        return None
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(str(row[DATASET]), []).append(index)
    return list(groups.values())


def _caption_queries(rows: Sequence[Record]) -> dict[int, list[int]]:
    """The PAS query rows that ask one caption (same ``dataset``, ``query_type`` and ``caption``), by the first of them,
    in row order: TAO's unit of a query. Rows without a ``caption`` are queries of their own."""
    asking: dict[tuple[Any, Any, str], list[int]] = {}
    for index, row in enumerate(rows):
        if _role(row) != "gallery" and "text_attr_values" in row and "caption" in row:
            key = (row.get(DATASET), row.get("query_type"), str(row["caption"]))
            asking.setdefault(key, []).append(index)
    return {group[0]: group for group in asking.values()}


def _unit_embeddings(predictions: Sequence[Record]) -> np.ndarray:
    """The predicted embeddings as rows of unit length; raises ValueError for a non-finite or zero vector."""
    vectors = np.stack([np.asarray(p["embedding"], dtype=np.float64) for p in predictions])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise ValueError("Embeddings must be finite nonzero vectors")
    return vectors / norms


@dataclass(frozen=True)
class _Metadata:
    """The gallery's PAS metadata, one row per gallery item in gallery order: its image attributes and the accessory
    ids its image has (a row of the matrix by id).
    """

    attributes: np.ndarray
    accessories: np.ndarray

    @classmethod
    def of(cls, rows: Sequence[Record], members: np.ndarray) -> "_Metadata | None":
        """The metadata of the gallery ``members`` (row indexes, in gallery order), or None unless every gallery row
        carries ``image_attr_values`` of one width.
        """
        if not len(members) or any("image_attr_values" not in rows[i] for i in members):
            return None
        widths = {len(rows[i]["image_attr_values"]) for i in members}
        if len(widths) != 1:
            raise ValueError("Gallery rows must carry the same number of image attributes")
        ids = [[int(a) for a in rows[i].get("image_accessory_ids", ())] for i in members]
        if any(a < 0 for values in ids for a in values):
            raise ValueError("Accessory ids must be nonnegative")
        attributes = np.array([rows[i]["image_attr_values"] for i in members], dtype=np.int64)
        accessories = np.zeros((len(members), 1 + max((a for values in ids for a in values), default=0)), bool)
        for position, values in enumerate(ids):
            accessories[position, values] = True
        return cls(attributes, accessories)

    def relevant(self, query: Record) -> np.ndarray:
        """Which gallery items (by gallery position) are relevant to the PAS ``query`` row."""
        texts = np.asarray(query["text_attr_values"], dtype=np.int64)
        if texts.shape != (self.attributes.shape[1],):
            raise ValueError("A query must carry as many text attributes as the gallery has image attributes")
        needed = [int(a) for a in query.get("text_accessory_ids", ()) if int(a) != 0]
        if any(a < 0 for a in needed):
            raise ValueError("Accessory ids must be nonnegative")
        mask = ((texts < 0) | (texts == self.attributes)).all(axis=1)
        if needed:
            if max(needed) >= self.accessories.shape[1]:
                return np.zeros(len(mask), bool)  # an accessory no gallery image has
            mask &= self.accessories[:, needed].all(axis=1)
        return mask


@dataclass(frozen=True)
class _Gallery:
    """The gallery in sample id order (so a stable sort by score breaks ties by id): its row indexes, unit embeddings,
    identities and, for PAS rows, its metadata; and every row's unit embedding, to rank the gallery for.
    """

    rows: Sequence[Record]
    ids: list[str]
    vectors: np.ndarray
    members: np.ndarray
    embeddings: np.ndarray
    identities: np.ndarray
    metadata: "_Metadata | None" = None
    trace_depth: int = 0
    captions: "dict[int, list[int]] | None" = None   # PAS: a caption's first query row -> every row asking it

    @classmethod
    def of(cls, rows: Sequence[Record], ids: list[str], vectors: np.ndarray, trace_depth: int = 0) -> "_Gallery":
        """The gallery of ``rows`` (their ``ids`` and unit ``vectors``): the rows whose role is a gallery role;
        ``trace_depth``: how many ranked ids each measurement also names."""
        members = np.array(sorted((i for i, row in enumerate(rows) if _role(row) in GALLERY_ROLES), key=ids.__getitem__),
                           dtype=np.int64)
        identities = np.array([str(rows[i]["identity"]) for i in members], dtype=object)
        metadata = _Metadata.of(rows, members)
        return cls(rows, ids, vectors, members, vectors[members], identities, metadata, trace_depth,
                   _caption_queries(rows) if metadata is not None else None)

    def measure_all(self, block_scores: int) -> list[dict[str, Any]]:
        """One measurement per row, in row order: the rows that search are ranked against the gallery in blocks, so
        each block is one matrix product and one sort, holding at most about ``block_scores`` scores.
        """
        positions = {int(row): position for position, row in enumerate(self.members)}
        measured = {i: self.not_evaluable(i) for i, row in enumerate(self.rows) if _role(row) == "gallery"}
        for first, asking in (self.captions or {}).items():
            for duplicate in asking[1:]:
                measured[duplicate] = {**self.not_evaluable(duplicate), "duplicate_of": self.ids[first]}
        searches = [i for i in range(len(self.rows)) if i not in measured]
        size = max(1, block_scores // max(1, len(self.members)))
        for start in range(0, len(searches), size):
            block = searches[start:start + size]
            scores = self.vectors[block] @ self.embeddings.T
            ranks = np.argsort(-scores, axis=1, kind="stable")
            for query, row_scores, ranked in zip(block, scores, ranks):
                measured[query] = self.measure(query, row_scores, ranked, positions.get(query))
        return [measured[i] for i in range(len(self.rows))]

    def relevant(self, query: int) -> np.ndarray:
        """Which gallery items (by gallery position) are relevant to ``query``: by PAS metadata when the query row
        carries it and the gallery does, else by identity.
        """
        row = self.rows[query]
        if self.metadata is not None and "text_attr_values" in row:
            asking = (self.captions or {}).get(query, [query])
            return np.logical_or.reduce([self.metadata.relevant(self.rows[i]) for i in asking])
        return self.identities == str(row["identity"])

    def not_evaluable(self, query: int) -> dict[str, Any]:
        """The measurement of a gallery-only row or of a repeated PAS caption's other rows (its PAS metadata still
        checked, as for every row)."""
        self.relevant(query)
        row = self.rows[query]
        return {"sample_id": self.ids[query], "identity": str(row["identity"]), "evaluable": False}

    def measure(self, query: int, scores: np.ndarray, ranked: np.ndarray, own: int | None) -> dict[str, Any]:
        """One query's cosine ranking of the gallery (itself, at gallery position ``own``, excluded), from its
        ``scores`` against the gallery and the gallery positions ``ranked`` nearest first: AP, recall at 1 and 5, the
        margin and the nearest identity; ``evaluable`` is False for a query without a relevant item. With
        ``trace_depth`` it also names the ranking: ``top_ids`` (the nearest gallery items, nearest first) and
        ``gt_ids`` (the relevant items, in ranking order, so ``gt_ids[0]`` is the best-ranked correct answer).
        """
        row = self.rows[query]
        base = {"sample_id": self.ids[query], "identity": str(row["identity"])}
        relevant = self.relevant(query)
        if own is not None:
            relevant[own] = False
            ranked = ranked[ranked != own]
        count = int(relevant.sum())
        if not count:
            return {**base, "evaluable": False}
        hits = relevant[ranked]
        found = np.flatnonzero(hits).tolist()
        ap = sum((k + 1) / (position + 1) for k, position in enumerate(found)) / count
        ranked_scores = scores[ranked]
        negatives = ranked_scores[~hits]
        margin = float(ranked_scores[hits].max()) - float(negatives.max()) if negatives.size else None
        measurement = {**base, "evaluable": True, "average_precision": ap, "recall_at_1": bool(hits[0]),
                       "recall_at_5": bool(hits[:RECALL_DEPTH].any()), "margin": margin,
                       "nearest_identity": str(self.rows[self.members[ranked[0]]]["identity"])}
        if self.trace_depth:
            measurement["top_ids"] = [self.ids[self.members[j]] for j in ranked[:self.trace_depth]]
            measurement["gt_ids"] = [self.ids[self.members[j]] for j, hit in zip(ranked, hits) if hit][:self.trace_depth]
        return measurement


class RetrievalScorer(Scorer):
    """embedding.retrieval.v1: each query's cosine ranking of the gallery, scored by AP and recall."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """Refused: retrieval ranks each query against the whole gallery (``score_all``)."""
        raise ValueError("Retrieval ranks each query against the whole gallery; use score_all")

    def score_all(self, rows: Sequence[Record], predictions: Sequence[Record],
                  context: ScoringContext = _SCORING) -> list[dict[str, Any]]:
        """One measurement per row, in row order: each query ranked against the gallery (sample ids must be unique),
        in blocks of the Job's ``scoring.retrieval.block_scores``; PAS rows of several source datasets against their
        own dataset's gallery (``_source_datasets``).
        """
        ids = [self.sample_id(row) for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Retrieval needs unique sample ids")
        depth = self.options(context.options)[TRACE_DEPTH]
        block_scores = context.resolved.retrieval_block_scores()
        vectors = _unit_embeddings(predictions)
        groups = _source_datasets(rows) or [list(range(len(rows)))]
        measured: list[dict[str, Any]] = [{}] * len(rows)
        for members in groups:
            gallery = _Gallery.of([rows[i] for i in members], [ids[i] for i in members], vectors[members], depth)
            for index, measurement in zip(members, gallery.measure_all(block_scores)):
                measured[index] = measurement
        return measured

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``retrieval_map``, ``recall_at_1`` and ``recall_at_5`` over the evaluable queries (at least one)."""
        evaluable = [m for m in measurements if m.get("evaluable")]
        if not evaluable:
            raise ValueError("No query has a relevant gallery item")
        return {"retrieval_map": mean(m["average_precision"] for m in evaluable),
                "recall_at_1": mean(m["recall_at_1"] for m in evaluable),
                "recall_at_5": mean(m["recall_at_5"] for m in evaluable)}
