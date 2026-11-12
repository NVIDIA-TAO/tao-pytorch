# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Released model variants: fixed facts shared by configuration and catalog metadata."""

from collections.abc import Iterator
from typing import Any, Generic, TypeVar

from pydantic import Field, GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

from khai.core.cv.schema.common import Document, Positive, Text


class ModelVariant(Document):
    """A released checkpoint of a model family: fixed facts, not tunable settings."""

    id: Text
    image_size: Positive | None = Field(
        default=None,
        description="Native input resolution; null for dynamic-resolution (NaFlex-style) releases.",
    )

    @property
    def is_dynamic(self) -> bool:
        """Whether the release accepts any input resolution."""
        return self.image_size is None


VariantT = TypeVar("VariantT", bound=ModelVariant)


class VariantRegistry(Generic[VariantT]):
    """The supported variants of one model; usable directly as a Pydantic field constraint."""

    def __init__(self, *variants: VariantT) -> None:
        self._by_id = {variant.id: variant for variant in variants}
        if len(self._by_id) != len(variants):
            raise ValueError("Duplicate model variant id")

    def __getitem__(self, variant_id: str) -> VariantT:
        return self._by_id[variant_id]

    def __iter__(self) -> Iterator[VariantT]:
        return iter(self._by_id.values())

    def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.literal_schema(list(self._by_id))
