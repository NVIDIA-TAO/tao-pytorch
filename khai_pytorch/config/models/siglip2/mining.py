# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2/PAS prompt configuration for hybrid mining; no model execution."""

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document
from khai.core.cv.schema.methods.mining import UncertaintyPolicy
from khai.core.cv.schema.mining import CanonicalText, PredictionSemantics


class SigLIP2PromptGroup(Document):
    """Concepts and equivalent prompts with explicitly declared prediction semantics."""

    name: CanonicalText = Field(description="Stable name of the concept group.")
    concepts: dict[CanonicalText, list[CanonicalText]] = Field(
        description="Concept names mapped to equivalent text prompts; duplicates are removed."
    )
    semantics: PredictionSemantics = Field(description="Exclusive classes or independent attributes.")

    @model_validator(mode="after")
    def normalize_concepts(self) -> "SigLIP2PromptGroup":
        """Validate concept semantics and canonicalize equivalent prompts deterministically."""
        minimum = 2 if self.semantics == PredictionSemantics.EXCLUSIVE else 1
        if len(self.concepts) < minimum:
            raise ValueError("Prompt group has too few concepts for its semantics")
        seen = set()
        concepts = {}
        for name, prompts in sorted(self.concepts.items()):
            if not prompts:
                raise ValueError("Each concept requires a sequence of nonempty prompts")
            values = sorted(set(prompts))
            if seen.intersection(values):
                raise ValueError("The same prompt cannot represent different concepts in a group")
            seen.update(values)
            concepts[name] = values
        object.__setattr__(self, "concepts", concepts)
        return self


class SigLIP2PromptBank(Document):
    """Explicit prompt groups, uncertainty weights and measured preprocessing-view identities."""

    groups: list[SigLIP2PromptGroup] = Field(
        min_length=1, description="Concept groups; the largest group uncertainty is retained per sample."
    )
    uncertainty: UncertaintyPolicy = Field(description="Temperature and weights for acquisition uncertainty.")
    view_names: tuple[CanonicalText, ...] = Field(
        description="Ordered identities of supplied preprocessing views; empty disables view comparison."
    )

    @model_validator(mode="after")
    def validate_groups_and_views(self) -> "SigLIP2PromptBank":
        """Validate unique groups and measured views, then order groups deterministically."""
        groups = sorted(self.groups, key=lambda group: group.name)
        if len({group.name for group in groups}) != len(groups):
            raise ValueError("Prompt group names must be unique and nonempty")
        if len(set(self.view_names)) != len(self.view_names) or len(self.view_names) == 1:
            raise ValueError("Supply zero or at least two uniquely identified views")
        if self.uncertainty.disagreement_weight > 0 and not self.view_names:
            raise ValueError("A positive disagreement weight requires measured views")
        object.__setattr__(self, "groups", groups)
        return self


class SigLIP2MiningConfig(Document):
    """Optional prompt acquisition settings; null keeps ordinary embedding mining independent."""

    prompts: SigLIP2PromptBank | None = Field(
        default=None, description="Prompt bank required only when hybrid uncertainty exploration is enabled."
    )
