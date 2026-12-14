"""Server-side Qdrant payload filter builder for Hybrid RAG (SPEC §4.1, §4.2)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

from qdrant_client import models

DocType = Literal["manual", "policy", "faq"]

_MODEL_CODE_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,63}$")
_SEPARATOR_RE = re.compile(r"[\s_]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")


def normalize_product_model(raw: str) -> str:
    """Normalize a product model identifier to canonical uppercase hyphenated form.

    Examples:
        - ``"nova-x1-pro"`` -> ``"NOVA-X1-PRO"``
        - ``"Nova X1 Pro"`` -> ``"NOVA-X1-PRO"``
        - ``"all"`` -> ``"ALL"``
    """
    if not isinstance(raw, str):
        raise ValueError("product_model must be a string")
    normalized = unicodedata.normalize("NFKC", raw).strip().upper()
    normalized = _SEPARATOR_RE.sub("-", normalized)
    normalized = _MULTI_HYPHEN_RE.sub("-", normalized).strip("-")
    if not normalized or not _MODEL_CODE_RE.match(normalized):
        raise ValueError(f"Invalid product_model identifier: {raw!r}")
    return normalized


def validate_as_of(as_of: Any) -> int:
    """Validate fixed query timestamp ``as_of`` as a non-negative UTC epoch second."""
    if not isinstance(as_of, int) or isinstance(as_of, bool):
        raise ValueError("as_of must be an integer UTC epoch second, not boolean")
    if as_of < 0:
        raise ValueError(f"as_of must be >= 0, got {as_of}")
    return as_of


@dataclass(frozen=True, slots=True)
class KnowledgeFilterSpec:
    """Normalized server-side filter specification for a single knowledge query."""

    as_of: int
    target_model: str | None = None
    doc_type: DocType | None = None

    def __post_init__(self) -> None:
        validate_as_of(self.as_of)
        if self.target_model is not None:
            normalized = normalize_product_model(self.target_model)
            object.__setattr__(self, "target_model", normalized)
        if self.doc_type is not None and self.doc_type not in ("manual", "policy", "faq"):
            raise ValueError(f"Unsupported doc_type: {self.doc_type!r}")

    @property
    def allowed_product_models(self) -> tuple[str, ...] | None:
        """Return allowed ``product_model`` payload values when model scoping is active."""
        if self.target_model is None:
            return None
        if self.target_model == "ALL":
            return ("ALL",)
        return (self.target_model, "ALL")

    def to_qdrant_filter(self) -> models.Filter:
        """Build the unified Qdrant ``models.Filter`` for both dense and sparse prefetches."""
        must: list[models.Condition] = [
            models.FieldCondition(
                key="status",
                match=models.MatchValue(value="published"),
            ),
            models.FieldCondition(
                key="effective_from",
                range=models.Range(lte=self.as_of),
            ),
            # Half-open upper bound: (effective_to IS NULL/absent OR as_of < effective_to).
            # Include both IsNullCondition and IsEmptyCondition because Qdrant set_payload
            # removes keys set to None (JSON Merge Patch), while upsert stores explicit null.
            models.Filter(
                should=[
                    models.IsNullCondition(
                        is_null=models.PayloadField(key="effective_to"),
                    ),
                    models.IsEmptyCondition(
                        is_empty=models.PayloadField(key="effective_to"),
                    ),
                    models.FieldCondition(
                        key="effective_to",
                        range=models.Range(gt=self.as_of),
                    ),
                ]
            ),
        ]

        allowed_models = self.allowed_product_models
        if allowed_models is not None:
            must.append(
                models.FieldCondition(
                    key="product_model",
                    match=models.MatchAny(any=list(allowed_models)),
                )
            )

        if self.doc_type is not None:
            must.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(value=self.doc_type),
                )
            )

        return models.Filter(must=must)


def build_knowledge_filter(
    *,
    as_of: int,
    target_model: str | None = None,
    doc_type: DocType | None = None,
    policy_only: bool = False,
) -> tuple[KnowledgeFilterSpec, models.Filter]:
    """Validate server-side filter inputs and return ``(spec, unified_filter)``.

    The returned ``models.Filter`` instance must be passed unchanged to BOTH
    dense and sparse ``Prefetch`` queries in ``client.query_points``.
    """
    validated_as_of = validate_as_of(as_of)
    effective_doc_type = doc_type
    if policy_only:
        if doc_type is not None and doc_type != "policy":
            raise ValueError(f"policy_only=True conflicts with doc_type={doc_type!r}")
        effective_doc_type = "policy"

    spec = KnowledgeFilterSpec(
        as_of=validated_as_of,
        target_model=target_model,
        doc_type=effective_doc_type,
    )
    return spec, spec.to_qdrant_filter()


__all__ = [
    "DocType",
    "KnowledgeFilterSpec",
    "build_knowledge_filter",
    "normalize_product_model",
    "validate_as_of",
]
