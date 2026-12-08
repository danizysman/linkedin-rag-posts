"""Pydantic schemas for V2 faceted counts across saved post metadata."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

FacetField = Literal["tags", "user_tags", "collections", "author_name_norm", "content_type"]

FACET_FIELDS: tuple[FacetField, ...] = (
    "tags",
    "user_tags",
    "collections",
    "author_name_norm",
    "content_type",
)


class FacetValueCount(BaseModel):
    """Single facet bucket value and its matching post count."""

    value: str
    count: int


class FacetsResponse(BaseModel):
    """Faceted counts across requested fields paired with total matching posts."""

    total_matching: int
    facets: dict[FacetField, list[FacetValueCount]]
