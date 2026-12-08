"""Pydantic schemas and normalization helpers for V2 user post annotations."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

MAX_USER_NOTES_CHARS = 10_000
MAX_ANNOTATION_ITEMS = 50
MAX_ANNOTATION_ITEM_CHARS = 64

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_kebab_label(raw: str) -> str:
    """Normalize a tag or collection label into lowercase kebab-case."""
    decomposed = unicodedata.normalize("NFKD", raw)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM_RE.sub("-", ascii_folded.strip().lower()).strip("-")


def normalize_label_list(
    values: list[str],
    *,
    field_name: str,
    max_items: int | None = MAX_ANNOTATION_ITEMS,
    max_item_chars: int = MAX_ANNOTATION_ITEM_CHARS,
) -> list[str]:
    """Normalize, deduplicate, and enforce length/count caps on a label list."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in values:
        item = normalize_kebab_label(raw)
        if not item:
            continue
        if len(item) > max_item_chars:
            raise ValueError(
                f"{field_name} items must be at most {max_item_chars} characters (got {len(item)})."
            )
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    if max_items is not None and len(normalized) > max_items:
        raise ValueError(
            f"{field_name} may contain at most {max_items} items (got {len(normalized)})."
        )
    return normalized


class AnnotationUpdateRequest(BaseModel):
    """Partial mutation payload for user-owned post annotations."""

    user_tags: list[str] | None = None
    add_tags: list[str] | None = None
    remove_tags: list[str] | None = None
    user_notes: str | None = Field(default=None, max_length=MAX_USER_NOTES_CHARS)
    collections: list[str] | None = None
    is_read: bool | None = None
    is_starred: bool | None = None

    @field_validator("user_tags", "collections", mode="after")
    @classmethod
    def _validate_bounded_labels(
        cls,
        value: list[str] | None,
        info: ValidationInfo,
    ) -> list[str] | None:
        if value is None:
            return None
        return normalize_label_list(
            value,
            field_name=info.field_name or "labels",
            max_items=MAX_ANNOTATION_ITEMS,
            max_item_chars=MAX_ANNOTATION_ITEM_CHARS,
        )

    @field_validator("add_tags", "remove_tags", mode="after")
    @classmethod
    def _validate_tag_operations(
        cls,
        value: list[str] | None,
        info: ValidationInfo,
    ) -> list[str] | None:
        if value is None:
            return None
        return normalize_label_list(
            value,
            field_name=info.field_name or "tags",
            max_items=None,
            max_item_chars=MAX_ANNOTATION_ITEM_CHARS,
        )


class PostAnnotationsResponse(BaseModel):
    """Merged user-owned annotation state returned after mutation."""

    post_urn: str
    user_tags: list[str] = Field(default_factory=list)
    user_notes: str = ""
    collections: list[str] = Field(default_factory=list)
    is_read: bool = False
    is_starred: bool = False
    annotated_at: int


class AnnotationEvent(BaseModel):
    """Append-only JSONL audit event written to GCS annotations/events.jsonl."""

    event_type: Literal["annotation_updated"] = "annotation_updated"
    post_urn: str
    annotated_at: int
    user_tags: list[str] = Field(default_factory=list)
    user_notes: str = ""
    collections: list[str] = Field(default_factory=list)
    is_read: bool = False
    is_starred: bool = False
    changes: dict[str, Any] = Field(default_factory=dict)
