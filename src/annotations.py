"""Shared mutation logic for V2 user-owned post annotations and GCS audit events."""

from __future__ import annotations

import time

from qdrant_client import QdrantClient

from src.db import (
    COLLECTION_NAME,
    extract_preserved_annotations,
    get_point_by_urn,
    get_qdrant_client,
    make_point_id,
)
from src.schemas.annotations import (
    MAX_ANNOTATION_ITEM_CHARS,
    MAX_ANNOTATION_ITEMS,
    MAX_USER_NOTES_CHARS,
    AnnotationEvent,
    AnnotationUpdateRequest,
    PostAnnotationsResponse,
    normalize_label_list,
)
from src.storage import ExportStorage, get_export_storage


class PostNotFoundError(LookupError):
    """Raised when the requested post_urn does not exist in Qdrant."""

    def __init__(self, post_urn: str) -> None:
        self.post_urn = post_urn
        super().__init__(f"Post {post_urn!r} not found.")


def _merge_tags(
    existing_tags: list[str],
    update: AnnotationUpdateRequest,
) -> list[str]:
    """Apply replacement (user_tags) followed by add_tags and remove_tags set operations."""
    if update.user_tags is not None:
        merged = list(update.user_tags)
    else:
        merged = normalize_label_list(
            existing_tags,
            field_name="user_tags",
            max_items=None,
            max_item_chars=MAX_ANNOTATION_ITEM_CHARS,
        )

    if update.add_tags:
        seen = set(merged)
        for tag in update.add_tags:
            if tag not in seen:
                seen.add(tag)
                merged.append(tag)

    if update.remove_tags:
        to_remove = set(update.remove_tags)
        merged = [tag for tag in merged if tag not in to_remove]

    if len(merged) > MAX_ANNOTATION_ITEMS:
        raise ValueError(
            f"user_tags may contain at most {MAX_ANNOTATION_ITEMS} items (got {len(merged)})."
        )
    return merged


def update_post_annotations(
    post_urn: str,
    update: AnnotationUpdateRequest | None = None,
    *,
    client: QdrantClient | None = None,
    storage: ExportStorage | None = None,
    collection_name: str = COLLECTION_NAME,
    now_ts: int | None = None,
) -> PostAnnotationsResponse:
    """Update user-owned annotation fields in Qdrant and append a GCS JSONL audit event."""
    canonical_urn = post_urn.strip()
    if not canonical_urn:
        raise PostNotFoundError(canonical_urn)

    qdrant = client or get_qdrant_client()
    existing_payload = get_point_by_urn(
        qdrant,
        canonical_urn,
        collection_name=collection_name,
    )
    if existing_payload is None:
        raise PostNotFoundError(canonical_urn)

    mutation = update or AnnotationUpdateRequest()
    existing = extract_preserved_annotations(existing_payload)

    merged_tags = _merge_tags(existing["user_tags"], mutation)
    if mutation.collections is not None:
        merged_collections = list(mutation.collections)
    else:
        merged_collections = normalize_label_list(
            existing["collections"],
            field_name="collections",
            max_items=MAX_ANNOTATION_ITEMS,
            max_item_chars=MAX_ANNOTATION_ITEM_CHARS,
        )

    merged_notes = (
        mutation.user_notes if mutation.user_notes is not None else existing["user_notes"]
    )
    if len(merged_notes) > MAX_USER_NOTES_CHARS:
        raise ValueError(
            f"user_notes must be at most {MAX_USER_NOTES_CHARS} characters "
            f"(got {len(merged_notes)})."
        )

    merged_is_read = mutation.is_read if mutation.is_read is not None else existing["is_read"]
    merged_is_starred = (
        mutation.is_starred if mutation.is_starred is not None else existing["is_starred"]
    )
    annotated_at = now_ts if now_ts is not None else int(time.time())

    user_payload = {
        "user_tags": merged_tags,
        "user_notes": merged_notes,
        "collections": merged_collections,
        "is_read": merged_is_read,
        "is_starred": merged_is_starred,
        "annotated_at": annotated_at,
    }
    qdrant.set_payload(
        collection_name=collection_name,
        payload=user_payload,
        points=[make_point_id(canonical_urn)],
    )

    audit_storage = storage or get_export_storage()
    event = AnnotationEvent(
        post_urn=canonical_urn,
        annotated_at=annotated_at,
        user_tags=merged_tags,
        user_notes=merged_notes,
        collections=merged_collections,
        is_read=merged_is_read,
        is_starred=merged_is_starred,
        changes=mutation.model_dump(exclude_none=True),
    )
    audit_storage.append_annotation_event(event)

    return PostAnnotationsResponse(post_urn=canonical_urn, **user_payload)
