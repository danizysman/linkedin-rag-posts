"""MCP server exposing LinkedIn saved posts search, lookup, and RAG over stdio and HTTP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.analytics import SnapshotNotFoundError, query_library_analytics
from src.annotations import PostNotFoundError, update_post_annotations
from src.db import (
    DateField,
    FilterMode,
    SortField,
    get_facets,
    get_point_by_urn,
    get_qdrant_client,
    search_posts,
)
from src.rag import synthesize_answer, to_search_result
from src.schemas import AnalyticsMetric, AnnotationUpdateRequest, FacetField
from src.storage import get_export_storage

mcp = MCPServer("linkedin-saved-rag")


def _parse_after_date(after_date: str) -> int:
    """Parse YYYY-MM-DD as UTC start-of-day Unix epoch seconds."""
    cleaned = after_date.strip()
    try:
        dt = datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ValueError(f"Invalid after_date {after_date!r}: expected YYYY-MM-DD format.") from exc
    return int(dt.timestamp())


def _resolve_after_ts(after_ts: int | None, after_date: str | None) -> int | None:
    """Prefer explicit after_ts, else parse a non-blank after_date."""
    if after_ts is None and after_date is not None and after_date.strip():
        return _parse_after_date(after_date)
    return after_ts


def _validate_positive_bound(value: int, name: str, max_value: int) -> int:
    """Ensure integer tool bounds stay within [1, max_value]."""
    if value < 1 or value > max_value:
        raise ValueError(f"{name} must be between 1 and {max_value}, got {value}.")
    return value


@mcp.tool()
def search_saved_posts(
    q: str | None = None,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    after_date: str | None = None,
    date_field: DateField = "posted_ts",
    sort_by: SortField = "relevance",
    user_tags: list[str] | None = None,
    filter_mode: FilterMode = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
) -> list[dict[str, Any]]:
    """Search or browse saved LinkedIn posts.

    `q` is optional: omit it to list posts matching the filters newest-first (e.g. the
    latest post by an author: author_name="...", limit=1). `author_name` matching ignores
    case, accents, emojis, and extra name parts. `sort_by` is "relevance" (hybrid dense +
    BM25 RRF) or a timestamp field ("posted_ts", "saved_ts", "ingested_at") to order
    results newest-first. Supports V2 filters (`user_tags` with `filter_mode="any"|"all"`,
    `collections`, `is_read`, `is_starred`, `content_type`) and `group_by_author=True`
    to cap results to one post per author.
    """
    bounded_limit = _validate_positive_bound(limit, "limit", 50)
    client = get_qdrant_client()
    points = search_posts(
        client=client,
        query=q,
        limit=bounded_limit,
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=_resolve_after_ts(after_ts, after_date),
        before_ts=before_ts,
        date_field=date_field,
        sort_by=sort_by,
        user_tags=user_tags,
        filter_mode=filter_mode,
        collections=collections,
        is_read=is_read,
        is_starred=is_starred,
        content_type=content_type,
        group_by_author=group_by_author,
    )
    return [to_search_result(pt).model_dump() for pt in points]


@mcp.tool()
def get_saved_post(post_urn: str) -> dict[str, Any]:
    """Fetch the full stored payload for a single saved LinkedIn post by its URN."""
    canonical_urn = post_urn.strip()
    client = get_qdrant_client()
    payload = get_point_by_urn(client, canonical_urn)
    if payload is None:
        return {"error": "not_found", "post_urn": canonical_urn}
    return payload


@mcp.tool()
def ask_saved_posts(
    query: str,
    top_k: int = 5,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    after_date: str | None = None,
    date_field: DateField = "posted_ts",
    sort_by: SortField = "relevance",
    user_tags: list[str] | None = None,
    filter_mode: FilterMode = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
) -> dict[str, Any]:
    """Retrieve top-k saved LinkedIn posts and synthesize a cited answer.

    Supports the same author, tag, annotation, date-range, grouping, and sort options
    as search_saved_posts.
    """
    bounded_top_k = _validate_positive_bound(top_k, "top_k", 20)
    client = get_qdrant_client()
    points = search_posts(
        client=client,
        query=query,
        limit=bounded_top_k,
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=_resolve_after_ts(after_ts, after_date),
        before_ts=before_ts,
        date_field=date_field,
        sort_by=sort_by,
        user_tags=user_tags,
        filter_mode=filter_mode,
        collections=collections,
        is_read=is_read,
        is_starred=is_starred,
        content_type=content_type,
        group_by_author=group_by_author,
    )
    sources = [to_search_result(pt) for pt in points]
    answer = synthesize_answer(query=query, sources=sources)
    return {
        "answer": answer,
        "sources": [src.model_dump() for src in sources],
    }


@mcp.tool()
def list_facets(
    field: FacetField,
    limit: int = 25,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    collection: str | None = None,
    posted_after: int | None = None,
    posted_before: int | None = None,
) -> dict[str, Any]:
    """List top facet values and post counts for a metadata field, optionally scoped by filters."""
    bounded_limit = _validate_positive_bound(limit, "limit", 100)
    client = get_qdrant_client()
    result = get_facets(
        client=client,
        fields=(field,),
        limit=bounded_limit,
        is_read=is_read,
        is_starred=is_starred,
        collection=collection,
        posted_after=posted_after,
        posted_before=posted_before,
    )
    return result.model_dump()


@mcp.tool()
def annotate_post(
    post_urn: str,
    user_tags: list[str] | None = None,
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    user_notes: str | None = None,
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
) -> dict[str, Any]:
    """Update user-owned tags, notes, collections, or read/star flags on a saved post."""
    update = AnnotationUpdateRequest(
        user_tags=user_tags,
        add_tags=add_tags,
        remove_tags=remove_tags,
        user_notes=user_notes,
        collections=collections,
        is_read=is_read,
        is_starred=is_starred,
    )
    client = get_qdrant_client()
    storage = get_export_storage()
    try:
        result = update_post_annotations(
            post_urn,
            update,
            client=client,
            storage=storage,
        )
    except PostNotFoundError:
        return {"error": "not_found", "post_urn": post_urn.strip()}
    return result.model_dump()


@mcp.tool()
def get_library_analytics(
    metric: AnalyticsMetric = "overview",
) -> dict[str, Any]:
    """Run a bounded read-only DuckDB rollup over the compacted posts.parquet snapshot.

    `metric` selects one of: "overview" (annotation coverage totals), "saves_by_month"
    (monthly ingestion and original post volume), "unread_backlog" (unread vs. read counts
    by top AI and user tags), or "top_authors" (top 25 authors by saved posts and starred ratio).
    """
    storage = get_export_storage()
    try:
        return query_library_analytics(metric, storage=storage)
    except SnapshotNotFoundError as exc:
        return {"error": "snapshot_not_found", "detail": str(exc)}


def main() -> None:
    """Run the MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
