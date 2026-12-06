"""MCP server exposing LinkedIn saved posts search, lookup, and RAG over stdio and HTTP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.db import DateField, get_point_by_urn, get_qdrant_client, hybrid_search
from src.rag import synthesize_answer, to_search_result

mcp = MCPServer("linkedin-saved-rag")


def _parse_after_date(after_date: str) -> int:
    """Parse YYYY-MM-DD as UTC start-of-day Unix epoch seconds."""
    cleaned = after_date.strip()
    try:
        dt = datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ValueError(f"Invalid after_date {after_date!r}: expected YYYY-MM-DD format.") from exc
    return int(dt.timestamp())


@mcp.tool()
def search_saved_posts(
    q: str,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    after_date: str | None = None,
    date_field: DateField = "posted_ts",
) -> list[dict[str, Any]]:
    """Search saved LinkedIn posts using hybrid dense + BM25 RRF retrieval."""
    effective_after_ts = after_ts
    if effective_after_ts is None and after_date is not None and after_date.strip():
        effective_after_ts = _parse_after_date(after_date)

    client = get_qdrant_client()
    points = hybrid_search(
        client=client,
        query=q,
        limit=limit,
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=effective_after_ts,
        before_ts=before_ts,
        date_field=date_field,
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
) -> dict[str, Any]:
    """Retrieve top-k saved LinkedIn posts and synthesize a cited answer."""
    client = get_qdrant_client()
    points = hybrid_search(
        client=client,
        query=query,
        limit=top_k,
        author_name=author_name,
        ai_tags=ai_tags,
    )
    sources = [to_search_result(pt) for pt in points]
    answer = synthesize_answer(query=query, sources=sources)
    return {
        "answer": answer,
        "sources": [src.model_dump() for src in sources],
    }


def main() -> None:
    """Run the MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
