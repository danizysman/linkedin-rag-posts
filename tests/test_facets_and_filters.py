"""Tests for V2 faceted counts, extended hybrid filters, author grouping, REST, and MCP parity."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from src.db import (
    COLLECTION_NAME,
    build_filter,
    ensure_collection,
    get_facets,
    make_point_id,
    search_posts,
)
from src.main import app
from src.mcp_server import ask_saved_posts, list_facets, search_saved_posts


class _Vec:
    def __init__(self, data: list[float] | list[int]) -> None:
        self._data = data

    def tolist(self) -> list[float] | list[int]:
        return list(self._data)


class _FakeDenseModel:
    def query_embed(self, _query: str) -> list[_Vec]:
        return [_Vec([1.0, 0.0, *([0.0] * 382)])]


class _FakeSparseModel:
    def query_embed(self, _query: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(indices=_Vec([1, 2]), values=_Vec([1.0, 0.5]))]


@contextmanager
def _fake_embed_models() -> Iterator[None]:
    with (
        patch("src.db.get_dense_model", return_value=_FakeDenseModel()),
        patch("src.db.get_sparse_model", return_value=_FakeSparseModel()),
    ):
        yield


@contextmanager
def _api_client(
    qdrant: QdrantClient,
    mock_genai: MagicMock | None = None,
) -> Iterator[TestClient]:
    fake_dense = _FakeDenseModel()
    fake_sparse = _FakeSparseModel()
    genai_client = mock_genai or MagicMock()
    patches = [
        patch("src.main.get_qdrant_client", return_value=qdrant),
        patch("src.main.ensure_collection"),
        patch("src.main.get_dense_model", return_value=fake_dense),
        patch("src.main.get_sparse_model", return_value=fake_sparse),
        patch("src.db.get_dense_model", return_value=fake_dense),
        patch("src.db.get_sparse_model", return_value=fake_sparse),
        patch("src.main.get_genai_client", return_value=genai_client),
        patch("src.mcp_server.get_qdrant_client", return_value=qdrant),
        patch("src.mcp_server.synthesize_answer", return_value="Synthesized answer."),
    ]
    for p in patches:
        p.start()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        for p in reversed(patches):
            p.stop()


def _seed_library() -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, COLLECTION_NAME)
    rows: list[tuple[str, dict[str, Any], list[float], list[float]]] = [
        (
            "urn:li:activity:1",
            {
                "post_urn": "urn:li:activity:1",
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:1",
                "author_name": "Alice",
                "author_name_norm": "alice",
                "post_text": "Hybrid RRF evals part 1",
                "ai_tags": ["llm-evals", "rag"],
                "ai_summary": "Alice evals 1.",
                "user_tags": ["must-read", "evals"],
                "collections": ["architecture-refs"],
                "is_read": False,
                "is_starred": True,
                "content_type": "post",
                "posted_ts": 1_700_000_100,
                "ingested_at": 1_700_001_000,
            },
            [1.0, 0.0, *([0.0] * 382)],
            [2.0, 1.0],
        ),
        (
            "urn:li:activity:2",
            {
                "post_urn": "urn:li:activity:2",
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:2",
                "author_name": "Alice",
                "author_name_norm": "alice",
                "post_text": "Hybrid RRF evals part 2",
                "ai_tags": ["llm-evals", "agents"],
                "ai_summary": "Alice evals 2.",
                "user_tags": ["evals"],
                "collections": ["architecture-refs", "weekly-reading"],
                "is_read": True,
                "is_starred": True,
                "content_type": "document",
                "posted_ts": 1_700_000_200,
                "ingested_at": 1_700_001_000,
            },
            [0.98, 0.02, *([0.0] * 382)],
            [1.8, 0.9],
        ),
        (
            "urn:li:activity:3",
            {
                "post_urn": "urn:li:activity:3",
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:3",
                "author_name": "Alice",
                "author_name_norm": "alice",
                "post_text": "Hybrid RRF evals part 3",
                "ai_tags": ["agents"],
                "ai_summary": "Alice evals 3.",
                "user_tags": ["deep-dive"],
                "collections": ["weekly-reading"],
                "is_read": False,
                "is_starred": False,
                "content_type": "post",
                "posted_ts": 1_700_000_300,
                "ingested_at": 1_700_001_000,
            },
            [0.95, 0.05, *([0.0] * 382)],
            [1.6, 0.8],
        ),
        (
            "urn:li:activity:4",
            {
                "post_urn": "urn:li:activity:4",
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:4",
                "author_name": "Bob",
                "author_name_norm": "bob",
                "post_text": "Hybrid RRF for DuckDB analytics",
                "ai_tags": ["llm-evals"],
                "ai_summary": "Bob analytics.",
                "user_tags": ["must-read", "evals"],
                "collections": ["architecture-refs"],
                "is_read": False,
                "is_starred": False,
                "content_type": "article",
                "posted_ts": 1_700_000_250,
                "ingested_at": 1_700_001_000,
            },
            [0.85, 0.15, *([0.0] * 382)],
            [0.6, 0.3],
        ),
        (
            "urn:li:activity:5",
            {
                "post_urn": "urn:li:activity:5",
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:5",
                "author_name": "Carol",
                "author_name_norm": "carol",
                "post_text": "Undated video walkthrough",
                "ai_tags": ["agents"],
                "ai_summary": "Carol video.",
                "user_tags": ["must-read"],
                "collections": [],
                "is_read": True,
                "is_starred": False,
                "content_type": "video",
                "posted_ts": None,
                "ingested_at": 1_700_001_000,
            },
            [0.7, 0.3, *([0.0] * 382)],
            [0.3, 0.1],
        ),
    ]
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=make_point_id(urn),
                vector={
                    "dense": dense_vec,
                    "sparse": models.SparseVector(indices=[1, 2], values=sparse_vals),
                },
                payload=payload,
            )
            for urn, payload, dense_vec, sparse_vals in rows
        ],
    )
    return qdrant


def test_get_facets_unfiltered_and_filtered_scoping() -> None:
    qdrant = _seed_library()

    unfiltered = get_facets(qdrant, limit=10)
    assert unfiltered.total_matching == 5
    assert set(unfiltered.facets.keys()) == {
        "tags",
        "user_tags",
        "collections",
        "author_name_norm",
        "content_type",
    }
    assert [(h.value, h.count) for h in unfiltered.facets["tags"]] == [
        ("agents", 3),
        ("llm-evals", 3),
        ("rag", 1),
    ]
    assert [(h.value, h.count) for h in unfiltered.facets["user_tags"]] == [
        ("evals", 3),
        ("must-read", 3),
        ("deep-dive", 1),
    ]
    assert [(h.value, h.count) for h in unfiltered.facets["collections"]] == [
        ("architecture-refs", 3),
        ("weekly-reading", 2),
    ]
    assert [(h.value, h.count) for h in unfiltered.facets["author_name_norm"]] == [
        ("alice", 3),
        ("bob", 1),
        ("carol", 1),
    ]
    assert [(h.value, h.count) for h in unfiltered.facets["content_type"]] == [
        ("post", 2),
        ("article", 1),
        ("document", 1),
        ("video", 1),
    ]

    # Scoped by is_read=False and collection="architecture-refs"
    scoped = get_facets(
        qdrant,
        is_read=False,
        collection=" Architecture-Refs ",
        posted_after=1_700_000_050,
        posted_before=1_700_000_260,
    )
    assert scoped.total_matching == 2  # activity:1 (alice) and activity:4 (bob)
    assert [(h.value, h.count) for h in scoped.facets["author_name_norm"]] == [
        ("alice", 1),
        ("bob", 1),
    ]
    assert [(h.value, h.count) for h in scoped.facets["user_tags"]] == [
        ("evals", 2),
        ("must-read", 2),
    ]

    # Scoped by is_starred=True
    starred = get_facets(qdrant, is_starred=True)
    assert starred.total_matching == 2
    assert [(h.value, h.count) for h in starred.facets["author_name_norm"]] == [("alice", 2)]


def test_get_facets_validation_errors() -> None:
    qdrant = _seed_library()
    with pytest.raises(ValueError, match="limit must be at least 1"):
        get_facets(qdrant, limit=0)
    with pytest.raises(ValueError, match="Unsupported facet field"):
        get_facets(qdrant, fields=("unknown",))  # type: ignore[arg-type]


def test_build_filter_user_tags_any_vs_all_and_v2_predicates() -> None:
    any_filter = build_filter(user_tags=[" Must-Read ", "EVALS", "must-read"], filter_mode="any")
    assert any_filter is not None
    assert any_filter.must == [
        models.FieldCondition(
            key="user_tags",
            match=models.MatchAny(any=["must-read", "evals"]),
        )
    ]

    all_filter = build_filter(user_tags=["must-read", "evals"], filter_mode="all")
    assert all_filter is not None
    assert all_filter.must == [
        models.FieldCondition(key="user_tags", match=models.MatchValue(value="must-read")),
        models.FieldCondition(key="user_tags", match=models.MatchValue(value="evals")),
    ]

    combined = build_filter(
        collections=["Architecture-Refs"],
        is_read=False,
        is_starred=True,
        content_type="Document",
    )
    assert combined is not None
    assert combined.must == [
        models.FieldCondition(
            key="collections",
            match=models.MatchAny(any=["architecture-refs"]),
        ),
        models.FieldCondition(key="is_read", match=models.MatchValue(value=False)),
        models.FieldCondition(key="is_starred", match=models.MatchValue(value=True)),
        models.FieldCondition(key="content_type", match=models.MatchValue(value="document")),
    ]

    with pytest.raises(ValueError, match="Unsupported filter_mode"):
        build_filter(user_tags=["evals"], filter_mode="xor")  # type: ignore[arg-type]


def test_extended_filters_query_execution_any_vs_all_and_predicates() -> None:
    qdrant = _seed_library()

    with _fake_embed_models():
        any_hits = search_posts(
            qdrant,
            query="Hybrid RRF",
            user_tags=["must-read", "evals"],
            filter_mode="any",
            limit=10,
        )
        assert {pt.payload["post_urn"] for pt in any_hits} == {
            "urn:li:activity:1",
            "urn:li:activity:2",
            "urn:li:activity:4",
            "urn:li:activity:5",
        }

        all_hits = search_posts(
            qdrant,
            query="Hybrid RRF",
            user_tags=["must-read", "evals"],
            filter_mode="all",
            limit=10,
        )
        assert {pt.payload["post_urn"] for pt in all_hits} == {
            "urn:li:activity:1",
            "urn:li:activity:4",
        }

        filtered = search_posts(
            qdrant,
            query="Hybrid RRF",
            collections=["architecture-refs"],
            is_read=True,
            is_starred=True,
            content_type="document",
            limit=10,
        )
        assert [pt.payload["post_urn"] for pt in filtered] == ["urn:li:activity:2"]


def test_group_by_author_routes_through_query_points_groups() -> None:
    qdrant = _seed_library()

    with _fake_embed_models():
        ungrouped = search_posts(qdrant, query="Hybrid RRF", limit=3, group_by_author=False)
        assert [pt.payload["post_urn"] for pt in ungrouped] == [
            "urn:li:activity:1",
            "urn:li:activity:2",
            "urn:li:activity:3",
        ]

        with patch.object(
            qdrant,
            "query_points_groups",
            wraps=qdrant.query_points_groups,
        ) as spy_groups:
            grouped = search_posts(qdrant, query="Hybrid RRF", limit=3, group_by_author=True)

        spy_groups.assert_called_once()
        call_kwargs = spy_groups.call_args.kwargs
        assert call_kwargs["group_by"] == "author_name_norm"
        assert call_kwargs["group_size"] == 1
        assert [pt.payload["post_urn"] for pt in grouped] == [
            "urn:li:activity:1",
            "urn:li:activity:4",
            "urn:li:activity:5",
        ]
        authors = [pt.payload["author_name_norm"] for pt in grouped]
        assert len(authors) == len(set(authors))

    # Browse mode (no query) with group_by_author=True returns newest per author + undated
    browse_grouped = search_posts(qdrant, limit=3, group_by_author=True)
    assert [pt.payload["post_urn"] for pt in browse_grouped] == [
        "urn:li:activity:3",
        "urn:li:activity:4",
        "urn:li:activity:5",
    ]


def test_browse_grouped_fallback_when_order_by_fails() -> None:
    qdrant = _seed_library()
    with patch.object(qdrant, "query_points_groups", side_effect=RuntimeError("no index")):
        results = search_posts(qdrant, limit=3, group_by_author=True)
    assert [pt.payload["post_urn"] for pt in results] == [
        "urn:li:activity:3",
        "urn:li:activity:4",
        "urn:li:activity:5",
    ]


def test_qdrant_cloud_fallbacks_for_missing_collection_author_facet_and_hybrid_group_by() -> None:
    empty_qdrant = QdrantClient(":memory:")
    missing_facets = get_facets(empty_qdrant, limit=10)
    assert missing_facets.total_matching == 0
    assert all(buckets == [] for buckets in missing_facets.facets.values())

    qdrant = _seed_library()
    original_facet = qdrant.facet

    def _reject_text_author_facet(*, key: str, **kwargs: Any) -> Any:
        if key == "author_name_norm":
            raise RuntimeError("No appropriate index for faceting: author_name_norm")
        return original_facet(key=key, **kwargs)

    with patch.object(qdrant, "facet", side_effect=_reject_text_author_facet):
        facets = get_facets(qdrant, fields=("author_name_norm", "tags"), limit=10)
    assert [(h.value, h.count) for h in facets.facets["author_name_norm"]] == [
        ("alice", 3),
        ("bob", 1),
        ("carol", 1),
    ]

    with (
        _fake_embed_models(),
        patch.object(qdrant, "query_points_groups", side_effect=RuntimeError("TEXT group_by")),
    ):
        grouped = search_posts(qdrant, query="Hybrid RRF", limit=10, group_by_author=True)
    assert [pt.payload["post_urn"] for pt in grouped] == [
        "urn:li:activity:1",
        "urn:li:activity:4",
        "urn:li:activity:5",
    ]


def test_rest_facets_search_ask_and_mcp_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_KEY", "v2-facets-secret")
    qdrant = _seed_library()
    auth = {"Authorization": "Bearer v2-facets-secret"}
    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        text="Answer citing [Alice](https://www.linkedin.com/feed/update/urn:li:activity:1)."
    )

    with _api_client(qdrant, mock_genai=mock_genai) as client:
        # Auth enforcement on new endpoints
        assert client.get("/v1/facets").status_code == 401
        assert client.post("/v1/search", json={"query": "Hybrid RRF"}).status_code == 401
        assert client.post("/v1/ask", json={"query": "What is RRF?"}).status_code == 401

        # GET /v1/facets vs MCP list_facets parity
        rest_facets = client.get(
            "/v1/facets",
            params={"is_read": False, "collection": "architecture-refs", "limit": 10},
            headers=auth,
        )
        assert rest_facets.status_code == 200
        rest_facets_body = rest_facets.json()
        assert rest_facets_body["total_matching"] == 2

        for field_name in ("tags", "user_tags", "collections", "author_name_norm", "content_type"):
            mcp_facets = list_facets(
                field=field_name,  # type: ignore[arg-type]
                limit=10,
                is_read=False,
                collection="architecture-refs",
            )
            assert mcp_facets["total_matching"] == rest_facets_body["total_matching"]
            assert mcp_facets["facets"][field_name] == rest_facets_body["facets"][field_name]

        # POST /v1/search vs GET /search vs MCP search_saved_posts parity
        post_search = client.post(
            "/v1/search",
            json={
                "query": "Hybrid RRF",
                "limit": 3,
                "user_tags": ["must-read", "evals"],
                "filter_mode": "all",
                "collections": ["architecture-refs"],
                "is_read": False,
                "group_by_author": True,
            },
            headers=auth,
        )
        assert post_search.status_code == 200
        post_results = post_search.json()["results"]
        assert [item["post_urn"] for item in post_results] == [
            "urn:li:activity:1",
            "urn:li:activity:4",
        ]
        assert post_results[0]["user_tags"] == ["must-read", "evals"]
        assert post_results[0]["collections"] == ["architecture-refs"]
        assert post_results[0]["is_starred"] is True

        get_search = client.get(
            "/search",
            params={
                "q": "Hybrid RRF",
                "limit": 3,
                "user_tags": ["must-read", "evals"],
                "filter_mode": "all",
                "collections": ["architecture-refs"],
                "is_read": False,
                "group_by_author": True,
            },
            headers=auth,
        )
        assert get_search.status_code == 200
        assert get_search.json()["results"] == post_results

        mcp_search = search_saved_posts(
            q="Hybrid RRF",
            limit=3,
            user_tags=["must-read", "evals"],
            filter_mode="all",
            collections=["architecture-refs"],
            is_read=False,
            group_by_author=True,
        )
        assert mcp_search == post_results

        # POST /v1/ask & POST /ask with group_by_author and extended filters
        ask_resp = client.post(
            "/v1/ask",
            json={
                "query": "Compare Hybrid RRF approaches",
                "top_k": 3,
                "is_read": False,
                "group_by_author": True,
            },
            headers=auth,
        )
        assert ask_resp.status_code == 200
        ask_body = ask_resp.json()
        assert [src["post_urn"] for src in ask_body["sources"]] == [
            "urn:li:activity:1",
            "urn:li:activity:4",
        ]

        mcp_ask = ask_saved_posts(
            query="Compare Hybrid RRF approaches",
            top_k=3,
            is_read=False,
            group_by_author=True,
        )
        assert [src["post_urn"] for src in mcp_ask["sources"]] == [
            "urn:li:activity:1",
            "urn:li:activity:4",
        ]
