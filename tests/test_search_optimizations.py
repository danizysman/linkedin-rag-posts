"""Tests for fuzzy author matching, URN timestamps, recency browsing, and backfill."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai.errors import APIError
from qdrant_client import QdrantClient, models

from scripts.backfill_index import backfill, compute_payload_updates
from src.db import (
    COLLECTION_NAME,
    build_filter,
    ensure_collection,
    extract_urn_timestamp,
    get_point_by_urn,
    make_point_id,
    normalize_author_name,
    search_posts,
)
from src.ingest import _build_embedding_text, _build_payload, ingest_export
from src.mcp_server import search_saved_posts
from src.rag import to_search_result

AUTHOR_A_LATEST = "urn:li:activity:7535493265391616000"  # 2026-12-06T23:59:57Z
AUTHOR_A_MIDDLE = "urn:li:activity:7534362205274112000"  # 2026-12-03T21:05:31Z
AUTHOR_A_OLDEST = "urn:li:activity:7533579386322944000"  # 2026-12-01T17:14:52Z
AUTHOR_B_SHARE = "urn:li:share:7534728603287552000"  # 2026-12-04T21:21:27Z
AUTHOR_B_ACTIVITY = "urn:li:activity:7518991386607616000"  # 2026-10-22T11:07:22Z
AUTHOR_C_LATEST = "urn:li:activity:7535480137269248000"  # 2026-12-06T23:07:47Z
UNDATED_ARTICLE = "urn:li:article:1234567890"


class _Vec:
    def __init__(self, data: list[float] | list[int]) -> None:
        self._data = data

    def tolist(self) -> list[float] | list[int]:
        return list(self._data)


class _FakeDense:
    def query_embed(self, _query: str) -> list[_Vec]:
        return [_Vec([0.1] * 384)]


class _FakeSparse:
    def query_embed(self, _query: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(indices=_Vec([1, 2]), values=_Vec([1.0, 0.5]))]


def _fake_embed(texts: list[str]) -> tuple[list[list[float]], list[models.SparseVector]]:
    dense = [[0.1] * 384 for _ in texts]
    sparse = [models.SparseVector(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]
    return dense, sparse


def _rows() -> list[dict]:
    return [
        {
            "post_urn": AUTHOR_A_MIDDLE,
            "post_text": "Post-quantum field guide",
            "author_name": "Alex Mercer",
        },
        {
            "post_urn": AUTHOR_A_LATEST,
            "post_text": "Local vs remote agents",
            "author_name": "Alex Mercer",
        },
        {
            "post_urn": AUTHOR_A_OLDEST,
            "post_text": "Gemini on AI Gateway",
            "author_name": "Alex Mercer",
        },
        {
            "post_urn": AUTHOR_B_ACTIVITY,
            "post_text": "Biology and AI",
            "author_name": "María Ordóñez",
        },
        {
            "post_urn": AUTHOR_B_SHARE,
            "post_text": "",
            "post_image_alt": "View Example Researcher's profile",
            "author_name": "María Ordóñez",
        },
        {
            "post_urn": AUTHOR_C_LATEST,
            "post_text": "Systems thinking book",
            "author_name": "Elena Gomez 🇨🇱 🇷🇴 🇨🇦",
        },
        {
            "post_urn": UNDATED_ARTICLE,
            "post_text": "Undated article",
            "author_name": "Alex Mercer",
        },
        {
            "post_urn": "urn:li:activity:1",
            "post_text": "Unrelated",
            "author_name": "Luciano Ordoñez",
        },
    ]


@pytest.fixture()
def seeded_qdrant() -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    with (
        patch(
            "src.ingest.enrich_post",
            side_effect=APIError(503, {"error": {"status": "UNAVAILABLE", "message": "Down"}}),
        ),
        patch("src.ingest.embed_texts", side_effect=_fake_embed),
    ):
        asyncio.run(
            ingest_export(
                raw_rows=_rows(),
                export_id="exp_searchopt",
                source_blob="raw/test.json",
                qdrant_client=qdrant,
                genai_client=MagicMock(),
                now_ts=1_796_600_000,
            )
        )
    return qdrant


@pytest.fixture()
def fake_models():
    with (
        patch("src.db.get_dense_model", return_value=_FakeDense()),
        patch("src.db.get_sparse_model", return_value=_FakeSparse()),
    ):
        yield


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("María Ordóñez", "maria ordonez"),
        ("Maria Ordoñez", "maria ordonez"),
        ("MARIA ordonez", "maria ordonez"),
        ("Elena Gomez 🇨🇱 🇷🇴 🇨🇦", "elena gomez"),
        ("Jordan Lee 🇨🇱 ✡️", "jordan lee"),
        ("Dr. Samira Patel, PhD", "dr samira patel phd"),
        ("Patrick O'Neill", "patrick o neill"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_author_name(raw: str | None, expected: str) -> None:
    assert normalize_author_name(raw) == expected


def test_extract_urn_timestamp() -> None:
    assert extract_urn_timestamp(AUTHOR_A_LATEST) == 1_796_601_597
    assert extract_urn_timestamp(f"  {AUTHOR_C_LATEST} ") == 1_796_598_467
    assert extract_urn_timestamp(AUTHOR_B_SHARE) == 1_796_419_287
    assert extract_urn_timestamp("urn:li:ugcPost:7535493265391616000") == 1_796_601_597
    assert extract_urn_timestamp(UNDATED_ARTICLE) is None
    assert extract_urn_timestamp("urn:li:activity:42") is None  # implausible (1970)
    assert extract_urn_timestamp("urn:li:activity:abc") is None
    assert extract_urn_timestamp(None) is None


def test_build_filter_matches_exact_or_normalized_author() -> None:
    qfilter = build_filter(author_name=" Maria Ordoñez ", after_ts=1, date_field="ingested_at")
    assert qfilter is not None
    author_filter, range_cond = qfilter.must
    assert isinstance(author_filter, models.Filter)
    keys = {cond.key: cond.match for cond in author_filter.should}
    assert keys["author_name"] == models.MatchValue(value="Maria Ordoñez")
    assert keys["author_name_norm"] == models.MatchText(text="maria ordonez")
    assert range_cond.key == "ingested_at"


def test_build_payload_adds_norm_and_urn_fallback_without_overriding_posted_date() -> None:
    payload = _build_payload(
        {"post_urn": AUTHOR_B_SHARE, "author_name": "María Ordóñez", "posted_time": "3mo"},
        ai_tags=[],
        ai_summary="",
    )
    assert payload["author_name_norm"] == "maria ordonez"
    assert payload["posted_ts"] == 1_796_419_287
    assert payload["saved_ts"] is None

    explicit = _build_payload(
        {"post_urn": AUTHOR_A_LATEST, "posted_date": "2026-01-15T12:30:00Z"},
        ai_tags=[],
        ai_summary="",
    )
    assert explicit["posted_ts"] == 1_768_480_200


def test_embedding_text_includes_author_except_unknown() -> None:
    text = _build_embedding_text(
        {"author_name": "Elena Gomez 🇨🇱 🇷🇴 🇨🇦", "post_text": "Body"},
        ai_tags=["books"],
        ai_summary="Sum.",
    )
    assert text == "Author: Elena Gomez 🇨🇱 🇷🇴 🇨🇦\n\nBody\n\nSummary: Sum.\n\nTags: books"
    unknown = _build_embedding_text(
        {"author_name": "Unknown Author", "post_text": "Body"}, ai_tags=[], ai_summary=""
    )
    assert unknown == "Body"


@pytest.mark.parametrize(
    "query", ["Maria Ordonez", "María Ordoñez", "maria ordóñez", "Ordonez Maria"]
)
def test_fuzzy_author_finds_both_author_b_posts(seeded_qdrant, query: str) -> None:
    points = search_posts(seeded_qdrant, author_name=query, limit=10)
    urns = [pt.payload["post_urn"] for pt in points]
    assert urns == [AUTHOR_B_SHARE, AUTHOR_B_ACTIVITY]  # newest first, Luciano Ordoñez excluded


def test_fuzzy_author_ignores_flags_and_case(seeded_qdrant) -> None:
    points = search_posts(seeded_qdrant, author_name="Elena gomez", limit=5)
    assert [pt.payload["post_urn"] for pt in points] == [AUTHOR_C_LATEST]


def test_exact_author_still_matches_legacy_points_without_norm(seeded_qdrant) -> None:
    seeded_qdrant.delete_payload(
        collection_name=COLLECTION_NAME,
        keys=["author_name_norm"],
        points=[make_point_id(AUTHOR_C_LATEST)],
    )
    exact = search_posts(seeded_qdrant, author_name="Elena Gomez 🇨🇱 🇷🇴 🇨🇦", limit=5)
    assert [pt.payload["post_urn"] for pt in exact] == [AUTHOR_C_LATEST]


def test_browse_latest_post_by_author_with_undated_last(seeded_qdrant) -> None:
    latest = search_posts(seeded_qdrant, author_name="alex mercer", limit=1)
    assert [pt.payload["post_urn"] for pt in latest] == [AUTHOR_A_LATEST]

    everything = search_posts(seeded_qdrant, query="   ", author_name="Mercer", limit=10)
    assert [pt.payload["post_urn"] for pt in everything] == [
        AUTHOR_A_LATEST,
        AUTHOR_A_MIDDLE,
        AUTHOR_A_OLDEST,
        UNDATED_ARTICLE,
    ]
    result = to_search_result(everything[0])
    assert result.score == 0.0
    assert result.ingested_at == 1_796_600_000


def test_query_with_recency_sort_reorders_hybrid_hits(seeded_qdrant, fake_models) -> None:
    points = search_posts(
        seeded_qdrant, query="agents", author_name="Alex Mercer", sort_by="posted_ts", limit=3
    )
    assert [pt.payload["post_urn"] for pt in points] == [
        AUTHOR_A_LATEST,
        AUTHOR_A_MIDDLE,
        AUTHOR_A_OLDEST,
    ]


def test_ingested_at_date_field_filter(seeded_qdrant) -> None:
    assert search_posts(seeded_qdrant, date_field="ingested_at", after_ts=1_796_600_001) == []
    hits = search_posts(seeded_qdrant, date_field="ingested_at", after_ts=1_796_600_000, limit=20)
    assert len(hits) == len(_rows())


def test_search_posts_rejects_unknown_sort(seeded_qdrant) -> None:
    with pytest.raises(ValueError, match="Unsupported sort_by"):
        search_posts(seeded_qdrant, sort_by="score")  # type: ignore[arg-type]


def test_mcp_search_without_query_returns_latest(seeded_qdrant) -> None:
    with patch("src.mcp_server.get_qdrant_client", return_value=seeded_qdrant):
        results = search_saved_posts(author_name="Alex Mercer", limit=1)
    assert results[0]["post_urn"] == AUTHOR_A_LATEST
    assert results[0]["posted_ts"] == 1_796_601_597
    assert results[0]["ingested_at"] == 1_796_600_000


def _seed_legacy_points(qdrant: QdrantClient) -> None:
    ensure_collection(qdrant)
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=make_point_id(urn),
                vector={
                    "dense": [0.1] * 384,
                    "sparse": models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={
                    "post_urn": urn,
                    "author_name": author,
                    "post_text": text,
                    "ai_tags": ["legacy-tag"],
                    "ai_summary": "Legacy summary.",
                    "posted_ts": posted_ts,
                    "content_sha256": "abc",
                    "ingested_at": 1_700_000_000,
                },
            )
            for urn, author, text, posted_ts in [
                (AUTHOR_B_ACTIVITY, "María Ordóñez", "Biology and AI", None),
                (AUTHOR_A_LATEST, "Alex Mercer", "Agents", 1_796_601_597),
                (UNDATED_ARTICLE, "Unknown Author", "Article", None),
            ]
        ],
    )


def test_compute_payload_updates_is_idempotent() -> None:
    updates = compute_payload_updates(
        {"post_urn": AUTHOR_B_ACTIVITY, "author_name": "María Ordóñez"}
    )
    assert updates == {"author_name_norm": "maria ordonez", "posted_ts": 1_792_667_242}
    assert (
        compute_payload_updates(
            {"post_urn": AUTHOR_B_ACTIVITY, "author_name": "María Ordóñez", **updates}
        )
        == {}
    )


def test_backfill_dry_run_writes_nothing() -> None:
    qdrant = QdrantClient(":memory:")
    _seed_legacy_points(qdrant)
    stats = backfill(qdrant, dry_run=True)
    assert stats["scanned"] == 3
    assert stats["author_name_norm"] == 3
    assert stats["posted_ts_from_urn"] == 1
    assert "author_name_norm" not in get_point_by_urn(qdrant, AUTHOR_B_ACTIVITY)


def test_backfill_payload_only() -> None:
    qdrant = QdrantClient(":memory:")
    _seed_legacy_points(qdrant)
    with patch("scripts.backfill_index.embed_texts") as mock_embed:
        stats = backfill(qdrant, reembed=False, batch_size=2)
    mock_embed.assert_not_called()
    assert stats["payload_updated"] == 3
    author_b = get_point_by_urn(qdrant, AUTHOR_B_ACTIVITY)
    assert author_b["author_name_norm"] == "maria ordonez"
    assert author_b["posted_ts"] == 1_792_667_242
    assert author_b["ai_summary"] == "Legacy summary."
    assert backfill(qdrant)["payload_updated"] == 0  # idempotent


def test_backfill_reembed_reuses_enrichment_and_preserves_metadata() -> None:
    qdrant = QdrantClient(":memory:")
    _seed_legacy_points(qdrant)
    with patch("scripts.backfill_index.embed_texts", side_effect=_fake_embed) as mock_embed:
        stats = backfill(qdrant, reembed=True)
    assert stats["reembedded"] == 3
    texts = [t for call in mock_embed.call_args_list for t in call.args[0]]
    assert (
        "Author: María Ordóñez\n\nBiology and AI\n\nSummary: Legacy summary.\n\nTags: legacy-tag"
        in texts
    )
    assert "Article\n\nSummary: Legacy summary.\n\nTags: legacy-tag" in texts

    author_b = get_point_by_urn(qdrant, AUTHOR_B_ACTIVITY)
    assert author_b["author_name_norm"] == "maria ordonez"
    assert author_b["posted_ts"] == 1_792_667_242
    assert author_b["content_sha256"] == "abc"
    assert author_b["ingested_at"] == 1_700_000_000
    assert [pt.payload["post_urn"] for pt in search_posts(qdrant, author_name="maria ordonez")] == [
        AUTHOR_B_ACTIVITY
    ]
