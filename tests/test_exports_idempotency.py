"""Behavioral tests for Settings, export schemas, deduplication, and 3-way Qdrant idempotency."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

import src.ingest as ingest_module
from src.config import Settings, get_settings
from src.db import (
    COLLECTION_NAME,
    DENSE_VECTOR_SIZE,
    PAYLOAD_INDEXES,
    classify_posts,
    compute_content_sha256,
    deduplicate_and_validate_posts,
    ensure_collection,
    get_existing_point_metadata,
    get_qdrant_client,
    make_point_id,
)
from src.enrich import PostEnrichment
from src.ingest import ingest_export
from src.schemas import FailedRowSummary, IngestionManifest, RawSavedPost


def _upsert_point(
    client: QdrantClient,
    point_id: str,
    payload: dict[str, object],
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Insert a minimal dense+sparse point into an in-memory Qdrant collection."""
    client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": [0.1] * DENSE_VECTOR_SIZE,
                    "sparse": models.SparseVector(indices=[1], values=[1.0]),
                },
                payload=payload,
            )
        ],
    )


def test_settings_defaults_aliases_and_qdrant_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "GCS_BUCKET",
        "RAG_API_KEY",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "QDRANT_COLLECTION",
        "GCP_PROJECT_ID",
        "GOOGLE_CLOUD_PROJECT",
        "GCP_REGION",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("UNRELATED_ENV_FLAG", "ignored")
    get_settings.cache_clear()

    defaults = Settings()
    assert defaults.gcs_bucket is None
    assert defaults.rag_api_key is None
    assert defaults.qdrant_url == "http://localhost:6333"
    assert defaults.qdrant_api_key is None
    assert defaults.qdrant_collection == "linkedin_posts"
    assert defaults.gcp_project_id is None
    assert defaults.gcp_region == "us-east4"
    assert defaults.gemini_api_key is None

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "vertex-proj")
    assert Settings().gcp_project_id == "vertex-proj"

    monkeypatch.setenv("GCP_PROJECT_ID", "explicit-proj")
    assert Settings().gcp_project_id == "explicit-proj"

    monkeypatch.setenv("QDRANT_URL", "https://127.0.0.1:16333")
    monkeypatch.setenv("QDRANT_API_KEY", "secret-key")
    client = get_qdrant_client()
    assert client._client.rest_uri == "https://127.0.0.1:16333"
    assert client.init_options["api_key"] == "secret-key"

    monkeypatch.setenv("QDRANT_API_KEY", "")
    client_no_key = get_qdrant_client()
    assert client_no_key.init_options["api_key"] is None

    cached = get_settings()
    assert get_settings() is cached
    get_settings.cache_clear()


def test_raw_saved_post_content_js_compatibility_and_validation() -> None:
    # Supports content.js fields, null/blank author_name, image-only post, and extra keys
    image_post = RawSavedPost.model_validate(
        {
            "post_urn": "  urn:li:activity:7531069646452482048  ",
            "post_text": None,
            "post_image_alt": "System architecture diagram",
            "author_name": None,
            "author_profile_url": "https://www.linkedin.com/in/alice",
            "has_image": True,
            "extra_extension_field": "ignored",
        }
    )
    assert image_post.post_urn == "urn:li:activity:7531069646452482048"
    assert image_post.post_text == ""
    assert image_post.author_name == "Unknown Author"
    assert image_post.author_profile_url == "https://www.linkedin.com/in/alice"

    # Supports legacy author_url alias, blank author_name, and link-only post
    link_post = RawSavedPost.model_validate(
        {
            "post_urn": "urn:li:activity:9999999",
            "post_text": "",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:9999999",
            "author_name": "   ",
            "author_url": "https://www.linkedin.com/in/bob",
        }
    )
    assert link_post.author_name == "Unknown Author"
    assert link_post.author_profile_url == "https://www.linkedin.com/in/bob"

    with pytest.raises(ValidationError):
        RawSavedPost.model_validate({"post_urn": 12345, "post_text": "Non-str URN"})

    with pytest.raises(ValidationError):
        RawSavedPost.model_validate({"post_urn": "urn:li:activity:1", "post_text": 999})

    with pytest.raises(ValidationError):
        RawSavedPost.model_validate(
            {"post_urn": "urn:li:activity:1", "post_text": "ok", "author_name": 123}
        )

    with pytest.raises(ValidationError):
        RawSavedPost.model_validate({"post_urn": "urn:li:activity:1", "post_text": "   "})


def test_point_id_and_content_sha256_normalization() -> None:
    assert make_point_id("urn:li:activity:123") == make_point_id("  urn:li:activity:123  ")
    assert ingest_module.make_point_id is make_point_id

    post_crlf = RawSavedPost.model_validate(
        {
            "post_urn": "urn:li:activity:123",
            "post_text": "  Line 1\r\nLine 2  ",
            "post_image_alt": None,
            "author_name": "Alice",
            "author_profile_url": None,
            "post_url": None,
        }
    )
    post_lf = RawSavedPost.model_validate(
        {
            "post_urn": "urn:li:activity:123",
            "post_text": "Line 1\nLine 2",
            "post_image_alt": "",
            "author_name": "Alice",
            "author_profile_url": "",
            "post_url": "",
        }
    )
    assert compute_content_sha256(post_crlf) == compute_content_sha256(post_lf)


def test_classify_posts_identical_skip_preserves_ingested_at() -> None:
    client = QdrantClient(":memory:")
    ensure_collection(client)

    post = RawSavedPost(
        post_urn="urn:li:activity:1001",
        post_text="Deterministic RAG indexing.",
        author_name="Alice",
        post_url="https://www.linkedin.com/feed/update/urn:li:activity:1001",
    )

    first = classify_posts(client, [post], now_ts=1_700_000_000)
    assert len(first) == 1
    assert first[0].classification == "new"
    assert first[0].ingested_at == 1_700_000_000
    assert first[0].updated_at == 1_700_000_000

    _upsert_point(
        client,
        point_id=first[0].point_id,
        payload={
            "post_urn": post.post_urn,
            "content_sha256": first[0].content_sha256,
            "ingested_at": first[0].ingested_at,
            "updated_at": first[0].updated_at,
        },
    )

    second = classify_posts(client, [post], now_ts=1_700_000_500)
    assert len(second) == 1
    assert second[0].classification == "skipped"
    assert second[0].point_id == first[0].point_id
    assert second[0].ingested_at == 1_700_000_000


def test_classify_posts_text_edit_updates_and_preserves_ingested_at() -> None:
    client = QdrantClient(":memory:")
    ensure_collection(client)

    original = RawSavedPost(
        post_urn="urn:li:activity:2002",
        post_text="Initial post text.",
        author_name="Bob",
    )
    initial = classify_posts(client, [original], now_ts=1_700_000_100)[0]
    _upsert_point(
        client,
        point_id=initial.point_id,
        payload={
            "post_urn": original.post_urn,
            "content_sha256": initial.content_sha256,
            "ingested_at": initial.ingested_at,
            "updated_at": initial.updated_at,
        },
    )

    edited = RawSavedPost(
        post_urn="urn:li:activity:2002",
        post_text="Edited post text with clarification.",
        author_name="Bob",
    )
    reclassified = classify_posts(client, [edited], now_ts=1_700_000_900)[0]
    assert reclassified.classification == "updated"
    assert reclassified.point_id == initial.point_id
    assert reclassified.content_sha256 != initial.content_sha256
    assert reclassified.ingested_at == 1_700_000_100
    assert reclassified.updated_at == 1_700_000_900


def test_classify_posts_legacy_point_migration() -> None:
    client = QdrantClient(":memory:")
    ensure_collection(client)

    legacy_no_ts_post = RawSavedPost(
        post_urn="urn:li:activity:3003",
        post_text="Pre-existing legacy post without hash or timestamps.",
        author_name="Carol",
    )
    legacy_with_ts_post = RawSavedPost(
        post_urn="urn:li:activity:3004",
        post_text="Legacy post with ingested_at but no content_sha256.",
        author_name="Dan",
    )
    _upsert_point(
        client,
        point_id=make_point_id(legacy_no_ts_post.post_urn),
        payload={"post_urn": legacy_no_ts_post.post_urn, "post_text": legacy_no_ts_post.post_text},
    )
    _upsert_point(
        client,
        point_id=make_point_id(legacy_with_ts_post.post_urn),
        payload={
            "post_urn": legacy_with_ts_post.post_urn,
            "post_text": legacy_with_ts_post.post_text,
            "ingested_at": 1_650_000_000,
        },
    )

    classified = classify_posts(
        client,
        [legacy_no_ts_post, legacy_with_ts_post],
        now_ts=1_700_001_000,
    )
    assert [c.classification for c in classified] == ["updated", "updated"]
    assert classified[0].ingested_at == 1_700_001_000
    assert classified[0].updated_at == 1_700_001_000
    assert classified[1].ingested_at == 1_650_000_000
    assert classified[1].updated_at == 1_700_001_000


def test_deduplicate_keeps_longest_normalized_text_and_first_on_tie() -> None:
    raw_rows = [
        {
            "post_urn": "urn:li:activity:4001",
            "post_text": "Short body",
            "author_name": "First",
        },
        {
            "post_urn": " urn:li:activity:4001 ",
            "post_text": "Much longer normalized body text",
            "author_name": "SecondLonger",
        },
        {
            "post_urn": "urn:li:activity:4002",
            "post_text": "  Alpha\r\nBeta  ",
            "author_name": "FirstTie",
        },
        {
            "post_urn": "urn:li:activity:4002",
            "post_text": "Alpha\nBeta",
            "author_name": "SecondTie",
        },
        {
            "post_urn": "urn:li:activity:4003",
            "post_text": "Unique post",
            "author_name": "Unique",
        },
    ]

    result = deduplicate_and_validate_posts(raw_rows)
    assert result.failed_rows == []
    assert result.intra_file_duplicates == 2
    assert [p.post_urn for p in result.posts] == [
        "urn:li:activity:4001",
        "urn:li:activity:4002",
        "urn:li:activity:4003",
    ]
    assert result.posts[0].author_name == "SecondLonger"
    assert result.posts[1].author_name == "FirstTie"


def test_quarantine_malformed_rows_without_aborting_valid_rows() -> None:
    raw_rows: list[object] = [
        {"post_urn": "123", "post_text": "Too short URN"},
        {"post_urn": "urn:li:activity:5001", "post_text": "  ", "post_image_alt": None},
        "not-a-dict-row",
        {
            "post_urn": "urn:li:activity:5002",
            "post_text": "",
            "post_image_alt": "Image-only valid post",
            "author_name": None,
            "author_profile_url": "https://www.linkedin.com/in/img-author",
        },
    ]

    result = deduplicate_and_validate_posts(raw_rows)
    assert len(result.posts) == 1
    assert result.posts[0].post_urn == "urn:li:activity:5002"
    assert result.posts[0].author_name == "Unknown Author"
    assert result.intra_file_duplicates == 0

    assert len(result.failed_rows) == 3
    assert [rec.row_index for rec in result.failed_rows] == [0, 1, 2]
    assert result.failed_rows[0].raw_urn == "123"
    assert result.failed_rows[1].raw_urn == "urn:li:activity:5001"
    assert result.failed_rows[2].raw_urn is None
    assert result.failed_rows[2].raw_payload == {"raw_value": "not-a-dict-row"}

    summaries = [rec.to_summary() for rec in result.failed_rows]
    assert all(isinstance(s, FailedRowSummary) for s in summaries)
    assert all("raw_payload" not in s.model_dump() for s in summaries)

    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    manifest = IngestionManifest(
        export_id="exp_abc123",
        source_blob="raw/2026-12-06_exp_abc123.json",
        failed_gcs_uri="gs://bucket/failed/exp_abc123.json",
        status="completed_with_errors",
        started_at=now,
        completed_at=now,
        duration_ms=42,
        total_rows=len(raw_rows),
        intra_file_duplicates=result.intra_file_duplicates,
        new_count=1,
        updated_count=0,
        skipped_count=0,
        failed_count=len(summaries),
        new_urns=[result.posts[0].post_urn],
        failed_rows=summaries,
    )
    assert manifest.failed_count == 3
    assert manifest.new_count == 1


def test_get_existing_point_metadata_batches_across_chunks() -> None:
    client = QdrantClient(":memory:")
    ensure_collection(client)

    urns = [f"urn:li:activity:600{i}" for i in range(5)]
    point_ids = [make_point_id(urn) for urn in urns]
    for idx, pid in enumerate(point_ids[:4]):
        _upsert_point(
            client,
            point_id=pid,
            payload={"content_sha256": f"sha-{idx}", "ingested_at": 1_700_000_000 + idx},
        )

    meta = get_existing_point_metadata(client, point_ids, chunk_size=2)
    assert len(meta) == 4
    assert point_ids[4] not in meta
    assert meta[point_ids[2]].content_sha256 == "sha-2"
    assert meta[point_ids[2]].ingested_at == 1_700_000_002


def test_ensure_collection_creates_v2_payload_indexes_idempotently() -> None:
    expected_v2 = {
        "user_tags": models.PayloadSchemaType.KEYWORD,
        "collections": models.PayloadSchemaType.KEYWORD,
        "is_read": models.PayloadSchemaType.BOOL,
        "is_starred": models.PayloadSchemaType.BOOL,
        "annotated_at": models.PayloadSchemaType.INTEGER,
        "content_type": models.PayloadSchemaType.KEYWORD,
    }
    index_map = dict(PAYLOAD_INDEXES)
    for field_name, schema_type in expected_v2.items():
        assert index_map[field_name] == schema_type

    # Fresh collection creates all V1 + V2 payload indexes
    fresh_client = MagicMock()
    fresh_client.collection_exists.return_value = False
    ensure_collection(fresh_client, collection_name="posts_v2")
    fresh_client.create_collection.assert_called_once()
    created_fresh = {
        call.kwargs["field_name"]: call.kwargs["field_schema"]
        for call in fresh_client.create_payload_index.call_args_list
    }
    assert created_fresh == index_map

    # Existing V1 collection only creates the missing V2 payload indexes
    v1_only_keys = {name: object() for name in index_map if name not in expected_v2}
    upgrade_client = MagicMock()
    upgrade_client.collection_exists.return_value = True
    upgrade_client.get_collection.return_value = SimpleNamespace(payload_schema=v1_only_keys)
    ensure_collection(upgrade_client, collection_name="posts_v2")
    upgrade_client.create_collection.assert_not_called()
    created_upgrade = {
        call.kwargs["field_name"]: call.kwargs["field_schema"]
        for call in upgrade_client.create_payload_index.call_args_list
    }
    assert created_upgrade == expected_v2

    # Already-indexed V2 collection makes zero create_payload_index calls
    idempotent_client = MagicMock()
    idempotent_client.collection_exists.return_value = True
    idempotent_client.get_collection.return_value = SimpleNamespace(
        payload_schema={name: object() for name in index_map}
    )
    ensure_collection(idempotent_client, collection_name="posts_v2")
    idempotent_client.create_collection.assert_not_called()
    idempotent_client.create_payload_index.assert_not_called()

    # Local QdrantClient(":memory:") accepts repeated ensure_collection calls cleanly
    mem_client = QdrantClient(":memory:")
    ensure_collection(mem_client)
    ensure_collection(mem_client)


def test_ingest_export_populates_v2_defaults_and_preserves_annotations_on_update() -> None:
    import asyncio

    def _fake_embed(texts: list[str]) -> tuple[list[list[float]], list[models.SparseVector]]:
        dense = [[0.1] * DENSE_VECTOR_SIZE for _ in texts]
        sparse = [models.SparseVector(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]
        return dense, sparse

    qdrant = QdrantClient(":memory:")
    initial_rows = [
        {
            "post_urn": "urn:li:activity:9001",
            "post_text": "Original hybrid RAG post",
            "author_name": "Alice",
        },
        {
            "post_urn": "urn:li:activity:9002",
            "post_text": "Document post with explicit type",
            "author_name": "Bob",
            "content_type": "Document",
        },
        {
            "post_urn": "urn:li:article:9003",
            "post_text": "LinkedIn article post",
            "author_name": "Carol",
        },
        {
            "post_urn": "urn:li:activity:9004",
            "post_text": "Video walkthrough",
            "author_name": "Dan",
            "has_video": True,
        },
    ]

    with (
        patch(
            "src.ingest.enrich_post",
            return_value=PostEnrichment(ai_tags=["rag"], ai_summary="Initial summary."),
        ),
        patch("src.ingest.embed_texts", side_effect=_fake_embed),
    ):
        m1 = asyncio.run(
            ingest_export(
                raw_rows=initial_rows,
                export_id="exp_v2_init",
                source_blob="raw/v2_init.json",
                qdrant_client=qdrant,
                genai_client=MagicMock(),
                now_ts=1_700_000_100,
            )
        )

    assert m1.new_count == 4
    pts1 = qdrant.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[make_point_id(row["post_urn"]) for row in initial_rows],
        with_payload=True,
    )
    by_urn_1 = {pt.payload["post_urn"]: pt.payload for pt in pts1 if pt.payload}

    p1 = by_urn_1["urn:li:activity:9001"]
    assert p1["user_tags"] == []
    assert p1["user_notes"] == ""
    assert p1["collections"] == []
    assert p1["is_read"] is False
    assert p1["is_starred"] is False
    assert p1["annotated_at"] is None
    assert p1["content_type"] == "post"

    assert by_urn_1["urn:li:activity:9002"]["content_type"] == "document"
    assert by_urn_1["urn:li:article:9003"]["content_type"] == "article"
    assert by_urn_1["urn:li:activity:9004"]["content_type"] == "video"

    # Simulate mutable user annotations applied via V2 PATCH on 9001, plus a legacy V1 point
    qdrant.set_payload(
        collection_name=COLLECTION_NAME,
        payload={
            "user_tags": ["evals", "must-read"],
            "user_notes": "Compare hybrid RRF weights.",
            "collections": ["architecture-refs"],
            "is_read": True,
            "is_starred": True,
            "annotated_at": 1_700_000_500,
        },
        points=[make_point_id("urn:li:activity:9001")],
    )
    legacy_urn = "urn:li:activity:9005"
    _upsert_point(
        qdrant,
        point_id=make_point_id(legacy_urn),
        payload={
            "post_urn": legacy_urn,
            "post_text": "Old V1 post text",
            "content_sha256": "legacy-sha",
            "ingested_at": 1_650_000_000,
        },
    )

    updated_rows = [
        {
            "post_urn": "urn:li:activity:9001",
            "post_text": "Edited hybrid RAG post with new benchmarks",
            "author_name": "Alice",
        },
        {
            "post_urn": legacy_urn,
            "post_text": "Edited V1 post text",
            "author_name": "Eve",
        },
    ]

    with (
        patch(
            "src.ingest.enrich_post",
            return_value=PostEnrichment(ai_tags=["benchmarks"], ai_summary="Updated summary."),
        ),
        patch("src.ingest.embed_texts", side_effect=_fake_embed),
    ):
        m2 = asyncio.run(
            ingest_export(
                raw_rows=updated_rows,
                export_id="exp_v2_update",
                source_blob="raw/v2_update.json",
                qdrant_client=qdrant,
                genai_client=MagicMock(),
                now_ts=1_700_000_900,
            )
        )

    assert m2.updated_count == 2
    pts2 = qdrant.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[make_point_id("urn:li:activity:9001"), make_point_id(legacy_urn)],
        with_payload=True,
    )
    by_urn_2 = {pt.payload["post_urn"]: pt.payload for pt in pts2 if pt.payload}

    updated_9001 = by_urn_2["urn:li:activity:9001"]
    assert updated_9001["post_text"] == "Edited hybrid RAG post with new benchmarks"
    assert updated_9001["ai_tags"] == ["benchmarks"]
    assert updated_9001["ai_summary"] == "Updated summary."
    assert updated_9001["ingested_at"] == 1_700_000_100
    assert updated_9001["updated_at"] == 1_700_000_900
    assert updated_9001["user_tags"] == ["evals", "must-read"]
    assert updated_9001["user_notes"] == "Compare hybrid RRF weights."
    assert updated_9001["collections"] == ["architecture-refs"]
    assert updated_9001["is_read"] is True
    assert updated_9001["is_starred"] is True
    assert updated_9001["annotated_at"] == 1_700_000_500

    updated_legacy = by_urn_2[legacy_urn]
    assert updated_legacy["ingested_at"] == 1_650_000_000
    assert updated_legacy["user_tags"] == []
    assert updated_legacy["user_notes"] == ""
    assert updated_legacy["collections"] == []
    assert updated_legacy["is_read"] is False
    assert updated_legacy["is_starred"] is False
    assert updated_legacy["annotated_at"] is None
    assert updated_legacy["content_type"] == "post"
