"""Tests for Goldfish 4: Parquet snapshot compaction, DuckDB analytics, REST, and MCP parity."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import duckdb
import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound
from qdrant_client import QdrantClient, models

from src.analytics import (
    SnapshotNotFoundError,
    compact_snapshot,
    get_library_analytics_summary,
    query_library_analytics,
    scroll_all_points,
)
from src.db import COLLECTION_NAME, ensure_collection, make_point_id
from src.main import app
from src.mcp_server import get_library_analytics
from src.storage import SNAPSHOT_BLOB, GCSExportStorage, LocalExportStorage


def _upsert_post(
    qdrant: QdrantClient,
    post_urn: str,
    payload: dict[str, Any],
) -> None:
    ensure_collection(qdrant, COLLECTION_NAME)
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=make_point_id(post_urn),
                vector={
                    "dense": [0.1] * 384,
                    "sparse": models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={"post_urn": post_urn, **payload},
            )
        ],
    )


def _seed_analytics_library() -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, COLLECTION_NAME)
    posts = [
        (
            "urn:li:activity:1",
            {
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:1",
                "author_name": "Alice Smith",
                "author_name_norm": "alice smith",
                "post_text": "Hybrid RRF architecture",
                "ai_tags": ["rag", "evals"],
                "ai_summary": "Summary 1",
                "user_tags": ["must-read", "rag"],
                "user_notes": "Compare sparse weights.",
                "collections": ["architecture"],
                "is_read": True,
                "is_starred": True,
                "content_type": "post",
                "posted_ts": 1_705_300_000,  # 2024-01-15 UTC
                "saved_ts": 1_705_400_000,  # 2024-01-16 UTC
                "ingested_at": 1_705_500_000,  # 2024-01-17 UTC
            },
        ),
        (
            "urn:li:activity:2",
            {
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:2",
                "author_name": "Alice Smith",
                "author_name_norm": "alice smith",
                "post_text": "Qdrant payload indexes",
                "ai_tags": ["rag", "qdrant"],
                "ai_summary": "Summary 2",
                "user_tags": ["must-read"],
                "user_notes": "   ",
                "collections": [],
                "is_read": False,
                "is_starred": False,
                "content_type": "article",
                "posted_ts": 1_705_350_000,  # 2024-01-15 UTC
                "saved_ts": None,
                "ingested_at": 1_708_000_000,  # 2024-02-15 UTC
            },
        ),
        (
            "urn:li:activity:3",
            {
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:3",
                "author_name": "Bob Jones",
                "author_name_norm": "bob jones",
                "post_text": "MCP servers on Cloud Run",
                "ai_tags": ["mcp"],
                "ai_summary": "Summary 3",
                "user_tags": ["must-read"],
                "user_notes": "Deploy with Bearer auth.",
                "collections": ["infra"],
                "is_read": False,
                "is_starred": True,
                "content_type": "post",
                "posted_ts": 1_708_050_000,  # 2024-02-16 UTC
                "saved_ts": 1_708_100_000,  # 2024-02-16 UTC
                "ingested_at": 1_708_100_500,  # 2024-02-16 UTC
            },
        ),
        (
            "urn:li:activity:4",
            {
                # Legacy V1 payload without V2 fields or author_name_norm
                "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:4",
                "author_name": "María Ordóñez",
                "post_text": "Legacy V1 post",
                "tags": ["agents"],
                "summary": "Legacy summary",
                "posted_ts": None,
                "ingested_at": 1_708_200_000,  # 2024-02-17 UTC
            },
        ),
    ]
    for urn, payload in posts:
        _upsert_post(qdrant, urn, payload)
    return qdrant


@contextmanager
def _api_client(qdrant: QdrantClient, storage: LocalExportStorage) -> Iterator[TestClient]:
    patches = [
        patch("src.main.get_qdrant_client", return_value=qdrant),
        patch("src.main.ensure_collection"),
        patch("src.main.get_dense_model"),
        patch("src.main.get_sparse_model"),
        patch("src.main.get_export_storage", return_value=storage),
        patch("src.mcp_server.get_export_storage", return_value=storage),
    ]
    for p in patches:
        p.start()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        for p in reversed(patches):
            p.stop()


class _FakeBlob:
    def __init__(self, name: str, store: dict[str, dict[str, Any]]) -> None:
        self.name = name
        self._store = store

    def upload_from_string(
        self,
        data: bytes | str,
        content_type: str = "application/octet-stream",
    ) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self._store[self.name] = {"data": raw, "content_type": content_type}

    def download_as_bytes(self) -> bytes:
        entry = self._store.get(self.name)
        if entry is None:
            raise NotFound(f"Blob {self.name} not found")
        return entry["data"]


class _FakeBucket:
    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(name, self._store)


class _FakeGCSClient:
    def __init__(self) -> None:
        self.buckets: dict[str, dict[str, dict[str, Any]]] = {}

    def bucket(self, name: str) -> _FakeBucket:
        return _FakeBucket(self.buckets.setdefault(name, {}))


def test_compact_snapshot_scrolls_batches_normalizes_v1_v2_and_writes_parquet(
    tmp_path: Path,
) -> None:
    qdrant = _seed_analytics_library()
    storage = LocalExportStorage(tmp_path)

    # Batch size 2 forces multiple scroll pages
    scrolled = scroll_all_points(qdrant, batch_size=2)
    assert len(scrolled) == 4

    result = compact_snapshot(client=qdrant, storage=storage, batch_size=2)
    snapshot_file = tmp_path / SNAPSHOT_BLOB
    assert result.snapshot_uri == str(snapshot_file)
    assert result.row_count == 4
    assert result.byte_size > 0
    assert snapshot_file.exists()
    assert snapshot_file.read_bytes()[:4] == b"PAR1"

    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(
            f"""
            SELECT post_urn, author_name_norm, ai_tags, ai_summary, user_tags, is_read, is_starred
            FROM read_parquet('{snapshot_file}')
            ORDER BY post_urn
            """
        ).fetchall()
    finally:
        con.close()

    assert len(rows) == 4
    # Legacy V1 row normalized cleanly
    legacy = rows[3]
    assert legacy[0] == "urn:li:activity:4"
    assert legacy[1] == "maria ordonez"
    assert legacy[2] == ["agents"]
    assert legacy[3] == "Legacy summary"
    assert legacy[4] == []
    assert legacy[5] is False
    assert legacy[6] is False


def test_gcs_snapshot_roundtrip_and_empty_collection_compaction(tmp_path: Path) -> None:
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, COLLECTION_NAME)
    fake_gcs = _FakeGCSClient()
    gcs_storage = GCSExportStorage("analytics-bucket", client=fake_gcs)  # type: ignore[arg-type]

    assert gcs_storage.read_snapshot() is None

    result = compact_snapshot(client=qdrant, storage=gcs_storage)
    assert result.snapshot_uri == f"gs://analytics-bucket/{SNAPSHOT_BLOB}"
    assert result.row_count == 0
    assert fake_gcs.buckets["analytics-bucket"][SNAPSHOT_BLOB]["content_type"] == (
        "application/vnd.apache.parquet"
    )
    assert gcs_storage.read_snapshot() is not None

    summary = get_library_analytics_summary(storage=gcs_storage)
    assert summary.annotation_coverage.total_posts == 0
    assert summary.annotation_coverage.read_percentage == 0.0
    assert summary.saves_by_month == []
    assert summary.unread_backlog_by_tag == []
    assert summary.top_authors == []


def test_duckdb_rollups_and_top_25_author_limit(tmp_path: Path) -> None:
    qdrant = _seed_analytics_library()
    # Add 26 more authors so total distinct authors = 29 (> 25 limit)
    for idx in range(26):
        _upsert_post(
            qdrant,
            f"urn:li:activity:10{idx:02d}",
            {
                "author_name": f"Author {idx:02d}",
                "author_name_norm": f"author {idx:02d}",
                "post_text": f"Post {idx}",
                "ai_tags": ["extra"],
                "ai_summary": "Extra",
                "is_read": False,
                "is_starred": False,
                "ingested_at": 1_708_200_000 + idx,
            },
        )

    storage = LocalExportStorage(tmp_path)
    compact_snapshot(client=qdrant, storage=storage)
    summary = get_library_analytics_summary(storage=storage)

    # 1. annotation_coverage
    cov = summary.annotation_coverage
    assert cov.total_posts == 30
    assert cov.starred_count == 2
    assert cov.read_count == 1
    assert cov.read_percentage == pytest.approx(3.33, abs=0.01)
    assert cov.annotated_notes_count == 2  # whitespace-only note excluded

    # 2. saves_by_month
    months = {item.month: item for item in summary.saves_by_month}
    assert months["2024-01"].ingested_count == 1
    assert months["2024-01"].posted_count == 2
    assert months["2024-02"].ingested_count == 29
    assert months["2024-02"].posted_count == 1

    # 3. unread_backlog_by_tag (deduplicates 'rag' on post 1 across ai_tags & user_tags)
    backlog = {row.tag: row for row in summary.unread_backlog_by_tag}
    assert backlog["must-read"].unread_count == 2
    assert backlog["must-read"].read_count == 1
    assert backlog["must-read"].total_count == 3
    assert backlog["must-read"].ai_tag_count == 0
    assert backlog["must-read"].user_tag_count == 3

    assert backlog["rag"].unread_count == 1
    assert backlog["rag"].read_count == 1
    assert backlog["rag"].total_count == 2
    assert backlog["rag"].ai_tag_count == 2
    assert backlog["rag"].user_tag_count == 1

    # 4. top_authors (capped at 25, ordered by total_posts DESC)
    assert len(summary.top_authors) == 25
    alice = summary.top_authors[0]
    assert alice.author_name == "Alice Smith"
    assert alice.total_posts == 2
    assert alice.starred_count == 1
    assert alice.starred_ratio == 0.5
    assert alice.latest_save_ts == 1_708_000_000  # falls back to ingested_at on post 2


def test_rest_analytics_auth_404_when_missing_and_mcp_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAG_API_KEY", "analytics-secret")
    qdrant = _seed_analytics_library()
    storage = LocalExportStorage(tmp_path)
    headers = {"Authorization": "Bearer analytics-secret"}

    with _api_client(qdrant, storage) as client:
        # Auth enforced on both endpoints
        assert client.post("/v1/admin/compact-snapshot").status_code == 401
        assert client.get("/v1/analytics").status_code == 401
        assert (
            client.get("/v1/analytics", headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )

        # 404 when snapshot is missing
        missing_resp = client.get("/v1/analytics", headers=headers)
        assert missing_resp.status_code == 404
        assert "compact-snapshot" in missing_resp.json()["detail"]

        # MCP tool handles missing snapshot gracefully
        assert get_library_analytics(metric="overview")["error"] == "snapshot_not_found"
        with pytest.raises(SnapshotNotFoundError):
            query_library_analytics("overview", storage=storage)

        # Compact snapshot via REST
        compact_resp = client.post("/v1/admin/compact-snapshot", headers=headers)
        assert compact_resp.status_code == 200
        compact_body = compact_resp.json()
        assert compact_body["row_count"] == 4
        assert compact_body["byte_size"] > 0
        assert compact_body["snapshot_uri"].endswith("snapshots/posts.parquet")

        # GET /v1/analytics returns all 4 rollups
        rest_resp = client.get("/v1/analytics", headers=headers)
        assert rest_resp.status_code == 200
        rest_body = rest_resp.json()

        # MCP parity for all 4 metric modes
        overview = get_library_analytics(metric="overview")
        assert overview == {
            "metric": "overview",
            "annotation_coverage": rest_body["annotation_coverage"],
        }

        saves = get_library_analytics(metric="saves_by_month")
        assert saves == {
            "metric": "saves_by_month",
            "saves_by_month": rest_body["saves_by_month"],
        }

        backlog = get_library_analytics(metric="unread_backlog")
        assert backlog == {
            "metric": "unread_backlog",
            "unread_backlog_by_tag": rest_body["unread_backlog_by_tag"],
        }

        authors = get_library_analytics(metric="top_authors")
        assert authors == {
            "metric": "top_authors",
            "top_authors": rest_body["top_authors"],
        }

        # Invalid metric rejected without running SQL
        with pytest.raises(ValueError, match="Unsupported analytics metric"):
            query_library_analytics("SELECT * FROM posts", storage=storage)  # type: ignore[arg-type]


def test_duckdb_rollups_handle_nullable_parquet_columns(tmp_path: Path) -> None:
    parquet_path = tmp_path / "nullable.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE posts (
                post_urn VARCHAR,
                author_name VARCHAR,
                author_name_norm VARCHAR,
                ai_tags VARCHAR[],
                user_tags VARCHAR[],
                user_notes VARCHAR,
                collections VARCHAR[],
                is_read BOOLEAN,
                is_starred BOOLEAN,
                content_type VARCHAR,
                posted_ts BIGINT,
                saved_ts BIGINT,
                ingested_at BIGINT
            )
            """
        )
        con.execute(
            """
            INSERT INTO posts VALUES
                ('urn:li:activity:1', 'Alice', 'alice', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 1708000000),
                ('urn:li:activity:2', NULL, NULL, ['rag'], ['evals'], 'note', ['c1'], TRUE, TRUE, 'post', 1708000000, 1708000100, 1708000200)
            """
        )
        con.execute(f"COPY posts TO '{parquet_path}' (FORMAT PARQUET)")
    finally:
        con.close()

    storage = LocalExportStorage(tmp_path)
    storage.write_snapshot(parquet_path.read_bytes())
    summary = get_library_analytics_summary(storage=storage)

    assert summary.annotation_coverage.total_posts == 2
    assert summary.annotation_coverage.starred_count == 1
    assert summary.annotation_coverage.read_count == 1
    assert summary.annotation_coverage.read_percentage == 50.0
    assert summary.annotation_coverage.annotated_notes_count == 1
    assert [row.tag for row in summary.unread_backlog_by_tag] == ["evals", "rag"]
    assert [row.author_name_norm for row in summary.top_authors] == ["alice"]
