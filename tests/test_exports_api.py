"""Comprehensive tests for export storage, Bearer auth, /v1/exports API, and delta ETL."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound
from google.genai.errors import APIError
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.db import COLLECTION_NAME, make_point_id
from src.enrich import PostEnrichment, _cached_genai_client, get_genai_client
from src.ingest import ingest_export
from src.main import MAX_EXPORT_BYTES, app
from src.schemas import FailedRowRecord, IngestionManifest
from src.storage import GCSExportStorage, LocalExportStorage, get_export_storage


def _fake_embed(texts: list[str]) -> tuple[list[list[float]], list[models.SparseVector]]:
    dense = [[0.1] * 384 for _ in texts]
    sparse = [models.SparseVector(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]
    return dense, sparse


@contextmanager
def _api_test_client(
    qdrant: QdrantClient | None = None,
    storage: LocalExportStorage | None = None,
) -> Iterator[TestClient]:
    mock_qdrant = qdrant or MagicMock()
    patches = [
        patch("src.main.get_qdrant_client", return_value=mock_qdrant),
        patch("src.main.ensure_collection"),
        patch("src.main.get_dense_model"),
        patch("src.main.get_sparse_model"),
    ]
    if storage is not None:
        patches.append(patch("src.main.get_export_storage", return_value=storage))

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
        content_type: str = "text/plain",
        if_generation_match: int | None = None,
    ) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self._store[self.name] = {
            "data": raw,
            "content_type": content_type,
            "if_generation_match": if_generation_match,
        }

    def download_as_bytes(self) -> bytes:
        entry = self._store.get(self.name)
        if entry is None:
            raise NotFound(f"Blob {self.name} not found")
        return entry["data"]


class _FakeBucket:
    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    def blob(self, blob_name: str) -> _FakeBlob:
        return _FakeBlob(blob_name, self._store)


class _FakeGCSClient:
    def __init__(self) -> None:
        self.buckets: dict[str, dict[str, dict[str, Any]]] = {}

    def bucket(self, bucket_name: str) -> _FakeBucket:
        store = self.buckets.setdefault(bucket_name, {})
        return _FakeBucket(store)


def test_bearer_auth_fails_closed_and_protects_all_gated_routes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    storage = LocalExportStorage(tmp_path)
    qdrant = QdrantClient(":memory:")
    fake_point = SimpleNamespace(
        id="00000000-0000-0000-0000-000000000001",
        score=0.9,
        payload={
            "post_urn": "urn:li:activity:1",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:1",
            "author_name": "Alice",
            "post_text": "RAG overview",
            "ai_tags": ["rag"],
            "ai_summary": "Summary",
        },
    )
    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(text="Answer [Alice](url)")

    monkeypatch.delenv("RAG_API_KEY", raising=False)
    with _api_test_client(qdrant=qdrant, storage=storage) as client:
        # /health stays public even with no RAG_API_KEY
        assert client.get("/health").status_code == 200

        # Unconfigured RAG_API_KEY must fail closed even when Bearer token is provided
        unconfigured_headers = {"Authorization": "Bearer any-token"}
        for method, url, kwargs in [
            ("GET", "/v1/auth/check", {}),
            ("POST", "/v1/exports", {"json": []}),
            ("GET", "/v1/exports/exp_abc123", {}),
            (
                "POST",
                "/ingest",
                {"files": {"file": ("p.json", b"[]", "application/json")}},
            ),
            ("GET", "/search", {"params": {"q": "rag"}}),
            ("POST", "/ask", {"json": {"query": "rag"}}),
        ]:
            resp = client.request(method, url, headers=unconfigured_headers, **kwargs)
            assert resp.status_code == 401
            assert resp.headers.get("www-authenticate") == "Bearer"

        # Empty RAG_API_KEY also fails closed
        monkeypatch.setenv("RAG_API_KEY", "   ")
        assert client.get("/v1/auth/check", headers=unconfigured_headers).status_code == 401

        # Set valid RAG_API_KEY and verify rejections vs acceptance
        monkeypatch.setenv("RAG_API_KEY", "super-secret-token")
        assert client.get("/health").status_code == 200

        bad_headers_list: list[Any] = [
            {},
            {"Authorization": "Basic super-secret-token"},
            {"Authorization": "Bearer"},
            {"Authorization": "Bearer   "},
            {"Authorization": "Bearer wrong-token"},
            [(b"authorization", b"Bearer caf\xe9")],
        ]
        for bad_headers in bad_headers_list:
            resp = client.get("/v1/auth/check", headers=bad_headers)
            assert resp.status_code == 401
            assert resp.headers.get("www-authenticate") == "Bearer"

            exp_resp = client.post("/v1/exports", json=[], headers=bad_headers)
            assert exp_resp.status_code == 401

        valid_headers = {"Authorization": "Bearer super-secret-token"}
        auth_ok = client.get("/v1/auth/check", headers=valid_headers)
        assert auth_ok.status_code == 200
        assert auth_ok.json() == {"status": "ok"}

        export_resp = client.post("/v1/exports", json=[], headers=valid_headers)
        assert export_resp.status_code == 200
        export_id = export_resp.json()["export_id"]

        get_export_resp = client.get(f"/v1/exports/{export_id}", headers=valid_headers)
        assert get_export_resp.status_code == 200

        with patch(
            "src.main.ingest_records", return_value={"ingested": 0, "skipped": 0, "failed": 0}
        ):
            ingest_resp = client.post(
                "/ingest",
                headers=valid_headers,
                files={"file": ("p.json", b"[]", "application/json")},
            )
            assert ingest_resp.status_code == 200

        with (
            patch("src.main.search_posts", return_value=[fake_point]),
            patch("src.main.get_genai_client", return_value=mock_genai),
        ):
            assert (
                client.get("/search", params={"q": "rag"}, headers=valid_headers).status_code == 200
            )
            assert (
                client.post("/ask", json={"query": "rag"}, headers=valid_headers).status_code == 200
            )


def test_exports_boundary_validation_415_413_400_404(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAG_API_KEY", "boundary-secret")
    storage = LocalExportStorage(tmp_path)
    qdrant = QdrantClient(":memory:")
    auth_headers = {"Authorization": "Bearer boundary-secret"}

    with _api_test_client(qdrant=qdrant, storage=storage) as client:
        # 415 on non-JSON or missing Content-Type
        resp_txt = client.post(
            "/v1/exports",
            content=b"[]",
            headers={**auth_headers, "Content-Type": "text/plain"},
        )
        assert resp_txt.status_code == 415

        resp_no_ct = client.post(
            "/v1/exports",
            content=b"[]",
            headers=auth_headers,
        )
        assert resp_no_ct.status_code == 415

        # 413 when payload exceeds 15 MiB (15_728_640 bytes)
        oversized = b"[" + b" " * (MAX_EXPORT_BYTES - 1) + b"]"
        assert len(oversized) == MAX_EXPORT_BYTES + 1
        resp_413 = client.post(
            "/v1/exports",
            content=oversized,
            headers={**auth_headers, "Content-Type": "application/json"},
        )
        assert resp_413.status_code == 413
        assert list(tmp_path.rglob("*")) == []

        # Exact 15 MiB limit is accepted
        exact_limit = b"[" + b" " * (MAX_EXPORT_BYTES - 2) + b"]"
        assert len(exact_limit) == MAX_EXPORT_BYTES
        resp_exact = client.post(
            "/v1/exports",
            content=exact_limit,
            headers={**auth_headers, "Content-Type": "application/json; charset=utf-8"},
        )
        assert resp_exact.status_code == 200
        assert resp_exact.json()["status"] == "failed"

        # 400 on invalid UTF-8, invalid JSON, and non-list JSON
        for bad_body in [b"\xff\xfe", b"[{bad", b'{"post_urn": "urn:li:activity:1"}']:
            resp_bad = client.post(
                "/v1/exports",
                content=bad_body,
                headers={**auth_headers, "Content-Type": "application/json"},
            )
            assert resp_bad.status_code == 400

        # GET /v1/exports/{export_id} validation (400) and missing (404)
        for bad_id in ["not-an-export", "exp_ABC123", "exp_", "exp_123-456"]:
            assert client.get(f"/v1/exports/{bad_id}", headers=auth_headers).status_code == 400

        assert (
            client.get("/v1/exports/exp_0000000000000000", headers=auth_headers).status_code == 404
        )


def test_post_exports_end_to_end_delta_idempotency_and_quarantine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAG_API_KEY", "e2e-secret")
    storage = LocalExportStorage(tmp_path)
    qdrant = QdrantClient(":memory:")
    auth_headers = {"Authorization": "Bearer e2e-secret"}

    first_batch = [
        {
            "post_urn": "urn:li:activity:101",
            "post_text": "Detailed guide to hybrid search.",
            "author_name": "Alice",
            "author_profile_url": "https://www.linkedin.com/in/alice",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:101",
        },
        {
            "post_urn": "urn:li:activity:101",
            "post_text": "Short",
            "author_name": "Alice",
        },
        {
            "post_urn": "urn:li:activity:102",
            "post_text": "Initial draft on RAG pipelines.",
            "author_name": "Bob",
            "posted_date": "2026-11-24T19:02:04.222Z",
        },
        {
            "post_urn": "123",
            "post_text": "Malformed short URN",
        },
    ]

    with (
        _api_test_client(qdrant=qdrant, storage=storage) as client,
        patch("src.ingest.enrich_post") as mock_enrich,
        patch("src.ingest.embed_texts", side_effect=_fake_embed) as mock_embed,
        patch("src.db.time.time", return_value=1_700_000_100),
    ):
        mock_enrich.return_value = PostEnrichment(ai_tags=["rag", "qdrant"], ai_summary="Summary.")
        resp1 = client.post("/v1/exports", json=first_batch, headers=auth_headers)
        assert resp1.status_code == 200
        m1 = IngestionManifest.model_validate(resp1.json())

        assert m1.export_id.startswith("exp_")
        assert m1.status == "completed_with_errors"
        assert m1.total_rows == 4
        assert m1.intra_file_duplicates == 1
        assert m1.new_count == 2
        assert m1.updated_count == 0
        assert m1.skipped_count == 0
        assert m1.failed_count == 1
        assert (
            m1.total_rows
            == m1.intra_file_duplicates
            + m1.new_count
            + m1.updated_count
            + m1.skipped_count
            + m1.failed_count
        )
        assert m1.new_urns == ["urn:li:activity:101", "urn:li:activity:102"]
        assert len(m1.failed_rows) == 1
        assert m1.failed_rows[0].row_index == 3
        assert m1.failed_rows[0].raw_urn == "123"
        assert m1.failed_gcs_uri is not None

        assert mock_enrich.call_count == 2
        assert mock_embed.call_count == 1

        # Verify persisted raw, failed, and manifest artifacts
        assert Path(m1.source_blob).exists()
        failed_path = Path(m1.failed_gcs_uri)
        assert failed_path.exists()
        failed_json = json.loads(failed_path.read_text(encoding="utf-8"))
        assert len(failed_json) == 1
        assert failed_json[0]["raw_payload"]["post_urn"] == "123"

        manifest_disk = tmp_path / "manifests" / f"{m1.export_id}.json"
        assert manifest_disk.exists()
        manifest_json = json.loads(manifest_disk.read_text(encoding="utf-8"))
        assert "raw_payload" not in manifest_json["failed_rows"][0]

        get_m1 = client.get(f"/v1/exports/{m1.export_id}", headers=auth_headers)
        assert get_m1.status_code == 200
        assert IngestionManifest.model_validate(get_m1.json()) == m1

        # Verify stored Qdrant payloads
        pts1 = qdrant.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[make_point_id("urn:li:activity:101"), make_point_id("urn:li:activity:102")],
            with_payload=True,
        )
        by_urn_1 = {pt.payload["post_urn"]: pt.payload for pt in pts1 if pt.payload}
        assert (
            by_urn_1["urn:li:activity:101"]["author_profile_url"]
            == "https://www.linkedin.com/in/alice"
        )
        assert by_urn_1["urn:li:activity:101"]["ingested_at"] == 1_700_000_100
        assert by_urn_1["urn:li:activity:101"]["updated_at"] == 1_700_000_100
        assert by_urn_1["urn:li:activity:102"]["ingested_at"] == 1_700_000_100
        assert by_urn_1["urn:li:activity:102"]["posted_ts"] == 1795546924

    # Second export: 101 skipped (0 LLM/embed), 102 edited (1 LLM, preserves ingested_at), 103 new
    second_batch = [
        first_batch[0],
        {
            "post_urn": "urn:li:activity:102",
            "post_text": "Edited guide on RAG pipelines with reranking.",
            "author_name": "Bob",
            "posted_date": "2026-11-24T19:02:04.222Z",
        },
        {
            "post_urn": "urn:li:activity:103",
            "post_text": "",
            "post_image_alt": "Diagram of retrieval flow",
            "author_name": None,
        },
    ]

    with (
        _api_test_client(qdrant=qdrant, storage=storage) as client,
        patch("src.ingest.enrich_post") as mock_enrich,
        patch("src.ingest.embed_texts", side_effect=_fake_embed) as mock_embed,
        patch("src.db.time.time", return_value=1_700_000_900),
    ):
        mock_enrich.return_value = PostEnrichment(ai_tags=["reranking"], ai_summary="Updated.")
        resp2 = client.post("/v1/exports", json=second_batch, headers=auth_headers)
        assert resp2.status_code == 200
        m2 = IngestionManifest.model_validate(resp2.json())

        assert m2.status == "completed"
        assert m2.total_rows == 3
        assert m2.intra_file_duplicates == 0
        assert m2.new_count == 1
        assert m2.updated_count == 1
        assert m2.skipped_count == 1
        assert m2.failed_count == 0
        assert m2.failed_gcs_uri is None
        assert m2.new_urns == ["urn:li:activity:103"]
        assert m2.updated_urns == ["urn:li:activity:102"]
        assert m2.skipped_urns == ["urn:li:activity:101"]

        # Only deltas (102 updated, 103 new) trigger Gemini and embeddings
        assert mock_enrich.call_count == 2
        enriched_texts = [
            call.kwargs["post_text"] or call.kwargs["post_image_alt"]
            for call in mock_enrich.call_args_list
        ]
        assert enriched_texts == [
            "Edited guide on RAG pipelines with reranking.",
            "Diagram of retrieval flow",
        ]
        assert mock_embed.call_count == 1
        assert len(mock_embed.call_args.args[0]) == 2

        pts2 = qdrant.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[
                make_point_id("urn:li:activity:101"),
                make_point_id("urn:li:activity:102"),
                make_point_id("urn:li:activity:103"),
            ],
            with_payload=True,
        )
        by_urn_2 = {pt.payload["post_urn"]: pt.payload for pt in pts2 if pt.payload}
        assert by_urn_2["urn:li:activity:102"]["ingested_at"] == 1_700_000_100
        assert by_urn_2["urn:li:activity:102"]["updated_at"] == 1_700_000_900
        assert (
            by_urn_2["urn:li:activity:102"]["content_sha256"]
            != by_urn_1["urn:li:activity:102"]["content_sha256"]
        )
        assert by_urn_2["urn:li:activity:103"]["author_name"] == "Unknown Author"
        assert by_urn_2["urn:li:activity:103"]["ingested_at"] == 1_700_000_900

    # Third export with only unchanged rows must perform zero LLM, embed, or upsert calls
    with (
        _api_test_client(qdrant=qdrant, storage=storage) as client,
        patch("src.ingest.enrich_post") as mock_enrich,
        patch("src.ingest.embed_texts", side_effect=_fake_embed) as mock_embed,
        patch.object(qdrant, "upsert", wraps=qdrant.upsert) as mock_upsert,
    ):
        resp3 = client.post("/v1/exports", json=[first_batch[0]], headers=auth_headers)
        assert resp3.status_code == 200
        m3 = IngestionManifest.model_validate(resp3.json())
        assert m3.skipped_count == 1
        assert m3.new_count == 0
        assert m3.updated_count == 0
        mock_enrich.assert_not_called()
        mock_embed.assert_not_called()
        mock_upsert.assert_not_called()


def test_ingest_export_graceful_llm_fallback_on_api_error(tmp_path: Path) -> None:
    qdrant = QdrantClient(":memory:")
    storage = LocalExportStorage(tmp_path)
    rows = [
        {
            "post_urn": "urn:li:activity:701",
            "post_text": "Raw post body preserved on Gemini failure.",
            "author_name": "Alice",
        },
        {
            "post_urn": "urn:li:activity:702",
            "post_text": "",
            "post_image_alt": "Image alt fallback text",
            "author_name": "Bob",
        },
    ]

    with (
        patch(
            "src.ingest.enrich_post",
            side_effect=APIError(503, {"error": {"status": "UNAVAILABLE", "message": "Down"}}),
        ),
        patch("src.ingest.embed_texts", side_effect=_fake_embed) as mock_embed,
    ):
        manifest = asyncio.run(
            ingest_export(
                raw_rows=rows,
                export_id="exp_fallback1",
                source_blob="raw/2026-12-06_exp_fallback1.json",
                storage=storage,
                qdrant_client=qdrant,
                genai_client=MagicMock(),
            )
        )

    assert manifest.status == "completed"
    assert manifest.new_count == 2
    assert manifest.failed_count == 0
    assert mock_embed.call_args.args[0] == [
        "Author: Alice\n\nRaw post body preserved on Gemini failure.",
        "Author: Bob\n\nImage alt fallback text",
    ]

    stored = qdrant.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[make_point_id("urn:li:activity:701"), make_point_id("urn:li:activity:702")],
        with_payload=True,
    )
    for pt in stored:
        assert pt.payload is not None
        assert pt.payload["ai_tags"] == []
        assert pt.payload["ai_summary"] == ""


def test_ingest_export_semaphore_concurrency_cap_of_5() -> None:
    qdrant = QdrantClient(":memory:")
    rows = [
        {
            "post_urn": f"urn:li:activity:80{i:02d}",
            "post_text": f"Concurrent post {i}",
            "author_name": "Tester",
        }
        for i in range(12)
    ]

    lock = threading.Lock()
    active = 0
    max_active = 0

    def _slow_enrich(post_text: str | None, **_kwargs: object) -> PostEnrichment:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return PostEnrichment(ai_tags=["concurrency"], ai_summary=f"Summary: {post_text}")

    with (
        patch("src.ingest.enrich_post", side_effect=_slow_enrich),
        patch("src.ingest.embed_texts", side_effect=_fake_embed),
    ):
        manifest = asyncio.run(
            ingest_export(
                raw_rows=rows,
                export_id="exp_concurrency1",
                source_blob="raw/2026-12-06_exp_concurrency1.json",
                qdrant_client=qdrant,
                genai_client=MagicMock(),
                max_enrich_concurrency=5,
            )
        )

    assert manifest.new_count == 12
    assert 1 < max_active <= 5


def test_get_genai_client_gemini_api_key_override_vs_vertex_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cached_genai_client.cache_clear()
    try:
        with patch("src.enrich.genai.Client") as mock_client_cls:
            mock_client_cls.side_effect = lambda **kwargs: SimpleNamespace(**kwargs)

            monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
            monkeypatch.setenv("GCP_PROJECT_ID", "proj-vertex-1")
            monkeypatch.setenv("GEMINI_API_KEY", "gem-api-override")

            c1 = get_genai_client()
            c1_cached = get_genai_client()
            assert c1 is c1_cached
            assert c1.api_key == "gem-api-override"
            assert c1.vertexai is False
            assert mock_client_cls.call_count == 1

            # Removing GEMINI_API_KEY switches to Vertex AI ADC with global location
            monkeypatch.delenv("GEMINI_API_KEY")
            monkeypatch.setenv("GCP_PROJECT_ID", "proj-vertex-2")
            c2 = get_genai_client()
            assert c2 is not c1
            assert c2.vertexai is True
            assert c2.project == "proj-vertex-2"
            assert c2.location == "global"
            assert mock_client_cls.call_count == 2

            # No GEMINI_API_KEY and no project falls back to default genai.Client()
            monkeypatch.delenv("GCP_PROJECT_ID")
            monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
            c3 = get_genai_client()
            assert mock_client_cls.call_count == 3
            assert mock_client_cls.call_args.kwargs == {}
            assert c3 is not c2
    finally:
        _cached_genai_client.cache_clear()


def test_gcs_export_storage_and_get_export_storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_client = _FakeGCSClient()
    gcs_storage = GCSExportStorage("test-rag-bucket", client=fake_client)  # type: ignore[arg-type]

    raw_uri = gcs_storage.write_raw_export(
        "exp_gcs1",
        b'[{"post_urn": "urn:li:activity:1"}]',
        export_date=date(2026, 12, 6),
    )
    assert raw_uri == "gs://test-rag-bucket/raw/2026-12-06_exp_gcs1.json"
    raw_entry = fake_client.buckets["test-rag-bucket"]["raw/2026-12-06_exp_gcs1.json"]
    assert raw_entry["content_type"] == "application/json"

    failed_records = [
        FailedRowRecord(
            row_index=0,
            raw_urn="bad",
            error="post_urn: String should have at least 5 characters",
            raw_payload={"post_urn": "bad"},
        )
    ]
    failed_uri = gcs_storage.write_failed_rows("exp_gcs1", failed_records)
    assert failed_uri == "gs://test-rag-bucket/failed/exp_gcs1.json"
    failed_entry = fake_client.buckets["test-rag-bucket"]["failed/exp_gcs1.json"]
    assert failed_entry["content_type"] == "application/json"
    assert json.loads(failed_entry["data"].decode("utf-8"))[0]["raw_payload"] == {"post_urn": "bad"}

    now = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)
    manifest = IngestionManifest(
        export_id="exp_gcs1",
        source_blob=raw_uri,
        failed_gcs_uri=failed_uri,
        status="completed_with_errors",
        started_at=now,
        completed_at=now,
        duration_ms=12,
        total_rows=1,
        intra_file_duplicates=0,
        new_count=0,
        updated_count=0,
        skipped_count=0,
        failed_count=1,
        failed_rows=[failed_records[0].to_summary()],
    )
    manifest_uri = gcs_storage.write_manifest(manifest)
    assert manifest_uri == "gs://test-rag-bucket/manifests/exp_gcs1.json"
    manifest_entry = fake_client.buckets["test-rag-bucket"]["manifests/exp_gcs1.json"]
    assert manifest_entry["content_type"] == "application/json"
    assert manifest_entry["if_generation_match"] == 0

    assert gcs_storage.read_manifest("exp_gcs1") == manifest
    assert gcs_storage.read_manifest("exp_missing") is None

    # get_export_storage dispatch
    monkeypatch.setenv("GCS_BUCKET", "prod-bucket")
    assert isinstance(get_export_storage(), GCSExportStorage)
    monkeypatch.setenv("GCS_BUCKET", "")
    assert isinstance(get_export_storage(), LocalExportStorage)
    assert isinstance(get_export_storage(Settings(gcs_bucket="explicit-bucket")), GCSExportStorage)

    # LocalExportStorage cleans up temp files if os.replace fails
    local = LocalExportStorage(tmp_path)
    with (
        patch("src.storage.os.replace", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        local.write_raw_export("exp_fail", b"[]", export_date=date(2026, 12, 6))
    assert [p for p in (tmp_path / "raw").glob("*.tmp")] == []
