"""Tests for V2 user annotation mutation, validation, audit logging, REST, and MCP parity."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound, PreconditionFailed
from qdrant_client import QdrantClient, models

from src.annotations import PostNotFoundError, update_post_annotations
from src.db import COLLECTION_NAME, ensure_collection, make_point_id
from src.main import app
from src.mcp_server import annotate_post
from src.schemas import (
    MAX_ANNOTATION_ITEM_CHARS,
    MAX_ANNOTATION_ITEMS,
    MAX_USER_NOTES_CHARS,
    AnnotationEvent,
    AnnotationUpdateRequest,
    normalize_kebab_label,
)
from src.storage import ANNOTATION_EVENTS_BLOB, GCSExportStorage, LocalExportStorage


def _seed_post(
    qdrant: QdrantClient,
    post_urn: str = "urn:li:activity:1001",
    payload_overrides: dict[str, Any] | None = None,
) -> str:
    ensure_collection(qdrant, COLLECTION_NAME)
    point_id = make_point_id(post_urn)
    payload: dict[str, Any] = {
        "post_urn": post_urn,
        "post_url": f"https://www.linkedin.com/feed/update/{post_urn}",
        "author_name": "Alice",
        "author_name_norm": "alice",
        "post_text": "Hybrid RRF retrieval with Qdrant.",
        "ai_tags": ["qdrant", "hybrid-search"],
        "ai_summary": "Overview of Qdrant hybrid RRF.",
        "has_image": False,
        "is_company_post": False,
        "content_sha256": "deadbeef",
        "ingested_at": 1_700_000_000,
    }
    if payload_overrides:
        payload.update(payload_overrides)
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": [0.25] * 384,
                    "sparse": models.SparseVector(indices=[1, 3], values=[1.0, 0.5]),
                },
                payload=payload,
            )
        ],
    )
    return point_id


@contextmanager
def _api_client(qdrant: QdrantClient, storage: LocalExportStorage) -> Iterator[TestClient]:
    patches = [
        patch("src.main.get_qdrant_client", return_value=qdrant),
        patch("src.main.ensure_collection"),
        patch("src.main.get_dense_model"),
        patch("src.main.get_sparse_model"),
        patch("src.main.get_export_storage", return_value=storage),
    ]
    for p in patches:
        p.start()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        for p in reversed(patches):
            p.stop()


class _VersionedFakeBlob:
    """In-memory GCS Blob fake tracking generation numbers and preconditions."""

    def __init__(self, name: str, store: dict[str, dict[str, Any]]) -> None:
        self.name = name
        self._store = store
        self.generation: int | None = None
        self.conflict_once = False

    def reload(self) -> None:
        entry = self._store.get(self.name)
        if entry is None:
            raise NotFound(f"Blob {self.name} not found")
        self.generation = entry["generation"]

    def download_as_bytes(self) -> bytes:
        entry = self._store.get(self.name)
        if entry is None:
            raise NotFound(f"Blob {self.name} not found")
        return entry["data"]

    def upload_from_string(
        self,
        data: bytes | str,
        content_type: str = "text/plain",
        if_generation_match: int | None = None,
    ) -> None:
        entry = self._store.get(self.name)
        current_gen = 0 if entry is None else entry["generation"]
        if self.conflict_once:
            self.conflict_once = False
            raise PreconditionFailed("Simulated concurrent write conflict")
        if if_generation_match is not None and if_generation_match != current_gen:
            raise PreconditionFailed(
                f"Expected generation {if_generation_match}, got {current_gen}"
            )
        raw = data.encode("utf-8") if isinstance(data, str) else data
        new_gen = current_gen + 1
        self._store[self.name] = {
            "data": raw,
            "content_type": content_type,
            "generation": new_gen,
        }
        self.generation = new_gen


class _FakeBucket:
    def __init__(self, store: dict[str, dict[str, Any]], blob: _VersionedFakeBlob) -> None:
        self._store = store
        self._blob = blob

    def blob(self, blob_name: str) -> _VersionedFakeBlob:
        assert blob_name == self._blob.name
        return self._blob


class _FakeGCSClient:
    def __init__(self) -> None:
        self.store: dict[str, dict[str, Any]] = {}
        self.shared_blob = _VersionedFakeBlob(ANNOTATION_EVENTS_BLOB, self.store)

    def bucket(self, _bucket_name: str) -> _FakeBucket:
        return _FakeBucket(self.store, self.shared_blob)


def test_tag_and_collection_normalization() -> None:
    assert normalize_kebab_label("  Must Read!  ") == "must-read"
    assert normalize_kebab_label("Agentic_Evals / v2") == "agentic-evals-v2"
    assert normalize_kebab_label("Café RAG") == "cafe-rag"

    req = AnnotationUpdateRequest(
        user_tags=["  LLM Evals ", "llm_evals", "---", "   ", "RAG/Qdrant"],
        add_tags=["Must Read!", "must_read"],
        remove_tags=["To Triage"],
        collections=["Architecture Refs", "architecture_refs", "System Design"],
    )
    assert req.user_tags == ["llm-evals", "rag-qdrant"]
    assert req.add_tags == ["must-read"]
    assert req.remove_tags == ["to-triage"]
    assert req.collections == ["architecture-refs", "system-design"]


def test_update_post_annotations_set_arithmetic_and_in_place_preservation(
    tmp_path: Path,
) -> None:
    qdrant = QdrantClient(":memory:")
    storage = LocalExportStorage(tmp_path)
    urn = "urn:li:activity:1001"
    point_id = _seed_post(
        qdrant,
        urn,
        payload_overrides={
            "user_tags": ["Existing Tag", "triage"],
            "user_notes": "Initial note",
            "collections": ["reading-list"],
            "is_read": False,
            "is_starred": False,
        },
    )
    before_vectors = qdrant.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[point_id],
        with_payload=False,
        with_vectors=True,
    )[0].vector

    # 1. Incremental add_tags / remove_tags without replacing user_tags
    res1 = update_post_annotations(
        urn,
        AnnotationUpdateRequest(
            add_tags=["Must Read", "existing-tag"],
            remove_tags=["TRIAGE"],
            is_read=True,
        ),
        client=qdrant,
        storage=storage,
        now_ts=1_700_000_100,
    )
    assert res1.post_urn == urn
    assert res1.user_tags == ["existing-tag", "must-read"]
    assert res1.user_notes == "Initial note"
    assert res1.collections == ["reading-list"]
    assert res1.is_read is True
    assert res1.is_starred is False
    assert res1.annotated_at == 1_700_000_100

    # 2. Replacement via user_tags applies BEFORE add_tags and remove_tags
    res2 = update_post_annotations(
        urn,
        AnnotationUpdateRequest(
            user_tags=["Evals", "RAG", "Drop Me"],
            add_tags=["Must Read", "Temp Tag"],
            remove_tags=["drop-me", "temp_tag"],
            user_notes="Compare RRF weights.",
            collections=["Architecture Refs"],
            is_starred=True,
        ),
        client=qdrant,
        storage=storage,
        now_ts=1_700_000_200,
    )
    assert res2.user_tags == ["evals", "rag", "must-read"]
    assert res2.user_notes == "Compare RRF weights."
    assert res2.collections == ["architecture-refs"]
    assert res2.is_read is True  # preserved from prior update
    assert res2.is_starred is True
    assert res2.annotated_at == 1_700_000_200

    # Verify Qdrant vectors & LLM fields were untouched
    stored = qdrant.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[point_id],
        with_payload=True,
        with_vectors=True,
    )[0]
    assert stored.payload is not None
    assert stored.payload["ai_tags"] == ["qdrant", "hybrid-search"]
    assert stored.payload["ai_summary"] == "Overview of Qdrant hybrid RRF."
    assert stored.payload["content_sha256"] == "deadbeef"
    assert stored.payload["ingested_at"] == 1_700_000_000
    assert stored.payload["user_tags"] == ["evals", "rag", "must-read"]
    assert stored.payload["annotated_at"] == 1_700_000_200
    assert stored.vector is not None
    assert stored.vector == before_vectors

    # Verify LocalExportStorage JSONL audit log recorded both events
    events_path = tmp_path / ANNOTATION_EVENTS_BLOB
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first_event = json.loads(lines[0])
    second_event = json.loads(lines[1])
    assert first_event["annotated_at"] == 1_700_000_100
    assert first_event["changes"] == {
        "add_tags": ["must-read", "existing-tag"],
        "remove_tags": ["triage"],
        "is_read": True,
    }
    assert second_event["user_tags"] == ["evals", "rag", "must-read"]
    assert second_event["annotated_at"] == 1_700_000_200


def test_validation_caps_and_merged_tag_overflow(tmp_path: Path) -> None:
    qdrant = QdrantClient(":memory:")
    storage = LocalExportStorage(tmp_path)
    urn = "urn:li:activity:2002"
    _seed_post(
        qdrant,
        urn,
        payload_overrides={"user_tags": [f"tag-{i}" for i in range(MAX_ANNOTATION_ITEMS - 1)]},
    )

    # Exact max user_notes (10_000) succeeds; 10_001 fails
    ok_notes = "x" * MAX_USER_NOTES_CHARS
    ok_res = update_post_annotations(
        urn,
        AnnotationUpdateRequest(user_notes=ok_notes),
        client=qdrant,
        storage=storage,
        now_ts=1_700_000_300,
    )
    assert len(ok_res.user_notes) == MAX_USER_NOTES_CHARS

    with pytest.raises(ValueError, match="10000"):
        AnnotationUpdateRequest(user_notes="x" * (MAX_USER_NOTES_CHARS + 1))

    # Item > 64 chars rejected across all label fields
    too_long_tag = "a" * (MAX_ANNOTATION_ITEM_CHARS + 1)
    for field_name in ("user_tags", "add_tags", "remove_tags", "collections"):
        with pytest.raises(ValueError, match="64"):
            AnnotationUpdateRequest(**{field_name: [too_long_tag]})

    # > 50 items rejected in user_tags and collections
    fifty_one = [f"item-{i}" for i in range(MAX_ANNOTATION_ITEMS + 1)]
    with pytest.raises(ValueError, match="50"):
        AnnotationUpdateRequest(user_tags=fifty_one)
    with pytest.raises(ValueError, match="50"):
        AnnotationUpdateRequest(collections=fifty_one)

    # add_tags pushing merged user_tags from 49 -> 51 must fail before writing Qdrant or GCS
    before_events = (tmp_path / ANNOTATION_EVENTS_BLOB).read_text(encoding="utf-8").splitlines()
    with pytest.raises(ValueError, match="50"):
        update_post_annotations(
            urn,
            AnnotationUpdateRequest(add_tags=["extra-1", "extra-2"]),
            client=qdrant,
            storage=storage,
        )
    after_events = (tmp_path / ANNOTATION_EVENTS_BLOB).read_text(encoding="utf-8").splitlines()
    assert len(after_events) == len(before_events)


def test_gcs_append_annotation_event_creates_appends_and_retries_conflict() -> None:
    fake_client = _FakeGCSClient()
    gcs_storage = GCSExportStorage("test-rag-bucket", client=fake_client)  # type: ignore[arg-type]

    ev1 = AnnotationEvent(
        post_urn="urn:li:activity:1",
        annotated_at=100,
        user_tags=["evals"],
        is_read=True,
        changes={"add_tags": ["evals"], "is_read": True},
    )
    uri1 = gcs_storage.append_annotation_event(ev1)
    assert uri1 == "gs://test-rag-bucket/annotations/events.jsonl"
    assert fake_client.store[ANNOTATION_EVENTS_BLOB]["content_type"] == "application/x-ndjson"
    assert fake_client.store[ANNOTATION_EVENTS_BLOB]["generation"] == 1

    # Simulate one CAS conflict on the second append and verify retry succeeds cleanly
    fake_client.shared_blob.conflict_once = True
    ev2 = AnnotationEvent(
        post_urn="urn:li:activity:2",
        annotated_at=200,
        collections=["systems"],
        is_starred=True,
        changes={"collections": ["systems"], "is_starred": True},
    )
    uri2 = gcs_storage.append_annotation_event(ev2)
    assert uri2 == "gs://test-rag-bucket/annotations/events.jsonl"
    assert fake_client.store[ANNOTATION_EVENTS_BLOB]["generation"] == 2

    lines = fake_client.store[ANNOTATION_EVENTS_BLOB]["data"].decode("utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["post_urn"] == "urn:li:activity:1"
    assert json.loads(lines[1])["post_urn"] == "urn:li:activity:2"


def test_missing_post_urn_raises_not_found_and_rest_returns_404(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, COLLECTION_NAME)
    storage = LocalExportStorage(tmp_path)

    with pytest.raises(PostNotFoundError):
        update_post_annotations(
            "urn:li:activity:9999",
            AnnotationUpdateRequest(is_starred=True),
            client=qdrant,
            storage=storage,
        )

    monkeypatch.setenv("RAG_API_KEY", "patch-secret")
    with _api_client(qdrant, storage) as client:
        # Unauthenticated PATCH fails closed with 401
        unauth = client.patch(
            "/v1/posts/urn:li:activity:9999",
            json={"is_starred": True},
        )
        assert unauth.status_code == 401

        missing = client.patch(
            "/v1/posts/urn:li:activity:9999",
            headers={"Authorization": "Bearer patch-secret"},
            json={"is_starred": True},
        )
        assert missing.status_code == 404


def test_rest_patch_and_mcp_annotate_post_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAG_API_KEY", "patch-secret")
    qdrant = QdrantClient(":memory:")
    storage = LocalExportStorage(tmp_path)
    urn_rest = "urn:li:activity:3001"
    urn_mcp = "urn:li:activity:3002"
    _seed_post(qdrant, urn_rest)
    _seed_post(qdrant, urn_mcp)

    with _api_client(qdrant, storage) as client:
        rest_resp = client.patch(
            f"/v1/posts/{urn_rest}",
            headers={"Authorization": "Bearer patch-secret"},
            json={
                "user_tags": ["Evals", "RAG"],
                "add_tags": ["Must Read"],
                "remove_tags": ["rag"],
                "user_notes": "Useful benchmark.",
                "collections": ["Architecture Refs"],
                "is_read": True,
                "is_starred": True,
            },
        )
        assert rest_resp.status_code == 200
        rest_body = rest_resp.json()

        bad_resp = client.patch(
            f"/v1/posts/{urn_rest}",
            headers={"Authorization": "Bearer patch-secret"},
            json={"user_notes": "z" * (MAX_USER_NOTES_CHARS + 1)},
        )
        assert bad_resp.status_code == 422

    with (
        patch("src.mcp_server.get_qdrant_client", return_value=qdrant),
        patch("src.mcp_server.get_export_storage", return_value=storage),
    ):
        mcp_body = annotate_post(
            post_urn=f"  {urn_mcp}  ",
            user_tags=["Evals", "RAG"],
            add_tags=["Must Read"],
            remove_tags=["rag"],
            user_notes="Useful benchmark.",
            collections=["Architecture Refs"],
            is_read=True,
            is_starred=True,
        )
        mcp_missing = annotate_post(post_urn="  urn:li:activity:missing  ", is_read=True)

    assert mcp_missing == {"error": "not_found", "post_urn": "urn:li:activity:missing"}

    assert rest_body["post_urn"] == urn_rest
    assert mcp_body["post_urn"] == urn_mcp
    for field in ("user_tags", "user_notes", "collections", "is_read", "is_starred"):
        assert rest_body[field] == mcp_body[field]
    assert rest_body["user_tags"] == ["evals", "must-read"]
    assert rest_body["collections"] == ["architecture-refs"]
    assert isinstance(rest_body["annotated_at"], int)
    assert isinstance(mcp_body["annotated_at"], int)

    events = (tmp_path / ANNOTATION_EVENTS_BLOB).read_text(encoding="utf-8").splitlines()
    assert len(events) == 2
    assert [json.loads(line)["post_urn"] for line in events] == [urn_rest, urn_mcp]

    # URL-encoded URN colons decode cleanly without path truncation
    with _api_client(qdrant, storage) as client:
        encoded_urn = urn_rest.replace(":", "%3A")
        encoded_resp = client.patch(
            f"/v1/posts/{encoded_urn}",
            headers={"Authorization": "Bearer patch-secret"},
            json={"is_read": False},
        )
        assert encoded_resp.status_code == 200
        assert encoded_resp.json()["post_urn"] == urn_rest
        assert encoded_resp.json()["is_read"] is False

    events_after = (tmp_path / ANNOTATION_EVENTS_BLOB).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["post_urn"] for line in events_after] == [urn_rest, urn_mcp, urn_rest]
