"""Tests for remote Streamable HTTP /mcp endpoint, Bearer auth, and new MCP tools."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from src.db import ensure_collection, get_point_by_urn
from src.enrich import PostEnrichment
from src.ingest import ingest_export
from src.main import app
from src.storage import LocalExportStorage


class _ArrayWrapper:
    def __init__(self, data: list[float] | list[int]) -> None:
        self._data = data

    def tolist(self) -> list[float] | list[int]:
        return list(self._data)


class _FakeDenseModel:
    def embed(self, texts: list[str]) -> list[_ArrayWrapper]:
        return [_ArrayWrapper([0.1] * 384) for _ in texts]

    def query_embed(self, _query: str) -> list[_ArrayWrapper]:
        return [_ArrayWrapper([0.1] * 384)]


class _FakeSparseModel:
    def embed(self, texts: list[str]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(indices=_ArrayWrapper([1, 2]), values=_ArrayWrapper([1.0, 0.5]))
            for _ in texts
        ]

    def query_embed(self, _query: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(indices=_ArrayWrapper([1, 2]), values=_ArrayWrapper([1.0, 0.5]))]


def _fake_embed(texts: list[str]) -> tuple[list[list[float]], list[models.SparseVector]]:
    dense = [[0.1] * 384 for _ in texts]
    sparse = [models.SparseVector(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]
    return dense, sparse


@contextmanager
def _mcp_test_client(
    qdrant: QdrantClient,
    mock_genai: MagicMock | None = None,
) -> Iterator[TestClient]:
    fake_dense = _FakeDenseModel()
    fake_sparse = _FakeSparseModel()
    genai_client = mock_genai or MagicMock()
    patches = [
        patch("src.main.get_qdrant_client", return_value=qdrant),
        patch("src.mcp_server.get_qdrant_client", return_value=qdrant),
        patch("src.main.get_dense_model", return_value=fake_dense),
        patch("src.main.get_sparse_model", return_value=fake_sparse),
        patch("src.db.get_dense_model", return_value=fake_dense),
        patch("src.db.get_sparse_model", return_value=fake_sparse),
        patch("src.rag.get_genai_client", return_value=genai_client),
    ]
    for p in patches:
        p.start()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        for p in reversed(patches):
            p.stop()


def _parse_jsonrpc_response(resp: Any) -> dict[str, Any]:
    """Extract the JSON-RPC response object from application/json or SSE stream."""
    content_type = resp.headers.get("content-type", "")
    if "application/json" in content_type:
        return resp.json()
    for line in resp.text.splitlines():
        if line.startswith("data:"):
            payload = line[len("data:") :].strip()
            if payload:
                return json.loads(payload)
    raise AssertionError(f"Expected JSON-RPC payload in response, got: {resp.text!r}")


def _mcp_headers(token: str, session_id: str | None = None) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    if session_id is not None:
        headers["Mcp-Session-Id"] = session_id
    return headers


def _initialize_session(client: TestClient, token: str, host: str | None = None) -> str:
    headers = _mcp_headers(token)
    if host is not None:
        headers["Host"] = host

    init_resp = client.post(
        "/mcp",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-mcp-client", "version": "1.0.0"},
            },
        },
    )
    assert init_resp.status_code == 200
    assert init_resp.history == []
    session_id = init_resp.headers.get("mcp-session-id")
    assert session_id
    init_body = _parse_jsonrpc_response(init_resp)
    assert init_body["result"]["serverInfo"]["name"] == "linkedin-saved-rag"

    notif_headers = _mcp_headers(token, session_id=session_id)
    if host is not None:
        notif_headers["Host"] = host
    notif_resp = client.post(
        "/mcp",
        headers=notif_headers,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notif_resp.status_code in (200, 202, 204)
    return session_id


def _seed_qdrant_posts(tmp_path: Path) -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant)
    storage = LocalExportStorage(tmp_path)
    raw_rows = [
        {
            "post_urn": "urn:li:activity:101",
            "post_text": "January post about vector databases and embeddings.",
            "author_name": "Alice",
            "author_profile_url": "https://www.linkedin.com/in/alice",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:101",
            "posted_date": "2026-01-10T10:00:00Z",
        },
        {
            "post_urn": "urn:li:activity:202",
            "post_text": "February post about hybrid search and Cloud Run MCP servers.",
            "author_name": "Bob",
            "author_profile_url": "https://www.linkedin.com/in/bob",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:202",
            "posted_date": "2026-02-15T12:00:00Z",
        },
    ]

    def _fake_enrich(post_text: str | None, **_kwargs: Any) -> PostEnrichment:
        if "January" in (post_text or ""):
            return PostEnrichment(ai_tags=["qdrant", "vectors"], ai_summary="January summary.")
        return PostEnrichment(ai_tags=["mcp", "hybrid-search"], ai_summary="February summary.")

    with (
        patch("src.ingest.enrich_post", side_effect=_fake_enrich),
        patch("src.ingest.embed_texts", side_effect=_fake_embed),
    ):
        manifest = asyncio.run(
            ingest_export(
                raw_rows=raw_rows,
                export_id="exp_seed01",
                source_blob="gs://test/raw/seed.json",
                storage=storage,
                qdrant_client=qdrant,
            )
        )
    assert manifest.new_count == 2
    return qdrant


def _extract_tool_payload(call_resp: Any) -> Any:
    body = _parse_jsonrpc_response(call_resp)
    result = body["result"]
    assert not result.get("isError", False), f"Tool returned error: {result}"
    if "structuredContent" in result and result["structuredContent"] is not None:
        structured = result["structuredContent"]
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured
    text = result["content"][0]["text"]
    return json.loads(text)


def test_mcp_auth_rejects_missing_invalid_non_utf8_and_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qdrant = QdrantClient(":memory:")
    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "unauth-test", "version": "1.0.0"},
        },
    }

    monkeypatch.delenv("RAG_API_KEY", raising=False)
    with _mcp_test_client(qdrant) as client:
        for method, kwargs in [
            (
                "POST",
                {
                    "headers": {
                        "Authorization": "Bearer any-token",
                        "Accept": "application/json, text/event-stream",
                    },
                    "json": init_payload,
                },
            ),
            (
                "GET",
                {
                    "headers": {
                        "Authorization": "Bearer any-token",
                        "Accept": "text/event-stream",
                    },
                },
            ),
            (
                "DELETE",
                {
                    "headers": {"Authorization": "Bearer any-token"},
                },
            ),
        ]:
            resp = client.request(method, "/mcp", **kwargs)
            assert resp.status_code == 401
            assert resp.headers.get("www-authenticate") == "Bearer"
            assert resp.json() == {"detail": "Unauthorized"}

        monkeypatch.setenv("RAG_API_KEY", "mcp-secret-token")
        bad_headers_cases: list[Any] = [
            {"Accept": "application/json, text/event-stream"},
            {
                "Authorization": "Basic mcp-secret-token",
                "Accept": "application/json, text/event-stream",
            },
            {"Authorization": "Bearer ", "Accept": "application/json, text/event-stream"},
            {
                "Authorization": "Bearer wrong-token",
                "Accept": "application/json, text/event-stream",
            },
            [
                (b"authorization", b"Bearer caf\xe9"),
                (b"accept", b"application/json, text/event-stream"),
            ],
            [
                (b"authorization", b"Bearer mcp-secret-token"),
                (b"authorization", b"Bearer mcp-secret-token"),
            ],
        ]
        for bad_headers in bad_headers_cases:
            post_resp = client.post("/mcp", headers=bad_headers, json=init_payload)
            assert post_resp.status_code == 401
            assert post_resp.headers.get("www-authenticate") == "Bearer"
            assert post_resp.json() == {"detail": "Unauthorized"}

            get_resp = client.get("/mcp", headers=bad_headers)
            assert get_resp.status_code == 401
            assert get_resp.headers.get("www-authenticate") == "Bearer"
            assert get_resp.json() == {"detail": "Unauthorized"}


def test_mcp_streamable_http_tools_list_and_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    token = "remote-mcp-secret"
    monkeypatch.setenv("RAG_API_KEY", token)
    qdrant = _seed_qdrant_posts(tmp_path)

    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        text="Bob discussed Cloud Run MCP [Bob](https://www.linkedin.com/feed/update/urn:li:activity:202)."
    )

    with _mcp_test_client(qdrant, mock_genai=mock_genai) as client:
        # Simulate non-localhost Cloud Run Host header to verify DNS rebinding settings
        cloud_host = "linkedin-saved-rag-abc123.a.run.app"
        session_id = _initialize_session(client, token, host=cloud_host)
        headers = _mcp_headers(token, session_id=session_id)
        headers["Host"] = cloud_host

        list_resp = client.post(
            "/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200
        tools = _parse_jsonrpc_response(list_resp)["result"]["tools"]
        tool_by_name = {tool["name"]: tool for tool in tools}
        assert set(tool_by_name.keys()) == {
            "search_saved_posts",
            "get_saved_post",
            "ask_saved_posts",
            "annotate_post",
            "list_facets",
            "get_library_analytics",
        }
        assert "after_date" in tool_by_name["search_saved_posts"]["inputSchema"]["properties"]
        assert "user_tags" in tool_by_name["search_saved_posts"]["inputSchema"]["properties"]
        assert "group_by_author" in tool_by_name["search_saved_posts"]["inputSchema"]["properties"]
        assert "post_urn" in tool_by_name["get_saved_post"]["inputSchema"]["properties"]
        assert "post_urn" in tool_by_name["annotate_post"]["inputSchema"]["properties"]
        assert "field" in tool_by_name["list_facets"]["inputSchema"]["properties"]
        assert "metric" in tool_by_name["get_library_analytics"]["inputSchema"]["properties"]

        # 1. search_saved_posts without after_date returns both posts
        search_all_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search_saved_posts",
                    "arguments": {"q": "hybrid search", "limit": 10},
                },
            },
        )
        assert search_all_resp.status_code == 200
        all_results = _extract_tool_payload(search_all_resp)
        assert {item["post_urn"] for item in all_results} == {
            "urn:li:activity:101",
            "urn:li:activity:202",
        }

        # 2. search_saved_posts with after_date filters out the January post
        search_after_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "search_saved_posts",
                    "arguments": {
                        "q": "hybrid search",
                        "limit": 10,
                        "after_date": "2026-02-01",
                    },
                },
            },
        )
        assert search_after_resp.status_code == 200
        filtered_results = _extract_tool_payload(search_after_resp)
        assert [item["post_urn"] for item in filtered_results] == ["urn:li:activity:202"]

        # 3. Invalid after_date surfaces an MCP tool error
        bad_date_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "search_saved_posts",
                    "arguments": {"q": "hybrid", "after_date": "02/01/2026"},
                },
            },
        )
        assert bad_date_resp.status_code == 200
        assert _parse_jsonrpc_response(bad_date_resp)["result"]["isError"] is True

        # 4. get_saved_post found (including whitespace stripping) & not_found
        found_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "get_saved_post",
                    "arguments": {"post_urn": "  urn:li:activity:202  "},
                },
            },
        )
        assert found_resp.status_code == 200
        found_payload = _extract_tool_payload(found_resp)
        assert found_payload["post_urn"] == "urn:li:activity:202"
        assert found_payload["author_name"] == "Bob"
        assert found_payload["ai_tags"] == ["mcp", "hybrid-search"]
        assert found_payload["content_sha256"]
        assert isinstance(found_payload["ingested_at"], int)

        missing_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "get_saved_post",
                    "arguments": {"post_urn": "  urn:li:activity:999999  "},
                },
            },
        )
        assert missing_resp.status_code == 200
        assert _extract_tool_payload(missing_resp) == {
            "error": "not_found",
            "post_urn": "urn:li:activity:999999",
        }

        # 5. ask_saved_posts returns answer + sources
        ask_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "ask_saved_posts",
                    "arguments": {"query": "What did Bob say about MCP?", "top_k": 2},
                },
            },
        )
        assert ask_resp.status_code == 200
        ask_payload = _extract_tool_payload(ask_resp)
        assert "urn:li:activity:202" in ask_payload["answer"]
        assert len(ask_payload["sources"]) == 2
        mock_genai.models.generate_content.assert_called_once()

        # 6. list_facets over Streamable HTTP MCP returns tags facet counts
        facets_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "list_facets",
                    "arguments": {"field": "tags", "limit": 10},
                },
            },
        )
        assert facets_resp.status_code == 200
        facets_payload = _extract_tool_payload(facets_resp)
        assert facets_payload["total_matching"] == 2
        assert {item["value"] for item in facets_payload["facets"]["tags"]} == {
            "qdrant",
            "vectors",
            "mcp",
            "hybrid-search",
        }

        # 7. Authenticated GET /mcp without session ID reaches MCP transport (400, not 401/307)
        get_no_session = client.get(
            "/mcp",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "text/event-stream",
                "Host": cloud_host,
            },
        )
        assert get_no_session.status_code == 400

        # 7. Authenticated DELETE /mcp terminates the active session cleanly
        del_resp = client.delete(
            "/mcp",
            headers={
                "Authorization": f"Bearer {token}",
                "Mcp-Session-Id": session_id,
                "Host": cloud_host,
            },
        )
        assert del_resp.status_code in (200, 204)


def test_repeated_testclient_lifespan_contexts_do_not_conflict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    token = "repeat-lifespan-token"
    monkeypatch.setenv("RAG_API_KEY", token)
    qdrant = _seed_qdrant_posts(tmp_path)

    for _ in range(3):
        with _mcp_test_client(qdrant) as client:
            session_id = _initialize_session(client, token)
            list_resp = client.post(
                "/mcp",
                headers=_mcp_headers(token, session_id=session_id),
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
            assert list_resp.status_code == 200
            tools = _parse_jsonrpc_response(list_resp)["result"]["tools"]
            assert len(tools) == 6


def test_get_point_by_urn_handles_blank_missing_and_present(tmp_path: Path) -> None:
    qdrant = _seed_qdrant_posts(tmp_path)

    assert get_point_by_urn(qdrant, "   ") is None
    assert get_point_by_urn(qdrant, "urn:li:activity:nonexistent") is None

    payload = get_point_by_urn(qdrant, " urn:li:activity:101 ")
    assert payload is not None
    assert payload["post_urn"] == "urn:li:activity:101"
    assert payload["author_name"] == "Alice"
