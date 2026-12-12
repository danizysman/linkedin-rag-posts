"""FastAPI service for ingesting, searching, and asking questions over LinkedIn saved posts."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field, field_validator
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from src.analytics import (
    SnapshotNotFoundError,
    compact_snapshot,
    get_library_analytics_summary,
)
from src.annotations import PostNotFoundError, update_post_annotations
from src.config import Settings
from src.db import (
    DateField,
    FilterMode,
    SortField,
    ensure_collection,
    get_dense_model,
    get_facets,
    get_qdrant_client,
    get_sparse_model,
    search_posts,
)
from src.enrich import get_genai_client
from src.ingest import ingest_export, ingest_records
from src.mcp_server import mcp
from src.rag import SearchResult, synthesize_answer, to_search_result
from src.schemas import (
    AnnotationUpdateRequest,
    CompactSnapshotResponse,
    FacetsResponse,
    IngestionManifest,
    LibraryAnalyticsResponse,
    PostAnnotationsResponse,
)
from src.storage import ExportStorage, get_export_storage

logger = logging.getLogger(__name__)

_COMPACTION_LOCK = threading.Lock()
_COMPACTION_STATE_LOCK = threading.Lock()
_compaction_pending = False

MAX_EXPORT_BYTES = 15 * 1024 * 1024
MAX_EXPORT_ROWS = 5000
EXPORT_ID_RE = re.compile(r"exp_[a-z0-9]+")


class IngestResponse(BaseModel):
    ingested: int
    skipped: int
    failed: int


class SearchResponse(BaseModel):
    results: list[SearchResult]


class _PostFilterFields(BaseModel):
    author_name: str | None = None
    ai_tags: list[str] | None = None
    after_ts: int | None = None
    before_ts: int | None = None
    date_field: DateField = "posted_ts"
    sort_by: SortField = "relevance"
    user_tags: list[str] | None = None
    filter_mode: FilterMode = "any"
    collections: list[str] | None = None
    is_read: bool | None = None
    is_starred: bool | None = None
    content_type: str | None = None
    group_by_author: bool = False


class SearchRequest(_PostFilterFields):
    query: str | None = Field(default=None, max_length=2000)
    limit: int = Field(default=10, ge=1, le=50)


class AskRequest(_PostFilterFields):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank.")
        return value


def _filter_kwargs(filters: _PostFilterFields) -> dict[str, Any]:
    """Extract shared search filter keyword arguments for search_posts."""
    return {
        "author_name": filters.author_name,
        "ai_tags": filters.ai_tags,
        "after_ts": filters.after_ts,
        "before_ts": filters.before_ts,
        "date_field": filters.date_field,
        "sort_by": filters.sort_by,
        "user_tags": filters.user_tags,
        "filter_mode": filters.filter_mode,
        "collections": filters.collections,
        "is_read": filters.is_read,
        "is_starred": filters.is_starred,
        "content_type": filters.content_type,
        "group_by_author": filters.group_by_author,
    }


class AskResponse(BaseModel):
    answer: str
    sources: list[SearchResult]


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    client = get_qdrant_client()
    ensure_collection(client)
    get_dense_model()
    get_sparse_model()
    fastapi_app.state.mcp_http_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
        ),
    )
    async with mcp.session_manager.run():
        yield


def _is_valid_bearer_header(authorization: str | None) -> bool:
    """Validate Authorization: Bearer <RAG_API_KEY> in constant time, failing closed."""
    expected = (Settings().rag_api_key or "").strip()
    if not expected or not authorization:
        return False

    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return False

    return hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))


def _extract_bearer_header_from_scope(scope: Scope) -> str | None:
    """Extract a single UTF-8 Authorization header from an ASGI scope, or None."""
    auth_values = [
        value for name, value in scope.get("headers", ()) if name.lower() == b"authorization"
    ]
    if len(auth_values) != 1:
        return None
    try:
        return auth_values[0].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Unauthorized",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_bearer_auth(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """FastAPI dependency enforcing constant-time Authorization: Bearer <RAG_API_KEY>."""
    if not _is_valid_bearer_header(authorization):
        raise _unauthorized()


class _AuthenticatedMCPApp:
    """ASGI dispatcher guarding the Streamable HTTP MCP sub-app with Bearer auth."""

    def __init__(self, fastapi_app: FastAPI) -> None:
        self._app = fastapi_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            mcp_app = getattr(self._app.state, "mcp_http_app", None)
            if mcp_app is not None:
                await mcp_app(scope, receive, send)
            return

        auth_header = _extract_bearer_header_from_scope(scope)
        if not _is_valid_bearer_header(auth_header):
            response = JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        mcp_app = getattr(self._app.state, "mcp_http_app", None)
        if mcp_app is None:
            response = JSONResponse(
                status_code=503,
                content={"detail": "MCP server is not initialized"},
            )
            await response(scope, receive, send)
            return

        await mcp_app(scope, receive, send)


app = FastAPI(
    title="LinkedIn Saved Posts RAG",
    version="0.1.0",
    lifespan=lifespan,
)
app.router.routes.append(
    Route(
        "/mcp",
        endpoint=_AuthenticatedMCPApp(app),
        methods=["GET", "POST", "DELETE"],
        include_in_schema=False,
    )
)


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request stream, failing with 413 as soon as payload exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Payload exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks, failing with 413 if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while chunk := await upload.read(chunk_size):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Payload exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_export_json_array(raw_bytes: bytes) -> list[object]:
    """Decode UTF-8 JSON bytes and validate that the root value is a bounded list."""
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc

    if not isinstance(data, list):
        raise HTTPException(status_code=400, detail="Expected a JSON array of posts.")

    if len(data) > MAX_EXPORT_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Export batch exceeds maximum allowed count of {MAX_EXPORT_ROWS} posts.",
        )
    return data


@app.get("/health")
def health() -> dict[str, str]:
    """Healthcheck endpoint for local and Cloud Run probes."""
    return {"status": "ok"}


@app.get("/v1/auth/check", dependencies=[Depends(require_bearer_auth)])
def auth_check() -> dict[str, str]:
    """Authenticated probe used by clients to verify RAG_API_KEY connectivity."""
    return {"status": "ok"}


def _drain_pending_compactions_and_release(
    *,
    qdrant: Any,
    storage: ExportStorage,
) -> None:
    """Run any queued compaction passes while holding _COMPACTION_LOCK, then release it."""
    global _compaction_pending
    owns_lock = True
    try:
        while True:
            with _COMPACTION_STATE_LOCK:
                if not _compaction_pending:
                    _COMPACTION_LOCK.release()
                    owns_lock = False
                    return
                _compaction_pending = False
            try:
                result = compact_snapshot(client=qdrant, storage=storage)
                logger.info(
                    "Background snapshot compaction completed: row_count=%d duration_ms=%d uri=%s",
                    result.row_count,
                    result.duration_ms,
                    result.snapshot_uri,
                )
            except Exception:
                logger.exception("Background snapshot compaction failed.")
    except BaseException:
        if owns_lock:
            _COMPACTION_LOCK.release()
        raise


def _run_background_snapshot_compaction(
    *,
    qdrant: Any,
    storage: ExportStorage,
) -> None:
    """Compact snapshots/posts.parquet in the background without overlapping runs."""
    global _compaction_pending
    with _COMPACTION_STATE_LOCK:
        if not _COMPACTION_LOCK.acquire(blocking=False):
            _compaction_pending = True
            logger.info("Snapshot compaction already in progress; queued follow-up pass.")
            return
        _compaction_pending = True

    _drain_pending_compactions_and_release(qdrant=qdrant, storage=storage)


def _run_manual_snapshot_compaction(
    *,
    qdrant: Any,
    storage: ExportStorage,
) -> CompactSnapshotResponse:
    """Serialize manual snapshot compaction and drain any trailing queued export pass."""
    global _compaction_pending
    _COMPACTION_LOCK.acquire()
    try:
        with _COMPACTION_STATE_LOCK:
            _compaction_pending = False
        return compact_snapshot(client=qdrant, storage=storage)
    finally:
        _drain_pending_compactions_and_release(qdrant=qdrant, storage=storage)


@app.post(
    "/v1/exports",
    response_model=IngestionManifest,
    dependencies=[Depends(require_bearer_auth)],
)
async def create_export_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
) -> IngestionManifest:
    """Archive raw LinkedIn export JSON, run delta ETL, and return IngestionManifest."""
    media_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(status_code=415, detail="Content-Type must be application/json.")

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            content_length = int(content_length_hdr)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from exc
        if content_length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if content_length > MAX_EXPORT_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Payload exceeds maximum allowed size of {MAX_EXPORT_BYTES} bytes.",
            )

    raw_bytes = await _read_bounded_body(request, MAX_EXPORT_BYTES)
    data = _parse_export_json_array(raw_bytes)

    export_id = f"exp_{uuid.uuid4().hex}"
    cfg = Settings()
    storage = get_export_storage()
    source_blob = await asyncio.to_thread(storage.write_raw_export, export_id, raw_bytes)
    qdrant = get_qdrant_client()
    manifest = await ingest_export(
        raw_rows=data,
        export_id=export_id,
        source_blob=source_blob,
        storage=storage,
        qdrant_client=qdrant,
        settings=cfg,
    )
    ingested_count = manifest.new_count + manifest.updated_count
    if ingested_count > 0:
        background_tasks.add_task(
            _run_background_snapshot_compaction,
            qdrant=qdrant,
            storage=storage,
        )
    return manifest


@app.get(
    "/v1/exports/{export_id}",
    response_model=IngestionManifest,
    dependencies=[Depends(require_bearer_auth)],
)
async def get_export_manifest_endpoint(export_id: str) -> IngestionManifest:
    """Retrieve a persisted IngestionManifest by export_id."""
    if not EXPORT_ID_RE.fullmatch(export_id):
        raise HTTPException(status_code=400, detail="Invalid export_id format.")

    storage = get_export_storage()
    manifest = await asyncio.to_thread(storage.read_manifest, export_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Export {export_id} not found.")
    return manifest


@app.patch(
    "/v1/posts/{post_urn}",
    response_model=PostAnnotationsResponse,
    dependencies=[Depends(require_bearer_auth)],
)
async def update_post_annotations_endpoint(
    post_urn: str,
    body: AnnotationUpdateRequest,
) -> PostAnnotationsResponse:
    """Mutate user-owned post annotations in-place and append a GCS audit event."""
    qdrant = get_qdrant_client()
    storage = get_export_storage()
    try:
        return await asyncio.to_thread(
            update_post_annotations,
            post_urn,
            body,
            client=qdrant,
            storage=storage,
        )
    except PostNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Post {post_urn} not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get(
    "/v1/facets",
    response_model=FacetsResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def facets_endpoint(
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    is_read: Annotated[bool | None, Query()] = None,
    is_starred: Annotated[bool | None, Query()] = None,
    collection: Annotated[str | None, Query()] = None,
    posted_after: Annotated[int | None, Query()] = None,
    posted_before: Annotated[int | None, Query()] = None,
) -> FacetsResponse:
    """Return faceted counts across tags, user_tags, collections, authors, and content types."""
    client = get_qdrant_client()
    return get_facets(
        client=client,
        limit=limit,
        is_read=is_read,
        is_starred=is_starred,
        collection=collection,
        posted_after=posted_after,
        posted_before=posted_before,
    )


@app.post(
    "/v1/admin/compact-snapshot",
    response_model=CompactSnapshotResponse,
    dependencies=[Depends(require_bearer_auth)],
)
async def compact_snapshot_endpoint() -> CompactSnapshotResponse:
    """Scroll Qdrant payloads, build posts.parquet, and upload it atomically to storage."""
    qdrant = get_qdrant_client()
    storage = get_export_storage()
    return await asyncio.to_thread(_run_manual_snapshot_compaction, qdrant=qdrant, storage=storage)


@app.get(
    "/v1/analytics",
    response_model=LibraryAnalyticsResponse,
    dependencies=[Depends(require_bearer_auth)],
)
async def analytics_endpoint() -> LibraryAnalyticsResponse:
    """Query the compacted Parquet snapshot via embedded DuckDB for bounded SQL rollups."""
    storage = get_export_storage()
    try:
        return await asyncio.to_thread(get_library_analytics_summary, storage=storage)
    except SnapshotNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_bearer_auth)],
)
async def ingest_endpoint(file: Annotated[UploadFile, File(...)]) -> IngestResponse:
    """Ingest an uploaded LinkedIn Saved Post Hero JSON export."""
    raw = await _read_bounded_upload(file, MAX_EXPORT_BYTES)
    data = _parse_export_json_array(raw)

    result = ingest_records(data)
    return IngestResponse(**result)


@app.get(
    "/search",
    response_model=SearchResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def search_endpoint(
    q: Annotated[str | None, Query(max_length=2000)] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    author_name: Annotated[str | None, Query()] = None,
    ai_tags: Annotated[list[str] | None, Query()] = None,
    after_ts: Annotated[int | None, Query()] = None,
    before_ts: Annotated[int | None, Query()] = None,
    date_field: Annotated[DateField, Query()] = "posted_ts",
    sort_by: Annotated[SortField, Query()] = "relevance",
    user_tags: Annotated[list[str] | None, Query()] = None,
    filter_mode: Annotated[FilterMode, Query()] = "any",
    collections: Annotated[list[str] | None, Query()] = None,
    is_read: Annotated[bool | None, Query()] = None,
    is_starred: Annotated[bool | None, Query()] = None,
    content_type: Annotated[str | None, Query()] = None,
    group_by_author: Annotated[bool, Query()] = False,
) -> SearchResponse:
    """Hybrid search (or query-less browse) with fuzzy author, tag, date, and sort options."""
    client = get_qdrant_client()
    points = search_posts(
        client=client,
        query=q,
        limit=limit,
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=after_ts,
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
    return SearchResponse(results=[to_search_result(pt) for pt in points])


@app.post(
    "/v1/search",
    response_model=SearchResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def v1_search_endpoint(body: SearchRequest) -> SearchResponse:
    """Hybrid search (or query-less browse) with V2 filters and optional author grouping."""
    client = get_qdrant_client()
    points = search_posts(
        client=client,
        query=body.query,
        limit=body.limit,
        **_filter_kwargs(body),
    )
    return SearchResponse(results=[to_search_result(pt) for pt in points])


@app.post(
    "/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def ask_endpoint(body: AskRequest) -> AskResponse:
    """Retrieve top-k hybrid results and synthesize a cited answer with gemini-3.8-flash."""
    client = get_qdrant_client()
    points = search_posts(
        client=client,
        query=body.query,
        limit=body.top_k,
        **_filter_kwargs(body),
    )
    sources = [to_search_result(pt) for pt in points]
    answer = synthesize_answer(
        query=body.query,
        sources=sources,
        client=get_genai_client(),
    )
    return AskResponse(answer=answer, sources=sources)


@app.post(
    "/v1/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def v1_ask_endpoint(body: AskRequest) -> AskResponse:
    """V2 alias for POST /ask supporting extended filters and author grouping."""
    return ask_endpoint(body)
