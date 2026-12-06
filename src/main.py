"""FastAPI service for ingesting, searching, and asking questions over LinkedIn saved posts."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from src.config import Settings
from src.db import (
    DateField,
    ensure_collection,
    get_dense_model,
    get_qdrant_client,
    get_sparse_model,
    hybrid_search,
)
from src.enrich import get_genai_client
from src.ingest import ingest_export, ingest_records
from src.schemas import IngestionManifest
from src.storage import get_export_storage

MAX_EXPORT_BYTES = 15 * 1024 * 1024
EXPORT_ID_RE = re.compile(r"exp_[a-z0-9]+")

RAG_MODEL = "gemini-3.8-flash"

RAG_PROMPT = """You are a helpful assistant answering questions using the user's saved LinkedIn posts.
Use ONLY the provided posts as sources. Cite every claim inline using markdown links to the post's `post_url` (e.g. [Author Name](post_url)).
If the provided posts do not contain enough information, say so clearly.

Question: {query}

Sources:
{context}
"""


class IngestResponse(BaseModel):
    ingested: int
    skipped: int
    failed: int


class SearchResult(BaseModel):
    score: float
    post_urn: str
    post_url: str | None = None
    author_name: str = ""
    post_text: str = ""
    ai_tags: list[str] = Field(default_factory=list)
    ai_summary: str = ""
    has_image: bool = False
    is_company_post: bool = False
    posted_ts: int | None = None
    saved_ts: int | None = None


class SearchResponse(BaseModel):
    results: list[SearchResult]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    author_name: str | None = None
    ai_tags: list[str] | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SearchResult]


def to_search_result(point: Any) -> SearchResult:
    """Convert a Qdrant ScoredPoint into a SearchResult model."""
    payload = point.payload or {}
    return SearchResult(
        score=float(point.score),
        post_urn=str(payload.get("post_urn", point.id)),
        post_url=payload.get("post_url"),
        author_name=payload.get("author_name") or "",
        post_text=payload.get("post_text") or "",
        ai_tags=list(payload.get("ai_tags") or []),
        ai_summary=payload.get("ai_summary") or "",
        has_image=bool(payload.get("has_image", False)),
        is_company_post=bool(payload.get("is_company_post", False)),
        posted_ts=payload.get("posted_ts"),
        saved_ts=payload.get("saved_ts"),
    )


def synthesize_answer(query: str, sources: list[SearchResult]) -> str:
    """Synthesize a cited markdown answer from retrieved SearchResult sources."""
    if not sources:
        return "No matching saved posts were found to answer your question."

    context_blocks = [
        (
            f"[{idx}] Author: {src.author_name or 'Unknown'}\n"
            f"URL: {src.post_url or 'N/A'}\n"
            f"Tags: {', '.join(src.ai_tags)}\n"
            f"Summary: {src.ai_summary}\n"
            f"Text: {src.post_text}"
        )
        for idx, src in enumerate(sources, start=1)
    ]
    prompt = RAG_PROMPT.format(query=query, context="\n\n---\n\n".join(context_blocks))
    response = get_genai_client().models.generate_content(
        model=RAG_MODEL,
        contents=prompt,
    )
    return (response.text or "").strip()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    client = get_qdrant_client()
    ensure_collection(client)
    get_dense_model()
    get_sparse_model()
    yield


app = FastAPI(
    title="LinkedIn Saved Posts RAG",
    version="0.1.0",
    lifespan=lifespan,
)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Unauthorized",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_bearer_auth(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Validate Authorization: Bearer <RAG_API_KEY> in constant time, failing closed."""
    expected = (Settings().rag_api_key or "").strip()
    if not expected or not authorization:
        raise _unauthorized()

    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise _unauthorized()

    if not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise _unauthorized()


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


@app.get("/health")
def health() -> dict[str, str]:
    """Healthcheck endpoint for local and Cloud Run probes."""
    return {"status": "ok"}


@app.get("/v1/auth/check", dependencies=[Depends(require_bearer_auth)])
def auth_check() -> dict[str, str]:
    """Authenticated probe used by clients to verify RAG_API_KEY connectivity."""
    return {"status": "ok"}


@app.post(
    "/v1/exports",
    response_model=IngestionManifest,
    dependencies=[Depends(require_bearer_auth)],
)
async def create_export_endpoint(request: Request) -> IngestionManifest:
    """Archive raw LinkedIn export JSON, run delta ETL, and return IngestionManifest."""
    media_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(status_code=415, detail="Content-Type must be application/json.")

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            if int(content_length_hdr) > MAX_EXPORT_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Payload exceeds maximum allowed size of {MAX_EXPORT_BYTES} bytes.",
                )
        except ValueError:
            pass

    raw_bytes = await _read_bounded_body(request, MAX_EXPORT_BYTES)

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    if not isinstance(data, list):
        raise HTTPException(status_code=400, detail="Expected a JSON array of posts.")

    export_id = f"exp_{uuid.uuid4().hex}"
    cfg = Settings()
    storage = get_export_storage()
    source_blob = await asyncio.to_thread(storage.write_raw_export, export_id, raw_bytes)
    qdrant = get_qdrant_client()
    return await ingest_export(
        raw_rows=data,
        export_id=export_id,
        source_blob=source_blob,
        storage=storage,
        qdrant_client=qdrant,
        settings=cfg,
    )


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


@app.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_bearer_auth)],
)
async def ingest_endpoint(file: Annotated[UploadFile, File(...)]) -> IngestResponse:
    """Ingest an uploaded LinkedIn Saved Post Hero JSON export."""
    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON file: {exc}") from exc

    if not isinstance(data, list):
        raise HTTPException(status_code=400, detail="Expected a JSON array of posts.")

    result = ingest_records(data)
    return IngestResponse(**result)


@app.get(
    "/search",
    response_model=SearchResponse,
    dependencies=[Depends(require_bearer_auth)],
)
def search_endpoint(
    q: Annotated[str, Query(min_length=1)],
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    author_name: Annotated[str | None, Query()] = None,
    ai_tags: Annotated[list[str] | None, Query()] = None,
    after_ts: Annotated[int | None, Query()] = None,
    before_ts: Annotated[int | None, Query()] = None,
    date_field: Annotated[DateField, Query()] = "posted_ts",
) -> SearchResponse:
    """Hybrid dense + BM25 sparse search fused with RRF and optional payload/date filters."""
    client = get_qdrant_client()
    points = hybrid_search(
        client=client,
        query=q,
        limit=limit,
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=after_ts,
        before_ts=before_ts,
        date_field=date_field,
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
    points = hybrid_search(
        client=client,
        query=body.query,
        limit=body.top_k,
        author_name=body.author_name,
        ai_tags=body.ai_tags,
    )
    sources = [to_search_result(pt) for pt in points]
    answer = synthesize_answer(query=body.query, sources=sources)
    return AskResponse(answer=answer, sources=sources)
