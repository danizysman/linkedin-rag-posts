"""Qdrant connection, collection setup, FastEmbed models, and hybrid search."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.schemas.exports import FailedRowRecord, RawSavedPost

COLLECTION_NAME = Settings().qdrant_collection
DENSE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DENSE_VECTOR_SIZE = 384
SPARSE_MODEL_NAME = "Qdrant/bm25"

DateField = Literal["posted_ts", "saved_ts"]
PostClassification = Literal["new", "updated", "skipped"]
VALID_DATE_FIELDS = {"posted_ts", "saved_ts"}

PAYLOAD_INDEXES: list[tuple[str, models.PayloadSchemaType]] = [
    ("author_name", models.PayloadSchemaType.KEYWORD),
    ("ai_tags", models.PayloadSchemaType.KEYWORD),
    ("has_image", models.PayloadSchemaType.BOOL),
    ("is_company_post", models.PayloadSchemaType.BOOL),
    ("posted_ts", models.PayloadSchemaType.INTEGER),
    ("saved_ts", models.PayloadSchemaType.INTEGER),
]


@dataclass(frozen=True)
class ExistingPointMeta:
    """Stored fingerprint and initial ingestion timestamp for an existing Qdrant point."""

    content_sha256: str | None
    ingested_at: int | None


@dataclass(frozen=True)
class ClassifiedPost:
    """Validated post paired with deterministic ID, hash, classification, and timestamps."""

    point_id: str
    post: RawSavedPost
    content_sha256: str
    classification: PostClassification
    ingested_at: int
    updated_at: int


@dataclass(frozen=True)
class DeduplicationResult:
    """Validated unique posts alongside quarantined rows and intra-file duplicate count."""

    posts: list[RawSavedPost]
    failed_rows: list[FailedRowRecord]
    intra_file_duplicates: int


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Create a QdrantClient configured from Settings or current environment variables."""
    cfg = settings or Settings()
    return QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key or None)


def make_point_id(post_urn: str) -> str:
    """Generate a deterministic UUIDv5 point ID from a canonical LinkedIn post URN."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, post_urn.strip()))


def _normalize_text(value: str | None) -> str:
    """Strip surrounding whitespace and normalize CRLF line endings."""
    return (value or "").strip().replace("\r\n", "\n")


def compute_content_sha256(post: RawSavedPost) -> str:
    """Compute a deterministic SHA-256 hex digest over normalized post content fields."""
    parts = [
        _normalize_text(post.post_text),
        _normalize_text(post.post_image_alt),
        _normalize_text(post.author_name),
        _normalize_text(post.author_profile_url),
        _normalize_text(post.post_url),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _parse_optional_int(value: Any) -> int | None:
    """Coerce non-boolean numeric payload values to int, returning None otherwise."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _extract_raw_urn(row: dict[str, Any]) -> str | None:
    """Extract post_urn safely as a string or None for quarantine records."""
    raw_urn = row.get("post_urn")
    if raw_urn is None:
        return None
    return raw_urn if isinstance(raw_urn, str) else str(raw_urn)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError details into a compact single-line summary."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(segment) for segment in err.get("loc", ()))
        msg = err.get("msg", "Validation error")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def deduplicate_and_validate_posts(raw_rows: list[Any]) -> DeduplicationResult:
    """Validate raw rows against RawSavedPost, quarantine failures, and deduplicate by post_urn."""
    deduped: dict[str, RawSavedPost] = {}
    failed_rows: list[FailedRowRecord] = []
    intra_file_duplicates = 0

    for row_index, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            failed_rows.append(
                FailedRowRecord(
                    row_index=row_index,
                    raw_urn=None,
                    error=f"Expected dict row, got {type(row).__name__}",
                    raw_payload={"raw_value": row},
                )
            )
            continue

        try:
            post = RawSavedPost.model_validate(row)
        except ValidationError as exc:
            failed_rows.append(
                FailedRowRecord(
                    row_index=row_index,
                    raw_urn=_extract_raw_urn(row),
                    error=_format_validation_error(exc),
                    raw_payload=row,
                )
            )
            continue

        existing = deduped.get(post.post_urn)
        if existing is None:
            deduped[post.post_urn] = post
            continue

        intra_file_duplicates += 1
        if len(_normalize_text(post.post_text)) > len(_normalize_text(existing.post_text)):
            deduped[post.post_urn] = post

    return DeduplicationResult(
        posts=list(deduped.values()),
        failed_rows=failed_rows,
        intra_file_duplicates=intra_file_duplicates,
    )


@lru_cache(maxsize=1)
def get_dense_model() -> TextEmbedding:
    """Return the cached multilingual dense FastEmbed model."""
    return TextEmbedding(model_name=DENSE_MODEL_NAME)


@lru_cache(maxsize=1)
def get_sparse_model() -> SparseTextEmbedding:
    """Return the cached BM25 sparse FastEmbed model."""
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def ensure_collection(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Create the collection and any missing payload indexes idempotently."""
    existing_indexes: set[str] = set()
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
    else:
        info = client.get_collection(collection_name)
        existing_indexes = set((info.payload_schema or {}).keys())

    for field_name, field_schema in PAYLOAD_INDEXES:
        if field_name in existing_indexes:
            continue
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
        )


def get_existing_ids(
    client: QdrantClient,
    point_ids: list[str],
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = 500,
) -> set[str]:
    """Return the subset of point_ids that already exist in Qdrant."""
    existing: set[str] = set()
    for i in range(0, len(point_ids), chunk_size):
        chunk = point_ids[i : i + chunk_size]
        points = client.retrieve(
            collection_name=collection_name,
            ids=chunk,
            with_payload=False,
            with_vectors=False,
        )
        existing.update(str(pt.id) for pt in points)
    return existing


def get_existing_point_metadata(
    client: QdrantClient,
    point_ids: list[str],
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = 500,
) -> dict[str, ExistingPointMeta]:
    """Batch-retrieve content_sha256 and ingested_at metadata for existing Qdrant point IDs."""
    if not point_ids:
        return {}
    metadata: dict[str, ExistingPointMeta] = {}
    for i in range(0, len(point_ids), chunk_size):
        chunk = point_ids[i : i + chunk_size]
        points = client.retrieve(
            collection_name=collection_name,
            ids=chunk,
            with_payload=["content_sha256", "ingested_at"],
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            raw_sha = payload.get("content_sha256")
            content_sha256 = raw_sha if isinstance(raw_sha, str) and raw_sha else None
            metadata[str(pt.id)] = ExistingPointMeta(
                content_sha256=content_sha256,
                ingested_at=_parse_optional_int(payload.get("ingested_at")),
            )
    return metadata


def get_point_by_urn(
    client: QdrantClient,
    post_urn: str,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any] | None:
    """Retrieve a single stored post payload by canonical LinkedIn post URN."""
    canonical = post_urn.strip()
    if not canonical:
        return None
    points = client.retrieve(
        collection_name=collection_name,
        ids=[make_point_id(canonical)],
        with_payload=True,
        with_vectors=False,
    )
    if not points:
        return None
    return dict(points[0].payload or {})


def classify_posts(
    client: QdrantClient,
    posts: list[RawSavedPost],
    collection_name: str = COLLECTION_NAME,
    now_ts: int | None = None,
) -> list[ClassifiedPost]:
    """Classify validated posts as new, updated, or skipped against Qdrant metadata."""
    if not posts:
        return []

    effective_now = now_ts if now_ts is not None else int(time.time())
    candidates = [
        (make_point_id(post.post_urn), post, compute_content_sha256(post)) for post in posts
    ]
    unique_point_ids = list(dict.fromkeys(point_id for point_id, _, _ in candidates))
    existing_meta = get_existing_point_metadata(
        client,
        unique_point_ids,
        collection_name=collection_name,
    )

    classified: list[ClassifiedPost] = []
    for point_id, post, content_sha256 in candidates:
        existing = existing_meta.get(point_id)
        if existing is None:
            classification: PostClassification = "new"
            ingested_at = effective_now
            updated_at = effective_now
        elif existing.content_sha256 != content_sha256:
            classification = "updated"
            ingested_at = (
                existing.ingested_at if existing.ingested_at is not None else effective_now
            )
            updated_at = effective_now
        else:
            classification = "skipped"
            ingested_at = (
                existing.ingested_at if existing.ingested_at is not None else effective_now
            )
            updated_at = ingested_at

        classified.append(
            ClassifiedPost(
                point_id=point_id,
                post=post,
                content_sha256=content_sha256,
                classification=classification,
                ingested_at=ingested_at,
                updated_at=updated_at,
            )
        )
    return classified


def embed_texts(
    texts: list[str],
) -> tuple[list[list[float]], list[models.SparseVector]]:
    """Compute dense and BM25 sparse embeddings for a batch of texts."""
    dense_vecs = [vec.tolist() for vec in get_dense_model().embed(texts)]
    sparse_vecs = [
        models.SparseVector(
            indices=sp.indices.tolist(),
            values=sp.values.tolist(),
        )
        for sp in get_sparse_model().embed(texts)
    ]
    return dense_vecs, sparse_vecs


def build_filter(
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    date_field: DateField = "posted_ts",
) -> models.Filter | None:
    """Build an optional Qdrant Filter for author_name, ai_tags, and timestamp range."""
    if date_field not in VALID_DATE_FIELDS:
        raise ValueError(f"Unsupported date_field: {date_field}")

    conditions: list[models.Condition] = []
    if author_name:
        conditions.append(
            models.FieldCondition(
                key="author_name",
                match=models.MatchValue(value=author_name),
            )
        )
    if ai_tags:
        normalized = [tag.strip().lower() for tag in ai_tags if tag.strip()]
        if normalized:
            conditions.append(
                models.FieldCondition(
                    key="ai_tags",
                    match=models.MatchAny(any=normalized),
                )
            )
    if after_ts is not None or before_ts is not None:
        conditions.append(
            models.FieldCondition(
                key=date_field,
                range=models.Range(gte=after_ts, lte=before_ts),
            )
        )
    return models.Filter(must=conditions) if conditions else None


def hybrid_search(
    client: QdrantClient,
    query: str,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    date_field: DateField = "posted_ts",
    collection_name: str = COLLECTION_NAME,
) -> list[models.ScoredPoint]:
    """Run hybrid dense + BM25 sparse search fused with Reciprocal Rank Fusion."""
    dense_query = next(iter(get_dense_model().query_embed(query))).tolist()
    sparse_raw = next(iter(get_sparse_model().query_embed(query)))
    sparse_query = models.SparseVector(
        indices=sparse_raw.indices.tolist(),
        values=sparse_raw.values.tolist(),
    )

    query_filter = build_filter(
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=after_ts,
        before_ts=before_ts,
        date_field=date_field,
    )
    prefetch_limit = max(limit * 3, 20)

    response = client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=dense_query,
                using="dense",
                limit=prefetch_limit,
                filter=query_filter,
            ),
            models.Prefetch(
                query=sparse_query,
                using="sparse",
                limit=prefetch_limit,
                filter=query_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return response.points
