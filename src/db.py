"""Qdrant connection, collection setup, FastEmbed models, and hybrid search."""

from __future__ import annotations

import hashlib
import logging
import re
import time
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.schemas.exports import FailedRowRecord, RawSavedPost
from src.schemas.facets import FACET_FIELDS, FacetField, FacetsResponse, FacetValueCount

logger = logging.getLogger(__name__)

COLLECTION_NAME = Settings().qdrant_collection
DENSE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DENSE_VECTOR_SIZE = 384
SPARSE_MODEL_NAME = "Qdrant/bm25"

DateField = Literal["posted_ts", "saved_ts", "ingested_at"]
SortField = Literal["relevance", "posted_ts", "saved_ts", "ingested_at"]
FilterMode = Literal["any", "all"]
PostClassification = Literal["new", "updated", "skipped"]
VALID_DATE_FIELDS = {"posted_ts", "saved_ts", "ingested_at"}
VALID_SORT_FIELDS = {"relevance", "posted_ts", "saved_ts", "ingested_at"}
VALID_FILTER_MODES = {"any", "all"}

FACET_FIELD_KEYS: dict[FacetField, str] = {
    "tags": "ai_tags",
    "user_tags": "user_tags",
    "collections": "collections",
    "author_name_norm": "author_name_norm",
    "content_type": "content_type",
}

PAYLOAD_INDEXES: list[tuple[str, models.PayloadSchemaType | models.TextIndexParams]] = [
    ("author_name", models.PayloadSchemaType.KEYWORD),
    (
        "author_name_norm",
        models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
        ),
    ),
    ("ai_tags", models.PayloadSchemaType.KEYWORD),
    ("has_image", models.PayloadSchemaType.BOOL),
    ("is_company_post", models.PayloadSchemaType.BOOL),
    ("posted_ts", models.PayloadSchemaType.INTEGER),
    ("saved_ts", models.PayloadSchemaType.INTEGER),
    ("ingested_at", models.PayloadSchemaType.INTEGER),
    ("user_tags", models.PayloadSchemaType.KEYWORD),
    ("collections", models.PayloadSchemaType.KEYWORD),
    ("is_read", models.PayloadSchemaType.BOOL),
    ("is_starred", models.PayloadSchemaType.BOOL),
    ("annotated_at", models.PayloadSchemaType.INTEGER),
    ("content_type", models.PayloadSchemaType.KEYWORD),
]

USER_ANNOTATION_FIELDS: tuple[str, ...] = (
    "user_tags",
    "user_notes",
    "collections",
    "is_read",
    "is_starred",
    "annotated_at",
)

# LinkedIn activity/share/ugcPost IDs are Snowflake-style: the top 41 bits are epoch ms.
_SNOWFLAKE_URN_RE = re.compile(r"^urn:li:(?:activity|share|ugcPost):(\d+)$")
_MIN_PLAUSIBLE_TS = 1_420_070_400  # 2015-01-01T00:00:00Z
_MAX_PLAUSIBLE_TS = 2_208_988_800  # 2040-01-01T00:00:00Z
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")


def normalize_author_name(value: str | None) -> str:
    """Fold accents, lowercase, and collapse emojis/punctuation so names match loosely.

    "María Ordóñez" -> "maria ordonez"; "Elena Gomez 🇨🇱 🇷🇴 🇨🇦" -> "elena gomez".
    """
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFKD", value)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM_RE.sub(" ", stripped.lower()).strip()


def extract_urn_timestamp(post_urn: str | None) -> int | None:
    """Decode Unix epoch seconds from a Snowflake LinkedIn activity/share/ugcPost URN."""
    if not isinstance(post_urn, str):
        return None
    match = _SNOWFLAKE_URN_RE.match(post_urn.strip())
    if match is None:
        return None
    ts = (int(match.group(1)) >> 22) // 1000
    if not _MIN_PLAUSIBLE_TS <= ts <= _MAX_PLAUSIBLE_TS:
        return None
    return ts


@dataclass(frozen=True)
class ExistingPointMeta:
    """Stored fingerprint, initial ingestion timestamp, and preserved V2 annotations."""

    content_sha256: str | None
    ingested_at: int | None
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClassifiedPost:
    """Validated post paired with deterministic ID, hash, classification, and timestamps."""

    point_id: str
    post: RawSavedPost
    content_sha256: str
    classification: PostClassification
    ingested_at: int
    updated_at: int
    preserved_annotations: dict[str, Any] = field(default_factory=dict)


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


def extract_preserved_annotations(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Return mutable V2 user annotation fields with clean defaults for missing values."""
    source = payload or {}
    raw_tags = source.get("user_tags")
    raw_collections = source.get("collections")
    raw_notes = source.get("user_notes")
    raw_is_read = source.get("is_read")
    raw_is_starred = source.get("is_starred")
    return {
        "user_tags": (
            [str(tag) for tag in raw_tags if tag is not None] if isinstance(raw_tags, list) else []
        ),
        "user_notes": raw_notes if isinstance(raw_notes, str) else "",
        "collections": (
            [str(col) for col in raw_collections if col is not None]
            if isinstance(raw_collections, list)
            else []
        ),
        "is_read": raw_is_read if isinstance(raw_is_read, bool) else False,
        "is_starred": raw_is_starred if isinstance(raw_is_starred, bool) else False,
        "annotated_at": _parse_optional_int(source.get("annotated_at")),
    }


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
    """Batch-retrieve fingerprint, ingestion timestamp, and V2 annotations for existing points."""
    if not point_ids:
        return {}
    metadata: dict[str, ExistingPointMeta] = {}
    for i in range(0, len(point_ids), chunk_size):
        chunk = point_ids[i : i + chunk_size]
        points = client.retrieve(
            collection_name=collection_name,
            ids=chunk,
            with_payload=["content_sha256", "ingested_at", *USER_ANNOTATION_FIELDS],
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            raw_sha = payload.get("content_sha256")
            content_sha256 = raw_sha if isinstance(raw_sha, str) and raw_sha else None
            metadata[str(pt.id)] = ExistingPointMeta(
                content_sha256=content_sha256,
                ingested_at=_parse_optional_int(payload.get("ingested_at")),
                annotations=extract_preserved_annotations(payload),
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
            preserved_annotations = extract_preserved_annotations(None)
        elif existing.content_sha256 != content_sha256:
            classification = "updated"
            ingested_at = (
                existing.ingested_at if existing.ingested_at is not None else effective_now
            )
            updated_at = effective_now
            preserved_annotations = extract_preserved_annotations(existing.annotations)
        else:
            classification = "skipped"
            ingested_at = (
                existing.ingested_at if existing.ingested_at is not None else effective_now
            )
            updated_at = ingested_at
            preserved_annotations = extract_preserved_annotations(existing.annotations)

        classified.append(
            ClassifiedPost(
                point_id=point_id,
                post=post,
                content_sha256=content_sha256,
                classification=classification,
                ingested_at=ingested_at,
                updated_at=updated_at,
                preserved_annotations=preserved_annotations,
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


def _normalize_filter_values(values: list[str] | None) -> list[str]:
    """Strip, lowercase, deduplicate, and drop blank items from string filter lists."""
    if not values:
        return []
    seen: set[str] = set()
    normalized: list[str] = []
    for item in values:
        cleaned = item.strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def build_filter(
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    date_field: DateField = "posted_ts",
    user_tags: list[str] | None = None,
    filter_mode: FilterMode = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
) -> models.Filter | None:
    """Build an optional Qdrant Filter across V1 and V2 post metadata predicates."""
    if date_field not in VALID_DATE_FIELDS:
        raise ValueError(f"Unsupported date_field: {date_field}")
    if filter_mode not in VALID_FILTER_MODES:
        raise ValueError(f"Unsupported filter_mode: {filter_mode}")

    conditions: list[models.Condition] = []
    if author_name and author_name.strip():
        author_conditions: list[models.Condition] = [
            models.FieldCondition(
                key="author_name",
                match=models.MatchValue(value=author_name.strip()),
            )
        ]
        normalized_author = normalize_author_name(author_name)
        if normalized_author:
            author_conditions.append(
                models.FieldCondition(
                    key="author_name_norm",
                    match=models.MatchText(text=normalized_author),
                )
            )
        conditions.append(models.Filter(should=author_conditions))

    normalized_ai_tags = _normalize_filter_values(ai_tags)
    if normalized_ai_tags:
        conditions.append(
            models.FieldCondition(
                key="ai_tags",
                match=models.MatchAny(any=normalized_ai_tags),
            )
        )

    normalized_user_tags = _normalize_filter_values(user_tags)
    if normalized_user_tags:
        if filter_mode == "all":
            for tag in normalized_user_tags:
                conditions.append(
                    models.FieldCondition(
                        key="user_tags",
                        match=models.MatchValue(value=tag),
                    )
                )
        else:
            conditions.append(
                models.FieldCondition(
                    key="user_tags",
                    match=models.MatchAny(any=normalized_user_tags),
                )
            )

    normalized_collections = _normalize_filter_values(collections)
    if normalized_collections:
        conditions.append(
            models.FieldCondition(
                key="collections",
                match=models.MatchAny(any=normalized_collections),
            )
        )

    if is_read is not None:
        conditions.append(
            models.FieldCondition(
                key="is_read",
                match=models.MatchValue(value=is_read),
            )
        )

    if is_starred is not None:
        conditions.append(
            models.FieldCondition(
                key="is_starred",
                match=models.MatchValue(value=is_starred),
            )
        )

    if content_type and content_type.strip():
        conditions.append(
            models.FieldCondition(
                key="content_type",
                match=models.MatchValue(value=content_type.strip().lower()),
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


def get_facets(
    client: QdrantClient,
    *,
    fields: Sequence[FacetField] | None = None,
    limit: int = 25,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    collection: str | None = None,
    posted_after: int | None = None,
    posted_before: int | None = None,
    collection_name: str = COLLECTION_NAME,
) -> FacetsResponse:
    """Query Qdrant facet counts across supported fields with optional filter scoping."""
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}.")

    target_fields = tuple(FACET_FIELDS) if fields is None else tuple(fields)
    for field_name in target_fields:
        if field_name not in FACET_FIELD_KEYS:
            raise ValueError(f"Unsupported facet field: {field_name}")

    facet_filter = build_filter(
        collections=[collection] if collection and collection.strip() else None,
        is_read=is_read,
        is_starred=is_starred,
        after_ts=posted_after,
        before_ts=posted_before,
        date_field="posted_ts",
    )
    if not client.collection_exists(collection_name):
        return FacetsResponse(
            total_matching=0,
            facets={field_name: [] for field_name in target_fields},
        )

    total_matching = client.count(
        collection_name=collection_name,
        count_filter=facet_filter,
        exact=True,
    ).count

    facets: dict[FacetField, list[FacetValueCount]] = {}
    for field_name in target_fields:
        try:
            response = client.facet(
                collection_name=collection_name,
                key=FACET_FIELD_KEYS[field_name],
                facet_filter=facet_filter,
                limit=limit,
            )
            facets[field_name] = [
                FacetValueCount(value=str(hit.value), count=hit.count)
                for hit in response.hits
                if hit.value is not None
            ]
        except Exception as exc:
            if field_name != "author_name_norm":
                raise
            logger.warning(
                "Facet on %s failed (%s); falling back to keyword author_name.",
                field_name,
                exc,
            )
            fallback_resp = client.facet(
                collection_name=collection_name,
                key="author_name",
                facet_filter=facet_filter,
                limit=limit,
            )
            merged_counts: dict[str, int] = {}
            for hit in fallback_resp.hits:
                if hit.value is None:
                    continue
                norm = normalize_author_name(str(hit.value)) or str(hit.value).strip().lower()
                if norm:
                    merged_counts[norm] = merged_counts.get(norm, 0) + hit.count
            facets[field_name] = [
                FacetValueCount(value=val, count=cnt)
                for val, cnt in sorted(merged_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ][:limit]

    return FacetsResponse(total_matching=total_matching, facets=facets)


def hybrid_search(
    client: QdrantClient,
    query: str,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    date_field: DateField = "posted_ts",
    user_tags: list[str] | None = None,
    filter_mode: FilterMode = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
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
        user_tags=user_tags,
        filter_mode=filter_mode,
        collections=collections,
        is_read=is_read,
        is_starred=is_starred,
        content_type=content_type,
    )
    prefetch_limit = max(limit * 5, 50) if group_by_author else max(limit * 3, 20)
    prefetch = [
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
    ]

    if group_by_author:
        try:
            grouped = client.query_points_groups(
                collection_name=collection_name,
                group_by="author_name_norm",
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                group_size=1,
                with_payload=True,
            )
            return [hit for group in grouped.groups for hit in group.hits][:limit]
        except Exception as exc:  # noqa: BLE001 - e.g. Qdrant Cloud rejects TEXT group_by
            logger.warning(
                "Grouped hybrid query on author_name_norm failed (%s); deduplicating in Python.",
                exc,
            )
            response = client.query_points(
                collection_name=collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=prefetch_limit,
                with_payload=True,
            )
            return _dedupe_by_author(response.points, limit)

    response = client.query_points(
        collection_name=collection_name,
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return response.points


def _sort_key_desc(field: str):
    """Build a sort key ordering points by a payload timestamp descending, nulls last."""

    def _key(point: Any) -> tuple[int, int]:
        value = _parse_optional_int((point.payload or {}).get(field))
        return (0, -value) if value is not None else (1, 0)

    return _key


def _author_group_key(point: Any) -> str:
    """Return canonical author grouping key for browse-mode deduplication."""
    payload = point.payload or {}
    norm = payload.get("author_name_norm")
    if isinstance(norm, str) and norm.strip():
        return norm.strip()
    raw_author = payload.get("author_name")
    if isinstance(raw_author, str) and raw_author.strip():
        return normalize_author_name(raw_author) or raw_author.strip().lower()
    return f"__point__:{getattr(point, 'id', '')}"


def _dedupe_by_author(records: list[Any], limit: int) -> list[Any]:
    """Keep at most one record per author while preserving input ordering."""
    seen: set[str] = set()
    deduped: list[Any] = []
    for record in records:
        key = _author_group_key(record)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
        if len(deduped) >= limit:
            break
    return deduped


def _scroll_all(
    client: QdrantClient,
    collection_name: str,
    scroll_filter: models.Filter | None,
    page_size: int = 256,
) -> list[models.Record]:
    """Scroll every point matching a filter with payloads (used as an order_by fallback)."""
    records: list[models.Record] = []
    offset: Any = None
    while True:
        page, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        records.extend(page)
        if offset is None:
            return records


def _browse_grouped_by_author(
    client: QdrantClient,
    collection_name: str,
    base_filter: models.Filter | None,
    sort_by: DateField,
    limit: int,
) -> list[Any]:
    """Browse newest-first keeping at most one post per author via Qdrant grouping."""
    try:
        grouped = client.query_points_groups(
            collection_name=collection_name,
            group_by="author_name_norm",
            query=models.OrderByQuery(
                order_by=models.OrderBy(key=sort_by, direction=models.Direction.DESC)
            ),
            query_filter=base_filter,
            limit=limit,
            group_size=1,
            with_payload=True,
        )
    except Exception as exc:  # noqa: BLE001 - e.g. missing range index on older collections
        logger.warning(
            "order_by grouped query on %s failed (%s); sorting in Python.",
            sort_by,
            exc,
        )
        records = _scroll_all(client, collection_name, base_filter)
        return _dedupe_by_author(sorted(records, key=_sort_key_desc(sort_by)), limit)

    results: list[Any] = [hit for group in grouped.groups for hit in group.hits][:limit]
    remaining = limit - len(results)
    if remaining > 0:
        seen_authors = {_author_group_key(item) for item in results}
        null_condition = models.IsEmptyCondition(is_empty=models.PayloadField(key=sort_by))
        must = list(base_filter.must or []) if base_filter is not None else []
        undated = _scroll_all(
            client,
            collection_name,
            models.Filter(must=[*must, null_condition]),
        )
        for item in undated:
            key = _author_group_key(item)
            if key in seen_authors:
                continue
            seen_authors.add(key)
            results.append(item)
            if len(results) >= limit:
                break
    return results


def browse_posts(
    client: QdrantClient,
    limit: int = 10,
    sort_by: DateField = "posted_ts",
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    date_field: DateField = "posted_ts",
    user_tags: list[str] | None = None,
    filter_mode: FilterMode = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
    collection_name: str = COLLECTION_NAME,
) -> list[Any]:
    """List filtered posts newest-first by a timestamp field without a text query.

    Qdrant's order_by skips points whose sort field is null, so those are appended after
    the ordered points when fewer than ``limit`` dated points match.
    """
    if sort_by not in VALID_DATE_FIELDS:
        raise ValueError(f"Unsupported sort_by for browsing: {sort_by}")

    base_filter = build_filter(
        author_name=author_name,
        ai_tags=ai_tags,
        after_ts=after_ts,
        before_ts=before_ts,
        date_field=date_field,
        user_tags=user_tags,
        filter_mode=filter_mode,
        collections=collections,
        is_read=is_read,
        is_starred=is_starred,
        content_type=content_type,
    )
    if group_by_author:
        return _browse_grouped_by_author(
            client=client,
            collection_name=collection_name,
            base_filter=base_filter,
            sort_by=sort_by,
            limit=limit,
        )

    try:
        ordered, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=base_filter,
            order_by=models.OrderBy(key=sort_by, direction=models.Direction.DESC),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as exc:  # noqa: BLE001 - e.g. missing range index on older collections
        logger.warning("order_by scroll on %s failed (%s); sorting in Python.", sort_by, exc)
        records = _scroll_all(client, collection_name, base_filter)
        return sorted(records, key=_sort_key_desc(sort_by))[:limit]

    results = list(ordered)
    remaining = limit - len(results)
    if remaining > 0:
        null_condition = models.IsEmptyCondition(is_empty=models.PayloadField(key=sort_by))
        must = list(base_filter.must or []) if base_filter is not None else []
        undated, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(must=[*must, null_condition]),
            limit=remaining,
            with_payload=True,
            with_vectors=False,
        )
        results.extend(undated)
    return results


def search_posts(
    client: QdrantClient,
    query: str | None = None,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    date_field: DateField = "posted_ts",
    sort_by: SortField = "relevance",
    user_tags: list[str] | None = None,
    filter_mode: FilterMode = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
    collection_name: str = COLLECTION_NAME,
) -> list[models.ScoredPoint | models.Record]:
    """Search or browse saved posts.

    - ``query`` + ``sort_by="relevance"``: hybrid dense + BM25 RRF ranking.
    - ``query`` + timestamp ``sort_by``: hybrid candidate pool re-sorted newest-first.
    - no ``query``: filtered browse ordered by ``sort_by`` (``posted_ts`` if "relevance").
    """
    if sort_by not in VALID_SORT_FIELDS:
        raise ValueError(f"Unsupported sort_by: {sort_by}")

    filters: dict[str, Any] = {
        "author_name": author_name,
        "ai_tags": ai_tags,
        "after_ts": after_ts,
        "before_ts": before_ts,
        "date_field": date_field,
        "user_tags": user_tags,
        "filter_mode": filter_mode,
        "collections": collections,
        "is_read": is_read,
        "is_starred": is_starred,
        "content_type": content_type,
        "group_by_author": group_by_author,
    }
    text = (query or "").strip()
    if not text:
        browse_field: DateField = "posted_ts" if sort_by == "relevance" else sort_by
        return browse_posts(
            client,
            limit=limit,
            sort_by=browse_field,
            collection_name=collection_name,
            **filters,
        )

    if sort_by == "relevance":
        return hybrid_search(
            client=client,
            query=text,
            limit=limit,
            collection_name=collection_name,
            **filters,
        )

    candidates = hybrid_search(
        client=client,
        query=text,
        limit=max(limit * 5, 50),
        collection_name=collection_name,
        **filters,
    )
    return sorted(candidates, key=_sort_key_desc(sort_by))[:limit]
