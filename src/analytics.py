"""Parquet snapshot compaction and embedded DuckDB analytics rollups for V2."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
from qdrant_client import QdrantClient

from src.db import (
    COLLECTION_NAME,
    extract_preserved_annotations,
    get_qdrant_client,
    normalize_author_name,
)
from src.schemas.analytics import (
    AnalyticsMetric,
    AnnotationCoverage,
    CompactSnapshotResponse,
    LibraryAnalyticsResponse,
    MonthlyVolumePoint,
    TagBacklogRow,
    TopAuthorRow,
)
from src.storage import ExportStorage, get_export_storage

DEFAULT_SCROLL_BATCH_SIZE = 500
TOP_ANALYTICS_LIMIT = 25

_POSTS_TABLE_DDL = """
CREATE TABLE posts (
    post_urn VARCHAR NOT NULL,
    post_url VARCHAR,
    author_name VARCHAR NOT NULL,
    author_name_norm VARCHAR NOT NULL,
    author_headline VARCHAR,
    author_profile_url VARCHAR,
    post_text VARCHAR NOT NULL,
    ai_summary VARCHAR NOT NULL,
    ai_tags VARCHAR[] NOT NULL,
    user_tags VARCHAR[] NOT NULL,
    user_notes VARCHAR NOT NULL,
    collections VARCHAR[] NOT NULL,
    is_read BOOLEAN NOT NULL,
    is_starred BOOLEAN NOT NULL,
    annotated_at BIGINT,
    content_type VARCHAR NOT NULL,
    has_image BOOLEAN NOT NULL,
    has_video BOOLEAN NOT NULL,
    is_company_post BOOLEAN NOT NULL,
    posted_ts BIGINT,
    saved_ts BIGINT,
    ingested_at BIGINT,
    updated_at BIGINT
)
"""

_INSERT_POST_SQL = (
    "INSERT INTO posts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


class SnapshotNotFoundError(FileNotFoundError):
    """Raised when the compacted Parquet analytics snapshot does not exist in storage."""


def _optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _normalize_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw:
        if item is None:
            continue
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            cleaned.append(text)
    return cleaned


def _escape_sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def _normalize_point_row(point: Any) -> tuple[Any, ...]:
    """Normalize a Qdrant point payload (V1 + V2 fields) into a typed Parquet row tuple."""
    payload = getattr(point, "payload", None) or {}
    author_name = str(payload.get("author_name") or "").strip()
    author_name_norm = str(payload.get("author_name_norm") or "").strip() or normalize_author_name(
        author_name
    )
    raw_ai_tags = payload.get("ai_tags")
    if raw_ai_tags is None:
        raw_ai_tags = payload.get("tags")
    annotations = extract_preserved_annotations(payload)
    content_type = str(payload.get("content_type") or "post").strip().lower() or "post"

    return (
        str(payload.get("post_urn") or getattr(point, "id", "")),
        _optional_str(payload.get("post_url")),
        author_name,
        author_name_norm,
        _optional_str(payload.get("author_headline")),
        _optional_str(payload.get("author_profile_url")),
        str(payload.get("post_text") or ""),
        str(payload.get("ai_summary") or payload.get("summary") or ""),
        _normalize_str_list(raw_ai_tags),
        annotations["user_tags"],
        annotations["user_notes"],
        annotations["collections"],
        annotations["is_read"],
        annotations["is_starred"],
        annotations["annotated_at"],
        content_type,
        bool(payload.get("has_image", False)),
        bool(payload.get("has_video", False)),
        bool(payload.get("is_company_post", False)),
        _optional_int(payload.get("posted_ts")),
        _optional_int(payload.get("saved_ts")),
        _optional_int(payload.get("ingested_at")),
        _optional_int(payload.get("updated_at")),
    )


def iter_point_batches(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = DEFAULT_SCROLL_BATCH_SIZE,
) -> Iterator[list[Any]]:
    """Yield scrolled Qdrant point batches without vectors."""
    if not client.collection_exists(collection_name):
        return

    offset: Any = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if records:
            yield records
        if next_offset is None or not records:
            break
        offset = next_offset


def scroll_all_points(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = DEFAULT_SCROLL_BATCH_SIZE,
) -> list[Any]:
    """Scroll all points from Qdrant in batches without vectors."""
    points: list[Any] = []
    for batch in iter_point_batches(client, collection_name=collection_name, batch_size=batch_size):
        points.extend(batch)
    return points


def _write_batches_to_parquet(point_batches: Iterator[Sequence[Any]]) -> tuple[bytes, int]:
    """Stream point batches into an in-memory DuckDB table and serialize to Parquet bytes."""
    tmp_path: Path | None = None
    con = duckdb.connect(":memory:")
    row_count = 0
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(_POSTS_TABLE_DDL)
        for batch in point_batches:
            rows = [_normalize_point_row(point) for point in batch]
            if rows:
                con.executemany(_INSERT_POST_SQL, rows)
                row_count += len(rows)
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        escaped_path = _escape_sql_path(tmp_path)
        con.execute(f"COPY posts TO '{escaped_path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        return tmp_path.read_bytes(), row_count
    finally:
        con.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def build_snapshot_parquet(points: Sequence[Any]) -> bytes:
    """Serialize scrolled Qdrant points into a single ZSTD-compressed Parquet byte payload."""
    parquet_bytes, _ = _write_batches_to_parquet(iter((points,)) if points else iter(()))
    return parquet_bytes


def compact_snapshot(
    *,
    client: QdrantClient | None = None,
    storage: ExportStorage | None = None,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = DEFAULT_SCROLL_BATCH_SIZE,
) -> CompactSnapshotResponse:
    """Scroll Qdrant payloads, build a Parquet snapshot, and upload it atomically to storage."""
    started = time.monotonic()
    qdrant = client or get_qdrant_client()
    target_storage = storage or get_export_storage()

    parquet_bytes, row_count = _write_batches_to_parquet(
        iter_point_batches(qdrant, collection_name=collection_name, batch_size=batch_size)
    )
    snapshot_uri = target_storage.write_snapshot(parquet_bytes)
    duration_ms = max(0, int((time.monotonic() - started) * 1000))
    return CompactSnapshotResponse(
        snapshot_uri=snapshot_uri,
        row_count=row_count,
        byte_size=len(parquet_bytes),
        compacted_at=datetime.now(UTC),
        duration_ms=duration_ms,
    )


@contextmanager
def _open_snapshot_duckdb(
    storage: ExportStorage | None = None,
) -> Iterator[tuple[duckdb.DuckDBPyConnection, str]]:
    """Load posts.parquet from storage into an ephemeral temp file and yield a DuckDB connection."""
    target_storage = storage or get_export_storage()
    parquet_bytes = target_storage.read_snapshot()
    if parquet_bytes is None:
        raise SnapshotNotFoundError(
            "Analytics snapshot snapshots/posts.parquet not found. "
            "Run POST /v1/admin/compact-snapshot first."
        )

    tmp_path: Path | None = None
    con: duckdb.DuckDBPyConnection | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp.write(parquet_bytes)
            tmp_path = Path(tmp.name)
        con = duckdb.connect(":memory:")
        con.execute("SET TimeZone = 'UTC'")
        yield con, _escape_sql_path(tmp_path)
    finally:
        if con is not None:
            con.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _query_annotation_coverage(
    con: duckdb.DuckDBPyConnection,
    parquet_path: str,
) -> AnnotationCoverage:
    row = con.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS total_posts,
            COALESCE(SUM(CASE WHEN COALESCE(is_starred, FALSE) THEN 1 ELSE 0 END), 0)::BIGINT
                AS starred_count,
            COALESCE(SUM(CASE WHEN COALESCE(is_read, FALSE) THEN 1 ELSE 0 END), 0)::BIGINT
                AS read_count,
            CASE
                WHEN COUNT(*) = 0 THEN 0.0
                ELSE ROUND(
                    100.0 * SUM(CASE WHEN COALESCE(is_read, FALSE) THEN 1 ELSE 0 END) / COUNT(*),
                    2
                )
            END AS read_percentage,
            COALESCE(
                SUM(CASE WHEN length(trim(COALESCE(user_notes, ''))) > 0 THEN 1 ELSE 0 END),
                0
            )::BIGINT AS annotated_notes_count
        FROM read_parquet('{parquet_path}')
        """
    ).fetchone()
    if row is None:
        return AnnotationCoverage(
            total_posts=0,
            starred_count=0,
            read_count=0,
            read_percentage=0.0,
            annotated_notes_count=0,
        )
    return AnnotationCoverage(
        total_posts=int(row[0]),
        starred_count=int(row[1]),
        read_count=int(row[2]),
        read_percentage=float(row[3]),
        annotated_notes_count=int(row[4]),
    )


def _query_saves_by_month(
    con: duckdb.DuckDBPyConnection,
    parquet_path: str,
) -> list[MonthlyVolumePoint]:
    rows = con.execute(
        f"""
        WITH base AS (
            SELECT
                CASE WHEN COALESCE(ingested_at, saved_ts) IS NOT NULL
                    THEN strftime(to_timestamp(COALESCE(ingested_at, saved_ts)), '%Y-%m')
                END AS ingested_month,
                CASE WHEN posted_ts IS NOT NULL
                    THEN strftime(to_timestamp(posted_ts), '%Y-%m')
                END AS posted_month
            FROM read_parquet('{parquet_path}')
        ),
        ing AS (
            SELECT ingested_month AS month, COUNT(*)::BIGINT AS ingested_count
            FROM base
            WHERE ingested_month IS NOT NULL
            GROUP BY 1
        ),
        pst AS (
            SELECT posted_month AS month, COUNT(*)::BIGINT AS posted_count
            FROM base
            WHERE posted_month IS NOT NULL
            GROUP BY 1
        )
        SELECT
            COALESCE(ing.month, pst.month) AS month,
            COALESCE(ing.ingested_count, 0)::BIGINT AS ingested_count,
            COALESCE(pst.posted_count, 0)::BIGINT AS posted_count
        FROM ing
        FULL OUTER JOIN pst ON ing.month = pst.month
        ORDER BY month ASC
        """
    ).fetchall()
    return [
        MonthlyVolumePoint(
            month=str(row[0]),
            ingested_count=int(row[1]),
            posted_count=int(row[2]),
        )
        for row in rows
    ]


def _query_unread_backlog_by_tag(
    con: duckdb.DuckDBPyConnection,
    parquet_path: str,
    limit: int = TOP_ANALYTICS_LIMIT,
) -> list[TagBacklogRow]:
    rows = con.execute(
        f"""
        WITH raw_tags AS (
            SELECT
                post_urn,
                COALESCE(is_read, FALSE) AS is_read,
                UNNEST(COALESCE(ai_tags, []::VARCHAR[])) AS tag,
                1 AS in_ai,
                0 AS in_user
            FROM read_parquet('{parquet_path}')
            UNION ALL
            SELECT
                post_urn,
                COALESCE(is_read, FALSE) AS is_read,
                UNNEST(COALESCE(user_tags, []::VARCHAR[])) AS tag,
                0 AS in_ai,
                1 AS in_user
            FROM read_parquet('{parquet_path}')
        ),
        per_post_tags AS (
            SELECT
                post_urn,
                BOOL_OR(is_read) AS is_read,
                trim(tag) AS tag,
                MAX(in_ai) AS in_ai,
                MAX(in_user) AS in_user
            FROM raw_tags
            WHERE length(trim(tag)) > 0
            GROUP BY post_urn, trim(tag)
        )
        SELECT
            tag,
            COALESCE(SUM(CASE WHEN NOT is_read THEN 1 ELSE 0 END), 0)::BIGINT AS unread_count,
            COALESCE(SUM(CASE WHEN is_read THEN 1 ELSE 0 END), 0)::BIGINT AS read_count,
            COUNT(*)::BIGINT AS total_count,
            COALESCE(SUM(in_ai), 0)::BIGINT AS ai_tag_count,
            COALESCE(SUM(in_user), 0)::BIGINT AS user_tag_count
        FROM per_post_tags
        GROUP BY tag
        ORDER BY unread_count DESC, total_count DESC, tag ASC
        LIMIT ?
        """,
        [limit],
    ).fetchall()
    return [
        TagBacklogRow(
            tag=str(row[0]),
            unread_count=int(row[1]),
            read_count=int(row[2]),
            total_count=int(row[3]),
            ai_tag_count=int(row[4]),
            user_tag_count=int(row[5]),
        )
        for row in rows
    ]


def _query_top_authors(
    con: duckdb.DuckDBPyConnection,
    parquet_path: str,
    limit: int = TOP_ANALYTICS_LIMIT,
) -> list[TopAuthorRow]:
    rows = con.execute(
        f"""
        SELECT
            arg_max(
                COALESCE(author_name, ''),
                COALESCE(saved_ts, ingested_at, posted_ts, 0)
            ) AS author_name,
            COALESCE(author_name_norm, '') AS author_name_norm,
            COUNT(*)::BIGINT AS total_posts,
            COALESCE(SUM(CASE WHEN COALESCE(is_starred, FALSE) THEN 1 ELSE 0 END), 0)::BIGINT
                AS starred_count,
            ROUND(
                COALESCE(
                    SUM(CASE WHEN COALESCE(is_starred, FALSE) THEN 1 ELSE 0 END),
                    0
                )::DOUBLE / COUNT(*),
                4
            ) AS starred_ratio,
            MAX(COALESCE(saved_ts, ingested_at))::BIGINT AS latest_save_ts
        FROM read_parquet('{parquet_path}')
        WHERE length(trim(COALESCE(author_name_norm, ''))) > 0
        GROUP BY COALESCE(author_name_norm, '')
        ORDER BY total_posts DESC, starred_count DESC, author_name_norm ASC
        LIMIT ?
        """,
        [limit],
    ).fetchall()
    return [
        TopAuthorRow(
            author_name=str(row[0]),
            author_name_norm=str(row[1]),
            total_posts=int(row[2]),
            starred_count=int(row[3]),
            starred_ratio=float(row[4]),
            latest_save_ts=int(row[5]) if row[5] is not None else None,
        )
        for row in rows
    ]


def get_library_analytics_summary(
    *,
    storage: ExportStorage | None = None,
) -> LibraryAnalyticsResponse:
    """Compute all bounded V2 DuckDB SQL rollups over the compacted Parquet snapshot."""
    with _open_snapshot_duckdb(storage=storage) as (con, parquet_path):
        return LibraryAnalyticsResponse(
            annotation_coverage=_query_annotation_coverage(con, parquet_path),
            saves_by_month=_query_saves_by_month(con, parquet_path),
            unread_backlog_by_tag=_query_unread_backlog_by_tag(con, parquet_path),
            top_authors=_query_top_authors(con, parquet_path),
        )


def query_library_analytics(
    metric: AnalyticsMetric,
    *,
    storage: ExportStorage | None = None,
) -> dict[str, Any]:
    """Run a single bounded read-only DuckDB rollup for the MCP get_library_analytics tool."""
    valid_metrics = {"overview", "saves_by_month", "unread_backlog", "top_authors"}
    if metric not in valid_metrics:
        raise ValueError(
            f"Unsupported analytics metric {metric!r}. Expected one of: {sorted(valid_metrics)}."
        )

    with _open_snapshot_duckdb(storage=storage) as (con, parquet_path):
        if metric == "overview":
            coverage = _query_annotation_coverage(con, parquet_path)
            return {
                "metric": "overview",
                "annotation_coverage": coverage.model_dump(),
            }
        if metric == "saves_by_month":
            series = _query_saves_by_month(con, parquet_path)
            return {
                "metric": "saves_by_month",
                "saves_by_month": [item.model_dump() for item in series],
            }
        if metric == "unread_backlog":
            backlog = _query_unread_backlog_by_tag(con, parquet_path)
            return {
                "metric": "unread_backlog",
                "unread_backlog_by_tag": [item.model_dump() for item in backlog],
            }
        authors = _query_top_authors(con, parquet_path)
        return {
            "metric": "top_authors",
            "top_authors": [item.model_dump() for item in authors],
        }
