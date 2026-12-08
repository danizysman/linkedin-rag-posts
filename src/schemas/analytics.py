"""Pydantic schemas for V2 Parquet snapshot compaction and DuckDB library analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

AnalyticsMetric = Literal["overview", "saves_by_month", "unread_backlog", "top_authors"]


class CompactSnapshotResponse(BaseModel):
    """Metadata returned after compacting Qdrant payloads into a Parquet snapshot."""

    snapshot_uri: str
    row_count: int
    byte_size: int
    compacted_at: datetime
    duration_ms: int


class MonthlyVolumePoint(BaseModel):
    """Monthly ingestion and original post publication volume."""

    month: str
    ingested_count: int
    posted_count: int


class TagBacklogRow(BaseModel):
    """Unread vs. read post counts for a tag across AI and user tags."""

    tag: str
    unread_count: int
    read_count: int
    total_count: int
    ai_tag_count: int
    user_tag_count: int


class TopAuthorRow(BaseModel):
    """Author engagement rollup ordered by total saved posts."""

    author_name: str
    author_name_norm: str
    total_posts: int
    starred_count: int
    starred_ratio: float
    latest_save_ts: int | None = None


class AnnotationCoverage(BaseModel):
    """Library-wide read, star, and personal annotation coverage metrics."""

    total_posts: int
    starred_count: int
    read_count: int
    read_percentage: float
    annotated_notes_count: int


class LibraryAnalyticsResponse(BaseModel):
    """Full V2 analytics rollup response returned by GET /v1/analytics."""

    annotation_coverage: AnnotationCoverage
    saves_by_month: list[MonthlyVolumePoint] = Field(default_factory=list)
    unread_backlog_by_tag: list[TagBacklogRow] = Field(default_factory=list)
    top_authors: list[TopAuthorRow] = Field(default_factory=list)
