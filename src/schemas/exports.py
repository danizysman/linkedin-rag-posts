"""Pydantic schemas for LinkedIn export validation, quarantine, and manifests."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


def _require_str(value: Any, field_name: str) -> str:
    """Validate that a raw field value is a string, raising ValueError for Pydantic."""
    if isinstance(value, str):
        return value
    raise ValueError(f"{field_name} must be a string")


class RawSavedPost(BaseModel):
    """Validated saved LinkedIn post payload aligned to the Chrome extension export shape."""

    model_config = ConfigDict(extra="ignore")

    post_urn: str = Field(..., min_length=5)
    post_text: str = ""
    post_image_alt: str | None = None
    post_url: str | None = None
    author_name: str = "Unknown Author"
    author_profile_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("author_profile_url", "author_url"),
    )
    author_headline: str | None = None
    author_profile_image_url: str | None = None
    connection_degree: str | None = None
    has_image: bool = False
    has_video: bool = False
    is_company_post: bool = False
    content_type: str | None = None
    post_image_url: str | None = None
    posted_date: str | None = None
    posted_time: str | None = None
    posted_ts: int | None = None
    saved_ts: int | None = None
    saved_at: str | int | float | None = None

    @field_validator("post_urn", mode="before")
    @classmethod
    def _validate_post_urn(cls, value: Any) -> str:
        return _require_str(value, "post_urn").strip()

    @field_validator("post_text", mode="before")
    @classmethod
    def _coerce_post_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return _require_str(value, "post_text")

    @field_validator("author_name", mode="before")
    @classmethod
    def _normalize_author_name(cls, value: Any) -> str:
        if value is None:
            return "Unknown Author"
        stripped = _require_str(value, "author_name").strip()
        return stripped or "Unknown Author"

    @model_validator(mode="after")
    def _require_non_empty_content(self) -> RawSavedPost:
        has_content = any(
            (value or "").strip() for value in (self.post_text, self.post_image_alt, self.post_url)
        )
        if not has_content:
            raise ValueError("Post must include non-empty post_text, post_image_alt, or post_url.")
        return self


class FailedRowSummary(BaseModel):
    """Lightweight failure summary stored in IngestionManifest without raw_payload."""

    row_index: int
    raw_urn: str | None = None
    error: str


class FailedRowRecord(BaseModel):
    """Quarantined malformed export row written to failed/{export_id}.json."""

    row_index: int
    raw_urn: str | None = None
    error: str
    raw_payload: dict[str, Any]

    def to_summary(self) -> FailedRowSummary:
        """Convert to a manifest summary omitting raw_payload."""
        return FailedRowSummary(
            row_index=self.row_index,
            raw_urn=self.raw_urn,
            error=self.error,
        )


class IngestionManifest(BaseModel):
    """Per-export audit manifest returned by POST /v1/exports and persisted to GCS."""

    export_id: str
    source_blob: str
    failed_gcs_uri: str | None = None
    status: Literal["completed", "completed_with_errors", "failed"]
    started_at: datetime
    completed_at: datetime
    duration_ms: int
    total_rows: int
    intra_file_duplicates: int
    new_count: int
    updated_count: int
    skipped_count: int
    failed_count: int
    new_urns: list[str] = Field(default_factory=list)
    updated_urns: list[str] = Field(default_factory=list)
    skipped_urns: list[str] = Field(default_factory=list)
    failed_rows: list[FailedRowSummary] = Field(default_factory=list)
