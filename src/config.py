"""Centralized typed application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Qdrant, GCS archival, Gemini enrichment, and API auth."""

    model_config = SettingsConfigDict(extra="ignore")

    gcs_bucket: str | None = None
    rag_api_key: str | None = None
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "linkedin_posts"
    gcp_project_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("gcp_project_id", "google_cloud_project"),
    )
    gcp_region: str = "us-east4"
    gemini_api_key: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
