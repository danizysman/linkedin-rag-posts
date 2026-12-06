"""Storage backends for raw LinkedIn exports, quarantined rows, and ingestion manifests."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from google.api_core.exceptions import NotFound
from google.cloud import storage

from src.config import Settings
from src.schemas.exports import FailedRowRecord, IngestionManifest

_SAFE_STORAGE_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def _validate_storage_export_id(export_id: str) -> str:
    """Reject export_id values containing path separators or traversal characters."""
    if not _SAFE_STORAGE_ID_RE.fullmatch(export_id):
        raise ValueError(f"Invalid export_id for storage: {export_id!r}")
    return export_id


@runtime_checkable
class ExportStorage(Protocol):
    """Persistence contract for raw exports, quarantined failures, and manifests."""

    def write_raw_export(
        self,
        export_id: str,
        raw_bytes: bytes,
        export_date: date | None = None,
    ) -> str:
        """Persist raw JSON export bytes and return the artifact URI or path."""

    def write_failed_rows(self, export_id: str, failed_rows: list[FailedRowRecord]) -> str:
        """Persist quarantined FailedRowRecord entries and return the artifact URI or path."""

    def write_manifest(self, manifest: IngestionManifest) -> str:
        """Persist an IngestionManifest and return the artifact URI or path."""

    def read_manifest(self, export_id: str) -> IngestionManifest | None:
        """Load an IngestionManifest by export_id, returning None if absent."""


class GCSExportStorage:
    """Google Cloud Storage implementation of ExportStorage."""

    def __init__(self, bucket_name: str, client: storage.Client | None = None) -> None:
        self._bucket_name = bucket_name
        self._client = client

    def _bucket(self) -> storage.Bucket:
        if self._client is None:
            self._client = storage.Client()
        return self._client.bucket(self._bucket_name)

    def write_raw_export(
        self,
        export_id: str,
        raw_bytes: bytes,
        export_date: date | None = None,
    ) -> str:
        """Upload raw export bytes to gs://{bucket}/raw/YYYY-MM-DD_{export_id}.json."""
        _validate_storage_export_id(export_id)
        effective_date = export_date if export_date is not None else datetime.now(UTC).date()
        blob_name = f"raw/{effective_date.isoformat()}_{export_id}.json"
        blob = self._bucket().blob(blob_name)
        blob.upload_from_string(raw_bytes, content_type="application/json")
        return f"gs://{self._bucket_name}/{blob_name}"

    def write_failed_rows(self, export_id: str, failed_rows: list[FailedRowRecord]) -> str:
        """Upload quarantined rows to gs://{bucket}/failed/{export_id}.json."""
        _validate_storage_export_id(export_id)
        blob_name = f"failed/{export_id}.json"
        payload = json.dumps([row.model_dump(mode="json") for row in failed_rows], indent=2)
        blob = self._bucket().blob(blob_name)
        blob.upload_from_string(payload, content_type="application/json")
        return f"gs://{self._bucket_name}/{blob_name}"

    def write_manifest(self, manifest: IngestionManifest) -> str:
        """Upload IngestionManifest to gs://{bucket}/manifests/{export_id}.json once."""
        _validate_storage_export_id(manifest.export_id)
        blob_name = f"manifests/{manifest.export_id}.json"
        blob = self._bucket().blob(blob_name)
        blob.upload_from_string(
            manifest.model_dump_json(indent=2),
            content_type="application/json",
            if_generation_match=0,
        )
        return f"gs://{self._bucket_name}/{blob_name}"

    def read_manifest(self, export_id: str) -> IngestionManifest | None:
        """Download and validate manifests/{export_id}.json from GCS, or None if missing."""
        _validate_storage_export_id(export_id)
        blob_name = f"manifests/{export_id}.json"
        blob = self._bucket().blob(blob_name)
        try:
            raw = blob.download_as_bytes()
        except NotFound:
            return None
        return IngestionManifest.model_validate_json(raw)


class LocalExportStorage:
    """Atomic local filesystem ExportStorage for development and offline testing."""

    def __init__(self, root_dir: Path) -> None:
        self._root_dir = Path(root_dir)

    def _atomic_write(self, relative_path: str, data: bytes) -> str:
        target = self._root_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)
            raise
        return str(target)

    def write_raw_export(
        self,
        export_id: str,
        raw_bytes: bytes,
        export_date: date | None = None,
    ) -> str:
        """Atomically write raw export bytes to {root}/raw/YYYY-MM-DD_{export_id}.json."""
        _validate_storage_export_id(export_id)
        effective_date = export_date if export_date is not None else datetime.now(UTC).date()
        return self._atomic_write(f"raw/{effective_date.isoformat()}_{export_id}.json", raw_bytes)

    def write_failed_rows(self, export_id: str, failed_rows: list[FailedRowRecord]) -> str:
        """Atomically write quarantined rows to {root}/failed/{export_id}.json."""
        _validate_storage_export_id(export_id)
        payload = json.dumps(
            [row.model_dump(mode="json") for row in failed_rows],
            indent=2,
        ).encode("utf-8")
        return self._atomic_write(f"failed/{export_id}.json", payload)

    def write_manifest(self, manifest: IngestionManifest) -> str:
        """Atomically write IngestionManifest to {root}/manifests/{export_id}.json."""
        _validate_storage_export_id(manifest.export_id)
        payload = manifest.model_dump_json(indent=2).encode("utf-8")
        return self._atomic_write(f"manifests/{manifest.export_id}.json", payload)

    def read_manifest(self, export_id: str) -> IngestionManifest | None:
        """Read and validate {root}/manifests/{export_id}.json, or None if missing."""
        _validate_storage_export_id(export_id)
        target = self._root_dir / f"manifests/{export_id}.json"
        try:
            raw = target.read_bytes()
        except FileNotFoundError:
            return None
        return IngestionManifest.model_validate_json(raw)


def get_export_storage(settings: Settings | None = None) -> ExportStorage:
    """Return GCSExportStorage when GCS_BUCKET is configured, else LocalExportStorage."""
    cfg = settings or Settings()
    bucket = (cfg.gcs_bucket or "").strip()
    if bucket:
        return GCSExportStorage(bucket)
    return LocalExportStorage(Path(tempfile.gettempdir()) / "linkedin-saved-rag-exports")
