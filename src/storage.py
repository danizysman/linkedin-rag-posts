"""Storage backends for raw LinkedIn exports, quarantined rows, and ingestion manifests."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage

from src.config import Settings
from src.schemas.annotations import AnnotationEvent
from src.schemas.exports import FailedRowRecord, IngestionManifest

ANNOTATION_EVENTS_BLOB = "annotations/events.jsonl"
SNAPSHOT_BLOB = "snapshots/posts.parquet"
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

    def append_annotation_event(self, event: AnnotationEvent) -> str:
        """Append a JSONL annotation audit event and return the artifact URI or path."""

    def write_snapshot(self, parquet_bytes: bytes) -> str:
        """Persist compacted Parquet snapshot bytes and return the artifact URI or path."""

    def read_snapshot(self) -> bytes | None:
        """Load compacted Parquet snapshot bytes, returning None if absent."""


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

    def append_annotation_event(self, event: AnnotationEvent) -> str:
        """Append a JSONL audit event to gs://{bucket}/annotations/events.jsonl."""
        line = event.model_dump_json() + "\n"
        blob = self._bucket().blob(ANNOTATION_EVENTS_BLOB)
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                if hasattr(blob, "reload"):
                    blob.reload()
                existing_bytes = blob.download_as_bytes()
                generation = getattr(blob, "generation", None)
                prefix = existing_bytes.decode("utf-8")
                if prefix and not prefix.endswith("\n"):
                    prefix += "\n"
                updated = prefix + line
                upload_kwargs: dict[str, Any] = {"content_type": "application/x-ndjson"}
                if isinstance(generation, int):
                    upload_kwargs["if_generation_match"] = generation
                blob.upload_from_string(updated, **upload_kwargs)
                return f"gs://{self._bucket_name}/{ANNOTATION_EVENTS_BLOB}"
            except NotFound:
                try:
                    blob.upload_from_string(
                        line,
                        content_type="application/x-ndjson",
                        if_generation_match=0,
                    )
                    return f"gs://{self._bucket_name}/{ANNOTATION_EVENTS_BLOB}"
                except PreconditionFailed:
                    if attempt == max_attempts - 1:
                        raise
            except PreconditionFailed:
                if attempt == max_attempts - 1:
                    raise
        raise RuntimeError("Failed to append annotation audit event after retries")

    def write_snapshot(self, parquet_bytes: bytes) -> str:
        """Upload Parquet snapshot bytes atomically to gs://{bucket}/snapshots/posts.parquet."""
        blob = self._bucket().blob(SNAPSHOT_BLOB)
        blob.upload_from_string(parquet_bytes, content_type="application/vnd.apache.parquet")
        return f"gs://{self._bucket_name}/{SNAPSHOT_BLOB}"

    def read_snapshot(self) -> bytes | None:
        """Download snapshots/posts.parquet bytes from GCS, or None if missing."""
        blob = self._bucket().blob(SNAPSHOT_BLOB)
        try:
            return blob.download_as_bytes()
        except NotFound:
            return None


class LocalExportStorage:
    """Atomic local filesystem ExportStorage for development and offline testing."""

    def __init__(self, root_dir: Path) -> None:
        self._root_dir = Path(root_dir)
        self._append_lock = threading.Lock()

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

    def append_annotation_event(self, event: AnnotationEvent) -> str:
        """Append a JSONL annotation audit event to {root}/annotations/events.jsonl."""
        target = self._root_dir / ANNOTATION_EVENTS_BLOB
        line = (event.model_dump_json() + "\n").encode("utf-8")
        with self._append_lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("ab") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        return str(target)

    def write_snapshot(self, parquet_bytes: bytes) -> str:
        """Atomically write Parquet snapshot bytes to {root}/snapshots/posts.parquet."""
        return self._atomic_write(SNAPSHOT_BLOB, parquet_bytes)

    def read_snapshot(self) -> bytes | None:
        """Read {root}/snapshots/posts.parquet bytes, or None if missing."""
        target = self._root_dir / SNAPSHOT_BLOB
        try:
            return target.read_bytes()
        except FileNotFoundError:
            return None


def get_export_storage(settings: Settings | None = None) -> ExportStorage:
    """Return GCSExportStorage when GCS_BUCKET is configured, else LocalExportStorage."""
    cfg = settings or Settings()
    bucket = (cfg.gcs_bucket or "").strip()
    if bucket:
        return GCSExportStorage(bucket)
    return LocalExportStorage(Path(tempfile.gettempdir()) / "linkedin-saved-rag-exports")
