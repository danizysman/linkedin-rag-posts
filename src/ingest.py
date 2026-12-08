"""Ingestion pipeline and CLI for LinkedIn saved posts JSON exports."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.auth.exceptions import GoogleAuthError
from google.genai.errors import APIError
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.db import (
    COLLECTION_NAME,
    ClassifiedPost,
    classify_posts,
    deduplicate_and_validate_posts,
    embed_texts,
    ensure_collection,
    extract_preserved_annotations,
    extract_urn_timestamp,
    get_existing_ids,
    get_qdrant_client,
    make_point_id,
    normalize_author_name,
)
from src.enrich import PostEnrichment, enrich_post, get_genai_client
from src.schemas.exports import IngestionManifest
from src.storage import ExportStorage

logger = logging.getLogger(__name__)

BATCH_SIZE = 50
MAX_ENRICH_WORKERS = 6
DEFAULT_ENRICH_CONCURRENCY = 5


_EXPLICIT_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%b %d, %Y",
    "%B %d, %Y",
)


def parse_timestamp(value: Any) -> int | None:
    """Normalize ISO-8601, epoch sec/ms, or explicit dates to Unix epoch seconds.

    Returns None for missing values or relative LinkedIn strings like '3mo' or '12h •'.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        ts = value / 1000.0 if abs(value) >= 1_000_000_000_000 else float(value)
        return int(ts) if ts > 0 else None
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    try:
        numeric = float(text)
    except ValueError:
        numeric = None
    if numeric is not None:
        ts = numeric / 1000.0 if abs(numeric) >= 1_000_000_000_000 else numeric
        return int(ts) if ts > 0 else None

    iso_candidate = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return int(dt.timestamp())
    except ValueError:
        pass

    for fmt in _EXPLICIT_DATE_FORMATS:
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=UTC)
            return int(dt.timestamp())
        except ValueError:
            continue

    return None


UNKNOWN_AUTHOR = "Unknown Author"


def _build_embedding_text(record: dict[str, Any], ai_tags: list[str], ai_summary: str) -> str:
    """Combine author, post text (or image alt fallback), AI summary, and tags for embedding."""
    base_text = (record.get("post_text") or "").strip() or (
        record.get("post_image_alt") or ""
    ).strip()
    author = (record.get("author_name") or "").strip()
    parts = [f"Author: {author}"] if author and author != UNKNOWN_AUTHOR else []
    if base_text:
        parts.append(base_text)
    if ai_summary:
        parts.append(f"Summary: {ai_summary}")
    if ai_tags:
        parts.append(f"Tags: {', '.join(ai_tags)}")
    return "\n\n".join(parts) or str(record.get("post_urn", ""))


def _first_parsed_timestamp(record: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    """Return the first parseable timestamp across candidate keys in priority order."""
    for key in keys:
        ts = parse_timestamp(record.get(key))
        if ts is not None:
            return ts
    return None


def _resolve_content_type(record: dict[str, Any]) -> str:
    """Resolve normalized content_type from record metadata, defaulting to 'post'."""
    raw = record.get("content_type")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    post_urn = record.get("post_urn")
    if isinstance(post_urn, str) and post_urn.strip().startswith("urn:li:article:"):
        return "article"
    if record.get("has_video"):
        return "video"
    return "post"


def _build_payload(
    record: dict[str, Any],
    ai_tags: list[str],
    ai_summary: str,
    *,
    content_sha256: str | None = None,
    ingested_at: int | None = None,
    updated_at: int | None = None,
    preserved_annotations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract normalized Qdrant payload fields from a LinkedIn post record."""
    posted_ts = _first_parsed_timestamp(
        record, ("posted_ts", "posted_date", "posted_time", "date")
    ) or extract_urn_timestamp(record.get("post_urn"))
    saved_ts = _first_parsed_timestamp(record, ("saved_ts", "saved_at", "scraped_at", "timestamp"))
    author_profile_url = record.get("author_profile_url")
    if author_profile_url is None:
        author_profile_url = record.get("author_url")
    author_name = record.get("author_name") or ""
    annotations = extract_preserved_annotations(preserved_annotations)

    payload: dict[str, Any] = {
        "post_urn": record.get("post_urn"),
        "post_url": record.get("post_url"),
        "author_name": author_name,
        "author_name_norm": normalize_author_name(author_name),
        "author_profile_url": author_profile_url,
        "author_headline": record.get("author_headline"),
        "post_text": record.get("post_text") or "",
        "ai_tags": ai_tags,
        "ai_summary": ai_summary,
        "has_image": bool(record.get("has_image", False)),
        "has_video": bool(record.get("has_video", False)),
        "is_company_post": bool(record.get("is_company_post", False)),
        "content_type": _resolve_content_type(record),
        "post_image_alt": record.get("post_image_alt"),
        "posted_time": record.get("posted_time"),
        "posted_date": record.get("posted_date"),
        "posted_ts": posted_ts,
        "saved_ts": saved_ts,
        "connection_degree": record.get("connection_degree"),
        **annotations,
    }

    resolved_sha = content_sha256 if content_sha256 is not None else record.get("content_sha256")
    resolved_ingested_at = ingested_at if ingested_at is not None else record.get("ingested_at")
    resolved_updated_at = updated_at if updated_at is not None else record.get("updated_at")
    if resolved_sha is not None:
        payload["content_sha256"] = resolved_sha
    if resolved_ingested_at is not None:
        payload["ingested_at"] = resolved_ingested_at
    if resolved_updated_at is not None:
        payload["updated_at"] = resolved_updated_at

    return payload


def _enrich_one(
    point_id: str,
    record: dict[str, Any],
    llm: genai.Client,
) -> tuple[str, dict[str, Any], PostEnrichment] | None:
    """Enrich a single post, returning None and logging on failure."""
    try:
        enrichment = enrich_post(
            post_text=record.get("post_text"),
            post_image_alt=record.get("post_image_alt"),
            client=llm,
        )
    except (APIError, ValidationError, ValueError, RuntimeError) as exc:
        logger.warning("Failed to enrich %s: %s", record.get("post_urn"), exc)
        return None
    return point_id, record, enrichment


def ingest_records(
    records: list[dict[str, Any]],
    qdrant_client: QdrantClient | None = None,
    genai_client: genai.Client | None = None,
    batch_size: int = BATCH_SIZE,
    max_workers: int = MAX_ENRICH_WORKERS,
    limit: int | None = None,
    dry_run: bool = False,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, int]:
    """Deduplicate, enrich concurrently, embed, and upsert LinkedIn post records in batches."""
    qdrant = qdrant_client or get_qdrant_client()
    ensure_collection(qdrant, collection_name=collection_name)

    target_records = records[:limit] if limit is not None else records
    seen_urns: set[str] = set()
    unique_items: list[tuple[str, dict[str, Any]]] = []
    skipped = 0
    failed = 0

    for record in target_records:
        post_urn = record.get("post_urn")
        if not isinstance(post_urn, str) or not post_urn.strip():
            failed += 1
            continue
        if post_urn in seen_urns:
            skipped += 1
            continue
        seen_urns.add(post_urn)
        unique_items.append((make_point_id(post_urn), record))

    existing_ids = get_existing_ids(
        qdrant,
        [pid for pid, _ in unique_items],
        collection_name=collection_name,
    )
    new_items = [(pid, rec) for pid, rec in unique_items if pid not in existing_ids]
    skipped += len(unique_items) - len(new_items)

    if dry_run:
        return {"ingested": len(new_items), "skipped": skipped, "failed": failed}

    llm = genai_client or get_genai_client()
    ingested = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for start in range(0, len(new_items), batch_size):
            batch = new_items[start : start + batch_size]
            futures = [
                executor.submit(_enrich_one, point_id, record, llm) for point_id, record in batch
            ]

            enriched_batch: list[tuple[str, dict[str, Any], list[str], str, str]] = []
            for future in futures:
                outcome = future.result()
                if outcome is None:
                    failed += 1
                    continue
                point_id, record, enrichment = outcome
                embed_text = _build_embedding_text(
                    record,
                    ai_tags=enrichment.ai_tags,
                    ai_summary=enrichment.ai_summary,
                )
                enriched_batch.append(
                    (point_id, record, enrichment.ai_tags, enrichment.ai_summary, embed_text)
                )

            if not enriched_batch:
                continue

            dense_vecs, sparse_vecs = embed_texts([item[4] for item in enriched_batch])
            points = [
                models.PointStruct(
                    id=point_id,
                    vector={"dense": dense_vec, "sparse": sparse_vec},
                    payload=_build_payload(record, ai_tags=ai_tags, ai_summary=ai_summary),
                )
                for (point_id, record, ai_tags, ai_summary, _), dense_vec, sparse_vec in zip(
                    enriched_batch, dense_vecs, sparse_vecs, strict=True
                )
            ]

            qdrant.upsert(collection_name=collection_name, points=points)
            ingested += len(points)
            logger.info(
                "Upserted batch %d-%d (%d total ingested)",
                start,
                start + len(batch),
                ingested,
            )

    return {"ingested": ingested, "skipped": skipped, "failed": failed}


async def _enrich_delta(
    item: ClassifiedPost,
    llm: genai.Client | None,
    semaphore: asyncio.Semaphore,
) -> PostEnrichment:
    """Enrich a single new/updated post under semaphore limit with raw text fallback."""
    async with semaphore:
        try:
            return await asyncio.to_thread(
                enrich_post,
                post_text=item.post.post_text,
                post_image_alt=item.post.post_image_alt,
                client=llm,
            )
        except (APIError, ValidationError, ValueError, RuntimeError, GoogleAuthError) as exc:
            logger.warning(
                "Enrichment failed for %s (%s); falling back to raw text embedding.",
                item.post.post_urn,
                exc,
            )
            return PostEnrichment(ai_tags=[], ai_summary="")


async def _embed_and_upsert_deltas(
    deltas: list[ClassifiedPost],
    enrichments: list[PostEnrichment],
    qdrant: QdrantClient,
    collection_name: str,
    batch_size: int,
) -> None:
    """Embed enriched delta posts and upsert them to Qdrant in bounded batches."""
    for start in range(0, len(deltas), batch_size):
        batch_items = deltas[start : start + batch_size]
        batch_enrichments = enrichments[start : start + batch_size]
        batch_records: list[dict[str, Any]] = []
        batch_texts: list[str] = []

        for item, enrichment in zip(batch_items, batch_enrichments, strict=True):
            record = item.post.model_dump()
            batch_records.append(record)
            batch_texts.append(
                _build_embedding_text(
                    record,
                    ai_tags=enrichment.ai_tags,
                    ai_summary=enrichment.ai_summary,
                )
            )

        dense_vecs, sparse_vecs = await asyncio.to_thread(embed_texts, batch_texts)
        points = [
            models.PointStruct(
                id=item.point_id,
                vector={"dense": dense_vec, "sparse": sparse_vec},
                payload=_build_payload(
                    record,
                    ai_tags=enrichment.ai_tags,
                    ai_summary=enrichment.ai_summary,
                    content_sha256=item.content_sha256,
                    ingested_at=item.ingested_at,
                    updated_at=item.updated_at,
                    preserved_annotations=item.preserved_annotations,
                ),
            )
            for item, enrichment, record, dense_vec, sparse_vec in zip(
                batch_items,
                batch_enrichments,
                batch_records,
                dense_vecs,
                sparse_vecs,
                strict=True,
            )
        ]
        await asyncio.to_thread(
            qdrant.upsert,
            collection_name=collection_name,
            points=points,
        )


def _compute_manifest_status(
    total_rows: int,
    failed_count: int,
) -> Literal["completed", "completed_with_errors", "failed"]:
    """Compute manifest status from row totals and quarantine failures."""
    if total_rows == 0 or failed_count == total_rows:
        return "failed"
    if failed_count > 0:
        return "completed_with_errors"
    return "completed"


async def ingest_export(
    raw_rows: list[Any],
    export_id: str,
    source_blob: str,
    storage: ExportStorage | None = None,
    qdrant_client: QdrantClient | None = None,
    genai_client: genai.Client | None = None,
    settings: Settings | None = None,
    collection_name: str | None = None,
    max_enrich_concurrency: int = DEFAULT_ENRICH_CONCURRENCY,
    batch_size: int = BATCH_SIZE,
    now_ts: int | None = None,
) -> IngestionManifest:
    """Run 3-way idempotent export ETL with delta-only enrichment, quarantine, and manifest."""
    if max_enrich_concurrency < 1:
        raise ValueError("max_enrich_concurrency must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    started_at = datetime.now(UTC)
    start_monotonic = time.monotonic()
    cfg = settings or Settings()
    target_collection = collection_name or cfg.qdrant_collection

    dedup = deduplicate_and_validate_posts(raw_rows)
    qdrant = qdrant_client or get_qdrant_client(cfg)
    await asyncio.to_thread(ensure_collection, qdrant, collection_name=target_collection)
    classified = await asyncio.to_thread(
        classify_posts,
        qdrant,
        dedup.posts,
        collection_name=target_collection,
        now_ts=now_ts,
    )

    deltas = [item for item in classified if item.classification in ("new", "updated")]
    new_urns = [item.post.post_urn for item in deltas if item.classification == "new"]
    updated_urns = [item.post.post_urn for item in deltas if item.classification == "updated"]
    skipped_urns = [item.post.post_urn for item in classified if item.classification == "skipped"]

    if deltas:
        llm = genai_client
        if llm is None:
            try:
                llm = get_genai_client(settings) if settings is not None else get_genai_client()
            except ValueError as exc:
                logger.warning(
                    "GenAI client unavailable during export %s (%s); continuing with fallback.",
                    export_id,
                    exc,
                )
                llm = None

        semaphore = asyncio.Semaphore(max_enrich_concurrency)
        enrichments = await asyncio.gather(
            *(_enrich_delta(item, llm, semaphore) for item in deltas)
        )
        await _embed_and_upsert_deltas(
            deltas=deltas,
            enrichments=enrichments,
            qdrant=qdrant,
            collection_name=target_collection,
            batch_size=batch_size,
        )

    failed_gcs_uri: str | None = None
    if dedup.failed_rows and storage is not None:
        failed_gcs_uri = await asyncio.to_thread(
            storage.write_failed_rows,
            export_id,
            dedup.failed_rows,
        )

    completed_at = datetime.now(UTC)
    duration_ms = max(0, int((time.monotonic() - start_monotonic) * 1000))
    total_rows = len(raw_rows)
    failed_count = len(dedup.failed_rows)
    manifest = IngestionManifest(
        export_id=export_id,
        source_blob=source_blob,
        failed_gcs_uri=failed_gcs_uri,
        status=_compute_manifest_status(total_rows, failed_count),
        started_at=started_at,
        completed_at=completed_at,
        duration_ms=duration_ms,
        total_rows=total_rows,
        intra_file_duplicates=dedup.intra_file_duplicates,
        new_count=len(new_urns),
        updated_count=len(updated_urns),
        skipped_count=len(skipped_urns),
        failed_count=failed_count,
        new_urns=new_urns,
        updated_urns=updated_urns,
        skipped_urns=skipped_urns,
        failed_rows=[row.to_summary() for row in dedup.failed_rows],
    )
    if storage is not None:
        await asyncio.to_thread(storage.write_manifest, manifest)
    return manifest


def load_records_from_path(path: Path) -> list[dict[str, Any]]:
    """Load LinkedIn post records from a single JSON file or a directory of *.json files."""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob("*.json"))
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    records: list[dict[str, Any]] = []
    for file_path in files:
        with file_path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
        if not isinstance(data, list):
            raise TypeError(f"Expected a JSON array in {file_path}")
        records.extend(data)
    return records


def main() -> None:
    """CLI entrypoint for ingesting LinkedIn saved posts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Ingest LinkedIn Saved Post Hero JSON exports into Qdrant."
    )
    parser.add_argument("path", type=Path, help="Path to a .json file or directory of *.json files")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Upsert batch size")
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_ENRICH_WORKERS,
        help="Max concurrent Gemini enrichment workers",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max input records to process")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check deduplication counts without calling Gemini or upserting",
    )
    args = parser.parse_args()

    records = load_records_from_path(args.path)
    summary = ingest_records(
        records,
        batch_size=args.batch_size,
        max_workers=args.workers,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
