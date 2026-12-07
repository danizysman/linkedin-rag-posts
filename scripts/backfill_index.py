"""Backfill normalized author names, URN-derived posted_ts, and author-aware vectors.

Existing Qdrant points predate `author_name_norm`, Snowflake `posted_ts` fallback, and the
`Author: ...` line in the embedding text. This script updates them in place without calling
Gemini: stored `ai_summary` / `ai_tags` are reused and vectors are recomputed locally with
FastEmbed when `--reembed` is passed.

Usage:
    uv run python -m scripts.backfill_index --dry-run
    uv run python -m scripts.backfill_index --reembed
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from qdrant_client import QdrantClient, models

from src.db import (
    COLLECTION_NAME,
    embed_texts,
    ensure_collection,
    extract_urn_timestamp,
    get_qdrant_client,
    normalize_author_name,
)
from src.ingest import _build_embedding_text

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 64


def compute_payload_updates(payload: dict[str, Any]) -> dict[str, Any]:
    """Return payload fields that need backfilling for one stored point."""
    updates: dict[str, Any] = {}
    author_norm = normalize_author_name(payload.get("author_name"))
    if payload.get("author_name_norm") != author_norm:
        updates["author_name_norm"] = author_norm
    if payload.get("posted_ts") is None:
        urn_ts = extract_urn_timestamp(payload.get("post_urn"))
        if urn_ts is not None:
            updates["posted_ts"] = urn_ts
    return updates


def _process_batch(
    client: QdrantClient,
    records: list[models.Record],
    collection_name: str,
    reembed: bool,
    dry_run: bool,
    stats: dict[str, int],
) -> None:
    pending_payload_ops: list[models.SetPayloadOperation] = []
    reembed_points: list[tuple[Any, dict[str, Any]]] = []

    for record in records:
        payload = dict(record.payload or {})
        updates = compute_payload_updates(payload)
        if "author_name_norm" in updates:
            stats["author_name_norm"] += 1
        if "posted_ts" in updates:
            stats["posted_ts_from_urn"] += 1

        if reembed:
            reembed_points.append((record.id, {**payload, **updates}))
        elif updates:
            pending_payload_ops.append(
                models.SetPayloadOperation(
                    set_payload=models.SetPayload(payload=updates, points=[record.id])
                )
            )

    if dry_run:
        stats["reembedded"] += len(reembed_points)
        stats["payload_updated"] += len(pending_payload_ops)
        return

    if pending_payload_ops:
        client.batch_update_points(
            collection_name=collection_name, update_operations=pending_payload_ops
        )
        stats["payload_updated"] += len(pending_payload_ops)

    if reembed_points:
        texts = [
            _build_embedding_text(
                payload,
                ai_tags=list(payload.get("ai_tags") or []),
                ai_summary=payload.get("ai_summary") or "",
            )
            for _, payload in reembed_points
        ]
        dense_vecs, sparse_vecs = embed_texts(texts)
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector={"dense": dense_vec, "sparse": sparse_vec},
                    payload=payload,
                )
                for (point_id, payload), dense_vec, sparse_vec in zip(
                    reembed_points, dense_vecs, sparse_vecs, strict=True
                )
            ],
        )
        stats["reembedded"] += len(reembed_points)


def backfill(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    reembed: bool = False,
    dry_run: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, int]:
    """Backfill every point in the collection and return per-field counts."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not dry_run:
        ensure_collection(client, collection_name=collection_name)

    stats = {
        "scanned": 0,
        "author_name_norm": 0,
        "posted_ts_from_urn": 0,
        "payload_updated": 0,
        "reembedded": 0,
    }
    offset: Any = None
    while True:
        records, offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if records:
            stats["scanned"] += len(records)
            _process_batch(client, records, collection_name, reembed, dry_run, stats)
            logger.info("Processed %d points", stats["scanned"])
        if offset is None:
            return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--reembed",
        action="store_true",
        help="Recompute dense + sparse vectors (adds 'Author: ...' to indexed text).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report counts without writing.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    args = parser.parse_args()

    stats = backfill(
        get_qdrant_client(),
        collection_name=args.collection,
        reembed=args.reembed,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
    )
    print(json.dumps({"dry_run": args.dry_run, **stats}))


if __name__ == "__main__":
    main()
