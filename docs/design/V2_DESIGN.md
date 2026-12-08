# V2 Design: Richer Filtering, User Annotations & Embedded Analytics

- **Status:** Complete (Goldfish 1–4 implemented)
- **Target Repo:** `linkedin-saved-rag` (`danizysman/linkedin-rag-posts`)
- **Scope:** Single-user personal knowledge base (non-multi-tenant)

---

## 1. Architectural Decision: Single-Store Qdrant + GCS + Embedded DuckDB

### Context
V1 uses Qdrant Cloud (dense + FastEmbed sparse hybrid retrieval with payload filtering) as the active search store and Google Cloud Storage (GCS) as the immutable archive of raw JSON export batches. For V2, top priorities are:
1. **Richer filtering & faceting** (tags, collections, author grouping, read/star state, date ranges)
2. **Mutable user annotations** (personal notes, custom tags, folder/collection assignments, read/star status)
3. **Unified database topology** (avoiding operational sprawl on Cloud Run)
4. **SQL-grade analytics** (save velocity, unread backlog by topic, top authors, tag co-occurrence)

### Decision
Do **not** introduce a separate relational database server (PostgreSQL/SQLite) alongside Qdrant. Instead:
- **Keep Qdrant Cloud as the single live operational store**, leveraging native payload indexes, `set_payload` for in-place mutable metadata updates (zero re-embedding cost), `facet()` for tag/author counts, and `group_by` for author deduplication.
- **Keep GCS as the immutable event & snapshot archive**, persisting both raw export batches and append-only user annotation events.
- **Embed DuckDB (`duckdb` + `httpfs`)** as an on-demand analytical query layer reading Parquet snapshots (or JSONL exports) directly from GCS—requiring zero always-on database instances, zero schema migrations, and zero dual-write sync logic.

### Consequences
- **Pros:** Single source of truth for retrieval + metadata; zero dual-write drift; instant `set_payload` mutations without re-calling Gemini enrichment or FastEmbed; low barrier for open-source self-hosters (`QDRANT_URL` + `GCS_BUCKET` remain the only stateful dependencies).
- **Cons:** Cross-post relational joins remain denormalized inside Qdrant payloads; large-scale analytical queries rely on periodic or post-mutation Parquet compaction on GCS rather than live OLTP transactions.

---

## 2. Qdrant Payload Schema Extensions (V2)

Existing V1 payload fields (`post_urn`, `author_name`, `author_name_norm`, `post_text`, `post_url`, `posted_at`, `posted_ts`, `ingested_at`, `summary`, `tags`, `entities`) remain unchanged. V2 adds user-owned mutable fields scoped clearly so re-ingestion never overwrites them:

| Field | Type | Indexed As | Default | Mutable By | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `user_tags` | `list[str]` | `keyword` | `[]` | User (`PATCH`) | Personal taxonomy tags (normalized lowercase-kebab). |
| `user_notes` | `str` | `text` (optional) | `""` | User (`PATCH`) | Free-form personal markdown notes / takeaways on the post. |
| `collections` | `list[str]` | `keyword` | `[]` | User (`PATCH`) | Named folders or reading lists (e.g., `"agentic-evals"`, `"system-design"`). |
| `is_read` | `bool` | `bool` | `false` | User (`PATCH`) | Reading queue status. |
| `is_starred` | `bool` | `bool` | `false` | User (`PATCH`) | High-signal bookmark flag. |
| `annotated_at` | `int \| None` | `integer` | `None` | System | Unix epoch timestamp (seconds) of the last user annotation update. |
| `content_type` | `str` | `keyword` | `"post"` | Ingest | Extracted post format (`"post"`, `"article"`, `"video"`, `"document"`, `"repost"`). |

### Re-Ingestion Preservation Rule (Ingest Layer)
When `POST /v1/exports` detects an existing `post_urn` whose `post_text` changed (requiring re-enrichment and `upsert`), the ingestion pipeline **must** copy `user_tags`, `user_notes`, `collections`, `is_read`, `is_starred`, and `annotated_at` from the existing Qdrant point payload into the updated payload before upserting.

---

## 3. REST API Additions

All new routes enforce the existing `Authorization: Bearer <RAG_API_KEY>` dependency.

### 3.1 `PATCH /v1/posts/{post_urn}` — Mutate User Annotations
Updates user-owned fields in-place via `client.set_payload(...)` without touching vectors or LLM-generated fields, and appends an audit event to the GCS annotation event log (`annotations/` prefix).

**Request Body (all fields optional; `None` = omit/no-op):**
```json
{
  "user_tags": ["evals", "rag"],
  "add_tags": ["must-read"],
  "remove_tags": ["triage"],
  "user_notes": "Compare this hybrid RRF setup against our Qdrant sparse weights.",
  "collections": ["architecture-refs"],
  "is_read": true,
  "is_starred": true
}
```
- **Validation:** Enforce strict length caps (`user_notes <= 10_000` chars, max `50` `user_tags` / `collections` per post, each `<= 64` chars) to prevent payload bloat.
- **Response (`200 OK`):** Returns the updated `post_urn` and merged annotation fields (`user_tags`, `user_notes`, `collections`, `is_read`, `is_starred`, `annotated_at`). Returns `404 Not Found` if `post_urn` does not exist in Qdrant.

### 3.2 `GET /v1/facets` — Faceted Counts for Filtering & Browsing
Wraps Qdrant's `client.facet(...)` API to return top facet values and counts across `tags`, `user_tags`, `collections`, `author_name_norm`, and `content_type`, optionally scoped by active filter query parameters (`is_read`, `is_starred`, `collection`, `posted_after`, `posted_before`).

**Response (`200 OK`):**
```json
{
  "total_matching": 4538,
  "facets": {
    "tags": [{"value": "llm-evals", "count": 312}, {"value": "agents", "count": 289}],
    "user_tags": [{"value": "must-read", "count": 42}],
    "collections": [{"value": "architecture-refs", "count": 19}],
    "author_name_norm": [{"value": "eugene yan", "count": 27}],
    "content_type": [{"value": "post", "count": 4102}, {"value": "document", "count": 436}]
  }
}
```

### 3.3 Extended Filter Parameters on `POST /v1/search` & `POST /v1/ask`
Extend `SearchRequest` / `AskRequest` filter models with:
- `user_tags: list[str] | None` (match any / match all toggle via `filter_mode: "any" | "all"`)
- `collections: list[str] | None`
- `is_read: bool | None`
- `is_starred: bool | None`
- `content_type: str | None`
- `group_by_author: bool = False` (uses Qdrant `query_points_groups` on `author_name_norm` with `group_size=1` to prevent a single prolific author from dominating top-K context)

### 3.4 `GET /v1/analytics` — Embedded DuckDB SQL Rollups
Queries the compacted Parquet snapshot (`snapshots/` object prefix in GCS) in-process using DuckDB (`duckdb.connect(":memory:")`) and returns pre-defined summary metrics:
- `saves_by_month`: Monthly ingestion and original post volume time series.
- `unread_backlog_by_tag`: Unread vs. read counts grouped by top LLM and user tags.
- `top_authors`: Top 25 authors by total saved posts, starred ratio, and latest save timestamp.
- `annotation_coverage`: Total posts, starred count, read percentage, and annotated notes count.

---

## 4. MCP Server Additions

Expose V2 filtering, annotation, and browsing natively to Claude Code / MCP clients:

1. **`annotate_post`**
   - **Inputs:** `post_urn: str`, `user_notes: str | None`, `add_tags: list[str] | None`, `remove_tags: list[str] | None`, `collections: list[str] | None`, `is_read: bool | None`, `is_starred: bool | None`
   - **Behavior:** Calls the same internal `update_post_annotations(...)` helper as `PATCH /v1/posts/{post_urn}` so MCP clients can mark posts as read, tag them, or save synthesis notes during a research session.
2. **`list_facets`**
   - **Inputs:** `field: Literal["tags", "user_tags", "collections", "author_name_norm", "content_type"]`, `limit: int = 25`, `is_read: bool | None = None`, `is_starred: bool | None = None`
   - **Behavior:** Calls `client.facet(...)` so an LLM agent can discover existing collections, tags, or top authors before constructing filtered `search_saved_posts` queries.
3. **`search_saved_posts` (Extended)**
   - Add optional parameters `user_tags`, `collections`, `is_read`, `is_starred`, and `group_by_author` to the existing hybrid search tool.
4. **`get_library_analytics`**
   - **Inputs:** `metric: Literal["overview", "saves_by_month", "unread_backlog", "top_authors"]`
   - **Behavior:** Runs the bounded read-only DuckDB query against the GCS Parquet snapshot (no arbitrary raw SQL input exposed to the LLM).

---

## 5. GCS Snapshot & Compaction Flow

To keep DuckDB analytics fast (under 150 ms) without scanning thousands of small JSON files:
1. **`POST /v1/exports` & `PATCH /v1/posts/{post_urn}`** write immutable raw export batches (`exports/` prefix) and annotation events (`annotations/` prefix).
2. **Snapshot Compaction (`POST /v1/admin/compact-snapshot`):**
   - Scrolls Qdrant payloads in batches (`scroll(with_payload=True, with_vectors=False)`), writes a single Parquet file via DuckDB/PyArrow, and uploads it atomically to the GCS `snapshots/` prefix.
   - Can be triggered after `POST /v1/exports` (debounced/background task) or via a Cloud Scheduler job.

---

## 6. Elephant / Goldfish Implementation Slices

- [x] **Goldfish 1 — Payload Indexes & Ingest Preservation:**
  - [x] Add new Qdrant payload indexes (`user_tags`, `collections`, `is_read`, `is_starred`, `annotated_at`, `content_type`) idempotently in the database initialization layer.
  - [x] Preserve user annotation fields on `post_text` updates during ingestion.
  - [x] Add unit tests verifying index creation and re-ingestion field preservation.
- [x] **Goldfish 2 — Annotation Mutation & Audit Log:**
  - [x] Implement `PATCH /v1/posts/{post_urn}` and MCP `annotate_post` via a shared mutation helper, writing append-only JSONL events to GCS.
  - [x] Add unit tests for tag normalization, set arithmetic, length validation, and 404 handling.
- [x] **Goldfish 3 — Facets & Extended Hybrid Filters:**
  - [x] Implement `GET /v1/facets`, `group_by_author`, and new filter predicates across the database, REST API, and MCP layers + unit tests.
- [x] **Goldfish 4 — DuckDB Analytics & Parquet Compaction:**
  - [x] Add `duckdb` dependency, implement Parquet snapshot compaction and `GET /v1/analytics` + MCP `get_library_analytics` + unit tests.