# Design Specification: GCS-Backed ETL & Authenticated Remote MCP for LinkedIn Saved RAG

**Status:** Revised Draft (Post-EGM Review)  
**Target Repositories:**
- Backend & Infra: `linkedin-saved-rag` (FastAPI + Qdrant + FastEmbed on Google Cloud Run)
- Client Collector: `linkedin-chrome-ext` (Manifest V3 Chrome Extension)

**Deployment Model:** Single-tenant, self-hostable reference architecture via `scripts/bootstrap_gcp.sh` and `Makefile`

---

## 1. Problem Statement & Goals

### 1.1 Current Pain Points
1. **Manual Ingestion:** The Chrome extension downloads a local JSON file (`~/Downloads`), requiring a manual CLI run (`make ingest-cloud`) or an unauthenticated `POST /ingest` upload to parse, enrich, embed, and upsert vectors into Qdrant.
2. **No Content-Update Detection or Audit Trail:** `src/ingest.py` skips existing `post_urn`s (`get_existing_ids`) and conflates intra-file duplicates with previously ingested records in `"skipped"`; it does not detect updated `post_text`/metadata, keep the longest intra-file duplicate, or persist per-export audit manifests or quarantined failures.
3. **Unverified Offline Runtime & Fragile Input Handling:** `Dockerfile` already bakes both FastEmbed models into `/app/.cache/fastembed`, but omits `HF_HUB_OFFLINE=1` to guarantee zero runtime Hugging Face Hub calls. In addition, non-URN input fields lack schema validation.
4. **Local-Only MCP Surface & Unauthenticated HTTP Routes:** `src/mcp_server.py` exposes `MCPServer` only over local `stdio`, while `src/main.py` exposes `/ingest`, `/search`, and `/ask` with no application-level authentication and relies on Cloud Run `--no-allow-unauthenticated` (`gcloud run services proxy`).
5. **Replicability Gap:** Personal defaults and manual GCP setup steps make it harder for another operator to clone the repository and stand up an identical stack in their own GCP project.

### 1.2 Design Goals
- **Direct Server-Side GCS Archive & Synchronous ETL (`POST /v1/exports`):** Accept JSON exports directly from the Chrome extension over Bearer auth, archive immutable raw payloads to GCS, run 3-way idempotent enrichment/embedding/upsert, quarantine invalid rows, persist an audit manifest, and return `IngestionManifest` synchronously.
- **Deterministic Three-Way Idempotency:** Classify valid records as `new`, `updated`, or `skipped` using `UUIDv5(post_urn)` + `content_sha256` without overwriting `ingested_at` on updates.
- **Quarantined Schema Resilience & Graceful Enrichment Fallback:** Validate records with Pydantic v2 (`RawSavedPost`) aligned to `content.js`; isolate malformed rows into `failed/{export_id}.json` without aborting valid rows, and fall back to raw text embedding if Gemini enrichment fails.
- **Authenticated Remote MCP (`/mcp`):** Mount the existing `src/mcp_server.py` (`MCPServer`) over Streamable HTTP behind constant-time `Authorization: Bearer <RAG_API_KEY>` middleware (`--allow-unauthenticated` Cloud Run ingress; `/health` left public).
- **Scripted Self-Hosting:** Provide an idempotent `scripts/bootstrap_gcp.sh` alongside `Makefile` (`deploy` target) and `.env.cloud.example` so an operator can deploy the stack cleanly.

### 1.3 Non-Goals
- Multi-tenant SaaS user management, OAuth login flows, or Qdrant tenant payload sharding (each operator deploys an isolated single-owner stack).
- Automated headless browser scraping of LinkedIn (collection remains user-initiated inside their authenticated browser session via the Manifest V3 extension).
- Asynchronous Eventarc / V4 Signed URL upload orchestration (unnecessary for single-owner exports within Cloud Run's 32 MiB request limit).

---

## 2. System Architecture

### 2.1 End-to-End Data Flow
1. **Direct Authenticated Upload:** User clicks **Upload to RAG** in the Chrome extension popup -> Extension sends `POST /v1/exports` with `Authorization: Bearer <RAG_API_KEY>` and `Content-Type: application/json` (automatically chunking exports exceeding 15 MiB into sequential batches if needed).
2. **Raw Archival:** FastAPI validates request size (`<= 15_728_640` bytes / 15 MiB), generates `export_id` (`exp_<uuid4_hex>`), and archives the raw JSON array to `gs://${GCS_BUCKET}/raw/YYYY-MM-DD_{export_id}.json` (skipped when `GCS_BUCKET` is unset for local development).
3. **Validation & Quarantine:** Worker parses items with `RawSavedPost`, writing malformed items to `failed/{export_id}.json` without aborting valid rows, and deduplicates intra-file `post_urn`s (keeping the longest `post_text`).
4. **Three-Way Classification & Delta Enrichment:** Worker queries Qdrant for existing `(content_sha256, ingested_at)` payloads, classifies each record as `new`, `updated`, or `skipped`, and runs `src/enrich.py:enrich_post` **only on `new` and `updated` deltas** under bounded concurrency (`Semaphore(5)`), falling back to raw text embedding (`ai_tags=[]`, `ai_summary=""`) if Gemini returns an error.
5. **Embedding & Batched Upsert:** Worker embeds `new` + `updated` records in batches of 50 (`BATCH_SIZE = 50`) using `src/db.py:embed_texts` (dense + BM25 sparse) and upserts each batch to Qdrant.
6. **Manifest Persistence & Response:** Worker writes `manifests/{export_id}.json` to GCS and returns `200 OK` with `IngestionManifest` directly to the extension, which renders `+42 new · 3 updated · 18 skipped · 0 failed`.
7. **Agentic Retrieval:** Remote MCP clients (Claude Code, Cursor, Antigravity CLI) connect to `https://<service-url>/mcp` with `Authorization: Bearer <RAG_API_KEY>` invoking `search_saved_posts`, `get_saved_post`, and `ask_saved_posts`.

### 2.2 GCS Bucket Layout (`gs://${PROJECT_ID}-linkedin-rag`)

| Prefix | Retention / Lifecycle | Purpose |
| :--- | :--- | :--- |
| `raw/YYYY-MM-DD_{export_id}.json` | Object Versioning enabled; transition to Nearline after 30 days | Immutable raw JSON exports uploaded via `POST /v1/exports` |
| `manifests/{export_id}.json` | Standard storage (`< 500 KB`, omits `raw_payload`) | Per-export audit report (`new`, `updated`, `skipped`, `failed`, `failed_gcs_uri`) |
| `failed/{export_id}.json` | Standard storage; manual inspection / replay | Quarantined `FailedRowRecord` entries including `raw_payload` |

---

## 3. Data Models & Idempotency Contract

### 3.1 Deterministic Identifiers & Content Hashing
Because users frequently export overlapping sets of saved posts, ingestion is idempotent across exports:

1. **Qdrant Point ID (`point_id`):**
   `point_id = make_point_id(canonical_post_urn)` (`str(uuid.uuid5(uuid.NAMESPACE_URL, canonical_post_urn))`), where `canonical_post_urn = post_urn.strip()`.
2. **Content Fingerprint (`content_sha256`):**
   - Normalize text fields: `(value or "").strip().replace("\r\n", "\n")`.
   - Normalize `None` optional strings (`author_profile_url`, `post_url`, `post_image_alt`) to `""` before hashing (never literal `"None"`).
   - Compute `sha256("|".join([norm_text, norm_image_alt, norm_author_name, norm_author_profile_url, norm_post_url]).encode("utf-8")).hexdigest()`.
   - Stored in Qdrant `payload["content_sha256"]`.

### 3.2 Three-Way Classification & Intra-File Deduplication
1. **Intra-File Deduplication:** Group valid records by `canonical_post_urn`. When multiple rows share a `post_urn`, keep the row with the longest normalized `post_text` (breaking equal-length ties by keeping the **first** occurrence) and increment `intra_file_duplicates`.
2. **Legacy Qdrant Points:** Existing points ingested before this change lack `content_sha256` and `ingested_at`. Any existing point with `content_sha256 is None` is classified as `updated`, and `ingested_at` is initialized to the current Unix epoch seconds (`int(time.time())`) if absent.
3. **Classification Table:**

| Existing Qdrant Point? | `content_sha256` Match? | Classification | Action Taken |
| :--- | :--- | :--- | :--- |
| No | N/A | **`new`** | Enrich (with raw fallback) + FastEmbed dense/sparse + upsert with `ingested_at` & `updated_at` (epoch `int`) |
| Yes | No (or `None` legacy) | **`updated`** | Re-enrich (with raw fallback) + re-embed + overwrite point; preserve `ingested_at`, update `updated_at` |
| Yes | Yes | **`skipped`** | No Gemini call, no FastEmbed call, no Qdrant write; record URN in `skipped_urns` |

### 3.3 Interface Contracts (`src/schemas/exports.py`)
- **`RawSavedPost`** (`ConfigDict(extra="ignore")`, aligned to `linkedin-chrome-ext/content.js:extractCardData`):
  - Required identity: `post_urn: str` (`min_length=5`, stripped via validator).
  - Content fields: `post_text: str = ""`, `post_image_alt: str | None = None`, `post_url: str | None = None`. A `@model_validator(mode="after")` requires at least one of `post_text.strip()`, `(post_image_alt or "").strip()`, or `(post_url or "").strip()` to be non-empty so image/video/link-only posts are accepted rather than quarantined.
  - Author fields: `author_name: str = "Unknown Author"` (with `@field_validator("author_name", mode="before")` coercing `None` or blank strings to `"Unknown Author"`), `author_profile_url: str | None = Field(default=None, validation_alias=AliasChoices("author_profile_url", "author_url"))`, `author_headline: str | None = None`, `author_profile_image_url: str | None = None`, `connection_degree: str | None = None`.
  - Media & timestamps: `has_image: bool = False`, `has_video: bool = False`, `is_company_post: bool = False`, `post_image_url: str | None = None`, `posted_date: str | None = None`, `posted_time: str | None = None`, `posted_ts: int | None = None`, `saved_ts: int | None = None`, `saved_at: str | int | float | None = None` (parsed via existing `src/ingest.py:parse_timestamp` to populate `posted_ts` / `saved_ts`).
- **`FailedRowRecord`**: `{row_index: int, raw_urn: str | None, error: str, raw_payload: dict}` — written only to `failed/{export_id}.json`.
- **`ManifestFailureSummary`**: `{row_index: int, raw_urn: str | None, error: str}` — lightweight summary stored in `IngestionManifest.failed_rows` (omitting `raw_payload` so manifests remain `< 500 KB`).
- **`IngestionManifest`**: `{export_id, source_blob, failed_gcs_uri: str | None, status: Literal["completed", "completed_with_errors", "failed"], started_at: datetime, completed_at: datetime, duration_ms: int, total_rows: int, intra_file_duplicates: int, new_count: int, updated_count: int, skipped_count: int, failed_count: int, new_urns: list[str], updated_urns: list[str], skipped_urns: list[str], failed_rows: list[ManifestFailureSummary]}`.
  - Accounting invariant: `total_rows == intra_file_duplicates + new_count + updated_count + skipped_count + failed_count`.
  - Status rules: `"completed"` when `failed_count == 0`; `"completed_with_errors"` when `failed_count > 0` and `(new_count + updated_count + skipped_count) > 0`; `"failed"` when `failed_count == total_rows` (or `total_rows == 0` invalid batch).

---

## 4. API & Remote MCP Specification

### 4.1 Authentication Model
- **Cloud Run Ingress:** Deployed with `--allow-unauthenticated` so browser extension and external MCP clients reach FastAPI directly without a local `gcloud run services proxy`.
- **Application Bearer Middleware:** Enforce `Authorization: Bearer <RAG_API_KEY>` compared in constant time (`hmac.compare_digest`) against `settings.rag_api_key` across `/v1/*`, `/mcp`, and legacy `/ingest`, `/search`, `/ask` routes. Reject missing/invalid tokens with `401 Unauthorized` (`WWW-Authenticate: Bearer`).
- **Public Health Probe:** Leave `GET /health` unauthenticated (`200 OK {"status": "ok"}`) for Cloud Run startup/liveness probes.

### 4.2 REST Endpoints (`src/main.py`)

| Method & Path | Auth | Behavior & Status Codes |
| :--- | :--- | :--- |
| `GET /health` | Public | Returns `200 OK {"status": "ok"}`. |
| `GET /v1/auth/check` | Bearer | Validates `RAG_API_KEY` and returns `200 OK {"status": "ok"}` (used by extension "Test Connection"). |
| `POST /v1/exports` | Bearer | Accepts JSON array (`Content-Type: application/json`, max `15_728_640` bytes -> `413 Payload Too Large`; non-JSON content-type -> `415`; invalid JSON or non-list -> `400`). Archives raw JSON to `raw/YYYY-MM-DD_{export_id}.json`, executes 3-way ETL + delta enrichment (`Semaphore(5)`), writes `failed/{export_id}.json` (if any) + `manifests/{export_id}.json`, and returns `200 OK` with `IngestionManifest`. |
| `GET /v1/exports/{export_id}` | Bearer | Validates `^exp_[a-z0-9]+$` (`400` if invalid), reads `manifests/{export_id}.json` from GCS, and returns `200 OK` (`IngestionManifest`) or `404 Not Found`. |
| `POST /ingest`, `GET /search`, `POST /ask` | Bearer | Retained behind Bearer middleware for backward compatibility; `POST /ingest` delegates to the shared 3-way ingestion pipeline. |

### 4.3 Remote Streamable HTTP MCP Server (`/mcp`)
Reuse and extend `src/mcp_server.py` (`MCPServer("linkedin-saved-rag")`) so `stdio` and remote HTTP share one tool registry. Mount `mcp.streamable_http_app()` at `/mcp` inside `src/main.py`, enter `mcp.session_manager.run()` inside FastAPI's `lifespan` context, and wrap the `/mcp` ASGI app with the shared `RAG_API_KEY` Bearer check.

| MCP Tool | Signature | Purpose & Return Contract |
| :--- | :--- | :--- |
| **`search_saved_posts`** | `(q: str, limit: int = 10, author_name: str \| None = None, ai_tags: list[str] \| None = None, after_ts: int \| None = None, before_ts: int \| None = None, after_date: str \| None = None, date_field: DateField = "posted_ts") -> list[dict]` | Hybrid dense + BM25 RRF search reusing `src/db.py:hybrid_search` and `to_search_result`. If `after_date` (`YYYY-MM-DD`) is provided and `after_ts` is `None`, parses `after_date` (UTC start-of-day) to `after_ts`. Returns `list[SearchResult.model_dump()]`. |
| **`get_saved_post`** | `(post_urn: str) -> dict` | Direct Qdrant lookup via `make_point_id(post_urn.strip())` and `client.retrieve(..., with_payload=True)`. Returns the full payload dict (`post_urn`, `post_text`, `author_name`, `author_profile_url`, `post_url`, `ai_tags`, `ai_summary`, `posted_ts`, `saved_ts`, `content_sha256`, `ingested_at`, `updated_at`) or `{"error": "not_found", "post_urn": post_urn}` when absent. |
| **`ask_saved_posts`** | `(query: str, top_k: int = 5, author_name: str \| None = None, ai_tags: list[str] \| None = None) -> dict` | Retrieves top-`k` posts via `hybrid_search`, runs `synthesize_answer` (`gemini-3.8-flash`), and returns `{"answer": str, "sources": list[SearchResult]}` (per-post text truncated to 4,000 chars in LLM context). |

---

## 5. Stability, Security & Container Hardening

1. **Offline Model Baking (`Dockerfile`):**
   - Preserve existing `/app/.cache/fastembed` model pre-download (`TextEmbedding` + `SparseTextEmbedding`) in `Dockerfile` and add `ENV HF_HUB_OFFLINE=1` to the runtime stage alongside `FASTEMBED_CACHE_PATH=/app/.cache/fastembed` and `HF_HUB_DISABLE_TELEMETRY=1`.
2. **Cloud Run Resource Sizing & Event-Loop Safety:**
   - Preserve `--memory=2Gi --cpu=1 --cpu-boost --timeout=300 --min-instances=0` (and add `--concurrency=10 --max-instances=3`) in `REGION=us-east4` (colocated with Qdrant Cloud).
   - Run blocking `QdrantClient`, `FastEmbed`, and `google-cloud-storage` SDK calls inside `asyncio.to_thread(...)` or sync `def` handlers so single-worker Uvicorn does not stall concurrent `/mcp` or `/health` requests; bound Gemini enrichment concurrency with `asyncio.Semaphore(5)`.
3. **IAM Least Privilege:**
   - Runtime Cloud Run service account receives:
     - `roles/aiplatform.user` (default Vertex AI Gemini access via ADC for `src/enrich.py` and `synthesize_answer`)
     - `roles/storage.objectAdmin` scoped strictly to `gs://${GCS_BUCKET}`
     - `roles/secretmanager.secretAccessor` scoped to `qdrant-api-key` and `rag-api-key` (plus optional `gemini-api-key` only if using `GEMINI_API_KEY` override instead of Vertex AI).
4. **Configuration (`src/config.py`):**
   - Centralize env-var loading (`Settings` via `pydantic-settings` or dataclass): `rag_api_key`, `gcs_bucket` (optional in local dev), `qdrant_url` (standard Cloud Run env var, default `http://localhost:6333`), `qdrant_api_key`, `qdrant_collection` (default `linkedin_posts`), `google_genai_use_vertexai` (default `true`), `google_cloud_project`, `google_cloud_location` (default `global`), and optional `gemini_api_key` override (if set, disables Vertex AI routing in `get_genai_client()`).

---

## 6. Chrome Extension Updates (`linkedin-chrome-ext`)

1. **Manifest Updates (`manifest.json`):**
   - Add `"optional_host_permissions": ["https://*/*", "http://localhost/*"]` so the user-configured Cloud Run or local API URL can be authorized via `chrome.permissions.request` on save. No `background` service worker, `notifications`, `unlimitedStorage`, or GCS host permissions are needed.
2. **Popup Configuration & Direct Upload (`popup.html` / `popup.js`):**
   - Add an inline **Cloud Sync Settings** section (or collapsible panel) in the Export tab storing `apiBaseUrl` (e.g., `https://linkedin-rag-xyz.run.app`) and `ragApiKey` (`RAG_API_KEY`) in `chrome.storage.local`, plus a **Test Connection** button calling `GET ${apiBaseUrl}/v1/auth/check` with `Authorization: Bearer ${ragApiKey}`.
   - Add an **Upload to RAG** button next to **Download JSON** in `exportPanel`. On click:
     1. Read `exportedPosts` from `chrome.storage.local`.
     2. Split into chunks if serialized JSON exceeds 10 MiB (ensuring each `POST` stays well under the 15 MiB server limit).
     3. Send `POST ${apiBaseUrl}/v1/exports` with `Authorization: Bearer ${ragApiKey}` and `Content-Type: application/json`.
     4. Accumulate counts across chunks and render summary in `#statusMessage`: `Ingested: 42 new · 3 updated · 18 skipped (0 failed)`.

---

## 7. Self-Hostable Repository Packaging

1. **`scripts/bootstrap_gcp.sh`:**
   - Idempotent script parameterized by `PROJECT_ID` and `REGION` (default `us-east4`).
   - Enables `run.googleapis.com`, `storage.googleapis.com`, `secretmanager.googleapis.com`, `artifactregistry.googleapis.com`, and `aiplatform.googleapis.com`.
   - Creates `gs://${PROJECT_ID}-linkedin-rag` with Object Versioning and a 30-day Nearline lifecycle rule on `raw/`.
   - Creates the runtime service account (`linkedin-saved-rag@${PROJECT_ID}.iam.gserviceaccount.com`) and binds `roles/aiplatform.user`, bucket-scoped `roles/storage.objectAdmin`, and secret-scoped `roles/secretmanager.secretAccessor`.
   - Generates `RAG_API_KEY` (`openssl rand -hex 32`) into Secret Manager (`rag-api-key`), prompts for `QDRANT_API_KEY` (`qdrant-api-key`) and `CLOUD_QDRANT_URL`, and writes `.env.cloud`.
2. **`Makefile` & `.env.cloud.example`:**
   - Extend the existing `Makefile` `deploy` target (instead of adding a competing `scripts/deploy.sh`) to pass `GCS_BUCKET`, `--allow-unauthenticated`, `--concurrency=10`, `--max-instances=3`, `--memory=2Gi`, `--set-secrets="QDRANT_API_KEY=qdrant-api-key:latest,RAG_API_KEY=rag-api-key:latest"`, and Vertex AI env vars.
3. **`README.md`:**
   - Document architecture diagram, bootstrap + `make deploy` steps, and copy-ready MCP client JSON configs (`url` + `Authorization: Bearer <RAG_API_KEY>`) for Claude Code, Cursor, and Antigravity CLI.

---

## 8. Alternatives Considered

| Choice | Rejected Alternative | Reason Rejected |
| :--- | :--- | :--- |
| **Synchronous `POST /v1/exports`** | Browser -> GCS V4 Signed URL -> Eventarc -> `/internal/ingest` + polling | Exports are capped at <= 15 MiB (well under Cloud Run's 32 MiB limit). Signed URLs + Eventarc would require `iam.serviceAccountTokenCreator`, bucket CORS, two Cloud Run services (or in-app OIDC verification), and conditional-write manifest leases for no functional gain. |
| **Single Service + Bearer Middleware** | `--no-allow-unauthenticated` + IAM proxy (`gcloud run services proxy`) | Browser extensions and remote MCP clients cannot send GCP IAM OIDC tokens without a local proxy. Application-level constant-time `RAG_API_KEY` verification enables direct HTTPS access while keeping `/health` open. |
| **Reuse `src/mcp_server.py` (`MCPServer`)** | Separate `FastMCP` server with new tool signatures | Duplicating tool definitions introduces signature drift (`query`/`after_date` vs. `q`/`after_ts`) and separates `stdio` from `/mcp` behavior. |
| **Popup-Direct Extension Upload** | `background.js` service worker + `options.html` + `chrome.alarms` | Without async Eventarc polling, `popup.js` can post directly to `POST /v1/exports` using existing `chrome.storage.local` access and `optional_host_permissions`. |

---

## 9. Risks & Limits

- **Cloud Run 300s Request Timeout on Cold Large Exports:** If a first-time export contains thousands of `new` posts requiring Gemini enrichment, total duration could approach 300s. **Mitigation:** Bound enrichment concurrency to `Semaphore(5)`, fall back to raw text embedding on transient/timeout errors, and have the extension chunk large exports (e.g., <= 500 posts or <= 10 MiB per request).
- **Single Static `RAG_API_KEY` Compromise:** A leaked Bearer token grants full ingest and query access. **Mitigation:** Rotate via Secret Manager (`rag-api-key`) and Cloud Run revision update; all comparisons use `hmac.compare_digest`.
- **Legacy Qdrant Points Without `content_sha256`:** First re-export of pre-existing posts triggers `updated` classification and re-enrichment/re-embedding once. **Mitigation:** Explicitly documented in Section 3.2; subsequent exports skip unchanged posts.
- **Qdrant Cloud Free-Tier Limits:** Single-owner saved post collections typically stay under a few thousand vectors, well within 1 GB free-tier RAM; large multi-account scraping is out of scope.

---

## 10. Detailed Implementation Plan

### 10.1 Target Scope & File Boundary

| Repository | Action | Path | Purpose |
| :--- | :--- | :--- | :--- |
| `linkedin-saved-rag` | Modify | `pyproject.toml` | Add `google-cloud-storage`, `pydantic-settings`; add `httpx` to dev deps if needed |
| `linkedin-saved-rag` | Create | `src/config.py` | Typed `Settings` loading `RAG_API_KEY`, `GCS_BUCKET`, `QDRANT_*`, Vertex/`GEMINI_API_KEY` |
| `linkedin-saved-rag` | Create | `src/schemas/__init__.py`, `src/schemas/exports.py` | `RawSavedPost`, `FailedRowRecord`, `ManifestFailureSummary`, `IngestionManifest` |
| `linkedin-saved-rag` | Create | `src/storage.py` | GCS archival (`raw/`), `manifests/` read/write, and `failed/` quarantine helpers (no-op when `GCS_BUCKET` unset) |
| `linkedin-saved-rag` | Modify | `src/db.py` | Add `get_existing_point_metadata()` (fetching `content_sha256`, `ingested_at`) and `get_point_by_urn()` |
| `linkedin-saved-rag` | Modify | `src/enrich.py` | Support optional `GEMINI_API_KEY` override vs. default Vertex AI ADC |
| `linkedin-saved-rag` | Modify | `src/ingest.py` | Implement 3-way classification, intra-file longest-text dedup, `Semaphore(5)` enrichment with raw fallback, `content_sha256`, `ingested_at`/`updated_at`, and manifest return |
| `linkedin-saved-rag` | Modify | `src/mcp_server.py` | Add `get_saved_post` and optional `after_date` parsing on `search_saved_posts` |
| `linkedin-saved-rag` | Modify | `src/main.py` | Add constant-time `RAG_API_KEY` auth dependency/ASGI middleware, `GET /v1/auth/check`, `POST /v1/exports`, `GET /v1/exports/{export_id}`, mount `mcp.streamable_http_app()` + `mcp.session_manager.run()` in `lifespan` |
| `linkedin-saved-rag` | Modify | `Dockerfile` | Add `ENV HF_HUB_OFFLINE=1` to runtime stage (keep `/app/.cache/fastembed`) |
| `linkedin-saved-rag` | Create | `scripts/bootstrap_gcp.sh` | Idempotent GCP setup script (APIs, GCS bucket + lifecycle, SA + IAM, Secret Manager, `.env.cloud`) |
| `linkedin-saved-rag` | Modify | `Makefile`, `.env.cloud.example`, `README.md` | Add `GCS_BUCKET`, `RAG_API_KEY`, `--allow-unauthenticated`, `--concurrency=10`, `--max-instances=3`, and MCP client docs |
| `linkedin-saved-rag` | Create / Modify | `tests/test_exports.py`, `tests/test_auth.py`, `tests/test_mcp_server.py`, `tests/test_ingest.py` | Unit/API/MCP tests covering auth, 3-way ETL, quarantine, LLM fallback, and `/mcp` |
| `linkedin-chrome-ext` | Modify | `manifest.json`, `popup.html`, `popup.js`, `popup.css` | Add `optional_host_permissions`, Cloud Sync Settings UI, **Test Connection**, and **Upload to RAG** (chunked `POST /v1/exports`) |

### 10.2 Phasing & Checkpoints
1. **Phase 1 — Config, Schemas & Idempotent ETL Core:** Implement `src/config.py`, `src/schemas/exports.py`, `src/storage.py`, `src/db.py` metadata helpers, `src/enrich.py` override, and `src/ingest.py` 3-way pipeline. Checkpoint: `uv run pytest tests/test_ingest.py tests/test_enrich.py tests/test_exports.py`.
2. **Phase 2 — Auth Middleware, Export Routes & Remote MCP:** Wire `RAG_API_KEY` auth, `GET /v1/auth/check`, `POST /v1/exports`, `GET /v1/exports/{export_id}`, and mounted `MCPServer` (`/mcp`) in `src/main.py` and `src/mcp_server.py`. Checkpoint: `uv run pytest tests/test_api.py tests/test_auth.py tests/test_mcp_server.py`.
3. **Phase 3 — Container & GCP Packaging:** Update `Dockerfile` (`HF_HUB_OFFLINE=1`), `scripts/bootstrap_gcp.sh`, `Makefile`, `.env.cloud.example`, and `README.md`. Checkpoint: `docker build` + `--network=none` container offline check + `make lint`.
4. **Phase 4 — Chrome Extension:** Update `manifest.json`, `popup.html`, `popup.js`, `popup.css` in `linkedin-chrome-ext`. Checkpoint: manual test in Chrome against local/Cloud Run server (`Test Connection`, upload small batch, verify manifest summary).

### 10.3 Verification Plan
- **Unit & API Tests (`pytest`):**
  - `tests/test_auth.py`: Verify `GET /health` returns `200` without auth; `/v1/auth/check`, `POST /v1/exports`, `GET /v1/exports/{export_id}`, `/ingest`, `/search`, `/ask`, and `/mcp` return `401` on missing/wrong Bearer tokens and `200` on valid `RAG_API_KEY`.
  - `tests/test_ingest.py` / `tests/test_exports.py`:
    - `test_idempotent_classification`: Identical `post_urn` + identical content -> `skipped` (0 embed/LLM calls); identical `post_urn` + modified `post_text` -> `updated` (`ingested_at` preserved, `updated_at` bumped); intra-file duplicate URNs keep longest `post_text` (first-seen on tie); legacy point missing `content_sha256` -> `updated`.
    - `test_content_js_schema_compatibility`: Verify `author_profile_url`, `"author_name": null` -> `"Unknown Author"`, and image-only `post_text: ""` with `post_image_alt` pass `RawSavedPost`.
    - `test_quarantine_malformed_rows`: Verify invalid items populate `failed/{export_id}.json` and `IngestionManifest.failed_rows` (without `raw_payload`) and yield `status == "completed_with_errors"` without aborting valid rows.
    - `test_enrichment_graceful_fallback`: Mock Gemini raising `APIError`; verify `new` post still embeds raw text with `ai_tags=[]`, `ai_summary=""` and increments `new_count`.
  - `tests/test_mcp_server.py`: Verify `search_saved_posts` (including `after_date` parsing), `get_saved_post` (hit + `not_found`), and `ask_saved_posts` over mocked Qdrant/GenAI and Streamable HTTP `/mcp` mount.
- **Container Offline Check:**
  - Build image (`docker build -t linkedin-saved-rag .`) and run `docker run --rm --network=none -e QDRANT_URL=http://localhost:6333 -e RAG_API_KEY=test linkedin-saved-rag python -c "from src.db import get_dense_model, get_sparse_model; get_dense_model(); get_sparse_model()"` to verify FastEmbed loads from `/app/.cache/fastembed` with `HF_HUB_OFFLINE=1`.
- **End-to-End Staging Smoke Test:**
  - `POST /v1/exports` with a 50-post fixture -> verify `200 OK`, `new_count == 50`, `raw/` and `manifests/` objects in GCS; `POST /v1/exports` with the exact same fixture -> verify `new_count == 0`, `updated_count == 0`, `skipped_count == 50`, `failed_count == 0`.
