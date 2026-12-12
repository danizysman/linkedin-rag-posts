# LinkedIn Saved Posts RAG

Self-hostable hybrid search, annotation, analytics, and RAG service for LinkedIn saved posts exported from `linkedin-chrome-ext`.

By the end of this tutorial, you will bootstrap GCP resources, deploy the FastAPI service to Cloud Run, connect `linkedin-chrome-ext` to upload your saved posts, and attach a remote MCP client.

## Prerequisites

Prepare the following tools and accounts before starting:

- Google Cloud SDK (`gcloud`) authenticated against a billing-enabled GCP project.
- `openssl` and `make` installed on your workstation.
- A Qdrant Cloud cluster URL (`https://...qdrant.io:6333`) and Qdrant API key.
- Google Chrome with the `linkedin-chrome-ext` repository cloned locally.
- For local development or testing: `uv` and Docker.

## Step 1: Bootstrap GCP resources

Run [scripts/bootstrap_gcp.sh](scripts/bootstrap_gcp.sh) with your GCP project ID to enable required APIs, create the GCS archive bucket, configure IAM, store secrets, and generate `.env.cloud`.

```bash
./scripts/bootstrap_gcp.sh <PROJECT_ID>
```

Enter your `QDRANT_API_KEY` and `CLOUD_QDRANT_URL` when prompted.

Expected output at the end of the run:

```text
GCP bootstrap complete for <PROJECT_ID>.
Read RAG_API_KEY anytime with: gcloud secrets versions access latest --secret=rag-api-key --project=<PROJECT_ID>
```

Retrieve and copy your generated `RAG_API_KEY` for later steps:

```bash
gcloud secrets versions access latest --secret=rag-api-key --project=<PROJECT_ID>
```

## Step 2: Deploy to Cloud Run and verify health

Confirm that `.env.cloud` contains `PROJECT_ID`, `RUNTIME_SA`, `GCS_BUCKET`, and `CLOUD_QDRANT_URL`, then deploy with [Makefile](Makefile):

```bash
make deploy
```

Expected output includes the assigned service URL:

```text
Service [linkedin-saved-rag] revision [linkedin-saved-rag-00001-...] has been deployed and is serving 100 percent of traffic.
Service URL: https://<service-url>
```

Verify both the public health probe and Bearer-authenticated auth endpoint:

```bash
curl "https://<service-url>/health"
curl -H "Authorization: Bearer <RAG_API_KEY>" "https://<service-url>/v1/auth/check"
```

Expected responses:

```json
{"status":"ok"}
{"status":"ok"}
```

## Step 3: Connect the Chrome extension and upload posts

Configure `linkedin-chrome-ext` from its inline popup panel and upload your first batch of saved posts.

1. Open Chrome, go to `chrome://extensions`, turn on **Developer mode**, and click **Load unpacked** on your `linkedin-chrome-ext` folder.
2. Open [LinkedIn Saved Posts](https://www.linkedin.com/my-items/saved-posts/) and click the extension icon.
3. On the **Export** tab, the **Cloud Sync** panel opens automatically when unconfigured. Enter `https://<service-url>` in **API Base URL** and paste your token in **RAG API Key**. Use **Show** to confirm the token if needed.
4. Click **Save**, approve the host permission prompt when Chrome asks, and click **Test Connection**.
5. Click **Scrape Saved Posts** to collect your posts, then click **Upload to RAG**.

Expected results:

- **Test Connection** sets the badge to **Completed** and displays `Connected! API key verified.`.
- **Upload to RAG** finishes with **Completed** and displays an ingestion summary such as `+42 new · 0 updated · 0 skipped · 0 failed`.

## Step 4: Connect a remote MCP client

Point your MCP client at `https://<service-url>/mcp` with the `Authorization: Bearer <RAG_API_KEY>` header.

### Claude Code

```bash
claude mcp add --transport http linkedin-saved-rag "https://<service-url>/mcp" \
  --header "Authorization: Bearer <RAG_API_KEY>"
```

Expected confirmation: Claude Code registers `linkedin-saved-rag` and exposes all 6 MCP tools (`search_saved_posts`, `get_saved_post`, `ask_saved_posts`, `annotate_post`, `list_facets`, and `get_library_analytics`).

### Cursor

Add the server to `~/.cursor/mcp.json` or `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "linkedin-saved-rag": {
      "url": "https://<service-url>/mcp",
      "headers": {
        "Authorization": "Bearer <RAG_API_KEY>"
      }
    }
  }
}
```

Reload MCP servers in Cursor settings and confirm the `linkedin-saved-rag` indicator turns green with six available tools.

### Antigravity CLI

Add the server to `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "linkedin-saved-rag": {
      "serverUrl": "https://<service-url>/mcp",
      "headers": {
        "Authorization": "Bearer <RAG_API_KEY>"
      }
    }
  }
}
```

If your client version expects `url` instead of `serverUrl`, replace `serverUrl` with `url`.

### MCP tools reference

[src/mcp_server.py](src/mcp_server.py) exposes 6 tools over both remote Streamable HTTP (`/mcp`) and local `stdio`:

| Tool | Key parameters | Behavior |
| --- | --- | --- |
| `search_saved_posts` | `q`, `limit`, `author_name`, `ai_tags`, `user_tags`, `filter_mode`, `collections`, `is_read`, `is_starred`, `content_type`, `group_by_author`, `after_date`, `after_ts`, `before_ts`, `date_field`, `sort_by` | Hybrid dense + BM25 RRF search, or newest-first browse when `q` is omitted. Supports V2 annotation filters and one-post-per-author grouping (`group_by_author=True`). |
| `get_saved_post` | `post_urn` | Fetches the complete stored Qdrant payload for a single post URN, or `{"error": "not_found", ...}`. |
| `ask_saved_posts` | `query`, `top_k`, plus all `search_saved_posts` filter and grouping options | Retrieves `top_k` (`1` to `20`) matching posts and synthesizes a cited markdown answer with `gemini-3.8-flash`. |
| `annotate_post` | `post_urn`, `user_tags`, `add_tags`, `remove_tags`, `user_notes`, `collections`, `is_read`, `is_starred` | Updates user-owned annotations in-place in Qdrant (`set_payload`) and appends a CAS-guarded JSONL audit event to GCS `annotations/events.jsonl`. |
| `list_facets` | `field` (`tags`, `user_tags`, `collections`, `author_name_norm`, `content_type`), `limit`, `is_read`, `is_starred`, `collection`, `posted_after`, `posted_before` | Wraps Qdrant `facet()` to discover top tags, collections, authors, or content types before running filtered searches. |
| `get_library_analytics` | `metric` (`overview`, `saves_by_month`, `unread_backlog`, `top_authors`) | Executes a bounded, read-only DuckDB SQL rollup against the compacted `snapshots/posts.parquet` file (never exposes raw SQL). |

## V2 Upgrade & Analytics Snapshot Bootstrap

When upgrading an existing V1 deployment or initializing analytics for the first time:

1. **Create V2 Qdrant payload indexes (idempotent, zero re-embedding):** FastAPI runs `ensure_collection()` on startup, or you can initialize the 6 new V2 indexes (`user_tags`, `collections`, `is_read`, `is_starred`, `annotated_at`, `content_type`) directly against Qdrant Cloud:

   ```bash
   set -a && source .env.cloud && set +a
   QDRANT_URL="$CLOUD_QDRANT_URL" uv run --frozen --no-sync python -c \
     "from src.db import ensure_collection, get_qdrant_client; ensure_collection(get_qdrant_client())"
   ```

2. **Bootstrap `snapshots/posts.parquet` for DuckDB analytics:** `GET /v1/analytics` and `get_library_analytics` read `snapshots/posts.parquet` from GCS (`LocalExportStorage` locally) and return `404` / `snapshot_not_found` until compacted. `POST /v1/exports` automatically schedules a non-overlapping background compaction whenever `new_count + updated_count > 0`; Cloud Run deploys with `--max-instances=1`, `--min-instances=0`, and `--no-cpu-throttling` so a single container instance compacts safely without cross-instance GCS overwrite races and scales to zero when idle. Use `POST /v1/admin/compact-snapshot` for initial bootstrap, after annotation-only updates, or as a manual fallback:

   ```bash
   curl -fsS -X POST "https://<service-url>/v1/admin/compact-snapshot" \
     -H "Authorization: Bearer <RAG_API_KEY>"

   curl -fsS "https://<service-url>/v1/analytics" \
     -H "Authorization: Bearer <RAG_API_KEY>"
   ```

## Troubleshooting

<details>
<summary>Test Connection returns 401 or 403 Authentication failed</summary>

1. Verify that the token in **RAG API Key** matches Secret Manager without leading or trailing spaces:
   ```bash
   gcloud secrets versions access latest --secret=rag-api-key --project=<PROJECT_ID>
   ```
2. Click **Show** next to **RAG API Key** in the extension **Cloud Sync** panel to inspect the stored value.
3. If you updated the secret after deploying, deploy a new revision or restart the service so Cloud Run picks up `rag-api-key:latest`.

</details>

<details>
<summary>Chrome blocks the connection or fails with host permission denied</summary>

1. Confirm **API Base URL** starts with `https://` for Cloud Run or `http://localhost:<port>` for local testing, with no query string or trailing path parameters.
2. Click **Save** again and accept Chrome's permission prompt for that origin.
3. Check `chrome://extensions` under **LinkedIn Saved Posts Unsave Automator** > **Details** > **Site access** if you previously denied access.

</details>

<details>
<summary>Upload to RAG fails or times out on large exports</summary>

- The extension splits uploads into batches under 10 MiB automatically, while the server caps single requests at 15 MiB (`413` above 15 MiB).
- If Cloud Run cold starts take longer on the first request, wait a few seconds and click **Test Connection** before retrying **Upload to RAG**.
- Inspect Cloud Run logs for stack traces:
  ```bash
  gcloud run services logs read linkedin-saved-rag --project=<PROJECT_ID> --region=us-east4 --limit=50
  ```

</details>

<details>
<summary>GET /v1/analytics returns 404 or get_library_analytics returns snapshot_not_found</summary>

- No compacted Parquet snapshot exists yet at `snapshots/posts.parquet` in your GCS bucket (or local export directory).
- Run `POST /v1/admin/compact-snapshot` with `Authorization: Bearer <RAG_API_KEY>` to scroll Qdrant payloads and write `snapshots/posts.parquet`.

</details>

<details>
<summary>make deploy or make ingest-cloud rejects CLOUD_QDRANT_URL</summary>

- Both Makefile targets reject `localhost` and `127.0.0.1` in `.env.cloud` to prevent deploying a cloud service that points at a local database.
- Set `CLOUD_QDRANT_URL` in `.env.cloud` to your Qdrant Cloud HTTPS endpoint, such as `https://YOUR-CLUSTER.qdrant.io:6333`.

</details>

<details>
<summary>Local development server fails to connect to Qdrant or Gemini</summary>

1. Start local Qdrant and FastAPI together with `make local`.
2. Export `RAG_API_KEY`, `GOOGLE_GENAI_USE_VERTEXAI=true`, `GOOGLE_CLOUD_PROJECT`, and `QDRANT_URL=http://localhost:6333` in `.envrc`, or set `GEMINI_API_KEY` to call the Gemini API directly without Vertex AI ADC.

</details>

## Architecture

LinkedIn Saved Posts RAG uses a single operational store (**Qdrant Cloud**), immutable object & snapshot storage (**GCS**), and embedded **DuckDB** for in-process SQL analytics—requiring zero separate relational database servers.

```mermaid
flowchart LR
    Ext["Chrome Extension / REST Clients"] -->|"POST /v1/exports, PATCH /v1/posts/*, GET /v1/facets, /v1/analytics"| API["Cloud Run FastAPI"]
    API --> GCS["GCS (raw/, manifests/, failed/, annotations/events.jsonl, snapshots/posts.parquet)"]
    API --> Gemini["Gemini (Enrichment & RAG Synthesis)"]
    API --> Embed["FastEmbed (paraphrase-multilingual-MiniLM-L12-v2, Qdrant/bm25)"]
    Embed --> Qdrant["Qdrant (linkedin_posts: Dense+BM25 RRF, set_payload, facet, query_points_groups)"]
    Qdrant -->|"POST /v1/admin/compact-snapshot"| DuckDB["Embedded DuckDB (:memory: Parquet Analytics)"]
    GCS <-->|"snapshots/posts.parquet"| DuckDB
    Qdrant --> MCP["Streamable HTTP /mcp (6 Tools, Bearer Auth)"]
    DuckDB --> MCP
    MCP --> Clients["Claude Code, Cursor, Antigravity CLI"]
```

- **Single-store Qdrant retrieval, facets, and in-place annotations.** Qdrant (`linkedin_posts` collection) stores 384-dimension dense vectors (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `COSINE`) and BM25 sparse vectors (`Qdrant/bm25`, `Modifier.IDF`) fused with Reciprocal Rank Fusion (`Fusion.RRF`), alongside 14 indexed payload fields. User annotations (`user_tags`, `user_notes`, `collections`, `is_read`, `is_starred`, `annotated_at`) mutate in-place via `set_payload` with zero re-embedding, and are preserved automatically if re-ingestion detects updated `post_text`. Native `facet()` and `query_points_groups` power facet discovery and per-author deduplication.
- **AI enrichment and synthesis.** `gemini-3.5-flash-lite` generates up to five lowercase kebab-case `ai_tags` and a one to two sentence `ai_summary` for new or changed posts. `gemini-3.8-flash` synthesizes cited markdown answers with `post_url` links through Vertex AI or `GEMINI_API_KEY`.
- **Cloud archival, audit log, and idempotent ETL.** `POST /v1/exports` archives raw JSON exports to GCS (`raw/`), quarantines invalid rows (`failed/`), deduplicates intra-file `post_urn` values, classifies records as `new`, `updated`, or `skipped` via `content_sha256`, and writes `manifests/{export_id}.json`. `PATCH /v1/posts/{post_urn}` and MCP `annotate_post` append generation-matched CAS JSONL events to `annotations/events.jsonl`.
- **Embedded DuckDB analytics & Parquet compaction.** `POST /v1/exports` automatically schedules a locked background compaction whenever `new_count + updated_count > 0`, and `POST /v1/admin/compact-snapshot` provides synchronous on-demand compaction (with `--max-instances=1` in Cloud Run so compaction serializes within a single container instance). Compaction scrolls Qdrant payloads in batches (`with_vectors=False`), normalizes V1 and V2 fields into a single ZSTD-compressed `snapshots/posts.parquet` file, and uploads it atomically to GCS (or `LocalExportStorage` locally). `GET /v1/analytics` and MCP `get_library_analytics` read `snapshots/posts.parquet` in-process via `duckdb.connect(":memory:")` to compute bounded, read-only SQL rollups.

## HTTP API reference

`GET /health` is public for Cloud Run probes. Every other HTTP endpoint and `/mcp` requires `Authorization: Bearer <RAG_API_KEY>`, verified in [src/main.py](src/main.py) with `hmac.compare_digest`.

| Method and path | Auth | Behavior |
| --- | --- | --- |
| `GET /health` | Public | Returns `200 OK` with `{"status": "ok"}`. |
| `GET /v1/auth/check` | Bearer | Verifies `RAG_API_KEY` and returns `200 OK` with `{"status": "ok"}`. |
| `POST /v1/exports` | Bearer | Accepts a JSON array (`Content-Type: application/json`, max `15_728_640` bytes, max `5000` rows). Archives raw JSON to `raw/YYYY-MM-DD_{export_id}.json`, validates `RawSavedPost` rows, quarantines failures to `failed/{export_id}.json`, deduplicates `post_urn` values keeping the longest `post_text`, enriches `new` and `updated` deltas (`Semaphore(5)`), preserves existing V2 user annotations on updates, upserts batches of 50 to Qdrant, writes `manifests/{export_id}.json`, schedules background `snapshots/posts.parquet` compaction when `new_count + updated_count > 0`, and returns `200 OK` with `IngestionManifest`. |
| `GET /v1/exports/{export_id}` | Bearer | Validates `export_id` against `^exp_[a-z0-9]+$` and returns `200 OK` with `IngestionManifest` or `404 Not Found`. |
| `PATCH /v1/posts/{post_urn}` | Bearer | Mutates user-owned annotations (`user_tags`, `add_tags`, `remove_tags`, `user_notes` <= `10_000` chars, `collections` <= `50` items of `64` chars, `is_read`, `is_starred`) in-place in Qdrant and appends an audit event to `annotations/events.jsonl`. Returns `200 OK` with `PostAnnotationsResponse` or `404 Not Found`. |
| `GET /v1/facets` | Bearer | Returns `FacetsResponse` (`total_matching` and top counts across `tags`, `user_tags`, `collections`, `author_name_norm`, and `content_type`), accepting `limit` (`1` to `100`, default `25`), `is_read`, `is_starred`, `collection`, `posted_after`, and `posted_before`. |
| `POST /ingest` | Bearer | Legacy multipart `file` upload delegating to `ingest_records` and returning `{"ingested", "skipped", "failed"}`. |
| `GET /search` | Bearer | Hybrid RRF search (or newest-first browse when `q` is omitted) accepting `q`, `limit` (`1` to `50`, default `10`), `author_name`, repeatable `ai_tags`, `after_ts`, `before_ts`, `date_field` (`posted_ts`, `saved_ts`, `ingested_at`), `sort_by` (`relevance`, `posted_ts`, `saved_ts`, `ingested_at`), `user_tags`, `filter_mode` (`any` or `all`), `collections`, `is_read`, `is_starred`, `content_type`, and `group_by_author` (`bool`). Returns `{"results": [...]}`. |
| `POST /v1/search` | Bearer | JSON body variant of `/search` (`query` optional, `limit` `1` to `50`) supporting all V1 and V2 filters, `filter_mode`, `sort_by`, and `group_by_author`. |
| `POST /ask` | Bearer | Accepts JSON (`query` required, `top_k` `1` to `20`, default `5`, plus all search filters and `group_by_author`) and synthesizes a cited answer returning `{"answer", "sources"}`. |
| `POST /v1/ask` | Bearer | V2 alias for `POST /ask` supporting all extended V2 filters and `group_by_author`. |
| `POST /v1/admin/compact-snapshot` | Bearer | Scrolls Qdrant payloads in batches (`with_vectors=False`), writes a ZSTD-compressed Parquet file via DuckDB, uploads atomically to `snapshots/posts.parquet`, and returns `CompactSnapshotResponse` (`snapshot_uri`, `row_count`, `byte_size`, `compacted_at`, `duration_ms`). |
| `GET /v1/analytics` | Bearer | Queries `snapshots/posts.parquet` in-process via DuckDB and returns `LibraryAnalyticsResponse` (`annotation_coverage`, `saves_by_month`, `unread_backlog_by_tag`, `top_authors`), or `404 Not Found` if no snapshot exists. |
| `GET`, `POST`, `DELETE /mcp` | Bearer | Streamable HTTP MCP transport exposing `search_saved_posts`, `get_saved_post`, `ask_saved_posts`, `annotate_post`, `list_facets`, and `get_library_analytics`. |

## Environment configuration

[src/config.py](src/config.py) loads typed runtime configuration from environment variables:

- `RAG_API_KEY`: Bearer token required for all HTTP routes except `/health` and for `/mcp`.
- `GCS_BUCKET`: GCS bucket name for `raw/`, `manifests/`, `failed/`, `annotations/events.jsonl`, and `snapshots/posts.parquet`. When unset locally, `LocalExportStorage` writes artifacts under `linkedin-saved-rag-exports` in the system temporary directory.
- `QDRANT_URL`: Qdrant endpoint URL, defaulting to `http://localhost:6333`.
- `QDRANT_API_KEY`: Qdrant API key. Omit when using unauthenticated local Docker Qdrant.
- `QDRANT_COLLECTION`: Target Qdrant collection, defaulting to `linkedin_posts`.
- `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT` or `GCP_PROJECT_ID`, `GCP_REGION` (`us-east4` default), and `GOOGLE_CLOUD_LOCATION`: Vertex AI ADC defaults (`location` defaults to `global`).
- `GEMINI_API_KEY`: Optional API key override. When set, [src/enrich.py](src/enrich.py) disables Vertex AI routing and calls the Gemini API directly.

## Makefile commands and local workflows

```bash
# Start local Docker Qdrant if present and run FastAPI on :8080
make local

# Ingest staged data/*.json exports into local Qdrant
make ingest-local

# Ingest staged data/*.json exports into Qdrant Cloud using .env.cloud
make ingest-cloud

# Build and deploy to Cloud Run using .env.cloud
make deploy

# Proxy Cloud Run to http://localhost:8080 via gcloud
make proxy

# Run ruff lint and format checks
make lint

# Run the pytest suite
make test
```

### Local MCP server over stdio

[src/mcp_server.py](src/mcp_server.py) exposes the same 6 tools over `stdio` (`uv run --frozen --no-sync python -m src.mcp_server`). To register it in `~/.gemini/config/mcp_config.json` with `.envrc` loaded by `direnv`:

```json
{
  "mcpServers": {
    "linkedin-saved-rag": {
      "command": "direnv",
      "args": [
        "exec",
        "/path/to/linkedin-saved-rag",
        "uv",
        "run",
        "--frozen",
        "--no-sync",
        "python",
        "-m",
        "src.mcp_server"
      ]
    }
  }
}
```
