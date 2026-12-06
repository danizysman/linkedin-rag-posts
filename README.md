# LinkedIn Saved Posts RAG

Self-hostable Hybrid Search and RAG service for LinkedIn saved posts exported from the `linkedin-chrome-ext` Chrome extension.

- **Vector storage.** Qdrant (`linkedin_posts` collection) stores 384-dimension dense vectors (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `COSINE`) and BM25 sparse vectors (`Qdrant/bm25`, `Modifier.IDF`) fused with Reciprocal Rank Fusion (`Fusion.RRF`).
- **AI enrichment and synthesis.** `gemini-3.5-flash-lite` generates up to five lowercase kebab-case `ai_tags` and a one to two sentence `ai_summary` for new or changed posts. `gemini-3.8-flash` synthesizes cited markdown answers with `post_url` links through Vertex AI or an optional `GEMINI_API_KEY`.
- **Cloud archival and idempotent ETL.** `POST /v1/exports` archives raw JSON exports to Google Cloud Storage (`raw/`), quarantines invalid rows (`failed/`), deduplicates intra-file `post_urn` values, classifies records as `new`, `updated`, or `skipped` via `content_sha256`, and writes `manifests/{export_id}.json`.
- **Interfaces.** FastAPI exposes Bearer-authenticated REST routes, a remote Streamable HTTP MCP endpoint at `/mcp`, a local `stdio` MCP server in [src/mcp_server.py](src/mcp_server.py), a batch CLI in [src/ingest.py](src/ingest.py), and a macOS `launchd` directory watcher in [scripts/watch_data.py](scripts/watch_data.py).

## Architecture

Exports from the Chrome extension flow through FastAPI on Cloud Run into GCS, Gemini, FastEmbed, and Qdrant. Remote MCP clients query Qdrant and Gemini through `/mcp`.

```mermaid
flowchart LR
    Ext["Chrome Extension"] -->|"POST /v1/exports (Authorization: Bearer RAG_API_KEY)"| API["Cloud Run FastAPI"]
    API --> GCS["GCS (raw/, manifests/, failed/)"]
    API --> Gemini["Gemini (Vertex AI or GEMINI_API_KEY)"]
    API --> Embed["FastEmbed (paraphrase-multilingual-MiniLM-L12-v2, Qdrant/bm25)"]
    Gemini --> Embed
    Embed --> Qdrant["Qdrant (linkedin_posts, Dense and BM25 RRF)"]
    Qdrant --> MCP["Streamable HTTP /mcp (Bearer RAG_API_KEY)"]
    MCP --> Clients["Claude Code, Cursor, Antigravity CLI"]
```

## Self-hosting quickstart

1. **Bootstrap GCP resources.**

   Ensure `gcloud` CLI, `openssl`, and your Qdrant Cloud cluster URL and API key are ready. Run [scripts/bootstrap_gcp.sh](scripts/bootstrap_gcp.sh) with your GCP project ID:

   ```bash
   ./scripts/bootstrap_gcp.sh <PROJECT_ID>
   ```

   The script enables `run.googleapis.com`, `storage.googleapis.com`, `secretmanager.googleapis.com`, `artifactregistry.googleapis.com`, and `aiplatform.googleapis.com`. It creates `gs://<PROJECT_ID>-linkedin-rag` in `us-east4` with Object Versioning and a 30-day `NEARLINE` lifecycle rule on `raw/`. It creates the `linkedin-saved-rag@<PROJECT_ID>.iam.gserviceaccount.com` service account with `roles/aiplatform.user`, bucket-scoped `roles/storage.objectAdmin`, and secret-scoped `roles/secretmanager.secretAccessor`. It then creates `rag-api-key` and `qdrant-api-key` in Secret Manager and writes `.env.cloud`.

   Read the generated `RAG_API_KEY` whenever you configure the extension or an MCP client:

   ```bash
   gcloud secrets versions access latest --secret=rag-api-key --project=<PROJECT_ID>
   ```

2. **Deploy to Cloud Run.**

   Confirm that `.env.cloud` defines `PROJECT_ID`, `RUNTIME_SA`, `CLOUD_QDRANT_URL`, and optionally `GCS_BUCKET` as shown in [.env.cloud.example](.env.cloud.example). Build and deploy the service:

   ```bash
   make deploy
   ```

   The `deploy` target in [Makefile](Makefile) deploys to `us-east4` with `--memory=2Gi`, `--cpu=1`, `--cpu-boost`, `--timeout=300`, `--min-instances=0`, `--max-instances=3`, `--concurrency=10`, and `--allow-unauthenticated`. Application middleware protects all routes except `/health` with `RAG_API_KEY`. The image built by [Dockerfile](Dockerfile) caches both FastEmbed models in `/app/.cache/fastembed` and sets `HF_HUB_OFFLINE=1` so runtime makes zero Hugging Face Hub network calls.

   Verify the deployed URL printed by `make deploy`:

   ```bash
   curl "https://<service-url>/health"
   curl -H "Authorization: Bearer <RAG_API_KEY>" "https://<service-url>/v1/auth/check"
   ```

3. **Configure `linkedin-chrome-ext`.**

   Open `chrome://extensions` in Chrome, enable **Developer mode**, and click **Load unpacked** on your `linkedin-chrome-ext` directory. Open **Cloud Sync Settings** in the extension popup or **Options**, enter your Cloud Run service URL and `RAG_API_KEY`, and click **Test Connection**. After the check succeeds, scrape your LinkedIn Saved Posts page and click **Upload to RAG** to send exports to `POST /v1/exports`.

4. **Connect remote Streamable HTTP MCP clients.**

   Add `https://<service-url>/mcp` with `Authorization: Bearer <RAG_API_KEY>` using the client configurations in [Connect remote MCP clients](#connect-remote-mcp-clients). You can also copy [SKILL.md](SKILL.md) into your client's skills directory so agents use the documented tool selection and citation workflow.

## Connect remote MCP clients

Replace `<service-url>` with your Cloud Run hostname and `<RAG_API_KEY>` with the secret value from Step 1.

### Claude Code

Register the remote Streamable HTTP server with the Claude CLI:

```bash
claude mcp add --transport http linkedin-saved-rag "https://<service-url>/mcp" \
  --header "Authorization: Bearer <RAG_API_KEY>"
```

Or add the server to `.mcp.json` in your repository root:

```json
{
  "mcpServers": {
    "linkedin-saved-rag": {
      "type": "http",
      "url": "https://<service-url>/mcp",
      "headers": {
        "Authorization": "Bearer <RAG_API_KEY>"
      }
    }
  }
}
```

### Cursor

Add the server to `~/.cursor/mcp.json` for all workspaces or `.cursor/mcp.json` for a single workspace:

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

If you export `RAG_API_KEY` in your shell before launching Cursor, you can set the header value to `"Bearer ${env:RAG_API_KEY}"`.

### Antigravity CLI

Add the remote Streamable HTTP server to `~/.gemini/config/mcp_config.json` using `serverUrl` and `headers`:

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

If your Antigravity client version expects `url` instead of `serverUrl` for Streamable HTTP, use `"url": "https://<service-url>/mcp"`. To run the local `stdio` server instead of connecting to Cloud Run, use the `direnv exec` block in [Local MCP server over stdio](#local-mcp-server-over-stdio).

## HTTP API and authentication

`GET /health` is unauthenticated for Cloud Run startup and liveness probes. Every other HTTP endpoint and `/mcp` requires `Authorization: Bearer <RAG_API_KEY>`. [src/main.py](src/main.py) checks the header with `hmac.compare_digest` and returns `401 Unauthorized` with `WWW-Authenticate: Bearer` when `RAG_API_KEY` is unset or does not match.

For local interactive OpenAPI testing at `http://localhost:8080/docs`, run `make local` with `RAG_API_KEY` exported or run `make proxy` against Cloud Run.

### Endpoints

| Method and path | Auth | Behavior |
| --- | --- | --- |
| `GET /health` | Public | Returns `200 OK` with `{"status": "ok"}`. |
| `GET /v1/auth/check` | Bearer | Verifies `RAG_API_KEY` and returns `200 OK` with `{"status": "ok"}`. |
| `POST /v1/exports` | Bearer | Accepts a JSON array (`Content-Type: application/json`, max `15_728_640` bytes). Archives raw JSON to `raw/YYYY-MM-DD_{export_id}.json`, validates `RawSavedPost` rows, and quarantines failures to `failed/{export_id}.json`. Deduplicates `post_urn` values keeping the longest `post_text`, enriches `new` and `updated` deltas (`Semaphore(5)`) with raw fallback on Gemini errors, upserts batches of 50 to Qdrant, writes `manifests/{export_id}.json`, and returns `200 OK` with `IngestionManifest`. Returns `415` for non-JSON content types, `413` above 15 MiB, and `400` for invalid JSON or non-array bodies. |
| `GET /v1/exports/{export_id}` | Bearer | Validates `export_id` against `^exp_[a-z0-9]+$` (`400` if invalid) and returns `200 OK` with `IngestionManifest` or `404 Not Found`. |
| `POST /ingest` | Bearer | Legacy multipart `file` upload delegating to `ingest_records` and returning `{"ingested", "skipped", "failed"}`. |
| `GET /search` | Bearer | Hybrid RRF search accepting `q` (required), `limit` (`1` to `50`, default `10`), `author_name`, repeatable `ai_tags`, `after_ts`, `before_ts`, and `date_field` (`posted_ts` default or `saved_ts`). Returns `{"results": [...]}`. |
| `POST /ask` | Bearer | Accepts JSON `{"query", "top_k", "author_name", "ai_tags"}` (`top_k` from `1` to `20`, default `5`) and returns `{"answer", "sources"}` synthesized by `gemini-3.8-flash`. |
| `GET`, `POST`, `DELETE /mcp` | Bearer | Streamable HTTP MCP transport exposing `search_saved_posts`, `get_saved_post`, and `ask_saved_posts`. |

### Example requests

```bash
curl -H "Authorization: Bearer $RAG_API_KEY" \
  "https://<service-url>/search?q=vibe+coding&limit=5"

curl -H "Authorization: Bearer $RAG_API_KEY" \
  "https://<service-url>/search?q=agents&after_ts=1735689600&date_field=posted_ts"

curl -X POST "https://<service-url>/ask" \
  -H "Authorization: Bearer $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "What predicts vibe coding proficiency?", "top_k": 5}'
```

## Environment configuration

[src/config.py](src/config.py) loads typed runtime configuration from environment variables:

- `RAG_API_KEY`: Bearer token required for all HTTP routes except `/health` and for `/mcp`. Export this in `.envrc` when testing protected endpoints locally with `make local`.
- `GCS_BUCKET`: GCS bucket name for `raw/`, `manifests/`, and `failed/`. When unset locally, `LocalExportStorage` writes artifacts under the system temporary directory in `linkedin-saved-rag-exports`.
- `QDRANT_URL`: Qdrant endpoint URL, defaulting to `http://localhost:6333`.
- `QDRANT_API_KEY`: Qdrant API key. Omit when using unauthenticated local Docker Qdrant.
- `QDRANT_COLLECTION`: Target Qdrant collection, defaulting to `linkedin_posts`.
- `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT` or `GCP_PROJECT_ID`, and `GOOGLE_CLOUD_LOCATION`: Vertex AI ADC defaults (`location` defaults to `global`).
- `GEMINI_API_KEY`: Optional API key override. When set, [src/enrich.py](src/enrich.py) disables Vertex AI routing and calls the Gemini API directly.

For local `direnv` environments, put development variables in `.envrc`:

```bash
layout uv
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=<your-gcp-project-id>
export GOOGLE_CLOUD_LOCATION=global
export QDRANT_URL=http://localhost:6333
export RAG_API_KEY=<local-dev-token>
```

For Cloud Run deployment and cloud ingestion, [.env.cloud.example](.env.cloud.example) documents `.env.cloud`, which `scripts/bootstrap_gcp.sh` creates automatically.

## Makefile commands and CLI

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

### CLI ingestion options

```bash
# Check deduplication counts without calling Gemini or writing to Qdrant
uv run python -m src.ingest data/ --dry-run

# Ingest one file with custom limit, worker count, and upsert batch size
uv run python -m src.ingest data/linkedin-saved-posts-2026-11-26.json --limit 10 --workers 6 --batch-size 50
```

## Local MCP server over stdio

[src/mcp_server.py](src/mcp_server.py) exposes the same `search_saved_posts`, `get_saved_post`, and `ask_saved_posts` tools over `stdio`:

```bash
uv run python -m src.mcp_server
```

To register the local `stdio` server in `~/.gemini/config/mcp_config.json` with `.envrc` variables loaded by `direnv`:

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
        "--no-sync",
        "python",
        "-m",
        "src.mcp_server"
      ]
    }
  }
}
```

## Automated data watcher on macOS

[scripts/watch_data.py](scripts/watch_data.py) polls `data/` for new or modified `.json` files. It ignores dotfiles and partial downloads ending in `.crdownload`, `.part`, `.tmp`, `.download`, or `.swp`. After changes stop for `--debounce` seconds (default `2.0`), it runs `uv run --no-sync python -m src.ingest` under a non-blocking `flock` lockfile at `/tmp/linkedin-saved-rag-ingest.lock`.

To run the watcher at login on macOS, replace `/path/to/linkedin-saved-rag` in [scripts/com.linkedin-saved-rag.watcher.plist](scripts/com.linkedin-saved-rag.watcher.plist) and load the `launchd` plist:

```bash
cp scripts/com.linkedin-saved-rag.watcher.plist ~/Library/LaunchAgents/
launchctl load -w ~/Library/LaunchAgents/com.linkedin-saved-rag.watcher.plist
```

Logs go to `/tmp/linkedin-saved-rag-watcher.out.log` and `/tmp/linkedin-saved-rag-watcher.err.log`.
