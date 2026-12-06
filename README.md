# LinkedIn Saved Posts RAG

Self-hostable hybrid search and RAG service for LinkedIn saved posts exported from `linkedin-chrome-ext`.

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

Expected confirmation: Claude Code registers `linkedin-saved-rag` and exposes `search_saved_posts`, `get_saved_post`, and `ask_saved_posts`.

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

Reload MCP servers in Cursor settings and confirm the `linkedin-saved-rag` indicator turns green with three available tools.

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

- **Vector storage.** Qdrant (`linkedin_posts` collection) stores 384-dimension dense vectors (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `COSINE`) and BM25 sparse vectors (`Qdrant/bm25`, `Modifier.IDF`) fused with Reciprocal Rank Fusion (`Fusion.RRF`).
- **AI enrichment and synthesis.** `gemini-3.5-flash-lite` generates up to five lowercase kebab-case `ai_tags` and a one to two sentence `ai_summary` for new or changed posts. `gemini-3.8-flash` synthesizes cited markdown answers with `post_url` links through Vertex AI or `GEMINI_API_KEY`.
- **Cloud archival and idempotent ETL.** `POST /v1/exports` archives raw JSON exports to GCS (`raw/`), quarantines invalid rows (`failed/`), deduplicates intra-file `post_urn` values, classifies records as `new`, `updated`, or `skipped` via `content_sha256`, and writes `manifests/{export_id}.json`.

## HTTP API reference

`GET /health` is public for Cloud Run probes. Every other HTTP endpoint and `/mcp` requires `Authorization: Bearer <RAG_API_KEY>`, verified in [src/main.py](src/main.py) with `hmac.compare_digest`.

| Method and path | Auth | Behavior |
| --- | --- | --- |
| `GET /health` | Public | Returns `200 OK` with `{"status": "ok"}`. |
| `GET /v1/auth/check` | Bearer | Verifies `RAG_API_KEY` and returns `200 OK` with `{"status": "ok"}`. |
| `POST /v1/exports` | Bearer | Accepts a JSON array (`Content-Type: application/json`, max `15_728_640` bytes). Archives raw JSON to `raw/YYYY-MM-DD_{export_id}.json`, validates `RawSavedPost` rows, quarantines failures to `failed/{export_id}.json`, deduplicates `post_urn` values keeping the longest `post_text`, enriches `new` and `updated` deltas (`Semaphore(5)`), upserts batches of 50 to Qdrant, writes `manifests/{export_id}.json`, and returns `200 OK` with `IngestionManifest`. |
| `GET /v1/exports/{export_id}` | Bearer | Validates `export_id` against `^exp_[a-z0-9]+$` and returns `200 OK` with `IngestionManifest` or `404 Not Found`. |
| `POST /ingest` | Bearer | Legacy multipart `file` upload delegating to `ingest_records` and returning `{"ingested", "skipped", "failed"}`. |
| `GET /search` | Bearer | Hybrid RRF search accepting `q` (required), `limit` (`1` to `50`, default `10`), `author_name`, repeatable `ai_tags`, `after_ts`, `before_ts`, and `date_field` (`posted_ts` default or `saved_ts`). Returns `{"results": [...]}`. |
| `POST /ask` | Bearer | Accepts JSON `{"query", "top_k", "author_name", "ai_tags"}` (`top_k` from `1` to `20`, default `5`) and returns `{"answer", "sources"}`. |
| `GET`, `POST`, `DELETE /mcp` | Bearer | Streamable HTTP MCP transport exposing `search_saved_posts`, `get_saved_post`, and `ask_saved_posts`. |

## Environment configuration

[src/config.py](src/config.py) loads typed runtime configuration from environment variables:

- `RAG_API_KEY`: Bearer token required for all HTTP routes except `/health` and for `/mcp`.
- `GCS_BUCKET`: GCS bucket name for `raw/`, `manifests/`, and `failed/`. When unset locally, `LocalExportStorage` writes artifacts under `linkedin-saved-rag-exports` in the system temporary directory.
- `QDRANT_URL`: Qdrant endpoint URL, defaulting to `http://localhost:6333`.
- `QDRANT_API_KEY`: Qdrant API key. Omit when using unauthenticated local Docker Qdrant.
- `QDRANT_COLLECTION`: Target Qdrant collection, defaulting to `linkedin_posts`.
- `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT` or `GCP_PROJECT_ID`, and `GOOGLE_CLOUD_LOCATION`: Vertex AI ADC defaults (`location` defaults to `global`).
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

[src/mcp_server.py](src/mcp_server.py) exposes the same three tools over `stdio` (`uv run python -m src.mcp_server`). To register it in `~/.gemini/config/mcp_config.json` with `.envrc` loaded by `direnv`:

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

### Automated data watcher on macOS

[scripts/watch_data.py](scripts/watch_data.py) polls `data/` for new or modified `.json` files, ignores dotfiles and partial downloads (`.crdownload`, `.part`, `.tmp`, `.download`, `.swp`), and runs `uv run --no-sync python -m src.ingest` after `--debounce` seconds (default `2.0`). To enable it at login on macOS, replace `/path/to/linkedin-saved-rag` in [scripts/com.linkedin-saved-rag.watcher.plist](scripts/com.linkedin-saved-rag.watcher.plist) and load it:

```bash
cp scripts/com.linkedin-saved-rag.watcher.plist ~/Library/LaunchAgents/
launchctl load -w ~/Library/LaunchAgents/com.linkedin-saved-rag.watcher.plist
```

Logs go to `/tmp/linkedin-saved-rag-watcher.out.log` and `/tmp/linkedin-saved-rag-watcher.err.log`.
