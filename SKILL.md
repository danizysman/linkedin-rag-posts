---
name: linkedin-saved-rag
description: "Query and cite saved LinkedIn posts via the linkedin-saved-rag MCP server. Trigger for searching saved posts by topic, author, tag, or date, fetching a full post by post_urn, or synthesizing answers across saved posts."
---

# LinkedIn Saved Posts RAG

Use the `linkedin-saved-rag` MCP server tools to search saved LinkedIn posts, look up complete post payloads by URN, and synthesize cited answers across posts.

## Choose a tool

| Goal | Tool | Notes |
| --- | --- | --- |
| Find specific posts or filter by author, tags, or date | `search_saved_posts` | Supports `author_name`, `ai_tags`, `after_date`, `after_ts`, and `before_ts`. |
| Read complete metadata for a known `post_urn` | `get_saved_post` | Adds `author_profile_url`, `author_headline`, `post_image_alt`, `has_video`, and timestamps or hashes omitted from search hits. |
| Synthesize an answer across multiple posts | `ask_saved_posts` | Runs hybrid retrieval and `gemini-3.8-flash` synthesis, returning `answer` and `sources`. Does not support date filters. |

## Tool contracts

### `search_saved_posts`

Signature:

```python
search_saved_posts(
    q: str,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    after_date: str | None = None,
    date_field: Literal["posted_ts", "saved_ts"] = "posted_ts",
) -> list[dict[str, Any]]
```

- Runs hybrid dense (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) and BM25 sparse (`Qdrant/bm25`) search fused with Reciprocal Rank Fusion.
- `q`: Search query text.
- `limit`: Maximum results to return (default `10`).
- `author_name`: Exact, case-sensitive keyword match against stored `author_name`.
- `ai_tags`: List of lowercase kebab-case topic tags. Inputs are trimmed and lowercased, and posts matching any listed tag pass the filter.
- `after_date`: Date string in `YYYY-MM-DD` format. Parsed as UTC start-of-day Unix epoch seconds when `after_ts` is `None`. Invalid formats raise a tool error.
- `after_ts` and `before_ts`: Inclusive Unix epoch seconds range bounds (`gte` and `lte`). When `after_ts` is passed, it overrides `after_date`.
- `date_field`: `"posted_ts"` (default) or `"saved_ts"`. Posts scraped with relative LinkedIn date strings such as `"3mo"` have a `null` `posted_ts` and do not match `posted_ts` range filters. Use `date_field="saved_ts"` to filter by when the post was saved.
- Returns `list[dict]` where each item contains `score`, `post_urn`, `post_url`, `author_name`, `post_text`, `ai_tags`, `ai_summary`, `has_image`, `is_company_post`, `posted_ts`, and `saved_ts`.

### `get_saved_post`

Signature:

```python
get_saved_post(post_urn: str) -> dict[str, Any]
```

- Strips surrounding whitespace from `post_urn` and retrieves the stored Qdrant point payload directly.
- Returns the full stored payload: `post_urn`, `post_url`, `author_name`, `author_profile_url`, `author_headline`, `post_text`, `ai_tags`, `ai_summary`, `has_image`, `has_video`, `is_company_post`, `post_image_alt`, `posted_time`, `posted_date`, `posted_ts`, `saved_ts`, and `connection_degree`, plus `content_sha256`, `ingested_at`, and `updated_at` for records ingested through `/v1/exports`.
- Returns `{"error": "not_found", "post_urn": "<canonical_urn>"}` when `post_urn` is blank or absent from Qdrant.

### `ask_saved_posts`

Signature:

```python
ask_saved_posts(
    query: str,
    top_k: int = 5,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
) -> dict[str, Any]
```

- Retrieves `top_k` posts (default `5`) via hybrid search with optional `author_name` and `ai_tags` filters, then synthesizes a markdown answer with `gemini-3.8-flash` using up to 4,000 characters of `post_text` per post.
- Returns `{"answer": str, "sources": list[dict[str, Any]]}` where each item in `sources` has the same fields returned by `search_saved_posts`.

## Query workflows

1. **Targeted search and full inspection.**
   1. Call `search_saved_posts` with a focused query `q` and any known `ai_tags` or date bounds.
   2. Review `ai_summary`, `post_text`, and `score` across hits.
   3. Call `get_saved_post(post_urn)` for any hit when you need `post_image_alt`, `author_profile_url`, `author_headline`, `posted_date`, or ingestion timestamps.

2. **Recovery from empty filtered results.**
   1. When `author_name` yields no hits, repeat `search_saved_posts` without `author_name` because Qdrant keyword filters require an exact string match.
   2. When a `posted_ts` date filter misses recent saves, repeat with `date_field="saved_ts"` or drop the date bound to include posts with relative LinkedIn date strings.
   3. When `ai_tags` yields no hits, retry with text query `q` alone so dense and BM25 matching covers posts whose enrichment fell back to empty `ai_tags`.

3. **Cross-post synthesis.**
   1. Call `ask_saved_posts(query, top_k=5)` for open-ended questions without date constraints. Raise `top_k` for broad topic summaries.
   2. Verify every claim in `answer` against the returned `sources` array, calling `get_saved_post(post_urn)` when any source needs complete payload inspection.
   3. When the request requires a date filter, call `search_saved_posts` with `after_date`, `after_ts`, or `before_ts`, inspect relevant hits with `get_saved_post` if needed, and write your synthesis directly from those results.

## Citation and grounding rules

- **Cite `post_urn` and `post_url`.** Include both `post_urn` and a clickable `post_url` link, such as `[Author Name](post_url)` (`post_urn`), for every claim or post referenced in your response. If `post_url` is `null`, cite `post_urn` and state that `post_url` is unavailable.
- **Ground every statement in tool results.** Report only authors, URNs, URLs, tags, dates, and post content returned by `search_saved_posts`, `get_saved_post`, or `ask_saved_posts` in the current session.
- **Never invent saved posts.** When a search returns `[]`, `ask_saved_posts` returns empty `sources`, or `get_saved_post` returns `{"error": "not_found", ...}`, state explicitly that no matching saved post exists in the index.
