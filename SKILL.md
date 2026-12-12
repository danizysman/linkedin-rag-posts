---
name: linkedin-saved-rag
description: "Query, annotate, facet, and analyze saved LinkedIn posts via the linkedin-saved-rag MCP server. Trigger for searching saved posts, updating user tags/notes/read/star status, discovering facets, fetching a post by post_urn, synthesizing cited answers, or viewing library analytics."
---

# LinkedIn Saved Posts RAG

Use the `linkedin-saved-rag` MCP server tools to search saved LinkedIn posts, inspect full post payloads, update personal annotations, discover facets, synthesize cited answers, and inspect library analytics.

## Choose a tool

| Goal | Tool | Notes |
| --- | --- | --- |
| Find posts or filter by author, tags, collections, or read/star state | `search_saved_posts` | Supports `ai_tags`, `user_tags`, `filter_mode`, `collections`, `is_read`, `is_starred`, `content_type`, `group_by_author`, `after_date`, `after_ts`, `before_ts`, and `sort_by`. `q` is optional. |
| Find the latest post(s) by an author | `search_saved_posts` | Omit `q`; pass `author_name` and `limit=1`. Results are newest-first by `posted_ts`. |
| Read complete metadata for a known `post_urn` | `get_saved_post` | Adds `author_profile_url`, `author_headline`, `post_image_alt`, `has_video`, and timestamps or hashes omitted from search hits. |
| Synthesize an answer across multiple posts | `ask_saved_posts` | Runs hybrid retrieval and `gemini-3.8-flash` synthesis, returning `answer` and `sources`. Supports all V2 filters and `group_by_author`. |
| Update personal tags, notes, collections, or read/star flags | `annotate_post` | Updates user-owned fields in-place in Qdrant (`set_payload`) and logs an audit event to GCS `annotations/events.jsonl`. |
| Discover top tags, collections, authors, or content types | `list_facets` | Calls Qdrant `facet()` for `tags`, `user_tags`, `collections`, `author_name_norm`, or `content_type`, optionally scoped by `is_read`, `is_starred`, `collection`, and date bounds. |
| Inspect library volume, unread backlog, or top authors | `get_library_analytics` | Runs a bounded, read-only DuckDB query (`overview`, `saves_by_month`, `unread_backlog`, `top_authors`) over `snapshots/posts.parquet`. |

## Tool contracts

### `search_saved_posts`

Signature:

```python
search_saved_posts(
    q: str | None = None,
    limit: int = 10,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    after_date: str | None = None,
    date_field: Literal["posted_ts", "saved_ts", "ingested_at"] = "posted_ts",
    sort_by: Literal["relevance", "posted_ts", "saved_ts", "ingested_at"] = "relevance",
    user_tags: list[str] | None = None,
    filter_mode: Literal["any", "all"] = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
) -> list[dict[str, Any]]
```

- With `q`, runs hybrid dense (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) and BM25 sparse (`Qdrant/bm25`) search fused with Reciprocal Rank Fusion. The indexed text includes `Author: <author_name>`, so naming a person in `q` also retrieves their posts.
- Without `q` (omitted or blank), lists posts matching the filters newest-first by `sort_by` (`posted_ts` when `sort_by="relevance"`). Posts with a null sort field come last. Use this for "latest post by X", "unread posts", or "all starred posts".
- `limit`: Maximum results to return (`1` to `50`, default `10`).
- `author_name`: Loose match against the stored author. Ignores case, accents, emojis, and punctuation, and matches when every word you pass appears in the stored name. `"patti ordonez"` matches `"Patti Ordóñez"`, and `"Carmen Gerea"` matches `"Carmen Gerea 🇨🇱 🇷🇴 🇨🇦"`.
- `ai_tags`: List of lowercase kebab-case AI topic tags (match any).
- `user_tags` & `filter_mode`: Filter by personal tags; `"any"` (default) matches any listed tag, while `"all"` requires every listed tag.
- `collections`, `is_read`, `is_starred`, `content_type`: Filter by reading list folder, read/starred status, or post format (`"post"`, `"article"`, `"video"`, `"document"`, `"repost"`).
- `group_by_author`: When `True`, caps results to at most one post per author (`query_points_groups`).
- `after_date`: Date string in `YYYY-MM-DD` format. Parsed as UTC start-of-day Unix epoch seconds when `after_ts` is `None`. Invalid formats raise a tool error.
- `after_ts` and `before_ts`: Inclusive Unix epoch seconds range bounds (`gte` and `lte`). When `after_ts` is passed, it overrides `after_date`.
- `date_field`: `"posted_ts"` (default, decoded from `urn:li:activity|share|ugcPost` when scraped date is missing), `"saved_ts"`, or `"ingested_at"`.
- `sort_by`: `"relevance"` (default) or a timestamp field. With `q` and a timestamp field, the top hybrid matches are re-sorted newest-first.
- Returns `list[dict]` where each item contains `score`, `post_urn`, `post_url`, `author_name`, `post_text`, `ai_tags`, `ai_summary`, `has_image`, `is_company_post`, `content_type`, `user_tags`, `user_notes`, `collections`, `is_read`, `is_starred`, `posted_ts`, `saved_ts`, and `ingested_at`. `score` is `0.0` for results listed without `q`.

### `get_saved_post`

Signature:

```python
get_saved_post(post_urn: str) -> dict[str, Any]
```

- Strips surrounding whitespace from `post_urn` and retrieves the stored Qdrant point payload directly.
- Returns the full stored payload including V1 fields (`post_urn`, `post_url`, `author_name`, `author_profile_url`, `author_headline`, `post_text`, `ai_tags`, `ai_summary`, `has_image`, `has_video`, `is_company_post`, `post_image_alt`, `posted_time`, `posted_date`, `posted_ts`, `saved_ts`, `connection_degree`, `content_sha256`, `ingested_at`, `updated_at`) and V2 fields (`content_type`, `user_tags`, `user_notes`, `collections`, `is_read`, `is_starred`, `annotated_at`).
- Returns `{"error": "not_found", "post_urn": "<canonical_urn>"}` when `post_urn` is blank or absent from Qdrant.

### `ask_saved_posts`

Signature:

```python
ask_saved_posts(
    query: str,
    top_k: int = 5,
    author_name: str | None = None,
    ai_tags: list[str] | None = None,
    after_ts: int | None = None,
    before_ts: int | None = None,
    after_date: str | None = None,
    date_field: Literal["posted_ts", "saved_ts", "ingested_at"] = "posted_ts",
    sort_by: Literal["relevance", "posted_ts", "saved_ts", "ingested_at"] = "relevance",
    user_tags: list[str] | None = None,
    filter_mode: Literal["any", "all"] = "any",
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    content_type: str | None = None,
    group_by_author: bool = False,
) -> dict[str, Any]
```

- Retrieves `top_k` posts (`1` to `20`, default `5`) with the same filters, grouping, and sorting as `search_saved_posts`, then synthesizes a markdown answer with `gemini-3.8-flash` using up to 4,000 characters of `post_text` per post.
- Returns `{"answer": str, "sources": list[dict[str, Any]]}`.

### `annotate_post`

Signature:

```python
annotate_post(
    post_urn: str,
    user_tags: list[str] | None = None,
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    user_notes: str | None = None,
    collections: list[str] | None = None,
    is_read: bool | None = None,
    is_starred: bool | None = None,
) -> dict[str, Any]
```

- Omitted (`None`) parameters leave existing annotation values unchanged.
- `user_tags` and `collections` normalize to lowercase kebab-case (max `50` items, `64` chars each); `user_notes` is capped at `10_000` characters. `add_tags` and `remove_tags` apply incremental set arithmetic on `user_tags`.
- Returns merged `PostAnnotationsResponse` (`post_urn`, `user_tags`, `user_notes`, `collections`, `is_read`, `is_starred`, `annotated_at`), or `{"error": "not_found", "post_urn": "<canonical_urn>"}` if `post_urn` does not exist.

### `list_facets`

Signature:

```python
list_facets(
    field: Literal["tags", "user_tags", "collections", "author_name_norm", "content_type"],
    limit: int = 25,
    is_read: bool | None = None,
    is_starred: bool | None = None,
    collection: str | None = None,
    posted_after: int | None = None,
    posted_before: int | None = None,
) -> dict[str, Any]
```

- Returns `{"total_matching": int, "facets": {field: [{"value": str, "count": int}, ...]}}` (`limit` from `1` to `100`).

### `get_library_analytics`

Signature:

```python
get_library_analytics(
    metric: Literal["overview", "saves_by_month", "unread_backlog", "top_authors"] = "overview",
) -> dict[str, Any]
```

- Runs a bounded, read-only DuckDB query against the compacted `snapshots/posts.parquet` snapshot.
- Returns `{"error": "snapshot_not_found", "detail": ...}` if no snapshot has been compacted yet (`POST /v1/exports` refreshes it automatically in the background when new or updated posts are ingested, and `POST /v1/admin/compact-snapshot` triggers compaction on demand).

## Query workflows

1. **Discover existing taxonomy before filtering.**
   1. Call `list_facets(field="tags")` or `list_facets(field="collections")` to see exact tag/collection labels in the library.
   2. Pass discovered values into `search_saved_posts` or `ask_saved_posts`.
2. **Targeted search, inspection, and annotation.**
   1. Call `search_saved_posts` with `q`, optional V2 filters (`is_read=False`, `user_tags`, `collections`), and `group_by_author=True` when you want author diversity.
   2. Call `get_saved_post(post_urn)` when you need `post_image_alt`, `author_profile_url`, `author_headline`, `posted_date`, or ingestion timestamps.
   3. Call `annotate_post(post_urn, is_read=True, add_tags=[...], user_notes=...)` to mark posts read or save takeaways.
3. **Latest posts by an author.**
   1. Call `search_saved_posts(author_name="<name>", limit=1)` with no `q`. Raise `limit` to see more recent posts.
   2. Report `posted_ts` as the publish time. Do not present `ingested_at` as the publish or save time.
4. **Recovery from empty filtered results.**
   1. When `author_name` yields no hits, retry with fewer name words (for example, only the surname), or call `search_saved_posts(q="<name>")` without `author_name`.
   2. When a date filter misses posts, drop the date bound or switch `date_field`.
   3. When `ai_tags` or `user_tags` yields no hits, retry with text query `q` alone or call `list_facets` to inspect valid tags.
5. **Cross-post synthesis & library rollups.**
   1. Call `ask_saved_posts(query, top_k=5)` for open-ended questions, adding `group_by_author=True` when summarizing diverse viewpoints.
   2. Call `get_library_analytics(metric=...)` for library-wide counts, monthly volume, unread backlog by tag, or top authors.

## Citation and grounding rules

- **Cite `post_urn` and `post_url`.** Include both `post_urn` and a clickable `post_url` link, such as `[Author Name](post_url)` (`post_urn`), for every claim or post referenced in your response. If `post_url` is `null`, cite `post_urn` and state that `post_url` is unavailable.
- **Ground every statement in tool results.** Report only authors, URNs, URLs, tags, dates, analytics counts, and post content returned by the MCP tools in the current session.
- **Never invent saved posts.** When a search returns `[]`, `ask_saved_posts` returns empty `sources`, or `get_saved_post` / `annotate_post` returns `{"error": "not_found", ...}`, state explicitly that no matching saved post exists in the index.
