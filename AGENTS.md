# Agent Instructions

Repository-wide rules and conventions for coding agents working in `linkedin-saved-rag`.

## Development & Verification

- Use [`uv`](https://docs.astral.sh/uv/) for Python execution (`uv sync --frozen` for dependencies).
- Run `make lint` (`uv run --no-sync ruff check .` and `uv run --no-sync ruff format --check .`) and `make test` (`uv run --no-sync pytest -v`) before finalizing Python changes.
- Never commit `.envrc`, `.env.cloud`, API keys, GCP project IDs, personal LinkedIn exports (`data/`), or local Qdrant snapshots (`qdrant_storage/`).

## Visual & Post Generation (`posts/`)

- **Mandatory spec read:** Before creating, editing, or rendering any file under `posts/` (HTML/SVG diagram sources, render scripts, markdown post drafts referencing figures, or exported PNG/MP4/GIF assets), you **MUST** read `docs/specs/linkedin-figures.md` in full and adhere to its Terracotta light-only tokens, `DM Serif Display` (`400`) / `Plus Jakarta Sans` / `JetBrains Mono` typography, portrait `4:5` (`1080x1350px` at `2x` DPR) mobile-first layout, and Definition of Done.
- Keep `posts/` exports crisp at `375px` mobile feed width with zero dark-mode hex codes, zero gradients, and zero `box-shadow` rules.
