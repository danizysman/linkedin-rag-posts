# Contributing to LinkedIn Saved Posts RAG

Thank you for helping improve this project. Follow the setup and verification steps below before opening a pull request.

## Local development setup

1. Install Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/).
2. Install project and dev dependencies:

```bash
uv sync --frozen
```

3. Optional: install pre-commit hooks for `gitleaks` and `ruff`:

```bash
uv run pre-commit install
```

## Running linters and tests

Run lint checks, formatting checks, and the full test suite before committing:

```bash
make lint
make test
```

All tests run against in-memory Qdrant and mocked Gemini clients, so no GCP credentials or external services are required.

## Pull request expectations

- Keep pull requests focused on one change.
- Add or update unit tests in `tests/` for any new behavior or bug fix.
- Ensure `uv run --no-sync ruff check .`, `uv run --no-sync ruff format --check .`, and `uv run --no-sync pytest -v` pass with zero errors.
- Never commit `.envrc`, `.env.cloud`, API keys, GCP project IDs, personal LinkedIn exports (`data/`), or personal Qdrant snapshots.

## Reporting security issues

If you find a security vulnerability, open a private GitHub security advisory or contact the maintainer directly before disclosing it publicly.
