# Contributing

## Setup

```bash
uv sync --group dev
uv run pytest
uv run pre-commit run --all-files
```

Tests call the client through an `httpx2.MockTransport`. CLI recovery tests use a local fake OpenRouter server. A live cycle is `tools/smoke.sh`, and it skips when `OPENROUTER_API_KEY` is unset.

The documentation site uses the `docs` group:

```bash
uv sync --group docs && uv run mkdocs build --strict
uv run mkdocs serve
```

## Changes

Use a short commit subject:

- `feat` adds a user-visible behavior.
- `fix` corrects a user-visible bug.
- `docs` changes documentation only.
- `refactor` changes structure without behavior.
- `test` changes the suite only.
- `chore` covers tooling and maintenance.

Add a model by passing `--model` or by changing the default tuple in `src/echochain/settings.py`. Add a condition in `src/echochain/design.py`, give it a schedule, and cover it from `tests/test_design.py`.

## Layers

```mermaid
flowchart TD
  CLI["cli"] --> RUN["runner"]
  CLI --> TX["transmission"]
  CLI --> COST["cost"]
  CLI --> REP["report"]
  RUN --> ENG["engine"]
  RUN --> REC["records"]
  TX --> ENG
  TX --> CLIENT["client"]
  ENG --> CLIENT
  ENG --> JUDGE["judge"]
  ENG --> DESIGN["design"]
  ENG --> BASE["baseline"]
  REP --> STATS["stats"]
  REP --> REC
  CLIENT --> SET["settings"]
  RUN --> SET
  TX --> SET
```

## Release

1. Update `__version__` and `docs/CHANGELOG.md`.
2. Tag `vX.Y.Z` on `main`.
3. Push the tag. The workflow builds, publishes, creates the GitHub release, and deploys that docs version.

## Markdown

Keep a changelog entry to one sentence, one line, and 140 characters.
