# Contributing

## Setup

```bash
uv sync --group dev
uv run pre-commit install
uv run pytest
uv run pre-commit run --all-files
```

`uv run pre-commit install` writes the git hooks once after clone. After that, `git commit` runs those hooks. `uv run pre-commit run --all-files` runs the same checks without committing. `make hooks` is the POSIX alias for the install step.

`make` lists short aliases for those commands. `make check` runs pytest, ruff, format check, mypy, and Vulture. The recipes expect a POSIX shell. On Windows, run the `uv` commands, or use Git Bash. CI still calls `uv` directly.

| Command | What it does |
| --- | --- |
| `uv run pre-commit install` | install the git hooks |
| `uv run pre-commit run --all-files` | run the hooks on the whole tree |
| `uv run pytest` | the whole suite |
| `uv run ruff check .` | lint |
| `uv run ruff format .` | format |
| `uv run mypy` | types, `--strict` from `pyproject.toml` |
| `uv run vulture` | unused code in `src`, `tests`, and `tools` |
| `uv build` | produce the sdist and wheel in `dist/` |

Tests call the client through an `httpx2.MockTransport`. CLI recovery tests use a local fake OpenRouter server. A live cycle is `tools/smoke.sh`, and it skips when `OPENROUTER_API_KEY` is unset.

CI runs pytest on Ubuntu for Python 3.11 to 3.15 plus Windows. Pull requests use Windows on 3.15. Pushes to `main` and the weekly schedule run Windows for every Python. macOS runners currently queue and cancel before any step starts, so CI leaves them out until they provision reliably. The package still supports macOS.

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

Keep a changelog entry to one sentence, one line, and 140 characters. Record user-facing changes only.
