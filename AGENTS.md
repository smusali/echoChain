# AGENTS.md

echoChain measures how an answer changes when models rewrite it in a loop. It is an evaluation tool. Scores describe answer change across steps. They are not rankings of people.

Longer operator and contributor docs live in [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) and [docs/METHODOLOGY.md](docs/METHODOLOGY.md). Do not paste those files here.

## Commands

Setup:

```bash
uv sync --frozen --group dev
```

Verify:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run vulture
```

Local `uv run pytest` always runs the full suite. Pull-request CI runs the full suite too. `make` lists short aliases for the same local commands. `make check` runs the verify block. CI still calls `uv` directly.

Useful extras:

- `uv run pytest tests/test_cli.py` runs one test file.
- `uv run pytest -k "test_name"` runs tests matching a substring.
- `uv run ruff format .` formats the tree.
- `uv build` writes the sdist and wheel to `dist/`.
- `uv sync --frozen --group docs && uv run mkdocs build --strict` builds the docs site.
- `uv run python tools/export_schemas.py --check` fails when `schemas/` drifts from the record models.
- `uv run python tools/changelog.py check` validates `docs/CHANGELOG.md`.
- `sh tools/smoke.sh` runs one live cycle and skips when `OPENROUTER_API_KEY` is unset.

## Layout

- `src/echochain/` is the package. Settings, the OpenRouter client, the step engine, judging, records, and reports live here.
- `src/echochain/cli.py` is the argparse command surface for `run`, `transmit`, `config show`, `models`, `export`, and `analyze`.
- `src/echochain/transmission/` runs counterfactual transmission experiments and summarizes them.
- `src/echochain/prompts/` holds the Jinja templates for transform, judge, and probe steps.
- `tests/` holds the pytest suite. `conftest.py` registers fixtures and the `httpx2.MockTransport` helper. `fake_openrouter.py` is the local fake OpenRouter server for CLI recovery tests. Those helpers stay in `tests/`.
- `schemas/` is the JSON contract for run and experiment records. `tools/export_schemas.py` regenerates it.
- `tools/` holds CI, packaging, docs, changelog, and smoke scripts. `tools/mkdocs_hooks.py` publishes brand assets into the docs site.
- `examples/` holds sample configs. `assets/brand/` holds the mark, favicon, and social images.
- `docs/` is the published documentation.
- `Makefile` wraps the local setup, verify, build, and docs commands.

Settings resolve from built-in defaults, then `echochain.toml` or `--config`, then environment variables, then CLI flags. A live call reads `OPENROUTER_API_KEY` from the environment or `.env`. `--help` and `--version` do not need a key.

## Pipeline

`run` rewrites a seed through the chosen condition, judges each step, and writes a run directory under `--out`. `transmit` runs matched counterfactual chains and isolated receiver probes. `analyze` and `export` read a finished run or experiment. `--dry-run` prints call, token, and cost bounds and does not call a model.

`--resume` rebuilds a run from `manifest.json`. It does not reread the seed file. `analyze` refuses a running run or a run that ended on an error unless `--include-incomplete` is set.

The optional `baseline` extra adds neural cosine and entailment scores. Without that extra, a lexical scorer fills the comparison fields it can.

## CI

Pull requests run Ubuntu on Python 3.11 to 3.15 plus Windows on 3.15. Pushes to `main` and the weekly schedule keep Ubuntu on every Python and add Windows for every Python. macOS stays off CI until those runners provision reliably. The package still supports macOS.

Pull-request CI runs the full pytest suite. The package job checks the changelog and schemas, runs Vulture, runs pre-commit, builds the wheel, and inspects it. Docs builds stay in the docs workflow. The smoke workflow is scheduled and needs `OPENROUTER_API_KEY`. Security runs CodeQL, dependency review, pip-audit, and zizmor.

Fork pull requests use `pull_request` and a read-only token on the test and package jobs. Do not send write tokens or secrets to those jobs.

## Change

Read the ticket, the related code, and the existing pattern before editing. Prefer the smallest change that solves the ticket without a regression. If a simpler shape does the same job, use that shape. If a hunk is unrelated to the ticket, restore that area to `main`. Run the verify commands and fix every lint, format, and type error they report.

## Conventions

- Target Python 3.11 to 3.15.
- Keep `mypy --strict` clean over `src` and `tests`.
- Use `pathlib.Path` for filesystem paths.
- Type every signature. Do not introduce `cast()`, `Any`, or inlined type casts. Fix the type at the source.
- Keep a comment only when it encodes an OpenRouter, schema, or CLI rule the code cannot say. Delete comments that restate the next line.
- Write a docstring as one imperative summary of behavior, inputs, outputs, and side effects. Do not repeat types that the annotations already state.
- Do not use an em dash or a spaced ` -- ` in comments or definitions.
- Do not put `docs/**/*.md` paths or issue IDs in comments or docstrings.
- Prefer one definition over copy-paste. Do not add a folder that holds one file. Do not split a module into tiny files as cleanup.
- Keep nesting shallow when a flatter shape still works.
- Follow DRY and KISS. Do not add a helper, wrapper, or abstraction the ticket does not need.
- Keep CLI flags such as `--dry-run` and `--include-incomplete` spelled as flags.
- CHANGELOG `[Unreleased]` gets user-facing changes only. Keep an entry to one sentence, one line, and 140 characters.
- Markdown docs use bullets for multi-entry lists and inline text for a single entry. Keep Mermaid labels short, and do not use `\n` in a Mermaid label. Do not use em dashes.
- Write each Markdown paragraph, list item, and blockquote as continuous text. Do not hard-wrap mid-sentence or split a paragraph into one sentence per line.

## Tests

- Tests call the client through `httpx2.MockTransport`. CLI recovery tests use the local fake OpenRouter server. The suite must not call live OpenRouter.
- `pytest-socket` blocks the network except localhost. Keep that gate on.
- Public commands are gated by the CLI journeys, resume paths, and schema checks. Keep internal tests for the engine, judge, design, records, and transmission.
- Property tests use Hypothesis in `tests/test_design.py` and `tests/test_judge.py`. `filterwarnings = ["error"]` is on, so a new warning fails the suite.
- Add or update cases in the existing module test file.
- Do not add a new test file unless the change adds a new source file or a shared helper.
- Do not add unit tests for scripts under `tools/`.
- Delete a test that no longer protects behavior.
- After a record-model change, regenerate `schemas/` and keep `tools/export_schemas.py --check` clean.

## Git and pull requests

Draft the commit message and pull-request text. Do not run `git add`, `git commit`, `git push`, or `gh` unless the user asked.

Write the commit subject and the pull-request title in the same form: imperative Conventional Commits, at most 72 characters, no trailing period. Use `feat`, `fix`, `docs`, `chore`, `ci`, or `test`, with a module name or an umbrella area as the scope. A pull-request title starts with `type(`.

Fill [the pull-request template](.github/pull_request_template.md). Explain why the change exists, what behavior changed, and how to exercise it locally with CLI commands. Do not list changed files. Do not describe the unit-test suite as the local test plan.

## Always

- Run the full local suite with `uv run pytest` before considering a change done.
- Keep fork pull-request CI on `pull_request` with read-only tokens.
- Keep CLI flags spelled as flags.
- Redact `OPENROUTER_API_KEY` in logs, errors, and run files.
- Update USAGE when command behavior changes, keep the CLI help, schemas, and `docs/USAGE.md` naming the same flags, and add a user-facing changelog line when the published behavior changes.

## Ask first

- Dropping a supported Python version, Windows CI, or restoring macOS CI.
- Changing CLI flags, exit codes, config keys, run-file layout, or the JSON schemas.
- Adding a network call, a new cache file, a new secret, or a new CI permission.
- Changing default models, judge settings, or stop-rule semantics.
- Deleting a unique CLI journey, resume test, or Hypothesis gate.

## Never

- Run `git add`, `git commit`, `git push`, or `gh` unless the user asked.
- Skip git hooks unless the user asked.
- Call live OpenRouter from the pytest suite.
- Write the API key into logs, errors, fixtures, or run files.
- Treat fidelity or recoverability scores as a ranking of people.
- Use `pull_request_target` or send write tokens to fork workflows.
- Add unit tests for scripts under `tools/`.
- Grant fork workflows write tokens or secrets to make smoke, labeling, or comments succeed.

## Where to read next

- [docs/USAGE.md](docs/USAGE.md) for commands, config keys, output files, and exit codes.
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for the local workflow and release rules.
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for metrics, stop rules, and limits.
- [SECURITY.md](SECURITY.md) for vulnerability reports and data sent to model providers.
- [examples/README.md](examples/README.md) for the sample configs.
