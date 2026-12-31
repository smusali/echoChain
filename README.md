<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/smusali/echoChain/main/assets/brand/logo-dark-256.png">
    <img alt="echoChain mark: opposing violet crescents with outer ripples" src="https://raw.githubusercontent.com/smusali/echoChain/main/assets/brand/logo-color-256.png" width="128">
  </picture>
</p>
<h1 align="center">echoChain</h1>
<p align="center">
  <em>Measure how an answer changes when models rewrite it in a loop.</em>
</p>
<p align="center">
  <a href="https://github.com/smusali/echoChain/actions/workflows/ci.yml">
    <img src="https://github.com/smusali/echoChain/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://pypi.org/project/echoChain/">
    <img src="https://img.shields.io/pypi/v/echochain.svg" alt="PyPI">
  </a>
  <a href="https://github.com/smusali/echoChain/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT">
  </a>
</p>

## Install

```bash
pip install echochain
```

The optional `baseline` extra adds sentence-transformer scores:

```bash
pip install "echochain[baseline]"
```

Set `OPENROUTER_API_KEY` in the environment or in `.env`.

## Commands

Dry-run the packaged seed:

```bash
echochain run --config examples/echochain.toml --dry-run
```

Run one live cycle:

```bash
echochain run --start "Redis uses epoll for I/O" --max-cycles 2 --yes
```

Summarize a finished run:

```bash
echochain analyze runs/RUN_ID
```

Dry-run a counterfactual transmission experiment:

```bash
echochain transmit --seeds examples/handoff.toml --dry-run
```

Flags, configuration, output files, and exit codes are in the
[usage guide](https://github.com/smusali/echoChain/blob/main/docs/USAGE.md).

## Stability

Before 1.0.0, an incompatible change bumps the minor version and is listed in the
[changelog](https://github.com/smusali/echoChain/blob/main/docs/CHANGELOG.md).

## More

- [Documentation](https://smusali.dev/echoChain/)
- [Methodology](https://github.com/smusali/echoChain/blob/main/docs/METHODOLOGY.md)
- [Contributing](https://github.com/smusali/echoChain/blob/main/docs/CONTRIBUTING.md)
- [Example config](https://github.com/smusali/echoChain/blob/main/examples/echochain.toml)
