from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from tests.fake_openrouter import FakeOpenRouter

from echochain.cli import exit_code, main
from echochain.records import TerminationReason
from echochain.settings import ROTATING_MODELS


def test_exit_code_table() -> None:
    assert exit_code(TerminationReason.max_cycles) == 0
    assert exit_code(TerminationReason.threshold) == 0
    assert exit_code(TerminationReason.generation_error) == 1
    assert exit_code(TerminationReason.judge_error) == 1
    assert exit_code(TerminationReason.budget_exceeded) == 3
    assert exit_code(TerminationReason.insufficient_credits) == 3
    assert exit_code(TerminationReason.interrupted) == 130


def test_dry_run_prints_the_call_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code = main(
        [
            "run",
            "--start",
            "alpha beta",
            "--model",
            "vendor-a/model",
            "--judge",
            "vendor-b/judge",
            "--judge-samples",
            "1",
            "--max-cycles",
            "2",
            "--max-tokens",
            "8",
            "--dry-run",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "calls: 4\n" in captured.out
    assert "cost_upper_bound_usd: unknown\n" in captured.out


def test_missing_selector_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--max-cycles", "1"]) == 2
    assert "provide --start" in capsys.readouterr().err


def test_run_rejects_experiment_seed_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seeds = tmp_path / "handoff.toml"
    seeds.write_text(
        "\n".join(
            (
                "[[seeds]]",
                'id = "database-retry"',
                'domain = "distributed-systems"',
                'text = "The fictional database Arvex permits 7 retries."',
                "",
            )
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "run",
            "--seeds",
            str(seeds),
            "--model",
            "vendor-a/model",
            "--judge",
            "vendor-b/judge",
            "--dry-run",
        ]
    )
    assert code == 2
    assert capsys.readouterr().err


def test_help_lists_the_run_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["run", "--help"])
    assert caught.value.code == 0
    text = capsys.readouterr().out
    for flag in (
        "--start",
        "--seed",
        "--seeds",
        "--sampling-seed",
        "--resume",
        "--provider",
    ):
        assert flag in text
    assert "--split" not in text
    with pytest.raises(SystemExit) as quiet_help:
        main(["--quiet", "--help"])
    assert quiet_help.value.code == 0
    top = capsys.readouterr().out
    assert "echochain" in top
    assert "analyze" in top
    assert "transmit" in top
    assert "--quiet" in top


def test_batch_interrupt_then_resume(
    tmp_path: Path, fake_openrouter: FakeOpenRouter
) -> None:
    out = tmp_path / "runs"
    fake_openrouter.write_control({"delay": 0.4})
    started = _popen(
        fake_openrouter,
        tmp_path,
        [
            *_run_flags(out, max_cycles=4),
            "--repeats",
            "2",
        ],
    )
    _wait_for_post(fake_openrouter)
    _interrupt(started)
    assert _wait(started) == 130
    interrupted = _manifests(out)
    assert interrupted
    assert interrupted[0]["termination_reason"] == "interrupted"
    fake_openrouter.write_control({})
    batch = next(out.glob("*.batch.json"))
    batch_id = batch.name.removesuffix(".batch.json")
    finished = _cli(
        fake_openrouter,
        tmp_path,
        [
            "--quiet",
            "run",
            "--resume",
            batch_id,
            "--out",
            str(out),
            "--budget",
            "1",
            "--sampling-seed",
            "7",
        ],
    )
    assert finished.returncode == 0, finished.stderr
    done = _manifests(out)
    assert len(done) == 2
    assert all(item["termination_reason"] == "max_cycles" for item in done)
    assert fake_openrouter.post_count() > 1


def test_run_interrupt_then_resume(
    tmp_path: Path, fake_openrouter: FakeOpenRouter
) -> None:
    out = tmp_path / "runs"
    fake_openrouter.write_control({"delay": 0.4})
    started = _popen(fake_openrouter, tmp_path, _run_flags(out, max_cycles=4))
    _wait_for_post(fake_openrouter)
    _interrupt(started)
    assert _wait(started) == 130
    directory = next(path for path in out.iterdir() if path.is_dir())
    manifest = _read_manifest(directory)
    assert manifest["termination_reason"] == "interrupted"
    fake_openrouter.write_control({})
    finished = _cli(
        fake_openrouter,
        tmp_path,
        ["--quiet", "run", "--resume", str(directory), "--out", str(out)],
    )
    assert finished.returncode == 0, finished.stderr
    restored = _read_manifest(directory)
    assert restored["termination_reason"] == "max_cycles"


@pytest.mark.parametrize(
    "case",
    [
        (
            {"status_for_call": {"1": 429}, "headers": {"retry-after": "2"}},
            {"ECHOCHAIN_DEADLINE_SECONDS": "1"},
            0,
            "max_cycles",
        ),
        (
            {
                "status_for_call": {"1": 429, "2": 429, "3": 429},
                "headers": {"retry-after-ms": "10"},
            },
            {},
            0,
            "max_cycles",
        ),
        ({"always_status": 500}, {}, 1, "generation_error"),
        ({"always_status": 401}, {}, 1, "generation_error"),
    ],
)
def test_provider_status_paths(
    tmp_path: Path,
    fake_openrouter: FakeOpenRouter,
    case: tuple[dict[str, object], dict[str, str], int, str],
) -> None:
    control, extra_env, code, reason = case
    out = tmp_path / "runs"
    fake_openrouter.write_control(control)
    result = _cli(
        fake_openrouter,
        tmp_path,
        _run_flags(out, max_cycles=1),
        extra_env=extra_env,
        timeout=20,
    )
    assert result.returncode == code, result.stderr
    manifest = _read_manifest(_only_run(out))
    assert manifest["termination_reason"] == reason
    if code == 0:
        assert fake_openrouter.post_count() >= 2
    else:
        assert fake_openrouter.post_count() >= 1
        assert manifest["status"] == "failed"


def test_missing_price_requires_yes(
    tmp_path: Path, fake_openrouter: FakeOpenRouter
) -> None:
    out = tmp_path / "runs"
    fake_openrouter.write_control(
        {
            "prompt_price": "0.01",
            "drop_price_for": ROTATING_MODELS[2],
        }
    )
    blocked = _cli(
        fake_openrouter,
        tmp_path,
        [
            "--quiet",
            "run",
            "--start",
            "Redis uses epoll for I/O",
            "--judge-samples",
            "1",
            "--max-cycles",
            "1",
            "--max-tokens",
            "32",
            "--out",
            str(out),
        ],
    )
    assert blocked.returncode == 2
    assert "--yes" in blocked.stderr
    started = _cli(
        fake_openrouter,
        tmp_path,
        _run_flags(out, max_cycles=1),
    )
    assert started.returncode == 0, started.stderr
    assert _read_manifest(_only_run(out))["termination_reason"] == "max_cycles"


def test_budget_with_missing_usage_cost(
    tmp_path: Path, fake_openrouter: FakeOpenRouter
) -> None:
    priced = tmp_path / "priced"
    fake_openrouter.write_control({"omit_cost": True})
    capped = _cli(
        fake_openrouter,
        tmp_path,
        [*_run_flags(priced, max_cycles=1), "--budget", "0.0000001"],
    )
    assert capped.returncode == 3, capped.stderr
    priced_manifest = _read_manifest(_only_run(priced))
    assert priced_manifest["termination_reason"] == "budget_exceeded"
    assert priced_manifest["cost_estimated"] is True

    unknown = tmp_path / "unknown"
    fake_openrouter.reset()
    fake_openrouter.write_control(
        {"omit_cost": True, "drop_price_for": ROTATING_MODELS[0]}
    )
    stopped = _cli(
        fake_openrouter,
        tmp_path,
        [*_run_flags(unknown, max_cycles=1), "--budget", "1"],
    )
    assert stopped.returncode == 1, stopped.stderr
    unknown_manifest = _read_manifest(_only_run(unknown))
    assert unknown_manifest["termination_reason"] == "generation_error"
    assert unknown_manifest["status"] == "failed"


def test_unrelated_catalog_entry_is_skipped(
    tmp_path: Path, fake_openrouter: FakeOpenRouter
) -> None:
    out = tmp_path / "runs"
    fake_openrouter.write_control({"bad_unrelated_entry": True})
    ran = _cli(fake_openrouter, tmp_path, _run_flags(out, max_cycles=1))
    assert ran.returncode == 0, ran.stderr
    listed = _cli(fake_openrouter, tmp_path, ["models"])
    assert listed.returncode == 0, listed.stderr
    dry = _cli(
        fake_openrouter,
        tmp_path,
        [
            "--quiet",
            "run",
            "--start",
            "Redis uses epoll for I/O",
            "--max-cycles",
            "1",
            "--dry-run",
        ],
    )
    assert dry.returncode == 0, dry.stderr

    fake_openrouter.write_control({"drop_parameters_for": ROTATING_MODELS[0]})
    broken = _cli(fake_openrouter, tmp_path, ["models"])
    assert broken.returncode == 1
    assert ROTATING_MODELS[0] in broken.stderr
    assert "supported_parameters" in broken.stderr


def test_analyze_covers_incomplete_runs(
    tmp_path: Path, fake_openrouter: FakeOpenRouter
) -> None:
    judge_dir = tmp_path / "judge"
    fake_openrouter.write_control({"judge_text": "not json"})
    judged = _cli(
        fake_openrouter,
        tmp_path,
        _run_flags(judge_dir, max_cycles=2),
    )
    assert judged.returncode == 1, judged.stderr
    judge_manifest = _read_manifest(_only_run(judge_dir))
    assert judge_manifest["termination_reason"] == "judge_error"

    budget_dir = tmp_path / "budget"
    fake_openrouter.reset()
    fake_openrouter.write_control({"cost": 1})
    budgeted = _cli(
        fake_openrouter,
        tmp_path,
        [*_run_flags(budget_dir, max_cycles=2), "--budget", "0.5"],
    )
    assert budgeted.returncode == 3, budgeted.stderr
    budget_manifest = _read_manifest(_only_run(budget_dir))
    assert budget_manifest["termination_reason"] == "budget_exceeded"

    interrupted_dir = tmp_path / "interrupted"
    fake_openrouter.reset()
    fake_openrouter.write_control({"delay": 0.4})
    started = _popen(
        fake_openrouter,
        tmp_path,
        _run_flags(interrupted_dir, max_cycles=4),
    )
    _wait_for_post(fake_openrouter)
    _interrupt(started)
    assert _wait(started) == 130
    interrupted_manifest = _read_manifest(_only_run(interrupted_dir))
    assert interrupted_manifest["termination_reason"] == "interrupted"

    running_dir = tmp_path / "running"
    fake_openrouter.reset()
    fake_openrouter.write_control({"delay": 0.8})
    live = _popen(fake_openrouter, tmp_path, _run_flags(running_dir, max_cycles=2))
    running_manifest = _wait_for_status(running_dir, "running")
    assert running_manifest["status"] == "running"
    analyzed = _cli(
        fake_openrouter,
        tmp_path,
        [
            "analyze",
            str(_only_run(judge_dir)),
            str(_only_run(budget_dir)),
            str(_only_run(interrupted_dir)),
            str(_only_run(running_dir)),
        ],
    )
    assert analyzed.returncode == 2
    assert "--include-incomplete" in analyzed.stderr
    _wait(live, timeout=20)
    censored = _cli(
        fake_openrouter,
        tmp_path,
        [
            "analyze",
            str(_only_run(judge_dir)),
            "--include-incomplete",
        ],
    )
    assert censored.returncode == 0, censored.stderr
    assert "survival" in censored.stdout


def _run_flags(out: Path, *, max_cycles: int) -> list[str]:
    return [
        "--quiet",
        "run",
        "--start",
        "Redis uses epoll for I/O",
        "--judge-samples",
        "1",
        "--max-cycles",
        str(max_cycles),
        "--max-tokens",
        "32",
        "--out",
        str(out),
        "--yes",
    ]


def _cli(
    fake: FakeOpenRouter,
    cwd: Path,
    args: Sequence[str],
    *,
    extra_env: Mapping[str, str] | None = None,
    timeout: float = 30,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "echochain", *args],
        cwd=cwd,
        env=_env(fake, extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _popen(
    fake: FakeOpenRouter, cwd: Path, args: Sequence[str]
) -> subprocess.Popen[str]:
    command = [sys.executable, "-m", "echochain", *args]
    env = _env(fake, None)
    group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    if isinstance(group, int) and group:
        return subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=group,
        )
    return subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _env(fake: FakeOpenRouter, extra: Mapping[str, str] | None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ECHOCHAIN_", "OPENROUTER_"))
    }
    env["OPENROUTER_API_BASE"] = fake.base_url
    env["OPENROUTER_API_KEY"] = "sk-test"
    if extra is not None:
        env.update(extra)
    return env


def _wait(proc: subprocess.Popen[str], *, timeout: float = 10) -> int:
    try:
        return proc.wait(timeout=timeout)
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def _interrupt(proc: subprocess.Popen[str]) -> None:
    stop = getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT)
    if not isinstance(stop, int):
        stop = signal.SIGINT
    proc.send_signal(stop)


def _wait_for_post(fake: FakeOpenRouter, *, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if fake.post_count():
            return
        time.sleep(0.05)
    raise AssertionError("fake OpenRouter received no chat call")


def _wait_for_status(
    root: Path, status: str, *, timeout: float = 10
) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        runs = [path for path in root.glob("*") if (path / "manifest.json").is_file()]
        if runs:
            manifest = _read_manifest(runs[0])
            if manifest.get("status") == status:
                return manifest
        time.sleep(0.05)
    raise AssertionError(f"no run reached status {status}")


def _manifests(root: Path) -> list[dict[str, object]]:
    return [_read_manifest(path) for path in sorted(root.glob("*")) if path.is_dir()]


def _only_run(root: Path) -> Path:
    runs = [path for path in root.iterdir() if path.is_dir()]
    assert len(runs) == 1
    return runs[0]


def _read_manifest(directory: Path) -> dict[str, object]:
    text = (directory / "manifest.json").read_text(encoding="utf-8")
    loaded: object = json.loads(text)
    assert isinstance(loaded, dict)
    parsed: dict[str, object] = {}
    for key, value in loaded.items():
        if isinstance(key, str):
            parsed[key] = value
    return parsed
