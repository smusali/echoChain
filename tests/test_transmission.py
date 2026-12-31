from __future__ import annotations

import json
import re
from pathlib import Path

import httpx2
import pytest
from tests.conftest import (
    GENERATOR,
    JUDGE,
    RECEIVER,
    catalog_body,
    judge_text,
    settings_for,
)

from echochain.cli import main
from echochain.settings import Settings
from echochain.transmission.analyze import (
    analyze_experiment,
    confusion_matrix,
    mutual_information,
    score_reply,
)
from echochain.transmission.run import (
    dry_run_experiment,
    execute_experiment,
    render_probe,
    resume_experiment,
)
from echochain.transmission.spec import (
    ProbeOutcome,
    SpecError,
    expand_variants,
    load_experiment,
    probed_steps,
    read_experiment,
    read_probes,
    read_variants,
)

_NUMBER = re.compile(r"-?\d+")


def _experiment_file(path: Path, *, values: str = "[7, 13]") -> Path:
    path.write_text(
        "\n".join(
            (
                "[[seeds]]",
                'id = "database-retry"',
                'domain = "distributed-systems"',
                'scenario = "controlled"',
                "text = "
                '"The fictional database Arvex permits '
                '{{ retry_limit }} retry attempts."',
                "[[seeds.variables]]",
                'id = "retry_limit"',
                'type = "integer"',
                'information = "number"',
                f"values = {values}",
                "[[seeds.probes]]",
                'id = "recover_retry_limit"',
                'question = "What is the configured retry limit?"',
                'answer = "{{ retry_limit }}"',
                'scorer = "exact_integer"',
                "[transmission]",
                'controls = ["full-source", "no-message", "swapped-message"]',
                "probe_every = 1",
                f'receiver_models = ["{RECEIVER}"]',
                "",
            )
        ),
        encoding="utf-8",
    )
    return path


def _user_text(payload: dict[str, object]) -> str:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
    return ""


def _schema_name(payload: dict[str, object]) -> str | None:
    raw = payload.get("response_format")
    if not isinstance(raw, dict):
        return None
    schema = raw.get("json_schema")
    if isinstance(schema, dict):
        name = schema.get("name")
        if isinstance(name, str):
            return name
    return None


def _reply(text: str, model: str) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "gen",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "provider": "test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 3,
                "total_tokens": 6,
                "cost": 0.000001,
            },
        },
    )


def _transport(
    *,
    mode: str = "preserve",
    requests: list[str] | None = None,
    stop_after: int | None = None,
) -> httpx2.MockTransport:
    seen = {"chat": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json=catalog_body())
        seen["chat"] += 1
        if stop_after is not None and seen["chat"] > stop_after:
            raise KeyboardInterrupt
        loaded: object = json.loads(request.content.decode())
        payload = loaded if isinstance(loaded, dict) else {}
        user = _user_text(payload)
        if requests is not None:
            requests.append(user)
        model = payload.get("model")
        served = model if isinstance(model, str) else GENERATOR
        schema = _schema_name(payload)
        if schema == "probe_answer":
            return _reply(_probe_answer(user, mode), served)
        if schema is not None:
            return _reply(judge_text(user, score=9), served)
        return _reply(_transform(user, mode, seen["chat"]), served)

    return httpx2.MockTransport(handler)


def _transform(user: str, mode: str, call: int) -> str:
    found = _NUMBER.findall(user)
    value = found[-1] if found else "0"
    if mode == "lose":
        return "The fictional database Arvex permits retries."
    if mode == "recover" and call > 2:
        return f"The fictional database Arvex permits {value} retry attempts."
    if mode == "recover":
        return "The fictional database Arvex permits retries."
    return f"The fictional database Arvex permits {value} retry attempts."


def _probe_answer(user: str, mode: str) -> str:
    if mode == "abstain":
        return json.dumps({"status": "unknown", "value": ""})
    if mode == "malformed":
        return "not-json"
    if mode == "prior" and "<message>" not in user:
        return json.dumps({"status": "answered", "value": "7"})
    block = user
    if "<message>" in user:
        block = user.split("<message>", 1)[1].split("</message>", 1)[0]
    found = _NUMBER.findall(block)
    if not found:
        if mode == "prior":
            return json.dumps({"status": "answered", "value": "7"})
        return json.dumps({"status": "unknown", "value": ""})
    return json.dumps({"status": "answered", "value": found[-1]})


def _settings(tmp_path: Path, seeds: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "seeds": seeds,
        "models": [GENERATOR],
        "judge": [JUDGE],
        "judge_samples": 1,
        "max_cycles": 2,
        "max_tokens": 32,
        "out": tmp_path / "runs",
        "budget": 10,
        "sampling_seed": 11,
        "confirm_above_usd": 100,
        "condition": ["alternate"],
        "repeats": 1,
    }
    values.update(overrides)
    return settings_for(tmp_path, **values)


def test_load_and_expand_unique_answers(tmp_path: Path) -> None:
    spec = load_experiment(_experiment_file(tmp_path / "handoff.toml"))
    variants = expand_variants(spec.seeds[0], spec.transmission)
    assert len(variants) == 2
    assert {variant.answers["recover_retry_limit"] for variant in variants} == {
        "7",
        "13",
    }
    assert probed_steps(2, 1) == (0, 1, 2)


def test_rejects_duplicate_answers(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(
        "\n".join(
            (
                "[[seeds]]",
                'id = "dup"',
                'domain = "demo"',
                'text = "Value {{ flag }} and {{ other }}."',
                "[[seeds.variables]]",
                'id = "flag"',
                'type = "integer"',
                "values = [1, 1]",
                "[[seeds.variables]]",
                'id = "other"',
                'type = "integer"',
                "values = [2]",
                "[[seeds.probes]]",
                'id = "recover"',
                'question = "What is the flag?"',
                'answer = "{{ flag }}"',
                'scorer = "exact_integer"',
                "[transmission]",
                'receiver_models = ["vendor-c/receiver"]',
                "",
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(SpecError):
        load_experiment(path)


def test_multi_variable_template(tmp_path: Path) -> None:
    path = tmp_path / "multi.toml"
    path.write_text(
        "\n".join(
            (
                "[[seeds]]",
                'id = "order"',
                'domain = "demo"',
                'text = "Task {{ task }} starts {{ when }} and skips {{ skip }}."',
                "[[seeds.variables]]",
                'id = "task"',
                'type = "categorical"',
                'information = "task_state"',
                'values = ["alpha", "beta"]',
                "[[seeds.variables]]",
                'id = "when"',
                'type = "temporal"',
                'information = "temporal"',
                'values = ["Monday", "Tuesday"]',
                "[[seeds.variables]]",
                'id = "skip"',
                'type = "boolean"',
                'information = "negation"',
                "values = [true, false]",
                "[[seeds.probes]]",
                'id = "recover_task"',
                'question = "Which task starts first?"',
                'answer = "{{ task }}"',
                'scorer = "exact_categorical"',
                "[transmission]",
                'controls = ["full-source", "no-message"]',
                'receiver_models = ["vendor-c/receiver"]',
                "",
            )
        ),
        encoding="utf-8",
    )
    spec = load_experiment(path)
    variants = expand_variants(spec.seeds[0], spec.transmission)
    assert len(variants) == 8
    assert {variant.answers["recover_task"] for variant in variants} == {
        "alpha",
        "beta",
    }


def test_scorers_and_outcomes() -> None:
    assert score_reply("exact_integer", "13", "answered", "13") == ProbeOutcome.correct
    assert score_reply("exact_integer", "13", "answered", "7") == ProbeOutcome.incorrect
    assert (
        score_reply("exact_boolean", "true", "answered", "yes") == ProbeOutcome.correct
    )
    assert (
        score_reply("exact_categorical", "Lyon", "answered", "lyon")
        == ProbeOutcome.correct
    )
    assert (
        score_reply("structured", '{"a":1}', "answered", '{"a": 1}')
        == ProbeOutcome.correct
    )
    assert (
        score_reply("temporal", "Monday,Tuesday", "answered", "Monday then Tuesday")
        == ProbeOutcome.correct
    )
    assert score_reply("exact_integer", "13", "unknown", "") == ProbeOutcome.abstain
    assert score_reply("semantic", "Retry limit 13", "answered", "retry limit 13") == (
        ProbeOutcome.correct
    )


def test_mutual_information_limits() -> None:
    perfect = [("0", "0"), ("1", "1"), ("0", "0"), ("1", "1")]
    stats = mutual_information(perfect)
    assert stats["n"] == 4
    assert float(stats["corrected"]) <= 1.0 + 1e-9
    biased = [("0", "0"), ("1", "0"), ("0", "0"), ("1", "0")]
    biased_stats = mutual_information(biased)
    assert float(biased_stats["plugin"]) <= 1.0 + 1e-9
    missing = mutual_information([])
    assert missing["n"] == 0
    table = confusion_matrix(perfect)
    assert table["0"]["0"] == 2
    abstain = mutual_information([("0", "abstain"), ("1", "1")])
    assert float(abstain["cap"]) <= 1.0 + 1e-9


def test_probe_prompt_hides_labels() -> None:
    prompt = render_probe("What is the configured retry limit?", "Arvex permits 13.")
    assert "recover_retry_limit" not in prompt
    assert "database-retry" not in prompt
    assert "expected" not in prompt
    no_message = render_probe("What is the configured retry limit?", None)
    assert "<message>" not in no_message


def test_preserve_and_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seeds = _experiment_file(tmp_path / "handoff.toml")
    requests: list[str] = []
    settings = _settings(tmp_path, seeds)
    finished = execute_experiment(
        settings, yes=True, transport=_transport(requests=requests)
    )
    probes = read_probes(finished.directory)
    transmitted = [
        row
        for row in probes
        if row.receiver_condition == "transmitted" and row.step > 0
    ]
    assert transmitted
    assert all(row.outcome == ProbeOutcome.correct for row in transmitted)
    swapped = [row for row in probes if row.receiver_condition == "swapped-message"]
    assert swapped
    assert any(row.substituted_outcome == ProbeOutcome.correct for row in swapped)
    for prompt in requests:
        if "What is the configured retry limit?" in prompt:
            assert "database-retry" not in prompt
            assert "recover_retry_limit" not in prompt
    variants = read_variants(finished.directory)
    for variant in variants:
        assert variant.chain_dir is not None
        chain = finished.directory / "chains" / variant.chain_dir
        before = (chain / "chain.jsonl").read_text(encoding="utf-8")
        analyze_experiment(finished.directory)
        after = (chain / "chain.jsonl").read_text(encoding="utf-8")
        assert before == after
    report = analyze_experiment(finished.directory)
    assert "transmission" in report
    assert (finished.directory / "recovery.svg").is_file()
    phases = {row.phase for row in probes}
    assert "a2q" in phases
    assert "q2a" in phases
    collisions = (finished.directory / "collisions.tsv").read_text(encoding="utf-8")
    assert "receiver" in collisions
    assert "probe_id" in collisions


def test_loss_prior_and_fidelity_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seeds = _experiment_file(tmp_path / "handoff.toml")
    settings = _settings(tmp_path, seeds)
    finished = execute_experiment(settings, yes=True, transport=_transport(mode="lose"))
    probes = read_probes(finished.directory)
    transmitted = [
        row
        for row in probes
        if row.receiver_condition == "transmitted" and row.step > 0
    ]
    assert transmitted
    assert all(row.outcome != ProbeOutcome.correct for row in transmitted)
    collisions = (finished.directory / "collisions.tsv").read_text(encoding="utf-8")
    assert "true" in collisions
    lost = execute_experiment(settings, yes=True, transport=_transport(mode="prior"))
    prior_rows = [
        row
        for row in read_probes(lost.directory)
        if row.receiver_condition == "no-message"
    ]
    assert prior_rows
    report = analyze_experiment(lost.directory)
    assert "lift" in report
    variants = read_variants(finished.directory)
    chain = finished.directory / "chains" / str(variants[0].chain_dir)
    rows = (chain / "chain.jsonl").read_text(encoding="utf-8")
    assert "fidelity_vs_seed" in rows


def test_abstain_malformed_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seeds = _experiment_file(tmp_path / "handoff.toml")
    settings = _settings(tmp_path, seeds)
    abstain = execute_experiment(
        settings, yes=True, transport=_transport(mode="abstain")
    )
    assert all(
        row.outcome == ProbeOutcome.abstain for row in read_probes(abstain.directory)
    )
    malformed = execute_experiment(
        settings, yes=True, transport=_transport(mode="malformed")
    )
    assert all(
        row.outcome == ProbeOutcome.malformed
        for row in read_probes(malformed.directory)
    )
    recovered = execute_experiment(
        settings, yes=True, transport=_transport(mode="recover")
    )
    steps = {
        row.step: row.outcome
        for row in read_probes(recovered.directory)
        if row.receiver_condition == "transmitted"
    }
    assert ProbeOutcome.correct in steps.values()
    collisions = (recovered.directory / "collisions.tsv").read_text(encoding="utf-8")
    assert "later_recovery" in collisions


def test_dry_run_resume_budget_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    seeds = _experiment_file(tmp_path / "handoff.toml")
    settings = _settings(tmp_path, seeds)
    text = dry_run_experiment(settings)
    assert "generation_calls:" in text
    assert "judge_calls:" in text
    assert "probe_calls:" in text
    assert "control_calls:" in text
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    interrupted = execute_experiment(
        settings, yes=True, transport=_transport(stop_after=1)
    )
    assert interrupted.reason.value == "interrupted"
    resumed = resume_experiment(
        str(interrupted.directory),
        settings,
        transport=_transport(),
    )
    assert resumed.reason.value in {"max_cycles", "threshold"}
    tight = _settings(tmp_path, seeds, budget=0.0000001)
    capped = execute_experiment(tight, yes=True, transport=_transport())
    assert capped.reason.value == "budget_exceeded"


def test_cli_transmit_help_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seeds = _experiment_file(tmp_path / "handoff.toml")
    with pytest.raises(SystemExit) as caught:
        main(["transmit", "--help"])
    assert caught.value.code == 0
    assert "--seeds" in capsys.readouterr().out
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code = main(
        [
            "transmit",
            "--seeds",
            str(seeds),
            "--model",
            GENERATOR,
            "--judge",
            JUDGE,
            "--judge-samples",
            "1",
            "--max-cycles",
            "2",
            "--dry-run",
        ]
    )
    assert code == 0
    assert "probe_calls:" in capsys.readouterr().out
    help_code = pytest.raises(SystemExit)
    with help_code as top:
        main(["--help"])
    assert top.value.code == 0
    assert "transmit" in capsys.readouterr().out
    with pytest.raises(SystemExit) as analyze_help:
        main(["analyze", "--help"])
    assert analyze_help.value.code == 0
    assert "--transmission" in capsys.readouterr().out


def test_fixed_schedule_and_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seeds = _experiment_file(tmp_path / "handoff.toml")
    settings = _settings(
        tmp_path,
        seeds,
        condition=[f"fixed:{GENERATOR}"],
        repeats=2,
        max_cycles=1,
    )
    finished = execute_experiment(settings, yes=True, transport=_transport())
    variants = read_variants(finished.directory)
    assert len(variants) == 4
    manifest = read_experiment(finished.directory)
    assert manifest.repeats == 2
    phases = {row.phase for row in read_probes(finished.directory)}
    assert "seed" in phases
    assert "a2q" in phases


def test_provider_failure_is_censored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seeds = _experiment_file(tmp_path / "handoff.toml")
    settings = _settings(tmp_path, seeds)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json=catalog_body())
        loaded: object = json.loads(request.content.decode())
        payload = loaded if isinstance(loaded, dict) else {}
        if _schema_name(payload) == "probe_answer":
            return httpx2.Response(400, json={"error": {"message": "no"}})
        user = _user_text(payload)
        model = payload.get("model")
        served = model if isinstance(model, str) else GENERATOR
        if _schema_name(payload) is not None:
            return _reply(judge_text(user, score=9), served)
        return _reply(_transform(user, "preserve", 1), served)

    finished = execute_experiment(
        settings, yes=True, transport=httpx2.MockTransport(handler)
    )
    probes = read_probes(finished.directory)
    assert probes
    assert all(row.outcome == ProbeOutcome.failed for row in probes)
    report = analyze_experiment(finished.directory)
    assert "failed" in report
    table = (finished.directory / "transmission.tsv").read_text(encoding="utf-8")
    assert "failed" in table.splitlines()[0]


def test_cli_analyze_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seeds = _experiment_file(tmp_path / "handoff.toml")
    settings = _settings(tmp_path, seeds)
    finished = execute_experiment(settings, yes=True, transport=_transport())
    monkeypatch.chdir(tmp_path)
    code = main(
        [
            "analyze",
            str(finished.directory),
            "--transmission",
            "--out",
            str(tmp_path / "report"),
        ]
    )
    assert code == 0
    assert "transmission" in capsys.readouterr().out
    export_code = main(["export", str(finished.directory)])
    assert export_code == 0
    assert "receiver_condition" in capsys.readouterr().out
    ordinary = main(["analyze", str(finished.directory)])
    assert ordinary == 2
