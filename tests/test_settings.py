from __future__ import annotations

from pathlib import Path

import pytest

from echochain.coercion import ConfigError
from echochain.settings import (
    MissingAPIKeyError,
    default_settings,
    load_api_key,
    resolve_settings,
    settings_from_payload,
    settings_payload,
)


def test_precedence_int_float_list_path_pins_and_start(tmp_path: Path) -> None:
    config = tmp_path / "echochain.toml"
    config.write_text(
        "\n".join(
            (
                "max_cycles = 4",
                "temperature = 0.2",
                'models = ["file/model"]',
                'out = "from-file"',
                'seed = "from-file"',
                "",
                '[providers."file/model"]',
                'order = ["file-provider"]',
                "allow_fallbacks = false",
            )
        ),
        encoding="utf-8",
    )
    env = {
        "ECHOCHAIN_MAX_CYCLES": "5",
        "ECHOCHAIN_TEMPERATURE": "0.4",
        "ECHOCHAIN_MODELS": "env/model",
        "ECHOCHAIN_OUT": "from-env",
        "ECHOCHAIN_PROVIDERS": "env/model=env-provider|true",
    }
    flags = {
        "max_cycles": 6,
        "temperature": 0.6,
        "models": ["flag/model"],
        "out": tmp_path / "from-flag",
        "providers": "flag/model=flag-provider|false",
        "start": "inline seed",
    }
    chosen = resolve_settings(config=config, environ=env, overrides=flags)
    assert chosen.max_cycles == 6
    assert chosen.temperature == 0.6
    assert chosen.models == ("flag/model",)
    assert chosen.out == tmp_path / "from-flag"
    assert chosen.providers[0][0] == "flag/model"
    assert chosen.providers[0][1].order == ("flag-provider",)
    assert chosen.start == "inline seed"
    assert chosen.seed is None


def test_start_rejects_a_seed_selector(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="provide one of start or seed"):
        resolve_settings(
            overrides={"start": "text", "seed": "redis-epoll"},
            environ={},
        )


def test_shared_family_is_rejected() -> None:
    with pytest.raises(ConfigError, match="shares a family"):
        resolve_settings(
            overrides={"models": ["openai/a"], "judge": ["openai/b"]},
            environ={},
        )


def test_settings_payload_round_trip() -> None:
    defaults = default_settings()
    restored = settings_from_payload(settings_payload(defaults), source="payload")
    assert restored == defaults
    chosen = resolve_settings(
        overrides={
            "models": ["vendor-a/model"],
            "judge": ["vendor-b/judge"],
            "budget": 1.5,
            "sampling_seed": 7,
            "start": "inline seed",
        },
        environ={},
    )
    again = settings_from_payload(settings_payload(chosen), source="payload")
    assert again == chosen


def test_stop_score_seed_and_samples_stay_in_range() -> None:
    with pytest.raises(ConfigError, match="stop_score must be at least"):
        resolve_settings(overrides={"stop_score": -3}, environ={})
    with pytest.raises(ConfigError, match="stop_score is above the allowed maximum"):
        resolve_settings(overrides={"stop_score": 50}, environ={})
    with pytest.raises(ConfigError, match="sampling_seed is above the allowed maximum"):
        resolve_settings(
            overrides={"sampling_seed": 99999999999999999999},
            environ={},
        )
    with pytest.raises(ConfigError, match="judge_samples is above the allowed maximum"):
        resolve_settings(overrides={"judge_samples": 101}, environ={})


def test_dotenv_strips_an_unquoted_comment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    path = tmp_path / ".env"
    path.write_text(
        "OPENROUTER_API_KEY=sk-or-v1-abc123  # personal key\n",
        encoding="utf-8",
    )
    assert load_api_key(path) == "sk-or-v1-abc123"
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    path.write_text(
        "OPENROUTER_API_KEY=  # paste your key here\n",
        encoding="utf-8",
    )
    with pytest.raises(MissingAPIKeyError):
        load_api_key(path)
