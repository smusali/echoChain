from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from echochain.coercion import ConfigError
from echochain.settings import (
    Settings,
    resolve_settings,
    settings_from_payload,
    settings_payload,
)


@given(
    st.builds(
        Settings,
        budget=st.none() | st.floats(min_value=0, max_value=1000),
        sampling_seed=st.none() | st.integers(min_value=1, max_value=2**31 - 1),
    )
)
def test_batch_settings_round_trip(settings: Settings) -> None:
    assert settings_from_payload(settings_payload(settings), source="batch") == settings


def test_required_batch_setting_rejects_null() -> None:
    payload = settings_payload(Settings())
    payload["max_cycles"] = None
    with pytest.raises(ConfigError, match="max_cycles"):
        settings_from_payload(payload, source="batch")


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
