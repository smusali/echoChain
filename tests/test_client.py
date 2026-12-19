from __future__ import annotations

import logging
from pathlib import Path

import httpx2
import pytest
from tests.conftest import GENERATOR, JUDGE, catalog_body, settings_for, transport

from echochain.client import (
    ModelCatalogError,
    ModelUnavailableError,
    OpenRouterClient,
    check_models,
    fetch_catalog,
    parse_catalog,
)
from echochain.settings import default_settings


def test_catalog_and_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    gate, calls = transport()
    settings = default_settings()
    catalog = fetch_catalog("test-key", settings=settings, client=_client(gate))
    check_models(catalog, (GENERATOR, JUDGE))
    with pytest.raises(ModelUnavailableError):
        check_models(catalog, ("missing/model",))
    with OpenRouterClient("test-key", settings=settings, transport=gate) as client:
        reply = client.chat(GENERATOR, [{"role": "user", "content": "seed"}], 0.0)
    assert reply.text.startswith("Redis")
    assert calls() == 1


def test_catalog_skips_unrelated_errors_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    payload = catalog_body()
    entries = payload["data"]
    assert isinstance(entries, list)
    entries.extend(
        [
            None,
            {},
            {"id": "other/missing"},
            {"id": "other/invalid", "supported_parameters": [1]},
        ]
    )
    gate = httpx2.MockTransport(lambda _: httpx2.Response(200, json=payload))
    with (
        caplog.at_level(logging.DEBUG, logger="echochain.catalog"),
        _client(gate) as client,
    ):
        catalog = fetch_catalog(
            "test-key", settings=settings_for(tmp_path), client=client
        )
    check_models(catalog, (GENERATOR, JUDGE))
    assert set(catalog) == {GENERATOR, JUDGE}
    logs = [r.message for r in caplog.records if r.name == "echochain.catalog"]
    assert logs == ["Skipped 4 malformed model catalog entries"]


@pytest.mark.parametrize("model_id", [GENERATOR, JUDGE])
def test_catalog_rejects_malformed_configured_model(
    tmp_path: Path, model_id: str
) -> None:
    payload = {"data": [{"id": model_id, "supported_parameters": [1]}]}
    gate = httpx2.MockTransport(lambda _: httpx2.Response(200, json=payload))
    with _client(gate) as client, pytest.raises(ModelCatalogError, match=model_id):
        fetch_catalog("test-key", settings=settings_for(tmp_path), client=client)


def test_parse_catalog_without_settings_remains_strict() -> None:
    with pytest.raises(ModelCatalogError, match="missing id"):
        parse_catalog({"data": [{}]})


def _client(gate: httpx2.BaseTransport) -> httpx2.Client:
    return httpx2.Client(transport=gate)
