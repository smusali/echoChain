from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import httpx2

from echochain.settings import Settings, redact, request_headers

if TYPE_CHECKING:
    from echochain.client import ModelRecord

_CATALOG_TIMEOUT_SECONDS = 10.0


def check_models(
    catalog: Mapping[str, ModelRecord],
    model_ids: Sequence[str],
    *,
    required: Sequence[str] | None = None,
) -> None:
    from echochain.client import REQUIRED_PARAMETERS, ModelRecord, ModelUnavailableError

    names = REQUIRED_PARAMETERS if required is None else required
    for model_id in model_ids:
        record = catalog.get(model_id)
        if not isinstance(record, ModelRecord):
            raise ModelUnavailableError(f"{model_id} is not in the OpenRouter catalog")
        missing = [name for name in names if name not in record.parameters]
        if missing:
            joined = ", ".join(missing)
            raise ModelUnavailableError(f"{model_id} does not support {joined}")


def parse_catalog(
    payload: Mapping[str, object], *, configured: Collection[str] | None = None
) -> dict[str, ModelRecord]:
    """Validate all entries unless the caller specifies which models it needs."""
    from echochain.client import ModelCatalogError

    raw_models = payload.get("data")
    if not isinstance(raw_models, list):
        raise ModelCatalogError("model catalog is missing data")
    records: dict[str, ModelRecord] = {}
    skipped = 0
    for entry in raw_models:
        try:
            record = _parse_entry(entry)
        except ModelCatalogError:
            model_id = entry.get("id") if isinstance(entry, dict) else None
            if configured is None or (
                isinstance(model_id, str) and model_id in configured
            ):
                raise
            skipped += 1
            continue
        records[record.model_id] = record
    if skipped:
        logging.getLogger(__name__).debug(
            "Skipped %d malformed model catalog entries", skipped
        )
    return records


def _parse_entry(entry: object) -> ModelRecord:
    from echochain.client import ModelCatalogError, ModelRecord

    fields = _mapping(entry, "model catalog entry")
    model_id = fields.get("id")
    if not isinstance(model_id, str) or model_id == "":
        raise ModelCatalogError("model catalog entry is missing id")
    return ModelRecord(
        model_id=model_id,
        parameters=_parameter_names(fields.get("supported_parameters"), model_id),
        prompt_price=_price(fields.get("pricing"), "prompt"),
        completion_price=_price(fields.get("pricing"), "completion"),
        request_price=_price(fields.get("pricing"), "request"),
    )


def fetch_catalog(
    api_key: str,
    *,
    settings: Settings,
    client: httpx2.Client | None = None,
) -> dict[str, ModelRecord]:
    from echochain.client import ModelCatalogError

    owns = client is None
    http = httpx2.Client(timeout=_CATALOG_TIMEOUT_SECONDS) if client is None else client
    loaded: object
    try:
        try:
            response = http.get(
                f"{settings.base_url.rstrip('/')}/models",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                    **request_headers(settings),
                },
            )
            response.raise_for_status()
            loaded = response.json()
        except httpx2.HTTPError as exc:
            raise ModelCatalogError(redact(str(exc))) from exc
    finally:
        if owns:
            http.close()
    return parse_catalog(
        _mapping(loaded, "model catalog"),
        configured=(*settings.models, *settings.judge),
    )


def _mapping(value: object, label: str) -> dict[str, object]:
    from echochain.client import ModelCatalogError

    if not isinstance(value, dict):
        raise ModelCatalogError(f"{label} is not an object")
    mapped: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ModelCatalogError(f"{label} has a non-string key")
        mapped[key] = item
    return mapped


def _price(value: object, side: str) -> float | None:
    if not isinstance(value, dict):
        return None
    raw = value.get(side)
    if isinstance(raw, str):
        try:
            return float(raw)
        except ValueError:
            return None
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    return float(raw)


def _parameter_names(value: object, model_id: str) -> frozenset[str]:
    from echochain.client import ModelCatalogError

    if not isinstance(value, list):
        raise ModelCatalogError(f"{model_id} is missing supported_parameters")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ModelCatalogError(f"{model_id} has a non-string parameter")
        names.append(item)
    return frozenset(names)
