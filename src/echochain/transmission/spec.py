from __future__ import annotations

import itertools
import json
import os
import re
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, TypeVar

from jinja2 import Environment, StrictUndefined, Template
from pydantic import BaseModel, ConfigDict

from echochain.records import RunStatus, TerminationReason
from echochain.settings import redact

SCORER_VERSION = "1"
EXPERIMENT_SCHEMA = "1"
VARIANT_CAP = 64
_SWAP_MIN = 2
CONTROL_NAMES = ("full-source", "no-message", "swapped-message")
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_ENV = Environment(undefined=StrictUndefined, autoescape=False)  # noqa: S701
_T = TypeVar("_T", bound=BaseModel)


class SpecError(RuntimeError):
    pass


class ProbeOutcome(StrEnum):
    correct = "correct"
    incorrect = "incorrect"
    abstain = "abstain"
    malformed = "malformed"
    missing = "missing"
    failed = "failed"


Scenario = Literal["controlled", "knowledge-conflict"]
VariableType = Literal["integer", "number", "categorical", "boolean", "temporal"]
InformationType = Literal[
    "number",
    "temporal",
    "relation",
    "negation",
    "condition",
    "exception",
    "uncertainty",
    "task_state",
    "logic",
]
ScorerName = Literal[
    "exact_integer",
    "exact_number",
    "exact_categorical",
    "exact_boolean",
    "structured",
    "temporal",
    "semantic",
]
ControlName = Literal["full-source", "no-message", "swapped-message"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")  # noqa: V107


class ExperimentManifest(_Model):
    schema_version: str
    status: RunStatus
    experiment_id: str
    version: str
    python: str
    os: str
    seeds_path: str
    seed_ids: list[str]
    conditions: list[str]
    repeats: int
    models: list[str]
    judge: list[str]
    receiver_models: list[str]
    served_models: list[str]
    temperatures_transform: float
    temperatures_judge: float
    temperatures_receiver: float
    top_p: float
    sampling_seed: int | None
    max_cycles: int
    max_tokens: int
    stop_score: float
    stop_consecutive: int
    probe_every: int
    scorer_version: str
    controls: list[str]
    budget: float | None
    spent: float
    prompt_tokens: int
    completion_tokens: int
    cost: float
    cost_estimated: bool
    started_at: str
    ended_at: str | None
    termination_reason: TerminationReason | None
    error: str | None
    completed_chains: list[str]
    completed_probes: list[str]
    chain_dirs: dict[str, str]


class VariantRecord(_Model):
    experiment_id: str
    group_id: str
    variant_id: str
    scenario: str
    domain: str
    values: dict[str, str]
    text: str
    answers: dict[str, str]
    condition: str
    repeat_index: int
    chain_dir: str | None
    run_id: str | None


class ProbeRecord(_Model):
    experiment_id: str
    group_id: str
    variant_id: str
    condition: str
    schedule: str
    repeat_index: int
    step: int
    phase: str
    probe_id: str
    information: str
    scorer: str
    receiver: str
    served_model: str
    provider: str | None
    receiver_condition: str
    message: str
    question: str
    prompt: str
    reply: str
    status: str | None
    value: str | None
    outcome: ProbeOutcome
    expected: str
    donor_variant_id: str | None
    donor_expected: str | None
    substituted_outcome: ProbeOutcome | None
    prompt_tokens: int
    completion_tokens: int
    cost: float
    cost_estimated: bool
    generation_id: str
    sampling_seed: int | None
    timestamp: str
    error: str | None


class ControlRecord(_Model):
    experiment_id: str
    group_id: str
    variant_id: str
    condition: str
    repeat_index: int
    step: int
    probe_id: str
    receiver: str
    receiver_condition: str
    outcome: ProbeOutcome
    substituted_outcome: ProbeOutcome | None


@dataclass(frozen=True)
class Variable:
    id: str
    type: VariableType
    information: InformationType
    values: tuple[str, ...]


@dataclass(frozen=True)
class Probe:
    id: str
    question: str
    answer: str
    scorer: ScorerName
    information: InformationType


@dataclass(frozen=True)
class SeedGroup:
    id: str
    domain: str
    scenario: Scenario
    text: str
    variables: tuple[Variable, ...]
    probes: tuple[Probe, ...]


@dataclass(frozen=True)
class TransmissionConfig:
    controls: tuple[ControlName, ...]
    probe_every: int
    receiver_models: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentSpec:
    path: Path
    seeds: tuple[SeedGroup, ...]
    transmission: TransmissionConfig


@dataclass(frozen=True)
class Variant:
    group_id: str
    variant_id: str
    scenario: Scenario
    domain: str
    values: dict[str, str]
    text: str
    answers: dict[str, str]
    information: dict[str, InformationType]


def load_experiment(path: Path, seed_id: str | None = None) -> ExperimentSpec:
    """Load and validate an experiment file.

    Args:
        path: TOML experiment file.
        seed_id: Optional seed group to keep.

    Returns:
        The validated experiment specification.
    """
    if not path.is_file():
        raise SpecError(f"experiment file was not found: {path}")
    try:
        parsed: object = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SpecError("experiment file is not valid TOML") from exc
    payload = _object(parsed, "experiment file")
    raw_seeds = payload.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise SpecError("experiment file has no seeds")
    seeds = tuple(_seed(item) for item in raw_seeds)
    ids = [seed.id for seed in seeds]
    if len(ids) != len(set(ids)):
        raise SpecError("seed ids are not unique")
    if seed_id is not None:
        seeds = tuple(seed for seed in seeds if seed.id == seed_id)
        if len(seeds) != 1:
            raise SpecError(f"unknown seed: {seed_id}")
    transmission = _transmission(payload.get("transmission"))
    spec = ExperimentSpec(path=path, seeds=seeds, transmission=transmission)
    for seed in spec.seeds:
        expand_variants(seed, transmission)
    return spec


def expand_variants(
    seed: SeedGroup, transmission: TransmissionConfig
) -> tuple[Variant, ...]:
    """Expand one seed group into rendered variants.

    Args:
        seed: Seed group with variables and probes.
        transmission: Experiment controls used during validation.

    Returns:
        Rendered variants in cartesian product order.
    """
    names = tuple(variable.id for variable in seed.variables)
    product = itertools.product(*(variable.values for variable in seed.variables))
    variants: list[Variant] = []
    for combo in product:
        values = dict(zip(names, combo, strict=True))
        text = render_template(seed.text, values)
        answers = {
            probe.id: render_template(probe.answer, values) for probe in seed.probes
        }
        variant_id = _variant_id(seed.id, values)
        variants.append(
            Variant(
                group_id=seed.id,
                variant_id=variant_id,
                scenario=seed.scenario,
                domain=seed.domain,
                values=values,
                text=text,
                answers=answers,
                information={probe.id: probe.information for probe in seed.probes},
            )
        )
    if not variants:
        raise SpecError(f"{seed.id} produced no variants")
    if len(variants) > VARIANT_CAP:
        raise SpecError(f"{seed.id} exceeds the variant cap of {VARIANT_CAP}")
    if "swapped-message" in transmission.controls and len(variants) < _SWAP_MIN:
        raise SpecError(f"{seed.id} needs at least two variants for swapped-message")
    for probe in seed.probes:
        _unique_answers(seed.id, probe, variants)
    return tuple(variants)


def _unique_answers(seed_id: str, probe: Probe, variants: Sequence[Variant]) -> None:
    names = _placeholders(probe.answer)
    by_values: dict[tuple[str, ...], str] = {}
    by_answer: dict[str, tuple[str, ...]] = {}
    for variant in variants:
        key = tuple(variant.values[name] for name in names)
        rendered = variant.answers[probe.id]
        previous = by_values.get(key)
        if previous is not None and previous != rendered:
            raise SpecError(f"{seed_id} probe {probe.id} answers are not unique")
        by_values[key] = rendered
        prior = by_answer.get(rendered)
        if prior is not None and prior != key:
            raise SpecError(f"{seed_id} probe {probe.id} answers are not unique")
        by_answer[rendered] = key


def render_template(template: str, values: Mapping[str, str]) -> str:
    compiled: Template = _ENV.from_string(template)
    rendered: object = compiled.render(**values)
    if not isinstance(rendered, str):
        raise SpecError("template render did not return text")
    return rendered


def probed_steps(max_cycles: int, probe_every: int) -> tuple[int, ...]:
    steps = [0]
    for step in range(1, max_cycles + 1):
        if step % probe_every == 0 or step == max_cycles:
            steps.append(step)
    return tuple(steps)


def cell_key(group_id: str, variant_id: str, condition: str, repeat_index: int) -> str:
    return f"{group_id}|{variant_id}|{condition}|{repeat_index}"


def probe_key(
    cell: str,
    step: int,
    probe_id: str,
    receiver: str,
    receiver_condition: str,
) -> str:
    return f"{cell}|{step}|{probe_id}|{receiver}|{receiver_condition}"


def make_experiment_dir(root: Path) -> tuple[Path, str]:
    experiment_id = str(uuid.uuid4())
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = root.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{stamp}_{experiment_id}"
    path.mkdir(exist_ok=False)
    if path.resolve().parent != destination:
        raise OSError("experiment directory escapes the output root")
    (path / "chains").mkdir()
    return path, experiment_id


def read_experiment(directory: Path) -> ExperimentManifest:
    path = directory / "experiment.json"
    if not path.is_file():
        raise SpecError("experiment.json was not found")
    manifest = ExperimentManifest.model_validate_json(path.read_text(encoding="utf-8"))
    if manifest.schema_version != EXPERIMENT_SCHEMA:
        raise SpecError(f"unsupported experiment schema {manifest.schema_version}")
    if manifest.scorer_version != SCORER_VERSION:
        raise SpecError(f"unsupported scorer version {manifest.scorer_version}")
    if not manifest.python or not manifest.started_at or not manifest.seed_ids:
        raise SpecError("experiment.json is missing stored experiment metadata")
    if manifest.status == RunStatus.running:
        if manifest.ended_at is not None:
            raise SpecError("running experiment has an end time")
    elif manifest.ended_at is None:
        raise SpecError("stopped experiment has no end time")
    return manifest


def write_experiment(directory: Path, manifest: ExperimentManifest) -> None:
    _atomic(directory / "experiment.json", _dumps(manifest))


def read_variants(directory: Path) -> tuple[VariantRecord, ...]:
    return _read_jsonl(directory / "variants.jsonl", VariantRecord)


def read_probes(directory: Path) -> tuple[ProbeRecord, ...]:
    rows = _read_jsonl(directory / "probes.jsonl", ProbeRecord)
    for row in rows:
        if not row.timestamp:
            raise SpecError("probes.jsonl is missing a timestamp")
        if row.receiver_condition == "swapped-message" and not row.donor_variant_id:
            raise SpecError("swapped-message probe is missing a donor variant")
    return rows


def append_jsonl(path: Path, model: BaseModel) -> None:
    payload = redact_payload(model.model_dump(mode="json"))
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def rewrite_jsonl(path: Path, rows: Sequence[BaseModel]) -> None:
    lines = [
        json.dumps(redact_payload(row.model_dump(mode="json")), ensure_ascii=False)
        for row in rows
    ]
    text = "".join(f"{line}\n" for line in lines)
    _atomic_text(path, text)


def _seed(value: object) -> SeedGroup:
    fields = _object(value, "seed")
    seed_id = _require_str(fields.get("id"), "seed is missing id")
    domain = _require_str(fields.get("domain"), f"{seed_id} is missing domain")
    text = _require_str(fields.get("text"), f"{seed_id} is missing text")
    scenario = _scenario(fields.get("scenario", "controlled"), seed_id)
    variables = _variables(seed_id, fields.get("variables"))
    probes = _probes(seed_id, fields.get("probes"), variables)
    _check_placeholders(seed_id, text, variables)
    return SeedGroup(
        id=seed_id,
        domain=domain,
        scenario=scenario,
        text=text,
        variables=variables,
        probes=probes,
    )


def _variables(seed_id: str, value: object) -> tuple[Variable, ...]:
    if not isinstance(value, list) or not value:
        raise SpecError(f"{seed_id} has no variables")
    variables: list[Variable] = []
    for item in value:
        fields = _object(item, f"{seed_id} variable")
        variable_id = _require_str(
            fields.get("id"), f"{seed_id} variable is missing id"
        )
        kind = _variable_type(fields.get("type"), seed_id, variable_id)
        information = _information(
            fields.get("information", _default_information(kind)),
            f"{seed_id} variable {variable_id}",
        )
        raw_values = fields.get("values")
        if not isinstance(raw_values, list) or not raw_values:
            raise SpecError(f"{seed_id} variable {variable_id} has no values")
        values = tuple(_canonical_value(kind, item) for item in raw_values)
        if len(values) != len(set(values)):
            raise SpecError(f"{seed_id} variable {variable_id} values are not unique")
        variables.append(
            Variable(
                id=variable_id,
                type=kind,
                information=information,
                values=values,
            )
        )
    ids = [variable.id for variable in variables]
    if len(ids) != len(set(ids)):
        raise SpecError(f"{seed_id} variable ids are not unique")
    return tuple(variables)


def _probes(
    seed_id: str, value: object, variables: Sequence[Variable]
) -> tuple[Probe, ...]:
    if not isinstance(value, list) or not value:
        raise SpecError(f"{seed_id} has no probes")
    known = {variable.id: variable.information for variable in variables}
    probes: list[Probe] = []
    for item in value:
        fields = _object(item, f"{seed_id} probe")
        probe_id = _require_str(fields.get("id"), f"{seed_id} probe is missing id")
        question = _require_str(
            fields.get("question"), f"{seed_id} probe {probe_id} is missing question"
        )
        if _PLACEHOLDER.search(question) is not None:
            raise SpecError(f"{seed_id} probe {probe_id} question cannot use templates")
        answer = _require_str(
            fields.get("answer"), f"{seed_id} probe {probe_id} is missing answer"
        )
        scorer = _scorer(fields.get("scorer"), seed_id, probe_id)
        names = _placeholders(answer)
        if not names:
            raise SpecError(f"{seed_id} probe {probe_id} answer has no variables")
        missing = [name for name in names if name not in known]
        if missing:
            raise SpecError(f"{seed_id} probe {probe_id} answer has unknown variables")
        information = _information(
            fields.get("information", known[names[0]]),
            f"{seed_id} probe {probe_id}",
        )
        probes.append(
            Probe(
                id=probe_id,
                question=question,
                answer=answer,
                scorer=scorer,
                information=information,
            )
        )
    ids = [probe.id for probe in probes]
    if len(ids) != len(set(ids)):
        raise SpecError(f"{seed_id} probe ids are not unique")
    return tuple(probes)


def _transmission(value: object) -> TransmissionConfig:
    fields = _object(value, "transmission")
    raw_controls = fields.get("controls", list(CONTROL_NAMES))
    if not isinstance(raw_controls, list) or not raw_controls:
        raise SpecError("transmission controls must be a list")
    controls: list[ControlName] = []
    for item in raw_controls:
        controls.append(_control(item))
    if len(controls) != len(set(controls)):
        raise SpecError("transmission controls are not unique")
    probe_every = fields.get("probe_every", 1)
    if isinstance(probe_every, bool) or not isinstance(probe_every, int):
        raise SpecError("probe_every must be an integer")
    if probe_every < 1:
        raise SpecError("probe_every must be at least 1")
    raw_receivers = fields.get("receiver_models")
    if not isinstance(raw_receivers, list) or not raw_receivers:
        raise SpecError("transmission receiver_models must be a list")
    receivers: list[str] = []
    for item in raw_receivers:
        receivers.append(_require_str(item, "receiver model is missing"))
    if len(receivers) != len(set(receivers)):
        raise SpecError("receiver models are not unique")
    return TransmissionConfig(
        controls=tuple(controls),
        probe_every=probe_every,
        receiver_models=tuple(receivers),
    )


def _check_placeholders(seed_id: str, text: str, variables: Sequence[Variable]) -> None:
    known = {variable.id for variable in variables}
    names = _placeholders(text)
    if not names:
        raise SpecError(f"{seed_id} text has no variables")
    missing = [name for name in names if name not in known]
    if missing:
        raise SpecError(f"{seed_id} text has unknown variables")
    unused = [variable.id for variable in variables if variable.id not in names]
    if unused:
        raise SpecError(f"{seed_id} has unused variables")


def _placeholders(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_PLACEHOLDER.findall(text)))


def _scenario(value: object, seed_id: str) -> Scenario:
    if value == "controlled":
        return "controlled"
    if value == "knowledge-conflict":
        return "knowledge-conflict"
    raise SpecError(f"{seed_id} scenario is not allowed")


def _variable_type(value: object, seed_id: str, variable_id: str) -> VariableType:
    if value == "integer":
        return "integer"
    if value == "number":
        return "number"
    if value == "categorical":
        return "categorical"
    if value == "boolean":
        return "boolean"
    if value == "temporal":
        return "temporal"
    raise SpecError(f"{seed_id} variable {variable_id} type is not allowed")


def _information(value: object, label: str) -> InformationType:
    if value == "number":
        return "number"
    if value == "temporal":
        return "temporal"
    if value == "relation":
        return "relation"
    if value == "negation":
        return "negation"
    if value == "condition":
        return "condition"
    if value == "exception":
        return "exception"
    if value == "uncertainty":
        return "uncertainty"
    if value == "task_state":
        return "task_state"
    if value == "logic":
        return "logic"
    raise SpecError(f"{label} information is not allowed")


def _scorer(value: object, seed_id: str, probe_id: str) -> ScorerName:
    if value == "exact_integer":
        return "exact_integer"
    if value == "exact_number":
        return "exact_number"
    if value == "exact_categorical":
        return "exact_categorical"
    if value == "exact_boolean":
        return "exact_boolean"
    if value == "structured":
        return "structured"
    if value == "temporal":
        return "temporal"
    if value == "semantic":
        return "semantic"
    raise SpecError(f"{seed_id} probe {probe_id} scorer is not allowed")


def _control(value: object) -> ControlName:
    if value == "full-source":
        return "full-source"
    if value == "no-message":
        return "no-message"
    if value == "swapped-message":
        return "swapped-message"
    raise SpecError(f"unknown control: {value}")


def _canonical_value(kind: str, value: object) -> str:
    if kind == "boolean":
        if isinstance(value, bool):
            return "true" if value else "false"
        raise SpecError("boolean values must be true or false")
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SpecError("integer values must be integers")
        return str(value)
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SpecError("number values must be numbers")
        return str(value)
    if not isinstance(value, str) or value.strip() == "":
        raise SpecError(f"{kind} values must be non-empty strings")
    return value.strip()


def _default_information(kind: str) -> InformationType:
    if kind in {"integer", "number"}:
        return "number"
    if kind == "temporal":
        return "temporal"
    if kind == "boolean":
        return "logic"
    return "relation"


def _variant_id(group_id: str, values: Mapping[str, str]) -> str:
    parts = [f"{key}={values[key]}" for key in values]
    return f"{group_id}:{','.join(parts)}"


def _require_str(value: object, message: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise SpecError(message)
    return value.strip()


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise SpecError(f"{label} is not an object")
    mapped: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise SpecError(f"{label} has a non-string key")
        mapped[key] = item
    return mapped


def _read_jsonl(path: Path, model: type[_T]) -> tuple[_T, ...]:
    if not path.is_file():
        return ()
    rows: list[_T] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() == "":
            continue
        try:
            rows.append(model.model_validate_json(line))
        except ValueError as exc:
            raise SpecError(f"{path.name}:{number} is not a record") from exc
    return tuple(rows)


def _dumps(model: BaseModel) -> str:
    payload = redact_payload(model.model_dump(mode="json"))
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def redact_payload(value: object) -> object:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, dict):
        return {str(key): redact_payload(item) for key, item in value.items()}
    return value
