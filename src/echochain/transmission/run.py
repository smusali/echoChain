from __future__ import annotations

import json
import platform
import random
import secrets
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

import httpx2
from openai.types.shared_params.response_format_json_schema import (
    JSONSchema,
    ResponseFormatJSONSchema,
)

from echochain import __version__
from echochain.baseline import TextScorer, lexical_scorer, load_scorer, require_neural
from echochain.client import (
    GenerationError,
    InsufficientCreditsError,
    ModelRecord,
    OpenRouterClient,
    ProviderCallError,
    UnknownCostError,
    check_models,
)
from echochain.cost import Work, estimate
from echochain.design import (
    Condition,
    RunSpec,
    StepNote,
    resolve_conditions,
    stop_rule_name,
)
from echochain.judge import sampling_value
from echochain.prompts import PROBE_TMPL, render_text
from echochain.records import (
    BaselinePins,
    ErrorCounts,
    Manifest,
    PanelMember,
    Row,
    RunStatus,
    Schedule,
    StopRule,
    Temperatures,
    TerminationReason,
    _closed,
    make_run_dir,
    prepare_resume,
    read_manifest,
    read_rows,
    sha256_text,
    utc_now,
)
from echochain.runner import RunError, _catalog, _drive
from echochain.settings import (
    SAMPLING_SEED_MAX,
    MissingAPIKeyError,
    Settings,
    load_api_key,
    redact,
)
from echochain.transmission.analyze import score_reply
from echochain.transmission.spec import (
    EXPERIMENT_SCHEMA,
    SCORER_VERSION,
    ControlRecord,
    ExperimentManifest,
    ExperimentSpec,
    Probe,
    ProbeOutcome,
    ProbeRecord,
    SpecError,
    Variant,
    VariantRecord,
    append_jsonl,
    cell_key,
    expand_variants,
    load_experiment,
    make_experiment_dir,
    probe_key,
    probed_steps,
    read_experiment,
    read_variants,
    rewrite_jsonl,
    write_experiment,
)

_RECEIVER_TEMPERATURE = 0.0
_TARGET_PROBE = 3
_FRAMING_TOKENS = 16


@dataclass(frozen=True)
class ExperimentFinished:
    directory: Path
    reason: TerminationReason


@dataclass(frozen=True)
class _Cell:
    variant: Variant
    condition: Condition
    repeat_index: int
    probes: tuple[Probe, ...]


def dry_run_experiment(settings: Settings) -> str:
    spec = _spec(settings)
    _require_baseline(settings)
    catalog = None
    with suppress(MissingAPIKeyError):
        catalog = _catalog(load_api_key(), settings, None)
    bound = _estimate(spec, settings, catalog)
    return _render_estimate(bound)


def execute_experiment(
    settings: Settings,
    *,
    yes: bool,
    progress: Callable[[StepNote], None] | None = None,
    transport: httpx2.BaseTransport | None = None,
    sleep: Callable[[float], None] | None = None,
) -> ExperimentFinished:
    spec = _spec(settings)
    _require_baseline(settings)
    api_key = load_api_key()
    catalog = _catalog(api_key, settings, transport)
    _check_models(catalog, settings, spec)
    bound = _estimate(spec, settings, catalog)
    _confirm(bound, settings, yes=yes)
    directory, experiment_id = make_experiment_dir(settings.out)
    sampling = settings.sampling_seed
    if sampling is None:
        sampling = secrets.randbelow(SAMPLING_SEED_MAX) + 1
    manifest = _new_manifest(experiment_id, spec, settings, sampling)
    write_experiment(directory, manifest)
    _write_variants(directory, spec, settings, experiment_id)
    return _run(
        directory,
        spec,
        settings,
        api_key,
        catalog,
        progress,
        transport,
        sleep,
    )


def resume_experiment(
    token: str,
    settings: Settings,
    *,
    progress: Callable[[StepNote], None] | None = None,
    transport: httpx2.BaseTransport | None = None,
    sleep: Callable[[float], None] | None = None,
) -> ExperimentFinished:
    directory = find_experiment(token, settings.out)
    manifest = read_experiment(directory)
    if _closed(manifest):
        raise SpecError("experiment is already finished")
    stored = Path(manifest.seeds_path)
    spec = load_experiment(stored, None)
    tuned = replace(
        settings,
        models=tuple(manifest.models),
        judge=tuple(manifest.judge),
        max_cycles=manifest.max_cycles,
        max_tokens=manifest.max_tokens,
        stop_score=manifest.stop_score,
        stop_consecutive=manifest.stop_consecutive,
        repeats=manifest.repeats,
        condition=tuple(manifest.conditions),
        sampling_seed=manifest.sampling_seed,
        top_p=manifest.top_p,
        budget=manifest.budget,
        seeds=stored,
        temperature=manifest.temperatures_transform,
        judge_temperature=manifest.temperatures_judge,
    )
    if manifest.temperatures_receiver != _RECEIVER_TEMPERATURE:
        raise SpecError("stored receiver temperature does not match this version")
    if [seed.id for seed in spec.seeds] != list(manifest.seed_ids):
        raise SpecError("stored seed ids do not match the experiment file")
    api_key = load_api_key()
    catalog = _catalog(api_key, tuned, transport)
    _check_models(catalog, tuned, spec)
    manifest.status = RunStatus.running
    if manifest.ended_at is not None:
        manifest.ended_at = None
    manifest.error = None
    manifest.termination_reason = None
    write_experiment(directory, manifest)
    return _run(
        directory,
        spec,
        tuned,
        api_key,
        catalog,
        progress,
        transport,
        sleep,
    )


def find_experiment(token: str, root: Path) -> Path:
    if token.strip() == "":
        raise RunError("experiment was not found")
    candidate = Path(token)
    if (candidate / "experiment.json").is_file():
        return candidate
    if root.is_dir():
        matches = [
            path
            for path in root.iterdir()
            if path.is_dir()
            and (path.name == token or path.name.endswith(f"_{token}"))
            and (path / "experiment.json").is_file()
        ]
        if len(matches) == 1:
            return matches[0]
    raise RunError(f"experiment {token} was not found")


def probe_response_format() -> ResponseFormatJSONSchema:
    schema: dict[str, object] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "value"],
        "properties": {
            "status": {"type": "string", "enum": ["answered", "unknown"]},
            "value": {"type": "string"},
        },
    }
    json_schema: JSONSchema = {
        "name": "probe_answer",
        "strict": True,
        "schema": schema,
    }
    return {"type": "json_schema", "json_schema": json_schema}


def render_probe(question: str, message: str | None) -> str:
    return render_text(PROBE_TMPL, question=question, message=message)


def _run(
    directory: Path,
    spec: ExperimentSpec,
    settings: Settings,
    api_key: str,
    catalog: Mapping[str, ModelRecord],
    progress: Callable[[StepNote], None] | None,
    transport: httpx2.BaseTransport | None,
    sleep: Callable[[float], None] | None,
) -> ExperimentFinished:
    manifest = read_experiment(directory)
    cells = _cells(spec, settings)
    scorer = _text_scorer(settings)
    try:
        reason = _chains(
            directory,
            manifest,
            cells,
            settings,
            api_key,
            catalog,
            scorer,
            progress,
            transport,
            sleep,
        )
        if reason in {
            TerminationReason.max_cycles,
            TerminationReason.threshold,
        }:
            reason = _probes(
                directory,
                spec,
                settings,
                api_key,
                catalog,
                transport,
                sleep,
            )
    except KeyboardInterrupt:
        _finish(directory, TerminationReason.interrupted)
        return ExperimentFinished(directory, TerminationReason.interrupted)
    except InsufficientCreditsError as exc:
        message = redact(f"{type(exc).__name__}: {exc}").splitlines()[0]
        _finish(directory, TerminationReason.insufficient_credits, message)
        return ExperimentFinished(directory, TerminationReason.insufficient_credits)
    except (ProviderCallError, UnknownCostError, GenerationError) as exc:
        message = redact(str(exc)).splitlines()[0]
        _fail(directory, TerminationReason.generation_error, message)
        return ExperimentFinished(directory, TerminationReason.generation_error)
    _finish(directory, reason)
    if reason in {TerminationReason.max_cycles, TerminationReason.threshold}:
        from echochain.transmission.analyze import analyze_experiment

        analyze_experiment(directory)
    return ExperimentFinished(directory, reason)


def _chains(
    directory: Path,
    manifest: ExperimentManifest,
    cells: Sequence[_Cell],
    settings: Settings,
    api_key: str,
    catalog: Mapping[str, ModelRecord],
    scorer: TextScorer,
    progress: Callable[[StepNote], None] | None,
    transport: httpx2.BaseTransport | None,
    sleep: Callable[[float], None] | None,
) -> TerminationReason:
    stored = {
        (row.variant_id, row.condition, row.repeat_index): row
        for row in read_variants(directory)
    }
    completed = set(manifest.completed_chains)
    last = TerminationReason.max_cycles
    for cell in cells:
        key = cell_key(
            cell.variant.group_id,
            cell.variant.variant_id,
            cell.condition.name,
            cell.repeat_index,
        )
        remaining = _remaining(settings.budget, read_experiment(directory).spent)
        if remaining is not None and remaining <= 0:
            return TerminationReason.budget_exceeded
        record = stored[
            (cell.variant.variant_id, cell.condition.name, cell.repeat_index)
        ]
        stored_chain = manifest.chain_dirs.get(key, record.chain_dir)
        if key in completed and stored_chain is not None:
            chain_dir = directory / "chains" / stored_chain
            reason = read_manifest(chain_dir).termination_reason
            if reason is None:
                reason = TerminationReason.max_cycles
            last = reason
            if _stops(reason):
                return reason
            continue
        chain_settings = replace(settings, budget=remaining)
        if record.chain_dir is None:
            reason, chain_name, started_id = _start_chain(
                directory,
                cell,
                chain_settings,
                api_key,
                catalog,
                scorer,
                progress,
                transport,
                sleep,
                manifest.sampling_seed,
            )
            run_id: str | None = started_id
        else:
            chain_dir = directory / "chains" / record.chain_dir
            reason = _resume_chain(
                chain_dir,
                chain_settings,
                api_key,
                catalog,
                scorer,
                progress,
                transport,
                sleep,
            )
            if record.chain_dir is None:
                raise SpecError("resume is missing a chain directory")
            chain_name = record.chain_dir
            run_id = record.run_id
        _store_chain(directory, cell, chain_name, run_id)
        _add_chain_cost(directory, directory / "chains" / chain_name)
        last = reason
        if _stops(reason):
            return reason
        completed.add(key)
        current = read_experiment(directory)
        current.completed_chains = sorted(completed)
        write_experiment(directory, current)
    return last


def _probes(
    directory: Path,
    spec: ExperimentSpec,
    settings: Settings,
    api_key: str,
    catalog: Mapping[str, ModelRecord],
    transport: httpx2.BaseTransport | None,
    sleep: Callable[[float], None] | None,
) -> TerminationReason:
    manifest = read_experiment(directory)
    done = set(manifest.completed_probes)
    variants = {
        (row.variant_id, row.condition, row.repeat_index): row
        for row in read_variants(directory)
    }
    groups = _groups(spec, settings)
    with OpenRouterClient(
        api_key,
        settings=settings,
        transport=transport,
        sleep=sleep,
        catalog=catalog,
    ) as client:
        for group_cells in groups:
            messages = _messages(directory, group_cells, variants)
            for cell in group_cells:
                record = variants[
                    (cell.variant.variant_id, cell.condition.name, cell.repeat_index)
                ]
                for step, phase, text in messages[cell.variant.variant_id]:
                    for probe in cell.probes:
                        for receiver in spec.transmission.receiver_models:
                            reason = _probe_cell(
                                directory,
                                client,
                                spec,
                                settings,
                                cell,
                                record,
                                probe,
                                receiver,
                                step,
                                phase,
                                text,
                                group_cells,
                                messages,
                                done,
                            )
                            if reason is not None:
                                return reason
    return TerminationReason.max_cycles


def _probe_cell(
    directory: Path,
    client: OpenRouterClient,
    spec: ExperimentSpec,
    settings: Settings,
    cell: _Cell,
    record: VariantRecord,
    probe: Probe,
    receiver: str,
    step: int,
    phase: str,
    text: str,
    group_cells: Sequence[_Cell],
    messages: Mapping[str, tuple[tuple[int, str, str], ...]],
    done: set[str],
) -> TerminationReason | None:
    conditions: list[tuple[str, str | None, str | None, str | None]] = [
        ("transmitted", text, None, None)
    ]
    if step == 0:
        if "full-source" in spec.transmission.controls:
            conditions.append(("full-source", cell.variant.text, None, None))
        if "no-message" in spec.transmission.controls:
            conditions.append(("no-message", None, None, None))
    if "swapped-message" in spec.transmission.controls:
        donor = _donor(cell, group_cells)
        donor_text = _message_at(messages[donor.variant.variant_id], step)
        conditions.append(
            (
                "swapped-message",
                donor_text,
                donor.variant.variant_id,
                donor.variant.answers[probe.id],
            )
        )
    key_base = cell_key(
        cell.variant.group_id,
        cell.variant.variant_id,
        cell.condition.name,
        cell.repeat_index,
    )
    for receiver_condition, message, donor_id, donor_expected in conditions:
        key = probe_key(key_base, step, probe.id, receiver, receiver_condition)
        if key in done:
            continue
        remaining = _remaining(settings.budget, read_experiment(directory).spent)
        if remaining is not None and remaining <= 0:
            return TerminationReason.budget_exceeded
        row = _call_receiver(
            client,
            settings,
            cell,
            record,
            probe,
            receiver,
            step,
            phase,
            receiver_condition,
            message,
            donor_id,
            donor_expected,
        )
        _store_probe(directory, row, done, key)
        current = read_experiment(directory)
        if settings.budget is not None and current.spent >= settings.budget:
            return TerminationReason.budget_exceeded
    return None


def _call_receiver(
    client: OpenRouterClient,
    settings: Settings,
    cell: _Cell,
    record: VariantRecord,
    probe: Probe,
    receiver: str,
    step: int,
    phase: str,
    receiver_condition: str,
    message: str | None,
    donor_id: str | None,
    donor_expected: str | None,
) -> ProbeRecord:
    prompt = render_probe(probe.question, message)
    seed = None
    if settings.sampling_seed is not None:
        seed = sampling_value(settings.sampling_seed, step + 1, 0, _TARGET_PROBE)
    outcome = ProbeOutcome.failed
    status = None
    value = None
    reply_text = ""
    served = receiver
    provider = None
    generation_id = ""
    prompt_tokens = 0
    completion_tokens = 0
    cost = 0.0
    estimated = False
    error = None
    try:
        reply = client.chat(
            receiver,
            [{"role": "user", "content": prompt}],
            temperature=_RECEIVER_TEMPERATURE,
            response_format=probe_response_format(),
            seed=seed,
            top_p=settings.top_p,
        )
    except (GenerationError, ProviderCallError) as exc:
        failed = _failed_call(exc, receiver)
        error = failed.error
        reply_text = failed.reply
        served = failed.served
        provider = failed.provider
        generation_id = failed.generation_id
        prompt_tokens = failed.prompt_tokens
        completion_tokens = failed.completion_tokens
        cost = failed.cost
        estimated = failed.estimated
    else:
        reply_text = reply.text
        served = reply.served_model
        provider = reply.provider
        generation_id = reply.generation_id
        prompt_tokens = reply.usage.prompt_tokens
        completion_tokens = reply.usage.completion_tokens
        cost = reply.usage.cost
        estimated = reply.usage.cost_estimated
        parsed = _parse_probe(reply.text)
        if parsed is None:
            outcome = ProbeOutcome.malformed
        else:
            status, value = parsed
            outcome = score_reply(probe.scorer, record.answers[probe.id], status, value)
        if settings.budget is not None and not reply.usage.cost_known:
            raise UnknownCostError("cost is unknown; cannot enforce --budget")
    substituted = None
    if donor_expected is not None and status is not None and value is not None:
        substituted = score_reply(probe.scorer, donor_expected, status, value)
    return ProbeRecord(
        experiment_id=record.experiment_id,
        group_id=cell.variant.group_id,
        variant_id=cell.variant.variant_id,
        condition=cell.condition.name,
        schedule=cell.condition.schedule,
        repeat_index=cell.repeat_index,
        step=step,
        phase=phase,
        probe_id=probe.id,
        information=probe.information,
        scorer=probe.scorer,
        receiver=receiver,
        served_model=served,
        provider=provider,
        receiver_condition=receiver_condition,
        message="" if message is None else message,
        question=probe.question,
        prompt=prompt,
        reply=reply_text,
        status=status,
        value=value,
        outcome=outcome,
        expected=record.answers[probe.id],
        donor_variant_id=donor_id,
        donor_expected=donor_expected,
        substituted_outcome=substituted,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost=cost,
        cost_estimated=estimated,
        generation_id=generation_id,
        sampling_seed=seed,
        timestamp=utc_now(),
        error=error,
    )


def _store_probe(directory: Path, row: ProbeRecord, done: set[str], key: str) -> None:
    append_jsonl(directory / "probes.jsonl", row)
    append_jsonl(
        directory / "controls.jsonl",
        ControlRecord(
            experiment_id=row.experiment_id,
            group_id=row.group_id,
            variant_id=row.variant_id,
            condition=row.condition,
            repeat_index=row.repeat_index,
            step=row.step,
            probe_id=row.probe_id,
            receiver=row.receiver,
            receiver_condition=row.receiver_condition,
            outcome=row.outcome,
            substituted_outcome=row.substituted_outcome,
        ),
    )
    current = read_experiment(directory)
    current.spent += row.cost
    current.cost += row.cost
    current.prompt_tokens += row.prompt_tokens
    current.completion_tokens += row.completion_tokens
    current.cost_estimated = current.cost_estimated or row.cost_estimated
    if row.served_model not in current.served_models:
        current.served_models.append(row.served_model)
    done.add(key)
    current.completed_probes = sorted(done)
    write_experiment(directory, current)


def _start_chain(
    directory: Path,
    cell: _Cell,
    settings: Settings,
    api_key: str,
    catalog: Mapping[str, ModelRecord],
    scorer: TextScorer,
    progress: Callable[[StepNote], None] | None,
    transport: httpx2.BaseTransport | None,
    sleep: Callable[[float], None] | None,
    sampling_seed: int | None,
) -> tuple[TerminationReason, str, str]:
    allocated = make_run_dir(cell.variant.text, directory / "chains")
    spec = RunSpec(
        condition=cell.condition,
        models=tuple(settings.models),
        max_cycles=settings.max_cycles,
        stop_score=settings.stop_score,
        stop_consecutive=settings.stop_consecutive,
        max_judge_error_share=settings.max_judge_error_share,
        seed_id=cell.variant.variant_id,
        budget=settings.budget,
        judge_models=tuple(settings.judge),
        judge_samples=settings.judge_samples,
        judge_temperature=settings.judge_temperature,
        top_p=settings.top_p,
        sampling_seed=sampling_seed,
        claims=(),
        on_step=progress,
    )
    pins = scorer.models()
    manifest = Manifest(
        status=RunStatus.running,
        run_id=allocated.run_id,
        slug=allocated.slug,
        version=__version__,
        python=platform.python_version(),
        os=platform.platform(),
        seed_sha256=sha256_text(cell.variant.text),
        seed_text=cell.variant.text,
        seed_id=cell.variant.variant_id,
        claims=[],
        condition=cell.condition.name,
        schedule=Schedule(name=cell.condition.schedule, models=list(settings.models)),
        requested_models=[*settings.models, *settings.judge],
        served_models=[],
        providers=[],
        temperatures=Temperatures(
            transform=cell.condition.temperature, judge=settings.judge_temperature
        ),
        top_p=settings.top_p,
        sampling_seed=sampling_seed,
        max_cycles=settings.max_cycles,
        max_tokens=settings.max_tokens,
        stop_rule=StopRule(
            name=stop_rule_name(settings.stop_consecutive),
            threshold=settings.stop_score,
            consecutive=settings.stop_consecutive,
        ),
        max_judge_error_share=settings.max_judge_error_share,
        judge_panel=[
            PanelMember(model=model, samples=settings.judge_samples)
            for model in settings.judge
        ],
        started_at=utc_now(),
        ended_at=None,
        prompt_tokens=0,
        completion_tokens=0,
        cost=0.0,
        errors=ErrorCounts(generation=0, judge=0),
        termination_reason=None,
        budget=settings.budget,
        deadline_seconds=settings.deadline_seconds,
        error=None,
        batch_id=None,
        repeat_index=cell.repeat_index,
        baseline=BaselinePins.model_validate(dict(pins)),
    )
    reason = _drive(
        allocated.directory,
        manifest,
        cell.variant.text,
        spec,
        settings,
        api_key,
        scorer,
        catalog,
        None,
        transport,
        sleep,
    )
    return reason, allocated.directory.name, allocated.run_id


def _resume_chain(
    directory: Path,
    settings: Settings,
    api_key: str,
    catalog: Mapping[str, ModelRecord],
    scorer: TextScorer,
    progress: Callable[[StepNote], None] | None,
    transport: httpx2.BaseTransport | None,
    sleep: Callable[[float], None] | None,
) -> TerminationReason:
    state = prepare_resume(directory)
    manifest = state.manifest
    condition = Condition(
        manifest.condition,
        manifest.schedule.name,
        "identity" if manifest.condition == "identity" else "telephone",
        manifest.temperatures.transform,
    )
    if manifest.condition == "paraphrase":
        condition = Condition(
            manifest.condition,
            manifest.schedule.name,
            "paraphrase",
            manifest.temperatures.transform,
        )
    spec = RunSpec(
        condition=condition,
        models=tuple(manifest.schedule.models),
        max_cycles=manifest.max_cycles,
        stop_score=manifest.stop_rule.threshold,
        stop_consecutive=manifest.stop_rule.consecutive,
        max_judge_error_share=manifest.max_judge_error_share,
        seed_id=manifest.seed_id,
        budget=settings.budget,
        judge_models=tuple(member.model for member in manifest.judge_panel),
        judge_samples=manifest.judge_panel[0].samples,
        judge_temperature=manifest.temperatures.judge,
        top_p=manifest.top_p,
        sampling_seed=manifest.sampling_seed,
        claims=(),
        on_step=progress,
        start_step=state.next_step,
        opening_text=state.current,
        spent=state.spent,
        previous_answer=_previous(state.rows),
    )
    return _drive(
        directory,
        state.manifest,
        state.seed,
        spec,
        settings,
        api_key,
        scorer,
        catalog,
        state.rows,
        transport,
        sleep,
    )


def _write_variants(
    directory: Path,
    spec: ExperimentSpec,
    settings: Settings,
    experiment_id: str,
) -> None:
    path = directory / "variants.jsonl"
    path.write_text("", encoding="utf-8")
    for cell in _cells(spec, settings):
        append_jsonl(
            path,
            VariantRecord(
                experiment_id=experiment_id,
                group_id=cell.variant.group_id,
                variant_id=cell.variant.variant_id,
                scenario=cell.variant.scenario,
                domain=cell.variant.domain,
                values=cell.variant.values,
                text=cell.variant.text,
                answers=cell.variant.answers,
                condition=cell.condition.name,
                repeat_index=cell.repeat_index,
                chain_dir=None,
                run_id=None,
            ),
        )
    (directory / "probes.jsonl").write_text("", encoding="utf-8")
    (directory / "controls.jsonl").write_text("", encoding="utf-8")


def _store_chain(
    directory: Path, cell: _Cell, chain_name: str, run_id: str | None
) -> None:
    rows = []
    for row in read_variants(directory):
        if (
            row.variant_id == cell.variant.variant_id
            and row.condition == cell.condition.name
            and row.repeat_index == cell.repeat_index
        ):
            rows.append(
                row.model_copy(update={"chain_dir": chain_name, "run_id": run_id})
            )
        else:
            rows.append(row)
    rewrite_jsonl(directory / "variants.jsonl", rows)
    manifest = read_experiment(directory)
    key = cell_key(
        cell.variant.group_id,
        cell.variant.variant_id,
        cell.condition.name,
        cell.repeat_index,
    )
    manifest.chain_dirs[key] = chain_name
    write_experiment(directory, manifest)


def _add_chain_cost(experiment: Path, chain: Path) -> None:
    nested = read_manifest(chain)
    current = read_experiment(experiment)
    current.spent += nested.cost
    current.cost += nested.cost
    current.prompt_tokens += nested.prompt_tokens
    current.completion_tokens += nested.completion_tokens
    current.cost_estimated = current.cost_estimated or nested.cost_estimated
    for model in nested.served_models:
        if model not in current.served_models:
            current.served_models.append(model)
    write_experiment(experiment, current)


def _messages(
    directory: Path,
    cells: Sequence[_Cell],
    variants: Mapping[tuple[str, str, int], VariantRecord],
) -> dict[str, tuple[tuple[int, str, str], ...]]:
    found: dict[str, tuple[tuple[int, str, str], ...]] = {}
    for cell in cells:
        record = variants[
            (cell.variant.variant_id, cell.condition.name, cell.repeat_index)
        ]
        items: list[tuple[int, str, str]] = [(0, "seed", cell.variant.text)]
        if record.chain_dir is not None:
            manifest = read_experiment(directory)
            rows = read_rows(directory / "chains" / record.chain_dir)
            wanted = set(probed_steps(manifest.max_cycles, manifest.probe_every))
            last = rows[-1].step if rows else 0
            for row in rows:
                if row.step in wanted or row.step == last:
                    items.append((row.step, row.phase.value, row.output_text))
        found[cell.variant.variant_id] = tuple(items)
    return found


def _message_at(items: Sequence[tuple[int, str, str]], step: int) -> str:
    chosen = items[0][2]
    for observed, _phase, text in items:
        if observed == step:
            return text
        if observed < step:
            chosen = text
    return chosen


def _donor(cell: _Cell, group_cells: Sequence[_Cell]) -> _Cell:
    ordered = sorted(group_cells, key=lambda item: item.variant.variant_id)
    ids = [item.variant.variant_id for item in ordered]
    index = ids.index(cell.variant.variant_id)
    return ordered[(index + 1) % len(ordered)]


def _groups(spec: ExperimentSpec, settings: Settings) -> tuple[tuple[_Cell, ...], ...]:
    grouped: dict[tuple[str, str, int], list[_Cell]] = {}
    for cell in _cells(spec, settings):
        key = (cell.variant.group_id, cell.condition.name, cell.repeat_index)
        grouped.setdefault(key, []).append(cell)
    return tuple(tuple(grouped[key]) for key in grouped)


def _cells(spec: ExperimentSpec, settings: Settings) -> tuple[_Cell, ...]:
    conditions = resolve_conditions(
        settings.condition, settings.models, temperature=settings.temperature
    )
    cells: list[_Cell] = []
    probes = {seed.id: seed.probes for seed in spec.seeds}
    for seed in spec.seeds:
        variants = expand_variants(seed, spec.transmission)
        for condition in conditions:
            for repeat_index in range(settings.repeats):
                for variant in variants:
                    cells.append(
                        _Cell(variant, condition, repeat_index, probes[seed.id])
                    )
    rng = random.Random(settings.sampling_seed)  # noqa: S311
    rng.shuffle(cells)
    return tuple(cells)


def _new_manifest(
    experiment_id: str,
    spec: ExperimentSpec,
    settings: Settings,
    sampling: int,
) -> ExperimentManifest:
    return ExperimentManifest(
        schema_version=EXPERIMENT_SCHEMA,
        status=RunStatus.running,
        experiment_id=experiment_id,
        version=__version__,
        python=platform.python_version(),
        os=platform.platform(),
        seeds_path=str(spec.path.resolve()),
        seed_ids=[seed.id for seed in spec.seeds],
        conditions=list(settings.condition),
        repeats=settings.repeats,
        models=list(settings.models),
        judge=list(settings.judge),
        receiver_models=list(spec.transmission.receiver_models),
        served_models=[],
        temperatures_transform=settings.temperature,
        temperatures_judge=settings.judge_temperature,
        temperatures_receiver=_RECEIVER_TEMPERATURE,
        top_p=settings.top_p,
        sampling_seed=sampling,
        max_cycles=settings.max_cycles,
        max_tokens=settings.max_tokens,
        stop_score=settings.stop_score,
        stop_consecutive=settings.stop_consecutive,
        probe_every=spec.transmission.probe_every,
        scorer_version=SCORER_VERSION,
        controls=list(spec.transmission.controls),
        budget=settings.budget,
        spent=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        cost=0.0,
        cost_estimated=False,
        started_at=utc_now(),
        ended_at=None,
        termination_reason=None,
        error=None,
        completed_chains=[],
        completed_probes=[],
        chain_dirs={},
    )


def _estimate(
    spec: ExperimentSpec,
    settings: Settings,
    catalog: Mapping[str, ModelRecord] | None,
) -> dict[str, float | int | tuple[str, ...] | None]:
    cells = _cells(spec, settings)
    work = tuple(Work(cell.variant.text, cell.condition, ()) for cell in cells)
    chain = estimate(work, settings, catalog)
    steps = probed_steps(settings.max_cycles, spec.transmission.probe_every)
    receivers = len(spec.transmission.receiver_models)
    transmitted = 0
    controls = 0
    for seed in spec.seeds:
        count = len(expand_variants(seed, spec.transmission))
        transmitted += (
            count
            * len(settings.condition)
            * settings.repeats
            * len(steps)
            * len(seed.probes)
            * receivers
        )
        extra = 0
        if "full-source" in spec.transmission.controls:
            extra += 1
        if "no-message" in spec.transmission.controls:
            extra += 1
        if "swapped-message" in spec.transmission.controls:
            extra += len(steps)
        controls += (
            count
            * len(settings.condition)
            * settings.repeats
            * len(seed.probes)
            * receivers
            * extra
        )
    probe_calls = transmitted + controls
    tokens = chain.tokens + probe_calls * (settings.max_tokens + 64 + _FRAMING_TOKENS)
    known = chain.known
    unpriced = list(chain.unpriced)
    priced = chain.cost is not None
    for model in spec.transmission.receiver_models:
        record = None if catalog is None else catalog.get(model)
        unit = _priced(record, 64, settings.max_tokens)
        if unit is None:
            priced = False
            if model not in unpriced:
                unpriced.append(model)
        else:
            known += unit * probe_calls
    generation = sum(settings.max_cycles for _cell in cells)
    judging = chain.calls - generation
    return {
        "runs": chain.runs,
        "generation_calls": generation,
        "judge_calls": judging,
        "probe_calls": transmitted,
        "control_calls": controls,
        "calls": chain.calls + probe_calls,
        "tokens": tokens,
        "cost": known if priced else None,
        "known": known,
        "unpriced": tuple(unpriced),
    }


def _render_estimate(bound: Mapping[str, float | int | tuple[str, ...] | None]) -> str:
    cost = bound["cost"]
    known = bound["known"]
    unpriced = bound["unpriced"]
    if isinstance(cost, float):
        cost_text = f"{cost:.6f}"
    elif isinstance(known, float) and known > 0 and isinstance(unpriced, tuple):
        names = ", ".join(str(item) for item in unpriced)
        cost_text = f">= {known:.6f} (unknown: {names})"
    else:
        cost_text = "unknown"
    return (
        f"runs: {bound['runs']}\n"
        f"generation_calls: {bound['generation_calls']}\n"
        f"judge_calls: {bound['judge_calls']}\n"
        f"probe_calls: {bound['probe_calls']}\n"
        f"control_calls: {bound['control_calls']}\n"
        f"calls: {bound['calls']}\n"
        f"tokens_upper_bound: {bound['tokens']}\n"
        f"cost_upper_bound_usd: {cost_text}\n"
    )


def _priced(
    record: ModelRecord | None, prompt_tokens: int, max_tokens: int
) -> float | None:
    if record is None or record.prompt_price is None or record.completion_price is None:
        return None
    request = 0.0 if record.request_price is None else record.request_price
    return (
        prompt_tokens * record.prompt_price
        + max_tokens * record.completion_price
        + request
    )


def _confirm(
    bound: Mapping[str, float | int | tuple[str, ...] | None],
    settings: Settings,
    *,
    yes: bool,
) -> None:
    if yes:
        return
    cost = bound["cost"]
    if cost is None:
        unpriced = bound["unpriced"]
        names = ""
        if isinstance(unpriced, tuple) and unpriced:
            names = ", ".join(str(item) for item in unpriced)
        detail = f" (no price for {names})" if names else ""
        raise RunError(f"estimated cost is unknown{detail}; pass --yes to start")
    if isinstance(cost, float) and cost <= settings.confirm_above_usd:
        return
    if isinstance(cost, float):
        raise RunError(
            f"estimated cost {cost:.6f} USD exceeds "
            f"{settings.confirm_above_usd:.6f} USD; pass --yes to start"
        )


@dataclass(frozen=True)
class _FailedCall:
    error: str
    reply: str
    served: str
    provider: str | None
    generation_id: str
    prompt_tokens: int
    completion_tokens: int
    cost: float
    estimated: bool


def _failed_call(
    exc: GenerationError | ProviderCallError, receiver: str
) -> _FailedCall:
    if isinstance(exc, GenerationError) and exc.attempts:
        last = exc.attempts[-1]
        return _FailedCall(
            error="generation failed",
            reply=last.text,
            served=last.served_model,
            provider=last.provider,
            generation_id=last.generation_id,
            prompt_tokens=last.usage.prompt_tokens,
            completion_tokens=last.usage.completion_tokens,
            cost=last.usage.cost,
            estimated=last.usage.cost_estimated,
        )
    error = "generation failed"
    if isinstance(exc, ProviderCallError):
        error = redact(str(exc)).splitlines()[0]
    return _FailedCall(
        error=error,
        reply="",
        served=receiver,
        provider=None,
        generation_id="",
        prompt_tokens=0,
        completion_tokens=0,
        cost=0.0,
        estimated=False,
    )


def _parse_probe(reply: str) -> tuple[str, str] | None:
    try:
        loaded: object = json.loads(reply)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    status = loaded.get("status")
    value = loaded.get("value")
    if status not in {"answered", "unknown"} or not isinstance(value, str):
        return None
    return status, value


def _spec(settings: Settings) -> ExperimentSpec:
    if settings.seeds is None:
        raise RunError("provide --seeds")
    return load_experiment(settings.seeds, settings.seed)


def _check_models(
    catalog: Mapping[str, ModelRecord], settings: Settings, spec: ExperimentSpec
) -> None:
    names = [*settings.models, *settings.judge, *spec.transmission.receiver_models]
    for condition in resolve_conditions(
        settings.condition, settings.models, temperature=settings.temperature
    ):
        if condition.schedule.startswith("fixed:"):
            model = condition.schedule.removeprefix("fixed:")
            if model and model not in names:
                names.append(model)
    check_models(catalog, names)


def _require_baseline(settings: Settings) -> None:
    if settings.baseline == "neural":
        require_neural()


def _text_scorer(settings: Settings) -> TextScorer:
    if settings.baseline == "neural":
        return load_scorer()
    return lexical_scorer()


def _remaining(budget: float | None, spent: float) -> float | None:
    if budget is None:
        return None
    return max(0.0, budget - spent)


def _stops(reason: TerminationReason) -> bool:
    return reason not in {TerminationReason.max_cycles, TerminationReason.threshold}


def _finish(
    directory: Path, reason: TerminationReason, error: str | None = None
) -> None:
    manifest = read_experiment(directory)
    manifest.status = RunStatus.finished
    manifest.ended_at = utc_now()
    manifest.termination_reason = reason
    manifest.error = None if error is None else redact(error)
    write_experiment(directory, manifest)


def _fail(directory: Path, reason: TerminationReason, message: str) -> None:
    manifest = read_experiment(directory)
    manifest.status = RunStatus.failed
    manifest.ended_at = utc_now()
    manifest.termination_reason = reason
    manifest.error = redact(message)
    write_experiment(directory, manifest)


def _previous(rows: tuple[Row, ...]) -> str | None:
    found: str | None = None
    for row in rows:
        if row.score_kind == "fidelity":
            found = row.output_text
    return found
