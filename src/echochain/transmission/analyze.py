from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from echochain.records import read_manifest, read_rows
from echochain.stats import _DRAWS, _HIGH, _LOW, percentile
from echochain.transmission.spec import (
    ProbeOutcome,
    ProbeRecord,
    SpecError,
    VariantRecord,
    cell_key,
    read_experiment,
    read_probes,
    read_variants,
)

_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})
_SCORED = frozenset(
    {ProbeOutcome.correct, ProbeOutcome.incorrect, ProbeOutcome.abstain}
)
_ACCURACY_COL = 15
_STEP_COL = 3
_PHASE_COL = 2
_CONDITION_COL = 7


def analyze_experiment(directory: Path, *, out: Path | None = None) -> str:
    """Summarize one finished transmission experiment.

    Args:
        directory: Experiment directory with probe records.
        out: Optional directory for tables and the recovery plot.

    Returns:
        Tables as text.
    """
    manifest = read_experiment(directory)
    probes = read_probes(directory)
    variants = read_variants(directory)
    chain_dirs = manifest.chain_dirs
    if not probes:
        raise SpecError("experiment has no probes")
    transmission = _transmission_lines(probes, variants)
    collisions = _collision_lines(probes, variants)
    information = _information_lines(probes, variants)
    fidelity = _fidelity_lines(directory, variants, chain_dirs)
    text = "\n\n".join(
        (
            "transmission\n" + "\n".join(transmission),
            "collisions\n" + "\n".join(collisions),
            "information\n" + "\n".join(information),
            "fidelity\n" + "\n".join(fidelity),
        )
    )
    rendered = text + "\n"
    target = directory if out is None else out
    target.mkdir(parents=True, exist_ok=True)
    (target / "transmission.tsv").write_text(
        "\n".join(transmission) + "\n", encoding="utf-8"
    )
    (target / "collisions.tsv").write_text(
        "\n".join(collisions) + "\n", encoding="utf-8"
    )
    (target / "information.tsv").write_text(
        "\n".join(information) + "\n", encoding="utf-8"
    )
    (target / "recovery.svg").write_text(_recovery_svg(transmission), encoding="utf-8")
    return rendered


def score_reply(scorer: str, expected: str, status: str, value: str) -> ProbeOutcome:
    """Score one receiver reply against the expected answer.

    Args:
        scorer: Deterministic scorer name.
        expected: Canonical expected answer.
        status: Receiver status, answered or unknown.
        value: Receiver value.

    Returns:
        The probe outcome.
    """
    if status == "unknown":
        return ProbeOutcome.abstain
    if status != "answered":
        return ProbeOutcome.malformed
    if _matches(scorer, expected, value):
        return ProbeOutcome.correct
    return ProbeOutcome.incorrect


def confusion_matrix(
    pairs: Sequence[tuple[str, str]],
) -> dict[str, dict[str, int]]:
    """Count source and decoded labels.

    Args:
        pairs: Source value and decoded label pairs.

    Returns:
        Nested counts keyed by source then decoded label.
    """
    table: dict[str, dict[str, int]] = {}
    for source, decoded in pairs:
        row = table.setdefault(source, {})
        row[decoded] = row.get(decoded, 0) + 1
    return table


def mutual_information(pairs: Sequence[tuple[str, str]]) -> dict[str, float | int]:
    """Estimate decoder-dependent mutual information.

    Args:
        pairs: Source value and decoded label pairs.

    Returns:
        Sample size, plug-in MI, Miller-Madow MI, entropy cap, and source entropy.
    """
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "plugin": 0.0,
            "corrected": 0.0,
            "cap": 0.0,
            "source_entropy": 0.0,
        }
    sources = [pair[0] for pair in pairs]
    decoded = [pair[1] for pair in pairs]
    plugin = _entropy(sources) + _entropy(decoded) - _joint_entropy(pairs)
    rows = len(set(sources))
    cols = len(set(decoded))
    corrected = plugin - ((rows - 1) * (cols - 1) / (2 * n))
    source_entropy = _entropy(sources)
    cap = min(source_entropy, _entropy(decoded))
    corrected = min(max(corrected, 0.0), cap)
    plugin = min(max(plugin, 0.0), cap)
    return {
        "n": n,
        "plugin": plugin,
        "corrected": corrected,
        "cap": cap,
        "source_entropy": source_entropy,
    }


def _matches(scorer: str, expected: str, value: str) -> bool:
    if scorer == "exact_integer":
        left = _integer(expected)
        right = _integer(value)
        return left is not None and left == right
    if scorer == "exact_number":
        left_n = _number(expected)
        right_n = _number(value)
        return left_n is not None and right_n is not None and left_n == right_n
    if scorer == "exact_boolean":
        left_b = _boolean(expected)
        right_b = _boolean(value)
        return left_b is not None and left_b == right_b
    if scorer == "structured":
        left_s = _structured(expected)
        return left_s != "" and left_s == _structured(value)
    if scorer == "temporal":
        left_t = _temporal(expected)
        return left_t != "" and left_t == _temporal(value)
    return _normalize(expected) == _normalize(value)


def _integer(value: str) -> int | None:
    text = value.strip().replace(",", "")
    if text.startswith("+"):
        text = text[1:]
    try:
        return int(text, 10)
    except ValueError:
        digits = []
        started = False
        for char in text:
            if char == "-" and not started:
                digits.append(char)
                started = True
                continue
            if char.isdigit():
                digits.append(char)
                started = True
                continue
            if started:
                break
        if not digits or digits == ["-"]:
            return None
        try:
            return int("".join(digits), 10)
        except ValueError:
            return None


def _number(value: str) -> float | None:
    try:
        return float(value.strip())
    except ValueError:
        parsed = _integer(value)
        return None if parsed is None else float(parsed)


def _boolean(value: str) -> bool | None:
    text = _normalize(value)
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return None


def _structured(value: str) -> str:
    try:
        loaded: object = json.loads(value)
    except json.JSONDecodeError:
        return _normalize(value)
    return json.dumps(loaded, sort_keys=True, separators=(",", ":"))


def _temporal(value: str) -> str:
    text = value.strip().replace("/", "-")
    parts = [part.strip() for part in text.replace(" then ", ",").split(",") if part]
    return ",".join(_normalize(part) for part in parts)


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _scenario_of(variants: Sequence[VariantRecord]) -> dict[str, str]:
    return {row.group_id: row.scenario for row in variants}


def _transmission_lines(
    probes: Sequence[ProbeRecord], variants: Sequence[VariantRecord]
) -> list[str]:
    header = (
        "scenario",
        "condition",
        "phase",
        "step",
        "probe_id",
        "information",
        "receiver",
        "receiver_condition",
        "count",
        "correct",
        "incorrect",
        "abstain",
        "malformed",
        "failed",
        "missing",
        "accuracy",
        "ci_low",
        "ci_high",
        "lift",
        "gap",
        "substituted_accuracy",
    )
    grouped: dict[tuple[str, ...], list[ProbeRecord]] = defaultdict(list)
    scenarios = _scenario_of(variants)
    for row in probes:
        grouped[
            (
                scenarios.get(row.group_id, "controlled"),
                row.condition,
                row.phase,
                str(row.step),
                row.probe_id,
                row.information,
                row.receiver,
                row.receiver_condition,
            )
        ].append(row)
    lines = ["\t".join(header)]
    rng = random.Random(0)  # noqa: S311
    no_message = _accuracy_index(probes, "no-message")
    full_source = _accuracy_index(probes, "full-source")
    for key in sorted(grouped):
        rows = grouped[key]
        counts = _counts(rows)
        scored = [
            1.0 if row.outcome == ProbeOutcome.correct else 0.0
            for row in rows
            if row.outcome in _SCORED
        ]
        accuracy, low, high, count = _interval_values(rows, rng)
        (
            scenario,
            condition,
            phase,
            step,
            probe_id,
            information,
            receiver,
            receiver_condition,
        ) = key
        lift = ""
        gap = ""
        if receiver_condition == "transmitted":
            base = no_message.get((condition, probe_id, receiver))
            source = full_source.get((condition, probe_id, receiver))
            if base is not None and accuracy is not None:
                lift = _fmt(accuracy - base)
            if source is not None and accuracy is not None:
                gap = _fmt(source - accuracy)
        substituted = [
            1.0 if row.substituted_outcome == ProbeOutcome.correct else 0.0
            for row in rows
            if row.substituted_outcome in _SCORED
        ]
        lines.append(
            "\t".join(
                (
                    scenario,
                    condition,
                    phase,
                    step,
                    probe_id,
                    information,
                    receiver,
                    receiver_condition,
                    str(count if scored else counts["observed"]),
                    str(counts["correct"]),
                    str(counts["incorrect"]),
                    str(counts["abstain"]),
                    str(counts["malformed"]),
                    str(counts["failed"]),
                    str(counts["missing"]),
                    _fmt(accuracy),
                    _fmt(low),
                    _fmt(high),
                    lift,
                    gap,
                    _fmt(statistics.mean(substituted) if substituted else None),
                )
            )
        )
    return lines


def _collision_lines(
    probes: Sequence[ProbeRecord], variants: Sequence[VariantRecord]
) -> list[str]:
    header = (
        "scenario",
        "condition",
        "phase",
        "step",
        "probe_id",
        "receiver",
        "receiver_condition",
        "source_values",
        "recovered_values",
        "collision",
        "first_loss_step",
        "later_recovery",
    )
    grouped: dict[tuple[str, str, str, int, str, str, str], list[ProbeRecord]] = (
        defaultdict(list)
    )
    history: dict[tuple[str, str, str, str, str], list[tuple[int, bool]]] = defaultdict(
        list
    )
    scenarios = _scenario_of(variants)
    for row in probes:
        if row.receiver_condition != "transmitted":
            continue
        grouped[
            (
                scenarios.get(row.group_id, "controlled"),
                row.condition,
                row.phase,
                row.step,
                row.probe_id,
                row.receiver,
                row.receiver_condition,
            )
        ].append(row)
    lines = ["\t".join(header)]
    for key in sorted(grouped):
        rows = grouped[key]
        sources, recovered, collision = _collision_state(rows)
        scenario, condition, _phase, step, probe_id, receiver, receiver_condition = key
        history[(scenario, condition, probe_id, receiver, receiver_condition)].append(
            (step, collision)
        )
    for key in sorted(grouped):
        rows = grouped[key]
        sources, recovered, collision = _collision_state(rows)
        scenario, condition, phase, step, probe_id, receiver, receiver_condition = key
        series = sorted(
            history[(scenario, condition, probe_id, receiver, receiver_condition)]
        )
        first_loss = ""
        later = "false"
        seen_loss = False
        for observed, lost in series:
            if lost and not seen_loss:
                first_loss = str(observed)
                seen_loss = True
            if seen_loss and not lost and observed > int(first_loss or observed):
                later = "true"
        lines.append(
            "\t".join(
                (
                    scenario,
                    condition,
                    phase,
                    str(step),
                    probe_id,
                    receiver,
                    receiver_condition,
                    str(len(sources)),
                    str(len(recovered)),
                    "true" if collision else "false",
                    first_loss,
                    later,
                )
            )
        )
    return lines


def _collision_state(
    rows: Sequence[ProbeRecord],
) -> tuple[list[str], list[str], bool]:
    sources = sorted({row.expected for row in rows})
    recovered = sorted(
        {row.expected for row in rows if row.outcome == ProbeOutcome.correct}
    )
    decoded = sorted({_decoded_label(row) for row in rows if row.outcome in _SCORED})
    collision = len(sources) > 1 and (
        len(recovered) < len(sources) or len(decoded) < len(sources)
    )
    return sources, recovered, collision


def _information_lines(
    probes: Sequence[ProbeRecord], variants: Sequence[VariantRecord]
) -> list[str]:
    header = (
        "scenario",
        "condition",
        "phase",
        "step",
        "probe_id",
        "receiver",
        "n",
        "plugin_mi",
        "corrected_mi",
        "cap",
        "source_entropy",
        "source_distribution",
        "ci_low",
        "ci_high",
        "note",
    )
    grouped: dict[tuple[str, str, str, int, str, str], list[ProbeRecord]] = defaultdict(
        list
    )
    scenarios = _scenario_of(variants)
    for row in probes:
        if row.receiver_condition != "transmitted":
            continue
        if row.outcome not in _SCORED:
            continue
        key = (
            scenarios.get(row.group_id, "controlled"),
            row.condition,
            row.phase,
            row.step,
            row.probe_id,
            row.receiver,
        )
        grouped[key].append(row)
    lines = ["\t".join(header)]
    rng = random.Random(0)  # noqa: S311
    for key in sorted(grouped):
        rows = grouped[key]
        pairs = [(_source_label(row), _decoded_label(row)) for row in rows]
        stats = mutual_information(pairs)
        distribution = _distribution([pair[0] for pair in pairs])
        low, high = _mi_interval(rows, rng)
        scenario, condition, phase, step, probe_id, receiver = key
        lines.append(
            "\t".join(
                (
                    scenario,
                    condition,
                    phase,
                    str(step),
                    probe_id,
                    receiver,
                    str(stats["n"]),
                    _fmt(float(stats["plugin"])),
                    _fmt(float(stats["corrected"])),
                    _fmt(float(stats["cap"])),
                    _fmt(float(stats["source_entropy"])),
                    distribution,
                    _fmt(low),
                    _fmt(high),
                    "decoder-dependent lower bound, not channel capacity",
                )
            )
        )
    return lines


def _fidelity_lines(
    directory: Path,
    variants: Sequence[VariantRecord],
    chain_dirs: dict[str, str],
) -> list[str]:
    lines = ["condition\tvariant_id\tstep\tfidelity_vs_seed\trecovered"]
    probes = read_probes(directory)
    recovered = {
        (row.variant_id, row.condition, row.repeat_index, row.step): row.outcome
        == ProbeOutcome.correct
        for row in probes
        if row.receiver_condition == "transmitted"
    }
    for variant in variants:
        key = cell_key(
            variant.group_id,
            variant.variant_id,
            variant.condition,
            variant.repeat_index,
        )
        chain_name = chain_dirs.get(key, variant.chain_dir)
        if chain_name is None:
            continue
        chain = directory / "chains" / chain_name
        if not (chain / "manifest.json").is_file():
            continue
        read_manifest(chain)
        for row in read_rows(chain):
            flag = recovered.get(
                (variant.variant_id, variant.condition, variant.repeat_index, row.step)
            )
            lines.append(
                "\t".join(
                    (
                        variant.condition,
                        variant.variant_id,
                        str(row.step),
                        ""
                        if row.judge.fidelity_vs_seed is None
                        else _fmt(row.judge.fidelity_vs_seed),
                        "" if flag is None else ("true" if flag else "false"),
                    )
                )
            )
    return lines


def _counts(rows: Sequence[ProbeRecord]) -> dict[str, int]:
    counts = {
        "correct": 0,
        "incorrect": 0,
        "abstain": 0,
        "malformed": 0,
        "failed": 0,
        "missing": 0,
        "observed": len(rows),
    }
    for row in rows:
        counts[row.outcome.value] = counts.get(row.outcome.value, 0) + 1
    return counts


def _interval_values(
    rows: Sequence[ProbeRecord], rng: random.Random
) -> tuple[float | None, float | None, float | None, int]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.outcome not in _SCORED:
            continue
        key = f"{row.group_id}|{row.condition}|{row.repeat_index}"
        clusters[key].append(1.0 if row.outcome == ProbeOutcome.correct else 0.0)
    if not clusters:
        return None, None, None, 0
    groups = [clusters[name] for name in sorted(clusters)]
    pooled = [value for group in groups for value in group]
    mean = statistics.mean(pooled)
    width = len(groups)
    draws = [
        statistics.mean(
            [
                value
                for group in (groups[rng.randrange(width)] for _draw in range(width))
                for value in group
            ]
        )
        for _sample in range(_DRAWS)
    ]
    return mean, percentile(draws, _LOW), percentile(draws, _HIGH), len(pooled)


def _accuracy_index(
    probes: Sequence[ProbeRecord], receiver_condition: str
) -> dict[tuple[str, str, str], float]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in probes:
        if row.receiver_condition != receiver_condition:
            continue
        if row.outcome not in _SCORED:
            continue
        grouped[(row.condition, row.probe_id, row.receiver)].append(
            1.0 if row.outcome == ProbeOutcome.correct else 0.0
        )
    return {key: statistics.mean(values) for key, values in grouped.items()}


def _mi_interval(
    rows: Sequence[ProbeRecord], rng: random.Random
) -> tuple[float | None, float | None]:
    clusters: dict[str, list[ProbeRecord]] = defaultdict(list)
    for row in rows:
        clusters[f"{row.group_id}|{row.condition}|{row.repeat_index}"].append(row)
    if not clusters:
        return None, None
    groups = [clusters[name] for name in sorted(clusters)]
    width = len(groups)
    draws = []
    for _sample in range(_DRAWS):
        sample = [
            row
            for group in (groups[rng.randrange(width)] for _draw in range(width))
            for row in group
        ]
        pairs = [(_source_label(row), _decoded_label(row)) for row in sample]
        draws.append(float(mutual_information(pairs)["corrected"]))
    return percentile(draws, _LOW), percentile(draws, _HIGH)


def _source_label(row: ProbeRecord) -> str:
    return row.expected


def _decoded_label(row: ProbeRecord) -> str:
    if row.outcome == ProbeOutcome.abstain:
        return "abstain"
    if row.value is None:
        return "invalid"
    return row.value


def _distribution(values: Sequence[str]) -> str:
    if not values:
        return ""
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    total = len(values)
    parts = [f"{key}:{counts[key] / total:.4f}" for key in sorted(counts)]
    return ",".join(parts)


def _entropy(values: Sequence[str]) -> float:
    total = len(values)
    if total == 0:
        return 0.0
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def _joint_entropy(pairs: Sequence[tuple[str, str]]) -> float:
    return _entropy([f"{left}\t{right}" for left, right in pairs])


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def _recovery_svg(lines: Sequence[str]) -> str:
    rows = [line.split("\t") for line in lines[1:] if line]
    width = 480
    height = 180
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<line x1="40" y1="20" x2="40" y2="150" stroke="#222222"/>',
        '<line x1="40" y1="150" x2="450" y2="150" stroke="#222222"/>',
    ]
    colors = {"seed": "#666666", "a2q": "#1f4e79", "q2a": "#b85c38"}
    for phase, color in colors.items():
        points = [
            (int(row[_STEP_COL]), float(row[_ACCURACY_COL]))
            for row in rows
            if (
                len(row) > _ACCURACY_COL
                and row[_CONDITION_COL] == "transmitted"
                and row[_PHASE_COL] == phase
                and row[_ACCURACY_COL]
            )
        ]
        if not points:
            continue
        last = max(step for step, _value in points) or 1
        plotted = []
        for step, value in sorted(points):
            x_pos = 40 + (step / last) * 400
            y_pos = 150 - max(0.0, min(1.0, value)) * 120
            plotted.append(f"{x_pos:.1f},{y_pos:.1f}")
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="'
            + " ".join(plotted)
            + '"/>'
        )
    parts.append("</svg>")
    return "".join(parts)
