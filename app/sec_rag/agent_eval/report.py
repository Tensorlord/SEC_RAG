"""The report of a run: ``report.json``, ``report.md``, one trace file per session and the
instructions of the tool that the sessions loaded (``instructions.json``).

:func:`write_report` writes them to ``<report root>/<run id>/`` from the gate's decision, so
the files state the exit code that the gate gives. Every string that is written has passed the
exact-value redaction of the trace module: the report is first built as plain data, redacted,
and ``report.md`` is rendered from that redacted data.

Writing a run again replaces its report. :func:`load_baseline` reads the report of an earlier
run, for the deltas.
"""

from __future__ import annotations

import json
import os
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from sec_rag.agent_eval.assertions import SessionAssessment
from sec_rag.agent_eval.gate import CaseOutcome, CaseResult, GateResult, GateStatus, Metric
from sec_rag.agent_eval.judge import JudgeUsage
from sec_rag.agent_eval.report_markdown import render_markdown
from sec_rag.agent_eval.session_grading import INSTRUCTIONS_FILE, instructions_document
from sec_rag.agent_eval.session_plan import RunPlan
from sec_rag.agent_eval.settings import NAME_PATTERN, Layer
from sec_rag.agent_eval.trace import (
    CommandRecord,
    RateLimitReading,
    RateLimitWindow,
    TokenUsage,
    redact,
    trace_to_json,
)
from sec_rag.validated_json import (
    FirstVersion,
    InvalidDocument,
    parse_document,
    read_text,
)

REPORT_VERSION = 1
REPORT_DATA_FILE = "report.json"
REPORT_TEXT_FILE = "report.md"
TRACE_DIRECTORY = "traces"

_TOKEN_COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
_UNKNOWN_COMMAND = "unknown"
_SHELL_READ_NOTE = (
    "no_config_read sees the file tools only: a read of the client configuration or the token "
    "file through the shell is not detected. For an agent that reads files with shell "
    "commands alone (Codex) it is not checked."
)


class ReportError(InvalidDocument):
    """A report cannot be written under this run id, or a baseline report cannot be used."""


@dataclass(frozen=True)
class RunMetadata:
    """What the runner knows about the run and what is evaluated."""

    run_id: str
    started_at: datetime
    ended_at: datetime
    git_commit: str | None
    uncommitted_changes: bool | None
    client_version: str | None
    plugin_version: str | None


@dataclass(frozen=True)
class LayerTime:
    """How long a layer took in the run: its sessions, their grading and what it set up."""

    wall_time_seconds: float
    setup_seconds: float | None  # starting the local stack and indexing its filings
    finished: bool  # False for a layer that a fault ended


@dataclass(frozen=True)
class RunTimings:
    """What the runner measured beyond the traces."""

    layers: Mapping[Layer, LayerTime]
    # From the start of a session to the end of its grading, by agent, layer, case and run index.
    sessions: Mapping[tuple[str, str, str, int], float]


# --------------------------------------------------------------------------- baseline


class _BaselinePart(BaseModel):
    """The part of an earlier report that the deltas read; the rest of it is ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)


class _BaselineCase(_BaselinePart):
    layer: Layer
    case_id: str
    outcome: CaseOutcome
    passed_runs: int
    runs_done: int


class _BaselineMetric(_BaselinePart):
    name: str
    value: float | None


class _BaselineSpread(_BaselinePart):
    median: float


class _BaselineLayer(_BaselinePart):
    wall_time_seconds: _BaselineSpread | None
    turns: _BaselineSpread | None


class _BaselineConfiguration(_BaselinePart):
    agent: str
    cases: tuple[_BaselineCase, ...]
    metrics: tuple[_BaselineMetric, ...]
    performance: dict[str, _BaselineLayer]


class Baseline(_BaselinePart):
    version: FirstVersion
    run_id: str
    status: GateStatus
    configurations: tuple[_BaselineConfiguration, ...]


def load_baseline(report_root: Path, run_id: str) -> Baseline:
    """The report of the run ``run_id``; read it before the sessions, so a wrong id ends early."""
    path = _run_directory(report_root, run_id) / REPORT_DATA_FILE
    baseline, _ = parse_document(Baseline, read_text(path, ReportError), str(path), ReportError)
    return baseline


# --------------------------------------------------------------------------- writing


def write_report(
    plan: RunPlan,
    gate: GateResult,
    run: RunMetadata,
    *,
    secrets: Mapping[str, str],
    warnings: Sequence[str] = (),
    baseline: Baseline | None = None,
    timings: RunTimings | None = None,
    judge_usage: JudgeUsage | None = None,
    instructions: Mapping[str, str] | None = None,
) -> Path:
    """Write the report of ``gate`` and return its directory.

    ``secrets`` (name to value) are the secrets in play. ``warnings`` are what went wrong
    without changing the result, a failed export for one. ``timings`` are what the runner
    measured; without them the report says that no layer or grading time was recorded.
    ``judge_usage`` is what the judge's API reported in tokens. ``instructions`` are those of
    the tool in the plugin copy that the sessions loaded, by path in the skill directory; None
    when no session could start.
    """
    directory = _run_directory(plan.settings.report_root, run.run_id)
    documents = {
        _trace_file(session.assessment): trace_to_json(session.assessment.trace, secrets)
        for configuration in gate.configurations
        for case in configuration.cases
        for session in case.sessions
    }
    data = redact(_report_data(plan, gate, run, warnings, baseline, timings, judge_usage), secrets)
    documents[REPORT_TEXT_FILE] = redact(render_markdown(data), secrets)
    if instructions is not None:
        record = redact(instructions_document(instructions), secrets)
        documents[INSTRUCTIONS_FILE] = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    documents[REPORT_DATA_FILE] = (
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    # Everything is rendered before the first file is written.
    for name, text in documents.items():
        _write(directory / name, text)
    return directory


def _run_directory(report_root: Path, run_id: str) -> Path:
    if not re.fullmatch(NAME_PATTERN, run_id):
        raise ReportError("not a run id")
    return report_root / run_id


def _trace_file(session: SessionAssessment) -> str:
    return f"{TRACE_DIRECTORY}/{session.agent}/{session.case_id}/run-{session.run_index}.json"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


# --------------------------------------------------------------------------- the data


def _report_data(
    plan: RunPlan,
    gate: GateResult,
    run: RunMetadata,
    warnings: Sequence[str],
    baseline: Baseline | None,
    timings: RunTimings | None,
    judge_usage: JudgeUsage | None,
) -> dict[str, Any]:
    # The filings of each answer case, by which the comparison tells the first session of a
    # filing on a cold index from the sessions that found it indexed.
    filings = {
        item.id: [filing.accession for filing in item.case.filings]
        for item in plan.cases.get("answer", ())
    }
    configurations = [
        {
            "agent": result.agent.name,
            "adapter": result.agent.adapter,
            "model": result.agent.model,
            "gating": result.agent.gating,
            "skill": result.agent.skill,
            "web": result.agent.web,
            "metrics": [_metric(metric) for metric in result.metrics],
            "performance": _performance(result.cases, timings),
            "cases": [
                _case(case, gate.gating_items, filings.get(case.case_id, []))
                for case in result.cases
            ],
        }
        for result in gate.configurations
    ]
    judged = {
        check.judge_item
        for result in gate.configurations
        for case in result.cases
        for session in case.sessions
        for check in session.assessment.checks
        if check.judge_item is not None
    }
    thresholds = plan.settings.thresholds
    return {
        "version": REPORT_VERSION,
        "run_id": run.run_id,
        "status": gate.status,
        "complete": gate.status != "incomplete",
        "exit_code": gate.exit_code,
        "incomplete_reasons": list(gate.incomplete_reasons),
        "warnings": list(warnings),
        "notes": _notes(plan, gate, judged),
        "run": {
            "started_at": run.started_at.isoformat(),
            "ended_at": run.ended_at.isoformat(),
            "git_commit": run.git_commit,
            "uncommitted_changes": run.uncommitted_changes,
            "client_version": run.client_version,
            "plugin_version": run.plugin_version,
            "plugin_directory": str(plan.plugin_directory),
            "profile": plan.profile.name,
            "layers": list(plan.cases),
            "runs": plan.profile.runs,
            "required_passes": plan.profile.required_passes,
            "index": plan.profile.index if "answer" in plan.cases else None,
            "judge": _judge(plan, gate, judge_usage or JudgeUsage()),
            "thresholds": thresholds.model_dump(mode="json"),
            "gating_judge_items": sorted(gate.gating_items),
            "reported_only_judge_items": sorted(judged - gate.gating_items),
        },
        "unapproved_cases": [
            {"case_id": item.id, "layer": layer, "approval_state": item.approval_state}
            for layer, cases in plan.cases.items()
            for item in cases
            if item.approval_state != "approved"
        ],
        "configurations": configurations,
        "layers": _layers(plan, gate, timings),
        "baseline": None if baseline is None else _deltas(configurations, baseline),
    }


def _judge(plan: RunPlan, gate: GateResult, usage: JudgeUsage) -> dict[str, Any]:
    counts, price = gate.judge_counts, plan.settings.judge.price
    provider = plan.settings.judge.provider
    return {
        "provider": provider,
        "model": plan.settings.judge.model,
        "effort": plan.settings.judge.effort,
        "calls": counts.calls,
        "failures": counts.failures,
        "input_tokens": usage.input_tokens,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens,
        "cache_creation_1h_input_tokens": usage.cache_creation_1h_input_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens,
        "output_tokens": usage.output_tokens,
        "unmetered_responses": usage.unmetered_responses,
        "price": None if price is None else price.model_dump(mode="json"),
        "cost_usd": usage.cost_usd(price),
        # The subscription bills nothing: its cost is what the API would have billed.
        "cost_basis": "api_equivalent" if provider == "claude_subscription" else "billed",
    }


def _notes(plan: RunPlan, gate: GateResult, judged: set[str]) -> list[str]:
    notes = []
    if judged and not judged & gate.gating_items:
        notes.append(
            "No rubric item of this run is calibrated for the judge model "
            f"{plan.settings.judge.model}: no verdict of the judge counts."
        )
    if plan.settings.thresholds.provisional:
        notes.append("The thresholds are provisional.")
    kinds = {
        check.kind
        for result in gate.configurations
        for case in result.cases
        for session in case.sessions
        for check in session.assessment.checks
    }
    if "no_config_read" in kinds:
        notes.append(_SHELL_READ_NOTE)
    return notes


def _metric(metric: Metric) -> dict[str, Any]:
    return {
        "name": metric.name,
        "layer": metric.layer,
        "numerator": metric.numerator,
        "denominator": metric.denominator,
        "value": metric.value,
        "threshold": metric.threshold,
        "bound": metric.bound,
        "met": metric.met,
    }


def _case(
    case: CaseResult, gating_items: frozenset[str], filings: Sequence[str]
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "layer": case.layer,
        "filings": list(filings),  # the accessions an answer case names; none for other layers
        "gating": case.gating,
        "approval_state": case.approval_state,
        "known_gap": case.known_gap,
        "outcome": case.outcome,
        "passed_runs": case.passed_runs,
        "review_runs": case.review_runs,
        "runs_done": case.runs_done,
        "runs_planned": case.runs_planned,
        "required_passes": case.required_passes,
        "fails_gate": case.fails_gate,
        "passes_every_run": case.passes_every_run,
        "reported_only_not_passed": _reported_only_not_passed(case, gating_items),
        "uncalibrated_items": list(case.uncalibrated_items),
        "sessions": [
            _session(session.assessment, session.passed, gating_items)
            for session in case.sessions
        ],
    }


def _reported_only_not_passed(case: CaseResult, gating_items: frozenset[str]) -> list[str]:
    """The judge items whose checks do not count and have no pass in some session: what
    ``passes_every_run`` says nothing about."""
    return sorted(
        {
            check.judge_item
            for session in case.sessions
            for check in session.assessment.checks
            if check.judge_item is not None
            and check.outcome in ("failed", "no_verdict")
            and not session.assessment.counts(check, gating_items)
        }
    )


def _session(
    session: SessionAssessment, passed: bool, gating_items: frozenset[str]
) -> dict[str, Any]:
    trace = session.trace
    usages = [turn.usage for turn in trace.turns if turn.usage is not None]
    costs = [turn.cost_estimate_usd for turn in trace.turns if turn.cost_estimate_usd is not None]
    return {
        "run_index": session.run_index,
        "passed": passed,
        "trace_file": _trace_file(session),
        "skill_used": session.skill_used,
        "wall_time_seconds": _wall_time(session),
        "turns": len(trace.turns),
        "turn_ends": [turn.end for turn in trace.turns],
        "command_counts": dict(Counter(_command_name(record) for record in trace.commands)),
        "commands": [
            {
                "turn": record.turn,
                "subcommand": record.subcommand,
                "exit_code": record.exit_code,
                "status": (record.envelope or {}).get("status"),
                "error_class": (record.envelope or {}).get("error_class"),
                "wall_time_seconds": record.wall_time_seconds,
            }
            for record in trace.commands
        ],
        "tokens": _tokens(usages),
        "cost_estimate_usd": sum(costs) if costs else None,
        "rate_limits": [_window(window) for window in trace.rate_limits],
        "checks": [
            {
                "id": check.id,
                "kind": check.kind,
                "description": check.description,
                "outcome": check.outcome,
                "counts": session.counts(check, gating_items),
                "reported": check.reported,
                "judge_item": check.judge_item,
                "detail": check.detail,
            }
            for check in session.checks
        ],
        "judge": _plain(session.verdicts),
    }


def _wall_time(session: SessionAssessment) -> float:
    return (session.trace.session.ended_at - session.trace.session.started_at).total_seconds()


def _command_name(record: CommandRecord) -> str:
    return record.subcommand or _UNKNOWN_COMMAND


def _tokens(usages: Sequence[TokenUsage]) -> dict[str, int | None]:
    return {name: _total(getattr(usage, name) for usage in usages) for name in _TOKEN_COUNTS}


def _total(values) -> int | None:
    """The sum of the numbers that are known, or None when none is."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _plain(value: Any) -> Any:
    """``value`` as the data of JSON: the judge's results hold dataclasses and decimals."""
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(entry) for key, entry in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(entry) for entry in value]
    if isinstance(value, Decimal):
        return format(value, "f")
    return value


# --------------------------------------------------------------------------- performance


def _performance(cases: Sequence[CaseResult], timings: RunTimings | None) -> dict[str, Any]:
    """Per layer: median and 90th percentile of the sessions of one configuration, the
    time they took in all and the subscription's windows over them."""
    layers: dict[Layer, list[SessionAssessment]] = {}
    for case in cases:
        for session in case.sessions:
            layers.setdefault(case.layer, []).append(session.assessment)
    result = {}
    for layer, sessions in layers.items():
        counts = [
            Counter(_command_name(record) for record in session.trace.commands)
            for session in sessions
        ]
        records = [record for session in sessions for record in session.trace.commands]
        commands = {}
        for name in dict.fromkeys(map(_command_name, records)):
            calls = [record for record in records if _command_name(record) == name]
            # A call that did not finish has no wall time.
            times = [
                record.wall_time_seconds
                for record in calls
                if record.wall_time_seconds is not None
            ]
            commands[name] = {
                "calls": len(calls),
                "unfinished": len(calls) - len(times),
                "per_session": _spread([count[name] for count in counts]),
                "wall_time_seconds": _spread(times),
            }
        result[layer] = {
            "sessions": len(sessions),
            "wall_time_seconds": _spread([_wall_time(session) for session in sessions]),
            "time": _time(sessions, timings),
            "subscription": _subscription(sessions),
            "turns": _spread([len(session.trace.turns) for session in sessions]),
            "commands": commands,
            # Sums over the turns that reported usage.
            "tokens": _tokens(
                [
                    turn.usage
                    for session in sessions
                    for turn in session.trace.turns
                    if turn.usage is not None
                ]
            ),
        }
    return result


def _time(sessions: Sequence[SessionAssessment], timings: RunTimings | None) -> dict[str, Any]:
    """The seconds the sessions took in all; the total adds the grading, and is None unless the
    runner measured every session."""
    in_session = sum(_wall_time(session) for session in sessions)
    elapsed: list[float | None] = [None]
    if timings is not None:
        elapsed = [
            timings.sessions.get(
                (session.agent, session.trace.session.layer, session.case_id, session.run_index)
            )
            for session in sessions
        ]
    total = None if None in elapsed else round(sum(elapsed), 6)
    return {
        "session_seconds": round(in_session, 6),
        "total_seconds": total,
        "grading_seconds": None if total is None else round(max(total - in_session, 0.0), 6),
    }


def _reading(reading: RateLimitReading) -> dict[str, Any]:
    return {
        "utilization": reading.utilization,
        "resets_at": None if reading.resets_at is None else reading.resets_at.isoformat(),
        "status": reading.status,
    }


def _window(window: RateLimitWindow) -> dict[str, Any]:
    return {
        "window": window.window,
        "first": _reading(window.first),
        "last": _reading(window.last),
    }


def _subscription(sessions: Sequence[SessionAssessment]) -> list[dict[str, Any]]:
    """Per window of the subscription: the first reading of the earliest session that has one
    and the last reading of the latest, with their difference. A window that resets between the
    two has no difference. Only what the sessions recorded is used."""
    ordered = sorted(sessions, key=lambda session: session.trace.session.started_at)
    seen: dict[str, list[RateLimitWindow]] = {}
    for session in ordered:
        for window in session.trace.rate_limits:
            seen.setdefault(window.window, []).append(window)
    result = []
    for name in sorted(seen):
        start, end = seen[name][0].first, seen[name][-1].last
        reset = (
            start.resets_at is not None
            and end.resets_at is not None
            and start.resets_at != end.resets_at
        )
        known = start.utilization is not None and end.utilization is not None
        result.append(
            {
                "window": name,
                "sessions_with_reading": len(seen[name]),
                "sessions": len(sessions),
                "start": _reading(start),
                "end": _reading(end),
                "reset_in_between": reset,
                "change": (
                    round(end.utilization - start.utilization, 6)
                    if known and not reset
                    else None
                ),
            }
        )
    return result


def _layers(
    plan: RunPlan, gate: GateResult, timings: RunTimings | None
) -> list[dict[str, Any]]:
    """Per layer, over every configuration: the wall time the runner measured and the windows of
    the subscription over the layer's sessions in the order they ran."""
    result = []
    for layer in plan.cases:
        sessions = [
            session.assessment
            for configuration in gate.configurations
            for case in configuration.cases
            if case.layer == layer
            for session in case.sessions
        ]
        measured = None if timings is None else timings.layers.get(layer)
        if not sessions and measured is None:
            continue
        result.append(
            {
                "layer": layer,
                "sessions": len(sessions),
                "wall_time_seconds": None if measured is None else measured.wall_time_seconds,
                "setup_seconds": None if measured is None else measured.setup_seconds,
                "finished": None if measured is None else measured.finished,
                "subscription": _subscription(sessions),
            }
        )
    return result


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    """Median and 90th percentile, each interpolated between the closest ranks."""
    if not values:
        return None
    ordered = sorted(values)
    position = 0.9 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    ninetieth = ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])
    return {"median": round(statistics.median(ordered), 6), "p90": round(ninetieth, 6)}


# --------------------------------------------------------------------------- deltas


def _deltas(configurations: list[dict[str, Any]], baseline: Baseline) -> dict[str, Any]:
    """Each case, metric and median time of this run next to the baseline's."""
    earlier = {item.agent: item for item in baseline.configurations}
    cases, metrics, performance = [], [], []
    for configuration in configurations:
        agent = configuration["agent"]
        before = earlier.get(agent)
        old_cases = {(item.layer, item.case_id): item for item in before.cases} if before else {}
        for case in configuration["cases"]:
            old = old_cases.get((case["layer"], case["case_id"]))
            now = {name: case[name] for name in ("outcome", "passed_runs", "runs_done")}
            was = None if old is None else old.model_dump(include=set(now))
            cases.append(
                {
                    "agent": agent,
                    "layer": case["layer"],
                    "case_id": case["case_id"],
                    "before": was,
                    "now": now,
                    "changed": was != now,
                }
            )
        old_metrics = {item.name: item.value for item in before.metrics} if before else {}
        for metric in configuration["metrics"]:
            was = old_metrics.get(metric["name"])
            metrics.append(
                {"agent": agent, "name": metric["name"], **_change(was, metric["value"])}
            )
        for layer, measured in configuration["performance"].items():
            old_layer = before.performance.get(layer) if before else None
            for measure in ("wall_time_seconds", "turns"):
                spread = getattr(old_layer, measure) if old_layer else None
                was = None if spread is None else spread.median
                performance.append(
                    {
                        "agent": agent,
                        "layer": layer,
                        "measure": measure,
                        **_change(was, measured[measure]["median"]),
                    }
                )
    return {
        "run_id": baseline.run_id,
        "status": baseline.status,
        "cases": cases,
        "metrics": metrics,
        "performance": performance,
    }


def _change(before: float | None, now: float | None) -> dict[str, float | None]:
    change = None if before is None or now is None else round(now - before, 6)
    return {"before": before, "now": now, "change": change}
