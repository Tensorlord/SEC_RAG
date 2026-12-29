"""The report of a run: ``report.json`` and ``report.md`` under ``<report root>/<run id>/``.

The report is built as plain data first, every string of it passes the exact-value redaction of
the agent evaluation (each secret value of the run is replaced by its name), and ``report.md`` is
rendered from that redacted data. Every report has the same top-level fields; a section that the
profile does not produce is null.

:func:`load_baseline` reads the report of an earlier run; :func:`deltas` compares the figures
both reports hold. A figure of a variant whose embedding or reranker model differs between the two
runs is marked ``model_change``: its delta mixes a model change with whatever else changed.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.trace import redact
from sec_rag.errors import ConfigurationError
from sec_rag.pipeline_eval.gate import GateResult
from sec_rag.pipeline_eval.report_markdown import render_markdown
from sec_rag.pipeline_eval.retrieval_run import RetrievalRun
from sec_rag.pipeline_eval.retrieval_summary import VariantSummary
from sec_rag.pipeline_eval.search_checks import ChecksRun, summarize_checks
from sec_rag.pipeline_eval.service_run import ServiceRunResult
from sec_rag.pipeline_eval.sweep import StageResult, SweepResult
from sec_rag.pipeline_eval.variants import Variant
from sec_rag.validated_json import replace_text

REPORT_VERSION = 1
REPORT_DATA_FILE = "report.json"
REPORT_TEXT_FILE = "report.md"
# The top-level fields of every report.
REPORT_FIELDS = (
    "version",
    "run_id",
    "profile",
    "started_at",
    "ended_at",
    "git_commit",
    "uncommitted_changes",
    "configuration_digest",
    "corpus_digest",
    "parser_version",
    "prices_read_on",
    "cases",
    "status",
    "exit_code",
    "incomplete_reasons",
    "thresholds",
    "retrieval",
    "search_checks",
    "sweep",
    "service",
    "warnings",
    "baseline",
)
# A run id as the runs make them, and the only names a report directory may have.
RUN_ID_PATTERN = r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$"
# Figures of a variant that the deltas compare.
_VARIANT_FIGURES = ("evidence_recall_at_budget", "recall_at_k", "reciprocal_rank",
                    "returned_characters")


class ReportError(ConfigurationError):
    """A report cannot be written under this run id, or a baseline report cannot be used."""


@dataclasses.dataclass(frozen=True)
class RunMetadata:
    """What every report states about the run and what it evaluated."""

    run_id: str
    profile: str
    started_at: datetime.datetime
    ended_at: datetime.datetime
    git_commit: str | None
    uncommitted_changes: bool | None
    configuration_digest: str
    corpus_digest: str
    parser_version: str | None
    prices_read_on: datetime.date
    # Per kind: how many cases ran, how many are approved in their current content, how many gate.
    cases: Mapping[str, Mapping[str, int]]


# --------------------------------------------------------------------------- digests


def file_digest(paths: Sequence[Path]) -> str:
    """The SHA-256 over the names and bytes of ``paths``: what decides a run's behaviour."""
    digest = hashlib.sha256()
    for path in paths:
        content = path.read_bytes()
        digest.update(f"{path.name}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()


# --------------------------------------------------------------------------- plain data


def plain(value: Any) -> Any:
    """``value`` as JSON data: dataclasses become objects, tuples lists, dates ISO text."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: plain(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"cannot write a value of type {type(value).__name__} into a report")


def _variant_row(summary: VariantSummary, variant: Variant | None) -> dict[str, Any]:
    row = plain(summary)
    row["parameters"] = None if variant is None else plain(variant.model_dump())
    return row


def retrieval_section(run: RetrievalRun, summaries: Sequence[VariantSummary],
                      variants: Sequence[Variant]) -> dict[str, Any]:
    by_name = {variant.name: variant for variant in variants}
    return {
        "parser_version": run.parser_version,
        "parse_seconds": plain(run.parse_seconds),
        "builds": plain(run.builds),
        "variants": [_variant_row(summary, by_name.get(summary.name)) for summary in summaries],
        "cases": {result.name: plain(result.cases) for result in run.variants},
    }


def checks_section(checks: ChecksRun) -> dict[str, Any]:
    return {
        "stopped": checks.stopped,
        "kinds": plain(summarize_checks(checks.results)),
        "cases": [
            {"case_id": result.case_id, "kind": result.kind, "approved": result.approved,
             "gates": result.gates, "passed": result.passed,
             "mismatches": [mismatch.describe() for mismatch in result.mismatches]}
            for result in checks.results
        ],
    }


def _stage(stage: StageResult) -> dict[str, Any]:
    by_name = {variant.name: variant for variant in stage.variants}
    return {
        "name": stage.name,
        "split": stage.split,
        "selected": stage.selected,
        "variants": [
            _variant_row(summary, by_name.get(summary.name))
            | {"interval": plain(stage.intervals.get(summary.name))}
            for summary in stage.summaries
        ],
        "builds": plain(stage.run.builds),
        "cases": {result.name: plain(result.cases) for result in stage.run.variants},
    }


def sweep_section(result: SweepResult) -> dict[str, Any]:
    return {
        "stages": [_stage(stage) for stage in result.stages],
        "selected": None if result.selected is None else result.selected.name,
        "confirmation": None if result.confirmation is None else _stage(result.confirmation),
        "comparison": plain(result.comparison),
        "decision": None if result.decision is None else result.decision.to_dict(),
    }


def service_section(result: ServiceRunResult, costs: Any, *, target: str) -> dict[str, Any]:
    return {
        "target": target,
        "stopped": result.stopped,
        "requests_sent": result.requests_sent,
        "index_requests_sent": result.index_requests_sent,
        "gateway_retries": result.gateway_retries,
        "events_available": result.events_available,
        "indexing": plain(result.indexing_summary()),
        "indexing_samples": [
            {"accessions": list(sample.accessions), "outcome": sample.outcome,
             "wall_seconds": sample.wall_seconds, "waited_seconds": sample.waited_seconds,
             "jobs": list(sample.job_ids),
             "jobs_without_event": list(sample.jobs_without_event),
             "events": [dict(event.fields) for event in sample.events]}
            for sample in result.indexing
        ],
        "search": plain(result.search_summaries()),
        "costs": plain(costs),
    }


def gate_fields(gate: GateResult) -> dict[str, Any]:
    return {
        "status": gate.status,
        "exit_code": gate.exit_code,
        "incomplete_reasons": list(gate.incomplete_reasons),
        "thresholds": {"provisional": gate.provisional, "results": plain(gate.thresholds)},
    }


# --------------------------------------------------------------------------- writing


def run_directory(report_root: Path, run_id: str) -> Path:
    if not re.fullmatch(RUN_ID_PATTERN, run_id):
        raise ReportError(f"{run_id!r} is not the id of a run")
    return report_root / run_id


def build_report(
    metadata: RunMetadata,
    *,
    status: str,
    exit_code: int,
    incomplete_reasons: Sequence[str],
    thresholds: Mapping[str, Any] | None,
    retrieval: Mapping[str, Any] | None = None,
    search_checks: Mapping[str, Any] | None = None,
    sweep: Mapping[str, Any] | None = None,
    service: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
    baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The report data, before redaction; ``baseline`` is an earlier report (see
    :func:`load_baseline`)."""
    data: dict[str, Any] = {
        "version": REPORT_VERSION,
        **plain({field.name: getattr(metadata, field.name)
                 for field in dataclasses.fields(metadata)}),
        "status": status,
        "exit_code": exit_code,
        "incomplete_reasons": list(incomplete_reasons),
        "thresholds": None if thresholds is None else dict(thresholds),
        "retrieval": None if retrieval is None else dict(retrieval),
        "search_checks": None if search_checks is None else dict(search_checks),
        "sweep": None if sweep is None else dict(sweep),
        "service": None if service is None else dict(service),
        "warnings": list(warnings),
        "baseline": None,
    }
    if baseline is not None:
        data["baseline"] = deltas(data, baseline)
    assert tuple(data) == REPORT_FIELDS
    return data


def write_report(directory: Path, data: Mapping[str, Any], secrets: Mapping[str, str]) -> Path:
    """Write ``report.json`` and ``report.md`` into ``directory``; returns the Markdown path."""
    redacted = redact(dict(data), secrets)
    text = redact(render_markdown(redacted), secrets)
    directory.mkdir(parents=True, exist_ok=True)
    replace_text(directory / REPORT_DATA_FILE,
                 json.dumps(redacted, indent=2, ensure_ascii=False) + "\n")
    replace_text(directory / REPORT_TEXT_FILE, text)
    return directory / REPORT_TEXT_FILE


# --------------------------------------------------------------------------- baseline


def load_baseline(report_root: Path, run_id: str) -> dict[str, Any]:
    """The report of the run ``run_id``; read before the run, so a wrong id ends it early."""
    path = run_directory(report_root, run_id) / REPORT_DATA_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ReportError(f"the report of the baseline run {run_id} cannot be read: {path}") from None
    if not isinstance(data, dict) or data.get("version") != REPORT_VERSION \
            or data.get("run_id") != run_id:
        raise ReportError(f"{path} is not a report of the pipeline evaluation of run {run_id}")
    return data


def _change(before: Any, now: Any) -> dict[str, float | None]:
    numbers = all(isinstance(value, int | float) and not isinstance(value, bool)
                  for value in (before, now))
    return {"baseline": before, "now": now, "delta": (now - before) if numbers else None}


def _variant_rows(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The variants whose figures a later run can compare: the retrieval of a gate run, the
    confirmation of a sweep."""
    rows: list[Mapping[str, Any]] = []
    if report.get("retrieval"):
        rows = report["retrieval"].get("variants") or []
    elif report.get("sweep") and report["sweep"].get("confirmation"):
        rows = report["sweep"]["confirmation"].get("variants") or []
    return {row["name"]: row for row in rows if isinstance(row, Mapping) and "name" in row}


def _get(row: Mapping[str, Any] | None, *path: str) -> Any:
    value: Any = row
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def deltas(report: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """The figures of ``report`` beside those of ``baseline``, where both hold them."""
    variants = {}
    before = _variant_rows(baseline)
    for name, row in _variant_rows(report).items():
        old = before.get(name)
        if old is None:
            continue
        figures = {figure: _change(_get(old, "metrics", figure), _get(row, "metrics", figure))
                   for figure in _VARIANT_FIGURES}
        figures["gating_recall"] = _change(old.get("gating_recall"), row.get("gating_recall"))
        figures["latency_p95"] = _change(_get(old, "latency", "p95"), _get(row, "latency", "p95"))
        figures["cost_per_query"] = _change(_get(old, "costs", "per_query"),
                                            _get(row, "costs", "per_query"))
        variants[name] = {"model_change": old.get("models") != row.get("models"), **figures}

    checks = {}
    old_kinds = {kind["kind"]: kind for kind in _get(baseline, "search_checks", "kinds") or []}
    for kind in _get(report, "search_checks", "kinds") or []:
        old = old_kinds.get(kind["kind"])
        if old is not None:
            checks[kind["kind"]] = _change(_share(old), _share(kind))

    service = {}
    old_blocks = {(block["command"], block["level"]): block
                  for block in _get(baseline, "service", "search") or []}
    for block in _get(report, "service", "search") or []:
        old = old_blocks.get((block["command"], block["level"]))
        if old is not None:
            service[f"{block['command']} at {block['level']}"] = {
                "p50": _change(_get(old, "client", "p50"), _get(block, "client", "p50")),
                "p95": _change(_get(old, "client", "p95"), _get(block, "client", "p95")),
            }
    if _get(report, "service", "indexing") and _get(baseline, "service", "indexing"):
        service["indexing"] = {
            "p50": _change(_get(baseline, "service", "indexing", "wall", "p50"),
                           _get(report, "service", "indexing", "wall", "p50")),
            "p95": _change(_get(baseline, "service", "indexing", "wall", "p95"),
                           _get(report, "service", "indexing", "wall", "p95")),
        }
    return {
        "run_id": baseline.get("run_id"),
        "profile": baseline.get("profile"),
        "variants": variants,
        "search_checks": checks,
        "service": service,
    }


def _share(kind: Mapping[str, Any]) -> float | None:
    counted = kind.get("counted")
    return kind["passed"] / counted if counted else None
