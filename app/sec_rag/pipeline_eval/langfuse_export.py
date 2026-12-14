"""The optional export of a run to Langfuse.

Two datasets mirror the approved cases: :data:`RETRIEVAL_DATASET` the retrieval cases and
:data:`SEARCH_DATASET` the facts, filings and companies cases. Each retrieval variant of a run is
one dataset run (Langfuse: an experiment): one trace per case with the variant's passages and
four numeric scores (``evidence_recall_at_budget``, ``recall_at_k``, ``reciprocal_rank``,
``returned_characters``). A sweep makes one dataset run per stage and variant, because Langfuse
expects every item at most once in a dataset run. The search checks of a run are one dataset run
of the search dataset with a categorical score ``search_check`` (``passed`` or ``failed``) per
case. Run-level scores (the variant's mean recall at budget; for the sweep's selected variant on
the confirmation split the paired improvement, its interval and the decision) attach to the
dataset run through ``datasetRunId``.

Only approved cases are exported: a case without the user's approval counts in no metric. What
leaves the machine is the case's question or request and expectation, its tags, language and
split, the variant's parameters, the passages' accessions, offsets and labels (no passage text),
the metrics, the search check outcomes and mismatches, the run id, the profile, the git commit
and the digests. Every payload passes the exact-value redaction before it is sent. The gate never
reads any of it; whatever fails becomes a warning for the report.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sec_rag.agent_eval.trace import redact
from sec_rag.langfuse_client import (
    Connect,
    ExportResult,
    Sent,
    connect_langfuse,
    nanoseconds,
    run_export,
    send_scores,
    send_trace,
    stable_id,
)
from sec_rag.pipeline_eval.cases import LoadedCase, RetrievalCase
from sec_rag.pipeline_eval.retrieval_run import CaseResult, VariantResult
from sec_rag.pipeline_eval.search_checks import CheckResult
from sec_rag.pipeline_eval.variants import Variant

RETRIEVAL_DATASET = "sec-rag-pipeline-retrieval"
SEARCH_DATASET = "sec-rag-pipeline-search"
SEARCH_CHECKS_RUN = "search-checks"
_SCOPE_NAME = "sec_rag.pipeline_eval"
_SPAN_KIND_INTERNAL = 1
METRIC_SCORES = ("evidence_recall_at_budget", "recall_at_k", "reciprocal_rank",
                 "returned_characters")


@dataclass(frozen=True)
class VariantRun:
    """One dataset run: a variant's results in one phase of the run (``gate``, a stage of the
    sweep, ``confirmation``), with run-level scores (name to number or category)."""

    phase: str
    variant: Variant
    result: VariantResult
    run_scores: Mapping[str, float | str]


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    profile: str
    git_commit: str | None
    configuration_digest: str
    corpus_digest: str
    ended_at: datetime.datetime


def export_run(
    info: RunInfo,
    *,
    host: str,
    cases: Sequence[LoadedCase],
    variant_runs: Sequence[VariantRun],
    checks: Sequence[CheckResult],
    secrets: Mapping[str, str],
    connect: Connect = connect_langfuse,
) -> ExportResult:
    """Send the run to Langfuse at ``host``; raises nothing (see :func:`run_export`)."""
    return run_export(
        host, secrets,
        lambda api, sent: _send(api, info, cases, variant_runs, checks, secrets, sent),
        connect=connect)


def _send(api: Any, info: RunInfo, cases: Sequence[LoadedCase],
          variant_runs: Sequence[VariantRun], checks: Sequence[CheckResult],
          secrets: Mapping[str, str], sent: Sent) -> None:
    by_id = {case.id: case for case in cases if case.approved}
    retrieval_ids = sorted({result.case_id for run in variant_runs for result in run.result.cases
                            if result.case_id in by_id})
    check_ids = [check.case_id for check in checks if check.case_id in by_id]
    # Every payload is built and redacted before the first one leaves.
    items: list[dict[str, Any]] = []
    traces: list[list[dict[str, Any]]] = []
    scores: list[dict[str, Any]] = []
    if retrieval_ids:
        dataset = api.datasets.create(name=RETRIEVAL_DATASET)
        items += [redact(_retrieval_item(by_id[case_id]), secrets) for case_id in retrieval_ids]
        for run in variant_runs:
            if run.result.status != "ok":
                continue
            experiment = _experiment(info, run.phase, run.variant.name)
            for result in run.result.cases:
                if result.case_id not in by_id:
                    continue
                spans = redact(_retrieval_spans(info, run, result, dataset.id, experiment),
                               secrets)
                traces.append(spans)
                scores += redact(_metric_scores(info, result, spans[0]), secrets)
            scores += redact(_run_scores(info, experiment, run.run_scores), secrets)
    if check_ids:
        dataset = api.datasets.create(name=SEARCH_DATASET)
        items += [redact(_search_item(by_id[case_id]), secrets) for case_id in check_ids]
        experiment = _experiment(info, SEARCH_CHECKS_RUN, SEARCH_CHECKS_RUN)
        for check in checks:
            if check.case_id not in by_id:
                continue
            spans = redact(_check_spans(info, check, dataset.id, experiment), secrets)
            traces.append(spans)
            scores += redact(_check_scores(info, check, spans[0]), secrets)

    for item in items:
        api.dataset_items.create(**item)
    for spans in traces:
        send_trace(api, spans, sent, scope_name=_SCOPE_NAME)
    send_scores(api, scores, sent)


# --------------------------------------------------------------------------- payloads


@dataclass(frozen=True)
class _Experiment:
    id: str
    name: str
    phase: str
    variant: str


def _experiment(info: RunInfo, phase: str, variant: str) -> _Experiment:
    name = f"{info.run_id} {variant}" if phase in (variant, "gate") else \
        f"{info.run_id} {phase} {variant}"
    return _Experiment(stable_id(16, "experiment", info.run_id, phase, variant), name, phase,
                       variant)


def item_id(dataset: str, case_id: str) -> str:
    return f"{dataset}:{case_id}"


def _retrieval_item(loaded: LoadedCase) -> dict[str, Any]:
    case = loaded.case
    assert isinstance(case, RetrievalCase)
    return {
        "dataset_name": RETRIEVAL_DATASET,
        "id": item_id(RETRIEVAL_DATASET, case.id),
        "input": case.question,
        "expected_output": [
            [{"accession": a.accession, "start": a.start, "end": a.end} for a in item.alternatives]
            for item in case.evidence
        ],
        "metadata": {"case_id": case.id, "language": case.language, "split": case.split,
                     "filings": list(case.filings), "gating": case.gating,
                     "tags": list(case.tags)},
    }


def _search_item(loaded: LoadedCase) -> dict[str, Any]:
    content = dict(loaded.content)
    expected = {key: value for key, value in content.items()
                if key.startswith("expected_")}
    request = content.get("request", {"query": content.get("query")})
    return {
        "dataset_name": SEARCH_DATASET,
        "id": item_id(SEARCH_DATASET, loaded.id),
        "input": request,
        "expected_output": expected,
        "metadata": {"case_id": loaded.id, "kind": loaded.kind, "gating": loaded.case.gating,
                     "tags": list(loaded.case.tags)},
    }


def _attribute(key: str, value: str | int | float) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": value}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": value}}


def _root_span(info: RunInfo, experiment: _Experiment, dataset: str, dataset_id: str,
               case_id: str, name: str, values: Mapping[str, Any]) -> dict[str, Any]:
    trace_id = stable_id(32, "trace", info.run_id, experiment.phase, experiment.variant, case_id)
    span_id = stable_id(16, trace_id, "root")
    moment = nanoseconds(info.ended_at)
    attributes = {
        "langfuse.observation.type": "span",
        **values,
        "langfuse.trace.name": case_id,
        "langfuse.trace.metadata.run_id": info.run_id,
        "langfuse.trace.metadata.profile": info.profile,
        "langfuse.trace.metadata.case_id": case_id,
        "langfuse.trace.metadata.phase": experiment.phase,
        "langfuse.trace.metadata.variant": experiment.variant,
        "langfuse.trace.metadata.git_commit": info.git_commit,
        "langfuse.experiment.id": experiment.id,
        "langfuse.experiment.name": experiment.name,
        "langfuse.experiment.dataset.id": dataset_id,
        "langfuse.experiment.item.id": item_id(dataset, case_id),
        "langfuse.experiment.item.root_observation_id": span_id,
        "langfuse.experiment.metadata.git_commit": info.git_commit,
        "langfuse.experiment.metadata.configuration_digest": info.configuration_digest,
        "langfuse.experiment.metadata.corpus_digest": info.corpus_digest,
    }
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": _SPAN_KIND_INTERNAL,
        "startTimeUnixNano": moment,
        "endTimeUnixNano": moment,
        "attributes": [_attribute(key, value) for key, value in attributes.items()
                       if value is not None],
    }


def _retrieval_spans(info: RunInfo, run: VariantRun, result: CaseResult, dataset_id: str,
                     experiment: _Experiment) -> list[dict[str, Any]]:
    passages = [{"accession": p.accession, "start": p.start, "end": p.end, "label": p.label}
                for p in result.passages]
    return [_root_span(info, experiment, RETRIEVAL_DATASET, dataset_id, result.case_id,
                       "evidence search", {
                           "langfuse.observation.output": _json(passages),
                           "langfuse.experiment.metadata.variant": _json(
                               run.variant.model_dump(mode="json")),
                       })]


def _check_spans(info: RunInfo, check: CheckResult, dataset_id: str,
                 experiment: _Experiment) -> list[dict[str, Any]]:
    return [_root_span(info, experiment, SEARCH_DATASET, dataset_id, check.case_id,
                       f"{check.kind} search", {
                           "langfuse.observation.output": _json(
                               [mismatch.describe() for mismatch in check.mismatches]),
                       })]


def _score_time(info: RunInfo) -> str:
    return info.ended_at.isoformat()


def _metric_scores(info: RunInfo, result: CaseResult,
                   root: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": stable_id(32, root["traceId"], "score", name),
            "traceId": root["traceId"],
            "observationId": root["spanId"],
            "name": name,
            "value": float(getattr(result.metrics, name)),
            "dataType": "NUMERIC",
            "timestamp": _score_time(info),
        }
        for name in METRIC_SCORES
    ]


def _check_scores(info: RunInfo, check: CheckResult,
                  root: Mapping[str, Any]) -> list[dict[str, Any]]:
    score = {
        "id": stable_id(32, root["traceId"], "score", "search_check"),
        "traceId": root["traceId"],
        "observationId": root["spanId"],
        "name": "search_check",
        "value": "passed" if check.passed else "failed",
        "dataType": "CATEGORICAL",
        "timestamp": _score_time(info),
    }
    if check.mismatches:
        score["comment"] = "; ".join(mismatch.describe() for mismatch in check.mismatches)
    return [score]


def _run_scores(info: RunInfo, experiment: _Experiment,
                values: Mapping[str, float | str]) -> list[dict[str, Any]]:
    return [
        {
            "id": stable_id(32, experiment.id, "run score", name),
            "datasetRunId": experiment.id,
            "name": name,
            "value": value,
            "dataType": "CATEGORICAL" if isinstance(value, str) else "NUMERIC",
            "timestamp": _score_time(info),
        }
        for name, value in values.items()
    ]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
