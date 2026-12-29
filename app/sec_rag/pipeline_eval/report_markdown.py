"""``report.md``: the data of ``report.json`` (already redacted) as one readable document.

The order: the result and its reasons, the thresholds, the decision of a sweep, the deltas against
a baseline, then the layers (retrieval, search checks, sweep stages, service timings), the cases
and the warnings.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Data = Mapping[str, Any]

_HEADLINES = {
    "passed": "**Gate: PASSED (exit 0)**",
    "failed": "**Gate: FAILED (exit 1)**",
    "provisional": "**Graded (exit 0); the thresholds are provisional, so the exit code says only "
    "that the run could be graded, not that any threshold holds.**",
    "incomplete": "**INCOMPLETE (exit 2): the run could not be graded or could not finish.**",
    "complete": "**Complete (exit 0).**",
    "decided": "**Decided (exit 0).**",
}


def render_markdown(report: Data) -> str:
    parts = [
        f"# Pipeline evaluation: run {report['run_id']} (profile {report['profile']})",
        _headline(report),
        _thresholds(report.get("thresholds")),
        _decision(report.get("sweep")),
        _baseline(report.get("baseline")),
        _retrieval(report.get("retrieval")),
        _checks(report.get("search_checks")),
        _sweep(report.get("sweep")),
        _service(report.get("service")),
        _run(report),
        _section("Warnings", _bullets(report["warnings"])),
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


# --------------------------------------------------------------------------- helpers


def _number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _money(value: Any) -> str:
    return "unknown" if value is None else f"{value:.6f} USD"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _bullets(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body}" if body else ""


def _get(data: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)
    return data


# --------------------------------------------------------------------------- parts


def _headline(report: Data) -> str:
    lines = [_HEADLINES.get(report["status"], f"**{report['status']} (exit {report['exit_code']})**")]
    if report["incomplete_reasons"]:
        lines.append(_bullets(report["incomplete_reasons"]))
    return "\n\n".join(lines)


def _thresholds(thresholds: Data | None) -> str:
    if not thresholds:
        return ""
    rows = [
        (row["name"], _number(row["minimum"]), _number(row["value"]), row["counted"],
         {True: "yes", False: "NO", None: "not decided"}[row["met"]])
        for row in thresholds["results"]
    ]
    note = ("The thresholds are provisional: none of them is applied." if thresholds["provisional"]
            else "Each threshold is a minimum over the approved gating cases.")
    return _section("Thresholds", note + "\n\n" + _table(
        ("threshold", "minimum", "value", "gating cases", "holds"), rows))


def _decision(sweep: Data | None) -> str:
    if not sweep or not sweep.get("decision"):
        return ""
    decision = sweep["decision"]
    comparison = sweep["comparison"] or {}
    rows = [(c["name"], _number(c["value"], 4), f"{c['comparison']} {_number(c['limit'], 4)}",
             "yes" if c["met"] else "NO") for c in decision["conditions"]]
    lines = [
        f"Selected on the tuning split: `{sweep['selected']}`. Outcome on the confirmation "
        f"split: **{decision['outcome']}**.",
        f"Paired mean improvement {_number(comparison.get('mean_difference'), 4)}, "
        f"{_number(comparison.get('confidence'), 2)} interval "
        f"[{_number(comparison.get('lower'), 4)}, {_number(comparison.get('upper'), 4)}] over "
        f"{comparison.get('queries')} cases in {comparison.get('clusters')} filings "
        f"({comparison.get('replicates')} replicates, seed {comparison.get('seed')}).",
        _table(("condition", "value", "limit", "holds"), rows),
    ]
    return _section("Decision", "\n\n".join(lines))


def _baseline(baseline: Data | None) -> str:
    if not baseline:
        return ""
    lines = [f"Against run {baseline['run_id']} (profile {baseline['profile']})."]
    rows = []
    for name, figures in baseline["variants"].items():
        for figure, change in figures.items():
            if figure == "model_change":
                continue
            rows.append((name + (" (model changed)" if figures["model_change"] else ""), figure,
                         _number(change["baseline"], 4), _number(change["now"], 4),
                         _number(change["delta"], 4)))
    for kind, change in baseline["search_checks"].items():
        rows.append((f"{kind} checks", "pass share", _number(change["baseline"]),
                     _number(change["now"]), _number(change["delta"])))
    for block, changes in baseline["service"].items():
        for figure, change in changes.items():
            rows.append((block, f"client {figure} seconds", _number(change["baseline"]),
                         _number(change["now"]), _number(change["delta"])))
    if rows:
        lines.append(_table(("what", "figure", "baseline", "now", "delta"), rows))
    else:
        lines.append("The two reports share no figure.")
    return _section("Deltas", "\n\n".join(lines))


def _variant_rows(variants: Sequence[Data], with_interval: bool) -> str:
    header = ["variant", "status", "approved cases", "recall at budget", "recall at k",
              "reciprocal rank", "returned characters", "latency p50 / p95 s", "cost per query",
              "cost per indexed filing"]
    if with_interval:
        header.insert(4, "difference to production [interval]")
    rows = []
    for row in variants:
        metrics = row["metrics"] or {}
        latency = row["latency"] or {}
        cells = [f"`{row['name']}`", row["status"], row["approved_cases"],
                 _number(metrics.get("evidence_recall_at_budget")),
                 _number(metrics.get("recall_at_k")), _number(metrics.get("reciprocal_rank")),
                 _number(metrics.get("returned_characters"), 0),
                 f"{_number(latency.get('p50'))} / {_number(latency.get('p95'))}",
                 _money(row["costs"]["per_query"]), _money(row["costs"]["per_indexed_filing"])]
        if with_interval:
            interval = row.get("interval")
            cells.insert(4, "" if not interval else
                         f"{interval['mean_difference']:+.3f} "
                         f"[{interval['lower']:+.3f}, {interval['upper']:+.3f}]")
        rows.append(cells)
    return _table(header, rows)


def _languages(variants: Sequence[Data]) -> str:
    rows = [(f"`{row['name']}`", language, _number(metrics["evidence_recall_at_budget"]),
             _number(metrics["recall_at_k"]), _number(metrics["reciprocal_rank"]))
            for row in variants for language, metrics in row["by_language"].items()]
    return _table(("variant", "language", "recall at budget", "recall at k", "reciprocal rank"),
                  rows) if rows else ""


def _retrieval(retrieval: Data | None) -> str:
    if not retrieval:
        return ""
    variants = retrieval["variants"]
    parts = [_variant_rows(variants, with_interval=False), _languages(variants)]
    for row in variants:
        if row["reason"]:
            parts.append(f"`{row['name']}` did not run: {row['reason']}")
        parts.append(
            f"`{row['name']}`: {row['cases']} cases, {row['gating_cases']} gating, recall at "
            f"budget over the gating cases {_number(row['gating_recall'])}; tokens: query "
            f"embedding {_number(row['query_embedding_tokens'])}, rerank "
            f"{_number(row['rerank_tokens'])}, index {_number(row['index_embedding_tokens'])} "
            f"over {row['indexed_filings']} filings and {row['chunks']} chunks; reranker "
            f"fallbacks {row['reranker_fallbacks']}.")
    return _section("Retrieval", "\n\n".join(part for part in parts if part))


def _checks(checks: Data | None) -> str:
    if not checks:
        return ""
    rows = [(kind["kind"], kind["counted"], kind["passed"], kind["unapproved"])
            for kind in checks["kinds"]]
    parts = [_table(("kind", "approved cases", "passed", "not approved"), rows)]
    failed = [f"{case['case_id']} ({case['kind']}{'' if case['gates'] else ', not gating'}): "
              + "; ".join(case["mismatches"]) for case in checks["cases"] if not case["passed"]]
    if failed:
        parts.append("Failing cases:\n\n" + _bullets(failed))
    if checks["stopped"]:
        parts.append(f"Stopped before the last case: {checks['stopped']}")
    return _section("Search checks", "\n\n".join(parts))


def _sweep(sweep: Data | None) -> str:
    if not sweep:
        return ""
    parts = []
    for stage in [*sweep["stages"], *([sweep["confirmation"]] if sweep["confirmation"] else [])]:
        parts.append(f"### {stage['name']} ({stage['split']} split), selected: "
                     f"`{stage['selected']}`")
        parts.append(_variant_rows(stage["variants"], with_interval=True))
        not_run = [f"`{row['name']}`: {row['reason']}" for row in stage["variants"]
                   if row["status"] != "ok"]
        if not_run:
            parts.append("Not run:\n\n" + _bullets(not_run))
    return _section("Sweep", "\n\n".join(parts))


def _latency(latency: Any) -> str:
    if latency == "unavailable":
        return "unavailable"
    if not latency:
        return "none"
    return (f"n {latency['n']}, p50 {_number(latency['p50'])}, p95 {_number(latency['p95'])}, "
            f"max {_number(latency['maximum'])}")


def _indexing_waits(samples: Sequence[Data]) -> str:
    """How the indexing times treat what the evaluation itself waited."""
    waited = [sample["waited_seconds"] for sample in samples
              if sample["wall_seconds"] is not None and sample["waited_seconds"] > 0]
    text = ("with the intervals and pacing of the `jobs status` polls, without the pacing wait "
            "before `filings index` and gateway retry delays")
    if not waited:
        return text
    return (f"{text} (left out of {len(waited)} indexed bundles, up to "
            f"{_number(max(waited))} s)")


def _stage_events_state(service: Data) -> str:
    """``available``; after a failed reading, whether any stage events are reported at all."""
    if service["events_available"]:
        return "available"
    some = isinstance(service["indexing"]["stages"], Mapping) or any(
        block["events"] != "unavailable" for block in service["search"])
    return "partly unavailable" if some else "unavailable"


def _service(service: Data | None) -> str:
    if not service:
        return ""
    indexing = service["indexing"]
    parts = [
        f"Target: {service['target']}. Requests sent: {service['requests_sent']} "
        f"({service['index_requests_sent']} `filings index`), gateway retries "
        f"{service['gateway_retries']}, stage events {_stage_events_state(service)}."
        + (f" Stopped: {service['stopped']}." if service["stopped"] else ""),
        f"Cold indexing: {indexing['indexed']} of {indexing['bundles']} bundles indexed, "
        f"{indexing['failed']} failed; client wall seconds {_latency(indexing['wall'])}, "
        f"{_indexing_waits(service['indexing_samples'])}; "
        f"share explained by the stage events {_number(indexing['explained_share'])}.",
    ]
    stages = indexing["stages"]
    if isinstance(stages, Mapping):
        parts.append(_table(("indexing stage", "seconds"),
                            [(name, _latency(value)) for name, value in stages.items()]))
    rows = []
    for block in service["search"]:
        stage_text = block["stages"] if isinstance(block["stages"], str) else "; ".join(
            f"{name}: {_latency(value)}" for name, value in block["stages"].items())
        rows.append((block["command"], block["level"], block["requests"], block["errors"],
                     _latency(block["client"]), block["events"], stage_text,
                     _number(block["explained_share"])))
    if rows:
        parts.append(_table(("command", "concurrency", "requests", "errors", "client seconds",
                             "events", "stage seconds", "explained share"), rows))
    costs = service["costs"]
    if costs:
        parts.append(
            f"Costs at the prices of {costs['price_date']}: per indexed filing "
            f"{_money(costs['per_indexed_filing'])}, per 1,000 chunks "
            f"{_money(costs['per_1000_chunks'])}, per evidence query {_money(costs['per_query'])} "
            f"({costs['indexed_filings']} jobs, {costs['queries']} queries)."
            + ("".join(f" Unknown: {reason}." for reason in costs["unknown"])))
    return _section("Service", "\n\n".join(parts))


def _run(report: Data) -> str:
    counts = [(kind, values["cases"], values["approved"], values["gating"])
              for kind, values in report["cases"].items()]
    lines = [
        f"- Started {report['started_at']}, ended {report['ended_at']}",
        f"- Git commit {report['git_commit'] or 'unknown'}"
        + (" with uncommitted changes" if report["uncommitted_changes"] else ""),
        f"- Configuration digest {report['configuration_digest']}",
        f"- Corpus digest {report['corpus_digest']}, parser {report['parser_version'] or 'unknown'}",
        f"- Prices read on {report['prices_read_on']} (nominal prices, also inside a free tier)",
    ]
    return _section("Run", "\n".join(lines) + "\n\n" + _table(
        ("kind", "cases", "approved", "gating"), counts))
