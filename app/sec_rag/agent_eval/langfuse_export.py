"""The optional export of a run to Langfuse, for viewing and comparing runs.

:func:`export_run` mirrors the cases of a run as items of one dataset, sends each session as
one trace with observations for its user turns, tool calls and ``sec-rag`` commands, and one
score per check. The sessions of one run and agent configuration form one dataset run, which
Langfuse builds from the experiment attributes of the spans. The gate never reads any of it,
and whatever fails here becomes a warning for the report.

What leaves the machine is what the payload functions below put into a payload, and nothing
else: run id, case id, layer, agent configuration, model, run index, git commit, the user
messages, the agent's messages, tool kinds and inputs, command subcommand, request and
envelope, exit codes, durations (as the start and end times of observations), token usage,
cost estimate, the verdicts of the checks with their reasons, and the arm of the comparison
that the session belongs to (``settings.arm_name``), as a tag of its trace and in its metadata;
beside these, the ids that tie the payloads together. A further field needs a deliberate change here. All of it
passes the exact-value redaction of the trace module before it is sent.

The connection, the counting of what Langfuse accepted and the sending of traces and scores
are those of :mod:`sec_rag.langfuse_client`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from sec_rag.agent_eval.assertions import Check
from sec_rag.agent_eval.cases import Case
from sec_rag.agent_eval.gate import GateResult
from sec_rag.agent_eval.report import RunMetadata
from sec_rag.agent_eval.session_plan import RunPlan
from sec_rag.agent_eval.settings import arm_name
from sec_rag.agent_eval.trace import (
    CommandRecord,
    JsonRequest,
    ToolCall,
    Trace,
    Turn,
    redact,
)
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

# The dataset whose items mirror the cases, over all runs.
DATASET_NAME = "sec-rag-agent-evaluation"
_SCOPE_NAME = "sec_rag.agent_eval"
_SPAN_KIND_INTERNAL = 1
# The usage type under which a token count of the trace is sent. Langfuse computes a cost of its
# own, for an observation that brings none, from every usage type that the price list of its model
# names, so these are names that no price list uses. It still sums those with "input" and
# "output" as the input and the output tokens.
_USAGE_TYPES = {
    "input_tokens": "input_all_tokens",
    "output_tokens": "output_all_tokens",
    "cache_read_tokens": "cache_read_part_tokens",
    "cache_write_tokens": "cache_write_part_tokens",
}


def export_run(
    plan: RunPlan,
    gate: GateResult,
    run: RunMetadata,
    *,
    secrets: Mapping[str, str],
    connect: Connect = connect_langfuse,
) -> ExportResult:
    """Send the sessions of ``gate`` to Langfuse, unless the export is off for this run.

    ``secrets`` (name to value) are the secrets in play, among them :data:`~sec_rag.langfuse_client.SECRET_NAMES`.
    Prints the number of units sent. It raises nothing: pass the warnings of the result on
    to :func:`~sec_rag.agent_eval.report.write_report`.
    """
    if not plan.langfuse_export:
        return ExportResult()
    return run_export(
        plan.settings.langfuse.host,
        secrets,
        lambda api, sent: _send(api, plan, gate, run, secrets, sent),
        connect=connect,
    )


# --------------------------------------------------------------------------- sending


def _send(
    api: Any,
    plan: RunPlan,
    gate: GateResult,
    run: RunMetadata,
    secrets: Mapping[str, str],
    sent: Sent,
) -> None:
    assessments = [
        session.assessment
        for configuration in gate.configurations
        for case in configuration.cases
        for session in case.sessions
    ]
    if not assessments:
        return
    dataset = api.datasets.create(name=DATASET_NAME)
    cases = {item.id: (layer, item.case) for layer, items in plan.cases.items() for item in items}
    # Every payload is built and redacted before the first one that holds data of the run
    # leaves, so that data that cannot be searched for secrets stops the export as a whole.
    items = [
        redact(_dataset_item(layer, case), secrets)
        for case_id, (layer, case) in cases.items()
        if any(assessment.case_id == case_id for assessment in assessments)
    ]
    agents = {agent.name: agent for agent in plan.profile.agents}
    traces, scores = [], []
    for assessment in assessments:
        # Redacted before the payloads are built as well: a request that is not JSON can be
        # searched in every encoding only while it is still bytes.
        trace = Trace.model_validate(redact(assessment.trace.model_dump(mode="python"), secrets))
        # The index state is that of the answer layer; the other layers use no index.
        index = plan.profile.index if trace.session.layer == "answer" else None
        agent = agents[trace.session.agent]
        arm = arm_name(skill=agent.skill, web=agent.web, index=index)
        spans = redact(_spans(trace, run.git_commit, dataset.id, arm), secrets)
        traces.append(spans)
        scores += redact(_scores(trace, assessment.checks, spans[0]), secrets)

    for item in items:
        api.dataset_items.create(**item)
    for spans in traces:
        send_trace(api, spans, sent, scope_name=_SCOPE_NAME)
    send_scores(api, scores, sent)


# --------------------------------------------------------------------------- payloads


def _dataset_item_id(case_id: str) -> str:
    return f"{DATASET_NAME}:{case_id}"


def _dataset_item(layer: str, case: Case) -> dict[str, Any]:
    """A case as the item that its sessions are linked to: its first user message."""
    # An answer case calls its prompt a question.
    prompt = getattr(case, "prompt", None) or case.question
    return {
        "dataset_name": DATASET_NAME,
        "id": _dataset_item_id(case.id),
        "input": prompt,
        "metadata": {"case_id": case.id, "layer": layer},
    }


def _spans(
    trace: Trace, git_commit: str | None, dataset_id: str, arm: str
) -> list[dict[str, Any]]:
    """The observations of one session as OTLP spans, the root (the session) first."""
    session = trace.session
    trace_id = _trace_id(trace)
    root_id = stable_id(16, trace_id, "session")
    # On every span: Langfuse reads the trace and the dataset run from each observation.
    shared = {
        "langfuse.trace.name": session.case_id,
        "langfuse.trace.metadata.run_id": session.run_id,
        "langfuse.trace.metadata.case_id": session.case_id,
        "langfuse.trace.metadata.layer": session.layer,
        "langfuse.trace.metadata.agent_configuration": session.agent,
        "langfuse.trace.metadata.model": session.model,
        "langfuse.trace.metadata.run_index": session.run_index,
        "langfuse.trace.metadata.git_commit": git_commit,
        "langfuse.trace.metadata.arm": arm,
        "langfuse.trace.tags": (arm,),
        "langfuse.experiment.id": stable_id(16, "experiment", session.run_id, session.agent),
        "langfuse.experiment.name": f"{session.run_id} {session.agent}",
        "langfuse.experiment.dataset.id": dataset_id,
        "langfuse.experiment.item.id": _dataset_item_id(session.case_id),
        "langfuse.experiment.item.root_observation_id": root_id,
    }

    def span(
        span_id: str,
        parent: str | None,
        name: str,
        kind: str,
        start: datetime,
        end: datetime,
        values: Mapping[str, str | int | tuple[str, ...] | None],
    ) -> dict[str, Any]:
        attributes = {"langfuse.observation.type": kind, **values, **shared}
        return {
            "traceId": trace_id,
            "spanId": span_id,
            **({} if parent is None else {"parentSpanId": parent}),
            "name": name,
            "kind": _SPAN_KIND_INTERNAL,
            "startTimeUnixNano": nanoseconds(start),
            "endTimeUnixNano": nanoseconds(end),
            "attributes": [
                {"key": key, "value": _attribute_value(value)}
                for key, value in attributes.items()
                if value is not None
            ],
        }

    first = trace.turns[0] if trace.turns else None
    spans = [
        span(
            root_id,
            None,
            "session",
            "agent",
            session.started_at,
            session.ended_at,
            {
                "langfuse.observation.input": None if first is None else first.user.text,
                "langfuse.observation.output": (
                    None if first is None else _json(_messages(trace.turns[-1]))
                ),
            },
        )
    ]
    # A turn has no times of its own: it lasts from the end of the one before it, the first
    # one from the start of the session, to the last thing recorded in it.
    started = session.started_at
    for number, turn in enumerate(trace.turns, start=1):
        calls = [event for event in turn.events if isinstance(event, ToolCall)]
        commands = [record for record in trace.commands if record.turn == number]
        ended = max(
            [started]
            + [event.time for event in turn.events]
            + [_command_end(record) for record in commands]
        )
        turn_id = stable_id(16, trace_id, "turn", number)
        cost = turn.cost_estimate_usd
        spans.append(
            span(
                turn_id,
                root_id,
                f"user turn {number}",
                # The observation type under which Langfuse shows tokens and cost.
                "generation",
                started,
                ended,
                {
                    "langfuse.observation.input": turn.user.text,
                    "langfuse.observation.output": _json(_messages(turn)),
                    "langfuse.observation.model.name": session.model,
                    "langfuse.observation.usage_details": _usage(turn),
                    "langfuse.observation.cost_details": (
                        None if cost is None else _json({"total": cost})
                    ),
                },
            )
        )
        spans += [
            span(
                stable_id(16, trace_id, "tool", number, index),
                turn_id,
                call.kind,
                "tool",
                call.time,
                call.time,
                {"langfuse.observation.input": _json(call.input)},
            )
            for index, call in enumerate(calls)
        ]
        spans += [
            span(
                stable_id(16, trace_id, "command", number, index),
                turn_id,
                "sec-rag" if record.subcommand is None else f"sec-rag {record.subcommand}",
                "tool",
                record.started_at,
                _command_end(record),
                {
                    "langfuse.observation.input": _request(record),
                    "langfuse.observation.output": (
                        None if record.envelope is None else _json(record.envelope)
                    ),
                    "langfuse.observation.metadata.exit_code": record.exit_code,
                },
            )
            for index, record in enumerate(commands)
        ]
        started = ended
    return spans


def _attribute_value(value: str | int | tuple[str, ...]) -> dict[str, Any]:
    """An attribute value of OTLP: a number, a text or a list of texts."""
    if isinstance(value, tuple):
        return {"arrayValue": {"values": [{"stringValue": item} for item in value]}}
    return {"intValue" if isinstance(value, int) else "stringValue": value}


def _scores(
    trace: Trace, checks: Sequence[Check], root: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """One score per check of a session, on its root observation.

    The id and the time of a score follow from the session and the check alone, so that
    sending a run again replaces its scores.
    """
    return [
        {
            "id": stable_id(32, root["traceId"], "score", check.id),
            "traceId": root["traceId"],
            "observationId": root["spanId"],
            "name": check.id,
            "value": check.outcome,
            "dataType": "CATEGORICAL",
            "comment": check.detail,
            "timestamp": trace.session.ended_at.isoformat(),
        }
        for check in checks
    ]


def _trace_id(trace: Trace) -> str:
    session = trace.session
    return stable_id(
        32, "trace", session.run_id, session.agent, session.case_id, session.run_index
    )


def _usage(turn: Turn) -> str | None:
    usage = {} if turn.usage is None else turn.usage.model_dump(exclude_none=True)
    counts = {_USAGE_TYPES[name]: count for name, count in usage.items()}
    if "input_tokens" in usage and "output_tokens" in usage:
        # The cache counts are parts of the input, so the total must not add them again, as
        # Langfuse would when it is given none.
        counts["total"] = usage["input_tokens"] + usage["output_tokens"]
    return _json(counts) if counts else None


def _messages(turn: Turn) -> list[str]:
    return [event.text for event in turn.events if event.type == "assistant_message"]


def _command_end(record: CommandRecord) -> datetime:
    return record.started_at + timedelta(seconds=record.wall_time_seconds or 0)


def _request(record: CommandRecord) -> str | None:
    request = record.request
    if request is None:
        return None
    if isinstance(request, JsonRequest):
        return _json(request.value)
    return request.data.decode("utf-8", errors="replace")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
