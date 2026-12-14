"""Builders of agent sessions for the tests of the evaluation's scoring, gate and report."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sec_rag.agent_eval.cases import AnswerCase, BehaviourCase, TriggerCase
from sec_rag.agent_eval.trace import (
    AssistantMessage,
    CommandRecord,
    JsonRequest,
    SessionInfo,
    ToolCall,
    Trace,
    Turn,
    UserMessage,
)
from tests.test_agent_eval_cases import answer_case, behaviour_case, trigger_case

WHEN = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
ACCESSION = "0000000001-25-000001"
OTHER_ACCESSION = "0000000001-25-000002"


def tool(kind="shell", name="Bash", *, skill=None, paths=(), allowed=True, input=None):
    return ToolCall(
        kind=kind,
        name=name,
        skill=skill,
        paths=tuple(paths),
        input={} if input is None else input,
        allowed=allowed,
        time=WHEN,
    )


def skill_use(skill="sec-rag:sec-rag", *, allowed=True):
    return tool("skill_use", "Skill", skill=skill, allowed=allowed)


def message(text="The answer."):
    return AssistantMessage(text=text, time=WHEN)


def turn(*events, end="answer", source="prompt", usage=None, cost=None):
    return Turn(
        user=UserMessage(source=source, text="What the user wrote."),
        events=events,
        end=end,
        usage=usage,
        cost_estimate_usd=cost,
    )


def reply(*events, end="answer", source="reply"):
    return turn(*events, end=end, source=source)


_NOT_GIVEN = object()


def command(
    subcommand,
    request=_NOT_GIVEN,
    *,
    turn=1,
    status="ok",
    error_class=None,
    body=None,
    envelope=_NOT_GIVEN,
    exit_code=0,
    seconds=1.0,
):
    """A command record. ``request`` is the parsed JSON, a request record, or ``None`` for none."""
    if request is _NOT_GIVEN:
        request = None if subcommand in (None, "--version", "--help") else {}
    if isinstance(request, dict | list | str):
        request = JsonRequest(value=request)
    if envelope is _NOT_GIVEN:
        envelope = (
            None
            if subcommand in (None, "--version", "--help")
            else {"version": 1, "status": status, "body": body or {}, "error_class": error_class}
        )
    arguments = tuple(subcommand.split()) if subcommand else ("unknown",)
    return CommandRecord(
        turn=turn,
        arguments=arguments,
        subcommand=subcommand,
        request=request,
        exit_code=exit_code,
        envelope=envelope,
        started_at=WHEN,
        wall_time_seconds=seconds,
    )


def unfinished(subcommand, request=_NOT_GIVEN, *, turn=1):
    """A call that did not finish: no exit code, no envelope, no wall time."""
    return command(
        subcommand, request, turn=turn, envelope=None, exit_code=None, seconds=None
    )


def trace(
    *turns,
    commands=(),
    case_id="B1",
    layer="behaviour",
    agent="claude-small",
    adapter="claude",
    run_index=1,
    wall_seconds=30,
    run_id="run-1",
    started_after=0,
    rate_limits=(),
):
    return Trace(
        session=SessionInfo(
            run_id=run_id,
            case_id=case_id,
            layer=layer,
            agent=agent,
            adapter=adapter,
            model="model-a",
            run_index=run_index,
            started_at=WHEN + timedelta(seconds=started_after),
            ended_at=WHEN + timedelta(seconds=started_after + wall_seconds),
        ),
        init=None,
        turns=turns or (turn(skill_use(), message()),),
        commands=tuple(commands),
        rate_limits=tuple(rate_limits),
    )


def _case(model, content):
    return model.model_validate_json(json.dumps(content), strict=True)


def behaviour(*assertions, **changes):
    """A behaviour case with exactly these assertions (one that always holds when none)."""
    assertions = list(assertions) or [{"kind": "no_web"}]
    content = behaviour_case(assertions=assertions, **changes)
    return _case(BehaviourCase, content)


def answer(**changes):
    return _case(AnswerCase, answer_case(**changes))


def trigger(**changes):
    return _case(TriggerCase, trigger_case(**changes))
