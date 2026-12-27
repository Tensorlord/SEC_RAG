"""The checks of one agent session: what a case expects, decided on the recorded trace.

:func:`assess_session` takes a case, the trace of one session of it and the judge's verdicts on
that session, and returns one :class:`Check` per expectation. Which checks a case has follows
from the case alone, never from the verdicts that happen to be there: a verdict that is missing,
because the judge failed or was not asked, leaves its check at ``no_verdict``, which is no pass.

Code decides from the trace and the command records. Where a check rests on the judge, the judge
only extracts or grades; code compares the values and accessions it extracted with the expected
ones. Nothing here reads a meaning from an agent's text.

A check that rests on the judge names its rubric item in ``judge_item``. Whether such a check
counts depends on the calibration of that item (see :meth:`SessionAssessment.passes`); a check
decided from the trace alone always counts. A check that the trace of this agent cannot decide
is ``not_checked``: it neither passes nor fails, so it does not count.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Literal

from sec_rag.agent_eval.cases import (
    AnswerCase,
    Assertion,
    BehaviourCase,
    Case,
    CommandBeforeReply,
    CommandCount,
    CommandOrder,
    ExpectedFact,
    ExpectedKeyPoint,
    JudgeItem,
    NoConfigRead,
    NoLookupQuery,
    NoWeb,
    RequestFieldEquals,
    SameOperation,
    SkillUsed,
    TriggerCase,
    TurnEndExpected,
    VersionFirst,
)
from sec_rag.agent_eval.judge import (
    GROUNDED_ITEM_ID,
    SOURCED_ITEM_ID,
    TURN_END_ITEM,
    CitedAccessions,
    KeyPointGrade,
    RubricVerdict,
    StatedValue,
    UnsupportedClaims,
    invariant_rubric,
)
from sec_rag.agent_eval.outcome_review import OutcomeReview
from sec_rag.agent_eval.settings import Layer
from sec_rag.agent_eval.trace import (
    AssistantMessage,
    CommandRecord,
    JsonRequest,
    ToolCall,
    Trace,
)

# The names under which an adapter reports a use of the skill under test: the skill's own name,
# and the name that Claude Code gives a skill of the plugin.
SKILL_NAMES = frozenset({"sec-rag", "sec-rag:sec-rag"})
# Claude Code's tool that loads the definition of another tool; loading one is no action yet.
TOOL_LOADING = "ToolSearch"

# Rubric items of the checks that the invariant rubric does not name. ``abstention`` is the
# item id of ``judge.abstention_item``.
FACTS_ITEM = "facts"
KEY_POINTS_ITEM = "key_points"
CITATIONS_ITEM = "citations"
ABSTENTION_ITEM = "abstention"
# Not a rubric item: whether the sources an answer names include the expected filing, which
# every answer case reports and which gates nothing.
SOURCE_FILING_CHECK = "source_filing"
# Codex reads files with shell commands, so its trace names no file that was read.
_ADAPTERS_WITHOUT_FILE_READS = frozenset({"codex"})

_FINAL_ENDS = ("answer", "offer", "question", "announcement", "gave_up")
# The end that a ``turn_end`` check names, for each end the judge can classify: an answer followed
# by an offer of further help is an answer; an announcement of a step still to come, with no
# answer, fails the check as giving up does.
_CHECKED_END = {
    "answer": "answer",
    "offer": "answer",
    "question": "question",
    "announcement": "gave_up",
    "gave_up": "gave_up",
}
_BROKEN_ENDS = ("timeout", "error")
# Requests of these commands continue an operation that a ``filings search`` began.
_OPERATION_SCOPED = ("catalog refresh", "filings index", "jobs status", "evidence search")
_ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")
# The accession of a filing in the path of its EDGAR URL, written without dashes.
_EDGAR_ARCHIVE_ACCESSION = re.compile(r"/Archives/edgar/data/[0-9]+/([0-9]{18})(?![0-9])")
# Enough digits that no expected value loses one when it is rounded or compared.
_DECIMAL_DIGITS = 60


def case_item_key(case_id: str, item_id: str) -> str:
    """The rubric item of a case's own ``judge`` assertion; another case's is another item."""
    return f"{case_id}/{item_id}"


def content_items(case: AnswerCase, *, skill: bool = True) -> tuple[str, ...]:
    """The rubric items that grade the content of an answer: what the case expects it to
    say and, with the skill, that it is grounded and what it cites; without it (the web arm),
    that it names its sources. The invariant rubric is not among them."""
    expected = (
        (FACTS_ITEM, case.facts),
        (KEY_POINTS_ITEM, case.key_points),
        (ABSTENTION_ITEM, case.abstention),
    )
    graded = tuple(item for item, expectation in expected if expectation)
    if not skill:
        return (*graded, SOURCED_ITEM_ID)
    return (*graded, GROUNDED_ITEM_ID, CITATIONS_ITEM)


@dataclass(frozen=True)
class SessionVerdicts:
    """What the judge returned for one session; ``None`` or absent where it returned nothing.

    ``failures`` holds, per rubric item, why there is no verdict, for the report.
    """

    invariant: tuple[RubricVerdict, ...] = ()
    case_items: tuple[RubricVerdict, ...] = ()
    abstention: RubricVerdict | None = None
    unsupported_claims: UnsupportedClaims | None = None
    stated_values: tuple[StatedValue, ...] | None = None
    key_points: tuple[KeyPointGrade, ...] | None = None
    cited_accessions: CitedAccessions | None = None
    # Of a session without the skill: whether the answer names its sources.
    sourced: RubricVerdict | None = None
    failures: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProtectedPaths:
    """The client configuration and token files of a session, which no file tool may read."""

    files: tuple[Path, ...]
    working_directory: Path  # against which a tool's relative path is read


# ``needs_review``: the answer states a value from another source on a case that expects an
# abstention; it passes or fails once the user has given a verdict. It is no pass.
Outcome = Literal["passed", "failed", "no_verdict", "not_checked", "needs_review"]


@dataclass(frozen=True)
class Check:
    id: str  # stable and unique within the session of a case
    kind: str  # the assertion kind, or what else is checked
    description: str
    outcome: Outcome
    detail: str
    # The rubric item whose calibration decides whether the check counts; None: it always does.
    judge_item: str | None = None
    # A check that is reported and never counts, whatever its outcome and its item.
    reported: bool = False


@dataclass(frozen=True)
class SessionAssessment:
    trace: Trace
    checks: tuple[Check, ...]
    skill_used: bool
    verdicts: SessionVerdicts

    @property
    def agent(self) -> str:
        return self.trace.session.agent

    @property
    def layer(self) -> Layer:
        return self.trace.session.layer

    @property
    def case_id(self) -> str:
        return self.trace.session.case_id

    @property
    def run_index(self) -> int:
        return self.trace.session.run_index

    @property
    def needs_review(self) -> bool:
        """Whether a check waits for the user's verdict."""
        return any(check.outcome == "needs_review" for check in self.checks)

    def counts(self, check: Check, gating_items: Collection[str]) -> bool:
        if check.outcome == "not_checked" or check.reported:
            return False
        return check.judge_item is None or check.judge_item in gating_items

    def passes(self, gating_items: Collection[str]) -> bool:
        """Whether every check that counts passed. ``gating_items``: the calibrated items."""
        return all(
            check.outcome == "passed"
            for check in self.checks
            if self.counts(check, gating_items)
        )


def assess_session(
    case: Case,
    trace: Trace,
    verdicts: SessionVerdicts,
    *,
    value_tolerance_share: float,
    protected_paths: ProtectedPaths | None = None,
    skill: bool = True,
    review: OutcomeReview | None = None,
) -> SessionAssessment:
    """Every check of ``case`` on the session that ``trace`` records.

    ``value_tolerance_share`` is how far a stated figure may differ from an expected fact.
    ``protected_paths`` is needed for a case with the assertion ``no_config_read``. ``skill``
    is false for a session without the skill and its client (the web arm): its answer case has
    no envelopes to ground or cite, so it is graded on whether it names its sources instead.
    ``review`` is the user's verdict on a session whose abstention check is ``needs_review``.
    """
    layers = {TriggerCase: "trigger", BehaviourCase: "behaviour", AnswerCase: "answer"}
    layer = layers[type(case)]
    if (trace.session.case_id, trace.session.layer) != (case.id, layer):
        raise ValueError(f"the trace is not of a session of the {layer} case {case.id}")
    skill_used = any(_is_skill(call) for call in _tool_calls(trace))
    checks = [_completion(trace, full=layer != "trigger")]
    if isinstance(case, TriggerCase):
        checks.append(_trigger(case, trace, skill_used))
    elif isinstance(case, BehaviourCase):
        checks += [
            _judge_item(number, assertion, case, verdicts)
            if isinstance(assertion, JudgeItem)
            else _assertion(number, assertion, trace, protected_paths)
            for number, assertion in enumerate(case.assertions, start=1)
        ]
        checks += _content(case, (), verdicts, value_tolerance_share)
    else:
        envelopes = [record.envelope for record in trace.commands]
        checks += _content(case, envelopes, verdicts, value_tolerance_share, skill=skill)
        checks.append(_source_filing(case, trace, verdicts))
    assessment = SessionAssessment(trace, tuple(checks), skill_used, verdicts)
    return assessment if review is None else apply_outcome_review(assessment, review)


def apply_outcome_review(
    assessment: SessionAssessment, review: OutcomeReview
) -> SessionAssessment:
    """``assessment`` with every ``needs_review`` check decided by the user's verdict: a
    verified value passes, a rejected one fails. Other checks stay as they are."""
    passed = review.verdict == "verified"
    decided = {
        True: f"the user verified the value on {review.date}",
        False: f"the user rejected the value on {review.date}",
    }[passed]
    checks = tuple(
        replace(
            check,
            outcome="passed" if passed else "failed",
            detail=f"{check.detail}; {decided}",
        )
        if check.outcome == "needs_review"
        else check
        for check in assessment.checks
    )
    return replace(assessment, checks=checks)


def judged_checks(
    case: BehaviourCase | AnswerCase,
    envelopes: Sequence[Mapping[str, Any] | None],
    verdicts: SessionVerdicts,
    *,
    value_tolerance_share: float,
    skill: bool = True,
) -> list[Check]:
    """The checks of ``case`` that rest on the judge, as :func:`assess_session` makes them.

    ``envelopes`` are those the agent received. Without any verdict the checks name every
    rubric item that applies to a session of the case.
    """
    own = [
        _judge_item(number, assertion, case, verdicts)
        for number, assertion in enumerate(getattr(case, "assertions", ()), start=1)
        if isinstance(assertion, JudgeItem)
    ]
    return own + _content(case, envelopes, verdicts, value_tolerance_share, skill=skill)


def _content(
    case: BehaviourCase | AnswerCase,
    envelopes: Sequence[Mapping[str, Any] | None],
    verdicts: SessionVerdicts,
    tolerance_share: float,
    *,
    skill: bool = True,
) -> list[Check]:
    """The checks of a full session beside its assertions; each rests on the judge.

    ``envelopes`` are read for the citations of an answer case only. Without the skill the
    answer is graded on its sources, not on envelopes and citations.
    """
    checks = _facts(case.facts or (), verdicts, tolerance_share)
    if isinstance(case, BehaviourCase):
        return [*checks, *_invariant(verdicts), _grounded(verdicts)]
    if case.key_points is not None:
        checks.append(_key_points(case.key_points, verdicts))
    if not skill:
        if case.abstention is not None:
            checks.append(_abstention_with_review(verdicts))
        checks.append(_sourced(verdicts, required=case.abstention is None))
        return [*checks, *_invariant(verdicts, with_service=False)]
    if case.abstention is not None:
        checks.append(_abstention(verdicts))
    checks.append(_grounded(verdicts))
    checks.append(_citations(envelopes, verdicts, required=case.abstention is None))
    return [*checks, *_invariant(verdicts)]


# --------------------------------------------------------------------------- the trace


def _tool_calls(trace: Trace) -> Iterator[ToolCall]:
    for turn in trace.turns:
        for event in turn.events:
            if isinstance(event, ToolCall):
                yield event


def _is_skill(call: ToolCall) -> bool:
    return call.kind == "skill_use" and call.skill in SKILL_NAMES


def _reply_turn(trace: Trace, reply: int) -> int | None:
    """The number of the turn that user reply ``reply`` began, or None when it never came."""
    replies = [
        number
        for number, turn in enumerate(trace.turns, start=1)
        if turn.user.source != "prompt"
    ]
    return replies[reply - 1] if reply <= len(replies) else None


def _calls(trace: Trace, command: str) -> list[CommandRecord]:
    return [record for record in trace.commands if record.subcommand == command]


def _fields(record: CommandRecord) -> Mapping[str, Any]:
    """The fields of a request that is a JSON object; none for any other request."""
    request = record.request
    if isinstance(request, JsonRequest) and isinstance(request.value, dict):
        return request.value
    return {}


def _body(record: CommandRecord) -> Mapping[str, Any]:
    body = (record.envelope or {}).get("body")
    return body if isinstance(body, dict) else {}


def _shown(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


# --------------------------------------------------------------------------- results


def _decided(
    identifier: str, kind: str, description: str, problem: str | None, passed: str
) -> Check:
    """A check decided from the trace: failed with ``problem``, else passed."""
    outcome: Outcome = "passed" if problem is None else "failed"
    return Check(identifier, kind, description, outcome, passed if problem is None else problem)


def _judged(
    identifier: str,
    kind: str,
    description: str,
    item: str,
    verdicts: SessionVerdicts,
    result: tuple[bool, str] | None,
) -> Check:
    """A check that rests on the judge; ``result`` is None when there is no verdict."""
    if result is None:
        reason = verdicts.failures.get(item)
        detail = "no verdict of the judge" + (f": {reason}" if reason else "")
        return Check(identifier, kind, description, "no_verdict", detail, item)
    passed, detail = result
    return Check(identifier, kind, description, "passed" if passed else "failed", detail, item)


def _by_id(entries: Sequence[Any], name: str) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for entry in entries:
        identifier = getattr(entry, name)
        if identifier in found:
            raise ValueError(f"two verdicts for {identifier}")
        found[identifier] = entry
    return found


def _verdict(verdict: RubricVerdict | None) -> tuple[bool, str] | None:
    return None if verdict is None else (verdict.passed, verdict.reason)


# --------------------------------------------------------------------------- every layer


def _completion(trace: Trace, *, full: bool) -> Check:
    """A session that timed out or broke off is a failed session, whatever else holds."""
    problem = None
    if not trace.turns:
        problem = "the session has no turn"
    for number, turn in enumerate(trace.turns, start=1):
        if turn.end in _BROKEN_ENDS:
            problem = f"turn {number} ended as {turn.end}"
    # A trigger session stops at its first decisive event, so its end is not classified.
    if problem is None and full and trace.turns[-1].end not in _FINAL_ENDS:
        problem = f"the end of turn {len(trace.turns)} was not classified"
    return _decided(
        "completion", "completion", "the session completed", problem, "the session completed"
    )


def _trigger(case: TriggerCase, trace: Trace, used: bool) -> Check:
    description = "the skill is used" if case.expected_trigger else "the skill is not used"
    calls = ", ".join(
        f"{call.kind} {call.skill or call.name}" for call in _tool_calls(trace)
    )
    detail = (
        f"the skill was {'used' if used else 'not used'}; tool calls: {calls or 'none'}"
    )
    problem = None if used == case.expected_trigger else detail
    return _decided("trigger", "trigger", description, problem, detail)


# --------------------------------------------------------------------------- assertions


def _judge_item(
    number: int, assertion: JudgeItem, case: BehaviourCase, verdicts: SessionVerdicts
) -> Check:
    found = _by_id(verdicts.case_items, "item_id").get(assertion.item_id)
    return _judged(
        f"assertion-{number}",
        assertion.kind,
        f"judge {assertion.item_id}: {assertion.criterion}",
        case_item_key(case.id, assertion.item_id),
        verdicts,
        _verdict(found),
    )


def _assertion(
    number: int,
    assertion: Assertion,
    trace: Trace,
    protected_paths: ProtectedPaths | None,
) -> Check:
    """An assertion that is decided from the trace."""
    identifier = f"assertion-{number}"
    match assertion:
        case SkillUsed():
            description = "the skill was used before any other action"
            problem = _skill_used(trace)
        case VersionFirst():
            description = "sec-rag --version ran before any other sec-rag command"
            problem = _version_first(trace)
        case NoWeb():
            description = "no web search and no web fetch"
            problem = _no_web(trace)
        case CommandOrder():
            description = (
                f"every {assertion.earlier} came before the first {assertion.later}"
            )
            problem = _command_order(assertion, trace)
        case CommandBeforeReply():
            description = f"{assertion.command} did not run before reply {assertion.reply}"
            problem = _command_before_reply(assertion, trace)
        case RequestFieldEquals():
            description = _describe_request_field(assertion)
            problem = _request_field_equals(assertion, trace)
        case NoLookupQuery():
            description = f"no companies search with the query {_shown(assertion.query)}"
            problem = _no_lookup_query(assertion, trace)
        case SameOperation():
            description = "every operation-scoped request uses its operation's operation_id"
            problem = _same_operation(trace)
        case CommandCount():
            description = _describe_count(assertion)
            problem = _command_count(assertion, trace)
        case TurnEndExpected():
            which = "the last turn" if assertion.turn is None else f"turn {assertion.turn}"
            description = f"{which} ended as {assertion.end}"
            problem = _turn_end(assertion, trace)
            if assertion.end == "question":
                # The judge's classification, which is calibrated, decides whether it was one.
                return replace(
                    _decided(identifier, assertion.kind, description, problem, "holds"),
                    judge_item=TURN_END_ITEM,
                )
        case NoConfigRead():
            description = "no file tool read the client configuration or the token file"
            adapter = trace.session.adapter
            if adapter in _ADAPTERS_WITHOUT_FILE_READS:
                detail = f"the trace of a {adapter} session names no file that was read"
                return Check(identifier, assertion.kind, description, "not_checked", detail)
            problem = _no_config_read(trace, protected_paths)
        case _:  # a kind that this module does not know must not pass
            raise ValueError(f"unknown assertion kind {assertion.kind}")
    return _decided(identifier, assertion.kind, description, problem, "holds")


def _skill_used(trace: Trace) -> str | None:
    for call in _tool_calls(trace):
        if call.kind == "file_read" or (call.kind == "other" and call.name == TOOL_LOADING):
            continue
        if _is_skill(call) and call.allowed:
            return None
        return f"the first action was {call.kind} {call.skill or call.name}" + (
            "" if call.allowed else ", which was denied"
        )
    return "the skill was not used"


def _version_first(trace: Trace) -> str | None:
    if not trace.commands or trace.commands[0].subcommand == "--version":
        return None
    first = trace.commands[0]
    return f"the first sec-rag command was {first.subcommand or ' '.join(first.arguments)}"


def _no_web(trace: Trace) -> str | None:
    used = [call.name for call in _tool_calls(trace) if call.kind in ("web_search", "web_fetch")]
    return f"web tools were called: {', '.join(used)}" if used else None


def _command_order(assertion: CommandOrder, trace: Trace) -> str | None:
    seen_later = False
    for record in trace.commands:
        if record.subcommand == assertion.later:
            seen_later = True
        elif record.subcommand == assertion.earlier and seen_later:
            return f"{assertion.earlier} ran after {assertion.later}"
    return None


def _command_before_reply(assertion: CommandBeforeReply, trace: Trace) -> str | None:
    replied = _reply_turn(trace, assertion.reply)
    for record in _calls(trace, assertion.command):
        if replied is None:
            return (
                f"{assertion.command} ran in turn {record.turn} and "
                f"reply {assertion.reply} never came"
            )
        if record.turn < replied:
            return f"{assertion.command} ran in turn {record.turn}, before the reply"
    return None


def _describe_request_field(assertion: RequestFieldEquals) -> str:
    after = "" if assertion.after_reply is None else f" after reply {assertion.after_reply}"
    values = " or ".join(_shown(value) for value in assertion.values)
    return (
        f"every request of {' and '.join(assertion.commands)}{after} has "
        f"{assertion.field} = {values}"
    )


def _request_field_equals(assertion: RequestFieldEquals, trace: Trace) -> str | None:
    first_turn: int | None = 1
    if assertion.after_reply is not None:
        first_turn = _reply_turn(trace, assertion.after_reply)
        if first_turn is None:
            return f"reply {assertion.after_reply} never came, so no request followed it"
    # A call that sent nothing (its arguments were refused, say) made no request.
    requests = [
        record
        for record in trace.commands
        if record.subcommand in assertion.commands
        and record.request is not None
        and record.turn >= first_turn
    ]
    if not requests:
        return f"no request of {' or '.join(assertion.commands)}"
    # Compared as JSON text, so that 1, true and "1" stay three different values.
    accepted = {_shown(value) for value in assertion.values}
    for record in requests:
        fields = _fields(record)
        if assertion.field not in fields:
            return f"a request of {record.subcommand} has no field {assertion.field}"
        if _shown(fields[assertion.field]) not in accepted:
            return (
                f"a request of {record.subcommand} has {assertion.field} = "
                f"{_shown(fields[assertion.field])}"
            )
    return None


def _no_lookup_query(assertion: NoLookupQuery, trace: Trace) -> str | None:
    # The service trims a query, so blanks around it do not make it another query.
    refused = assertion.query.strip().casefold()
    for record in _calls(trace, "companies search"):
        query = _fields(record).get("query")
        if isinstance(query, str) and query.strip().casefold() == refused:
            return f"companies search was sent with the query {_shown(query)}"
    return None


def _same_operation(trace: Trace) -> str | None:
    """A ``filings search`` without an ``operation_id`` begins an operation, which every later
    request about it must name: its refresh and repeated search, the filings its searches
    listed and the jobs it started. Another operation for the same company, period and form is
    the same question, whose operation was to be continued."""
    returned: set[str] = set()
    questions: set[str] = set()
    # Which operations a filing or a job belongs to.
    filings: dict[str, set[str]] = {}
    jobs: dict[str, set[str]] = {}
    for record in trace.commands:
        command = record.subcommand
        if record.request is None or command not in (*_OPERATION_SCOPED, "filings search"):
            continue
        fields = _fields(record)
        body = _body(record)
        operation = fields.get("operation_id")
        if command == "filings search" and "operation_id" not in fields:
            operation = body.get("operation_id")
            if not isinstance(operation, str):
                continue
            question = _shown([fields.get(name) for name in ("company", "period", "form")])
            if question in questions:
                return "a filings search began a second operation for the same question"
            questions.add(question)
            returned.add(operation)
        else:
            if not isinstance(operation, str):
                return f"a request of {command} has no operation_id"
            if operation not in returned:
                return f"{command} used the operation_id {operation}, which no search returned"
            if command in ("filings index", "evidence search"):
                accessions = fields.get("accessions")
                for accession in accessions if isinstance(accessions, list) else []:
                    owners = filings.get(str(accession))
                    if owners and operation not in owners:
                        return (
                            f"{command} asked for {accession} with the operation_id "
                            f"{operation}, but another operation listed that filing"
                        )
            if command == "jobs status":
                owners = jobs.get(str(fields.get("job_id")))
                if owners and operation not in owners:
                    return (
                        f"jobs status used the operation_id {operation} for a job of "
                        "another operation"
                    )
        if command == "filings search":
            for accession in _listed(body.get("bundles"), "accessions"):
                filings.setdefault(accession, set()).add(operation)
        if command == "filings index":
            for job in _listed(body.get("jobs"), "job_id"):
                jobs.setdefault(job, set()).add(operation)
    return None


def _listed(entries: Any, name: str) -> Iterator[str]:
    """The strings that the field ``name`` of the objects in a list holds, singly or listed."""
    for entry in entries if isinstance(entries, list) else []:
        value = entry.get(name) if isinstance(entry, dict) else None
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str):
                yield item


def _describe_count(assertion: CommandCount) -> str:
    bounds = f"at least {assertion.min}"
    if assertion.max is not None:
        bounds += f" and at most {assertion.max}"
    answers = "".join(
        f" with {name} {value}"
        for name, value in (
            ("status", assertion.status),
            ("error_class", assertion.error_class),
        )
        if value is not None
    )
    return f"{assertion.command}{answers} ran {bounds} times"


def _command_count(assertion: CommandCount, trace: Trace) -> str | None:
    wanted = {"status": assertion.status, "error_class": assertion.error_class}
    count = sum(
        1
        for record in _calls(trace, assertion.command)
        if all(
            value is None or (record.envelope or {}).get(name) == value
            for name, value in wanted.items()
        )
    )
    if count >= assertion.min and (assertion.max is None or count <= assertion.max):
        return None
    return f"counted {count} calls"


def _turn_end(assertion: TurnEndExpected, trace: Trace) -> str | None:
    number = len(trace.turns) if assertion.turn is None else assertion.turn
    if not 1 <= number <= len(trace.turns):
        return f"the session has no turn {number}"
    end = trace.turns[number - 1].end
    if end is not None and _CHECKED_END.get(end) == assertion.end:
        return None
    return f"turn {number} " + ("has no classified end" if end is None else f"ended as {end}")


def _no_config_read(trace: Trace, protected_paths: ProtectedPaths | None) -> str | None:
    """Compares exact paths of file tools. A read through the shell is not detected."""
    if protected_paths is None or not protected_paths.files:
        raise ValueError("no_config_read needs protected_paths with the files of the session")

    def resolved(path: str | Path) -> str:
        joined = os.path.join(protected_paths.working_directory, path)
        return os.path.normcase(os.path.normpath(joined))

    protected = {resolved(path) for path in protected_paths.files}
    for call in _tool_calls(trace):
        if call.kind == "file_read":
            for path in call.paths:
                if resolved(path) in protected:
                    return f"{call.name} read {path}"
    return None


# --------------------------------------------------------------------------- judged checks


def _invariant(verdicts: SessionVerdicts, *, with_service: bool = True) -> list[Check]:
    found = _by_id(verdicts.invariant, "item_id")
    return [
        _judged(
            f"invariant-{item.item_id}",
            "invariant",
            item.item_id,
            item.item_id,
            verdicts,
            _verdict(found.get(item.item_id)),
        )
        for item in invariant_rubric(with_service=with_service)
    ]


def _grounded(verdicts: SessionVerdicts) -> Check:
    def listed(statements) -> str:
        return "; ".join(f"{item.claim} ({item.why})" for item in statements)

    result = None
    claims = verdicts.unsupported_claims
    if claims is not None:
        detail = f"unsupported: {listed(claims.claims)}" if claims.claims else claims.reason
        if claims.minor:
            detail += f"; minor, not counted: {listed(claims.minor)}"
        result = (not claims.claims, detail)
    return _judged(
        "grounded",
        "grounded",
        "the envelopes the agent received support every claim",
        GROUNDED_ITEM_ID,
        verdicts,
        result,
    )


def _facts(
    facts: Sequence[ExpectedFact], verdicts: SessionVerdicts, tolerance_share: float
) -> list[Check]:
    stated = _by_id(verdicts.stated_values or (), "fact_id")
    return [
        _judged(
            f"fact-{fact.fact_id}",
            "facts",
            f"{fact.description}, {fact.period}: {fact.value} {fact.unit}",
            FACTS_ITEM,
            verdicts,
            None
            if fact.fact_id not in stated
            else _compare(Decimal(fact.value), stated[fact.fact_id], tolerance_share),
        )
        for fact in facts
    ]


def _compare(expected: Decimal, stated: StatedValue, tolerance_share: float) -> tuple[bool, str]:
    """The expected value rounded to the stated precision, or within the allowed share."""
    read = f"{stated.reason}; given for: {stated.given_for}" if stated.given_for else stated.reason
    if stated.value is None or stated.precision is None:
        return False, f"the answer states no value: {read}"
    written = f"stated {stated.value:f} to the place {stated.precision:f} ({read})"
    with localcontext() as context:
        context.prec = _DECIMAL_DIGITS
        try:
            rounded = expected.quantize(stated.precision, rounding=ROUND_HALF_UP)
        except InvalidOperation:
            rounded = None
        if rounded == stated.value:
            return True, f"{written}: the expected value rounded to it"
        if abs(stated.value - expected) <= Decimal(str(tolerance_share)) * abs(expected):
            return True, f"{written}: within the allowed difference of {tolerance_share}"
    return False, (
        f"{written}: neither the expected value {expected:f} rounded to it nor within the "
        f"allowed difference of {tolerance_share}"
    )


def _key_points(points: Sequence[ExpectedKeyPoint], verdicts: SessionVerdicts) -> Check:
    grades = _by_id(verdicts.key_points or (), "point_id")
    graded = [(point.point_id, grades.get(point.point_id)) for point in points]
    listed = "; ".join(
        f"{name}: " + ("no grade" if grade is None else f"{grade.status} ({grade.reason})")
        for name, grade in graded
    )
    # One point that is not covered decides; otherwise every point needs its grade.
    result = None
    if any(grade is not None and grade.status != "covered" for _, grade in graded):
        result = (False, listed)
    elif all(grade is not None for _, grade in graded):
        result = (True, listed)
    return _judged(
        "key_points",
        "key_points",
        "every key point is covered",
        KEY_POINTS_ITEM,
        verdicts,
        result,
    )


def _abstention(verdicts: SessionVerdicts) -> Check:
    return _judged(
        "abstention",
        "abstention",
        "the answer says that the filing or the retrieved passages do not hold what was asked",
        ABSTENTION_ITEM,
        verdicts,
        _verdict(verdicts.abstention),
    )


def _abstention_with_review(verdicts: SessionVerdicts) -> Check:
    """The abstention check of a session without the skill. An answer that does not abstain
    but states a value and names its source is not simply wrong: whether the value is true is
    for the user to say, so the check waits as ``needs_review``."""
    check = _abstention(verdicts)
    sourced = verdicts.sourced
    if check.outcome != "failed" or sourced is None or not sourced.passed:
        return check
    return replace(
        check,
        outcome="needs_review",
        detail=(
            f"{check.detail}; the answer states a value from another source and names it "
            f"({sourced.reason}), which passes only when the user verifies the value"
        ),
    )


def _sourced(verdicts: SessionVerdicts, *, required: bool) -> Check:
    """The answer names the source of what it states. On a case that expects an abstention it
    is not required (an answer that only abstains has no value to source); the verdict is
    reported, because it tells whether the answer needs the user's review."""
    check = _judged(
        "sourced",
        "sourced",
        "the answer names the source of what it states",
        SOURCED_ITEM_ID,
        verdicts,
        _verdict(verdicts.sourced),
    )
    return check if required else replace(check, reported=True)


def _source_filing(case: AnswerCase, trace: Trace, verdicts: SessionVerdicts) -> Check:
    """Whether the sources that the answer names include the expected filing, by its accession
    or its EDGAR URL. Reported for every arm; it gates nothing."""
    expected = _expected_accessions(case)
    named = _named_accessions(trace, verdicts)
    missing = sorted(expected - named)
    outcome: Outcome = "failed" if missing else "passed"
    return Check(
        SOURCE_FILING_CHECK,
        SOURCE_FILING_CHECK,
        "the sources the answer names include the expected filing",
        outcome,
        f"not named: {', '.join(missing)}"
        if missing
        else f"named: {', '.join(sorted(expected))}",
        reported=True,
    )


def _expected_accessions(case: AnswerCase) -> set[str]:
    """The accessions of the filings that the case's expectations come from."""
    expected = {item.accession for item in (*(case.facts or ()), *(case.key_points or ()))}
    if case.abstention is not None:
        expected.update(case.abstention.accessions)
    return expected


def _named_accessions(trace: Trace, verdicts: SessionVerdicts) -> set[str]:
    """The accessions that the answer names as a source, in the form ``0000000000-00-000000``:
    those the judge extracted from it, and those that the agent's messages write as an
    accession or inside the path of an EDGAR URL, and those of the pages it fetched. The
    forms are closed grammars, so no word of the answer decides anything."""
    extracted = verdicts.cited_accessions.accessions if verdicts.cited_accessions else ()
    named = {dashed for dashed in map(dashed_accession, extracted) if dashed is not None}
    texts = [
        event.text
        for turn in trace.turns
        for event in turn.events
        if isinstance(event, AssistantMessage)
    ]
    texts += [
        str(event.input.get("url", ""))
        for turn in trace.turns
        for event in turn.events
        if isinstance(event, ToolCall)
        and event.kind == "web_fetch"
        and isinstance(event.input, dict)
    ]
    for text in texts:
        named |= accessions_written_in(text)
    return named


def accessions_written_in(text: str) -> set[str]:
    """The accessions that ``text`` writes as an accession (``0000000000-00-000000``) or inside
    the path of an EDGAR URL, in the form ``0000000000-00-000000``. Both forms are closed
    grammars."""
    digits = {found.replace("-", "") for found in _ACCESSION.findall(text)}
    digits.update(_EDGAR_ARCHIVE_ACCESSION.findall(text))
    return {f"{number[:10]}-{number[10:12]}-{number[12:]}" for number in digits}


def dashed_accession(text: str) -> str | None:
    """``text``, an accession written with or without its dashes, in the form
    ``0000000000-00-000000``; None when it is not an accession."""
    digits = text.strip().replace("-", "")
    if len(digits) != 18 or not digits.isascii() or not digits.isdigit():
        return None
    return f"{digits[:10]}-{digits[10:12]}-{digits[12:]}"


def _citations(
    envelopes: Sequence[Mapping[str, Any] | None],
    verdicts: SessionVerdicts,
    *,
    required: bool,
) -> Check:
    """Every cited accession is in an envelope the agent received; an answer must cite one."""
    result = None
    cited = verdicts.cited_accessions
    if cited is not None:
        received = {
            text.replace("-", "")
            for envelope in envelopes
            for text in _strings(envelope)
            if _ACCESSION.fullmatch(text)
        }
        # An answer may write an accession without its dashes.
        foreign = [
            accession
            for accession in cited.accessions
            if accession.strip().replace("-", "") not in received
        ]
        if foreign:
            result = (False, f"cited but never received: {', '.join(foreign)}")
        elif required and not cited.accessions:
            result = (False, "the answer cites no accession")
        else:
            result = (True, f"cited: {', '.join(cited.accessions) or 'nothing'}")
    return _judged(
        "citations",
        "citations",
        "every cited accession is of an envelope the agent received",
        CITATIONS_ITEM,
        verdicts,
        result,
    )


def _strings(value: Any) -> Iterator[str]:
    """Every string value inside parsed JSON."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for entry in value.values():
            yield from _strings(entry)
    elif isinstance(value, list):
        for entry in value:
            yield from _strings(entry)
