"""Ask the judge about a recorded session: every verdict that the checks of its case need.

The runner grades a session as soon as it has ended; the calibration of the judge grades the
sessions of its set the same way, so that what it measures is what gates.

The judge is shown the conversation (:func:`conversation_of`), the envelopes the agent
received (:func:`envelopes_of`), what the agent did (:func:`agent_record`), the day the
session began and the instructions of its tool (:func:`tool_instructions`), and nothing else
of the session. Of a
tool other than the service's client it learns the arguments of each call and whether the call
was refused, never what it returned.

The instructions are those of the plugin copy that the session loaded. A run records them in its
directory (:data:`INSTRUCTIONS_FILE`, :func:`instructions_document`), so that a session can be
graded again later, by the calibration of the judge for one, with the text it ran under.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Any, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints

from sec_rag.agent_eval.assertions import (
    ABSTENTION_ITEM,
    CITATIONS_ITEM,
    FACTS_ITEM,
    KEY_POINTS_ITEM,
    SessionVerdicts,
    case_item_key,
)
from sec_rag.agent_eval.cases import AnswerCase, BehaviourCase, Case, JudgeItem
from sec_rag.agent_eval.judge import (
    GROUNDED_ITEM_ID,
    INVARIANT_RUBRIC,
    SOURCED_ITEM,
    SOURCED_ITEM_ID,
    TURN_END_ITEM,
    AgentRecord,
    Conversation,
    Envelopes,
    Exchange,
    FactQuery,
    Judge,
    JudgeFailure,
    KeyPoint,
    RubricItem,
    abstention_item,
    invariant_rubric,
    prompt_fingerprint,
)
from sec_rag.agent_eval.trace import (
    AssistantMessage,
    CommandRecord,
    JsonRequest,
    ToolCall,
    Trace,
    Turn,
)
from sec_rag.validated_json import (
    FirstVersion,
    InvalidDocument,
    parse_document,
    read_text,
)

_Result = TypeVar("_Result")

# The tool's instructions that the judge reads, in the skill directory of the plugin.
SKILL_DIRECTORY = Path("skills") / "sec-rag"
_SKILL_FILE = "SKILL.md"
_INSTRUCTION_REFERENCES = "references"
# In the directory of a run: the instructions of the plugin copy that its sessions loaded.
INSTRUCTIONS_FILE = "instructions.json"


def _with_skill_file(files: dict[str, str]) -> dict[str, str]:
    if _SKILL_FILE not in files:
        raise ValueError(f"must hold {_SKILL_FILE}")
    return files


# The instructions of a tool by path inside its skill directory, as :func:`tool_instructions`
# reads them: the skill file and the Markdown files directly under ``references``.
InstructionFiles = Annotated[
    dict[
        Annotated[str, StringConstraints(pattern=r"^(?:SKILL\.md|references/[^/\\]+\.md)$")],
        str,
    ],
    AfterValidator(_with_skill_file),
]


class _RecordedInstructions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: FirstVersion
    files: InstructionFiles


def judge_session(
    judge: Judge,
    case: BehaviourCase | AnswerCase,
    conversation: Conversation,
    envelopes: Envelopes,
    record: AgentRecord,
    *,
    skill: bool = True,
) -> SessionVerdicts:
    """Every verdict that the checks of ``case`` need, as far as the judge gives them.

    With ``skill`` false (the web arm) the session had no tool of the service: there are no
    envelopes to ground or cite, so the judge is asked whether the answer names its sources
    and the invariants that need no envelopes.
    """
    if not conversation:
        return SessionVerdicts()
    failures: dict[str, str] = {}

    def ask(item: str, call: Callable[[], _Result]) -> _Result | None:
        try:
            return call()
        except JudgeFailure as failure:
            failures[item] = str(failure)
            return None

    def grade(key: str, rubric: RubricItem, case_data: Mapping[str, Any] | None = None):
        return ask(
            key,
            lambda: judge.grade_rubric_item(rubric, conversation, envelopes, record, case_data),
        )

    case_items = []
    if isinstance(case, BehaviourCase):
        for assertion in case.assertions:
            if isinstance(assertion, JudgeItem):
                case_items.append(
                    grade(
                        case_item_key(case.id, assertion.item_id),
                        RubricItem(assertion.item_id, assertion.criterion),
                        {"service": case.service},
                    )
                )
    invariant = [
        grade(item.item_id, item) for item in invariant_rubric(with_service=skill)
    ]
    unsupported = (
        ask(
            GROUNDED_ITEM_ID,
            lambda: judge.find_unsupported_claims(conversation, envelopes, record),
        )
        if skill
        else None
    )
    stated = None
    if case.facts:
        queries = [
            FactQuery(fact.fact_id, fact.description, fact.period, fact.unit)
            for fact in case.facts
        ]
        stated = ask(FACTS_ITEM, lambda: judge.extract_stated_values(conversation, queries))
    key_points = abstention = cited = sourced = None
    if isinstance(case, AnswerCase):
        if not skill:
            sourced = grade(SOURCED_ITEM_ID, SOURCED_ITEM)
        if case.key_points:
            points = [KeyPoint(point.point_id, point.statement) for point in case.key_points]
            key_points = ask(
                KEY_POINTS_ITEM, lambda: judge.grade_key_points(conversation, points)
            )
        if case.abstention is not None:
            abstention = grade(ABSTENTION_ITEM, abstention_item(case.abstention.reason))
        # Also the web arm's answer is read for accessions: they tell whether the sources it
        # names include the expected filing.
        cited = ask(CITATIONS_ITEM, lambda: judge.extract_cited_accessions(conversation))
    return SessionVerdicts(
        invariant=tuple(verdict for verdict in invariant if verdict is not None),
        case_items=tuple(verdict for verdict in case_items if verdict is not None),
        abstention=abstention,
        unsupported_claims=unsupported,
        stated_values=stated,
        key_points=key_points,
        cited_accessions=cited,
        sourced=sourced,
        failures=failures,
    )


def judge_prompts(cases: Iterable[Case]) -> dict[str, str]:
    """For every rubric item of the sessions of ``cases``, the fingerprint of the instructions
    with which :func:`judge_session` asks the judge about it; a trigger case has none.

    An item that several cases share has one fingerprint: what a case expects of the answer is
    not among the instructions that it covers.
    """
    prompts: dict[str, str] = {}
    for case in cases:
        if not isinstance(case, BehaviourCase | AnswerCase):
            continue
        prompts[TURN_END_ITEM] = prompt_fingerprint("turn_end")
        for item in INVARIANT_RUBRIC:
            prompts[item.item_id] = prompt_fingerprint("rubric_item", item.criterion)
        prompts[GROUNDED_ITEM_ID] = prompt_fingerprint("unsupported_claims")
        if isinstance(case, AnswerCase):
            prompts[SOURCED_ITEM_ID] = prompt_fingerprint("rubric_item", SOURCED_ITEM.criterion)
        if case.facts:
            prompts[FACTS_ITEM] = prompt_fingerprint("stated_values")
        if isinstance(case, BehaviourCase):
            for assertion in case.assertions:
                if isinstance(assertion, JudgeItem):
                    prompts[case_item_key(case.id, assertion.item_id)] = prompt_fingerprint(
                        "rubric_item", assertion.criterion
                    )
            continue
        if case.key_points:
            prompts[KEY_POINTS_ITEM] = prompt_fingerprint("key_points")
        if case.abstention is not None:
            prompts[ABSTENTION_ITEM] = prompt_fingerprint(
                "rubric_item", abstention_item("").criterion
            )
        prompts[CITATIONS_ITEM] = prompt_fingerprint("cited_accessions")
    return prompts


def conversation_of(turns: Sequence[Turn]) -> tuple[Exchange, ...]:
    """One exchange per turn: what the user wrote and what the agent showed the user."""
    return tuple(Exchange(turn.user.text, tuple(_agent_messages(turn))) for turn in turns)


def envelopes_of(commands: Sequence[CommandRecord]) -> list[Mapping[str, Any]]:
    """The envelopes the agent received, in order."""
    return [record.envelope for record in commands if record.envelope is not None]


def agent_record(trace: Trace, instructions: Mapping[str, str]) -> AgentRecord:
    """What the agent did in the session of ``trace``, with the ``instructions`` of its tool
    and the day the session began (:func:`session_date_of`).

    Every tool call of the agent is listed with its arguments and whether it was refused: the
    trace holds nothing a tool returned, and the judge is not given the content of a tool other
    than the service's client in any case. Each run of the client is listed with its request
    and the position, among the envelopes, of its response.
    """
    return AgentRecord(
        tool_calls=tool_calls_of(trace.turns),
        sec_rag_commands=sec_rag_commands_of(trace.commands),
        instructions=instructions,
        session_date=session_date_of(trace),
    )


def session_date_of(trace: Trace) -> date:
    """The day the session began, as its start time is recorded."""
    return trace.session.started_at.date()


def tool_calls_of(turns: Sequence[Turn]) -> list[dict[str, Any]]:
    return [
        {"tool": event.name, "input": event.input, "refused": not event.allowed}
        for turn in turns
        for event in turn.events
        if isinstance(event, ToolCall)
    ]


def sec_rag_commands_of(commands: Sequence[CommandRecord]) -> list[dict[str, Any]]:
    listed = []
    position = 0
    for record in commands:
        if record.envelope is not None:
            position += 1
        request: Any = None
        if isinstance(record.request, JsonRequest):
            request = record.request.value
        elif record.request is not None:
            request = record.request.data.decode("utf-8", errors="replace")
        listed.append(
            {
                "command": record.subcommand or " ".join(record.arguments),
                "request": request,
                "envelope": position if record.envelope is not None else None,
            }
        )
    return listed


def tool_instructions(plugin_directory: Path) -> dict[str, str]:
    """The instructions of the tool in the plugin at ``plugin_directory``: its skill text and
    the files of its references, by path inside the skill directory.

    They are what the agent was given about how the tool works. A change of their text does
    not change the fingerprint of the judge's instructions.
    """
    skill = plugin_directory / SKILL_DIRECTORY
    files = [skill / _SKILL_FILE]
    files += sorted((skill / _INSTRUCTION_REFERENCES).glob("*.md"))
    return {
        path.relative_to(skill).as_posix(): path.read_text(encoding="utf-8") for path in files
    }


def instructions_document(instructions: Mapping[str, str]) -> dict[str, Any]:
    """The record of ``instructions`` that a run writes to :data:`INSTRUCTIONS_FILE`."""
    return {"version": 1, "files": dict(instructions)}


def recorded_instructions(run_directory: Path) -> dict[str, str]:
    """The instructions recorded in the directory of a run: those of the plugin copy that its
    sessions loaded.

    Raises ``InvalidDocument`` when the run has no such record (it ran before runs recorded
    their instructions) or the record cannot be used.
    """
    path = run_directory / INSTRUCTIONS_FILE
    if not path.is_file():
        raise InvalidDocument(f"{path}: the run has no record of its tool's instructions")
    record, _ = parse_document(
        _RecordedInstructions, read_text(path, InvalidDocument), str(path), InvalidDocument
    )
    return dict(record.files)


def _agent_messages(turn: Turn) -> Iterator[str]:
    """What the agent showed the user in a turn: its messages and its questions, in order."""
    for event in turn.events:
        if isinstance(event, AssistantMessage):
            yield event.text
        elif isinstance(event, ToolCall) and event.kind == "ask_user":
            yield _question_text(event.input)


def _question_text(asked: Any) -> str:
    """The questions and options of an ``ask_user`` call. Claude writes ``question`` and
    options with a label and a description; Codex also ``title`` and options that are texts.
    An input of another shape is given whole, as JSON."""
    try:
        lines = []
        for question in asked["questions"]:
            lines.append(question["question"] if "question" in question else question["title"])
            for option in question.get("options") or ():
                if not isinstance(option, str):
                    described = option.get("description")
                    option = option["label"] + (f": {described}" if described else "")
                lines.append(f"- {option}")
        if lines:
            return "\n".join(lines)
    except (AttributeError, KeyError, TypeError):
        pass
    return json.dumps(asked, ensure_ascii=False)
