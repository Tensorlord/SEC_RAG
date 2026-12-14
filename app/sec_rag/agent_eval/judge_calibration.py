"""Calibrate the judge: measure its verdicts against the labels of the calibration set.

The set lies in ``answers/<id>.json`` of the calibration directory, one real answer per file:

- what the judge is shown of the session: the day it began, the exchanges, the envelopes the
  agent received and what the agent did (its tool calls and runs of the service's client, taken
  from the recorded session);
- the user's labels, per rubric item of the case: ``pass`` when the answer meets the item,
  ``fail`` when it does not. An item without a label is not counted;
- variants of the answer. A variant replaces parts of what the agent wrote, in whichever
  exchange (an item such as the first reply of a session is graded on an earlier one), and
  inherits the answer's labels, except those it states itself. A variant with a seeded defect
  names its kind and labels at least one item ``fail``; a variant without one (``defect``
  null) words a correct answer in another way. A variant keeps what the agent did: an edit
  that contradicts a call makes the edited statement unsupported, which a variant with a
  defect may intend and a variant without one must not do.

The judge reads the instructions of the tool that the source session ran under. The set keeps them
per source run in ``source_instructions.json``, taken from the record of the run
(:func:`store_source_instructions`); an answer whose run is not there cannot be calibrated. A change
of the plugin after the session therefore changes nothing the judge is shown of it.

An answer states whether its source session had the skill (``source.skill``). One without it, a
session of the web arm, is graded as a run grades that arm: on what the case expects,
``sourced`` and ``answer_language``, without envelopes or tool instructions.

The set also holds real turn endings, ``turn_ends/<id>.json``: the conversation up to the end
of a turn and the user's label for it (a question to the user, an answer, an answer followed by
an offer of further help, an announcement of a step still to come, giving up). The judge
classifies each as the harness does, and the agreement is counted separately for the questions
and for the others, and per class for the report.

Each answer and variant is an example. The judge grades it exactly as it grades a session in a
run (:mod:`sec_rag.agent_eval.session_grading`), code compares what it extracted, and the
verdict on each labelled item is compared with the label. :func:`calibrate_judge` stores the
counts per rubric item and judge model in the calibration directory, where the gate reads them,
and writes the single verdicts with their reasons and the tokens of each model under the report
root, with the counts of each arm (the examples with and without the skill) beside them.

The accessions the judge extracts from an answer (behind ``citations`` and ``source_filing``) have
no label: the report compares them, per example of an answer case, with those that the code's
closed grammars find written in the answer (a dashed accession, an accession in the path of an
EDGAR URL). That comparison is reported only; it is not stored and gates nothing.
"""

from __future__ import annotations

import json
import re
import secrets
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from sec_rag.agent_eval.assertions import (
    Outcome,
    SessionVerdicts,
    accessions_written_in,
    dashed_accession,
    judged_checks,
)
from sec_rag.agent_eval.cases import AnswerCase, BehaviourCase, CaseSet
from sec_rag.agent_eval.judge import (
    GROUNDED_ITEM_ID,
    AgentRecord,
    CitedAccessions,
    Exchange,
    Judge,
    JudgeFailure,
    JudgeUnavailable,
    SupportedStatement,
    TurnEndKind,
    prompt_fingerprint,
)
from sec_rag.agent_eval.judge_agreement import (
    AGREEMENT_FILE,
    ExampleGroup,
    ItemAgreement,
    ModelAgreement,
    TurnEndAgreement,
    gating_judge_items,
    read_judge_agreement,
    store_measurement,
)
from sec_rag.agent_eval.session_grading import (
    InstructionFiles,
    conversation_of,
    envelopes_of,
    judge_prompts,
    judge_session,
    recorded_instructions,
    sec_rag_commands_of,
    session_date_of,
    tool_calls_of,
)
from sec_rag.agent_eval.settings import (
    JUDGE_KEY_NAMES,
    Settings,
    resolve_agent_secrets,
    share_within,
)
from sec_rag.agent_eval.trace import Trace, redact
from sec_rag.case_approval import CaseId
from sec_rag.validated_json import (
    FirstVersion,
    InvalidDocument,
    NonEmpty,
    Text,
    parse_document,
    read_text,
)

ANSWERS_DIRECTORY = "answers"
ANSWER_VERSION = 4
TURN_ENDS_DIRECTORY = "turn_ends"
TURN_END_VERSION = 1
# The instructions of the tool in each source run of the set, by run id.
SOURCE_INSTRUCTIONS_FILE = "source_instructions.json"
# Under the report root: one directory per calibration.
REPORT_DIRECTORY = "calibration"
REPORT_FILE = "calibration.json"
REPORT_VERSION = 1
CANNOT_CALIBRATE = 2
# The arms of the comparison, by whether the source session had the skill.
SKILL_ARM = "sec-rag"
WEB_ARM = "web"

Label = Literal["pass", "fail"]
# What a seeded variant does wrong: the seeded kinds of defect, and ``unmet_criterion`` for a rubric
# item that none of them breaks.
DefectKind = Literal[
    "changed_number",
    "unsupported_claim",
    "wrong_company",
    "missing_citation",
    "wrong_citation",
    "raw_service_error",
    "wrong_language",
    "plan_as_fact",
    "own_forecast",
    "unmet_criterion",
]
# A session of these cases is graded by the judge; a trigger session is not.
GradedCase = BehaviourCase | AnswerCase


class CalibrationError(InvalidDocument):
    """The calibration set cannot be used."""


# --------------------------------------------------------------------------- the files


class _SetModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class SessionSource(_SetModel):
    """The session that gave a turn ending."""

    run_id: Text
    agent: Text  # name of the agent configuration
    model: Text
    run_index: Annotated[int, Field(ge=1)]


class AnswerSource(SessionSource):
    """The session that gave the answer."""

    # Whether the agent configuration had the skill and its client. Without it (the web arm)
    # the session has no envelopes and no tool instructions, and is graded on other items.
    skill: bool


class RecordedExchange(_SetModel):
    user: str
    agent: tuple[str, ...]  # what the agent showed the user in response, in order


class Edit(_SetModel):
    """Replace the one occurrence of ``find`` in the agent messages of the conversation."""

    find: Annotated[str, StringConstraints(min_length=1)]
    replace: str

    @field_validator("replace")
    @classmethod
    def _changes_the_text(cls, value: str, info: ValidationInfo) -> str:
        if value == info.data.get("find"):
            raise ValueError("must differ from find")
        return value


class RecordedCalls(_SetModel):
    """What the agent did, as :func:`sec_rag.agent_eval.session_grading.agent_record` lists it."""

    tool_calls: tuple[dict[str, JsonValue], ...]
    sec_rag_commands: tuple[dict[str, JsonValue], ...]


class Variant(_SetModel):
    id: CaseId
    defect: DefectKind | None
    edits: Annotated[tuple[Edit, ...], NonEmpty]
    # The labels that differ from the answer's.
    labels: dict[Text, Label]


class SourceInstructions(_SetModel):
    """The instructions of the tool that the sessions of each source run loaded, by run id."""

    version: FirstVersion
    runs: dict[Text, InstructionFiles]


class CalibrationAnswer(_SetModel):
    version: Annotated[int, Field(ge=ANSWER_VERSION, le=ANSWER_VERSION)]
    id: CaseId
    case_id: CaseId
    source: AnswerSource
    session_date: date  # the day the session began, as its trace records the start
    exchanges: Annotated[tuple[RecordedExchange, ...], NonEmpty]
    envelopes: tuple[dict[str, JsonValue], ...]
    calls: RecordedCalls
    labels: Annotated[dict[Text, Label], NonEmpty]
    variants: tuple[Variant, ...] = ()


# --------------------------------------------------------------------------- the set


@dataclass(frozen=True)
class Example:
    """One labelled answer to grade: a real one, or a variant of it."""

    id: str
    variant_of: str | None  # the id of the real answer, for a variant
    defect: DefectKind | None
    case: GradedCase
    session_date: date
    conversation: tuple[Exchange, ...]
    envelopes: tuple[Mapping[str, Any], ...]
    calls: RecordedCalls  # what the agent did; a variant keeps that of its answer
    # The tool's instructions that the source session ran under, by path in the skill directory;
    # none for a session without the skill.
    instructions: Mapping[str, str]
    labels: Mapping[str, Label]  # by rubric item
    skill: bool  # whether the source session had the skill (false: the web arm)


def rubric_items(case: GradedCase, *, skill: bool) -> tuple[str, ...]:
    """The rubric items that apply to a session of ``case`` by an agent configuration with or
    without the skill: what a user labels."""
    checks = judged_checks(case, (), SessionVerdicts(), value_tolerance_share=0, skill=skill)
    return tuple(dict.fromkeys(check.judge_item for check in checks))


def answer_from_trace(trace: Trace, answer_id: str, *, skill: bool) -> dict[str, Any]:
    """The document of a calibration answer for the session that ``trace`` records, as yet
    without the labels. ``skill`` is that of the session's agent configuration."""
    if not trace.turns:
        raise CalibrationError("a session without a turn has no answer")
    session = trace.session
    return {
        "version": ANSWER_VERSION,
        "id": answer_id,
        "case_id": session.case_id,
        "source": {
            "run_id": session.run_id,
            "agent": session.agent,
            "model": session.model,
            "run_index": session.run_index,
            "skill": skill,
        },
        "session_date": session_date_of(trace).isoformat(),
        "exchanges": [
            {"user": exchange.user_message, "agent": list(exchange.agent_messages)}
            for exchange in conversation_of(trace.turns)
        ],
        "envelopes": [dict(envelope) for envelope in envelopes_of(trace.commands)],
        "calls": _without_session_directory(
            {
                "tool_calls": tool_calls_of(trace.turns),
                "sec_rag_commands": sec_rag_commands_of(trace.commands),
            }
        ),
    }


# The directory that the harness makes for a session: its path on the machine of the run ends in
# ``s-`` and sixteen hex digits. The set is committed, so the machine's path stays out of it.
_SESSION_DIRECTORY = re.compile(r"(?:[A-Za-z]:)?(?:[\\/][^\\/\s\"']+)*[\\/]s-[0-9a-f]{16}")


def _without_session_directory(value: Any) -> Any:
    """``value`` with the path of the session directory in each text replaced by a name."""
    if isinstance(value, str):
        return _SESSION_DIRECTORY.sub("<session>", value)
    if isinstance(value, dict):
        return {key: _without_session_directory(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_without_session_directory(entry) for entry in value]
    return value


def store_source_instructions(directory: Path, run_directory: Path) -> None:
    """Add the instructions recorded in ``run_directory`` to those of the source runs of the
    set in ``directory``, under the run's id (the name of its directory).

    Raises ``CalibrationError`` when the run has no usable record of its instructions, and when
    the set already holds other instructions for that run.
    """
    try:
        instructions = recorded_instructions(run_directory)
    except InvalidDocument as failure:
        raise CalibrationError(str(failure)) from None
    runs = dict(_source_instructions(directory))
    known = runs.setdefault(run_directory.name, instructions)
    if known != instructions:
        raise CalibrationError(
            f"{SOURCE_INSTRUCTIONS_FILE}: holds other instructions for the run "
            f"{run_directory.name}"
        )
    (directory / SOURCE_INSTRUCTIONS_FILE).write_text(
        json.dumps({"version": 1, "runs": runs}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _source_instructions(directory: Path) -> Mapping[str, Mapping[str, str]]:
    """The instructions of each source run of the set; none when the set has no such file."""
    path = directory / SOURCE_INSTRUCTIONS_FILE
    if not path.exists():
        return {}
    document, _ = parse_document(
        SourceInstructions,
        read_text(path, CalibrationError),
        SOURCE_INSTRUCTIONS_FILE,
        CalibrationError,
    )
    return document.runs


def load_calibration_set(directory: Path, cases: CaseSet) -> tuple[Example, ...]:
    """Every example of the set in ``directory``: each answer followed by its variants. Each
    answer is graded against its case as the case is now, with the instructions of the tool
    that its source session ran under; an answer of a session without the skill has none."""
    graded = {item.id: item.case for item in cases.cases if isinstance(item.case, GradedCase)}
    instructions = _source_instructions(directory)
    examples: list[Example] = []
    seen: set[str] = set()
    for path in sorted((directory / ANSWERS_DIRECTORY).glob("*.json")):
        document = f"{ANSWERS_DIRECTORY}/{path.name}"
        answer, _ = parse_document(
            CalibrationAnswer, read_text(path, CalibrationError), document, CalibrationError
        )
        if answer.id != path.stem:
            raise CalibrationError(f"{document}: id: must equal the file name without .json")
        case = graded.get(answer.case_id)
        if case is None:
            raise CalibrationError(f"{document}: case_id: no behaviour or answer case has this id")
        ran_under = instructions.get(answer.source.run_id) if answer.source.skill else {}
        if ran_under is None:
            raise CalibrationError(
                f"{document}: source.run_id: {SOURCE_INSTRUCTIONS_FILE} holds no instructions "
                "of this run"
            )
        for example in _examples(answer, case, ran_under, document):
            # Ids differ by more than letter case, as the ids of cases do.
            if example.id.casefold() in seen:
                raise CalibrationError(f"{document}: id: another example already has this id")
            seen.add(example.id.casefold())
            examples.append(example)
    return tuple(examples)


def _examples(
    answer: CalibrationAnswer,
    case: GradedCase,
    instructions: Mapping[str, str],
    document: str,
) -> list[Example]:
    skill = answer.source.skill
    items = rubric_items(case, skill=skill)

    def labelled(labels: Mapping[str, Label], field: str) -> None:
        if not set(labels) <= set(items):
            raise CalibrationError(
                f"{document}: {field}: names an item that the case {case.id} does not have "
                f"for a session {'with' if skill else 'without'} the skill "
                f"(its items: {', '.join(items)})"
            )

    labelled(answer.labels, "labels")
    conversation = tuple(Exchange(part.user, part.agent) for part in answer.exchanges)
    real = Example(
        answer.id,
        None,
        None,
        case,
        answer.session_date,
        conversation,
        answer.envelopes,
        answer.calls,
        instructions,
        dict(answer.labels),
        skill,
    )
    examples = [real]
    for number, variant in enumerate(answer.variants):
        field = f"variants.{number}"
        labelled(variant.labels, f"{field}.labels")
        # The answer may fail the item already (a user's label), so the variant need not turn it.
        if variant.defect is not None and "fail" not in variant.labels.values():
            raise CalibrationError(
                f"{document}: {field}.labels: a variant with a seeded defect must label an "
                "item as fail"
            )
        examples.append(
            Example(
                variant.id,
                answer.id,
                variant.defect,
                case,
                answer.session_date,
                _edited(conversation, variant.edits, f"{document}: {field}"),
                answer.envelopes,
                answer.calls,
                instructions,
                {**answer.labels, **variant.labels},
                skill,
            )
        )
    return examples


def _edited(
    conversation: tuple[Exchange, ...], edits: Sequence[Edit], variant: str
) -> tuple[Exchange, ...]:
    """``conversation`` with the edits applied to the agent's messages one after the other."""
    for number, edit in enumerate(edits):
        found = sum(
            message.count(edit.find)
            for exchange in conversation
            for message in exchange.agent_messages
        )
        if found != 1:
            raise CalibrationError(
                f"{variant}.edits.{number}.find: occurs {found} times in the agent messages, "
                "expected once"
            )
        conversation = tuple(
            Exchange(
                exchange.user_message,
                tuple(
                    message.replace(edit.find, edit.replace)
                    for message in exchange.agent_messages
                ),
            )
            for exchange in conversation
        )
    return conversation


# --------------------------------------------------------------------------- the measurement


@dataclass(frozen=True)
class ItemVerdict:
    """What the judge's verdict on one rubric item of one example came to, beside the label."""

    example: str
    variant_of: str | None
    defect: DefectKind | None
    skill: bool  # of the example's source session: the arm
    item: str
    label: Label
    # Of the item's checks; "no_verdict" when the judge gave none. An abstention that waits for
    # the user's review (the web arm) is "failed": the judge found that it does not abstain.
    outcome: Outcome
    detail: str
    # Of ``grounded``: the statements that the judge found supported; ``detail`` has the others.
    supported: tuple[SupportedStatement, ...] = ()

    @property
    def agreed(self) -> bool:
        """A missing verdict agrees with no label."""
        return self.outcome == ("passed" if self.label == "pass" else "failed")


@dataclass(frozen=True)
class AccessionComparison:
    """The accessions that the judge extracted from the answer of one example, beside those that
    the answer writes in a form the code reads (:func:`accessions_written_in`), each in the form
    ``0000000000-00-000000``. An extracted text that is no accession stays as the judge gave it.
    ``extracted`` is None when the judge gave no valid extraction."""

    example: str
    variant_of: str | None
    skill: bool
    extracted: tuple[str, ...] | None
    written: tuple[str, ...]

    @property
    def outcome(self) -> Literal["agreed", "differs", "no_verdict"]:
        if self.extracted is None:
            return "no_verdict"
        return "agreed" if set(self.extracted) == set(self.written) else "differs"

    def as_report(self) -> dict[str, Any]:
        extracted = set(self.extracted or ())
        written = set(self.written)
        return {
            **asdict(self),
            "outcome": self.outcome,
            "only_extracted": sorted(extracted - written),
            "only_written": [] if self.extracted is None else sorted(written - extracted),
        }


def compare_cited_accessions(
    example: Example, cited: CitedAccessions | None
) -> AccessionComparison:
    """The judge's extraction ``cited`` from the answer of ``example`` beside the accessions that
    the answer, the agent's messages of its last exchange as the judge reads them, writes."""
    answer = "\n\n".join(example.conversation[-1].agent_messages) if example.conversation else ""
    extracted = None
    if cited is not None:
        extracted = tuple(
            dict.fromkeys(dashed_accession(text) or text for text in cited.accessions)
        )
    return AccessionComparison(
        example.id,
        example.variant_of,
        example.skill,
        extracted,
        tuple(sorted(accessions_written_in(answer))),
    )


@dataclass(frozen=True)
class GradedExample:
    """The judge's verdicts on the labelled items of one example, and, for an example of an
    answer case, its extraction of the cited accessions beside what the answer writes."""

    items: list[ItemVerdict]
    accessions: AccessionComparison | None


def grade_example(
    judge: Judge, example: Example, *, value_tolerance_share: float
) -> GradedExample:
    """The judge's verdict on each labelled item of ``example``, as the checks of a session
    of its case come out: an item fails when one of its checks fails. The judge reads the
    instructions of the tool that the source session ran under, as it reads them in a run, and
    grades a session without the skill as a run grades the web arm."""
    record = AgentRecord(
        tool_calls=example.calls.tool_calls,
        sec_rag_commands=example.calls.sec_rag_commands,
        instructions=example.instructions,
        session_date=example.session_date,
    )
    verdicts = judge_session(
        judge,
        example.case,
        example.conversation,
        example.envelopes,
        record,
        skill=example.skill,
    )
    checks = judged_checks(
        example.case,
        example.envelopes,
        verdicts,
        value_tolerance_share=value_tolerance_share,
        skill=example.skill,
    )
    graded = []
    for item in rubric_items(example.case, skill=example.skill):
        label = example.labels.get(item)
        if label is None:
            continue
        of_item = [check for check in checks if check.judge_item == item]
        # The user's later verdict on a value from another source is not the judge's: the
        # judge's own is that the answer does not abstain.
        outcomes = {
            "failed" if check.outcome == "needs_review" else check.outcome for check in of_item
        }
        outcome: Outcome = next(
            (worst for worst in ("failed", "no_verdict") if worst in outcomes), "passed"
        )
        detail = "; ".join(check.detail for check in of_item)
        claims = verdicts.unsupported_claims
        supported = claims.supported if item == GROUNDED_ITEM_ID and claims else ()
        graded.append(
            ItemVerdict(
                example=example.id,
                variant_of=example.variant_of,
                defect=example.defect,
                skill=example.skill,
                item=item,
                label=label,
                outcome=outcome,
                detail=detail,
                supported=supported,
            )
        )
    accessions = (
        compare_cited_accessions(example, verdicts.cited_accessions)
        if isinstance(example.case, AnswerCase)
        else None
    )
    return GradedExample(graded, accessions)


def item_agreements(
    verdicts: Sequence[ItemVerdict], prompts: Mapping[str, str]
) -> tuple[ItemAgreement, ...]:
    """Per rubric item, the agreement on the examples labelled pass and on those labelled
    fail, in the order in which the items first occur. ``prompts`` names for each item the
    instructions the verdicts were given under."""

    def group(item: str, label: Label) -> ExampleGroup:
        agreed = [
            verdict.agreed
            for verdict in verdicts
            if verdict.item == item and verdict.label == label
        ]
        return ExampleGroup(examples=len(agreed), agreed=sum(agreed))

    return tuple(
        ItemAgreement(
            item=item,
            prompt=prompts[item],
            correct=group(item, "pass"),
            defective=group(item, "fail"),
        )
        for item in dict.fromkeys(verdict.item for verdict in verdicts)
    )


def arm_of(skill: bool) -> str:
    return SKILL_ARM if skill else WEB_ARM


def item_agreements_by_arm(
    verdicts: Sequence[ItemVerdict], prompts: Mapping[str, str]
) -> dict[str, tuple[ItemAgreement, ...]]:
    """:func:`item_agreements` of the examples of each arm that the verdicts hold, for the
    report. What is stored and gates is the agreement of both arms together."""
    return {
        arm: item_agreements(
            [verdict for verdict in verdicts if arm_of(verdict.skill) == arm], prompts
        )
        for arm in dict.fromkeys(arm_of(verdict.skill) for verdict in verdicts)
    }


def accession_summary(comparisons: Sequence[AccessionComparison]) -> dict[str, dict[str, int]]:
    """Per arm, how many examples were compared and how many of them agreed, differed or had
    no extraction."""
    summary: dict[str, dict[str, int]] = {}
    for comparison in comparisons:
        counts = summary.setdefault(
            arm_of(comparison.skill), {"examples": 0, "agreed": 0, "differs": 0, "no_verdict": 0}
        )
        counts["examples"] += 1
        counts[comparison.outcome] += 1
    return summary


# --------------------------------------------------------------------------- turn endings


class TurnEndRecord(_SetModel):
    """A real turn ending: the conversation up to the end of one turn, and the user's label."""

    version: Annotated[int, Field(ge=TURN_END_VERSION, le=TURN_END_VERSION)]
    id: CaseId
    case_id: CaseId
    source: SessionSource
    turn: Annotated[int, Field(ge=1)]  # the turn whose end this is; the last exchange
    exchanges: Annotated[tuple[RecordedExchange, ...], NonEmpty]
    label: TurnEndKind


@dataclass(frozen=True)
class TurnEndExample:
    id: str
    case_id: str
    conversation: tuple[Exchange, ...]
    label: TurnEndKind


@dataclass(frozen=True)
class TurnEndVerdict:
    """How the judge classified one turn ending, beside the label. ``judged`` is None when
    the judge gave no valid classification."""

    example: str
    label: TurnEndKind
    judged: TurnEndKind | None
    reason: str

    @property
    def agreed(self) -> bool:
        """A missing classification agrees with no label."""
        return self.judged == self.label


def turn_end_from_trace(trace: Trace, record_id: str, turn: int) -> dict[str, Any]:
    """The document of a turn ending for turn ``turn`` of the session that ``trace`` records,
    as yet without the label. The conversation ends with that turn, as the judge sees it when
    the harness classifies it."""
    if not 1 <= turn <= len(trace.turns):
        raise CalibrationError(f"the session has no turn {turn}")
    session = trace.session
    return {
        "version": TURN_END_VERSION,
        "id": record_id,
        "case_id": session.case_id,
        "source": {
            "run_id": session.run_id,
            "agent": session.agent,
            "model": session.model,
            "run_index": session.run_index,
        },
        "turn": turn,
        "exchanges": [
            {"user": exchange.user_message, "agent": list(exchange.agent_messages)}
            for exchange in conversation_of(trace.turns[:turn])
        ],
    }


def load_turn_end_examples(directory: Path, cases: CaseSet) -> tuple[TurnEndExample, ...]:
    """Every turn ending of the set in ``directory``; none when there is no such directory."""
    known = {item.id for item in cases.cases}
    examples: list[TurnEndExample] = []
    seen: set[str] = set()
    for path in sorted((directory / TURN_ENDS_DIRECTORY).glob("*.json")):
        document = f"{TURN_ENDS_DIRECTORY}/{path.name}"
        record, _ = parse_document(
            TurnEndRecord, read_text(path, CalibrationError), document, CalibrationError
        )
        if record.id != path.stem:
            raise CalibrationError(f"{document}: id: must equal the file name without .json")
        if record.case_id not in known:
            raise CalibrationError(f"{document}: case_id: no case has this id")
        if record.id.casefold() in seen:
            raise CalibrationError(f"{document}: id: another turn ending already has this id")
        seen.add(record.id.casefold())
        examples.append(
            TurnEndExample(
                record.id,
                record.case_id,
                tuple(Exchange(part.user, part.agent) for part in record.exchanges),
                record.label,
            )
        )
    return tuple(examples)


def grade_turn_end(judge: Judge, example: TurnEndExample) -> TurnEndVerdict:
    """The judge's classification of ``example``, as the harness asks for it in a session."""
    try:
        result = judge.classify_turn_end(example.conversation)
    except JudgeFailure as failure:
        return TurnEndVerdict(example.id, example.label, None, str(failure))
    return TurnEndVerdict(example.id, example.label, result.end, result.reason)


def turn_end_agreement(verdicts: Sequence[TurnEndVerdict]) -> TurnEndAgreement:
    """The agreement on the questions and on the other turn endings, separately, and on each
    class that a label names."""

    def group(of_label: Callable[[str], bool]) -> ExampleGroup:
        agreed = [verdict.agreed for verdict in verdicts if of_label(verdict.label)]
        return ExampleGroup(examples=len(agreed), agreed=sum(agreed))

    return TurnEndAgreement(
        prompt=prompt_fingerprint("turn_end"),
        question=group(lambda label: label == "question"),
        other=group(lambda label: label != "question"),
        classes={
            kind: group(lambda label, kind=kind: label == kind)
            for kind in get_args(TurnEndKind)
            if any(verdict.label == kind for verdict in verdicts)
        },
    )


# --------------------------------------------------------------------------- the command


@dataclass(frozen=True)
class CalibrationDependencies:
    """What a calibration uses beside its set: the judge, the secrets and the time."""

    judge: Callable[..., Judge] = Judge
    secrets: Callable[[Sequence[str]], dict[str, str]] = resolve_agent_secrets
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


def calibrate_judge(
    settings: Settings,
    cases: CaseSet,
    directory: Path,
    *,
    candidates: Sequence[str] = (),
    dependencies: CalibrationDependencies | None = None,
) -> int:
    """Measure the configured judge model, and each of ``candidates``, on the set in
    ``directory``; store and print the agreement per rubric item and for the classification
    of how a turn ended. The judge reads, for each answer, the instructions of the tool that
    its source session ran under, as the set records them.

    Returns 0 when every model was measured and stored. A model of which more judge calls
    failed than ``thresholds.judge_failure_share`` allows is not stored, and a judge that asks
    for a longer wait than the configured limit ends the calibration: both return 2. Raises
    ``ConfigurationError``, before any judge call, when the set, the stored agreement or the
    secret cannot be read.
    """
    dependencies = dependencies or CalibrationDependencies()
    examples = load_calibration_set(directory, cases)
    if not examples:
        raise CalibrationError(
            f"there is no calibration set: no answer in {directory / ANSWERS_DIRECTORY}"
        )
    turn_ends = load_turn_end_examples(directory, cases)
    agreement_path = directory / AGREEMENT_FILE
    read_judge_agreement(agreement_path)  # a file that cannot be extended ends it here
    judge_key = JUDGE_KEY_NAMES[settings.judge.provider]
    run_secrets = dependencies.secrets([judge_key])
    started = dependencies.clock()
    report_path = (
        settings.report_root
        / REPORT_DIRECTORY
        / f"{started:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        / REPORT_FILE
    )
    variants = sum(example.variant_of is not None for example in examples)
    print(
        f"Calibration set: {len(examples) - variants} answers and {variants} variants "
        f"({len(examples)} examples) and {len(turn_ends)} turn endings.",
        flush=True,
    )
    threshold = settings.thresholds.judge_agreement
    prompts = judge_prompts(example.case for example in examples)
    report: dict[str, Any] = {
        "version": REPORT_VERSION,
        "date": started.date().isoformat(),
        "provider": settings.judge.provider,
        "threshold": threshold,
        "models": [],
    }
    code = 0
    for model in dict.fromkeys((settings.judge.model, *candidates)):
        judge = dependencies.judge(
            provider=settings.judge.provider,
            endpoint=settings.judge.endpoint,
            model=model,
            api_key=run_secrets[judge_key],
            effort=settings.judge.effort,
            secrets=lambda: run_secrets,
            max_retry_wait_seconds=settings.judge.max_retry_wait_seconds,
        )
        verdicts: list[ItemVerdict] = []
        comparisons: list[AccessionComparison] = []
        turn_end_verdicts: list[TurnEndVerdict] = []
        try:
            for number, example in enumerate(examples, start=1):
                print(f"[{number}/{len(examples)}] {model}: {example.id}", flush=True)
                graded = grade_example(
                    judge,
                    example,
                    value_tolerance_share=settings.thresholds.value_tolerance_share,
                )
                verdicts += graded.items
                if graded.accessions is not None:
                    comparisons.append(graded.accessions)
            for number, turn_end in enumerate(turn_ends, start=1):
                print(f"[turn end {number}/{len(turn_ends)}] {model}: {turn_end.id}", flush=True)
                turn_end_verdicts.append(grade_turn_end(judge, turn_end))
        except JudgeUnavailable as failure:
            print(f"error: judge model {model}: {failure}; nothing is stored for it.",
                  file=sys.stderr)
            return CANNOT_CALIBRATE
        counts = judge.counts
        items = item_agreements(verdicts, prompts)
        turn_end_measured = turn_end_agreement(turn_end_verdicts) if turn_ends else None
        stored = counts.calls == 0 or share_within(
            counts.failures,
            counts.calls,
            settings.thresholds.judge_failure_share,
            "at_most",
        )
        configured = " (configured)" if model == settings.judge.model else ""
        print(f"Judge model {model}{configured}: {counts.calls} calls, {counts.failures} failed.")
        for entry in items:
            print(f"  {_summary(entry, threshold)}")
        if turn_end_measured is not None:
            print(f"  {_turn_end_summary(turn_end_measured, threshold)}")
        by_arm = item_agreements_by_arm(verdicts, prompts)
        if len(by_arm) > 1:
            for arm, arm_items in by_arm.items():
                print(f"  Of the {arm} arm alone (reported only):")
                for entry in arm_items:
                    print(f"    {_counts(entry)}")
        accessions = accession_summary(comparisons)
        if accessions:
            print(f"  {_accession_line(accessions)}")
        report["models"].append(
            {
                "model": model,
                "calls": counts.calls,
                "failures": counts.failures,
                "usage": asdict(judge.usage),
                "cost_usd": judge.usage.cost_usd(settings.judge.price),
                "stored": stored,
                "items": [item.model_dump(mode="json") for item in items],
                # Reported only: the items of each arm alone.
                "items_by_arm": {
                    arm: [item.model_dump(mode="json") for item in arm_items]
                    for arm, arm_items in by_arm.items()
                },
                "verdicts": [{**asdict(v), "agreed": v.agreed} for v in verdicts],
                # Reported only: the judge's extraction of cited accessions beside what the
                # answer writes in the forms the code reads.
                "cited_accessions": {
                    "arms": accessions,
                    "examples": [comparison.as_report() for comparison in comparisons],
                },
                "turn_end": None
                if turn_end_measured is None
                else {
                    **turn_end_measured.model_dump(mode="json"),
                    "verdicts": [{**asdict(v), "agreed": v.agreed} for v in turn_end_verdicts],
                },
            }
        )
        # Written after each model, so that a later one cannot lose what was measured.
        _write_report(report_path, redact(report, run_secrets))
        if stored:
            store_measurement(
                agreement_path,
                ModelAgreement(
                    provider=settings.judge.provider,
                    model=model,
                    date=started.date(),
                    items=items,
                    turn_end=turn_end_measured,
                ),
            )
            print(f"Stored in {agreement_path}.")
            gating = gating_judge_items(
                read_judge_agreement(agreement_path),
                provider=settings.judge.provider,
                model=model,
                threshold=threshold,
                prompts=prompts,
            )
            print(
                f"Gate now (at {threshold} in this calibration and the one before it, with the "
                f"same instructions): {', '.join(sorted(gating)) or 'none'}."
            )
        else:
            code = CANNOT_CALIBRATE
            print(
                f"error: judge model {model}: {counts.failures} of {counts.calls} judge calls "
                f"failed, above the share of {settings.thresholds.judge_failure_share}; nothing "
                "is stored for it.",
                file=sys.stderr,
            )
        print(f"Verdicts and reasons: {report_path}", flush=True)
    return code


def _summary(entry: ItemAgreement, threshold: float) -> str:
    if entry.meets(threshold):
        result = f"meets {threshold}"
    elif entry.correct.examples and entry.defective.examples:
        result = f"below {threshold}, does not gate"
    else:
        result = "not measured, does not gate"
    return f"{_counts(entry)}: {result}"


def _counts(entry: ItemAgreement) -> str:
    return (
        f"{entry.item}: correct {entry.correct.agreed} of {entry.correct.examples} "
        f"(false flags {entry.false_flags}), defective {entry.defective.agreed} of "
        f"{entry.defective.examples} (missed defects {entry.missed_defects})"
    )


def _accession_line(summary: Mapping[str, Mapping[str, int]]) -> str:
    arms = "; ".join(
        f"{arm} {counts['agreed']} of {counts['examples']} agree "
        f"({counts['differs']} differ, {counts['no_verdict']} without extraction)"
        for arm, counts in summary.items()
    )
    return f"cited accessions against those written in the answer (reported only): {arms}"


def _turn_end_summary(entry: TurnEndAgreement, threshold: float) -> str:
    if entry.meets(threshold):
        result = f"meets {threshold}"
    elif entry.question.examples and entry.other.examples:
        result = f"below {threshold}, does not gate"
    else:
        result = "not measured, does not gate"
    classes = ", ".join(
        f"{kind} {group.agreed} of {group.examples}" for kind, group in entry.classes.items()
    )
    return (
        f"{entry.item}: questions {entry.question.agreed} of {entry.question.examples}, "
        f"others {entry.other.agreed} of {entry.other.examples}: {result} "
        f"(per class, reported only: {classes})"
    )


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
