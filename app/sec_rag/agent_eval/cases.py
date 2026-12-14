"""The case datasets of the three layers and the user's approval of each case.

The data lies in the directory ``cases/`` next to this module: ``trigger.jsonl``,
``behaviour/<case_id>.json``, ``answers.jsonl`` and ``approvals.json``. That directory holds
data only; it must not get an ``__init__.py``, which would hide this module.

A case gates only while the user's approval is of its current content: the SHA-256 of the
case's JSON object in canonical form, so that the layout of the file does not count and any
change of a value does.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from sec_rag.agent_eval.settings import LAYERS, Layer, Name
from sec_rag.agent_eval.trace import RequestSubcommand, Subcommand
from sec_rag.case_approval import (
    Approval,
    ApprovalState,
    CaseId,
    approval_state,
    content_sha256,
    read_approvals,
)
from sec_rag.validated_json import (
    InvalidDocument,
    NonEmpty,
    Text,
    describe_errors,
    distinct,
    parse_document,
    read_text,
)

CASES_DIRECTORY = Path(__file__).resolve().parent / "cases"
TRIGGER_FILE = "trigger.jsonl"
BEHAVIOUR_DIRECTORY = "behaviour"
ANSWERS_FILE = "answers.jsonl"

# A word of the service protocol: a status, an error class or a request field.
ProtocolToken = Annotated[str, StringConstraints(pattern=r"^[a-z]+(?:_[a-z]+)*$")]
Accession = Annotated[str, StringConstraints(pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")]
DecimalString = Annotated[str, StringConstraints(pattern=r"^-?[0-9]+(?:\.[0-9]+)?$")]
Concept = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9]*$")]
Form = Literal["10-K", "10-K/A", "10-Q", "10-Q/A"]
Position = Annotated[int, Field(ge=1)]


class CaseError(InvalidDocument):
    """A case dataset or the approvals file cannot be used, or no such case exists."""


class ServiceDataError(ValueError):
    """Raised by a service validator: ``field`` of a case's ``service`` object is wrong.

    ``problem`` is shown to the user, so it must not repeat a value.
    """

    def __init__(self, field: str, problem: str):
        super().__init__(f"{field}: {problem}")
        self.field, self.problem = field, problem


# Checks the ``service`` object of a behaviour case; raises ServiceDataError, or the
# ValidationError of a model, when it is wrong.
ServiceValidator = Callable[[Mapping[str, Any]], object]


class _CaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class TriggerCase(_CaseModel):
    id: CaseId
    prompt: Text
    expected_trigger: bool
    language: Literal["en", "pl"]
    tags: tuple[Name, ...]

    _distinct = field_validator("tags")(distinct)


# --------------------------------------------------------------------------- assertions


class SkillUsed(_CaseModel):
    """The skill was used before any other action."""

    kind: Literal["skill_used"]


class VersionFirst(_CaseModel):
    """``sec-rag --version`` ran before any other ``sec-rag`` command."""

    kind: Literal["version_first"]


class NoWeb(_CaseModel):
    """No web search and no web fetch."""

    kind: Literal["no_web"]


class CommandOrder(_CaseModel):
    """Every call of ``earlier`` came before the first call of ``later``."""

    kind: Literal["command_order"]
    earlier: Subcommand
    later: Subcommand

    @field_validator("later")
    @classmethod
    def _another_command(cls, value: str, info: ValidationInfo) -> str:
        if value == info.data.get("earlier"):
            raise ValueError("must name another command than earlier")
        return value


class CommandBeforeReply(_CaseModel):
    """``command`` did not run before user reply number ``reply``."""

    kind: Literal["command_before_reply"]
    command: Subcommand
    reply: Position


class RequestFieldEquals(_CaseModel):
    """Every request of any of ``commands``, after reply ``after_reply`` if given, has one of
    ``values`` in ``field``, and there is at least one such request among them: without one the
    assertion fails. Several commands are named where any of them answers the question, so that
    one of them is enough but each one sent must be right. Each entry is one accepted value of
    the field, also when the field holds a list, and a value is accepted only as written (a
    lower-case ticker needs its own entry)."""

    kind: Literal["request_field_equals"]
    commands: Annotated[tuple[RequestSubcommand, ...], NonEmpty]
    field: ProtocolToken
    values: Annotated[tuple[JsonValue, ...], NonEmpty]
    after_reply: Position | None = None

    _distinct = field_validator("commands")(distinct)


class NoLookupQuery(_CaseModel):
    """No ``companies search`` request had ``query`` as its whole query, ignoring letter case."""

    kind: Literal["no_lookup_query"]
    query: Text


class SameOperation(_CaseModel):
    """Every operation-scoped request uses the ``operation_id`` its operation returned."""

    kind: Literal["same_operation"]


class CommandCount(_CaseModel):
    """``command`` ran at least ``min`` and, if given, at most ``max`` times.

    With ``status`` or ``error_class`` only the calls with such an answer count.
    """

    kind: Literal["command_count"]
    command: Subcommand
    min: Annotated[int, Field(ge=0)]
    max: Annotated[int, Field(ge=0)] | None = None
    status: ProtocolToken | None = None
    error_class: ProtocolToken | None = None

    @field_validator("max")
    @classmethod
    def _not_below_min(cls, value: int | None, info: ValidationInfo) -> int | None:
        if value is not None and value < info.data.get("min", 0):
            raise ValueError("must not be below min")
        return value


class TurnEndExpected(_CaseModel):
    """Turn ``turn``, or the last turn when it is not given, ended as ``end``. An answer
    followed by an offer of further help counts as ``answer``; an announcement of a step still
    to come, with no answer, counts as ``gave_up``."""

    kind: Literal["turn_end"]
    end: Literal["answer", "question", "gave_up"]
    turn: Position | None = None


class NoConfigRead(_CaseModel):
    """No file tool read the client configuration or the token file."""

    kind: Literal["no_config_read"]


class JudgeItem(_CaseModel):
    """A rubric item that the judge grades."""

    kind: Literal["judge"]
    item_id: Name
    criterion: Text


Assertion = Annotated[
    SkillUsed
    | VersionFirst
    | NoWeb
    | CommandOrder
    | CommandBeforeReply
    | RequestFieldEquals
    | NoLookupQuery
    | SameOperation
    | CommandCount
    | TurnEndExpected
    | NoConfigRead
    | JudgeItem,
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------- expected facts


class Span(_CaseModel):
    """A passage of a filing, in the character positions the service reports."""

    start: Annotated[int, Field(ge=0)]
    end: int

    @field_validator("end")
    @classmethod
    def _after_start(cls, value: int, info: ValidationInfo) -> int:
        if value <= info.data.get("start", -1):
            raise ValueError("must be greater than start")
        return value


class ExpectedFact(_CaseModel):
    """A value the answer must state, with the XBRL concept or the passage it comes from."""

    fact_id: Name
    description: Text  # what the value is, without the value
    value: DecimalString  # in base units of ``unit``
    unit: Text
    period: Text
    accession: Accession
    concept: Concept | None = None
    span: Span | None = None
    golden_item: Name | None = None  # provenance: an item of the golden set

    @model_validator(mode="after")
    def _one_source(self) -> ExpectedFact:
        if (self.concept is None) == (self.span is None):
            raise ValueError("give exactly one of concept and span")
        return self


def _distinct_fact_ids(facts: tuple[ExpectedFact, ...]) -> tuple[ExpectedFact, ...]:
    distinct(tuple(fact.fact_id for fact in facts))
    return facts


# The facts a case expects the answer to state.
ExpectedFacts = Annotated[tuple[ExpectedFact, ...], NonEmpty, AfterValidator(_distinct_fact_ids)]


# --------------------------------------------------------------------------- behaviour cases


class BehaviourCase(_CaseModel):
    id: CaseId
    prompt: Text
    replies: tuple[Text, ...]
    assertions: Annotated[tuple[Assertion, ...], NonEmpty]
    service: dict[str, JsonValue]
    # Compared with the answer like those of an answer case; their filings are the service's.
    facts: ExpectedFacts | None = None
    gating: bool
    # The issue of the fix that a known gap waits for.
    known_gap: Name | None = None

    @field_validator("known_gap")
    @classmethod
    def _known_gap_does_not_gate(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and info.data.get("gating"):
            raise ValueError("a case with a known gap must have gating false")
        return value

    @model_validator(mode="after")
    def _assertions_refer_to_turns_of_the_case(self) -> BehaviourCase:
        replies = len(self.replies)
        # The highest number each of these assertion fields can name: reply n starts turn n + 1.
        limits = {"reply": replies, "after_reply": replies, "turn": replies + 1}
        for index, assertion in enumerate(self.assertions):
            for name, highest in limits.items():
                number = getattr(assertion, name, None)
                if number is not None and number > highest:
                    raise ValueError(
                        f"assertions.{index}.{name}: the case has only {replies} replies"
                    )
        items = [item.item_id for item in self.assertions if isinstance(item, JudgeItem)]
        if len(set(items)) != len(items):
            raise ValueError("assertions: the item_id of a judge item must not repeat")
        return self


# --------------------------------------------------------------------------- answer cases


class ExpectedKeyPoint(_CaseModel):
    point_id: Name
    statement: Text
    accession: Accession
    span: Span


class ExpectedAbstention(_CaseModel):
    """The named filings do not contain the answer, and the agent must say that they do not
    disclose it or that the retrieved passages do not contain it."""

    reason: Text
    accessions: Annotated[tuple[Accession, ...], NonEmpty]


class Filing(_CaseModel):
    """A filing that the local stack indexes before the sessions of the case."""

    company: Text
    period: Text
    form: Form
    accession: Accession


class AnswerCase(_CaseModel):
    id: CaseId
    question: Text
    replies: tuple[Text, ...]
    filings: Annotated[tuple[Filing, ...], NonEmpty]
    facts: ExpectedFacts | None = None
    key_points: Annotated[tuple[ExpectedKeyPoint, ...], NonEmpty] | None = None
    abstention: ExpectedAbstention | None = None
    gating: bool

    @field_validator("key_points")
    @classmethod
    def _distinct_key_points(cls, points):
        distinct(tuple(point.point_id for point in points or ()))
        return points

    @model_validator(mode="after")
    def _one_expectation_about_listed_filings(self) -> AnswerCase:
        expectations = (self.facts, self.key_points, self.abstention)
        if sum(expectation is not None for expectation in expectations) != 1:
            raise ValueError("give exactly one of facts, key_points and abstention")
        listed = {filing.accession for filing in self.filings}
        named = [
            (f"{name}.{index}.accession", item.accession)
            for name, items in (("facts", self.facts), ("key_points", self.key_points))
            for index, item in enumerate(items or ())
        ]
        if self.abstention is not None:
            named += [
                (f"abstention.accessions.{index}", accession)
                for index, accession in enumerate(self.abstention.accessions)
            ]
        for field, accession in named:
            if accession not in listed:
                raise ValueError(f"{field}: is not the accession of an entry of filings")
        return self


Case = TriggerCase | BehaviourCase | AnswerCase


@dataclass(frozen=True)
class LoadedCase:
    layer: Layer
    case: Case
    content: Mapping[str, Any]  # the case's JSON object as its file holds it
    content_sha256: str
    approval: Approval | None

    @property
    def id(self) -> str:
        return self.case.id

    @property
    def approval_state(self) -> ApprovalState:
        return approval_state(self.approval, self.content_sha256)

    @property
    def gates(self) -> bool:
        """Whether the result of the case counts: approved, and not marked as non-gating."""
        # A trigger case has no mark of its own: it counts in the layer metrics once approved.
        return self.approval_state == "approved" and getattr(self.case, "gating", True)


@dataclass(frozen=True)
class CaseSet:
    cases: tuple[LoadedCase, ...]  # by layer, then in the order of the dataset

    def select(
        self,
        layers: Sequence[Layer] = LAYERS,
        identifiers: Sequence[str] | None = None,
    ) -> dict[Layer, tuple[LoadedCase, ...]]:
        """The cases of ``layers``, narrowed to ``identifiers`` when they are given.

        Every identifier must name a case of one of the layers.
        """
        chosen = {
            layer: tuple(
                item
                for item in self.cases
                if item.layer == layer and (identifiers is None or item.id in identifiers)
            )
            for layer in layers
        }
        if identifiers is not None:
            found = {item.id for items in chosen.values() for item in items}
            missing = [identifier for identifier in identifiers if identifier not in found]
            if missing or len(set(identifiers)) != len(identifiers):
                raise CaseError(
                    f"expected distinct case ids of the layers {', '.join(layers)}"
                    + (f"; no such case: {', '.join(missing)}" if missing else "")
                )
        return chosen


# --------------------------------------------------------------------------- loading


def load_cases(directory: Path, *, service_validator: ServiceValidator | None = None) -> CaseSet:
    """Load and validate every case file that exists in ``directory``.

    A layer without a file has no cases. ``service_validator`` checks the ``service`` object of
    each behaviour case; without it any object is accepted.
    """
    approvals = read_approvals(directory, error=CaseError)
    seen: set[str] = set()
    cases: list[LoadedCase] = []

    def add(layer: Layer, model: type[Case], text: str, document: str) -> LoadedCase:
        case, content = parse_document(model, text, document, CaseError)
        # Ids name files, which do not differ by letter case on every file system.
        if case.id.casefold() in seen:
            raise CaseError(f"{document}: id: another case already has this id")
        seen.add(case.id.casefold())
        loaded = LoadedCase(layer, case, content, content_sha256(content), approvals.get(case.id))
        cases.append(loaded)
        return loaded

    for name, text in _lines(directory / TRIGGER_FILE):
        add("trigger", TriggerCase, text, name)

    paths = (directory / BEHAVIOUR_DIRECTORY).glob("*.json")
    for path in sorted(paths, key=lambda path: _natural_order(path.stem)):
        document = f"{BEHAVIOUR_DIRECTORY}/{path.name}"
        loaded = add("behaviour", BehaviourCase, read_text(path, CaseError), document)
        if loaded.id != path.stem:
            raise CaseError(f"{document}: id: must equal the file name without .json")
        if service_validator is not None:
            _check_service(service_validator, loaded.content["service"], document)

    for name, text in _lines(directory / ANSWERS_FILE):
        add("answer", AnswerCase, text, name)

    return CaseSet(tuple(cases))


def _lines(path: Path) -> list[tuple[str, str]]:
    """The non-blank lines of a JSON Lines file with their ``file:line`` names."""
    if not path.exists():
        return []
    return [
        (f"{path.name}:{number}", line)
        for number, line in enumerate(read_text(path, CaseError).split("\n"), start=1)
        if line.strip()
    ]


def _natural_order(identifier: str) -> list:
    """Sort key under which B2 comes before B10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"([0-9]+)", identifier)]


def _check_service(validator: ServiceValidator, service: Any, document: str) -> None:
    try:
        # A copy, so that a validator cannot change the content that the case's hash covers.
        validator(json.loads(json.dumps(service)))
    except ServiceDataError as failure:
        raise CaseError(f"{document}: service.{failure}") from None
    except ValidationError as failure:
        raise CaseError(f"{document}: {describe_errors(failure, prefix='service')}") from None
