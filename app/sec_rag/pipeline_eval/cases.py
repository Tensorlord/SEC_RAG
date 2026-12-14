"""The cases of the pipeline evaluation and the user's approval of each case.

The data lies in the directory ``cases/`` next to this module, one JSON Lines file per kind
(``retrieval.jsonl``, ``facts.jsonl``, ``filings.jsonl``, ``companies.jsonl``), the corpus
manifest ``corpus.json``, ``approvals.json`` and ``facts_companies.json`` (the companies whose
XBRL facts a stack loads for the facts cases). That directory holds data only; it must not
get an ``__init__.py``, which would hide this module.

A case counts only while the user's approval is of its current content: the SHA-256 of the
case's JSON object in canonical form (see :mod:`sec_rag.case_approval`).

A span of a retrieval case is valid for one parsed text of one filing: its ``quote`` must equal
the parsed text at its offsets, and loading refuses a case whose quote does not.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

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
    distinct,
    parse_document,
    read_text,
)

CASES_DIRECTORY = Path(__file__).resolve().parent / "cases"

Kind = Literal["retrieval", "facts", "filings", "companies"]
# In the order in which a document lists them.
KINDS: tuple[Kind, ...] = get_args(Kind)
# The companies whose XBRL facts a stack that answers the facts cases loads. A company that a
# facts case expects to be unknown to the service (never loaded) is left out on purpose.
FACTS_COMPANIES_FILE = "facts_companies.json"
CASE_FILES: dict[Kind, str] = {
    "retrieval": "retrieval.jsonl",
    "facts": "facts.jsonl",
    "filings": "filings.jsonl",
    "companies": "companies.jsonl",
}

# A word of the service protocol: a status or a reason.
ProtocolToken = Annotated[str, StringConstraints(pattern=r"^[a-z]+(?:_[a-z]+)*$")]
# A tag, or the id of the issue that a known gap waits for.
Name = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*$", max_length=64)
]
Accession = Annotated[str, StringConstraints(pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")]
Cik = Annotated[str, StringConstraints(pattern=r"^[0-9]{10}$")]
DecimalString = Annotated[str, StringConstraints(pattern=r"^-?[0-9]+(?:\.[0-9]+)?$")]
Concept = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9]*$")]
Form = Literal["10-K", "10-K/A", "10-Q", "10-Q/A"]


class CaseError(InvalidDocument):
    """A case file or the approvals file cannot be used, or no such case exists."""


class CaseCorpus(Protocol):
    """The frozen corpus as the cases see it."""

    @property
    def accessions(self) -> frozenset[str]: ...

    def parsed_text(self, accession: str) -> str:
        """The parsed text of the primary document of ``accession``, the coordinates of spans."""
        ...


class _CaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _Case(_CaseModel):
    """What every kind of case states."""

    id: CaseId
    gating: bool
    # A short name of the fix that a known gap waits for.
    known_gap: Name | None = None
    tags: tuple[Name, ...] = ()

    _distinct_tags = field_validator("tags")(distinct)

    @field_validator("known_gap")
    @classmethod
    def _known_gap_does_not_gate(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and info.data.get("gating"):
            raise ValueError("a case with a known gap must have gating false")
        return value


# --------------------------------------------------------------------------- retrieval


class Alternative(_CaseModel):
    """One place in a filing that states the evidence: a span with its exact quote."""

    accession: Accession
    start: Annotated[int, Field(ge=0)]
    end: int
    quote: Text

    @field_validator("end")
    @classmethod
    def _after_start(cls, value: int, info: ValidationInfo) -> int:
        if value <= info.data.get("start", -1):
            raise ValueError("must be greater than start")
        return value


class EvidenceItem(_CaseModel):
    """One thing the question needs; it is found at any one of its alternatives."""

    alternatives: Annotated[tuple[Alternative, ...], NonEmpty]


class RetrievalCase(_Case):
    question: Text
    language: Literal["en", "pl"]
    split: Literal["tuning", "confirmation"]
    # The accessions the question is scoped to.
    filings: Annotated[tuple[Accession, ...], NonEmpty]
    evidence: Annotated[tuple[EvidenceItem, ...], NonEmpty]
    # The case this one paraphrases, with the same evidence.
    paraphrase_of: CaseId | None = None

    _distinct_filings = field_validator("filings")(distinct)

    @model_validator(mode="after")
    def _evidence_lies_in_the_scoped_filings(self) -> RetrievalCase:
        for item_index, item in enumerate(self.evidence):
            for index, alternative in enumerate(item.alternatives):
                if alternative.accession not in self.filings:
                    raise ValueError(
                        f"evidence.{item_index}.alternatives.{index}.accession: "
                        "is not an entry of filings"
                    )
        if self.paraphrase_of == self.id:
            raise ValueError("paraphrase_of: a case cannot paraphrase itself")
        return self


# --------------------------------------------------------------------------- search checks


class FactsRequest(_CaseModel):
    """The ``facts search`` request."""

    company: Text
    concept: Concept
    period: Text | None = None
    form: Form | None = None


class ExpectedFactValue(_CaseModel):
    """The fact the answer must hold, as the filing states it."""

    value: DecimalString  # in base units of ``unit``
    unit: Text
    # None for a fact at one instant.
    period_start: datetime.date | None
    period_end: datetime.date
    accession: Accession


class FactsCase(_Case):
    request: FactsRequest
    # Either the fact the answer holds, or the status (and reason) the service answers.
    expected_fact: ExpectedFactValue | None = None
    expected_status: ProtocolToken | None = None
    expected_reason: ProtocolToken | None = None

    @model_validator(mode="after")
    def _one_expectation(self) -> FactsCase:
        if (self.expected_fact is None) == (self.expected_status is None):
            raise ValueError("give exactly one of expected_fact and expected_status")
        if self.expected_reason is not None and self.expected_status is None:
            raise ValueError("expected_reason: needs expected_status")
        return self


class FilingsRequest(_CaseModel):
    """The ``filings search`` request."""

    company: Text
    period: Text | None = None
    form: Form | None = None


class FilingsCase(_Case):
    request: FilingsRequest
    expected_status: ProtocolToken
    expected_reason: ProtocolToken | None = None
    # The accessions of each bundle the answer lists; none for an answer without bundles.
    expected_bundles: tuple[Annotated[tuple[Accession, ...], NonEmpty], ...]


class CompaniesCase(_Case):
    query: Text
    expected_cik: Cik


Case = RetrievalCase | FactsCase | FilingsCase | CompaniesCase
_MODELS: dict[Kind, type[Case]] = {
    "retrieval": RetrievalCase,
    "facts": FactsCase,
    "filings": FilingsCase,
    "companies": CompaniesCase,
}


# --------------------------------------------------------------------------- loading


@dataclass(frozen=True)
class CaseRecord:
    """A validated case and where its object stands in its file."""

    kind: Kind
    case: Case
    content: Mapping[str, Any]  # the case's JSON object as its file holds it
    document: str  # ``file:line``, for messages
    file: str
    line: int  # 1-based


@dataclass(frozen=True)
class LoadedCase:
    kind: Kind
    case: Case
    content: Mapping[str, Any]
    content_sha256: str
    approval: Approval | None

    @property
    def id(self) -> str:
        return self.case.id

    @property
    def approval_state(self) -> ApprovalState:
        return approval_state(self.approval, self.content_sha256)

    @property
    def approved(self) -> bool:
        """Whether the user approved the current content: only such a case counts."""
        return self.approval_state == "approved"

    @property
    def gates(self) -> bool:
        """Whether the result of the case gates: approved, and not marked as non-gating."""
        return self.approved and self.case.gating


@dataclass(frozen=True)
class CaseSet:
    cases: tuple[LoadedCase, ...]  # by kind, then in the order of the file

    def select(
        self, kinds: Sequence[Kind] = KINDS, identifiers: Sequence[str] | None = None
    ) -> tuple[LoadedCase, ...]:
        """The cases of ``kinds``, narrowed to ``identifiers`` when they are given.

        Every identifier must name a case of one of the kinds.
        """
        chosen = tuple(
            item
            for item in self.cases
            if item.kind in kinds and (identifiers is None or item.id in identifiers)
        )
        if identifiers is not None:
            found = {item.id for item in chosen}
            missing = [identifier for identifier in identifiers if identifier not in found]
            if missing or len(set(identifiers)) != len(identifiers):
                raise CaseError(
                    f"expected distinct case ids of the kinds {', '.join(kinds)}"
                    + (f"; no such case: {', '.join(missing)}" if missing else "")
                )
        return chosen


def read_case_records(directory: Path) -> tuple[CaseRecord, ...]:
    """Every case of ``directory``, checked for its shape and against the other cases.

    The spans are not compared with the corpus: that is :func:`load_cases`.
    """
    records: list[CaseRecord] = []
    seen: set[str] = set()
    for kind in KINDS:
        name = CASE_FILES[kind]
        for number, line in _lines(directory / name):
            document = f"{name}:{number}"
            case, content = parse_document(_MODELS[kind], line, document, CaseError)
            # Ids name files and approvals, which do not differ by letter case everywhere.
            if case.id.casefold() in seen:
                raise CaseError(f"{document}: id: another case already has this id")
            seen.add(case.id.casefold())
            records.append(CaseRecord(kind, case, content, document, name, number))
    retrieval_ids = {record.case.id for record in records if record.kind == "retrieval"}
    for record in records:
        parent = getattr(record.case, "paraphrase_of", None)
        if parent is not None and parent not in retrieval_ids:
            raise CaseError(
                f"{record.document}: paraphrase_of: names no case of {CASE_FILES['retrieval']}"
            )
    return tuple(records)


def check_against_corpus(record: CaseRecord, corpus: CaseCorpus) -> None:
    """Refuse a retrieval case that names a filing outside the corpus or a quote that is not
    the parsed text at its offsets. The message holds no quote."""
    case = record.case
    if not isinstance(case, RetrievalCase):
        return
    for index, accession in enumerate(case.filings):
        if accession not in corpus.accessions:
            raise CaseError(f"{record.document}: filings.{index}: is not in the corpus")
    for item_index, item in enumerate(case.evidence):
        for index, alternative in enumerate(item.alternatives):
            field = f"evidence.{item_index}.alternatives.{index}"
            text = corpus.parsed_text(alternative.accession)
            if alternative.end > len(text):
                raise CaseError(
                    f"{record.document}: {field}.end: lies beyond the end of the parsed text "
                    f"of {alternative.accession}"
                )
            if text[alternative.start : alternative.end] != alternative.quote:
                raise CaseError(
                    f"{record.document}: {field}.quote: differs from the parsed text of "
                    f"{alternative.accession} at {alternative.start} to {alternative.end}"
                )


def load_cases(directory: Path, corpus: CaseCorpus) -> CaseSet:
    """Load and validate every case of ``directory`` against the frozen corpus.

    A kind without a file has no cases. The corpus is read only for retrieval cases.
    """
    approvals = read_approvals(directory, error=CaseError)
    loaded = []
    for record in read_case_records(directory):
        check_against_corpus(record, corpus)
        loaded.append(
            LoadedCase(
                record.kind,
                record.case,
                record.content,
                content_sha256(record.content),
                approvals.get(record.case.id),
            )
        )
    return CaseSet(tuple(loaded))


def replace_case_contents(
    directory: Path, records: Sequence[CaseRecord], contents: Mapping[str, Mapping[str, Any]]
) -> None:
    """Write the new JSON object of each case named in ``contents`` (by id) over its line.

    Nothing else in the files changes, and ``approvals.json`` is never touched: a changed case
    stays without the user's approval until the user approves it again.
    """
    by_file: dict[str, dict[int, Mapping[str, Any]]] = {}
    for record in records:
        if record.case.id in contents:
            by_file.setdefault(record.file, {})[record.line] = contents[record.case.id]
    for name, replacements in by_file.items():
        path = directory / name
        lines = read_text(path, CaseError).split("\n")
        for number, content in replacements.items():
            lines[number - 1] = json.dumps(content, ensure_ascii=False)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        temporary.replace(path)


class _FactsCompany(_CaseModel):
    cik: Cik
    name: Text


class _FactsCompanies(_CaseModel):
    version: Annotated[int, Field(ge=1, le=1)]
    companies: Annotated[tuple[_FactsCompany, ...], NonEmpty]


def load_facts_companies(directory: Path) -> tuple[str, ...]:
    """The CIKs whose facts the stack loads for the facts cases of ``directory``."""
    path = directory / FACTS_COMPANIES_FILE
    document, _ = parse_document(_FactsCompanies, read_text(path, CaseError), str(path), CaseError)
    ciks = tuple(company.cik for company in document.companies)
    if len(set(ciks)) != len(ciks):
        raise CaseError(f"{path}: companies: a CIK is listed twice")
    return ciks


def _lines(path: Path) -> list[tuple[int, str]]:
    """The non-blank lines of a JSON Lines file with their line numbers."""
    if not path.exists():
        return []
    return [
        (number, line)
        for number, line in enumerate(read_text(path, CaseError).split("\n"), start=1)
        if line.strip()
    ]
