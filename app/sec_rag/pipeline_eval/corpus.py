"""The frozen corpus: fetch the filings once, pin them, verify the pin, move quotes to a new parse.

The evaluation's spans are character offsets in the parsed text of a filing, so they are valid
only for one parsed text. The corpus is therefore frozen:

- ``corpus_root`` (outside every repository) keeps the raw bytes the production fetcher returned
  for each filing, one file per accession;
- the manifest in the repository keeps, per filing, what the worker's job request holds and the
  *pin*: the SHA-256 of those raw bytes, the SHA-256 of the parsed text (UTF-8) and the parser
  version. The pin covers exactly these three values.

A run reads the parsed text of a filing only through :class:`FrozenCorpus`, which refuses a filing
whose raw bytes, parsed text or parser version no longer match the pin, and names ``reanchor``
when only the parse moved. ``reanchor`` relocates the quotes of the cases in the new parsed text
and writes the moved offsets; it never writes ``approvals.json``, so a case it changed no longer
has the user's approval of its content.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from sec_rag.pipeline_eval.cases import (
    Accession,
    CaseRecord,
    Cik,
    Form,
    RetrievalCase,
    read_case_records,
    replace_case_contents,
)
from sec_rag.validated_json import (
    FirstVersion,
    InvalidDocument,
    Text,
    distinct,
    parse_document,
    read_text,
)

# In the cases directory, so that the manifest and the cases that rest on it change together.
MANIFEST_FILE = "corpus.json"
APP_DIRECTORY = Path(__file__).resolve().parents[2]
_PARSING_CONFIGURATION = APP_DIRECTORY / "config" / "bulk" / "parsing.json"
_SERVICE_CONFIGURATION = APP_DIRECTORY / "config" / "on_demand.v1.json"
RAW_SUFFIX = ".raw"

REANCHOR_COMMAND = "python -m sec_rag.pipeline_eval reanchor"
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class CorpusError(InvalidDocument):
    """The corpus or its manifest cannot be used."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Pin(_Model):
    """What a filing was when it was frozen."""

    raw_sha256: Sha256
    parsed_sha256: Sha256
    parser_version: Text


class CorpusFiling(_Model):
    """A filing of the corpus: the job request the worker would get, and its pin."""

    accession: Accession
    cik: Cik
    form: Form
    year: Annotated[int, Field(ge=1900)]
    primary_document: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+$")]
    source_url: Text
    # The ``period`` of a ``filings search`` that returns the bundle holding this filing (an ISO
    # report date): the service profile finds the filing in the catalog with it. Not part of the
    # job request.
    period: Text | None = None
    # Absent until ``corpus fetch`` froze the filing.
    pin: Pin | None = None


class CorpusManifest(_Model):
    version: FirstVersion
    filings: tuple[CorpusFiling, ...]

    @field_validator("filings")
    @classmethod
    def _distinct_accessions(cls, filings: tuple[CorpusFiling, ...]) -> tuple[CorpusFiling, ...]:
        distinct(tuple(filing.accession for filing in filings))
        return filings


class DocumentFetcher(Protocol):
    """The port of the production fetcher (``PipelineDocumentFetcher``): the raw bytes of the
    primary document of the filing a job request names."""

    async def fetch(self, request: dict, budget: Any) -> tuple[bytes, dict]: ...


class Parser(Protocol):
    """The pipeline's parser port; ``parse(raw, metadata).source`` is the parsed text."""

    def parse(self, raw: bytes, metadata: Mapping[str, Any]) -> Any: ...


@dataclass(frozen=True)
class CorpusParser:
    """The parser that freezes and reads the corpus, with the version that goes into the pin."""

    parser: Parser
    version: str

    def parse(self, raw: bytes, filing: CorpusFiling) -> Any:
        """The parser's result for the filing (a ``ParsedFiling`` for the production parser)."""
        try:
            return self.parser.parse(raw, filing_request(filing))
        except ValueError:
            raise CorpusError(f"{filing.accession}: the parser cannot parse the document") from None

    def parsed_text(self, raw: bytes, filing: CorpusFiling) -> str:
        return self.parse(raw, filing).source


# --------------------------------------------------------------------------- manifest


def load_manifest(path: Path) -> CorpusManifest:
    manifest, _ = parse_document(CorpusManifest, read_text(path, CorpusError), str(path), CorpusError)
    return manifest


def write_manifest(path: Path, manifest: CorpusManifest) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def filing_request(filing: CorpusFiling) -> dict[str, Any]:
    """The job request the service's ``filings index`` creates for the filing."""
    return {
        "accession": filing.accession,
        "cik": filing.cik,
        "form": filing.form,
        "year": filing.year,
        "primary_document": filing.primary_document,
        "source_url": filing.source_url,
    }


def raw_path(corpus_root: Path, accession: str) -> Path:
    return corpus_root / f"{accession}{RAW_SUFFIX}"


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_sha256(text: str) -> str:
    return sha256_of(text.encode("utf-8"))


# --------------------------------------------------------------------------- fetch


@dataclass(frozen=True)
class FetchResult:
    fetched: tuple[str, ...]  # accessions downloaded in this run
    pinned: tuple[str, ...]  # accessions that got their pin in this run
    unchanged: tuple[str, ...]  # accessions already frozen


async def fetch_corpus(
    manifest_path: Path, corpus_root: Path, fetcher: DocumentFetcher, parser: CorpusParser
) -> FetchResult:
    """Freeze every filing of the manifest that is not frozen yet.

    A filing is downloaded only when its raw file is missing. A filing without a pin gets one; a
    filing with a pin must still give the pinned raw bytes (a re-served document is refused, the
    file is not written) and the pinned parse. The manifest is written after each filing.
    """
    manifest = load_manifest(manifest_path)
    filings = list(manifest.filings)
    fetched, pinned, unchanged = [], [], []
    for index, filing in enumerate(filings):
        path = raw_path(corpus_root, filing.accession)
        if filing.pin is not None and path.exists():
            unchanged.append(filing.accession)
            continue
        if path.exists():
            raw = path.read_bytes()
        else:
            raw, _ = await fetcher.fetch(filing_request(filing), None)
            if filing.pin is not None and sha256_of(raw) != filing.pin.raw_sha256:
                raise CorpusError(
                    f"{filing.accession}: the document served now differs from the pinned bytes"
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_bytes(path, raw)
            fetched.append(filing.accession)
        pin = Pin(
            raw_sha256=sha256_of(raw),
            parsed_sha256=text_sha256(parser.parsed_text(raw, filing)),
            parser_version=parser.version,
        )
        if filing.pin is not None and filing.pin != pin:
            raise CorpusError(
                f"{filing.accession}: the parse differs from the pin; run {REANCHOR_COMMAND}"
            )
        filings[index] = filing.model_copy(update={"pin": pin})
        pinned.append(filing.accession)
        write_manifest(manifest_path, manifest.model_copy(update={"filings": tuple(filings)}))
    return FetchResult(tuple(fetched), tuple(pinned), tuple(unchanged))


def _write_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


# --------------------------------------------------------------------------- verify

Problem = Literal[
    "not_pinned", "raw_missing", "raw_changed", "parser_version_changed", "parsed_text_changed"
]
_MESSAGES: dict[Problem, str] = {
    "not_pinned": "the filing has no pin; run corpus fetch",
    "raw_missing": "the raw file is missing from the corpus root; run corpus fetch",
    "raw_changed": "the raw bytes differ from the pin: this is no longer the frozen filing",
    "parser_version_changed": f"the parser version differs from the pin; run {REANCHOR_COMMAND}",
    "parsed_text_changed": f"the parsed text differs from the pin; run {REANCHOR_COMMAND}",
}


@dataclass(frozen=True)
class Finding:
    accession: str
    problem: Problem

    @property
    def message(self) -> str:
        return f"{self.accession}: {_MESSAGES[self.problem]}"


def verify_corpus(
    manifest_path: Path, corpus_root: Path, parser: CorpusParser
) -> tuple[Finding, ...]:
    """Every difference between the corpus and the pin of the manifest; none when it matches."""
    findings: list[Finding] = []
    for filing in load_manifest(manifest_path).filings:
        found, _ = _inspect(filing, corpus_root, parser)
        findings += found
    return tuple(findings)


def _inspect(
    filing: CorpusFiling, corpus_root: Path, parser: CorpusParser
) -> tuple[list[Finding], Any | None]:
    """The differences of one filing from its pin, and its parse (the parser's result, one
    parse only) when the raw bytes are the pinned ones."""
    pin = filing.pin
    if pin is None:
        return [Finding(filing.accession, "not_pinned")], None
    path = raw_path(corpus_root, filing.accession)
    if not path.exists():
        return [Finding(filing.accession, "raw_missing")], None
    raw = path.read_bytes()
    if sha256_of(raw) != pin.raw_sha256:
        return [Finding(filing.accession, "raw_changed")], None
    parsed = parser.parse(raw, filing)
    findings = []
    if parser.version != pin.parser_version:
        findings.append(Finding(filing.accession, "parser_version_changed"))
    if text_sha256(parsed.source) != pin.parsed_sha256:
        findings.append(Finding(filing.accession, "parsed_text_changed"))
    return findings, parsed


class FrozenCorpus:
    """The corpus as the cases and the runs read it: a filing is read only if it matches its pin."""

    def __init__(self, manifest_path: Path, corpus_root: Path, parser: CorpusParser) -> None:
        self._manifest = {filing.accession: filing for filing in load_manifest(manifest_path).filings}
        self._root = corpus_root
        self._parser = parser
        self._parsed: dict[str, Any] = {}

    @property
    def accessions(self) -> frozenset[str]:
        return frozenset(self._manifest)

    @property
    def parser_version(self) -> str:
        return self._parser.version

    def filing(self, accession: str) -> CorpusFiling:
        """The manifest entry of the filing (its job request fields and its pin)."""
        return self._manifest[accession]

    def parsed_filing(self, accession: str) -> Any:
        """The parser's result for the filing, parsed once per corpus object."""
        if accession not in self._parsed:
            filing = self._manifest[accession]
            findings, parsed = _inspect(filing, self._root, self._parser)
            if findings:
                raise CorpusError("; ".join(finding.message for finding in findings))
            assert parsed is not None
            self._parsed[accession] = parsed
        return self._parsed[accession]

    def parsed_text(self, accession: str) -> str:
        return self.parsed_filing(accession).source


# --------------------------------------------------------------------------- reanchor


@dataclass(frozen=True)
class Moved:
    case_id: str
    location: str  # evidence.<item>.alternatives.<alternative>
    old: tuple[int, int]
    new: tuple[int, int]


@dataclass(frozen=True)
class Unplaced:
    case_id: str
    location: str
    reason: Literal["not_found", "found_more_than_once"]


@dataclass(frozen=True)
class ReanchorResult:
    moved: tuple[Moved, ...]
    unplaced: tuple[Unplaced, ...]
    repinned: tuple[str, ...]  # accessions whose pin now holds the new parse


def reanchor(
    cases_directory: Path, manifest_path: Path, corpus_root: Path, parser: CorpusParser
) -> ReanchorResult:
    """Move each quote of the cases to its place in the current parse of its filing.

    Only a filing whose raw bytes still match the pin is reanchored. A quote is moved when it
    occurs exactly once in the new parsed text and is listed when it occurs not at all or more
    than once (its case keeps its offsets). The pins of the reanchored filings take the new parse.
    The cases it changed are written over their lines; ``approvals.json`` is never written.
    """
    manifest = load_manifest(manifest_path)
    texts: dict[str, str] = {}
    pins: dict[str, Pin] = {}
    for filing in manifest.filings:
        if filing.pin is None:
            raise CorpusError(f"{filing.accession}: {_MESSAGES['not_pinned']}")
        path = raw_path(corpus_root, filing.accession)
        if not path.exists():
            raise CorpusError(f"{filing.accession}: {_MESSAGES['raw_missing']}")
        raw = path.read_bytes()
        if sha256_of(raw) != filing.pin.raw_sha256:
            raise CorpusError(f"{filing.accession}: {_MESSAGES['raw_changed']}")
        text = parser.parsed_text(raw, filing)
        new_pin = filing.pin.model_copy(
            update={"parsed_sha256": text_sha256(text), "parser_version": parser.version}
        )
        if new_pin != filing.pin:
            texts[filing.accession] = text
            pins[filing.accession] = new_pin

    records = read_case_records(cases_directory)
    moved: list[Moved] = []
    unplaced: list[Unplaced] = []
    contents: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record.case, RetrievalCase):
            continue
        content = _reanchored(record, texts, moved, unplaced)
        if content is not None:
            contents[record.case.id] = content
    replace_case_contents(cases_directory, records, contents)

    write_manifest(
        manifest_path,
        manifest.model_copy(
            update={
                "filings": tuple(
                    filing.model_copy(update={"pin": pins[filing.accession]})
                    if filing.accession in pins
                    else filing
                    for filing in manifest.filings
                )
            }
        ),
    )
    return ReanchorResult(tuple(moved), tuple(unplaced), tuple(sorted(pins)))


def _reanchored(
    record: CaseRecord, texts: Mapping[str, str], moved: list[Moved], unplaced: list[Unplaced]
) -> Mapping[str, Any] | None:
    """The case's JSON object with moved offsets, or None when no span of it moved."""
    case = record.case
    assert isinstance(case, RetrievalCase)
    content = copy.deepcopy(dict(record.content))
    changed = False
    for item_index, item in enumerate(case.evidence):
        for index, alternative in enumerate(item.alternatives):
            text = texts.get(alternative.accession)
            if text is None:
                continue  # the filing's parse did not change
            location = f"evidence.{item_index}.alternatives.{index}"
            if text[alternative.start : alternative.end] == alternative.quote:
                continue
            positions = _occurrences(text, alternative.quote)
            if len(positions) != 1:
                reason = "not_found" if not positions else "found_more_than_once"
                unplaced.append(Unplaced(case.id, location, reason))
                continue
            start = positions[0]
            end = start + len(alternative.quote)
            target = content["evidence"][item_index]["alternatives"][index]
            target["start"], target["end"] = start, end
            moved.append(Moved(case.id, location, (alternative.start, alternative.end), (start, end)))
            changed = True
    return content if changed else None


def _occurrences(text: str, quote: str) -> list[int]:
    """The first two places where ``quote`` starts in ``text``, overlapping ones included."""
    positions: list[int] = []
    position = text.find(quote)
    while position != -1 and len(positions) < 2:
        positions.append(position)
        position = text.find(quote, position + 1)
    return positions


# --------------------------------------------------------------------------- production parts


def production_parser() -> CorpusParser:
    """The parser of the service, as ``config/bulk/parsing.json`` configures it."""
    from sec_rag.bulk.parsing import ParsingConfig
    from sec_rag.pipeline.parser import HtmlFilingParser

    config = ParsingConfig.from_path(_PARSING_CONFIGURATION)
    return CorpusParser(HtmlFilingParser(config), config.parser_version)


@asynccontextmanager
async def production_fetcher(user_agent: str) -> AsyncIterator[DocumentFetcher]:
    """The service's fetcher of primary documents (retries, request rate and SEC host check as
    in production), with the request budget kept in memory."""
    from sec_rag.catalog import CatalogConfig
    from sec_rag.pipeline.request_budget import FakeRequestBudget
    from sec_rag.pipeline.sec_http import (
        SEC_RETRY_ATTEMPTS,
        SEC_RETRY_BACKOFF_SECONDS,
        PipelineDocumentFetcher,
        PrimaryDocumentFetcher,
        SecHttpClient,
    )

    document = json.loads(_SERVICE_CONFIGURATION.read_text(encoding="utf-8"))["pipeline"]
    catalog = CatalogConfig.load(_SERVICE_CONFIGURATION)
    http = SecHttpClient(
        FakeRequestBudget(document["sec_total_rate"], document["sec_foreground_share"]),
        timeout_seconds=catalog.http_timeout_seconds,
        retry_attempts=SEC_RETRY_ATTEMPTS,
        retry_backoff_seconds=SEC_RETRY_BACKOFF_SECONDS,
        user_agent=user_agent,
    )
    try:
        yield PipelineDocumentFetcher(PrimaryDocumentFetcher(http, catalog.primary_document_url))
    finally:
        await http.aclose()
