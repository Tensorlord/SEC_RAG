"""Builders for the tests of the pipeline evaluation: a corpus of small texts, a fake fetcher
and parser, and valid cases of every kind."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sec_rag.pipeline_eval.corpus import (
    MANIFEST_FILE,
    CorpusParser,
    FrozenCorpus,
    fetch_corpus,
)
from sec_rag.pipeline_eval.settings import SETTINGS_PATH

ACCESSION_A = "0000000001-24-000001"
ACCESSION_B = "0000000002-24-000002"
TEXT_A = "Item 7. Revenue grew 5 percent to $200 million. Cash was $40 million at year end."
TEXT_B = "Item 1A. Supply of chips is limited. We depend on one supplier."


@dataclass(frozen=True)
class _Parsed:
    source: str


class TransformParser:
    """A parser double: the parsed text is a function of the raw text."""

    def __init__(self, transform: Callable[[str], str] = lambda text: text):
        self.transform = transform

    def parse(self, raw: bytes, metadata: Mapping[str, Any]) -> _Parsed:
        if b"UNPARSABLE" in raw:
            raise ValueError("cannot parse")
        return _Parsed(self.transform(raw.decode("utf-8")))


def corpus_parser(transform=lambda text: text, version="parser-1") -> CorpusParser:
    return CorpusParser(TransformParser(transform), version)


class FakeFetcher:
    """Serves the raw bytes it was given and records every request."""

    def __init__(self, documents: Mapping[str, bytes]):
        self.documents = dict(documents)
        self.requests: list[dict] = []

    async def fetch(self, request: dict, budget: Any) -> tuple[bytes, dict]:
        self.requests.append(request)
        return self.documents[request["accession"]], request


def fetcher_factory(fetcher: FakeFetcher):
    @asynccontextmanager
    async def factory(user_agent: str):
        factory.user_agents.append(user_agent)
        yield fetcher

    factory.user_agents = []
    return factory


def manifest_entry(accession: str, **overrides) -> dict:
    entry = {
        "accession": accession,
        "cik": "0000000001",
        "form": "10-K",
        "year": 2024,
        "primary_document": "filing.htm",
        "source_url": f"https://www.sec.gov/Archives/edgar/data/1/{accession}/filing.htm",
    }
    return entry | overrides


def write_manifest_file(directory: Path, accessions=(ACCESSION_A, ACCESSION_B)) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST_FILE
    path.write_text(
        json.dumps({"version": 1, "filings": [manifest_entry(a) for a in accessions]}),
        encoding="utf-8",
    )
    return path


def freeze_corpus(
    tmp_path: Path, texts: Mapping[str, str] | None = None, parser: CorpusParser | None = None
):
    """A frozen corpus of ``texts``: the cases directory with its manifest, the corpus root and
    the parser. The filings are fetched and pinned through the production code path."""
    texts = {ACCESSION_A: TEXT_A, ACCESSION_B: TEXT_B} if texts is None else texts
    parser = parser or corpus_parser()
    cases_directory = tmp_path / "cases"
    manifest = write_manifest_file(cases_directory, tuple(texts))
    corpus_root = tmp_path / "corpus"
    fetcher = FakeFetcher({accession: text.encode("utf-8") for accession, text in texts.items()})
    asyncio.run(fetch_corpus(manifest, corpus_root, fetcher, parser))
    return cases_directory, manifest, corpus_root, parser


def frozen(manifest: Path, corpus_root: Path, parser: CorpusParser) -> FrozenCorpus:
    return FrozenCorpus(manifest, corpus_root, parser)


def span(accession: str, text: str, quote: str, occurrence: int = 0) -> dict:
    """An alternative whose offsets are those of the ``occurrence``-th ``quote`` in ``text``."""
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(quote, start + 1)
    return {"accession": accession, "start": start, "end": start + len(quote), "quote": quote}


def retrieval_case(**overrides) -> dict:
    case = {
        "id": "R1",
        "question": "How much did revenue grow?",
        "language": "en",
        "split": "tuning",
        "filings": [ACCESSION_A],
        "evidence": [{"alternatives": [span(ACCESSION_A, TEXT_A, "Revenue grew 5 percent")]}],
        "gating": True,
    }
    return case | overrides


def facts_case(**overrides) -> dict:
    case = {
        "id": "F1",
        "request": {"company": "ACME", "concept": "Revenues", "period": "FY2024"},
        "expected_fact": {
            "value": "200000000",
            "unit": "USD",
            "period_start": "2024-01-01",
            "period_end": "2024-12-31",
            "accession": ACCESSION_A,
        },
        "gating": True,
    }
    return case | overrides


def filings_case(**overrides) -> dict:
    case = {
        "id": "G1",
        "request": {"company": "ACME", "period": "FY2024"},
        "expected_status": "ok",
        "expected_bundles": [[ACCESSION_A]],
        "gating": True,
    }
    return case | overrides


def companies_case(**overrides) -> dict:
    case = {"id": "C1", "query": "acme", "expected_cik": "0000000001", "gating": True}
    return case | overrides


FILES = {
    "retrieval": "retrieval.jsonl",
    "facts": "facts.jsonl",
    "filings": "filings.jsonl",
    "companies": "companies.jsonl",
}


def write_cases(directory: Path, approvals: dict | None = None, **cases: list[dict]) -> Path:
    """Write the cases of each kind (``retrieval=[...]``) as the JSON Lines files."""
    directory.mkdir(parents=True, exist_ok=True)
    for kind, items in cases.items():
        text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        (directory / FILES[kind]).write_text(text, encoding="utf-8")
    if approvals is not None:
        (directory / "approvals.json").write_text(json.dumps(approvals), encoding="utf-8")
    return directory


def write_settings(path: Path, report_root: Path, corpus_root: Path) -> Path:
    """A settings file: the sections of the checked-in one, with these two directories."""
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8")) | {
        "report_root": report_root.as_posix(), "corpus_root": corpus_root.as_posix()}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path
