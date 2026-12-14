"""The outside world of the scripted service, filled from a case's data.

These stand at the application's ports for what a deployed service reaches over the network:
the SEC, the filing parser's input, the embedding and reranking providers and the XBRL table.
None of them answers a request of the service's protocol; the application does that.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from sec_rag.agent_eval.scripted_service.data import Filing, ServiceData
from sec_rag.catalog import CatalogConfig, primary_document_url
from sec_rag.pipeline.parser import FilingSection, ParsedFiling


def _document_name(accession: str) -> str:
    return f"{accession}.htm"


def _source_text(filing: Filing) -> str:
    """A stand-in for the parsed text, with every passage at its offset."""
    text = ""
    for passage in sorted(filing.passages, key=lambda passage: passage.start):
        text += " " * (passage.start - len(text)) + passage.text
    return text


class CaseSec:
    """The SEC's answers: the company list, submissions, fiscal labels and documents.

    Everything else is answered 404, and nothing reaches the network.
    """

    def __init__(self, data: ServiceData, catalog: CatalogConfig):
        # URL to the status and the keyword arguments of the response.
        self._answers: dict[str, tuple[int, dict[str, Any]]] = {}
        members = [
            {"cik_str": int(company.cik), "ticker": ticker, "title": company.name}
            for company in data.companies
            for ticker in company.tickers
        ]
        self._json(catalog.ticker_url, {str(number): entry for number, entry in enumerate(members)})
        for company in data.companies:
            filings = company.filings
            recent = {
                "accessionNumber": [filing.accession for filing in filings],
                "form": [filing.form for filing in filings],
                "reportDate": [filing.report_date for filing in filings],
                "filingDate": [filing.filing_date for filing in filings],
                "primaryDocument": [_document_name(filing.accession) for filing in filings],
            }
            self._json(
                catalog.submissions_url.format(cik=company.cik),
                {
                    "cik": company.cik,
                    "name": company.name,
                    "tickers": list(company.tickers),
                    "filings": {"files": [], "recent": recent},
                },
            )
            # The application reads a filing's fiscal label from the company's XBRL facts.
            labels = [
                {
                    "accn": filing.accession,
                    "fy": filing.fiscal_year,
                    "fp": filing.fiscal_period,
                    "form": filing.form,
                }
                for filing in filings
                if filing.fiscal_year is not None
            ]
            if labels:
                self._json(
                    catalog.companyfacts_url.format(cik=company.cik),
                    {"facts": {"us-gaap": {"Assets": {"units": {"USD": labels}}}}},
                )
            for filing in filings:
                url = primary_document_url(
                    catalog.primary_document_url,
                    company.cik,
                    filing.accession,
                    _document_name(filing.accession),
                )
                # An unavailable document has no answer here, so it is a 404.
                if filing.document == "available":
                    self._answers[url] = (200, {"text": _source_text(filing)})
                elif filing.document == "error":
                    self._answers[url] = (500, {})

    def _json(self, url: str, payload: dict[str, Any]) -> None:
        self._answers[url] = (200, {"json": payload})

    def respond(self, request: httpx.Request) -> httpx.Response:
        status, content = self._answers.get(str(request.url), (404, {}))
        return httpx.Response(status, **content)


class CaseParser:
    """The parser port: the sections of a filing are exactly the case's passages."""

    def __init__(self, filings: Mapping[str, Filing]):
        self._filings = filings

    def parse(self, raw: bytes, metadata: Mapping[str, Any]) -> ParsedFiling:
        accession = metadata["accession"]
        sections = tuple(
            FilingSection(passage.label, passage.start, passage.start + len(passage.text))
            for passage in sorted(
                self._filings[accession].passages, key=lambda passage: passage.start
            )
        )
        return ParsedFiling(
            accession=accession,
            source=raw.decode("utf-8"),
            sections=sections,
            metadata=dict(metadata),
        )


class CaseOrderEmbedder:
    """Embeddings under which the similarity to any question falls with a passage's position."""

    dimensions = 2
    model = "case-order"

    def __init__(self, texts: list[str]):
        self._position = {text: position for position, text in enumerate(texts)}
        self._count = len(texts)

    async def embed_documents(self, texts):
        return [[1.0, self._position[text] / self._count] for text in texts]

    async def embed_queries(self, texts):
        return [[1.0, 0.0] for _ in texts]


class UnchangedOrderReranker:
    """A reranker that keeps the order of the search."""

    async def rerank(self, query, candidates):
        return list(candidates)


class CaseFacts:
    """The lookup port of ``FactsService``: the filter and the order of the facts table."""

    def __init__(self, data: ServiceData):
        self._rows = [
            {
                "cik": company.cik,
                "ticker": company.tickers[0],
                "val": fact.value,
                **fact.model_dump(exclude={"value"}),
            }
            for company in data.companies
            for fact in company.facts
        ]

    def __call__(self, cik, concept, *, unit, form, fiscal_year, fiscal_period, **_connection):
        wanted = {
            "cik": cik,
            "concept": concept,
            "unit": unit,
            "form": form,
            "fiscal_year": fiscal_year,
            "fiscal_period": fiscal_period,
        }
        # As in the facts table query, a filter given as None matches every row.
        rows = [
            dict(row)
            for row in self._rows
            if all(value is None or row[name] == value for name, value in wanted.items())
        ]
        return sorted(rows, key=lambda row: row["end_date"], reverse=True)
