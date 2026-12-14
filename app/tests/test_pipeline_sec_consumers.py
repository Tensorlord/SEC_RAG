"""Every pipeline SEC consumer must route attempts through SecHttpClient."""

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from sec_rag.catalog import CatalogConfig
from sec_rag.pipeline.catalog_refresh import CatalogRefresher, _fiscal_labels
from sec_rag.pipeline.facts_refresh import TrackedCompany, refresh_facts_from_sec
from sec_rag.pipeline.facts_refresh_service import run_load
from sec_rag.pipeline.request_budget import RequestPriority
from sec_rag.pipeline.sec_http import PipelineDocumentFetcher, PrimaryDocumentFetcher, SecHttpClient
from sec_rag.pipeline.state_stores import MemoryCatalogStore

ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


class RecordingBudget:
    def __init__(self):
        self.priorities = []

    async def acquire(self, priority):
        self.priorities.append(priority)


@pytest.mark.parametrize("consumer", ("catalog", "fetcher", "facts", "named facts"))
@pytest.mark.asyncio
async def test_catalog_fetcher_and_facts_requests_all_use_shared_budget(consumer):
    budget = RecordingBudget()
    paths = []
    recent = {
        "accessionNumber": ["0000000001-25-000001", "0000000001-25-000002", "0000000001-25-000003"],
        "form": ["10-Q", "10-K", "10-Q"],
        "reportDate": ["2025-03-31", "2025-01-31", "2025-03-31"],
        "filingDate": ["2025-04-20", "2025-03-01", "2025-04-21"],
        "primaryDocument": ["report.htm", "annual.htm", "old.htm"],
    }
    facts = {"facts": {"dei": {"DocumentFiscalYearFocus": {"units": {"pure": [
        {"accn": "0000000001-25-000001", "fy": 2025, "fp": "Q1", "form": "10-Q"},
        {"accn": "0000000001-25-000001", "fy": 2025, "fp": "Q1", "form": "10-Q"},
        {"accn": "0000000001-25-000002", "fy": 2024, "fp": "FY", "form": "10-K"},
        {"accn": "0000000001-25-000002", "fy": 2025, "fp": "FY", "form": "10-K"},
        {"accn": "0000000001-25-000003", "fy": 2021, "fp": "Q1", "form": "10-Q"},
    ]}}}}}
    async def respond(request):
        paths.append(request.url.path)
        if request.url.path == "/files/company_tickers.json":
            body = {"0": {"cik_str": 1, "ticker": "ONE", "title": "One Company"}}
        elif request.url.path == "/submissions/CIK0000000001.json":
            body = {"cik": 1, "name": "One Company", "tickers": ["ONE"],
                    "filings": {"recent": recent, "files": []}}
        elif request.url.path == "/api/xbrl/companyfacts/CIK0000000001.json":
            body = facts
        else:
            return httpx.Response(200, text="primary filing", request=request)
        return httpx.Response(200, json=body, request=request)

    client = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=1,
        transport=httpx.MockTransport(respond), user_agent="Research contact@example.com",
    )
    try:
        if consumer == "catalog":
            config = CatalogConfig(
                freshness_seconds=60,
                ticker_url="https://www.sec.gov/files/company_tickers.json",
                submissions_url="https://data.sec.gov/submissions/CIK{cik}.json",
                history_url="https://data.sec.gov/submissions/{name}",
                companyfacts_url="https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                primary_document_url="https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}",
                http_timeout_seconds=2,
            )
            store = MemoryCatalogStore()
            result = await CatalogRefresher(config, client, store, clock=lambda: 1.0).refresh("ONE")
            assert result["status"] == "ok"
            saved = {row["accession"]: row for row in await store.filings("0000000001")}
            assert len(saved) == 3
            assert (saved["0000000001-25-000001"]["fiscal_year"],
                    saved["0000000001-25-000001"]["fiscal_period"]) == (2025, "Q1")
            assert saved["0000000001-25-000002"]["fiscal_year"] is None
            assert saved["0000000001-25-000003"]["fiscal_period"] is None
        elif consumer == "fetcher":
            fetcher = PipelineDocumentFetcher(
                PrimaryDocumentFetcher(client, ARCHIVE_URL_TEMPLATE)
            )
            body, metadata = await fetcher.fetch(
                {"accession": "0000000001-25-000001", "cik": "1", "primary_document": "report.htm"},
                budget,
            )
            assert body == b"primary filing"
            assert metadata["accession"] == "0000000001-25-000001"
        elif consumer == "named facts":
            loaded = await run_load(
                client, ["0000000001"], database_url="postgresql://fixture",
                fact_loader=lambda *args, **kwargs: 1,
            )
            assert loaded == {"0000000001": 1}
            assert paths == [
                "/submissions/CIK0000000001.json",
                "/api/xbrl/companyfacts/CIK0000000001.json",
            ]
        else:
            await refresh_facts_from_sec(
                client,
                companies=[TrackedCompany("0000000001", "ONE", "2025-01-01")],
                database_url="postgresql://fixture",
                fact_loader=lambda *args, **kwargs: 1,
            )
    finally:
        await client.aclose()

    assert paths
    assert len(paths) == len(budget.priorities)
    assert all(priority is RequestPriority.BACKGROUND for priority in budget.priorities)


@pytest.mark.asyncio
async def test_primary_document_fetcher_reads_a_job_payload_naming_the_document_field():
    requested = []

    async def respond(request):
        requested.append(str(request.url))
        return httpx.Response(200, text="filing body", request=request)

    budget = RecordingBudget()
    client = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=0,
        transport=httpx.MockTransport(respond), user_agent="Research contact@example.com",
    )
    try:
        fetcher = PipelineDocumentFetcher(
            PrimaryDocumentFetcher(client, ARCHIVE_URL_TEMPLATE)
        )
        body, metadata = await fetcher.fetch({
            "accession": "0000000001-25-000001", "cik": "0000000001",
            "document": "report.htm",
        }, budget)
    finally:
        await client.aclose()

    assert body == b"filing body"
    assert metadata["accession"] == "0000000001-25-000001"
    assert requested == [
        "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/report.htm"
    ]


@pytest.mark.asyncio
async def test_fetched_document_url_is_the_url_the_catalog_recorded_for_the_filing():
    # One catalog key sets the archive location; the host is changed so that a second,
    # separate setting in the fetcher would show up as a different URL.
    template = "https://archive.sec.gov/Archives/{cik}/{accession}/{document}"
    config = replace(
        CatalogConfig.load(Path(__file__).parents[1] / "config" / "on_demand.v1.json"),
        primary_document_url=template,
    )
    requested = []

    async def respond(request):
        if request.url.path == "/submissions/CIK0000000001.json":
            return httpx.Response(200, json={"cik": 1, "name": "One Company", "tickers": ["ONE"],
                "filings": {"recent": {
                    "accessionNumber": ["0000000001-25-000001"], "form": ["10-K"],
                    "reportDate": ["2024-12-31"], "filingDate": ["2025-03-01"],
                    "primaryDocument": ["annual-report.htm"],
                }, "files": []}}, request=request)
        if request.url.path == "/api/xbrl/companyfacts/CIK0000000001.json":
            return httpx.Response(404, request=request)
        requested.append(str(request.url))
        return httpx.Response(200, text="filing body", request=request)

    client = SecHttpClient(
        RecordingBudget(), timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=1,
        transport=httpx.MockTransport(respond), user_agent="Research contact@example.com",
    )
    store = MemoryCatalogStore()
    try:
        await CatalogRefresher(config, client, store).refresh("0000000001")
        filing = (await store.filings("0000000001"))[0]
        await PrimaryDocumentFetcher(client, config.primary_document_url).fetch(
            filing, priority=RequestPriority.BACKGROUND)
    finally:
        await client.aclose()

    assert filing["primary_document_url"] == (
        "https://archive.sec.gov/Archives/1/000000000125000001/annual-report.htm")
    assert requested == [filing["primary_document_url"]]


@pytest.mark.asyncio
async def test_catalog_refresh_keeps_labels_unset_when_companyfacts_is_missing():
    budget = RecordingBudget()
    recent = {
        "accessionNumber": ["0000000001-25-000001"], "form": ["10-K"],
        "reportDate": ["2024-12-31"], "filingDate": ["2025-03-01"],
        "primaryDocument": ["annual.htm"],
    }

    async def respond(request):
        if request.url.path == "/submissions/CIK0000000001.json":
            return httpx.Response(200, json={"cik": 1, "name": "One Company", "tickers": ["ONE"],
                "filings": {"recent": recent, "files": []}}, request=request)
        if request.url.path == "/api/xbrl/companyfacts/CIK0000000001.json":
            return httpx.Response(404, request=request)
        raise AssertionError(f"Unexpected SEC request: {request.url}")

    config = CatalogConfig.load(Path(__file__).parents[1] / "config" / "on_demand.v1.json")
    client = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=1,
        transport=httpx.MockTransport(respond), user_agent="Research contact@example.com",
    )
    store = MemoryCatalogStore()
    try:
        await CatalogRefresher(config, client, store).refresh("0000000001")
        row = (await store.filings("0000000001"))[0]
    finally:
        await client.aclose()

    assert row["fiscal_year"] is None
    assert row["fiscal_period"] is None
    assert budget.priorities == [RequestPriority.BACKGROUND, RequestPriority.BACKGROUND]


def test_companyfacts_labels_require_one_valid_accession_label():
    payload = {"facts": {"dei": {"DocumentFiscalYearFocus": {"units": {"pure": [
        {"accn": "0000000001-25-000001", "fy": 2025, "fp": "FY", "form": "10-K"},
        {"accn": "0000000001-25-000001", "fy": 2025, "fp": "FY", "form": "10-K"},
        {"accn": "0000000001-25-000002", "fy": 2025, "fp": "Q1", "form": "10-Q"},
        {"accn": "0000000001-25-000002", "fy": 2025, "fp": "Q2", "form": "10-Q"},
        {"accn": "0000000001-25-000003", "fy": 2025, "fp": "Q4", "form": "10-Q"},
        {"accn": "0000000001-25-000004", "fy": True, "fp": "FY", "form": "10-K"},
    ]}}}}}

    assert _fiscal_labels(payload) == {
        "0000000001-25-000001": (2025, "FY", "10-K"),
    }
