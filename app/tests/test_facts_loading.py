"""Facts search loads a company's XBRL facts from SEC when the store holds none for it.

Contract (ON_DEMAND_CLI.md, "Requests"): the first search for a company answers from the
facts it just loaded, a later one answers from the store without asking SEC, and a company SEC
publishes no facts for answers ``no_match``. The request and the statuses do not change.

SEC is an ``httpx`` mock behind the real ``SecHttpClient``. The hermetic tests keep the facts in
memory; the last test runs the composed application against Postgres.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from functools import partial
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, text

from sec_rag.facts.loading import MissingFactsLoader
from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.index.facts_store import fact_rows
from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.company_directory import CompanyDirectory, CompanyDirectoryConfig
from sec_rag.pipeline.facts_refresh import load_published_company_facts
from sec_rag.pipeline.request_budget import RequestPriority
from sec_rag.pipeline.sec_http import SecHttpClient

CONFIG_DIRECTORY = Path(__file__).parents[1] / "config"
DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000320193"  # the CIK the company list gives "AAPL"
SUBMISSIONS_PATH = f"/submissions/CIK{CIK}.json"
COMPANYFACTS_PATH = f"/api/xbrl/companyfacts/CIK{CIK}.json"
REQUEST = {"company": "AAPL", "concept": "Revenues", "period": "FY2024"}


def companyfacts():
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"start": "2023-10-01", "end": "2024-09-28", "val": 391035000000,
         "accn": "0000320193-24-000123", "fy": 2024, "fp": "FY", "form": "10-K",
         "filed": "2024-11-01"}]}}}}}


class RecordingBudget:
    def __init__(self):
        self.priorities = []

    async def acquire(self, priority):
        self.priorities.append(priority)


class Sec:
    """The two SEC documents of one company; ``gate`` holds back the company facts."""

    def __init__(self, *, status=200, gate=None):
        self.status, self.gate = status, gate
        self.paths = []

    async def respond(self, request):
        self.paths.append(request.url.path)
        if self.status != 200:
            return httpx.Response(self.status, request=request)
        if request.url.path.startswith("/submissions/"):
            return httpx.Response(200, json={"tickers": ["AAPL"]}, request=request)
        if self.gate is not None:
            await self.gate.wait()
        return httpx.Response(200, json=companyfacts(), request=request)


class MemoryFacts:
    """A facts table in memory: stores what the loader extracts and filters as query_fact does."""

    def __init__(self):
        self.rows = []

    def store(self, cik, ticker, facts_dict, *, database_url):
        rows = fact_rows(cik, ticker, facts_dict)
        self.rows.extend(rows)
        return len(rows)

    def holds(self, cik, *, database_url, operation_timeout_seconds):
        return any(row["cik"] == cik for row in self.rows)

    def lookup(self, cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
               database_url, operation_timeout_seconds, exact_values):
        return [{**row, "val": str(row["val"])} for row in self.rows
                if (row["cik"], row["taxonomy"], row["concept"], row["form"])
                == (cik, taxonomy, concept, form)
                and fiscal_year in (None, row["fiscal_year"])
                and fiscal_period in (None, row["fiscal_period"])]


async def company_list():
    return {"0": {"cik_str": int(CIK), "ticker": "AAPL", "title": "Apple Inc."}}


@pytest.fixture
def budget():
    return RecordingBudget()


@pytest.fixture
def make_application(monkeypatch, budget):
    """An application whose facts search runs over memory facts and a mocked SEC."""
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql://fixture")
    clients = []

    def build(sec, store):
        config = FactsConfig.from_mapping({
            "database_url_environment": DATABASE_ENVIRONMENT, "taxonomy": "us-gaap",
            "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
        })
        client = SecHttpClient(
            budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=0,
            transport=httpx.MockTransport(sec.respond), user_agent="Research contact@example.com",
        )
        clients.append(client)
        loader = MissingFactsLoader(
            database_url=config.database_url,
            load=partial(load_published_company_facts, client, fact_loader=store.store),
            holds_facts=store.holds,
        )
        return Application(
            catalog=None, catalog_search=None, catalog_refresher=None, pipeline=None, worker=None,
            jobs=None, retrieval=None, embedder=None, index=None, reranker=None,
            facts=FactsService(config, lookup=store.lookup), facts_loader=loader,
            foreground_timeout_seconds=30, poll_interval_seconds=0.01,
            response_reserve_seconds=1,
            company_directory=CompanyDirectory(CompanyDirectoryConfig(
                max_matches=25, max_response_bytes=16384, ttl_seconds=86400,
                download_wait_seconds=20), company_list),
        )

    return build


async def search(application, request=REQUEST, *, timeout_seconds=30):
    return await application.execute(
        "facts search", dict(request),
        RequestContext("caller", "in_process", time.time() + timeout_seconds))


def values(response):
    return [fact["value"] for fact in response["body"]["facts"]]


async def test_a_company_never_loaded_is_answered_on_the_first_search_and_loaded_once(
        make_application, budget):
    sec, store = Sec(), MemoryFacts()
    application = make_application(sec, store)

    first = await search(application)
    second = await search(application)

    assert (first["status"], values(first)) == ("ok", ["391035000000"])
    assert second == first
    assert sec.paths == [SUBMISSIONS_PATH, COMPANYFACTS_PATH]
    assert budget.priorities == [RequestPriority.FOREGROUND] * 2  # a caller is waiting


async def test_an_element_the_company_does_not_report_is_no_match_without_another_load(
        make_application):
    sec, store = Sec(), MemoryFacts()
    application = make_application(sec, store)
    await search(application)

    response = await search(application, {**REQUEST, "concept": "OperatingIncomeLoss"})

    assert response["status"] == "no_match"
    assert len(sec.paths) == 2


async def test_a_company_sec_publishes_no_facts_for_is_no_match(make_application):
    sec, store = Sec(status=404), MemoryFacts()

    response = await search(make_application(sec, store))

    assert response["status"] == "no_match"
    assert response["error_class"] is None
    assert store.rows == []


async def test_a_failed_load_is_an_error_not_no_match_and_the_next_search_loads_again(
        make_application):
    sec, store = Sec(status=403), MemoryFacts()
    application = make_application(sec, store)

    failed = await search(application)
    sec.status = 200
    again = await search(application)

    assert failed["status"] == "internal_error"
    assert again["status"] == "ok"


async def test_an_unresolved_company_loads_nothing(make_application):
    sec, store = Sec(), MemoryFacts()

    response = await search(make_application(sec, store), {**REQUEST, "company": "Unknown Co"})

    assert response["status"] == "needs_user_choice"
    assert response["body"]["reason"] == "company_not_resolved"
    assert sec.paths == []


async def test_concurrent_searches_for_one_company_load_it_once(make_application):
    gate = asyncio.Event()
    sec, store = Sec(gate=gate), MemoryFacts()
    application = make_application(sec, store)

    searches = [asyncio.create_task(search(application)) for _ in range(3)]
    async with asyncio.timeout(10):
        while COMPANYFACTS_PATH not in sec.paths:
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)  # the other two have looked at the store and are waiting
    gate.set()
    responses = await asyncio.gather(*searches)

    assert [response["status"] for response in responses] == ["ok"] * 3
    assert sec.paths == [SUBMISSIONS_PATH, COMPANYFACTS_PATH]


async def test_a_search_that_times_out_leaves_the_load_running_for_the_next_one(make_application):
    gate = asyncio.Event()
    sec, store = Sec(gate=gate), MemoryFacts()
    application = make_application(sec, store)

    timed_out = await search(application, timeout_seconds=0.5)
    gate.set()
    again = await search(application)

    assert timed_out["status"] == "timeout"
    assert again["status"] == "ok"
    assert sec.paths == [SUBMISSIONS_PATH, COMPANYFACTS_PATH]


@pytest.mark.integration
def test_the_composed_application_loads_a_company_into_postgres_once(
        facts_database_url, monkeypatch, tmp_path):
    from sec_rag.config import get_settings
    from sec_rag.pipeline.runtime import create_application
    from sec_rag.pipeline.service_runtime import close_runtime_resources, run_service

    for name, value in {
        "DATABASE_URL": facts_database_url, "SEC_USER_AGENT": "Research contact@example.com",
        "OPENAI_API_KEY": "unused", "VOYAGE_API_KEY": "unused",
        "QDRANT_URL": "http://127.0.0.1:1",
    }.items():
        monkeypatch.setenv(name, value)
    shutil.copytree(CONFIG_DIRECTORY, tmp_path / "config")
    cik = f"9{uuid.uuid4().int % 10**9:09d}"  # synthetic, ten digits as a company is named
    sec = Sec()
    mock_transport = httpx.MockTransport(sec.respond)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **options: real_client(**{**options, "transport": mock_transport}))
    get_settings.cache_clear()

    async def search_twice():
        application = create_application(str(tmp_path / "config" / "on_demand.v1.json"))
        try:
            request = {**REQUEST, "company": cik}
            return await search(application, request), await search(application, request)
        finally:
            await close_runtime_resources(application._runtime_resources)

    try:
        first, second = run_service(search_twice())  # the event loop the services run on
    finally:
        get_settings.cache_clear()
        engine = create_engine(facts_database_url)
        try:
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM facts WHERE cik = :cik"), {"cik": cik})
        finally:
            engine.dispose()

    assert json.dumps(second) == json.dumps(first)
    assert (first["status"], values(first)) == ("ok", ["391035000000.0000"])
    assert [path.rsplit("/", 1)[1] for path in sec.paths] == [f"CIK{cik}.json"] * 2
