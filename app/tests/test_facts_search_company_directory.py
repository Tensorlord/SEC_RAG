"""Facts search resolves a company by full equality with the SEC list companies search reads.

Contract (ON_DEMAND_CLI.md, "Requests"): a ``company`` of one to ten digits is a CIK and is used
as it is. Any other value is trimmed and compared whole, without regard to case, with every ticker
and every full name of the list: one CIK resolves, none answers ``company_not_resolved``, several
answer ``ambiguous_company`` with the candidates. Without a list such a value answers
``service_unavailable``; a CIK keeps working. The facts lookup and the loader are given the CIK.

The CIKs of the named companies are those the SEC company list gives them. Everything is in
memory: the directory's download is a fake, and the facts lookup and the loader record the CIK
they are given.
"""
from __future__ import annotations

import io
import json
import time

import pytest

from sec_rag.facts.loading import MissingFactsLoader
from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.company_directory import CompanyDirectory, CompanyDirectoryConfig
from sec_rag.pipeline.transports import cli_main

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
GENERAL_ELECTRIC = "0000040545"
UNAVAILABLE_MESSAGE = "The company directory is temporarily unavailable; retry in a few seconds."


def listed(cik, ticker, title):
    return {"cik_str": cik, "ticker": ticker, "title": title}


# The parsed company file: an object whose members are named "0", "1", ... as the SEC's are.
# Intel and Meta are listed because a part of "Intellicheck" and "Metallus" names them.
DIRECTORY_FILE = {str(number): member for number, member in enumerate([
    listed(40545, "GE", "GENERAL ELECTRIC CO"),
    listed(1744489, "DIS", "Walt Disney Co"),
    listed(37996, "F", "FORD MOTOR CO"),
    listed(1403161, "V", "VISA INC."),
    listed(1067983, "BRK-B", "BERKSHIRE HATHAWAY INC"),
    listed(1067983, "BRK-A", "BERKSHIRE HATHAWAY INC"),
    listed(25475, "CRD-A", "CRAWFORD & CO"),
    listed(25475, "CRD-B", "CRAWFORD & CO"),
    listed(320193, "AAPL", "Apple Inc."),
    listed(1040896, "IDN", "Intellicheck, Inc."),
    listed(1598428, "MTUS", "Metallus Inc."),
    listed(50863, "INTC", "INTEL CORP"),
    listed(1326801, "META", "Meta Platforms, Inc."),
    # Two registrants under one name.
    listed(2000002, "TWNB", "Twin Holdings Inc."),
    listed(2000001, "TWNA", "TWIN HOLDINGS INC."),
])}


class Download:
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    async def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return DIRECTORY_FILE


class Lookups:
    """The facts lookup port: records the CIK of every call and holds one annual fact of each."""

    def __init__(self):
        self.ciks = []

    def __call__(self, cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
                 database_url, operation_timeout_seconds, exact_values):
        self.ciks.append(cik)
        if form != "10-K":
            return []
        return [{"cik": cik, "concept": concept, "unit": "USD", "end_date": "2023-12-31",
                 "val": "100", "accession": "0000000000-24-000001", "fiscal_year": 2023,
                 "fiscal_period": "FY", "form": "10-K", "filed": "2024-02-01"}]


class Loaded:
    """A loader over an empty store: records the CIK of every load."""

    def __init__(self):
        self.ciks = []
        self.loader = MissingFactsLoader(
            database_url=lambda: "postgresql://unused", load=self._load,
            holds_facts=lambda cik, **_connection: False)

    async def _load(self, cik, *, database_url):
        self.ciks.append(cik)


@pytest.fixture
def lookups():
    return Lookups()


@pytest.fixture
def loaded():
    return Loaded()


@pytest.fixture
def build(monkeypatch, lookups, loaded):
    """An application whose facts search reads ``lookups`` and whose directory reads ``download``."""
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql://unused")

    def make(download, *, with_directory=True):
        config = FactsConfig.from_mapping({
            "database_url_environment": DATABASE_ENVIRONMENT, "taxonomy": "us-gaap",
            "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
        })
        directory = CompanyDirectory(CompanyDirectoryConfig(
            max_matches=25, max_response_bytes=16384, ttl_seconds=86400,
            download_wait_seconds=20), download)
        return Application(
            catalog=None, catalog_search=None, catalog_refresher=None, pipeline=None, worker=None,
            jobs=None, retrieval=None, embedder=None, index=None, reranker=None,
            facts=FactsService(config, lookup=lookups), facts_loader=loaded.loader,
            foreground_timeout_seconds=30,
            poll_interval_seconds=0.01, response_reserve_seconds=1,
            **({"company_directory": directory} if with_directory else {}))

    return make


def request_for(company):
    return {"company": company, "period": "FY2023", "concept": "NetIncomeLoss"}


async def facts_search(application, company):
    response = await application.execute(
        "facts search", request_for(company),
        RequestContext("caller", "in_process", time.time() + 30))
    return response["status"], response["body"]


@pytest.mark.parametrize(("company", "cik"), [
    ("GE", GENERAL_ELECTRIC),
    ("General Electric Co", GENERAL_ELECTRIC),
    ("DIS", "0001744489"),
    ("Walt Disney Co", "0001744489"),
    ("F", "0000037996"),
    ("V", "0001403161"),
    ("BRK-B", "0001067983"),
    ("Crawford & Co", "0000025475"),
])
async def test_a_whole_ticker_or_full_name_answers_from_that_registrant(
        build, lookups, loaded, company, cik):
    status, body = await facts_search(build(Download()), company)

    assert (status, body["facts"][0]["cik"]) == ("ok", cik)
    assert set(lookups.ciks) == {cik}
    assert loaded.ciks == [cik]


@pytest.mark.parametrize("company", [
    "General Electric", "Disney", "Apple", "Intellicheck", "Metallus", "BRK.B",
    "G",  # a part of the ticker GE
    "GE revenue",  # a ticker inside a longer text
    "Walt Disney Co (DIS)",
])
async def test_any_other_value_is_not_resolved_and_reads_no_facts(build, lookups, loaded, company):
    status, body = await facts_search(build(Download()), company)

    assert (status, body) == ("needs_user_choice", {"reason": "company_not_resolved",
                                                    "source": "xbrl"})
    assert lookups.ciks == [] and loaded.ciks == []


@pytest.mark.parametrize("company", ["ge", " Ge ", "  general electric co  ", "GENERAL ELECTRIC CO"])
async def test_the_value_is_trimmed_and_compared_without_regard_to_case(build, lookups, company):
    status, _ = await facts_search(build(Download()), company)

    assert status == "ok"
    assert set(lookups.ciks) == {GENERAL_ELECTRIC}


async def test_several_registrants_that_list_the_value_are_offered_as_candidates(
        build, lookups, loaded):
    status, body = await facts_search(build(Download()), "Twin Holdings Inc.")

    assert (status, body["reason"]) == ("needs_user_choice", "ambiguous_company")
    assert body["candidates"] == [
        {"cik": "0002000001", "name": "TWIN HOLDINGS INC.", "tickers": ["TWNA"]},
        {"cik": "0002000002", "name": "Twin Holdings Inc.", "tickers": ["TWNB"]}]
    assert lookups.ciks == [] and loaded.ciks == []


@pytest.mark.parametrize(("company", "cik"), [
    ("40545", GENERAL_ELECTRIC),
    (GENERAL_ELECTRIC, GENERAL_ELECTRIC),
    ("999", "0000000999"),  # no list is asked whether the CIK exists
])
async def test_a_cik_is_used_without_reading_the_list(build, lookups, loaded, company, cik):
    download = Download(error=RuntimeError("download failed"))

    status, _ = await facts_search(build(download), company)

    assert status == "ok"
    assert set(lookups.ciks) == {cik}
    assert loaded.ciks == [cik]
    assert download.calls == 0


@pytest.mark.parametrize("company", ["GE", "General Electric Co", "Disney"])
async def test_without_a_list_a_value_that_is_no_cik_is_service_unavailable(
        build, lookups, loaded, company):
    application = build(Download(error=RuntimeError("download failed")))

    response = await application.execute(
        "facts search", request_for(company),
        RequestContext("caller", "in_process", time.time() + 30))

    assert response == {"version": 1, "status": "service_unavailable",
                        "body": {"message": UNAVAILABLE_MESSAGE},
                        "error_class": "service_unavailable"}
    assert lookups.ciks == [] and loaded.ciks == []


def test_the_command_line_exits_7_without_a_list(build):
    application = build(Download(error=RuntimeError("download failed")))
    output = io.StringIO()

    code = cli_main(["facts", "search", "--output", "json", "--request-json", "-"],
                    stdin=io.StringIO(json.dumps(request_for("GE"))), stdout=output,
                    application_factory=lambda: application)

    assert (code, json.loads(output.getvalue())["status"]) == (7, "service_unavailable")


async def test_an_application_without_a_directory_takes_a_cik_only(build, lookups):
    application = build(Download(), with_directory=False)

    by_ticker = await facts_search(application, "GE")
    by_cik = await facts_search(application, "40545")

    assert by_ticker[0] == "configuration_error"
    assert by_cik[0] == "ok"
    assert set(lookups.ciks) == {GENERAL_ELECTRIC}


async def test_the_loaded_list_is_not_downloaded_again_by_later_searches(build):
    download = Download()
    application = build(download)

    for company in ("GE", "ge", "Disney"):
        await facts_search(application, company)

    assert download.calls == 1
