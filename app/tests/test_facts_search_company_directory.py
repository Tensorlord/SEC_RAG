"""Facts search resolves a ticker through the SEC company directory that companies search reads.

Contract (ON_DEMAND_CLI.md, "Requests" and "Company lookup"): a ``company`` of two or more
characters without a hyphen that is a ticker ``companies search`` lists resolves in ``facts
search`` to the CIK of its entry, for the facts loader too. A ticker is an identifier, compared
whole and without regard to case, never found inside a longer text. A one-letter or hyphenated
ticker, a ticker the directory does not list, and any company while the directory is unavailable
are answered by the built-in table alone, and what it does not know answers ``needs_user_choice``
with reason ``company_not_resolved``. A CIK is used as given. Everything is in memory: the
directory's download is a fake, and the facts lookup and the loader record the CIK they are
given.
"""
from __future__ import annotations

import time

import pytest

from sec_rag.facts.loading import MissingFactsLoader
from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.company_directory import CompanyDirectory, CompanyDirectoryConfig

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
COCA_COLA_CIK = "0000021344"
APPLE_CIK = "0000320193"  # the built-in table's own entry


def listed(cik, ticker, title):
    return {"cik_str": cik, "ticker": ticker, "title": title}


# The parsed company file: an object whose members are named "0", "1", ... as the SEC's are.
DIRECTORY_FILE = {str(number): member for number, member in enumerate([
    listed(21344, "KO", "COCA COLA CO"),
    listed(1067983, "BRK-B", "BERKSHIRE HATHAWAY INC"),
    listed(1067983, "BRK-A", "BERKSHIRE HATHAWAY INC"),
    listed(1371638, "G", "GENPACT LTD"),
    listed(1034563, "MSFTX", "EXAMPLE FUND"),
])}


class Download:
    def __init__(self, file=DIRECTORY_FILE, error=None):
        self.file, self.error, self.calls = file, error, 0

    async def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.file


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


@pytest.fixture
def lookups():
    return Lookups()


@pytest.fixture
def build(monkeypatch, lookups):
    """An application whose facts search reads ``lookups`` and whose directory reads ``download``."""
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql://unused")

    def make(download, *, with_directory=True, facts_loader=None):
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
            facts=FactsService(config, lookup=lookups), facts_loader=facts_loader,
            foreground_timeout_seconds=30,
            poll_interval_seconds=0.01, response_reserve_seconds=1,
            **({"company_directory": directory} if with_directory else {}))

    return make


async def facts_search(application, company):
    request = {"company": company, "period": "FY2023", "concept": "NetIncomeLoss"}
    response = await application.execute(
        "facts search", request, RequestContext("caller", "in_process", time.time() + 30))
    return response["status"], response["body"]


async def test_a_ticker_only_the_directory_lists_resolves_to_its_cik(build, lookups):
    status, body = await facts_search(build(Download()), "KO")

    assert (status, body["facts"][0]["concept"]) == ("ok", "NetIncomeLoss")
    assert set(lookups.ciks) == {COCA_COLA_CIK}


async def test_the_facts_loader_is_given_the_cik_of_a_directory_ticker(build):
    loaded = []

    async def load(cik, *, database_url):
        loaded.append(cik)

    loader = MissingFactsLoader(
        database_url=lambda: "postgresql://unused", load=load,
        holds_facts=lambda cik, **_connection: False)

    await facts_search(build(Download(), facts_loader=loader), "KO")

    assert loaded == [COCA_COLA_CIK]


@pytest.mark.parametrize("ticker", ["ko", "Ko", " KO "])
async def test_a_ticker_is_compared_whole_without_regard_to_case_or_padding(build, lookups, ticker):
    status, _ = await facts_search(build(Download()), ticker)

    assert status == "ok"
    assert set(lookups.ciks) == {COCA_COLA_CIK}


@pytest.mark.parametrize("ticker", ["msftx", "MSFTX"])
async def test_a_longer_ticker_resolves_to_the_cik_of_its_own_entry(build, lookups, ticker):
    status, _ = await facts_search(build(Download()), ticker)

    assert status == "ok"
    assert set(lookups.ciks) == {"0001034563"}


@pytest.mark.parametrize("ticker", ["G", "g", "BRK-B", "brk-a"])
async def test_a_one_letter_or_hyphenated_directory_ticker_is_not_resolved(build, lookups, ticker):
    download = Download()

    status, body = await facts_search(build(download), ticker)

    assert (status, body["reason"]) == ("needs_user_choice", "company_not_resolved")
    assert lookups.ciks == []
    assert download.calls == 0


async def test_a_ticker_the_directory_does_not_list_is_not_resolved(build, lookups):
    status, body = await facts_search(build(Download()), "ZZZZ")

    assert (status, body) == ("needs_user_choice", {"reason": "company_not_resolved",
                                                    "source": "xbrl"})
    assert lookups.ciks == []


@pytest.mark.parametrize("text", [
    "k",  # a part of the ticker KO
    "kox",  # the ticker KO is a part of it
    "the ko report",  # the ticker is a word of a longer text
    "ko revenue",
    "coca cola",  # the name is not a ticker
])
async def test_text_that_merely_contains_or_is_part_of_a_ticker_is_not_resolved(build, lookups, text):
    status, body = await facts_search(build(Download()), text)

    assert (status, body["reason"]) == ("needs_user_choice", "company_not_resolved")
    assert lookups.ciks == []


async def test_the_loaded_directory_is_not_downloaded_again_by_later_searches(build):
    download = Download()
    application = build(download)

    for company in ("KO", "ko", "ZZZZ"):
        await facts_search(application, company)

    assert download.calls == 1


async def test_a_cik_is_used_as_given_without_reading_the_directory(build, lookups):
    download = Download()

    status, _ = await facts_search(build(download), "21344")

    assert status == "ok"
    assert set(lookups.ciks) == {COCA_COLA_CIK}
    assert download.calls == 0


async def test_a_name_and_a_ticker_of_the_built_in_table_still_resolve(build, lookups):
    application = build(Download())

    names = [await facts_search(application, company) for company in ("Apple", "AAPL")]

    assert [status for status, _ in names] == ["ok", "ok"]
    assert set(lookups.ciks) == {APPLE_CIK}


async def test_an_unavailable_directory_leaves_the_built_in_table_alone(build, lookups):
    application = build(Download(error=RuntimeError("download failed")))

    unlisted = await facts_search(application, "KO")
    built_in = await facts_search(application, "AAPL")

    assert (unlisted[0], unlisted[1]["reason"]) == ("needs_user_choice", "company_not_resolved")
    assert built_in[0] == "ok"
    assert set(lookups.ciks) == {APPLE_CIK}


async def test_an_application_without_a_directory_resolves_as_before(build, lookups):
    application = build(Download(), with_directory=False)

    unlisted = await facts_search(application, "KO")
    built_in = await facts_search(application, "AAPL")

    assert (unlisted[0], unlisted[1]["reason"]) == ("needs_user_choice", "company_not_resolved")
    assert built_in[0] == "ok"
