"""Facts search answers an element in the unit it is stored in.

Contract (ON_DEMAND_CLI.md, references/commands.md of the sec-rag skill): the caller names the
element in ``concept``; the service returns its stored facts whatever their unit (US dollars,
shares, US dollars per share, ...) and every fact reports its ``unit``. No configuration lists
which elements are reported in which unit.
"""
from __future__ import annotations

import pytest

from sec_rag.facts.query import FactsConfig, FactsService

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000320193"
ACCESSION = "0000320193-23-000106"


def stored(concept, unit, value, *, end_date="2023-09-30"):
    return {"concept": concept, "unit": unit, "end_date": end_date, "val": value,
            "accession": ACCESSION, "fiscal_year": 2023, "fiscal_period": "FY", "form": "10-K",
            "filed": "2023-11-03"}


@pytest.fixture
def search(monkeypatch):
    """Search FY2023 10-K facts of CIK in ``store``, an in-memory store filtered as query_fact
    filters (``unit`` None means every unit)."""
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql://unused")

    def run(store, concept):
        def lookup(cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
                   database_url, operation_timeout_seconds, exact_values):
            return [{**row, "cik": cik} for row in store
                    if row["concept"] == concept and unit in (None, row["unit"])
                    and row["form"] == form and fiscal_year in (None, row["fiscal_year"])
                    and fiscal_period in (None, row["fiscal_period"])]

        config = FactsConfig.from_mapping({
            "database_url_environment": DATABASE_ENVIRONMENT,
            "taxonomy": "us-gaap",
            "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
        })
        request = {"company": CIK, "period": "FY2023", "form": "10-K", "concept": concept}
        return FactsService(config, lookup=lookup).search(request, timeout_seconds=30)

    return run


def found(result):
    return [(fact["concept"], fact["unit"], fact["value"]) for fact in result["facts"]]


@pytest.mark.parametrize(("concept", "unit", "value"), [
    # share counts
    ("CommonStockSharesOutstanding", "shares", "15550061000"),
    ("StockRepurchasedDuringPeriodShares", "shares", "471419000"),
    ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", "15812547000"),
    # per-share values
    ("EarningsPerShareDiluted", "USD/shares", "6.13"),
    ("CommonStockDividendsPerShareDeclared", "USD/shares", "0.94"),
    # US dollars
    ("NetIncomeLoss", "USD", "96995000000"),
])
def test_an_element_is_answered_in_its_stored_unit(search, concept, unit, value):
    store = [stored(concept, unit, value), stored("Assets", "USD", "352583000000")]

    result = search(store, concept)

    assert (result["status"], found(result)) == ("ok", [(concept, unit, value)])


def test_an_element_stored_in_two_units_answers_both_with_their_units(search):
    store = [stored("StockIssuedDuringPeriodSharesNewIssues", "shares", "1000"),
             stored("StockIssuedDuringPeriodSharesNewIssues", "USD", "250000")]

    result = search(store, "StockIssuedDuringPeriodSharesNewIssues")

    assert sorted(found(result)) == [("StockIssuedDuringPeriodSharesNewIssues", "USD", "250000"),
                                     ("StockIssuedDuringPeriodSharesNewIssues", "shares", "1000")]


def test_an_element_without_stored_facts_is_no_match_in_every_unit(search):
    store = [stored("EarningsPerShareBasic", "USD/shares", "6.16")]

    assert search(store, "EarningsPerShareDiluted") == {"status": "no_match", "source": "xbrl",
                                                       "facts": []}
