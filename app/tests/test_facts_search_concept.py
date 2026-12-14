"""Facts search looks up the XBRL element the caller names in ``concept``.

Contract (ON_DEMAND_CLI.md, references/commands.md of the sec-rag skill): ``concept`` is an
element name such as ``NetIncomeLoss``; the service reads no question text. An element the
company does not report for the period answers ``no_match``. For total revenue the service also
tries the other revenue elements, so any of them finds the one the issuer uses; each returned fact
names the element it came from.
"""
from __future__ import annotations

import pytest

from sec_rag.facts.query import FactsConfig, FactsService

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000320193"
ACCESSION = "0000320193-23-000106"
EXCLUDING_TAX = "RevenueFromContractWithCustomerExcludingAssessedTax"
REVENUE_ELEMENTS = ["Revenues", EXCLUDING_TAX,
                    "RevenueFromContractWithCustomerIncludingAssessedTax",
                    "SalesRevenueNet", "SalesRevenueGoodsNet"]


def stored(concept, value):
    return {"concept": concept, "unit": "USD", "end_date": "2023-09-30", "val": value,
            "accession": ACCESSION, "fiscal_year": 2023, "fiscal_period": "FY", "form": "10-K",
            "filed": "2023-11-03"}


@pytest.fixture
def service(monkeypatch):
    """A FactsService over an in-memory store; ``looked_up`` lists the concepts it queried."""
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql://unused")
    store: list[dict] = []
    looked_up: list[str] = []

    def lookup(cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
               database_url, operation_timeout_seconds, exact_values):
        if form == "10-K":
            looked_up.append(concept)
        return [{**row, "cik": cik} for row in store
                if row["concept"] == concept and unit in (None, row["unit"]) and row["form"] == form
                and fiscal_year in (None, row["fiscal_year"])
                and fiscal_period in (None, row["fiscal_period"])]

    config = FactsConfig.from_mapping({
        "database_url_environment": DATABASE_ENVIRONMENT,
        "taxonomy": "us-gaap",
        "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
    })
    facts = FactsService(config, lookup=lookup)

    def search(concept):
        request = {"company": CIK, "period": "FY2023", "form": "10-K", "concept": concept}
        return facts.search(request, timeout_seconds=30)

    return search, store, looked_up


def found(result):
    return [(fact["concept"], fact["value"]) for fact in result["facts"]]


@pytest.mark.parametrize("concept", ["NetIncomeLoss", "PaymentsToAcquirePropertyPlantAndEquipment",
                                     "LongTermDebtNoncurrent"])
def test_the_named_element_is_returned_exactly_as_stored(service, concept):
    search, store, looked_up = service
    store += [stored(concept, "1577000000"), stored("Assets", "999")]

    result = search(concept)

    assert (result["status"], found(result)) == ("ok", [(concept, "1577000000")])
    assert looked_up == [concept]


def test_an_element_the_company_does_not_report_is_no_match(service):
    search, store, _ = service
    store.append(stored("NetIncomeLoss", "96995000000"))

    assert search("OperatingIncomeLoss") == {"status": "no_match", "source": "xbrl", "facts": []}


@pytest.mark.parametrize("requested", REVENUE_ELEMENTS)
def test_any_revenue_element_finds_the_one_the_issuer_reports(service, requested):
    search, store, looked_up = service
    store.append(stored(EXCLUDING_TAX, "383285000000"))

    result = search(requested)

    assert found(result) == [(EXCLUDING_TAX, "383285000000")]
    assert looked_up[0] == requested


def test_the_requested_revenue_element_wins_when_the_issuer_reports_two(service):
    search, store, looked_up = service
    store += [stored("Revenues", "1"), stored(EXCLUDING_TAX, "2")]

    assert found(search(EXCLUDING_TAX)) == [(EXCLUDING_TAX, "2")]
    assert found(search("Revenues")) == [("Revenues", "1")]
