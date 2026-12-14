"""Facts search resolves ``period`` ``latest`` to the newest period of the requested element.

Contract (ON_DEMAND_CLI.md, plugins/sec-rag/skills/sec-rag/references/commands.md): ``period``
may be ``latest`` (case does not matter), meaning "the most recent report". For a facts search
that is the newest report in which the company has a fact of the requested element: the newest
10-K for form 10-K, the newest quarterly report for 10-Q, and the newest of either without a
form. The response names the period it used; the facts equal those of the same period asked by
its fiscal label.
"""
from __future__ import annotations

import pytest

from sec_rag.facts.query import FactsConfig, FactsService

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000789019"  # a company whose fiscal year ends on 30 June
EXCLUDING_TAX = "RevenueFromContractWithCustomerExcludingAssessedTax"


def fact(end_date, val, accession, fiscal_year, fiscal_period, form, filed, concept="Revenues"):
    """One stored XBRL fact, shaped like a sec_rag.index.facts_store.query_fact row."""
    return {"concept": concept, "unit": "USD", "end_date": end_date, "val": val,
            "accession": accession, "fiscal_year": fiscal_year, "fiscal_period": fiscal_period,
            "form": form, "filed": filed}


ANNUAL = "0000950170-25-000100"
FIRST_QUARTER = "0000950170-25-000150"
SECOND_QUARTER = "0000950170-26-000010"
STORE = [
    # The FY2025 10-K: its own year and its prior-year comparative.
    fact("2025-06-30", "281724000000", ANNUAL, 2025, "FY", "10-K", "2025-07-30"),
    fact("2024-06-30", "245122000000", ANNUAL, 2025, "FY", "10-K", "2025-07-30"),
    # The Q1 FY2026 10-Q.
    fact("2025-09-30", "77673000000", FIRST_QUARTER, 2026, "Q1", "10-Q", "2025-10-29"),
    # The Q2 FY2026 10-Q, the newest report: its year to date and a prior-year comparative.
    fact("2025-12-31", "158946000000", SECOND_QUARTER, 2026, "Q2", "10-Q", "2026-01-28"),
    fact("2024-12-31", "135219000000", SECOND_QUARTER, 2026, "Q2", "10-Q", "2026-01-28"),
]

YEAR_FACT = ("281724000000", ANNUAL, 2025, "FY", "2025-06-30")
QUARTER_FACT = ("158946000000", SECOND_QUARTER, 2026, "Q2", "2025-12-31")
YEAR_PERIOD = {"fiscal_year": 2025, "fiscal_period": "FY", "end_date": "2025-06-30"}
QUARTER_PERIOD = {"fiscal_year": 2026, "fiscal_period": "Q2", "end_date": "2025-12-31"}
NO_MATCH = {"status": "no_match", "source": "xbrl", "facts": []}


def make_service(store):
    """A FactsService over an in-memory store that filters as query_fact does."""
    def lookup(cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
               database_url, operation_timeout_seconds, exact_values):
        assert (cik, taxonomy, exact_values) == (CIK, "us-gaap", True)
        rows = [{**row, "cik": cik} for row in store
                if row["concept"] == concept and unit in (None, row["unit"]) and row["form"] == form
                and fiscal_year in (None, row["fiscal_year"])
                and fiscal_period in (None, row["fiscal_period"])]
        return sorted(rows, key=lambda row: row["end_date"], reverse=True)

    config = FactsConfig.from_mapping({
        "database_url_environment": DATABASE_ENVIRONMENT,
        "taxonomy": "us-gaap",
        "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
    })
    return FactsService(config, lookup=lookup)


def search(period, form=None, store=STORE, concept="Revenues"):
    body = {"company": CIK, "concept": concept, "period": period}
    request = {**body, "form": form} if form else body
    return make_service(store).search(request, timeout_seconds=30)


def picked(result):
    return [(item["value"], item["accession"], item["fiscal_year"], item["fiscal_period"],
             item["end_date"]) for item in result["facts"]]


@pytest.fixture(autouse=True)
def database_url(monkeypatch):
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql+psycopg://unused")


@pytest.mark.parametrize("form, expected_fact, expected_period", [
    ("10-K", YEAR_FACT, YEAR_PERIOD),
    ("10-K/A", YEAR_FACT, YEAR_PERIOD),
    ("10-Q", QUARTER_FACT, QUARTER_PERIOD),
    (None, QUARTER_FACT, QUARTER_PERIOD),
])
def test_latest_answers_the_newest_report_of_the_form_and_names_its_period(
        form, expected_fact, expected_period):
    result = search("latest", form)

    assert result["status"] == "ok"
    assert picked(result) == [expected_fact]
    assert result["resolved_period"] == expected_period


@pytest.mark.parametrize("spelling", ["LATEST", "Latest"])
def test_latest_is_accepted_in_any_case(spelling):
    assert search(spelling, "10-Q") == search("latest", "10-Q")


@pytest.mark.parametrize("form, label", [("10-K", "FY2025"), ("10-Q", "Q2 FY2026")])
def test_latest_answers_the_same_facts_as_the_fiscal_label_of_that_period(form, label):
    assert search("latest", form)["facts"] == search(label, form)["facts"]


def test_latest_is_the_newest_period_in_which_the_requested_element_is_reported():
    # Net income is stored only in the annual report, so the newest period with it is FY2025
    # even though a newer quarterly report exists for revenue.
    income = fact("2025-06-30", "101832000000", ANNUAL, 2025, "FY", "10-K", "2025-07-30",
                  concept="NetIncomeLoss")

    result = search("latest", store=[*STORE, income], concept="NetIncomeLoss")

    assert picked(result) == [("101832000000", ANNUAL, 2025, "FY", "2025-06-30")]
    assert result["resolved_period"] == YEAR_PERIOD


def test_latest_without_a_fact_of_the_element_is_no_match():
    assert search("latest", concept="NetIncomeLoss") == NO_MATCH


def test_latest_without_a_fact_of_the_form_is_no_match():
    store = [row for row in STORE if row["form"] == "10-Q"]

    assert search("latest", "10-K", store=store) == NO_MATCH


def test_latest_revenue_is_the_newest_period_of_any_revenue_element():
    # The issuer reported "Revenues" until FY2018 and the contract-revenue element since.
    old = fact("2018-06-30", "110360000000", "0001564590-18-019062", 2018, "FY", "10-K",
               "2018-08-03")
    new = {**STORE[0], "concept": EXCLUDING_TAX}

    result = search("latest", "10-K", store=[old, new])

    assert picked(result) == [YEAR_FACT]
    assert [item["concept"] for item in result["facts"]] == [EXCLUDING_TAX]
    assert result["resolved_period"] == YEAR_PERIOD


def test_latest_prefers_the_requested_element_when_several_cover_the_newest_period():
    other = {**STORE[0], "concept": EXCLUDING_TAX, "val": "281000000000"}

    result = search("latest", "10-K", store=[other, *STORE])

    assert [item["concept"] for item in result["facts"]] == ["Revenues"]
    assert picked(result) == [YEAR_FACT]


def test_latest_ignores_a_stored_fact_without_a_value():
    empty = fact("2026-03-31", None, "0000950170-26-000050", 2026, "Q3", "10-Q", "2026-04-29")

    result = search("latest", "10-Q", store=[*STORE, empty])

    assert picked(result) == [QUARTER_FACT]


def test_latest_returns_the_amendment_of_the_newest_report():
    amendment = {**STORE[0], "val": "281800000000", "accession": "0000950170-25-000200",
                 "form": "10-K/A", "filed": "2025-09-15"}

    result = search("latest", "10-K", store=[*STORE, amendment])

    assert picked(result) == [("281800000000", "0000950170-25-000200", 2025, "FY", "2025-06-30")]
    assert result["resolved_period"] == YEAR_PERIOD
