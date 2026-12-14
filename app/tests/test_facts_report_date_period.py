"""Facts search resolves an ISO report date to the fiscal period of the report ending on it.

Contract (ON_DEMAND_CLI.md, plugins/sec-rag/skills/sec-rag/references/commands.md): ``period``
may be an ISO report date, meaning "the report whose period ends on that date". A fiscal
label (``Q2 FY2026``) and the report date of the same report must answer the same facts.
"""
from __future__ import annotations

import pytest

from sec_rag.facts.query import FactsConfig, FactsService

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000789019"  # a company whose fiscal year ends on 30 June

# One row per stored XBRL fact, shaped like sec_rag.index.facts_store.query_fact rows.
# Q2 FY2026 ends 2025-12-31; the Q2 FY2027 report repeats that date as a restated comparative.
STORE = [
    # The Q2 FY2026 10-Q: its own quarter and its prior-year comparative.
    {"concept": "Revenues", "unit": "USD", "end_date": "2025-12-31", "val": "81273000000",
     "accession": "0000950170-26-000010", "fiscal_year": 2026, "fiscal_period": "Q2",
     "form": "10-Q", "filed": "2026-01-28"},
    {"concept": "Revenues", "unit": "USD", "end_date": "2024-12-31", "val": "69632000000",
     "accession": "0000950170-26-000010", "fiscal_year": 2026, "fiscal_period": "Q2",
     "form": "10-Q", "filed": "2026-01-28"},
    # The Q2 FY2027 10-Q with a restated comparative for 2025-12-31.
    {"concept": "Revenues", "unit": "USD", "end_date": "2026-12-31", "val": "90000000000",
     "accession": "0000950170-27-000011", "fiscal_year": 2027, "fiscal_period": "Q2",
     "form": "10-Q", "filed": "2027-01-27"},
    {"concept": "Revenues", "unit": "USD", "end_date": "2025-12-31", "val": "81000000000",
     "accession": "0000950170-27-000011", "fiscal_year": 2027, "fiscal_period": "Q2",
     "form": "10-Q", "filed": "2027-01-27"},
    # The FY2025 10-K and the FY2026 10-K comparative for the same year end.
    {"concept": "Revenues", "unit": "USD", "end_date": "2025-06-30", "val": "281724000000",
     "accession": "0000950170-25-000100", "fiscal_year": 2025, "fiscal_period": "FY",
     "form": "10-K", "filed": "2025-07-30"},
    {"concept": "Revenues", "unit": "USD", "end_date": "2025-06-30", "val": "281700000000",
     "accession": "0000950170-26-000100", "fiscal_year": 2026, "fiscal_period": "FY",
     "form": "10-K", "filed": "2026-07-29"},
]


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


def request(period, form=None):
    body = {"company": CIK, "concept": "Revenues", "period": period}
    return {**body, "form": form} if form else body


def search(period, form=None, store=STORE):
    return make_service(store).search(request(period, form), timeout_seconds=30)


def picked(result):
    return [(fact["value"], fact["accession"], fact["fiscal_year"], fact["fiscal_period"],
             fact["end_date"]) for fact in result["facts"]]


@pytest.fixture(autouse=True)
def database_url(monkeypatch):
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql+psycopg://unused")


QUARTER_FACT = ("81273000000", "0000950170-26-000010", 2026, "Q2", "2025-12-31")
YEAR_FACT = ("281724000000", "0000950170-25-000100", 2025, "FY", "2025-06-30")


@pytest.mark.parametrize("form", ["10-Q", None])
def test_a_quarter_end_date_answers_the_quarterly_report_ending_on_it(form):
    result = search("2025-12-31", form)

    assert result["status"] == "ok"
    assert picked(result) == [QUARTER_FACT]


def test_a_report_date_answers_the_same_facts_as_its_fiscal_label():
    assert search("2025-12-31", "10-Q") == search("Q2 FY2026", "10-Q")


@pytest.mark.parametrize("form", ["10-K", None])
def test_a_fiscal_year_end_date_answers_the_annual_report_ending_on_it(form):
    result = search("2025-06-30", form)

    assert result["status"] == "ok"
    assert picked(result) == [YEAR_FACT]


def test_a_report_date_of_another_form_family_is_no_match():
    assert search("2025-12-31", "10-K") == {"status": "no_match", "source": "xbrl", "facts": []}


def test_a_report_date_that_no_report_ends_on_is_no_match():
    assert search("2025-11-30", "10-Q") == {"status": "no_match", "source": "xbrl", "facts": []}


def test_a_report_date_falls_back_to_the_next_concept_when_the_first_has_no_fact_on_it():
    fallback = "RevenueFromContractWithCustomerExcludingAssessedTax"
    store = [row for row in STORE if row["end_date"] != "2025-12-31"] + [
        {**STORE[0], "concept": fallback}]

    result = search("2025-12-31", "10-Q", store=store)

    assert picked(result) == [QUARTER_FACT]
    assert [fact["concept"] for fact in result["facts"]] == [fallback]


def test_an_amendment_of_the_report_ending_on_the_date_supersedes_the_original():
    amendment = {**STORE[0], "val": "81300000000", "accession": "0000950170-26-000020",
                 "form": "10-Q/A", "filed": "2026-03-02"}

    result = search("2025-12-31", "10-Q", store=[*STORE, amendment])

    assert picked(result) == [("81300000000", "0000950170-26-000020", 2026, "Q2", "2025-12-31")]
