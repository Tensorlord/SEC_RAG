"""A 10-Q's facts answer is its year-to-date value, whatever order the rows come in.

Contract (ON_DEMAND_CLI.md, references/commands.md of the sec-rag skill): a 10-Q stores the
three-month and the year-to-date fact of an element on the same end date; for a quarter facts
search returns the year-to-date value for the end date, without ``start_date``. The answer must
not depend on the order of the stored rows, for a fiscal label, an ISO report date or ``latest``.
Runs in memory; the last test stores both durations through the loader into Postgres
(``integration``) with a synthetic CIK of ten digits that it removes afterwards.
"""
from __future__ import annotations

import itertools
import uuid

import pytest
from sqlalchemy import create_engine, text

from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.index.facts_store import load_facts

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000320193"
ACCESSION = "0000320193-26-000010"
AMENDMENT = "0000320193-26-000020"
QUARTER_VALUE, YEAR_TO_DATE_VALUE = "95000000000", "219000000000"


def stored(start_date, value, *, concept="Revenues", accession=ACCESSION, form="10-Q",
           filed="2026-05-01", end_date="2026-03-28"):
    return {"concept": concept, "unit": "USD", "start_date": start_date, "end_date": end_date,
            "val": value, "accession": accession, "fiscal_year": 2026, "fiscal_period": "Q2",
            "form": form, "filed": filed}


THREE_MONTHS = stored("2025-12-28", QUARTER_VALUE)
SIX_MONTHS = stored("2025-09-28", YEAR_TO_DATE_VALUE)
BOTH_ORDERS = [pytest.param(order, id="-".join(label for label, _ in order))
               for order in itertools.permutations([("quarter", THREE_MONTHS), ("ytd", SIX_MONTHS)])]


def search(store, period, form="10-Q", concept="Revenues"):
    def lookup(cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
               database_url, operation_timeout_seconds, exact_values):
        return [{**row, "cik": cik} for row in store
                if row["concept"] == concept and row["form"] == form
                and fiscal_year in (None, row["fiscal_year"])
                and fiscal_period in (None, row["fiscal_period"])]

    config = FactsConfig.from_mapping({
        "database_url_environment": DATABASE_ENVIRONMENT,
        "taxonomy": "us-gaap",
        "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
    })
    request = {"company": CIK, "period": period, "form": form, "concept": concept}
    return FactsService(config, lookup=lookup).search(request, timeout_seconds=30)


def values(result):
    return [fact["value"] for fact in result["facts"]]


@pytest.fixture(autouse=True)
def database_url(monkeypatch):
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql://unused")


@pytest.mark.parametrize("period", ["Q2 FY2026", "2026-03-28", "latest"])
@pytest.mark.parametrize("order", BOTH_ORDERS)
def test_a_quarter_answers_its_year_to_date_value_in_either_row_order(order, period):
    result = search([row for _, row in order], period)

    assert result["status"] == "ok"
    assert values(result) == [YEAR_TO_DATE_VALUE]


def test_the_answer_does_not_carry_the_start_date():
    fact = search([THREE_MONTHS, SIX_MONTHS], "Q2 FY2026")["facts"][0]

    assert "start_date" not in fact


@pytest.mark.parametrize("order", BOTH_ORDERS)
def test_the_year_to_date_value_is_kept_when_an_amendment_restates_only_the_quarter(order):
    restated_quarter = stored("2025-12-28", "95500000000", accession=AMENDMENT, form="10-Q/A",
                              filed="2026-06-01")

    result = search([*(row for _, row in order), restated_quarter], "Q2 FY2026")

    assert values(result) == [YEAR_TO_DATE_VALUE]


def test_an_amendment_of_the_year_to_date_value_replaces_the_original():
    amended = stored("2025-09-28", "219500000000", accession=AMENDMENT, form="10-Q/A",
                     filed="2026-06-01")

    result = search([SIX_MONTHS, THREE_MONTHS, amended], "Q2 FY2026")

    assert [(fact["value"], fact["accession"]) for fact in result["facts"]] == [
        ("219500000000", AMENDMENT)]


def test_an_instant_fact_has_no_start_date_and_is_answered_as_stored():
    balance = stored(None, "5000000000", concept="CashAndCashEquivalentsAtCarryingValue")

    result = search([balance], "Q2 FY2026", concept="CashAndCashEquivalentsAtCarryingValue")

    assert values(result) == ["5000000000"]


@pytest.mark.integration
def test_both_durations_loaded_into_postgres_answer_the_year_to_date_value(
        facts_database_url, monkeypatch):
    cik = f"9{uuid.uuid4().int % 10**9:09d}"  # synthetic, ten digits as a company is named

    def entry(start, value):
        return {"start": start, "end": "2026-03-28", "val": int(value), "accn": ACCESSION,
                "fy": 2026, "fp": "Q2", "form": "10-Q", "filed": "2026-05-01"}

    companyfacts = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        entry("2025-12-28", QUARTER_VALUE), entry("2025-09-28", YEAR_TO_DATE_VALUE)]}}}}}
    load_facts(cik, "TESTQTR", companyfacts, database_url=facts_database_url)
    monkeypatch.setenv(DATABASE_ENVIRONMENT, facts_database_url)
    config = FactsConfig.from_mapping({
        "database_url_environment": DATABASE_ENVIRONMENT, "taxonomy": "us-gaap",
        "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
    })
    try:
        result = FactsService(config).search(
            {"company": cik, "period": "Q2 FY2026", "form": "10-Q", "concept": "Revenues"},
            timeout_seconds=30)
    finally:
        engine = create_engine(facts_database_url)
        try:
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM facts WHERE cik = :cik"), {"cik": cik})
        finally:
            engine.dispose()

    assert values(result) == [f"{YEAR_TO_DATE_VALUE}.0000"]
