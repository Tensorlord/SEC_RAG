"""query_fact reads facts in the unit they are stored in.

``unit=None`` returns the element's facts in every stored unit, each row naming its unit; a
named unit returns only that unit. Runs against Postgres (``integration``) with a synthetic CIK
that it removes afterwards.
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, text

from sec_rag.index.facts_store import load_facts, query_fact


def _entry(value, accession):
    return {"end": "2023-09-30", "val": value, "accn": accession, "fy": 2023, "fp": "FY",
            "form": "10-K", "filed": "2023-11-03"}


def _companyfacts():
    return {"facts": {"us-gaap": {
        "StockIssuedDuringPeriodSharesNewIssues": {"units": {
            "shares": [_entry(1000, "TEST-UNITS-001")],
            "USD": [_entry(250000, "TEST-UNITS-001")],
        }},
        "CommonStockDividendsPerShareDeclared": {"units": {
            "USD/shares": [_entry(0.94, "TEST-UNITS-001")],
        }},
    }}}


@pytest.fixture
def stored_cik(facts_database_url):
    cik = f"TEST{uuid.uuid4().hex[:6].upper()}"
    load_facts(cik, "TESTUNT", _companyfacts(), database_url=facts_database_url)
    yield cik
    engine = create_engine(facts_database_url)
    try:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM facts WHERE cik = :cik"), {"cik": cik})
    finally:
        engine.dispose()


def _units_and_values(rows):
    return sorted((row["unit"], row["val"]) for row in rows)


@pytest.mark.integration
def test_no_unit_returns_every_stored_unit(facts_database_url, stored_cik):
    rows = query_fact(stored_cik, "StockIssuedDuringPeriodSharesNewIssues", unit=None,
                      form="10-K", fiscal_year=2023, fiscal_period="FY",
                      database_url=facts_database_url, operation_timeout_seconds=10,
                      exact_values=True)

    assert _units_and_values(rows) == [("USD", "250000.0000"), ("shares", "1000.0000")]


@pytest.mark.integration
def test_a_per_share_element_is_found_without_naming_its_unit(facts_database_url, stored_cik):
    rows = query_fact(stored_cik, "CommonStockDividendsPerShareDeclared", unit=None,
                      form="10-K", database_url=facts_database_url, exact_values=True)

    assert _units_and_values(rows) == [("USD/shares", "0.9400")]


@pytest.mark.integration
def test_a_named_unit_returns_only_that_unit(facts_database_url, stored_cik):
    rows = query_fact(stored_cik, "StockIssuedDuringPeriodSharesNewIssues", unit="shares",
                      form="10-K", database_url=facts_database_url, exact_values=True)

    assert _units_and_values(rows) == [("shares", "1000.0000")]
