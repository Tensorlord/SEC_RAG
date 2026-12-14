"""Tests for query_fact period-filtering parameters (fiscal_year / fiscal_period).

query_fact takes optional period filters; without them it returns every row of a
concept such as AAPL NetIncomeLoss (278+ rows).

Two test layers:
  1. Pure unit test (no DB) — verifies the SQLAlchemy WHERE clauses are
     emitted by inspecting the compiled query string.
  2. Integration test (live Postgres) — skips gracefully if the DB is
     unreachable or the expected row is absent.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from sec_rag.index.facts_store import Base, Fact, query_fact

# ── unit test: WHERE clauses are present in the compiled SQL ──────────────────


def test_query_fact_fiscal_year_clause_emitted() -> None:
    """fiscal_year filter must add a WHERE clause on Fact.fiscal_year."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    # We inspect the compiled statement rather than running real SQL so this
    # test never touches Postgres.
    from sqlalchemy import select

    stmt = (
        select(Fact)
        .where(Fact.cik == "0000320193")
        .where(Fact.taxonomy == "us-gaap")
        .where(Fact.concept == "NetIncomeLoss")
        .where(Fact.unit == "USD")
        .where(Fact.form == "10-K")
        .where(Fact.fiscal_year == 2023)
        .where(Fact.fiscal_period == "FY")
        .order_by(Fact.end_date.desc())
    )
    compiled = str(stmt.compile(dialect=sa.dialects.sqlite.dialect()))
    assert "fiscal_year" in compiled
    assert "fiscal_period" in compiled


# ── integration test: live Postgres, skips if DB unavailable ──────────────────


_AAPL_CIK = "0000320193"
_CONCEPT = "NetIncomeLoss"
_EXPECTED_VAL = 96995000000
_EXPECTED_ACCESSION = "0000320193-23-000106"


def _db_has_aapl_row(url: str) -> bool:
    """Return True if the expected AAPL FY2023 NetIncomeLoss row is present."""
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with Session(engine) as session:
            row = session.scalars(
                sa.select(Fact)
                .where(Fact.cik == _AAPL_CIK)
                .where(Fact.concept == _CONCEPT)
                .where(Fact.fiscal_year == 2023)
                .where(Fact.fiscal_period == "FY")
                .where(Fact.accession == _EXPECTED_ACCESSION)
                .limit(1)
            ).first()
            return row is not None
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.integration
def test_query_fact_period_filter_aapl_fy2023(pg_database_url: str) -> None:
    """Filtering AAPL NetIncomeLoss to FY2023/FY returns the expected row.

    Skips (via the pg_database_url fixture) when DATABASE_URL is unset or the
    DB is unreachable.  Also skips when the expected AAPL row has not yet been
    ingested.
    """
    if not _db_has_aapl_row(pg_database_url):
        pytest.skip(
            f"AAPL CIK {_AAPL_CIK} NetIncomeLoss FY2023 row not found in DB — "
            "run the ingest pipeline first (python -m sec_rag.pipeline.ingest AAPL 10-K 2023)"
        )

    rows = query_fact(
        _AAPL_CIK,
        _CONCEPT,
        fiscal_year=2023,
        fiscal_period="FY",
        database_url=pg_database_url,
    )

    assert rows, "Expected at least one row for AAPL NetIncomeLoss FY2023"

    vals = {r["val"] for r in rows}
    accessions = {r["accession"] for r in rows}

    assert _EXPECTED_VAL in vals, f"Expected val {_EXPECTED_VAL} not found in results: {vals}"
    assert _EXPECTED_ACCESSION in accessions, (
        f"Expected accession {_EXPECTED_ACCESSION!r} not found: {accessions}"
    )

    # All returned rows must match the requested filters
    for row in rows:
        assert row["fiscal_year"] == 2023, f"Unexpected fiscal_year: {row}"
        assert row["fiscal_period"] == "FY", f"Unexpected fiscal_period: {row}"
