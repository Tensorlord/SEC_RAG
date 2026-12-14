"""SQLAlchemy model for the ``facts`` table + read/write helpers.

The ``facts`` table stores XBRL company facts (companyfacts JSON)
as individual rows — one row per (CIK, concept, unit, start_date,
end_date, accession) combination.

Usage::

    from sec_rag.index.facts_store import load_facts, query_fact
    from sec_rag.config import get_settings

    cfg = get_settings()
    load_facts(cik, ticker, facts_dict, database_url=cfg.DATABASE_URL)
    rows = query_fact(cik, "NetIncomeLoss", database_url=cfg.DATABASE_URL)
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import (
    Column,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    create_engine,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Session

from sec_rag.config import get_settings
from sec_rag.fiscal_labels import align_quarters_with_annual_reports, filing_labels

logger = logging.getLogger(__name__)


# ── ORM base ─────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for all models."""


# ── model ─────────────────────────────────────────────────────────────────────


class Fact(Base):
    """One XBRL fact row from a companyfacts payload.

    Columns mirror the companyfacts JSON structure::

        {
          "facts": {
            "us-gaap": {
              "NetIncomeLoss": {
                "units": {
                  "USD": [
                    {
                      "end": "2023-09-30",
                      "val": 96995000000,
                      "accn": "0000320193-23-000106",
                      "fy": 2023,
                      "fp": "FY",
                      "form": "10-K",
                      "filed": "2023-11-03",
                      "frame": "CY2023"
                    }, ...
                  ]
                }
              }
            }
          }
        }
    """

    __tablename__ = "facts"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    cik: str = Column(String(10), nullable=False, index=True)
    ticker: str = Column(String(20), nullable=False, index=True)
    taxonomy: str = Column(String(50), nullable=False)  # e.g. "us-gaap", "dei"
    concept: str = Column(String(200), nullable=False)  # e.g. "NetIncomeLoss"
    unit: str = Column(String(50), nullable=False)  # e.g. "USD", "shares"
    start_date: str = Column(String(10), nullable=True)  # ISO date or null (instant)
    end_date: str = Column(String(10), nullable=False)  # ISO date
    val: float = Column(Numeric(precision=30, scale=4), nullable=True)
    accession: str = Column(String(25), nullable=False)  # e.g. "0000320193-23-000106"
    fiscal_year: int = Column(Integer, nullable=True)  # fy field; a 10-Q's aligned (fact_rows)
    fiscal_period: str = Column(String(10), nullable=True)  # fp field e.g. "FY"
    form: str = Column(String(20), nullable=True)  # form field e.g. "10-K"
    filed: str = Column(String(10), nullable=True)  # filed date ISO
    frame: str = Column(String(20), nullable=True)  # frame e.g. "CY2023"

    __table_args__ = (
        Index(
            "ix_facts_cik_concept_unit_end",
            "cik",
            "concept",
            "unit",
            "end_date",
        ),
        UniqueConstraint(
            "cik",
            "taxonomy",
            "concept",
            "unit",
            "start_date",
            "end_date",
            "accession",
            name="uq_facts_logical_key",
            postgresql_nulls_not_distinct=True,
        ),
    )


# ── engine factory ────────────────────────────────────────────────────────────


def _make_engine(database_url: str | None = None):
    """Create a synchronous SQLAlchemy engine.

    Uses ``postgresql+psycopg://`` driver.
    """
    url = database_url or get_settings().DATABASE_URL
    return create_engine(url, pool_pre_ping=True)


# ── write helpers ─────────────────────────────────────────────────────────────


def fact_rows(cik: str, ticker: str, facts_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``facts`` table rows of a companyfacts dict, one per SEC fact entry with an accession.

    Processes all taxonomies (``us-gaap``, ``dei``, etc.) and all concepts within each taxonomy.
    The fiscal labels are SEC's ``fy`` and ``fp``, except that a quarterly report's fiscal year is
    aligned with its company's annual reports as catalog refresh aligns catalog filings
    (``sec_rag.fiscal_labels``), so facts search and filings search name a report alike.
    """
    rows: list[dict[str, Any]] = []

    # The companyfacts dict has structure:
    # {"cik": ..., "entityName": ..., "facts": {"us-gaap": {...}, "dei": {...}}}
    # edgartools may return it slightly differently; we try both layouts.
    facts_payload = facts_dict.get("facts") or facts_dict

    if not isinstance(facts_payload, dict):
        logger.warning("Unexpected facts_dict layout for %s; skipping load", ticker)
        return []

    for taxonomy, concepts in facts_payload.items():
        if not isinstance(concepts, dict):
            continue
        for concept, concept_data in concepts.items():
            if not isinstance(concept_data, dict):
                continue
            units_map = concept_data.get("units") or concept_data
            if not isinstance(units_map, dict):
                continue
            for unit, entries in units_map.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    accn = entry.get("accn") or entry.get("accession", "")
                    if not accn:
                        continue
                    rows.append(
                        {
                            "cik": cik,
                            "ticker": ticker,
                            "taxonomy": taxonomy,
                            "concept": concept,
                            "unit": unit,
                            "start_date": entry.get("start"),
                            "end_date": entry.get("end", ""),
                            "val": entry.get("val"),
                            "accession": accn,
                            "fiscal_year": entry.get("fy"),
                            "fiscal_period": entry.get("fp"),
                            "form": entry.get("form"),
                            "filed": entry.get("filed"),
                            "frame": entry.get("frame"),
                        }
                    )

    _align_fiscal_years(rows)
    return rows


# A report states most of its facts on its own period end and on the comparative periods; a fact
# dated after that period (an amount for the next fiscal year, a subsequent event) is a stray. An
# end date counts as a report's period end only when it carries at least this share of the facts
# of the report's most common end date. Checked against the SEC report dates of 804 10-K and 10-Q
# filings of 13 companies: the latest end date misses 19 of them, this share one,
# whose SEC report date is itself wrong; a quarter of the most common date also misses a 10-Q that
# states few facts on its own period end.
_PERIOD_END_SHARE_OF_MOST_COMMON = 0.1


def _period_ends(rows: list[dict[str, Any]]) -> dict[str, str]:
    """The period end (ISO date) of each accession, read from the end dates of its facts.

    Company facts carry no report date. The cover page (``dei``) dates shares outstanding after
    the period, so its facts do not count.
    """
    end_dates: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row["taxonomy"] != "dei" and row["end_date"]:
            end_dates[row["accession"]][row["end_date"]] += 1
    return {accession: max(end for end, count in counts.items()
                           if count >= _PERIOD_END_SHARE_OF_MOST_COMMON * max(counts.values()))
            for accession, counts in end_dates.items()}


def _align_fiscal_years(rows: list[dict[str, Any]]) -> None:
    """Give the rows of each quarterly report the fiscal year its company's annual reports imply."""
    period_ends = _period_ends(rows)
    labels = filing_labels(
        (row["accession"], row["fiscal_year"], row["fiscal_period"], row["form"]) for row in rows)
    filings = [{"accession": accession, "form": form, "fiscal_year": fiscal_year,
                "fiscal_period": fiscal_period, "report_date": period_ends[accession]}
               for accession, (fiscal_year, fiscal_period, form) in labels.items()
               if accession in period_ends]
    align_quarters_with_annual_reports(filings)
    fiscal_years = {filing["accession"]: filing["fiscal_year"] for filing in filings}
    for row in rows:
        if row["accession"] in fiscal_years:
            row["fiscal_year"] = fiscal_years[row["accession"]]


def load_facts(
    cik: str,
    ticker: str,
    facts_dict: dict[str, Any],
    *,
    database_url: str | None = None,
) -> int:
    """Upsert XBRL facts from a companyfacts dict into the ``facts`` table.

    Processes all taxonomies (``us-gaap``, ``dei``, etc.) and all concepts
    within each taxonomy. Duplicate logical keys in one payload are collapsed
    to their last occurrence. Existing rows are updated only when a value has
    changed, so repeating an unchanged payload performs no writes.

    Args:
        cik: Zero-padded 10-char CIK string.
        ticker: Ticker symbol (upper-case).
        facts_dict: The parsed companyfacts dict from
            the SEC companyfacts endpoint.
        database_url: Override database URL; defaults to settings.

    Returns:
        Number of new or changed fact rows (0 on an unchanged payload).
    """
    rows = fact_rows(cik, ticker, facts_dict)

    if not rows:
        logger.warning("No fact rows extracted for %s", ticker)
        return 0

    # PostgreSQL rejects an upsert batch that targets one row more than once.
    # Keep the last SEC entry for each full logical key before batching.
    conflict_cols = [
        "cik", "taxonomy", "concept", "unit", "start_date", "end_date", "accession"
    ]
    deduplicated: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[column] for column in conflict_cols)
        deduplicated[key] = row
    rows = list(deduplicated.values())

    # Upsert in chunks to avoid huge transactions. IS DISTINCT FROM compares
    # nullable fields correctly and suppresses writes for unchanged rows.
    changed = 0
    batch_size = 1000
    engine = _make_engine(database_url)
    try:
        with Session(engine) as session:
            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                insert_stmt = pg_insert(Fact).values(batch)
                updates = {
                    column.name: getattr(insert_stmt.excluded, column.name)
                    for column in Fact.__table__.columns
                    if column.name not in {"id", *conflict_cols}
                }
                stmt = (
                    insert_stmt.on_conflict_do_update(
                        index_elements=conflict_cols,
                        set_=updates,
                        where=or_(
                            *(
                                getattr(Fact, column.name).is_distinct_from(
                                    getattr(insert_stmt.excluded, column.name)
                                )
                                for column in Fact.__table__.columns
                                if column.name not in {"id", *conflict_cols}
                            )
                        ),
                    )
                    .returning(Fact.id)
                )
                result = session.execute(stmt)
                changed += len(result.fetchall())
            session.commit()
    finally:
        engine.dispose()

    logger.info("Upserted %d changed fact rows for %s (CIK %s)", changed, ticker, cik)
    return changed


# ── read helpers ──────────────────────────────────────────────────────────────


@contextmanager
def _bounded_engine(database_url: str | None, operation_timeout_seconds: float) -> Iterator[Any]:
    """An engine for one read within ``operation_timeout_seconds``; disposed on exit."""
    if (isinstance(operation_timeout_seconds, bool)
            or not isinstance(operation_timeout_seconds, (int, float))
            or not math.isfinite(operation_timeout_seconds) or operation_timeout_seconds <= 0):
        raise ValueError("operation_timeout_seconds must be finite and positive")
    url = database_url if database_url is not None else get_settings().DATABASE_URL
    # PostgreSQL enforces statement timeouts; libpq bounds connection setup.
    engine = create_engine(url, connect_args={
        "connect_timeout": math.ceil(operation_timeout_seconds),
        "options": f"-c statement_timeout={max(1, math.ceil(operation_timeout_seconds * 1000))}",
    }, pool_timeout=operation_timeout_seconds)
    try:
        try:
            yield engine
        except OperationalError as exc:
            original = exc.orig
            diagnostic = getattr(getattr(original, "diag", None), "message_primary", "")
            message = f"{diagnostic} {original}".lower()
            sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
            if sqlstate == "57014" and "statement timeout" in message:
                raise TimeoutError("XBRL statement exceeded its configured timeout") from exc
            raise
    finally:
        engine.dispose()


def holds_facts(cik: str, *, database_url: str, operation_timeout_seconds: float) -> bool:
    """Whether the table holds any fact of the company with this ten-digit CIK."""
    with _bounded_engine(database_url, operation_timeout_seconds) as engine, Session(engine) as session:
        return session.scalar(select(Fact.id).where(Fact.cik == cik).limit(1)) is not None


def query_fact(
    cik: str,
    concept: str,
    *,
    taxonomy: str = "us-gaap",
    unit: str | None = "USD",
    form: str | None = "10-K",
    fiscal_year: int | None = None,
    fiscal_period: str | None = None,
    database_url: str | None = None,
    operation_timeout_seconds: float | None = None,
    exact_values: bool = False,
) -> list[dict[str, Any]]:
    """Query fact rows for a single concept.

    Args:
        cik: Zero-padded 10-char CIK.
        concept: XBRL concept name, e.g. ``"NetIncomeLoss"``.
        taxonomy: Taxonomy prefix (default ``"us-gaap"``).
        unit: Unit label (default ``"USD"``).  Note: the ``"USD"`` default
            excludes share-denominated concepts (e.g. shares-outstanding);
            pass ``unit="shares"`` for those, or ``None`` for every unit (each
            row carries its ``unit``).
        form: Filter by form type (default ``"10-K"``).  Pass ``None`` to
            include all forms.
        fiscal_year: Optional fiscal year filter (e.g. ``2023``).  Pass
            ``None`` to include all years.
        fiscal_period: Optional fiscal period filter (e.g. ``"FY"``).
            Pass ``None`` to include all periods.
        database_url: Override database URL.

    Returns:
        List of row dicts sorted by end_date descending; rows of one end date (the three-month
        and the year-to-date fact of a 10-Q) come in no defined order and carry their
        ``start_date``.
    """
    query = (cik, concept, taxonomy, unit, form, fiscal_year, fiscal_period, exact_values)
    if operation_timeout_seconds is None:
        return _query_fact_rows(_make_engine(database_url), *query)
    with _bounded_engine(database_url, operation_timeout_seconds) as engine:
        return _query_fact_rows(engine, *query)


def _query_fact_rows(engine, cik, concept, taxonomy, unit, form, fiscal_year, fiscal_period,
                     exact_values):
    with Session(engine) as session:
        stmt = (
            select(Fact)
            .where(Fact.cik == cik)
            .where(Fact.taxonomy == taxonomy)
            .where(Fact.concept == concept)
            .order_by(Fact.end_date.desc())  # type: ignore[attr-defined]
        )
        if unit is not None:
            stmt = stmt.where(Fact.unit == unit)
        if form is not None:
            stmt = stmt.where(Fact.form == form)
        if fiscal_year is not None:
            stmt = stmt.where(Fact.fiscal_year == fiscal_year)
        if fiscal_period is not None:
            stmt = stmt.where(Fact.fiscal_period == fiscal_period)
        results = session.scalars(stmt).all()
        return [
            {
                "cik": r.cik,
                "ticker": r.ticker,
                "concept": r.concept,
                "unit": r.unit,
                "start_date": r.start_date,
                "end_date": r.end_date,
                "val": (str(r.val) if exact_values else float(r.val)) if r.val is not None else None,
                "accession": r.accession,
                "fiscal_year": r.fiscal_year,
                "fiscal_period": r.fiscal_period,
                "form": r.form,
                "filed": r.filed,
            }
            for r in results
        ]
