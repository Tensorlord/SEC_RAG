"""Fiscal labels of 10-K and 10-Q filings, from the labels SEC company facts declare for them.

Catalog refresh labels catalog filings and the facts loader labels stored facts with the same
rules, so filings search and facts search name a report by the same fiscal year and period.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any

# A fiscal year lasts at most 53 weeks; an annual report further from a quarter's end than this
# does not close (or precede) the fiscal year of that quarter.
_FISCAL_YEAR_SPAN = timedelta(days=371)


def filing_labels(declarations: Iterable[tuple[Any, Any, Any, Any]]) -> dict[str, tuple[int, str, str]]:
    """Return only unique, well-formed SEC fiscal labels by accession.

    ``declarations`` holds the ``(accession, fy, fp, form)`` of each company fact; an accession
    whose facts declare more than one label, or a malformed one, gets none.
    """
    declared: dict[str, set[tuple[Any, Any, Any]]] = defaultdict(set)
    for accession, fiscal_year, fiscal_period, form in declarations:
        if accession:
            declared[accession].add((fiscal_year, fiscal_period, form))
    result = {}
    for accession, labels in declared.items():
        if len(labels) != 1:
            continue
        fiscal_year, fiscal_period, form = next(iter(labels))
        if (isinstance(fiscal_year, bool) or not isinstance(fiscal_year, int)
                or fiscal_period not in {"FY", "Q1", "Q2", "Q3"}
                or form not in {"10-K", "10-K/A", "10-Q", "10-Q/A"}):
            continue
        result[accession] = (fiscal_year, fiscal_period, form)
    return result


def align_quarters_with_annual_reports(filings: list[dict[str, Any]]) -> None:
    """Give each labelled quarterly report the fiscal year its company's annual reports imply.

    ``filings`` holds dicts with ``form``, ``fiscal_year``, ``fiscal_period`` and ``report_date``
    (ISO); the ``fiscal_year`` of each labelled 10-Q and 10-Q/A is changed in place.

    Filers' company-facts year labels of 10-Qs are not always consistent with their 10-Ks (Daktronics
    labels the quarter ended 2026-01-31 ``fy`` 2025 while its 10-K for the year ended 2026-05-02 is
    ``fy`` 2026, and its quarter ended 2025-01-25 is also ``fy`` 2025 Q3). The annual report's label
    carries the company's own naming of its fiscal year, so a quarter takes the year of the first
    labelled 10-K ending on or after it within one fiscal year; without one, the year after the last
    labelled 10-K ending before it within one fiscal year; without either, its own label stands.
    """
    annual = sorted(
        (date.fromisoformat(row["report_date"]), row["fiscal_year"])
        for row in filings
        if row["form"] == "10-K" and row["fiscal_period"] == "FY" and row["report_date"]
    )
    for row in filings:
        if row["form"].removesuffix("/A") != "10-Q" or row["fiscal_year"] is None:
            continue
        quarter_end = date.fromisoformat(row["report_date"])
        closing = [year for end, year in annual if quarter_end <= end <= quarter_end + _FISCAL_YEAR_SPAN]
        preceding = [year for end, year in annual if quarter_end - _FISCAL_YEAR_SPAN <= end < quarter_end]
        if closing:
            row["fiscal_year"] = closing[0]
        elif preceding:
            row["fiscal_year"] = preceding[-1] + 1
