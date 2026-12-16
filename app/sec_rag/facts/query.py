"""Expose the existing grounded XBRL lookup without answer generation."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, fields

from sec_rag.catalog import PeriodSelector, parse_period
from sec_rag.errors import ConfigurationError

_ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The forms each fiscal period may be answered from (XBRL annual and quarterly filings).
_FORMS_BY_PERIOD = {"annual": frozenset({"10-K", "10-K/A"}), "quarterly": frozenset({"10-Q", "10-Q/A"})}
# The ``concept`` of a facts search: an element name of the configured taxonomy without its
# prefix, for example ``NetIncomeLoss``. The caller chooses the element; the service reads no text.
CONCEPT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*")
# Elements in which issuers report total revenue. Many issuers use one of the later ones instead
# of ``Revenues``, so a request for any of them also tries the others, in this order.
_REVENUE_ELEMENTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
)


def is_cik(company: str) -> bool:
    """Whether ``company`` is a CIK: one to ten decimal digits."""
    return company.isascii() and company.isdigit() and len(company) <= 10


def is_directory_ticker(company: str) -> bool:
    """Whether ``company`` may be resolved as a ticker of the company directory.

    Only a ticker of two or more characters without a hyphen: a one-letter ticker is not a
    company lookup key, and a hyphenated ticker is found by its part before the hyphen or by the
    company's name, as ``companies search`` finds it.
    """
    ticker = company.strip()
    return len(ticker) >= 2 and "-" not in ticker


def company_cik(company: str) -> str | None:
    """The ten-digit CIK whose facts answer for ``company``: a CIK, or a ticker or name known here.

    The tickers known here are the built-in table's; a caller that holds the SEC company
    directory resolves a listed ticker to its CIK first and passes that.
    """
    from sec_rag.facts.resolution import _resolve_cik, _resolve_ticker

    if is_cik(company):
        return company.zfill(10)
    ticker = _resolve_ticker(company)
    return _resolve_cik(ticker, use_edgar_fallback=False) if ticker else None


def concept_candidates(concept: str) -> list[str]:
    """The elements a request for ``concept`` looks up, in order: the requested one first."""
    if concept in _REVENUE_ELEMENTS:
        return [concept, *(element for element in _REVENUE_ELEMENTS if element != concept)]
    return [concept]


def _unique_strings(value, allowed=None) -> tuple[str, ...]:
    """A nonempty list of distinct nonblank strings, each in ``allowed`` when given."""
    if (not isinstance(value, list) or not value
            or not all(isinstance(item, str) and item.strip() for item in value)
            or len(set(value)) != len(value)
            or (allowed is not None and not set(value) <= allowed)):
        raise ValueError("Expected a nonempty list of distinct strings")
    return tuple(value)


def _period_selector(period: str) -> PeriodSelector | None:
    """``period`` parsed by the request grammar (``catalog.parse_period``), or None when it refuses it."""
    try:
        return parse_period(period)
    except ValueError:
        return None


def _usable(row) -> bool:
    """Whether a stored fact can be returned: it has a value, a unit and its accession."""
    return row.get("val") is not None and bool(row.get("accession")) and bool(row.get("unit"))


def _newest_rows(rows_by_element) -> tuple[list, str | None]:
    """The usable rows on the newest end date of any element, and that date.

    ``rows_by_element`` holds the rows of each looked-up element in request order; when several
    elements have facts on the newest date, the rows of the first of them are returned.
    """
    usable = [[r for r in rows if _usable(r) and r.get("end_date")] for rows in rows_by_element]
    newest = max((r["end_date"] for rows in usable for r in rows), default=None)
    for rows in usable:
        on_date = [r for r in rows if r["end_date"] == newest]
        if on_date:
            return on_date, newest
    return [], None


def _report_label(rows) -> tuple[int, str] | None:
    """The (fiscal year, fiscal period) of the report whose period ends on the rows' date.

    Every row ends on that date. The report for that period is filed first; later reports
    repeat the date only as a comparative under their own label.
    """
    labelled = [r for r in rows if r.get("fiscal_year") is not None and r.get("fiscal_period")]
    if not labelled:
        return None
    first = min(labelled, key=lambda r: (r.get("filed") or "9999-12-31", r["fiscal_year"]))
    return first["fiscal_year"], first["fiscal_period"]


def _year_to_date_facts(rows) -> list[dict]:
    """The facts to answer from rows that all end on one date, whatever order they come in.

    A report stores one fact per duration ending on its date: a 10-Q holds the three-month and
    the year-to-date value. Per concept and unit the answer is the longest duration (the
    earliest ``start_date``), taken from the latest amendment that holds it; ``start_date`` is
    not part of the answer. An instant fact has no ``start_date`` and is the only one of its key.
    """
    by_duration = {}
    for row in sorted(rows, key=lambda r: (r.get("form", "").endswith("/A"), r.get("filed") or "",
                                           r.get("accession")), reverse=True):
        by_duration.setdefault((row["concept"], row["unit"], row["end_date"], row.get("start_date")), row)
    longest = {}
    for key, row in sorted(by_duration.items(), key=lambda item: item[0][3] or ""):
        longest.setdefault(key[:3], row)
    return [{**{name: value for name, value in row.items() if name != "start_date"}, "value": row["val"]}
            for row in longest.values()]


@dataclass(frozen=True)
class FactsConfig:
    """The validated ``facts`` section: where the XBRL facts are and what to query."""

    database_url_environment: str
    taxonomy: str
    forms_by_period: dict[str, tuple[str, ...]]

    @classmethod
    def from_mapping(cls, values) -> FactsConfig:
        """Build from the ``facts`` section; a missing, unread or malformed key is a ValueError."""
        if not isinstance(values, dict) or set(values) != {field.name for field in fields(cls)}:
            raise ValueError("The facts section must hold exactly the FactsConfig keys")
        environment_name = values["database_url_environment"]
        if not isinstance(environment_name, str) or not _ENVIRONMENT_NAME.fullmatch(environment_name):
            raise ValueError("facts.database_url_environment must name an environment variable")
        taxonomy = values["taxonomy"]
        if not isinstance(taxonomy, str) or not taxonomy.strip():
            raise ValueError("facts.taxonomy must be a nonempty string")
        forms = values["forms_by_period"]
        if not isinstance(forms, dict) or set(forms) != set(_FORMS_BY_PERIOD):
            raise ValueError("facts.forms_by_period must define annual and quarterly forms")
        return cls(
            database_url_environment=environment_name,
            taxonomy=taxonomy,
            forms_by_period={period: _unique_strings(forms[period], allowed)
                             for period, allowed in _FORMS_BY_PERIOD.items()},
        )

    def database_url(self) -> str:
        """The URL of the facts database, from the environment variable this section names."""
        url = os.environ.get(self.database_url_environment)
        if not url:
            raise ConfigurationError("XBRL database secret is missing")
        return url


class FactsService:
    def __init__(self, config: FactsConfig, *, lookup=None, clock=None):
        self.config = config
        if lookup is None:
            from sec_rag.index.facts_store import query_fact

            lookup = query_fact
        self.lookup, self.clock = lookup, clock or time.monotonic

    def search(self, request, timeout_seconds):
        from sec_rag.facts.resolution import _extract_period

        cik = company_cik(request["company"])
        if cik is None:
            return {"status": "needs_user_choice", "reason": "company_not_resolved", "source": "xbrl"}
        selector = _period_selector(request["period"])
        latest = selector is not None and selector.latest
        report_date = selector.report_date if selector is not None else None
        if not latest and report_date is None:
            year, period = _extract_period(request["period"])
            if year is None:
                return {"status": "needs_user_choice", "reason": "fiscal_period_required", "source": "xbrl"}
            forms = self.config.forms_by_period["annual" if period == "FY" else "quarterly"]
        else:
            # The label of the report ending on that date (for latest: on the newest date with a
            # fact of the element) is read from its facts below.
            year = period = None
            forms = (*self.config.forms_by_period["annual"], *self.config.forms_by_period["quarterly"])
        concept = request["concept"]
        database_url = self.config.database_url()
        if request.get("form"):
            base = request["form"].removesuffix("/A")
            forms = [form for form in forms if form.removesuffix("/A") == base]
        deadline = self.clock() + timeout_seconds
        rows, rows_by_element = [], []
        for candidate in concept_candidates(concept):
            for form in forms:
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise TimeoutError("XBRL lookup deadline expired")
                # unit=None: every unit the element is stored in; each row carries its unit.
                rows.extend(self.lookup(cik, candidate, taxonomy=self.config.taxonomy,
                                        unit=None, form=form, fiscal_year=year, fiscal_period=period,
                                        database_url=database_url,
                                        operation_timeout_seconds=remaining, exact_values=True))
            if report_date is not None:
                rows = [r for r in rows if r.get("end_date") == report_date]
            if latest:
                # Another revenue element may hold newer facts, so every element is looked up.
                rows_by_element.append(rows)
                rows = []
            elif rows:
                break
        if latest:
            rows, report_date = _newest_rows(rows_by_element)
        if report_date is not None or latest:
            label = _report_label(rows)
            if label is None:
                return {"status": "no_match", "source": "xbrl", "facts": []}
            year, period = label
        # Keep primary fiscal period, then prefer the latest amendment for identical facts.
        rows = [r for r in rows if _usable(r)
                and r.get("fiscal_year") == year and r.get("fiscal_period") == period]
        latest_end = max((r["end_date"] for r in rows), default=None)
        facts = _year_to_date_facts(r for r in rows if r["end_date"] == latest_end)
        if not facts:
            return {"status": "no_match", "source": "xbrl", "facts": []}
        result = {"status": "ok", "source": "xbrl", "facts": facts}
        if latest:
            result["resolved_period"] = {"fiscal_year": year, "fiscal_period": period,
                                         "end_date": latest_end}
        return result
