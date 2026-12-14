"""SEC filing discovery and report/amendment bundling shared by the pipeline catalog."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from urllib.parse import quote

from sec_rag.service_configuration import SCHEMA_VERSION

SUPPORTED_FORMS = frozenset(("10-K", "10-K/A", "10-Q", "10-Q/A"))


def validate_accession(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", value):
        raise ValueError("Invalid SEC accession")
    return value


def primary_document_url(template: str, cik, accession: str, document: str) -> str:
    """The SEC archive URL of one filing document, from the ``catalog.primary_document_url`` template."""
    return template.format(
        cik=int(cik), accession=accession.replace("-", ""), document=quote(document, safe=""),
    )


def _company(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Company is required")
    value = value.strip().upper()
    if value.isascii() and value.isdecimal():
        if len(value) > 10 or int(value) <= 0:
            raise ValueError("Invalid CIK")
        return value.zfill(10)
    if any(not character.isprintable() for character in value):
        raise ValueError("Invalid company selector")
    return value


@dataclass(frozen=True)
class PeriodSelector:
    """A parsed ``period`` request value: exactly one of the selectors is set."""

    latest: bool = False
    fiscal_quarter: str | None = None  # "Q1".."Q4", or None for a fiscal year
    fiscal_year: int | None = None
    report_date: str | None = None  # ISO date


def parse_period(period: str) -> PeriodSelector:
    """Parse ``latest``, an ISO report date, ``FY2024`` or ``Q3 FY2024``; else ValueError."""
    if period.casefold() in {"latest", "most recent"}:
        return PeriodSelector(latest=True)
    fiscal = re.fullmatch(r"(?:(Q[1-4])\s+)?FY(\d{4})", period.upper())
    if fiscal is not None:
        quarter, year = fiscal.groups()
        return PeriodSelector(fiscal_quarter=quarter, fiscal_year=int(year))
    try:
        exact = date.fromisoformat(period).isoformat()
    except ValueError:
        raise ValueError("Invalid period selector") from None
    if exact != period:
        raise ValueError("Invalid period selector")
    return PeriodSelector(report_date=exact)


def select_fiscal_bundles(bundles, unresolved, quarter: str | None, year: int):
    """Limit fiscal-label searches to plausible reports and amendments."""
    expected_form = "10-Q" if quarter else "10-K"

    def plausible(form: str, report_date: str | None) -> bool:
        if form.removesuffix("/A") != expected_form:
            return False
        if not report_date:
            return False
        try:
            return abs(int(report_date[:4]) - year) <= 1
        except (TypeError, ValueError):
            return False

    candidates = [bundle for bundle in bundles if plausible(bundle["form"], bundle["report_date"])]
    selected = [bundle for bundle in candidates
                if bundle["fiscal_year"] == year
                and bundle["fiscal_period"] == (quarter or "FY")]
    uncertain = [bundle for bundle in candidates
                 if bundle["fiscal_year"] is None or bundle["fiscal_period"] is None]
    relevant_unresolved = [row for row in unresolved
                           if row["form"].removesuffix("/A") == expected_form
                           and (not row.get("report_date")
                                or plausible(row["form"], row.get("report_date")))]
    return selected + uncertain, relevant_unresolved, bool(uncertain)


@dataclass(frozen=True)
class CatalogConfig:
    freshness_seconds: float
    http_timeout_seconds: float
    ticker_url: str
    submissions_url: str
    history_url: str
    companyfacts_url: str
    primary_document_url: str

    def __post_init__(self):
        for value in (self.freshness_seconds, self.http_timeout_seconds):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Catalog durations must be positive finite numbers")
        for value in (self.ticker_url, self.submissions_url,
                      self.history_url, self.companyfacts_url, self.primary_document_url):
            if not isinstance(value, str) or not value.strip() or not value.startswith("https://"):
                raise ValueError("SEC endpoint must use HTTPS")
        if "{cik}" not in self.submissions_url or "{name}" not in self.history_url:
            raise ValueError("Missing SEC endpoint template fields")
        if "{cik}" not in self.companyfacts_url:
            raise ValueError("Missing companyfacts URL template field")
        if not all("{" + field + "}" in self.primary_document_url
                   for field in ("cik", "accession", "document")):
            raise ValueError("Missing primary-document URL template fields")

    @classmethod
    def from_mapping(cls, values: dict) -> CatalogConfig:
        """Build from the ``catalog`` section; a key this class does not read is an error."""
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError("Unknown catalog configuration key")
        return cls(**{field.name: values[field.name] for field in fields(cls)})

    @classmethod
    def load(cls, path: str | Path) -> CatalogConfig:
        path = Path(path).resolve()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if type(payload["schema_version"]) is not int or payload["schema_version"] != SCHEMA_VERSION:
                raise ValueError("Unsupported catalog configuration schema")
            return cls.from_mapping(payload["catalog"])
        except (KeyError, TypeError, OSError) as exc:
            raise ValueError("Missing or invalid catalog configuration") from exc


def add_ticker_file_entry(candidates: dict, entry) -> None:
    """Add one member of the SEC ticker file to ``candidates``, one ``{cik, name, tickers}`` per CIK.

    The record of a CIK is created by its first member (the name is that member's title) and
    later members only add their upper-cased ticker, in order of first appearance.
    """
    candidate_cik = str(entry["cik_str"]).zfill(10)
    candidate = candidates.setdefault(candidate_cik, {
        "cik": candidate_cik, "name": str(entry["title"]), "tickers": []
    })
    ticker = str(entry["ticker"]).upper()
    if ticker not in candidate["tickers"]:
        candidate["tickers"].append(ticker)


class SecCatalogSource:
    """Live, uncached SEC submissions metadata, including older history files.

    HTTP is injected so the application can share the worker's persisted SEC
    rate gate and retries. The client must provide ``get(url)`` responses.
    Refresh is atomic: any failed history download leaves the old catalog intact.
    """

    def __init__(self, config: CatalogConfig, http):
        self.config, self.http = config, http

    def _get(self, url):
        response = self.http.get(url)
        response.raise_for_status()
        return response.json()

    def fetch(self, company: str) -> dict:
        selector = _company(company)
        if selector.isdecimal():
            cik = selector
        else:
            entries = self._get(self.config.ticker_url)
            matches = [entry for entry in entries.values()
                       if selector in (str(entry["ticker"]).upper(),
                                       str(entry["title"]).upper())]
            candidates = {}
            for entry in matches:
                add_ticker_file_entry(candidates, entry)
            if not candidates:
                return {"status": "not_found", "reason": "company_not_found",
                        "company": selector}
            if len(candidates) > 1:
                return {"status": "needs_user_choice", "reason": "ambiguous_company",
                        "company": selector,
                        "candidates": [candidates[key] for key in sorted(candidates)]}
            cik = next(iter(candidates))
        payload = self._get(self.config.submissions_url.format(cik=cik))
        if _company(str(payload["cik"])) != cik:
            raise ValueError("SEC submission CIK does not match requested company")
        columns = [payload["filings"]["recent"]]
        for history in payload["filings"]["files"]:
            name = history["name"]
            if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json", name):
                raise ValueError("Invalid SEC history filename")
            columns.append(self._get(self.config.history_url.format(name=name)))
        filings = {}
        for block in columns:
            size = len(block["accessionNumber"])
            for key in ("form", "reportDate", "filingDate", "primaryDocument"):
                if len(block[key]) != size:
                    raise ValueError("Inconsistent SEC submission column lengths")
            for index in range(size):
                if block["form"][index] not in SUPPORTED_FORMS:
                    continue
                accession = validate_accession(block["accessionNumber"][index])
                document = block["primaryDocument"][index]
                if document and ("/" in document or "\\" in document or document in (".", "..")):
                    raise ValueError("Invalid SEC primary document name")
                filing = {
                    "accession": accession, "cik": cik, "company": payload["name"],
                    "form": block["form"][index], "report_date": block["reportDate"][index],
                    "filing_date": block["filingDate"][index], "primary_document": document,
                    "primary_document_url": primary_document_url(
                        self.config.primary_document_url, cik, accession, document,
                    ) if document else None,
                    "original_accession": None, "fiscal_year": None, "fiscal_period": None,
                }
                if accession in filings and filings[accession] != filing:
                    raise ValueError("Conflicting SEC metadata for accession")
                filings[accession] = filing
        return {"cik": cik, "name": payload["name"], "tickers": payload["tickers"],
                "filings": list(filings.values())}


def _validate_filing(row, cik):
    row = dict(row)
    validate_accession(row["accession"])
    if _company(str(row["cik"])) != cik or row["form"] not in SUPPORTED_FORMS:
        raise ValueError("Invalid filing company or unsupported form")
    row["cik"] = cik
    for field in ("report_date", "filing_date"):
        if row[field]:
            if date.fromisoformat(row[field]).isoformat() != row[field]:
                raise ValueError("Dates must use ISO report-date format")
        elif field == "filing_date":
            raise ValueError("Filing date is required")
    if row.get("original_accession"):
        validate_accession(row["original_accession"])
    if row.get("fiscal_year") is not None and (
        isinstance(row["fiscal_year"], bool) or not isinstance(row["fiscal_year"], int)
    ):
        raise ValueError("Fiscal year must be an explicit integer")
    if row.get("fiscal_period") not in (None, "FY", "Q1", "Q2", "Q3", "Q4"):
        raise ValueError("Invalid fiscal period")
    # Whitelist metadata: provider text must never enter catalog responses.
    fields = ("accession", "cik", "company", "form", "report_date", "filing_date",
              "primary_document", "primary_document_url", "original_accession",
              "fiscal_year", "fiscal_period")
    return {field: row.get(field) for field in fields}


def _bundles(filings):
    groups = defaultdict(list)
    unresolved = []
    for row in filings:
        if not row["report_date"]:
            unresolved.append(row)
        else:
            groups[(row["form"].removesuffix("/A"), row["report_date"])].append(row)
    bundles = []
    for (form, report_date), rows in sorted(groups.items()):
        originals = [row for row in rows if not row["form"].endswith("/A")]
        amendments = [row for row in rows if row["form"].endswith("/A")]
        if len(originals) != 1:
            unresolved.extend(rows)
            continue
        original = originals[0]
        ordered = sorted(amendments, key=lambda row: (row["filing_date"], row["accession"]))
        chain = {original["accession"]}
        valid = not original.get("original_accession")
        # Same-day amendments without explicit links have no safe temporal order.
        same_day = defaultdict(list)
        for amendment in ordered:
            same_day[amendment["filing_date"]].append(amendment)
            link = amendment.get("original_accession")
            if amendment["filing_date"] < original["filing_date"] or (link and link not in chain):
                valid = False
            chain.add(amendment["accession"])
        if any(len(items) > 1 and any(not item.get("original_accession") for item in items)
               for items in same_day.values()):
            valid = False
        if not valid:
            unresolved.extend(rows)
            continue
        members = [original, *ordered]
        bundles.append({
            "bundle_id": original["accession"], "original_accession": original["accession"],
            "form": form, "report_date": report_date,
            "fiscal_year": original.get("fiscal_year"),
            "fiscal_period": original.get("fiscal_period"),
            "accessions": [row["accession"] for row in members], "filings": members,
            "amendment_precedence": [row["accession"] for row in reversed(members)],
            "precedence_scope": "overlapping_claims_only",
        })
    return bundles, unresolved
