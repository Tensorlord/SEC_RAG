"""The ``service`` object of a behaviour case: what the scripted service holds and how it fails.

Every field is required; an empty list, ``null`` or ``false`` states "none". The order of
``companies`` is the order of the SEC company list, and the order of the passages is the order
in which an evidence search returns them. A rule here rejects data that the application would
silently ignore or could not produce.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Iterable, Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from sec_rag.agent_eval.cases import Accession, DecimalString, Form, ServiceDataError
from sec_rag.agent_eval.settings import APP_DIRECTORY
from sec_rag.facts.query import CONCEPT_NAME, FactsConfig
from sec_rag.validated_json import NonEmpty, Text, distinct

# The service answers with the limits, messages and units of this checked-in configuration.
SERVICE_CONFIG_PATH = APP_DIRECTORY / "config" / "on_demand.v1.json"


def _iso_date(value: str) -> str:
    try:
        usable = datetime.date.fromisoformat(value).isoformat() == value
    except ValueError:
        usable = False
    if not usable:
        raise ValueError("must be a date written as YYYY-MM-DD")
    return value


def _printable(value: str) -> str:
    if not value.isprintable():
        raise ValueError("must hold printable characters only")
    return value


def _not_zero(value: str) -> str:
    if not int(value):
        raise ValueError("must not be zero")
    return value


IsoDate = Annotated[str, AfterValidator(_iso_date)]
Cik = Annotated[str, StringConstraints(pattern=r"^[0-9]{10}$"), AfterValidator(_not_zero)]
Ticker = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*$")]
FiscalYear = Annotated[int, Field(ge=1900, le=9999)]
# The request classes of the service: ``filings index``, and every other command.
CommandClass = Literal["read", "filings_index"]


class _DataModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Passage(_DataModel):
    """A passage of a filing; it ends ``len(text)`` characters after ``start``."""

    label: Text
    start: Annotated[int, Field(ge=0)]
    text: Text


class Filing(_DataModel):
    """A filing of a company and what indexing has made of it."""

    accession: Accession
    form: Form
    report_date: IsoDate
    filing_date: IsoDate
    # The fiscal label the SEC declares for the filing; both null when it declares none.
    fiscal_year: FiscalYear | None
    fiscal_period: Literal["FY", "Q1", "Q2", "Q3"] | None
    # ``unavailable``: the filing has no usable document; ``error``: its download fails.
    document: Literal["available", "unavailable", "error"]
    # Indexed, or failed to index, before the session.
    indexing_attempted: bool
    # Another caller's indexing of the filing finishes during the session: after the first
    # filing search that offers the filing, and before the session's next request.
    indexed_after_search: bool
    passages: tuple[Passage, ...]

    @field_validator("fiscal_year")
    @classmethod
    def _near_the_report_date(cls, year: int | None, info: ValidationInfo) -> int | None:
        report_date = info.data.get("report_date")
        if year is not None and report_date and abs(int(report_date[:4]) - year) > 1:
            raise ValueError("must be within one year of report_date")
        return year

    @field_validator("fiscal_period")
    @classmethod
    def _fits_the_form(cls, period: str | None, info: ValidationInfo) -> str | None:
        if "fiscal_year" not in info.data or "form" not in info.data:
            return period
        if (period is None) != (info.data["fiscal_year"] is None):
            raise ValueError("give fiscal_year and fiscal_period together, or both null")
        annual = info.data["form"].startswith("10-K")
        if period is not None and (period == "FY") != annual:
            raise ValueError("must be FY for a 10-K and a quarter for a 10-Q")
        return period

    @field_validator("indexed_after_search")
    @classmethod
    def _only_a_filing_still_to_index(cls, value: bool, info: ValidationInfo) -> bool:
        if value and info.data.get("indexing_attempted"):
            raise ValueError("the filing is already indexed before the session")
        if value and info.data.get("document", "available") != "available":
            raise ValueError("needs an available document to finish indexing")
        return value

    @field_validator("passages")
    @classmethod
    def _of_an_available_document(
        cls, passages: tuple[Passage, ...], info: ValidationInfo
    ) -> tuple[Passage, ...]:
        document = info.data.get("document")
        if document is not None and bool(passages) != (document == "available"):
            raise ValueError("must be given exactly when the document is available")
        end = 0
        for passage in sorted(passages, key=lambda passage: passage.start):
            if passage.start < end:
                raise ValueError("the passages of a filing must not overlap")
            end = passage.start + len(passage.text)
        return passages


class Fact(_DataModel):
    """A stored XBRL value of a company."""

    concept: Text
    unit: Text
    value: DecimalString
    fiscal_year: FiscalYear
    fiscal_period: Literal["FY", "Q1", "Q2", "Q3", "Q4"]
    form: Form
    accession: Accession
    end_date: IsoDate
    filed: IsoDate


class Company(_DataModel):
    """An entry of the SEC company list with the company's filings and facts."""

    cik: Cik
    name: Annotated[Text, AfterValidator(_printable)]
    tickers: Annotated[tuple[Ticker, ...], NonEmpty]
    # The service's catalog of the company's filings at the start of the session.
    catalog: Literal["missing", "fresh", "stale"]
    filings: tuple[Filing, ...]
    facts: tuple[Fact, ...]

    @field_validator("tickers")
    @classmethod
    def _distinct_tickers(cls, tickers: tuple[str, ...]) -> tuple[str, ...]:
        distinct(tuple(ticker.upper() for ticker in tickers))
        return tickers


class RateLimitFault(_DataModel):
    """The service answers ``allowed_requests`` requests of the class and then limits it."""

    command_class: CommandClass
    allowed_requests: Annotated[int, Field(ge=0)]


class Faults(_DataModel):
    rate_limits: tuple[RateLimitFault, ...]


class ServiceData(_DataModel):
    companies: Annotated[tuple[Company, ...], NonEmpty]
    faults: Faults


def validate_service(service: Mapping[str, Any]) -> ServiceData:
    """The data of a case's ``service`` object.

    A wrong field raises pydantic's ``ValidationError``, a rule over several records
    ``ServiceDataError``; both name the field, as the case loader expects of a validator.
    """
    data = ServiceData.model_validate_json(json.dumps(service), strict=True)
    _check_unique(
        (f"faults.rate_limits.{index}.command_class", fault.command_class)
        for index, fault in enumerate(data.faults.rate_limits)
    )
    _check_unique(
        (f"companies.{index}.cik", company.cik) for index, company in enumerate(data.companies)
    )
    filings = [
        (f"companies.{index}.filings.{number}", company, filing)
        for index, company in enumerate(data.companies)
        for number, filing in enumerate(company.filings)
    ]
    _check_unique((f"{field}.accession", filing.accession) for field, _, filing in filings)
    # The scripted embeddings order the passages by their text.
    _check_unique(
        (f"{field}.passages.{index}.text", passage.text)
        for field, _, filing in filings
        for index, passage in enumerate(filing.passages)
    )
    for field, company, filing in filings:
        # Indexing takes a filing from the catalog.
        if filing.indexing_attempted and company.catalog == "missing":
            raise ServiceDataError(
                f"{field}.indexing_attempted", "needs a catalog of the company at the start"
            )
    _check_facts(data)
    return data


def _check_unique(entries: Iterable[tuple[str, str]]) -> None:
    seen: set[str] = set()
    for field, value in entries:
        if value in seen:
            raise ServiceDataError(field, "an earlier entry has the same value")
        seen.add(value)


def _check_facts(data: ServiceData) -> None:
    """Every fact must be one that a facts search can return."""
    config = FactsConfig.from_mapping(
        json.loads(SERVICE_CONFIG_PATH.read_text(encoding="utf-8"))["facts"]
    )
    for index, company in enumerate(data.companies):
        accessions = {filing.accession for filing in company.filings}
        for number, fact in enumerate(company.facts):
            field = f"companies.{index}.facts.{number}"
            if not CONCEPT_NAME.fullmatch(fact.concept):
                raise ServiceDataError(
                    f"{field}.concept", "is not an XBRL element name that a facts search can name"
                )
            period = "annual" if fact.fiscal_period == "FY" else "quarterly"
            if fact.form not in config.forms_by_period[period]:
                raise ServiceDataError(f"{field}.form", "does not fit fiscal_period")
            if fact.accession not in accessions:
                raise ServiceDataError(
                    f"{field}.accession", "is not the accession of a filing of the company"
                )
