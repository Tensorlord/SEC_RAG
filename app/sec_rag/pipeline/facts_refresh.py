"""Load XBRL facts from SEC: of named companies, or of tracked companies with new reports."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from sqlalchemy import func, select

from sec_rag.index.facts_store import Fact, _make_engine, load_facts
from sec_rag.pipeline.request_budget import RequestBudget, RequestPriority


class SecFactsClient(Protocol):
    """Minimal SEC data protocol used by the scheduled facts refresh."""

    async def get_submissions(self, cik: str) -> dict[str, Any]: ...

    async def get_companyfacts(self, cik: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class TrackedCompany:
    cik: str
    ticker: str
    latest_filed: str | None


def tracked_companies(database_url: str | None = None) -> list[TrackedCompany]:
    """Read the tracked company set and latest facts filing date from facts."""
    engine = _make_engine(database_url)
    try:
        query = (
            select(
                Fact.cik,
                func.max(Fact.ticker).label("ticker"),
                func.max(Fact.filed).label("latest_filed"),
            )
            .group_by(Fact.cik)
            .order_by(Fact.cik)
        )
        with engine.connect() as connection:
            return [TrackedCompany(*row) for row in connection.execute(query).all()]
    finally:
        engine.dispose()


async def _await(value):
    return await value if inspect.isawaitable(value) else value


async def refresh_facts(
    client: SecFactsClient,
    budget: RequestBudget | None,
    *,
    companies: list[TrackedCompany] | None = None,
    database_url: str | None = None,
    fact_loader=load_facts,
) -> dict[str, int]:
    """Refresh each facts-tracked CIK only after a new 10-K or 10-Q filing.

    The SEC protocol is injected so its implementation can route every request
    through the shared budget. This job always acquires background priority.
    """
    companies = tracked_companies(database_url) if companies is None else companies
    refreshed: dict[str, int] = {}
    for company in companies:
        if budget is not None:
            await budget.acquire(RequestPriority.BACKGROUND)
        submissions = await _await(client.get_submissions(company.cik))
        recent = submissions.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        filed_dates = recent.get("filingDate", [])
        is_new_annual_or_quarterly = any(
            form in {"10-K", "10-Q"}
            and index < len(filed_dates)
            and filed_dates[index] > (company.latest_filed or "")
            for index, form in enumerate(forms)
        )
        if not is_new_annual_or_quarterly:
            continue
        if budget is not None:
            await budget.acquire(RequestPriority.BACKGROUND)
        companyfacts = await _await(client.get_companyfacts(company.cik))
        refreshed[company.cik] = fact_loader(
            company.cik, company.ticker, companyfacts, database_url=database_url
        )
    return refreshed


async def load_company_facts(
    client: SecFactsClient,
    ciks: Sequence[str],
    *,
    database_url: str | None = None,
    fact_loader=load_facts,
) -> dict[str, int]:
    """Load the facts of the named companies, tracked or not, whatever they filed lately.

    Returns the number of new or changed fact rows by ten-digit CIK. As in the refresh, the
    SEC protocol is injected and routes every request through the shared budget.
    """
    loaded: dict[str, int] = {}
    for cik in (f"{int(value):010d}" for value in ciks):
        submissions = await _await(client.get_submissions(cik))
        ticker = next(iter(submissions.get("tickers") or ()), "")
        companyfacts = await _await(client.get_companyfacts(cik))
        # Parsing and writing a large company takes seconds; the event loop serves others.
        loaded[cik] = await asyncio.to_thread(
            fact_loader, cik, ticker, companyfacts, database_url=database_url)
    return loaded


class _SecHttpFactsClient:
    """Adapt the shared SEC transport to the facts refresh protocol."""

    def __init__(self, http, priority: RequestPriority = RequestPriority.BACKGROUND) -> None:
        self.http = http
        self.priority = priority

    async def get_submissions(self, cik: str) -> dict[str, Any]:
        return await self.http.get_json(
            f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json",
            priority=self.priority,
        )

    async def get_companyfacts(self, cik: str) -> dict[str, Any]:
        return await self.http.get_json(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json",
            priority=self.priority,
        )


async def refresh_facts_from_sec(http, **kwargs) -> dict[str, int]:
    """Run ``refresh_facts`` over SecHttpClient; its permits cover each SEC attempt."""
    return await refresh_facts(_SecHttpFactsClient(http), None, **kwargs)


async def load_company_facts_from_sec(http, ciks: Sequence[str], **kwargs) -> dict[str, int]:
    """``load_company_facts`` through SecHttpClient; its permits cover each SEC attempt."""
    return await load_company_facts(_SecHttpFactsClient(http), ciks, **kwargs)


async def load_published_company_facts(http, cik: str, **kwargs) -> None:
    """Load the facts of one company that a caller is waiting for, at foreground priority.

    SEC answers 404 for a CIK it publishes no facts for; that loads nothing. Any other
    failure is raised.
    """
    client = _SecHttpFactsClient(http, RequestPriority.FOREGROUND)
    try:
        await load_company_facts(client, [cik], **kwargs)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404:
            raise
