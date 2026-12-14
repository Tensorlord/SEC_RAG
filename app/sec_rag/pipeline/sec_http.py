"""Budgeted asynchronous HTTP access to SEC resources."""

from __future__ import annotations

import asyncio
import email.utils
import os
import random
import re
from datetime import UTC, datetime
from typing import Protocol

import httpx

from sec_rag.catalog import primary_document_url
from sec_rag.pipeline.job_payload import ALTERNATE_PRIMARY_DOCUMENT_FIELD, PRIMARY_DOCUMENT_FIELD
from sec_rag.pipeline.request_budget import RequestBudget, RequestPriority
from sec_rag.pipeline.stage_events import record_sec_request

_RETRYABLE_STATUS = frozenset((429, 500, 502, 503, 504))
_MAX_BACKOFF_SECONDS = 30.0
# Retry policy of the SEC client composed by the runtime.
SEC_RETRY_ATTEMPTS = 5
SEC_RETRY_BACKOFF_SECONDS = 2.0


class PrimaryDocumentUnavailable(RuntimeError):
    """The selected filing has no usable primary document."""


class SecHttp(Protocol):
    """Small interface for catalog, filing and companyfacts consumers."""

    async def get(self, url: str, *, priority: RequestPriority) -> httpx.Response: ...

    async def get_json(self, url: str, *, priority: RequestPriority) -> dict: ...


class SecHttpClient:
    """One SEC transport; every HTTP attempt, including retries, uses the budget."""

    def __init__(
        self,
        budget: RequestBudget,
        *,
        timeout_seconds: float,
        retry_attempts: int,
        retry_backoff_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep=asyncio.sleep,
        uniform=random.uniform,
        user_agent: str | None = None,
    ) -> None:
        if timeout_seconds <= 0 or retry_backoff_seconds < 0 or retry_attempts < 1:
            raise ValueError("Invalid SEC HTTP policy")
        identity = (user_agent if user_agent is not None else os.environ.get("SEC_USER_AGENT", "")).strip()
        if not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", identity):
            raise ValueError("SEC_USER_AGENT must contain a contact email")
        self.budget = budget
        self.retry_attempts = retry_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self.sleep = sleep
        self.uniform = uniform
        self._client_options = {
            "headers": {"User-Agent": identity}, "timeout": timeout_seconds,
            "transport": transport, "follow_redirects": False,
        }
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        # Building the client loads the CA bundle, so it waits for the first request.
        if self._client is None:
            self._client = httpx.AsyncClient(**self._client_options)
        return self._client

    async def get(self, url: str, *, priority: RequestPriority) -> httpx.Response:
        host = httpx.URL(url).host
        if httpx.URL(url).scheme != "https" or not (host == "sec.gov" or host.endswith(".sec.gov")):
            raise ValueError("SEC requests must target an HTTPS SEC host")
        for attempt in range(self.retry_attempts):
            await self.budget.acquire(priority)
            record_sec_request()
            try:
                response = await self.client.get(url)
            except httpx.TransportError:
                if attempt + 1 == self.retry_attempts:
                    raise
            else:
                if response.status_code not in _RETRYABLE_STATUS:
                    return response
                if attempt + 1 == self.retry_attempts:
                    await response.aclose()
                    response.raise_for_status()
                    return response
                await response.aclose()
                delay = self._retry_after(response)
                if delay is None:
                    ceiling = min(_MAX_BACKOFF_SECONDS,
                                  self.retry_backoff_seconds * (2 ** attempt))
                    delay = self.uniform(0.0, ceiling)
                await self.sleep(delay)
                continue

            ceiling = min(_MAX_BACKOFF_SECONDS,
                          self.retry_backoff_seconds * (2 ** attempt))
            await self.sleep(self.uniform(0.0, ceiling))
        raise RuntimeError("SEC retries exhausted")

    async def get_json(self, url: str, *, priority: RequestPriority) -> dict:
        response = await self.get(url, priority=priority)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        value = response.headers.get("Retry-After")
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                return max(0.0, (when - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class PrimaryDocumentFetcher:
    """Fetch one catalog-selected primary document through the shared budget."""

    def __init__(self, http: SecHttp, primary_document_url_template: str) -> None:
        self.http = http
        self.primary_document_url_template = primary_document_url_template

    async def fetch(self, filing: dict, *, priority: RequestPriority) -> str:
        accession = filing["accession"]
        if not isinstance(accession, str) or not re.fullmatch(
            r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession
        ):
            raise ValueError("Invalid SEC accession")
        cik = filing["cik"]
        document = filing.get(PRIMARY_DOCUMENT_FIELD, filing.get(ALTERNATE_PRIMARY_DOCUMENT_FIELD))
        if not isinstance(cik, str) or not re.fullmatch(r"\d{1,10}", cik):
            raise ValueError("Invalid SEC CIK")
        if not isinstance(document, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", document) or document in {".", ".."}:
            raise PrimaryDocumentUnavailable("No valid primary document in SEC catalog")
        url = primary_document_url(self.primary_document_url_template, cik, accession, document)
        response = await self.http.get(url, priority=priority)
        if response.status_code in (404, 410):
            raise PrimaryDocumentUnavailable("Primary filing document is unavailable")
        response.raise_for_status()
        if not response.text.strip():
            raise PrimaryDocumentUnavailable("Empty primary filing document")
        return response.text


class PipelineDocumentFetcher:
    """Adapt the SEC document capability to the pipeline worker's fetch port.

    The worker supplies its shared budget for compatibility with its fetch port;
    the bound SecHttpClient owns the actual per-attempt acquisitions.
    """

    def __init__(self, fetcher: PrimaryDocumentFetcher) -> None:
        self.fetcher = fetcher

    async def fetch(self, request: dict, budget: RequestBudget) -> tuple[bytes, dict]:
        del budget  # The fetcher's SecHttpClient is already bound to this budget.
        text = await self.fetcher.fetch(request, priority=RequestPriority.BACKGROUND)
        return text.encode("utf-8"), request


def build_request_budget(engine, config: dict) -> RequestBudget:
    """Bind operator-selected limits when composing the SEC runtime."""
    from sec_rag.pipeline.request_budget import PostgresRequestBudget

    return PostgresRequestBudget(
        engine,
        total_rate=config["sec_total_rate"],
        foreground_share=config["sec_foreground_share"],
    )
