"""Refresh the async pipeline catalog through the shared SEC transport."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

import httpx

from sec_rag.catalog import SecCatalogSource, _bundles, _company, _validate_filing
from sec_rag.fiscal_labels import align_quarters_with_annual_reports, filing_labels
from sec_rag.pipeline.request_budget import RequestPriority
from sec_rag.pipeline.state_stores import CatalogStore


class CatalogRefresher:
    """Fetch SEC submissions and atomically replace one company's catalog."""

    def __init__(self, config, http, store: CatalogStore, clock=time.time) -> None:
        self.config, self.http, self.store, self.clock = config, http, store, clock

    async def refresh(self, company: str) -> dict[str, Any]:
        selector = _company(company)
        refreshed = self.clock()
        responses: dict[str, dict[str, Any]] = {}
        tickers: dict[str, Any] | None = None
        if not selector.isdecimal():
            tickers = await self.http.get_json(
                self.config.ticker_url, priority=RequestPriority.BACKGROUND
            )
            responses[self.config.ticker_url] = tickers
            matches = {str(entry["cik_str"]).zfill(10) for entry in tickers.values()
                       if selector in (str(entry["ticker"]).upper(), str(entry["title"]).upper())}
            cik = next(iter(matches)) if len(matches) == 1 else None
        else:
            cik = selector
        if cik is not None:
            submissions_url = self.config.submissions_url.format(cik=cik)
            payload = await self.http.get_json(submissions_url, priority=RequestPriority.BACKGROUND)
            responses[submissions_url] = payload
            for history in payload["filings"]["files"]:
                history_name = history["name"]
                if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json", history_name):
                    raise ValueError("Invalid SEC history filename")
                url = self.config.history_url.format(name=history_name)
                responses[url] = await self.http.get_json(url, priority=RequestPriority.BACKGROUND)
        source = SecCatalogSource(self.config, _CachedResponses(responses))
        payload = source.fetch(selector)
        if payload.get("status") in ("not_found", "needs_user_choice"):
            return {key: payload[key] for key in ("status", "reason", "company", "candidates") if key in payload}
        cik = _company(str(payload["cik"]))
        companyfacts_url = self.config.companyfacts_url.format(cik=cik)
        try:
            companyfacts = await self.http.get_json(
                companyfacts_url, priority=RequestPriority.BACKGROUND
            )
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
            companyfacts = None
        raw_filings = payload["filings"]
        filings = [_validate_filing(row, cik) for row in raw_filings]
        if companyfacts is not None:
            labels = _fiscal_labels(companyfacts)
            for row in filings:
                label = labels.get(row["accession"])
                if label is None or row["form"].removesuffix("/A") != label[2].removesuffix("/A"):
                    continue
                fiscal_year, fiscal_period, _ = label
                report_date = row.get("report_date")
                if not report_date or abs(int(report_date[:4]) - fiscal_year) > 1:
                    continue
                if row["form"].removesuffix("/A") == "10-K":
                    if fiscal_period != "FY":
                        continue
                    row["fiscal_year"], row["fiscal_period"] = fiscal_year, "FY"
                elif row["form"].removesuffix("/A") == "10-Q" and fiscal_period in {"Q1", "Q2", "Q3"}:
                    row["fiscal_year"], row["fiscal_period"] = fiscal_year, fiscal_period
            align_quarters_with_annual_reports(filings)
        if len({row["accession"] for row in filings}) != len(filings):
            raise ValueError("Duplicate filing accessions")
        bundles, unresolved = _bundles(filings)
        for row in unresolved:
            row["relationship_state"] = "unresolved"
        for bundle in bundles:
            for row in bundle["filings"]:
                row["relationship_state"] = "linked" if row["form"].endswith("/A") else "original"
                if row["form"].endswith("/A") and not row["original_accession"]:
                    row["original_accession"] = bundle["original_accession"]
        revision = str(uuid.uuid4())
        name = payload["name"]
        ticker_aliases = [entry["ticker"] for entry in (tickers or {}).values()
                          if str(entry["cik_str"]).zfill(10) == cik]
        aliases = {_company(value) for value in (selector, cik, name, *payload["tickers"], *ticker_aliases)}
        await self.store.replace_company(cik, name, refreshed, revision, sorted(aliases), filings)
        return {"status": "ok", "cik": cik, "revision": revision,
                "refreshed_at": refreshed, "filing_count": len(filings)}


class _CachedResponses:
    def __init__(self, values: dict[str, dict[str, Any]]) -> None:
        self.values = values

    def get(self, url: str):
        if url not in self.values:
            raise RuntimeError(f"Catalog parser requested an unfetched SEC URL: {url}")
        return _JsonResponse(self.values[url])


def _fiscal_labels(companyfacts: dict[str, Any]) -> dict[str, tuple[int, str, str]]:
    """Return only unique, well-formed SEC fiscal labels by accession."""
    return filing_labels(
        (fact.get("accn"), fact.get("fy"), fact.get("fp"), fact.get("form"))
        for taxonomy in companyfacts.get("facts", {}).values()
        for concept in taxonomy.values()
        for values in concept.get("units", {}).values()
        for fact in values
    )


class _JsonResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload
