"""Select filing bundles from the durable pipeline catalog."""

from __future__ import annotations

import time
import uuid

from sec_rag.catalog import _bundles, _company, parse_period, select_fiscal_bundles
from sec_rag.pipeline.job_failure import PRIMARY_DOCUMENT_UNAVAILABLE, stored_failure_code

# A filing's ``processing_state`` is derived from its pipeline jobs, the one record of
# indexing; the catalog's own stored state is never consulted. Words follow the legacy CLI.
STATE_DISCOVERED = "discovered"  # no job yet
STATE_QUEUED = "queued"
STATE_RUNNING = "running"
STATE_INDEXED = "indexed"  # a job published a generation (job status ``ready``)
STATE_FAILED = "failed"
STATE_UNAVAILABLE = "unavailable"  # the newest job found no usable primary document
_JOB_STATUSES = ("queued", "running", "ready", "failed")


class CatalogSearch:
    def __init__(self, store, config, jobs, *, clock=time.time):
        self.store, self.config, self.jobs, self.clock = store, config, jobs, clock

    async def processing_state(self, accession: str) -> str:
        """The state of one filing: indexed when any job published, else the newest job's."""
        jobs = await self.jobs.list_for_accession(accession, _JOB_STATUSES)  # creation order
        if any(job.status == "ready" for job in jobs):
            return STATE_INDEXED
        if not jobs:
            return STATE_DISCOVERED
        newest = jobs[-1]
        if newest.status == "failed":
            unavailable = stored_failure_code(newest.error) == PRIMARY_DOCUMENT_UNAVAILABLE
            return STATE_UNAVAILABLE if unavailable else STATE_FAILED
        return newest.status  # queued or running

    async def search(self, company: str, period: str | None, form: str | None):
        selector = _company(company)
        selected = parse_period(period) if period else None
        latest = selected is not None and selected.latest
        exact = selected.report_date if selected else None
        fiscal = selected is not None and selected.fiscal_year is not None
        record = await self.store.company(selector)
        if record is None:
            return {"status": "refresh_required", "freshness": "missing", "bundles": []}
        filings = await self.store.filings(record["cik"])
        if form:
            filings = [row for row in filings if row["form"].removesuffix("/A") == form.removesuffix("/A")]
        bundles, unresolved = _bundles(filings)
        uncertain_fiscal = False
        if exact:
            bundles = [bundle for bundle in bundles if bundle["report_date"] == exact]
            unresolved = [row for row in unresolved if not row.get("report_date") or row["report_date"] == exact]
        elif fiscal:
            bundles, unresolved, uncertain_fiscal = select_fiscal_bundles(
                bundles, unresolved, selected.fiscal_quarter, selected.fiscal_year
            )
        elif latest and bundles:
            newest = max(bundle["report_date"] for bundle in bundles)
            bundles = [bundle for bundle in bundles if bundle["report_date"] == newest]
            unresolved = [row for row in unresolved if not row.get("report_date") or row["report_date"] >= newest]
        age = self.clock() - record["refreshed"]
        fresh = 0 <= age < self.config.freshness_seconds
        if latest and not fresh:
            status, reason = "refresh_required", "stale_catalog"
        elif unresolved:
            status, reason = "needs_user_choice", "ambiguous_amendment_relationship"
        elif uncertain_fiscal:
            status, reason = "needs_user_choice", "fiscal_period_not_verified"
        elif len(bundles) > 1:
            status, reason = "needs_user_choice", "competing_report_bundles"
        elif not bundles:
            status, reason = ("not_found" if fresh else "refresh_required"), None
        else:
            status, reason = "ok", None
        for bundle in bundles:
            for filing in bundle["filings"]:
                filing["processing_state"] = await self.processing_state(filing["accession"])
        snapshot_id = str(uuid.uuid4())
        await self.store.save({
            "id": snapshot_id, "cik": record["cik"], "revision": record["revision"],
            "created": self.clock(), "recency": latest,
            "selectable": status == "ok" or reason == "competing_report_bundles",
            "bundles": bundles,
        })
        result = {"status": status, "snapshot_id": snapshot_id, "company": record["name"],
                  "cik": record["cik"], "revision": record["revision"], "freshness": "fresh" if fresh else "stale",
                  "bundles": bundles}
        if reason:
            result["reason"] = reason
        return result
