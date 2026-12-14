"""``filings search``: a filing's indexing state and the rejection of unparsable selectors.

Each test drives ``Application`` over a real ``Pipeline`` and ``CatalogSearch`` with a
mocked SEC transport (the harness of the incomplete-bundle tests): in-memory stores, and
disposable Postgres and Qdrant when ``SECRAG_PIPELINE_TEST_DATABASE_URL`` and
``QDRANT_URL`` are set.

Expected behaviour, written independently of the code: the host learns which filings and
amendments exist and whether they are indexed; invalid requests are ``invalid_request``,
exit 2; the state words are the ``processing_state`` words documented in ON_DEMAND_CLI.md.
"""

from __future__ import annotations

import io
import json

import pytest

from sec_rag.pipeline.application import InvalidRequest, _validate
from sec_rag.pipeline.transports import cli_main
from tests.test_pipeline_incomplete_bundle import (
    AMENDMENT,
    AMENDMENT_DOCUMENT,
    BACKENDS,
    BUNDLE,
    ORIGINAL,
    SELECTORS,
    _payload,
    _run,
    _run_job,
    harness,
)


async def _states(h, **overrides):
    response = await h.call("filings search", {**SELECTORS, **overrides})
    assert response["status"] == "ok", response
    (bundle,) = response["body"]["bundles"]
    return {filing["accession"]: filing["processing_state"] for filing in bundle["filings"]}


@pytest.mark.parametrize("backend", BACKENDS)
def test_unindexed_filings_are_discovered(backend):
    async def exercise():
        async with harness(backend) as h:
            assert await _states(h) == {ORIGINAL: "discovered", AMENDMENT: "discovered"}

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_filings_indexed_by_a_job_are_indexed(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            response = await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id})
            assert response["status"] == "ready"

            assert await _states(h) == {ORIGINAL: "indexed", AMENDMENT: "indexed"}

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_indexed_filing_does_not_mark_the_other(backend):
    async def exercise():
        async with harness(backend) as h:
            await h.pipeline.submit(f"filing:{ORIGINAL}", await _payload(h.app.catalog, ORIGINAL))
            assert await h.pipeline.run_once("test-worker") is not None

            assert await _states(h) == {ORIGINAL: "indexed", AMENDMENT: "discovered"}

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_failed_job_is_failed(backend):
    async def exercise():
        async with harness(backend) as h:
            h.sec.status[AMENDMENT_DOCUMENT] = 500  # the SEC errs: not a missing document
            operation_id = await h.search()
            response = await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id})
            assert response["status"] == "failed"

            assert await _states(h) == {ORIGINAL: "indexed", AMENDMENT: "failed"}

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_filing_without_a_usable_document_is_unavailable(backend):
    async def exercise():
        async with harness(backend) as h:
            await h.make_amendment_unavailable()

            assert await _states(h) == {ORIGINAL: "discovered", AMENDMENT: "unavailable"}

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_queued_and_running_jobs_are_reported(backend):
    async def exercise():
        async with harness(backend) as h:
            await h.jobs.ensure(f"filing:{ORIGINAL}", await _payload(h.app.catalog, ORIGINAL))
            await h.jobs.ensure(f"filing:{AMENDMENT}", await _payload(h.app.catalog, AMENDMENT))
            assert await _states(h) == {ORIGINAL: "queued", AMENDMENT: "queued"}

            claimed = await h.jobs.claim("test-worker")
            running = claimed.request["accession"]
            other = ({ORIGINAL, AMENDMENT} - {running}).pop()
            assert await _states(h) == {running: "running", other: "queued"}

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_published_generation_wins_over_a_later_failure(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.call("filings index", {"accessions": BUNDLE, "operation_id": operation_id})
            # A job of another fingerprint for the same filing fails after the first published.
            h.sec.status[AMENDMENT_DOCUMENT] = 500
            payload = {**await _payload(h.app.catalog, AMENDMENT), "source_url": "https://x.example/other"}
            job = await h.pipeline.submit(f"filing:{AMENDMENT}:other", payload)
            assert (await _run_job(h.pipeline, job)).status == "failed"

            assert (await _states(h))[AMENDMENT] == "indexed"

    _run(exercise())


BAD_PERIODS = ["bogus", "2024-13-01", "20240930", "2024-9-30", "FY24", "Q5 FY2024", "  FY2024",
               "FY2024; DROP TABLE", "\x07"]
BAD_COMPANIES = ["ACME\x07", "0", "12345678901"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("period", BAD_PERIODS)
def test_unparsable_period_is_invalid_request(backend, period):
    async def exercise():
        async with harness(backend) as h:
            response = await h.call("filings search", {**SELECTORS, "period": period})

            assert response["status"] == "invalid_request"
            assert response["error_class"] == "invalid_request"
            assert period not in response["body"]["message"]
            assert "Traceback" not in json.dumps(response)

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("company", BAD_COMPANIES)
def test_unparsable_company_is_invalid_request(backend, company):
    async def exercise():
        async with harness(backend) as h:
            response = await h.call("filings search", {"company": company, "period": "FY2023"})

            assert response["status"] == "invalid_request"
            assert response["error_class"] == "invalid_request"

    _run(exercise())


@pytest.mark.parametrize("company", BAD_COMPANIES)
def test_catalog_refresh_rejects_an_unparsable_company_before_any_operation(company):
    with pytest.raises(InvalidRequest):
        _validate("catalog refresh", {"company": company, "operation_id": "any"})


@pytest.mark.parametrize("backend", BACKENDS)
def test_unparsable_period_with_an_operation_does_not_touch_the_operation(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()

            rejected = await h.call("filings search", {
                **SELECTORS, "period": "bogus", "operation_id": operation_id})
            assert rejected["status"] == "invalid_request"

            retried = await h.call("filings search", {**SELECTORS, "operation_id": operation_id})
            assert retried["status"] == "ok"

    _run(exercise())


@pytest.mark.parametrize("selectors", [{"period": "bogus"}, {"company": "ACME\x07"}])
def test_cli_exits_2_for_an_unparsable_period_or_company(selectors):
    request = {"company": "AAPL", "period": "FY2023", **selectors}
    output = io.StringIO()

    def no_application():
        raise AssertionError("the request is rejected before the application is built")

    code = cli_main(
        ["filings", "search", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO(json.dumps(request)), stdout=output, stderr=io.StringIO(),
        application_factory=no_application)

    response = json.loads(output.getvalue())
    assert code == 2
    assert response["status"] == response["error_class"] == "invalid_request"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("period", ["latest", "most recent", "2023-09-30", "FY2023", "q4 fy2023"])
def test_valid_period_forms_still_search(backend, period):
    async def exercise():
        async with harness(backend) as h:
            response = await h.call("filings search", {**SELECTORS, "period": period})

            assert response["status"] in {"ok", "needs_user_choice", "not_found"}, response

    _run(exercise())
