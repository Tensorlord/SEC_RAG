"""Incomplete amendment bundles and the host's original-only choice.

Each test drives ``Application`` over a real ``Pipeline`` and ``CatalogSearch`` with a
mocked SEC transport. The ``memory`` backend uses in-memory stores; ``real`` uses
Postgres and Qdrant when ``SECRAG_PIPELINE_TEST_DATABASE_URL`` and ``QDRANT_URL`` point
at disposable instances.

Expected behaviour: an amendment known to be unavailable makes the bundle incomplete and
the host is offered the original alone; only that offer, answered with
``original_only_confirmed``, narrows the scope, and the narrowing is disclosed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
import time
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from sec_rag.bulk.parsing import ParsingConfig
from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.catalog_search import CatalogSearch
from sec_rag.pipeline.chunk_index import InMemoryChunkIndex
from sec_rag.pipeline.chunker import CharacterChunker
from sec_rag.pipeline.database import create_pipeline_engine
from sec_rag.pipeline.embedder import FakeEmbedder
from sec_rag.pipeline.job_payload import PRIMARY_DOCUMENT_FIELD
from sec_rag.pipeline.job_store import FakeJobStore, PostgresJobStore
from sec_rag.pipeline.operation_lifecycle import OperationLifecycle
from sec_rag.pipeline.parser import HtmlFilingParser
from sec_rag.pipeline.request_budget import FakeRequestBudget
from sec_rag.pipeline.retrieval import search_evidence
from sec_rag.pipeline.sec_http import PipelineDocumentFetcher, PrimaryDocumentFetcher, SecHttpClient
from sec_rag.pipeline.state_stores import MemoryStateStores, PostgresStateStores
from sec_rag.pipeline.worker import Pipeline, PipelineConfig
from tests.chunker_builders import fixed_chunker

# One evidence query as the service ran it before its retrieval parameters were configurable.
retrieval = partial(search_evidence, candidate_pool=10, passage_limit=10, lexical=False)

CIK = "0000320193"
ORIGINAL = "0000320193-23-000106"
AMENDMENT = "0000320193-24-000010"
BUNDLE = [ORIGINAL, AMENDMENT]
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/320193"
ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
DOCUMENTS = {"aapl-20230930.htm": "Original", "aapl-20230930a.htm": "Amendment"}
AMENDMENT_DOCUMENT = "aapl-20230930a.htm"
SELECTORS = {"company": "AAPL", "period": "2023-09-30", "form": "10-K"}


def _document(label):
    return f"""<DOCUMENT>
<TYPE>10-K
<SEQUENCE>1
<FILENAME>{label}.htm
<TEXT>
<!doctype html><html><head><title>{label}</title></head>
<body><h1>Form 10-K</h1><h2>Part I</h2><h3>Item 1. Business</h3>
<p>{label} filing describes smartphones and computers.</p>
<h3>Item 1A. Risk Factors</h3><p>{label} filing warns about supply constraints.</p>
</body></html>
</TEXT>
</DOCUMENT>""".encode()


def _run(awaitable):
    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


class PassThroughReranker:
    async def rerank(self, query, candidates):
        return list(candidates)


class Sec:
    """Mocked SEC archive: answers per document, 404 where the filing has none."""

    def __init__(self):
        self.requests = []
        self.status = {}  # document name -> forced status code (404: the filing has none)

    async def respond(self, request):
        self.requests.append(str(request.url))
        name = str(request.url).rsplit("/", 1)[-1]
        forced = self.status.get(name)
        if forced:
            return httpx.Response(forced, request=request)
        return httpx.Response(200, content=_document(DOCUMENTS[name]), request=request)

    def fetched(self, document):
        return sum(url.endswith("/" + document) for url in self.requests)


def _filings():
    def row(accession, form, filing_date, document, **extra):
        url = f"{ARCHIVE}/320193/{accession.replace('-', '')}/{document}"
        return {"cik": CIK, "report_date": "2023-09-30", "accession": accession, "form": form,
                "filing_date": filing_date, "primary_document": document,
                "primary_document_url": url, **extra}

    return [
        row(ORIGINAL, "10-K", "2023-11-03", "aapl-20230930.htm"),
        row(AMENDMENT, "10-K/A", "2024-01-15", AMENDMENT_DOCUMENT, original_accession=ORIGINAL),
    ]


@contextlib.asynccontextmanager
async def harness(backend):
    sec = Sec()
    budget = FakeRequestBudget(total_rate=10, foreground_share=5)
    http = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=0,
        transport=httpx.MockTransport(sec.respond), user_agent="Pipeline test test@example.com",
    )
    embedder = FakeEmbedder(dimensions=2)
    engine = qdrant = None
    if backend == "memory":
        jobs, state, index = FakeJobStore(), MemoryStateStores(), InMemoryChunkIndex()
    else:
        database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
        qdrant_url = os.environ.get("QDRANT_URL")
        if not database_url or not qdrant_url:
            pytest.skip("set disposable PostgreSQL and Qdrant endpoints")
        from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex

        engine = create_pipeline_engine(database_url)
        async with engine.begin() as connection:
            await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
        jobs, state = PostgresJobStore(engine), PostgresStateStores(engine)
        index = qdrant = QdrantChunkIndex(qdrant_url, f"incomplete_bundle_{uuid.uuid4().hex}")
    await state.replace_company(CIK, "Apple Inc.", time.time(), "r1", ["AAPL"], _filings())
    pipeline = Pipeline(
        store=jobs,
        fetcher=PipelineDocumentFetcher(PrimaryDocumentFetcher(http, ARCHIVE_URL_TEMPLATE)),
        parser=HtmlFilingParser(ParsingConfig.from_path(
            Path(__file__).parents[1] / "config" / "bulk" / "parsing.json")),
        chunker=fixed_chunker(120), embedder=embedder, index=index,
        budget=budget, config=PipelineConfig(vector_size=2),
    )
    app = Application(
        catalog=state, catalog_search=CatalogSearch(state, SimpleNamespace(freshness_seconds=3600), jobs),
        catalog_refresher=None, pipeline=pipeline, worker=pipeline, jobs=jobs,
        retrieval=retrieval, embedder=embedder, index=index, reranker=PassThroughReranker(),
        facts=None, foreground_timeout_seconds=5, poll_interval_seconds=0.01,
        response_reserve_seconds=0, operation_store=state, selection_store=state,
    )
    app.lifecycle = OperationLifecycle(state, state, 60)

    async def call(command, request):
        return await app.execute(command, request, RequestContext("caller", "test", time.time() + 20))

    async def search():
        response = await call("filings search", SELECTORS)
        assert response["status"] == "ok", response
        assert [bundle["accessions"] for bundle in response["body"]["bundles"]] == [BUNDLE]
        return response["body"]["operation_id"]

    async def make_amendment_unavailable():
        """What a worker leaves behind after the amendment's document was not found."""
        sec.status[AMENDMENT_DOCUMENT] = 404
        job = await pipeline.submit(f"filing:{AMENDMENT}", await _payload(state, AMENDMENT))
        assert (await _run_job(pipeline, job)).error == {"code": "primary_document_unavailable"}
        sec.status.clear()

    async def passages(operation_id, accessions):
        response = await call("evidence search", {
            "question": "filing describes smartphones", "accessions": accessions,
            "operation_id": operation_id})
        return response, sorted({item["accession"] for item in response["body"].get("passages", [])})

    try:
        yield SimpleNamespace(
            sec=sec, jobs=jobs, index=index, app=app, call=call, search=search, passages=passages,
            make_amendment_unavailable=make_amendment_unavailable, pipeline=pipeline,
            ready_accessions=lambda: _ready_accessions(jobs))
    finally:
        await http.aclose()
        if engine is not None:
            async with engine.begin() as connection:
                await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
            await qdrant._client.delete_collection(qdrant._collection_name)
            await qdrant.close()
            await engine.dispose()


async def _payload(state, accession):
    """The job request ``Application`` builds for a filing, so both share one job."""
    filing = await state.filing(accession)
    return {"accession": accession, "cik": CIK, "form": filing["form"],
            "year": int(filing["filing_date"][:4]), PRIMARY_DOCUMENT_FIELD: filing["primary_document"],
            "source_url": filing.get("primary_document_url")}


async def _run_job(pipeline, job):
    with contextlib.suppress(Exception):  # a failing job is recorded before it is raised
        await pipeline.run_once("test-worker")
    return await pipeline.store.get(job.id)


async def _ready_accessions(jobs):
    ready = []
    for accession in BUNDLE:
        if await jobs.list_for_accession(accession, ("ready",)):
            ready.append(accession)
    return ready


BACKENDS = ["memory", "real"]


def _offer_is_for_original_only(response):
    body = response["body"]
    assert response["status"] == "needs_user_choice"
    assert body["reason"] == "bundle_incomplete"
    assert body["bundle_status"] == "bundle_incomplete"
    assert body["original_accessions"] == [ORIGINAL]
    assert body["excluded_accessions"] == [AMENDMENT]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("command", ["filings index", "evidence search"])
def test_known_unavailable_amendment_offers_the_original_without_running_anything(backend, command):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()
            requests = list(h.sec.requests)

            request = {"accessions": BUNDLE, "operation_id": operation_id}
            if command == "evidence search":
                request["question"] = "filing describes smartphones"
            response = await h.call(command, request)

            _offer_is_for_original_only(response)
            assert h.sec.requests == requests  # nothing was fetched for the offer
            assert await h.jobs.list_for_accession(ORIGINAL, ("queued", "running", "ready")) == []

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_unavailable_amendment_found_while_indexing_offers_the_original(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            h.sec.status[AMENDMENT_DOCUMENT] = 404

            response = await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id})

            _offer_is_for_original_only(response)  # the amendment's 404 became the offer
            assert h.sec.fetched(AMENDMENT_DOCUMENT) == 1

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_amendment_without_indexable_text_counts_as_unavailable(backend):
    class NoTextInAmendment(CharacterChunker):
        def chunk(self, parsed):
            return [] if parsed.accession == AMENDMENT else super().chunk(parsed)

    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            h.pipeline.chunker = NoTextInAmendment(
                max_characters=120, overlap_characters=0, boundary="fixed", boundary_window_characters=1)

            response = await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id})

            _offer_is_for_original_only(response)

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_confirmed_original_only_indexes_and_searches_only_the_original(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()
            _offer_is_for_original_only(await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id}))
            fetched_before = h.sec.fetched(AMENDMENT_DOCUMENT)

            confirmed = await h.call("filings index", {
                "accessions": [ORIGINAL], "operation_id": operation_id,
                "original_only_confirmed": True})

            assert confirmed["status"] == "ready"
            assert confirmed["body"]["excluded_accessions"] == [AMENDMENT]
            assert confirmed["body"]["scope"] == "original_only"
            assert [job["accession"] for job in confirmed["body"]["jobs"]] == [ORIGINAL]
            assert await h.ready_accessions() == [ORIGINAL]
            assert h.sec.fetched(AMENDMENT_DOCUMENT) == fetched_before  # never fetched again

            # The confirmation persists for the operation: no flag is needed again.
            evidence, accessions = await h.passages(operation_id, [ORIGINAL])
            assert evidence["status"] == "ok"
            assert accessions == [ORIGINAL]
            assert evidence["body"]["excluded_accessions"] == [AMENDMENT]
            assert evidence["body"]["scope"] == "original_only"

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_original_alone_without_confirmation_is_bundle_incomplete(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()

            for command, extra in (("filings index", {}), ("evidence search", {"question": "q"})):
                response = await h.call(command, {
                    "accessions": [ORIGINAL], "operation_id": operation_id, **extra})
                assert response["status"] == "bundle_incomplete"
                assert response["body"]["reason"] == "select_complete_bundle"
            assert await h.ready_accessions() == []

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_confirmation_without_a_prior_offer_is_invalid(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()
            request = {"accessions": [ORIGINAL], "operation_id": operation_id,
                       "original_only_confirmed": True}

            never_offered = await h.call("filings index", request)
            assert never_offered["status"] == "invalid_request"

            _offer_is_for_original_only(await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id}))
            # The offer is for the original alone: confirming the whole bundle is not it.
            whole = await h.call("filings index", {
                "accessions": BUNDLE, "operation_id": operation_id, "original_only_confirmed": True})
            assert whole["status"] == "invalid_request"
            assert await h.ready_accessions() == []

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_confirmation_needs_the_operation_to_wait_for_the_choice(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()
            _offer_is_for_original_only(await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id}))
            # Any call resumes the paused operation; the offer no longer waits for an answer.
            resumed = await h.call("evidence search", {
                "question": "q", "accessions": [ORIGINAL], "operation_id": operation_id})
            assert resumed["status"] == "bundle_incomplete"

            response = await h.call("filings index", {
                "accessions": [ORIGINAL], "operation_id": operation_id,
                "original_only_confirmed": True})

            assert response["status"] == "invalid_request"

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_confirmation_is_refused_once_the_amendment_is_no_longer_unavailable(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()
            _offer_is_for_original_only(await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id}))
            # The amendment's document is served again and its job is attempted again.
            job = await h.pipeline.submit(
                f"filing:{AMENDMENT}", await _payload(h.app.catalog, AMENDMENT))
            assert (await _run_job(h.pipeline, job)).status == "ready"

            response = await h.call("filings index", {
                "accessions": [ORIGINAL], "operation_id": operation_id,
                "original_only_confirmed": True})

            assert response["status"] == "bundle_incomplete"
            assert response["body"]["reason"] == "select_complete_bundle"

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_original_only_confirmed_false_withdraws_the_confirmation(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            await h.make_amendment_unavailable()
            _offer_is_for_original_only(await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id}))
            request = {"accessions": [ORIGINAL], "operation_id": operation_id}
            assert (await h.call("filings index", {**request, "original_only_confirmed": True})
                    )["status"] == "ready"

            withdrawn = await h.call(
                "filings index", {**request, "original_only_confirmed": False})

            assert withdrawn["status"] == "bundle_incomplete"

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_failed_amendment_that_is_not_unavailable_is_not_a_reason_to_drop_it(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()
            h.sec.status[AMENDMENT_DOCUMENT] = 503  # transient: not "no document"

            response = await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id})

            assert response["status"] == "failed"
            assert "original_accessions" not in response["body"]
            # No offer exists, so the host cannot narrow the scope.
            narrowed = await h.call("filings index", {
                "accessions": [ORIGINAL], "operation_id": operation_id,
                "original_only_confirmed": True})
            assert narrowed["status"] == "invalid_request"

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_complete_bundle_is_indexed_and_searched_as_before(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.search()

            indexed = await h.call(
                "filings index", {"accessions": BUNDLE, "operation_id": operation_id})
            evidence, accessions = await h.passages(operation_id, BUNDLE)

            assert indexed["status"] == "ready"
            assert "excluded_accessions" not in indexed["body"]
            assert evidence["status"] == "ok" and accessions == BUNDLE

    _run(exercise())


@pytest.mark.parametrize("command, payload", [
    ("filings search", {"company": "AAPL"}),
    ("jobs status", {"job_id": str(uuid.uuid4()), "operation_id": "x"}),
    ("catalog refresh", {"company": "AAPL", "operation_id": "x"}),
])
def test_original_only_confirmed_belongs_to_index_and_evidence_commands_only(command, payload):
    async def exercise():
        async with harness("memory") as h:
            response = await h.call(command, {**payload, "original_only_confirmed": True})
            assert response["status"] == "invalid_request"

    _run(exercise())


@pytest.mark.parametrize("value", ["true", 1, None])
def test_original_only_confirmed_must_be_boolean(value):
    async def exercise():
        async with harness("memory") as h:
            operation_id = await h.search()
            response = await h.call("filings index", {
                "accessions": [ORIGINAL], "operation_id": operation_id,
                "original_only_confirmed": value})
            assert response["status"] == "invalid_request"

    _run(exercise())


def test_unexpected_exception_is_logged_once_and_the_response_stays_generic(caplog):
    CREDENTIAL = "Authorization: Bearer s3cr3t-token"

    class Exploding:
        async def __call__(self, *args, **kwargs):
            raise RuntimeError("vector store down " + CREDENTIAL)

    async def exercise():
        async with harness("memory") as h:
            h.app.retrieval = Exploding()
            operation_id = await h.search()
            with caplog.at_level(logging.DEBUG, logger="sec_rag"):
                return await h.call("evidence search", {
                    "question": "q", "accessions": BUNDLE, "operation_id": operation_id})

    response = _run(exercise())

    assert response["status"] == "internal_error"
    assert response["error_class"] == "internal_error"
    assert "vector store" not in str(response) and "s3cr3t" not in str(response)
    records = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(records) == 1
    # The exception message goes only to the operator log, whole: no pattern decides
    # which part of it is safe. The record carries the command, the exception and its traceback.
    logged = logging.Formatter().format(records[0])
    assert "evidence search" in logged and "RuntimeError: vector store down " + CREDENTIAL in logged
    assert "in __call__" in logged or "_dispatch" in logged  # where it happened
