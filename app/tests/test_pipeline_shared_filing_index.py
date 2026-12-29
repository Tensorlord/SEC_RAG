"""One indexed generation per filing, whoever asks.

Each test drives ``Application`` over a real ``Pipeline`` with a mocked SEC
transport and a counting fake embedder. The ``memory`` backend uses the
in-memory job store and index; ``real`` uses Postgres and Qdrant when
``SECRAG_PIPELINE_TEST_DATABASE_URL`` and ``QDRANT_URL`` point at disposable
instances.
"""

from __future__ import annotations

import asyncio
import contextlib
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
from sec_rag.pipeline.chunk_index import ChunkRecord, InMemoryChunkIndex
from sec_rag.pipeline.database import create_pipeline_engine
from sec_rag.pipeline.embedder import FakeEmbedder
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

ACCESSION = "0000320193-23-000106"
ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
DOCUMENT_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"
)
HTML = b"""<DOCUMENT>
<TYPE>10-K
<SEQUENCE>1
<FILENAME>aapl-20230930.htm
<TEXT>
<!doctype html><html><head><title>Apple 10-K</title></head>
<body><h1>Form 10-K</h1><h2>Part I</h2><h3>Item 1. Business</h3>
<p>Apple designs, manufactures, and markets smartphones and computers.</p>
<h3>Item 1A. Risk Factors</h3><p>Competition and supply constraints may affect results.</p>
</body></html>
</TEXT>
</DOCUMENT>"""
CHUNK_CHARACTERS = 120
EVIDENCE_LIMIT = 10  # passage limit of the retrieval above; every chunk must fit below it twice over


def _run(awaitable):
    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


class PassThroughReranker:
    async def rerank(self, query, candidates):
        return list(candidates)


class Catalog:
    async def filing(self, accession):
        return {
            "accession": accession, "cik": "0000320193", "form": "10-K",
            "filing_date": "2023-11-03", "primary_document": "aapl-20230930.htm",
            "primary_document_url": DOCUMENT_URL,
        }


class Sec:
    """Mocked SEC transport: records requests and can fail the next ones."""

    def __init__(self):
        self.requests = []
        self.fail_next = 0
        self.delay = 0.0

    async def respond(self, request):
        self.requests.append(str(request.url))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_next:
            self.fail_next -= 1
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=HTML, request=request)


@contextlib.asynccontextmanager
async def harness(backend, *, chunk_characters=CHUNK_CHARACTERS):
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
        index = qdrant = QdrantChunkIndex(qdrant_url, f"shared_filing_{uuid.uuid4().hex}")

    def build_pipeline(characters):
        return Pipeline(
            store=jobs,
            fetcher=PipelineDocumentFetcher(
                PrimaryDocumentFetcher(http, ARCHIVE_URL_TEMPLATE)),
            parser=HtmlFilingParser(ParsingConfig.from_path(
                Path(__file__).parents[1] / "config" / "bulk" / "parsing.json")),
            chunker=fixed_chunker(characters),
            embedder=embedder, index=index, budget=budget,
            config=PipelineConfig(vector_size=2),
        )

    pipeline = build_pipeline(chunk_characters)
    app = Application(
        catalog=Catalog(), catalog_search=None, catalog_refresher=None,
        pipeline=pipeline, worker=pipeline, jobs=jobs, retrieval=retrieval,
        embedder=embedder, index=index, reranker=PassThroughReranker(), facts=None,
        foreground_timeout_seconds=5, poll_interval_seconds=0.01,
        response_reserve_seconds=0, operation_store=state, selection_store=state,
    )
    app.lifecycle = OperationLifecycle(state, state, 60)

    async def operation():
        operation_id, _ = await app.lifecycle.begin(
            {"company": "AAPL", "period": "FY2023", "form": "10-K"},
            {"status": "ok", "bundles": [{"accessions": [ACCESSION]}]},
        )
        return operation_id

    async def call(caller, command, request):
        return await app.execute(command, request, RequestContext(caller, "test", time.time() + 20))

    async def index_as(caller, operation_id=None):
        operation_id = operation_id or await operation()
        response = await call(
            caller, "filings index", {"accessions": [ACCESSION], "operation_id": operation_id})
        return operation_id, response

    async def job_count():
        if engine is None:
            return len(jobs._jobs)
        async with engine.connect() as connection:
            return (await connection.exec_driver_sql("SELECT count(*) FROM pipeline.jobs")).scalar()

    try:
        yield SimpleNamespace(
            sec=sec, embedder=embedder, index=index, jobs=jobs, pipeline=pipeline, app=app,
            operation=operation, call=call, index_as=index_as, job_count=job_count,
            build_pipeline=build_pipeline)
    finally:
        await http.aclose()
        if engine is not None:
            async with engine.begin() as connection:
                await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
            await qdrant._client.delete_collection(qdrant._collection_name)
            await qdrant.close()
            await engine.dispose()


BACKENDS = ["memory", "real"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_second_caller_reuses_the_ready_filing_without_fetching_or_embedding(backend):
    async def exercise():
        async with harness(backend) as h:
            _, first = await h.index_as("caller-a")
            assert first["status"] == "ready"
            job_id = first["body"]["jobs"][0]["job_id"]
            manifest = (await h.jobs.get(uuid.UUID(job_id))).manifest
            chunks = manifest["chunks"]
            assert chunks > 0 and 2 * chunks <= EVIDENCE_LIMIT  # a duplicate generation would show
            assert len(h.sec.requests) == 1 and len(h.embedder.document_calls) == 1
            assert await h.index.count() == chunks

            operation_id, second = await h.index_as("caller-b")

            assert second["status"] == "ready"
            assert second["body"]["jobs"][0]["job_id"] == job_id
            assert (await h.jobs.get(uuid.UUID(job_id))).manifest == manifest
            assert len(h.sec.requests) == 1
            assert len(h.embedder.document_calls) == 1
            assert await h.job_count() == 1
            assert await h.index.count() == chunks  # no second generation
            assert await h.index.count(manifest["generation"]) == chunks

            # Evidence search after the second request returns each chunk once.
            evidence = await h.call("caller-b", "evidence search", {
                "question": "Competition and supply", "accessions": [ACCESSION],
                "operation_id": operation_id})
            assert evidence["status"] == "ok"
            spans = [(item["start"], item["end"]) for item in evidence["body"]["passages"]]
            assert len(spans) == chunks and len(set(spans)) == len(spans)

            # jobs status of the shared job works for both callers through their own operations.
            first_operation = await h.operation()
            _, again = await h.index_as("caller-a", first_operation)
            assert again["body"]["jobs"][0]["job_id"] == job_id
            for caller, op in (("caller-b", operation_id), ("caller-a", first_operation)):
                status = await h.call(caller, "jobs status", {"job_id": job_id, "operation_id": op})
                assert status["status"] == "ready"
                assert status["body"]["manifest"] == manifest

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_concurrent_callers_share_one_job_one_fetch_and_one_embedding_run(backend):
    async def exercise():
        async with harness(backend) as h:
            # Create the collection first: creating a Qdrant collection and its payload
            # indexes takes seconds on some hosts, more than the 5 s foreground wait the
            # second caller gets; the job itself then runs well inside that wait.
            await h.index.initialize(vector_size=2)
            h.sec.delay = 0.1  # the second request arrives while the first job is running
            (_, first), (_, second) = await asyncio.gather(
                h.index_as("caller-a"), h.index_as("caller-b"))

            assert first["status"] == second["status"] == "ready"
            assert first["body"]["jobs"][0]["job_id"] == second["body"]["jobs"][0]["job_id"]
            assert await h.job_count() == 1
            assert len(h.sec.requests) == 1
            assert len(h.embedder.document_calls) == 1
            manifest = (await h.jobs.get(uuid.UUID(first["body"]["jobs"][0]["job_id"]))).manifest
            assert await h.index.count() == manifest["chunks"]

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("retrying_caller", ["caller-a", "caller-b"])
def test_failed_job_is_retried_by_either_caller_and_leaves_one_generation(backend, retrying_caller):
    async def exercise():
        async with harness(backend) as h:
            h.sec.fail_next = 1
            _, failed = await h.index_as("caller-a")
            assert failed["status"] == "failed"
            job_id = failed["body"]["jobs"][0]["job_id"]
            assert (await h.jobs.get(uuid.UUID(job_id))).status == "failed"

            _, retried = await h.index_as(retrying_caller)

            assert retried["status"] == "ready"
            assert retried["body"]["jobs"][0]["job_id"] == job_id
            assert len(h.sec.requests) == 2  # the failed attempt and the retry
            assert await h.job_count() == 1
            manifest = (await h.jobs.get(uuid.UUID(job_id))).manifest
            assert await h.index.count() == manifest["chunks"]

            _, other = await h.index_as("caller-c")  # and then everyone shares it
            assert other["body"]["jobs"][0]["job_id"] == job_id
            assert len(h.sec.requests) == 2 and len(h.embedder.document_calls) == 1

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_job_created_under_the_per_caller_key_is_reused_by_every_caller(backend):
    async def exercise():
        async with harness(backend) as h:
            payload = {
                "accession": ACCESSION, "cik": "0000320193", "form": "10-K", "year": 2023,
                "primary_document": "aapl-20230930.htm", "source_url": DOCUMENT_URL}
            old = await h.jobs.ensure(f"old-caller:{ACCESSION}", payload)
            ready = await h.pipeline.run_once("old-worker")
            assert ready is not None and ready.id == old.id and ready.status == "ready"
            assert len(h.sec.requests) == 1

            _, response = await h.index_as("new-caller")

            assert response["status"] == "ready"
            assert response["body"]["jobs"][0]["job_id"] == str(old.id)
            assert len(h.sec.requests) == 1 and len(h.embedder.document_calls) == 1
            assert await h.job_count() == 1
            assert await h.index.count() == ready.manifest["chunks"]

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_changed_chunking_is_a_different_indexing_input_and_gets_its_own_job(backend):
    async def exercise():
        async with harness(backend) as h:
            _, first = await h.index_as("caller-a")
            other = h.build_pipeline(CHUNK_CHARACTERS * 2)
            payload = {
                "accession": ACCESSION, "cik": "0000320193", "form": "10-K", "year": 2023,
                "primary_document": "aapl-20230930.htm", "source_url": DOCUMENT_URL}

            job = await other.submit(f"filing:{ACCESSION}", payload)

            assert str(job.id) != first["body"]["jobs"][0]["job_id"]
            assert job.status == "queued"

    _run(exercise())


def _noise(generation, text):
    return ChunkRecord(
        generation=generation, accession=ACCESSION, start=0, end=len(text), label="Item 1",
        text=text, vector=(1.0, 0.0), cik="0000320193", form="10-K", year=2023)


async def _claimed_job(h, name):
    """A second job for the same filing, claimed by a worker that has not published."""
    payload = {
        "accession": ACCESSION, "cik": "0000320193", "form": "10-K", "year": 2023,
        "primary_document": "aapl-20230930.htm", "source_url": DOCUMENT_URL, "case": name}
    await h.jobs.ensure(f"{name}:{ACCESSION}", payload)
    job = await h.jobs.claim(f"worker-{name}")
    assert job is not None and job.request["case"] == name
    return job


async def _passage_texts(h, operation_id):
    evidence = await h.call("caller-a", "evidence search", {
        "question": "Competition and supply", "accessions": [ACCESSION],
        "operation_id": operation_id})
    if evidence["status"] == "evidence_absent":
        return []
    assert evidence["status"] == "ok"
    return [item["text"] for item in evidence["body"]["passages"]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_evidence_search_sees_only_the_generation_published_by_the_newest_ready_job(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id, first = await h.index_as("caller-a")
            assert first["status"] == "ready"
            published = (await h.jobs.get(uuid.UUID(first["body"]["jobs"][0]["job_id"]))).manifest
            before = await _passage_texts(h, operation_id)
            assert len(before) == published["chunks"] > 0

            # A failed job's points stay in the index until the filing is submitted again.
            failed = await _claimed_job(h, "failed")
            await h.index.write([_noise(failed.generation, "NOISE failed generation")])
            await h.jobs.fail(failed.id, failed.lease_token, {"type": "RuntimeError"})
            # A running job's points are visible in the index before it publishes.
            running = await _claimed_job(h, "in-flight")
            await h.index.write([_noise(running.generation, "NOISE in-flight generation")])

            assert await _passage_texts(h, operation_id) == before

            # A newer ready job supersedes the first; its generation is the only one searchable.
            newer = await _claimed_job(h, "newer")
            await h.index.write([_noise(newer.generation, "NOISE newer generation")])
            await h.jobs.publish(newer.id, newer.lease_token, {
                "accession": ACCESSION, "generation": newer.generation, "chunks": 1})
            assert await _passage_texts(h, operation_id) == ["NOISE newer generation"]

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_filing_without_a_ready_job_reports_no_evidence_even_when_points_exist(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id = await h.operation()
            await h.index.initialize(vector_size=2)
            running = await _claimed_job(h, "in-flight")
            await h.index.write([_noise(running.generation, "NOISE in-flight generation")])

            assert await _passage_texts(h, operation_id) == []

    _run(exercise())


# --- the index loses data that a ready job published ---


def _payload():
    """The job request ``Application`` builds for the filing."""
    return {
        "accession": ACCESSION, "cik": "0000320193", "form": "10-K", "year": 2023,
        "primary_document": "aapl-20230930.htm", "source_url": DOCUMENT_URL}


async def _job(h, response):
    return await h.jobs.get(uuid.UUID(response["body"]["jobs"][0]["job_id"]))


async def _run_worker_until_idle(h):
    while await h.pipeline.run_once("worker") is not None:
        pass


async def _assert_ready_jobs_are_in_the_index(h, expected_jobs):
    ready = await h.jobs.list_for_accession(ACCESSION, ("ready",))
    assert len(ready) == expected_jobs
    for job in ready:
        assert await h.index.count(job.manifest["generation"]) == job.manifest["chunks"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("points_left", [0, 1], ids=["all_points_lost", "some_points_lost"])
def test_index_rebuilds_a_lost_generation_without_fetching_or_embedding_again(backend, points_left):
    async def exercise():
        async with harness(backend) as h:
            operation_id, first = await h.index_as("caller-a")
            assert first["status"] == "ready"
            published = await _job(h, first)
            lost = published.manifest
            assert lost["chunks"] > 1
            passages = await _passage_texts(h, operation_id)
            await h.index.delete_generation(lost["generation"])
            if points_left:
                await h.index.write([_noise(lost["generation"], "left over")])

            operation_id, again = await h.index_as("caller-a")

            assert again["status"] == "ready"
            rebuilt = await _job(h, again)
            assert rebuilt.id == published.id
            assert rebuilt.manifest["generation"] != lost["generation"]
            assert rebuilt.manifest["chunks"] == lost["chunks"]
            assert await h.index.count(rebuilt.manifest["generation"]) == lost["chunks"]
            assert await h.index.count() == lost["chunks"]  # nothing of the lost one is left
            assert sorted(await _passage_texts(h, operation_id)) == sorted(passages)
            assert len(h.sec.requests) == 1
            assert len(h.embedder.document_calls) == 1
            assert await h.job_count() == 1

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_index_of_a_filing_the_index_still_holds_changes_no_job(backend):
    async def exercise():
        async with harness(backend) as h:
            _, first = await h.index_as("caller-a")
            published = await _job(h, first)

            _, again = await h.index_as("caller-b")

            assert again["status"] == "ready"
            assert await _job(h, again) == published
            assert await h.pipeline.run_once("worker") is None  # nothing was queued

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_index_rebuilds_every_ready_job_of_the_filing_after_the_inputs_were_set_back(backend):
    async def exercise():
        async with harness(backend) as h:
            operation_id, first = await h.index_as("caller-a")
            older = await _job(h, first)
            # Other indexing inputs publish a newer job; then the first inputs are set back.
            other = h.build_pipeline(CHUNK_CHARACTERS * 2)
            await other.submit(f"filing:{ACCESSION}", _payload())
            newer = await other.run_once("worker")
            assert newer.status == "ready" and newer.id != older.id
            for job in (older, newer):
                await h.index.delete_generation(job.manifest["generation"])

            _, again = await h.index_as("caller-a")

            assert again["status"] == "ready"
            assert (await _job(h, again)).id == older.id
            assert await _passage_texts(h, operation_id) != []
            await _run_worker_until_idle(h)
            assert await _passage_texts(h, operation_id) != []
            await _assert_ready_jobs_are_in_the_index(h, expected_jobs=2)
            assert len(h.sec.requests) == 2 and len(h.embedder.document_calls) == 2

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_index_rebuilds_a_lost_newer_job_when_the_job_of_its_inputs_is_not_ready(backend):
    async def exercise():
        async with harness(backend) as h:
            h.sec.fail_next = 1
            operation_id, failed = await h.index_as("caller-a")
            assert failed["status"] == "failed"
            other = h.build_pipeline(CHUNK_CHARACTERS * 2)
            await other.submit(f"filing:{ACCESSION}", _payload())
            newer = await other.run_once("worker")
            assert newer.status == "ready"
            await h.index.delete_generation(newer.manifest["generation"])

            _, again = await h.index_as("caller-a")
            await _run_worker_until_idle(h)

            assert again["status"] == "ready"
            # Evidence search reads the newest ready job, which is the one that was lost.
            assert await _passage_texts(h, operation_id) != []
            await _assert_ready_jobs_are_in_the_index(h, expected_jobs=2)
            assert len(h.embedder.document_calls) == 2  # the lost job was not embedded again

    _run(exercise())


@pytest.mark.parametrize("backend", BACKENDS)
def test_index_with_an_unreachable_index_is_an_internal_error_and_keeps_the_job_ready(backend):
    async def exercise():
        async with harness(backend) as h:
            _, first = await h.index_as("caller-a")
            published = await _job(h, first)

            async def unreachable(generation=None):
                raise ConnectionError("All connection attempts failed")

            h.index.count = unreachable

            _, response = await h.index_as("caller-a")

            assert response["status"] == "internal_error"
            assert await h.jobs.get(published.id) == published

    _run(exercise())


def test_lost_qdrant_collection_is_evidence_absent_until_index_rebuilds_the_filing():
    async def exercise():
        async with harness("real") as h:
            operation_id, first = await h.index_as("caller-a")
            assert first["status"] == "ready"
            passages = await _passage_texts(h, operation_id)
            await h.index._client.delete_collection(h.index._collection_name)

            assert await _passage_texts(h, operation_id) == []  # asserts evidence_absent

            _, again = await h.index_as("caller-a")

            assert again["status"] == "ready"
            assert sorted(await _passage_texts(h, operation_id)) == sorted(passages)
            assert len(h.sec.requests) == 1 and len(h.embedder.document_calls) == 1

    _run(exercise())
