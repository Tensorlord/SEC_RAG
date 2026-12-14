"""A failed job shows callers one fixed error code; the exception detail goes to the operator log.

The required behaviour: a failed job exposes to callers only a fixed error code from a closed set
and the operation identifiers; the exception message goes only to the operator log. No regular
expression decides what part of free text is safe.

The codes below are the documented closed set (client/skills/sec-rag/references/commands.md), written
here independently of the code under test.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

import pytest

from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.chunk_index import InMemoryChunkIndex
from sec_rag.pipeline.embedder import EmbeddingError, FakeEmbedder
from sec_rag.pipeline.job_store import FakeJobStore, LeaseLost
from sec_rag.pipeline.operation_lifecycle import OperationLifecycle
from sec_rag.pipeline.parser import FilingSection, ParsedFiling
from sec_rag.pipeline.sec_http import PrimaryDocumentUnavailable
from sec_rag.pipeline.state_stores import MemoryStateStores
from sec_rag.pipeline.worker import MAX_LEASE_RECLAIMS, Pipeline, PipelineConfig
from tests.chunker_builders import fixed_chunker

ACCESSION = "0000000001-26-000001"
CALLER = "opaque-caller"
# An infrastructure failure whose text names a database URL, host, port, user and password.
DATABASE_FAILURE = (
    "connection to postgresql+psycopg://sec_user:devsecret@db.internal.example:5432/sec_rag "
    "failed: FATAL password authentication failed for user \"sec_user\""
)
DATABASE_FAILURE_PARTS = ("postgresql", "sec_user", "devsecret", "db.internal.example", "5432",
                          "sec_rag", "password", "FATAL")


# --- A real filing pipeline whose stages can fail ------------------------------------------------


class Fetcher:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error

    async def fetch(self, request: dict[str, Any], budget: Any) -> tuple[bytes, dict[str, Any]]:
        if self.error is not None:
            raise self.error
        return b"Item 1 business text", request


class Parser:
    def parse(self, raw: bytes, metadata: dict[str, Any]) -> ParsedFiling:
        source = raw.decode()
        return ParsedFiling(metadata["accession"], source, (FilingSection("Item 1", 0, len(source)),),
                            metadata)


class FailingEmbedder(FakeEmbedder):
    async def embed_documents(self, texts):
        raise EmbeddingError("Embedding provider request failed")


class LeaseLosingStore(FakeJobStore):
    async def update_progress(self, *args: Any, **kwargs: Any):
        raise LeaseLost("lease for job is no longer valid")


class UnverifiedIndex(InMemoryChunkIndex):
    async def verify(self, generation: str, *, expected_count: int) -> bool:
        return False


class FailingIndex(InMemoryChunkIndex):
    async def write(self, chunks: Any) -> None:
        raise RuntimeError(DATABASE_FAILURE)


def _pipeline(store: FakeJobStore, *, fetcher: Fetcher | None = None, embedder: Any = None,
              index: InMemoryChunkIndex | None = None) -> Pipeline:
    return Pipeline(
        store=store, fetcher=fetcher or Fetcher(), parser=Parser(),
        chunker=fixed_chunker(200), embedder=embedder or FakeEmbedder(dimensions=2),
        index=index or InMemoryChunkIndex(), budget=object(),
        config=PipelineConfig(vector_size=2, lease_seconds=2),
    )


# --- The application in front of it -------------------------------------------------------------


class Catalog:
    async def filing(self, accession: str) -> dict[str, Any]:
        return {"accession": accession, "cik": "1", "form": "10-K", "filing_date": "2026-01-01",
                "primary_document": "report.htm"}


class CatalogSearch:
    async def search(self, company, period, form):
        return {"status": "ok", "company": company, "bundles": [{"accessions": [ACCESSION]}]}


def _application(store: FakeJobStore, pipeline: Pipeline) -> Application:
    state = MemoryStateStores()
    app = Application(catalog=Catalog(), catalog_search=CatalogSearch(), catalog_refresher=None,
                      pipeline=pipeline, worker=pipeline, jobs=store, retrieval=None,
                      embedder=None, index=None, reranker=None, facts=None,
                      foreground_timeout_seconds=5, poll_interval_seconds=0.01,
                      response_reserve_seconds=0, operation_store=state, selection_store=state)
    app.lifecycle = OperationLifecycle(state, state, 60)
    return app


async def _call(app: Application, command: str, request: dict[str, Any]) -> dict[str, Any]:
    return await app.execute(command, request, RequestContext(CALLER, "test", time.time() + 10))


async def _operation(app: Application) -> str:
    started = await _call(app, "filings search", {"company": "EXAMPLE", "period": "FY2025"})
    assert started["status"] == "ok", started
    return started["body"]["operation_id"]


async def _index_and_read_status(app: Application) -> tuple[dict[str, Any], dict[str, Any]]:
    """Index the filing in the foreground, then read its job through the public `jobs status`."""
    operation_id = await _operation(app)
    indexed = await _call(app, "filings index", {"accessions": [ACCESSION], "operation_id": operation_id})
    job_id = indexed["body"]["jobs"][0]["job_id"]
    status = await _call(app, "jobs status", {"job_id": job_id, "operation_id": operation_id})
    return indexed, status


async def _status_of_worker_job(app: Application, job_id: uuid.UUID) -> dict[str, Any]:
    """Read through `jobs status` a job a background worker ran, recorded on a fresh operation."""
    operation_id = await _operation(app)
    app.lifecycle.selections.selections[operation_id]["operation"]["job_ids"] = [str(job_id)]
    return await _call(app, "jobs status", {"job_id": str(job_id), "operation_id": operation_id})


def _failed_status(job_id: str, code: str) -> dict[str, Any]:
    """The exact `jobs status` envelope of a failed job: identifiers and one code, nothing else."""
    return {"version": 1, "status": "failed", "error_class": None,
            "body": {"job_id": job_id, "manifest": None, "error": {"code": code}}}


def _run(awaitable: Any) -> Any:
    return asyncio.run(awaitable)


# --- Each known failure gives its documented code ------------------------------------------------


@pytest.mark.parametrize(("code", "build"), [
    ("primary_document_unavailable", lambda: _pipeline_parts(
        fetcher=Fetcher(PrimaryDocumentUnavailable("Primary filing document is unavailable")))),
    ("embedding_failed", lambda: _pipeline_parts(embedder=FailingEmbedder(dimensions=2))),
    ("lease_lost", lambda: _pipeline_parts(store=LeaseLosingStore())),
    ("index_verification_failed", lambda: _pipeline_parts(index=UnverifiedIndex())),
], ids=["primary_document_unavailable", "embedding_failed", "lease_lost", "index_verification_failed"])
def test_each_known_stage_failure_gives_its_documented_code_through_jobs_status(code, build):
    store, pipeline = build()

    async def exercise():
        indexed, status = await _index_and_read_status(_application(store, pipeline))
        assert indexed["status"] == "failed"
        assert status == _failed_status(indexed["body"]["jobs"][0]["job_id"], code)

    _run(exercise())


def _pipeline_parts(*, store: FakeJobStore | None = None, **stages: Any) -> tuple[FakeJobStore, Pipeline]:
    store = store or FakeJobStore()
    return store, _pipeline(store, **stages)


def test_a_job_without_its_required_fields_gives_invalid_job_payload():
    store = FakeJobStore()
    pipeline = _pipeline(store)

    async def exercise():
        job = await pipeline.submit("malformed", {"accession": ACCESSION})
        await pipeline.run_once("worker")
        status = await _status_of_worker_job(_application(store, pipeline), job.id)
        assert status == _failed_status(str(job.id), "invalid_job_payload")

    _run(exercise())


def test_a_job_that_keeps_losing_its_lease_gives_lease_reclaim_limit():
    store = FakeJobStore()
    pipeline = _pipeline(store)

    async def exercise():
        job = await pipeline.submit("poison", {"accession": ACCESSION, "cik": "1", "form": "10-K",
                                               "year": 2026})
        for _ in range(MAX_LEASE_RECLAIMS + 1):
            assert (await store.claim("dying-worker", lease_seconds=0.01)) is not None
            await asyncio.sleep(0.03)
        await pipeline.run_once("worker")
        status = await _status_of_worker_job(_application(store, pipeline), job.id)
        assert status == _failed_status(str(job.id), "lease_reclaim_limit")

    _run(exercise())


# --- Anything else gives the generic code; the detail stays in the operator log ------------------


def test_an_unexpected_failure_naming_a_database_gives_the_generic_code_and_logs_the_detail(caplog):
    store = FakeJobStore()
    pipeline = _pipeline(store, index=FailingIndex())

    async def exercise():
        return await _index_and_read_status(_application(store, pipeline))

    with caplog.at_level(logging.ERROR):
        indexed, status = _run(exercise())

    job_id = indexed["body"]["jobs"][0]["job_id"]
    assert indexed["status"] == "failed"
    assert status == _failed_status(job_id, "unexpected_error")
    caller_text = json.dumps(indexed) + json.dumps(status)
    assert [part for part in DATABASE_FAILURE_PARTS if part in caller_text] == []
    # The stored record is what a later `jobs status` reads: it holds the code alone.
    assert (_run(store.get(uuid.UUID(job_id)))).error == {"code": "unexpected_error"}
    # The operator log keeps the whole exception, with the job it belongs to.
    assert DATABASE_FAILURE in caplog.text
    assert job_id in caplog.text and "unexpected_error" in caplog.text


@pytest.mark.parametrize(("stored", "code"), [
    ({"type": "PrimaryDocumentUnavailable", "message": "Primary filing document is unavailable"},
     "primary_document_unavailable"),
    ({"type": "RuntimeError", "message": DATABASE_FAILURE}, "unexpected_error"),
    ({"type": "lease_reclaim_limit", "message": "The job lost its lease 3 times; giving up."},
     "lease_reclaim_limit"),
    ({"code": "not_a_documented_code"}, "unexpected_error"),
], ids=["legacy_unavailable", "legacy_database_message", "legacy_reclaim_limit", "unknown_code"])
def test_a_stored_error_from_before_the_codes_shows_only_a_code(stored, code):
    """Jobs failed by an earlier release keep their `type` and `message` in the database."""
    store = FakeJobStore()
    pipeline = _pipeline(store)

    async def exercise():
        job = await store.ensure("earlier", {"accession": ACCESSION})
        claimed = await store.claim("earlier-worker")
        await store.fail(job.id, claimed.lease_token, stored)
        return job.id, await _status_of_worker_job(_application(store, pipeline), job.id)

    job_id, status = _run(exercise())
    assert status == _failed_status(str(job_id), code)


def test_an_unexpected_application_error_answers_a_fixed_message_and_logs_the_detail(caplog):
    store = FakeJobStore()
    app = _application(store, _pipeline(store))

    async def broken_dispatch(*_args: Any, **_kwargs: Any):
        raise RuntimeError(DATABASE_FAILURE)

    app._dispatch = broken_dispatch
    with caplog.at_level(logging.ERROR):
        response = _run(_call(app, "facts search", {"company": "X", "period": "FY2025",
                                                    "concept": "Revenues"}))

    assert response == {"version": 1, "status": "internal_error", "error_class": "internal_error",
                        "body": {"message": "Requested evidence is temporarily unavailable."}}
    assert DATABASE_FAILURE in caplog.text
