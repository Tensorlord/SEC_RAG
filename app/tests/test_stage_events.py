"""Stage events: one JSON line per finished job or search, durations and provider usage.

Expected field sets and values are written out here independently of ``EVENT_FIELDS``.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest

from sec_rag.bulk.parsing import ParsingConfig
from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.chunk_index import InMemoryChunkIndex
from sec_rag.pipeline.embedder import EmbeddingError, FakeEmbedder
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.operation_lifecycle import OperationLifecycle
from sec_rag.pipeline.parser import FilingSection, HtmlFilingParser, ParsedFiling
from sec_rag.pipeline.request_budget import FakeRequestBudget
from sec_rag.pipeline.reranker import RankedCandidates
from sec_rag.pipeline.retrieval import search_evidence
from sec_rag.pipeline.sec_http import (
    PipelineDocumentFetcher,
    PrimaryDocumentFetcher,
    PrimaryDocumentUnavailable,
    SecHttpClient,
)
from sec_rag.pipeline.stage_events import (
    EVENT_LOGGER_NAME,
    configure_stage_event_logging,
    emit_stage_event,
    record_sec_request,
    stage_event_line,
)
from sec_rag.pipeline.state_stores import MemoryStateStores
from sec_rag.pipeline.worker import Pipeline, PipelineConfig
from tests.chunker_builders import fixed_chunker

# The field sets: durations of fetch, parse, chunk, embed, write, verify and publish,
# chunk count, characters, embedding tokens, SEC request count and outcome (plus the ids that
# join an event to its job).
INDEX_EVENT_FIELDS = {
    "event", "job_id", "accession",
    "fetch_seconds", "parse_seconds", "chunk_seconds", "embed_seconds", "write_seconds",
    "verify_seconds", "publish_seconds",
    "chunk_count", "characters", "embedding_tokens", "sec_requests", "outcome", "failure_code",
}
# Durations of embed, search and rerank, candidate count, passage count and provider tokens, and
# the request id the HTTP service gave the request.
EVIDENCE_EVENT_FIELDS = {
    "event", "request_id", "status", "duration_seconds", "embed_seconds", "search_seconds",
    "rerank_seconds", "candidate_count", "passage_count", "embedding_tokens", "rerank_tokens",
}
SEARCH_EVENT_FIELDS = {"event", "request_id", "status", "duration_seconds"}
REQUEST_ID = "5f0c9a1e2b3d4c5e6f708192a3b4c5d6"
STAGES = ("fetch", "parse", "chunk", "embed", "write", "verify", "publish")

# Two chunks of ten and nine characters, two words each.
SOURCE = "aaaa bbbb cccc dddd"
STEP = 0.5


class StepClock:
    """A monotonic clock that advances by ``step`` on every reading."""

    def __init__(self, step: float = STEP) -> None:
        self.step, self.now = step, 0.0

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class Fetcher:
    def __init__(self, requests: int = 2, error: Exception | None = None) -> None:
        self.requests, self.error = requests, error

    async def fetch(self, request: dict[str, Any], budget: Any) -> tuple[bytes, dict[str, Any]]:
        for _ in range(self.requests):
            record_sec_request()
        if self.error is not None:
            raise self.error
        return SOURCE.encode(), request


class Parser:
    def parse(self, raw: bytes, metadata: dict[str, Any]) -> ParsedFiling:
        source = raw.decode()
        return ParsedFiling(
            metadata["accession"], source, (FilingSection("Item 1", 0, len(source)),), metadata)


class FailingEmbedder(FakeEmbedder):
    async def embed_documents(self, texts):
        raise EmbeddingError("Embedding provider request failed")


class CrashingIndex(InMemoryChunkIndex):
    """Loses its worker (cancellation) on the first write, after the embedding was saved."""

    crash = True

    async def write(self, chunks):
        await super().write(chunks)
        if self.crash:
            self.crash = False
            raise asyncio.CancelledError


@pytest.fixture
def events(caplog, monkeypatch):
    """The parsed event lines logged while a test runs."""
    # A service entry point run by an earlier test turns propagation off for the process.
    monkeypatch.setattr(logging.getLogger(EVENT_LOGGER_NAME), "propagate", True)
    caplog.set_level(logging.INFO, logger=EVENT_LOGGER_NAME)

    def collected(name: str | None = None) -> list[dict[str, Any]]:
        lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == EVENT_LOGGER_NAME
                 and r.levelno == logging.INFO]
        return [line for line in lines if name is None or line["event"] == name]

    return collected


def pipeline_with(*, fetcher=None, embedder=None, index=None, request_fields=None):
    store = FakeJobStore()
    pipeline = Pipeline(
        store=store, fetcher=fetcher or Fetcher(), parser=Parser(), chunker=fixed_chunker(10),
        embedder=embedder or FakeEmbedder(dimensions=2), index=index or InMemoryChunkIndex(),
        budget=object(), config=PipelineConfig(vector_size=2, lease_seconds=1),
        monotonic=StepClock())
    request = {"accession": "0000000001-26-000001", "cik": "1", "form": "10-K", "year": 2025}
    return pipeline, store, {**request, **(request_fields or {})}


async def test_a_finished_job_emits_one_event_with_every_stage_and_the_provider_usage(events):
    pipeline, store, request = pipeline_with()
    job = await pipeline.submit("filing-1", request)

    await pipeline.run_once("worker")

    [event] = events("index_job_finished")
    assert set(event) == INDEX_EVENT_FIELDS
    assert event == {
        "event": "index_job_finished", "job_id": str(job.id), "accession": request["accession"],
        **{f"{stage}_seconds": STEP for stage in STAGES},
        "chunk_count": 2, "characters": 19, "embedding_tokens": 4, "sec_requests": 2,
        "outcome": "ready", "failure_code": None}
    assert events() == [event]


async def test_a_job_that_fails_at_embedding_reports_the_stages_up_to_the_failure(events):
    pipeline, store, request = pipeline_with(embedder=FailingEmbedder(dimensions=2))
    job = await pipeline.submit("filing-1", request)

    with pytest.raises(EmbeddingError):
        await pipeline.run_once("worker")

    [event] = events()
    assert set(event) == INDEX_EVENT_FIELDS
    assert event["job_id"] == str(job.id)
    assert {stage: event[f"{stage}_seconds"] for stage in STAGES} == {
        "fetch": STEP, "parse": STEP, "chunk": STEP, "embed": STEP,
        "write": None, "verify": None, "publish": None}
    assert (event["chunk_count"], event["characters"], event["embedding_tokens"]) == (2, 19, None)
    assert (event["outcome"], event["failure_code"]) == ("failed", "embedding_failed")
    assert (await store.get(job.id)).status == "failed"


async def test_a_job_whose_fetch_fails_counts_the_sec_requests_made(events):
    fetcher = Fetcher(requests=3, error=PrimaryDocumentUnavailable("gone"))
    pipeline, _, request = pipeline_with(fetcher=fetcher)
    await pipeline.submit("filing-1", request)

    with pytest.raises(PrimaryDocumentUnavailable):
        await pipeline.run_once("worker")

    [event] = events()
    assert event["fetch_seconds"] == STEP
    assert [event[f"{stage}_seconds"] for stage in STAGES[1:]] == [None] * 6
    assert (event["sec_requests"], event["chunk_count"], event["characters"]) == (3, None, None)
    assert (event["outcome"], event["failure_code"]) == ("failed", "primary_document_unavailable")


async def test_a_job_without_the_fields_it_needs_fails_with_an_event_and_no_stage(events):
    pipeline, store, request = pipeline_with()
    del request["cik"]
    await pipeline.submit("filing-1", request)

    await pipeline.run_once("worker")

    [event] = events()
    assert set(event) == INDEX_EVENT_FIELDS
    assert [event[f"{stage}_seconds"] for stage in STAGES] == [None] * 7
    assert (event["outcome"], event["failure_code"]) == ("failed", "invalid_job_payload")


async def test_a_resumed_job_reports_the_saved_embedding_and_no_event_for_the_lost_attempt(events):
    pipeline, store, request = pipeline_with(index=CrashingIndex())
    job = await pipeline.submit("filing-1", request)
    with pytest.raises(asyncio.CancelledError):
        await pipeline.run_once("first")
    assert events() == []  # a cancelled attempt is claimed again; it finished nothing

    await pipeline.run_once("second")

    [event] = events()
    assert event["job_id"] == str(job.id)
    assert {stage: event[f"{stage}_seconds"] for stage in STAGES} == {
        "fetch": None, "parse": None, "chunk": None, "embed": None,
        "write": STEP, "verify": STEP, "publish": STEP}
    assert (event["chunk_count"], event["characters"], event["embedding_tokens"]) == (2, 19, 4)
    assert (event["sec_requests"], event["outcome"]) == (0, "ready")


async def test_events_do_not_change_what_a_failing_job_raises_or_records(monkeypatch, events):
    """A broken event writer leaves the job's behaviour exactly as without events."""
    pipeline, store, request = pipeline_with(embedder=FailingEmbedder(dimensions=2))
    job = await pipeline.submit("filing-1", request)

    def broken(record):
        raise OSError("log sink is gone")

    monkeypatch.setattr(logging.getLogger(EVENT_LOGGER_NAME), "handle", broken)
    with pytest.raises(EmbeddingError):
        await pipeline.run_once("worker")

    assert (await store.get(job.id)).status == "failed"


def test_an_event_line_refuses_an_extra_or_missing_field_and_a_non_scalar_value():
    good = {"request_id": REQUEST_ID, "status": "ok", "duration_seconds": 1.5}
    assert json.loads(stage_event_line("facts_search_finished", good)) == {
        "event": "facts_search_finished", **good}
    with pytest.raises(ValueError):
        stage_event_line("facts_search_finished", {**good, "question": "anything"})
    with pytest.raises(ValueError):
        stage_event_line("facts_search_finished", {"status": "ok"})
    with pytest.raises(ValueError):
        stage_event_line("facts_search_finished", {**good, "status": ["ok"]})
    with pytest.raises(ValueError):
        stage_event_line("not_an_event", good)


def test_emitting_never_raises_and_the_line_is_one_json_object(events):
    emit_stage_event("facts_search_finished", request_id=None, status="ok",
                     duration_seconds=0.25, question="x")
    emit_stage_event("facts_search_finished", request_id=None, status="ok",
                     duration_seconds=0.25)

    assert events() == [{"event": "facts_search_finished", "request_id": None, "status": "ok",
                         "duration_seconds": 0.25}]


def test_the_service_logging_writes_bare_json_lines_to_its_stream():
    stream = io.StringIO()
    configure_stage_event_logging(stream)
    configure_stage_event_logging(stream)  # configuring again must not duplicate lines
    try:
        emit_stage_event("companies_search_finished", request_id=REQUEST_ID, status="ok",
                         duration_seconds=2.0)
    finally:
        logger = logging.getLogger(EVENT_LOGGER_NAME)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.propagate = True
    lines = stream.getvalue().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"event": "companies_search_finished", "request_id": REQUEST_ID, "status": "ok",
         "duration_seconds": 2.0}]


# Evidence and the other searches through the application.

ACCESSION = "0000320193-23-000106"
DOCUMENT_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm")
HTML = b"""<DOCUMENT>
<TYPE>10-K
<SEQUENCE>1
<FILENAME>aapl-20230930.htm
<TEXT>
<!doctype html><html><head><title>Apple 10-K</title></head>
<body><h1>Form 10-K</h1><h2>Part I</h2><h3>Item 1. Business</h3>
<p>Apple designs, manufactures, and markets smartphones and computers.</p>
</body></html>
</TEXT>
</DOCUMENT>"""
QUESTION = "What does the company sell"
PASSAGE_WORD = "smartphones"  # appears in the indexed text, never in an event


class UsageReranker:
    """Keeps the candidates' order and reports 7 tokens, as a provider response would."""

    async def rerank(self, query, candidates):
        return RankedCandidates(candidates, tokens=7)


class Catalog:
    async def filing(self, accession):
        return {"accession": accession, "cik": "0000320193", "form": "10-K",
                "filing_date": "2023-11-03", "primary_document": "aapl-20230930.htm",
                "primary_document_url": DOCUMENT_URL}


class Facts:
    def __init__(self, error: Exception | None = None):
        self.error = error

    def search(self, request, timeout):
        if self.error is not None:
            raise self.error
        return {"status": "ok", "facts": []}


class Directory:
    async def search(self, query):
        return {"status": "ok", "companies": []}

    async def listed_as(self, value):
        return [{"cik": "0000320193", "name": "Apple Inc.", "tickers": ["AAPL"]}]


def application_over(sec_requests: list[str], *, facts=None):
    state, jobs = MemoryStateStores(), FakeJobStore()
    budget = FakeRequestBudget(total_rate=10, foreground_share=5)

    def respond(request):
        sec_requests.append(str(request.url))
        return httpx.Response(200, content=HTML, request=request)

    http = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=0,
        transport=httpx.MockTransport(respond), user_agent="Pipeline test test@example.com")
    embedder, index = FakeEmbedder(dimensions=2), InMemoryChunkIndex()
    pipeline = Pipeline(
        store=jobs,
        fetcher=PipelineDocumentFetcher(PrimaryDocumentFetcher(
            http, "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}")),
        parser=HtmlFilingParser(ParsingConfig.from_path(
            Path(__file__).parents[1] / "config" / "bulk" / "parsing.json")),
        chunker=fixed_chunker(10_000), embedder=embedder, index=index, budget=budget,
        config=PipelineConfig(vector_size=2))
    application = Application(
        catalog=Catalog(), catalog_search=None, catalog_refresher=None,
        pipeline=pipeline, worker=pipeline, jobs=jobs,
        retrieval=partial(search_evidence, candidate_pool=10, passage_limit=10, lexical=False,
                          clock=StepClock(0.25)),
        embedder=embedder, index=index, reranker=UsageReranker(), facts=facts or Facts(),
        foreground_timeout_seconds=5, poll_interval_seconds=0.01, response_reserve_seconds=0,
        operation_store=state, selection_store=state, company_directory=Directory(),
        monotonic=StepClock(1.0))
    application.lifecycle = OperationLifecycle(state, state, 60)
    return application, http


async def execute(application, command, request, request_id=REQUEST_ID):
    return await application.execute(
        command, request, RequestContext("caller", "test", time.time() + 20, request_id))


async def test_indexing_then_evidence_search_emit_their_events_without_any_text(events):
    sec_requests: list[str] = []
    application, http = application_over(sec_requests)
    try:
        operation_id, _ = await application.lifecycle.begin(
            {"company": "AAPL", "period": "FY2023", "form": "10-K"},
            {"status": "ok", "bundles": [{"accessions": [ACCESSION]}]})
        bundle = {"accessions": [ACCESSION], "operation_id": operation_id}

        indexed = await execute(application, "filings index", bundle)
        found = await execute(application, "evidence search", {**bundle, "question": QUESTION})
    finally:
        await http.aclose()

    assert indexed["status"] == "ready" and found["status"] == "ok"
    assert any(PASSAGE_WORD in passage["text"] for passage in found["body"]["passages"])
    [job_event] = events("index_job_finished")
    assert set(job_event) == INDEX_EVENT_FIELDS
    assert (job_event["sec_requests"], len(sec_requests)) == (1, 1)
    chunks = job_event["chunk_count"]
    assert chunks > 0 and job_event["characters"] > 0 and job_event["outcome"] == "ready"
    assert job_event["embedding_tokens"] > 0  # the fake provider's usage: one token per word
    [evidence] = events("evidence_search_finished")
    assert evidence == {
        "event": "evidence_search_finished", "request_id": REQUEST_ID, "status": "ok",
        "duration_seconds": 1.0, "embed_seconds": 0.25, "search_seconds": 0.25, "rerank_seconds": 0.25,
        "candidate_count": chunks, "passage_count": chunks, "embedding_tokens": 5,
        "rerank_tokens": 7}
    assert [line["event"] for line in events()] == [
        "index_job_finished", "evidence_search_finished"]
    logged = "\n".join(json.dumps(line) for line in events())
    assert QUESTION not in logged and PASSAGE_WORD not in logged


async def test_an_evidence_search_without_passages_reports_evidence_absent(events):
    application, http = application_over([])
    try:
        operation_id, _ = await application.lifecycle.begin(
            {"company": "AAPL", "period": "FY2023", "form": "10-K"},
            {"status": "ok", "bundles": [{"accessions": [ACCESSION]}]})
        found = await execute(application, "evidence search", {
            "accessions": [ACCESSION], "operation_id": operation_id, "question": QUESTION})
    finally:
        await http.aclose()

    assert found["status"] == "evidence_absent"
    [evidence] = events("evidence_search_finished")
    assert set(evidence) == EVIDENCE_EVENT_FIELDS
    assert (evidence["status"], evidence["passage_count"], evidence["candidate_count"]) == (
        "evidence_absent", 0, 0)


async def indexed_evidence_application(sec_requests=None):
    """An application whose one filing is indexed, and the request that searches it."""
    application, http = application_over([] if sec_requests is None else sec_requests)
    operation_id, _ = await application.lifecycle.begin(
        {"company": "AAPL", "period": "FY2023", "form": "10-K"},
        {"status": "ok", "bundles": [{"accessions": [ACCESSION]}]})
    bundle = {"accessions": [ACCESSION], "operation_id": operation_id}
    assert (await execute(application, "filings index", bundle))["status"] == "ready"
    return application, http, {**bundle, "question": QUESTION}


def stage_fields(**given):
    """An evidence event of a search that stopped: every stage that did not end is null (a
    search that never embedded also has no candidate count)."""
    fields = dict.fromkeys(
        EVIDENCE_EVENT_FIELDS - {"event", "request_id", "status", "duration_seconds"})
    return fields | given


async def never_returns(*args, **kwargs):
    await asyncio.Event().wait()


async def test_a_search_that_fails_in_the_embedder_reports_the_error_with_no_stage_done(
        events, monkeypatch):
    application, http, request = await indexed_evidence_application()
    events_before = len(events("evidence_search_finished"))

    async def broken(texts):
        raise EmbeddingError("Embedding provider request failed")

    monkeypatch.setattr(application.embedder, "embed_queries", broken)
    try:
        response = await execute(application, "evidence search", request)
    finally:
        await http.aclose()

    assert response == {
        "version": 1, "status": "internal_error", "error_class": "internal_error",
        "body": {"message": "Requested evidence is temporarily unavailable."}}
    found = events("evidence_search_finished")[events_before:]
    assert found == [{
        "event": "evidence_search_finished", "request_id": REQUEST_ID, "status": "internal_error",
        "duration_seconds": 1.0,
        **stage_fields(passage_count=0)}]
    assert QUESTION not in json.dumps(found)


async def test_a_search_that_fails_after_the_embedding_reports_the_stages_that_ended(
        events, monkeypatch):
    application, http, request = await indexed_evidence_application()
    events_before = len(events("evidence_search_finished"))

    async def broken(*args, **kwargs):
        raise RuntimeError("the index is down: " + QUESTION)

    monkeypatch.setattr(application.index, "search", broken)
    try:
        response = await execute(application, "evidence search", request)
    finally:
        await http.aclose()

    assert (response["status"], response["error_class"]) == ("internal_error", "internal_error")
    assert QUESTION not in json.dumps(response)
    [event] = events("evidence_search_finished")[events_before:]
    assert set(event) == EVIDENCE_EVENT_FIELDS
    assert event == {
        "event": "evidence_search_finished", "request_id": REQUEST_ID, "status": "internal_error",
        "duration_seconds": 1.0,
        **stage_fields(embed_seconds=0.25, embedding_tokens=5, candidate_count=0, passage_count=0)}
    assert QUESTION not in json.dumps(event)


async def test_a_search_that_exceeds_the_request_deadline_reports_a_timeout_with_its_stages(
        events, monkeypatch):
    application, http, request = await indexed_evidence_application()
    events_before = len(events("evidence_search_finished"))
    monkeypatch.setattr(application.index, "search", never_returns)
    application.clock = lambda: 1_000.0  # the deadline below has passed: the fake clock decides
    try:
        response = await application.execute(
            "evidence search", request, RequestContext("caller", "test", 1_000.0))
    finally:
        await http.aclose()

    assert response == {"version": 1, "status": "timeout", "body": {}, "error_class": None}
    [event] = events("evidence_search_finished")[events_before:]
    assert event == {
        "event": "evidence_search_finished", "request_id": None, "status": "timeout",
        "duration_seconds": 1.0, **stage_fields(embed_seconds=0.25, embedding_tokens=5, candidate_count=0, passage_count=0)}


async def test_a_search_over_the_latency_budget_reports_a_timeout_with_the_stage_that_ran_over(
        events):
    application, http, request = await indexed_evidence_application()
    events_before = len(events("evidence_search_finished"))
    application.retrieval = partial(
        search_evidence, candidate_pool=10, passage_limit=10, lexical=False, clock=StepClock(31.0))
    try:
        response = await execute(application, "evidence search", request)
    finally:
        await http.aclose()

    assert response == {"version": 1, "status": "timeout", "body": {}, "error_class": None}
    [event] = events("evidence_search_finished")[events_before:]
    assert event == {
        "event": "evidence_search_finished", "request_id": REQUEST_ID, "status": "timeout",
        "duration_seconds": 1.0, **stage_fields(embed_seconds=31.0, embedding_tokens=5, candidate_count=0, passage_count=0)}


async def test_a_search_that_fails_after_the_candidates_reports_them(events, monkeypatch):
    application, http, request = await indexed_evidence_application()
    events_before = len(events("evidence_search_finished"))

    class BrokenReranker:
        async def rerank(self, query, candidates):
            raise RuntimeError("the reranker failed")

    application.reranker = BrokenReranker()
    try:
        response = await execute(application, "evidence search", request)
    finally:
        await http.aclose()

    assert response["status"] == "internal_error"
    [event] = events("evidence_search_finished")[events_before:]
    assert event["status"] == "internal_error" and event["passage_count"] == 0
    assert event["candidate_count"] > 0 and event["search_seconds"] == 0.25
    assert (event["rerank_seconds"], event["rerank_tokens"]) == (None, None)


async def test_a_request_refused_before_any_search_emits_no_evidence_event(events):
    application, http = application_over([])
    try:
        operation_id, _ = await application.lifecycle.begin(
            {"company": "AAPL", "period": "FY2023", "form": "10-K"},
            {"status": "ok", "bundles": [{"accessions": [ACCESSION]}]})
        invalid = await execute(application, "evidence search", {
            "accessions": [ACCESSION], "operation_id": operation_id, "question": "  "})
    finally:
        await http.aclose()

    assert invalid["status"] == "invalid_request"
    assert events("evidence_search_finished") == []


async def test_facts_and_companies_search_emit_their_duration_and_status(events):
    application, http = application_over([])
    try:
        facts = await execute(application, "facts search", {
            "company": "AAPL", "period": "FY2023", "concept": "NetIncomeLoss"})
        companies = await execute(application, "companies search", {"query": "apple"})
    finally:
        await http.aclose()

    assert (facts["status"], companies["status"]) == ("ok", "ok")
    assert events() == [
        {"event": "facts_search_finished", "request_id": REQUEST_ID, "status": "ok",
         "duration_seconds": 1.0},
        {"event": "companies_search_finished", "request_id": REQUEST_ID, "status": "ok",
         "duration_seconds": 1.0}]


async def test_filings_search_emits_its_event_with_the_response_status(events):
    application, http = application_over([])

    async def search(company, period, form):
        return {"status": "ok", "company": company, "bundles": []}

    application.catalog_search = type("S", (), {"search": staticmethod(search)})()
    try:
        response = await execute(application, "filings search", {
            "company": "AAPL", "period": "FY2023", "form": "10-K"})
    finally:
        await http.aclose()

    assert response["status"] == "ok"
    assert events() == [
        {"event": "filings_search_finished", "request_id": REQUEST_ID, "status": "ok",
         "duration_seconds": 1.0}]


async def test_a_search_that_fails_answers_as_before_and_reports_the_error_status(events):
    application, http = application_over([], facts=Facts(error=RuntimeError("boom")))
    try:
        response = await execute(application, "facts search", {
            "company": "AAPL", "period": "FY2023", "concept": "NetIncomeLoss"})
    finally:
        await http.aclose()

    assert response["status"] == "internal_error" and response["error_class"] == "internal_error"
    [event] = events()
    assert set(event) == SEARCH_EVENT_FIELDS
    assert (event["status"], event["duration_seconds"]) == ("internal_error", 1.0)


async def test_an_invalid_request_is_reported_by_its_status_and_never_by_its_text(events):
    application, http = application_over([])
    try:
        response = await execute(application, "companies search", {"query": "x" * 500})
    finally:
        await http.aclose()

    assert response["status"] == "invalid_request"
    assert events() == [
        {"event": "companies_search_finished", "request_id": REQUEST_ID,
         "status": "invalid_request", "duration_seconds": 1.0}]


async def test_each_search_event_carries_the_id_of_its_own_request_or_null_without_one(events):
    application, http = application_over([])
    try:
        await execute(application, "facts search", {
            "company": "AAPL", "period": "FY2023", "concept": "NetIncomeLoss"}, "a" * 32)
        await execute(application, "companies search", {"query": "apple"}, "b" * 32)
        await execute(application, "companies search", {"query": "apple"}, None)
    finally:
        await http.aclose()

    assert [(line["event"], line["request_id"]) for line in events()] == [
        ("facts_search_finished", "a" * 32), ("companies_search_finished", "b" * 32),
        ("companies_search_finished", None)]


# Provider-reported usage at the adapters.


def _voyage_response(request: httpx.Request, usage: dict | None) -> httpx.Response:
    count = len(json.loads(request.content)["input"])
    body: dict[str, Any] = {"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(count)]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


async def test_voyage_embedder_sums_the_tokens_of_every_request_it_makes():
    from sec_rag.pipeline.provider_usage import reported_tokens
    from sec_rag.pipeline.voyage_embedder import VoyageEmbedder

    calls = []

    def respond(request):
        calls.append(request)
        return _voyage_response(request, {"total_tokens": 100 + len(calls)})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    embedder = VoyageEmbedder(
        endpoint="https://embeddings.example.test/v1", model="m", dimensions=2, api_key="k",
        output_dimension_supported=True, client=client)
    vectors = await embedder.embed_documents([f"text {i}" for i in range(130)])  # 128 + 2

    assert len(calls) == 2 and len(vectors) == 130
    assert reported_tokens(vectors) == 101 + 102


async def test_voyage_embedder_reports_no_tokens_when_a_response_carries_no_usage():
    from sec_rag.pipeline.provider_usage import reported_tokens
    from sec_rag.pipeline.voyage_embedder import VoyageEmbedder

    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: _voyage_response(r, None)))
    embedder = VoyageEmbedder(
        endpoint="https://embeddings.example.test/v1", model="m", dimensions=2, api_key="k",
        output_dimension_supported=True, client=client)

    assert reported_tokens(await embedder.embed_queries(["one"])) is None


async def test_openai_embedder_reports_the_total_tokens_of_the_response():
    from types import SimpleNamespace

    from sec_rag.config import Settings
    from sec_rag.pipeline.embedder import OpenAIEmbedder
    from sec_rag.pipeline.provider_usage import reported_tokens

    class Client:
        class embeddings:  # noqa: N801 - mirrors the SDK's attribute path
            @staticmethod
            async def create(**kwargs):
                data = [SimpleNamespace(index=i, embedding=[0.0, 1.0]) for i in range(len(kwargs["input"]))]
                return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=11))

    embedder = OpenAIEmbedder(
        Settings(
            _env_file=None, OPENAI_API_KEY="unused", SEC_USER_AGENT="Test Runner test@example.com",
            QDRANT_URL="http://127.0.0.1:6333",
            DATABASE_URL="postgresql+psycopg://user:password@localhost/sec_rag"),
        model="m", dimensions=2, client=Client())

    assert reported_tokens(await embedder.embed_documents(["a", "b"])) == 11


async def test_voyage_reranker_reports_the_total_tokens_of_the_response():
    from sec_rag.pipeline.provider_usage import reported_tokens
    from sec_rag.pipeline.reranker import RerankCandidate, VoyageReranker

    body = {"data": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
            "usage": {"total_tokens": 23}}
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    ranked = await VoyageReranker(
        endpoint="https://reranker.example.test/v1", model="m", api_key="k", client=client,
    ).rerank("query", [RerankCandidate("a", "text a"), RerankCandidate("b", "text b")])

    assert [c.candidate_id for c in ranked] == ["b", "a"]
    assert reported_tokens(ranked) == 23


async def test_every_sec_attempt_including_a_retry_counts_as_one_request():
    from sec_rag.pipeline.request_budget import RequestPriority
    from sec_rag.pipeline.stage_events import count_sec_requests

    answers = iter([503, 200])
    http = SecHttpClient(
        FakeRequestBudget(total_rate=10, foreground_share=5), timeout_seconds=2, retry_attempts=2,
        retry_backoff_seconds=0, sleep=lambda seconds: asyncio.sleep(0), uniform=lambda a, b: 0.0,
        transport=httpx.MockTransport(lambda r: httpx.Response(next(answers), request=r)),
        user_agent="Pipeline test test@example.com")
    try:
        with count_sec_requests() as counter:
            await http.get("https://www.sec.gov/x", priority=RequestPriority.BACKGROUND)
    finally:
        await http.aclose()

    assert counter.count == 2
