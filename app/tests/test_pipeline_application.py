from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import secrets
import time
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from sec_rag.bulk.parsing import ParsingConfig
from sec_rag.pipeline.application import (
    RESPONSE_ENVELOPE_VERSION,
    Application,
    ConfigurationError,
    RequestContext,
)
from sec_rag.pipeline.chunk_index import (
    ChunkFilters,
    ChunkRecord,
    InMemoryChunkIndex,
    stable_point_id,
)
from sec_rag.pipeline.database import create_pipeline_engine
from sec_rag.pipeline.embedder import FakeEmbedder
from sec_rag.pipeline.http_transport import HttpConfig, HttpTransport
from sec_rag.pipeline.job_payload import PRIMARY_DOCUMENT_FIELD
from sec_rag.pipeline.job_store import FakeJobStore, PostgresJobStore
from sec_rag.pipeline.operation_lifecycle import OperationLifecycle
from sec_rag.pipeline.parser import HtmlFilingParser
from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex
from sec_rag.pipeline.request_budget import FakeRequestBudget
from sec_rag.pipeline.retrieval import search_evidence
from sec_rag.pipeline.sec_http import PipelineDocumentFetcher, PrimaryDocumentFetcher, SecHttpClient
from sec_rag.pipeline.state_stores import MemoryStateStores, PostgresStateStores
from sec_rag.pipeline.transports import CliTestTransport, InProcessTransport, cli_main, exit_code
from sec_rag.pipeline.worker import Pipeline as FilingPipeline
from sec_rag.pipeline.worker import PipelineConfig
from tests.chunker_builders import fixed_chunker

# One evidence query as the service ran it before its retrieval parameters were configurable.
retrieval = partial(search_evidence, candidate_pool=10, passage_limit=10, lexical=False)

ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


class HttpTestTransport:
    """Exercise the HTTP boundary through HTTPX's ASGI test client."""

    def __init__(self, application, registry_path, *, caller="http-test-caller"):
        import httpx

        self.token = secrets.token_urlsafe(32)
        limits = {
            "read": {"per_minute": 1000, "per_day": 10000},
            "filings_index": {"per_minute": 1000, "per_day": 10000},
        }
        registry_path.write_text(json.dumps({
            "schema_version": 1,
            "callers": [{"token_sha256": hashlib.sha256(self.token.encode()).hexdigest(),
                         "caller": caller, "limits": limits}],
        }), encoding="utf-8")
        global_limits = {
            "read": {"per_minute": 10000, "per_day": 100000},
            "filings_index": {"per_minute": 10000, "per_day": 100000},
        }
        config = HttpConfig(8080, 65536, 5,
                            registry_path, global_limits)
        self.application = HttpTransport(application, config)
        self.client_transport = httpx.ASGITransport(app=self.application)
        self.caller = caller
        self.last_status = None

    async def execute(self, command, request, *, deadline):
        import httpx

        path = "/v2/" + command.replace(" ", "/")
        async with httpx.AsyncClient(transport=self.client_transport,
                                     base_url="http://pipeline.test") as client:
            result = await client.post(
                path, json=request, headers={"Authorization": f"Bearer {self.token}"}
            )
        self.last_status = result.status_code
        return result.json()


def make_http_transport(application, registry_path, *, caller="http-test-caller"):
    return HttpTestTransport(application, registry_path, caller=caller)


def test_real_postgres_qdrant_application_contract_through_both_transports():
    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    qdrant_url = os.environ.get("QDRANT_URL")
    if not database_url or not qdrant_url:
        pytest.skip("set disposable PostgreSQL and Qdrant endpoints")

    async def exercise():
        engine = create_pipeline_engine(database_url)
        collection = f"application_contract_{uuid.uuid4().hex}"
        index = QdrantChunkIndex(qdrant_url, collection)
        embedder = FakeEmbedder(dimensions=2)
        jobs = PostgresJobStore(engine)
        state = PostgresStateStores(engine)
        async with engine.begin() as connection:
            await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
        suffix = int(uuid.uuid4().hex[:8], 16)
        cik = f"{suffix:010d}"
        accession = f"{cik}-26-000001"
        caller = f"opaque-{uuid.uuid4().hex}"
        metadata = {"accession": accession, "cik": cik, "form": "10-K",
                    "filing_date": "2026-01-01", "primary_document": "report.htm",
                    "primary_document_url": f"https://www.sec.gov/Archives/edgar/data/{suffix}/{accession.replace('-', '')}/report.htm"}
        await state.replace_company(cik, "Example", time.time(), str(uuid.uuid4()),
                                    ["EXAMPLE", cik], [metadata])
        await index.initialize(vector_size=2)
        # Evidence search reads only the generation a ready job published.
        seed = await jobs.ensure(f"seed:{accession}", {"accession": accession, "seed": True})
        claimed = await jobs.claim("contract-seed")
        assert claimed is not None and claimed.id == seed.id
        chunk = ChunkRecord(claimed.generation, accession, 0, 7, "Item 1", "Revenue",
                            (1.0, 0.0), cik, "10-K", 2026)
        await index.write([chunk])
        await jobs.publish(seed.id, claimed.lease_token,
                           {"accession": accession, "generation": claimed.generation, "chunks": 1})
        class SubmitPipeline:
            async def submit(self, key, request):
                assert request["source_url"] == metadata["primary_document_url"]
                return await jobs.ensure(key, request)

        class ContractReranker:
            async def rerank(self, query, candidates):
                assert query == metachar
                return list(candidates)

        class ContractFacts:
            def search(self, request, timeout):
                return {"status": "ok", "facts": []}

        async def fake_refresh(company):
            return {"status": "ok", "company": company}

        async def fake_search(company, period, form):
            return {"status": "ok", "company": "Example", "bundles": [{"accessions": [accession]}]}

        metachar = "'; DROP TABLE filing; $(id); `whoami`; {x:1}"
        app = Application(catalog=state, catalog_search=SimpleNamespace(search=fake_search),
                          catalog_refresher=SimpleNamespace(refresh=fake_refresh),
                          pipeline=SubmitPipeline(), worker=None, jobs=jobs,
                          retrieval=retrieval, embedder=embedder, index=index,
                          reranker=ContractReranker(), facts=ContractFacts(),
                          foreground_timeout_seconds=0, poll_interval_seconds=0.01,
                          response_reserve_seconds=0,
                          operation_store=state, selection_store=state)
        app.lifecycle = OperationLifecycle(state, state, 60)
        search_response = await app.execute("filings search", {"company": "EXAMPLE", "period": "FY2025"},
                            __import__("sec_rag.pipeline.application", fromlist=["RequestContext"]).RequestContext(
                                caller, "test", time.time() + 10))
        operation_id = search_response["body"]["operation_id"]
        cases = [
            ("catalog refresh", {"company": "EXAMPLE", "operation_id": operation_id}),
            ("filings index", {"accessions": [accession], "operation_id": operation_id}),
            ("evidence search", {"question": metachar, "accessions": [accession], "operation_id": operation_id}),
            ("facts search", {"company": "320193", "period": "FY2025", "concept": "Revenues"}),
        ]
        try:
            for command, request in cases:
                in_process = InProcessTransport(app, caller=caller)
                cli_transport = CliTestTransport(app, caller=caller)
                first = await in_process.execute(command, request, deadline=time.time() + 10)
                assert first["version"] == 1
                second = await cli_transport.execute(command, request, deadline=time.time() + 10)
                assert second["version"] == 1
                assert second["status"] == first["status"]
                if command == "filings index":
                    job_id = first["body"]["jobs"][0]["job_id"]
                    status_request = {"job_id": job_id, "operation_id": operation_id}
                    status_first = await in_process.execute(
                        "jobs status", status_request, deadline=time.time() + 10)
                    status_second = await cli_transport.execute(
                        "jobs status", status_request, deadline=time.time() + 10)
                    assert status_first["version"] == status_second["version"] == 1
                if command == "evidence search":
                    assert first["body"]["passages"][0]["text"] == "Revenue"
            assert stable_point_id(chunk)
        finally:
            async with engine.begin() as connection:
                await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
            await index._client.delete_collection(collection)
            await index.close()
            await engine.dispose()

    if os.name == "nt":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


def test_real_service_operation_choice_flow_and_rejections_through_both_transports():
    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    qdrant_url = os.environ.get("QDRANT_URL")
    if not database_url or not qdrant_url:
        pytest.skip("set disposable PostgreSQL and Qdrant endpoints")

    async def exercise():
        engine = create_pipeline_engine(database_url)
        collection = f"operation_choice_{uuid.uuid4().hex}"
        index = QdrantChunkIndex(qdrant_url, collection)
        await index.initialize(vector_size=2)
        jobs = PostgresJobStore(engine)
        state = PostgresStateStores(engine)
        cik = "0000000123"
        accession = f"{cik}-26-000001"
        other_accession = f"{cik}-26-000002"
        await state.replace_company(cik, "Example", time.time(), str(uuid.uuid4()),
                                    ["EXAMPLE", cik], [
            {"accession": accession, "cik": cik, "form": "10-K",
             "filing_date": "2026-01-01", "primary_document": "report.htm"},
            {"accession": other_accession, "cik": cik, "form": "10-K",
             "filing_date": "2026-02-01", "primary_document": "report.htm"},
        ])

        class SubmitPipeline:
            async def submit(self, key, request):
                job = await jobs.ensure(key, request)
                if job.status == "queued":
                    claimed = await jobs.claim("contract-worker")
                    chunk = ChunkRecord(claimed.generation, accession, 0, 7, "Item 1", "Revenue",
                                        (1.0, 0.0), cik, "10-K", 2026)
                    await index.write([chunk])
                    job = await jobs.publish(
                        job.id, claimed.lease_token,
                        {"accession": request["accession"], "generation": claimed.generation,
                         "chunks": 1})
                return job

        class Reranker:
            async def rerank(self, query, candidates):
                return list(candidates)

        class Facts:
            def search(self, request, timeout):
                return {"status": "ok", "facts": []}

        class FakeClock:
            now = 100.0

            def __call__(self):
                return self.now

        clock = FakeClock()
        async def search(company, period, form):
            if company == "AMBIGUOUS CO":
                return {"status": "refresh_required", "bundles": []}
            if company == cik:
                return {"status": "ok", "company": "Example",
                        "bundles": [{"accessions": [accession]}]}
            return {"status": "refresh_required", "bundles": []}

        async def refresh(company):
            if company == "AMBIGUOUS CO":
                return {"status": "needs_user_choice", "reason": "ambiguous_company",
                        "candidates": [{"cik": cik, "name": "Example", "tickers": ["EX"]}]}
            return {"status": "ok", "company": company}

        app = Application(
            catalog=state, catalog_search=SimpleNamespace(search=search),
            catalog_refresher=SimpleNamespace(refresh=refresh), pipeline=SubmitPipeline(),
            worker=None, jobs=jobs, retrieval=retrieval, embedder=FakeEmbedder(dimensions=2),
            # The fake-clock budget becomes a real-time asyncio.timeout, so allow real Postgres latency.
            index=index, reranker=Reranker(), facts=Facts(), foreground_timeout_seconds=60,
            poll_interval_seconds=0.001, response_reserve_seconds=1,
            operation_store=state, selection_store=state, clock=clock,
        )
        try:
            for transport_name in ("in_process", "cli"):
                caller = f"contract-{transport_name}-{uuid.uuid4().hex}"
                transport = (InProcessTransport(app, caller=caller) if transport_name == "in_process"
                            else CliTestTransport(app, caller=caller))

                async def send(command, request, adapter=transport):
                    return await adapter.execute(command, request, deadline=clock.now + 1000)

                start = await send("filings search", {"company": "AMBIGUOUS CO", "period": "FY2025",
                                                       "form": "10-K"})
                assert start["status"] == "refresh_required"
                operation_id = start["body"]["operation_id"]
                assert (await send("catalog refresh", {"company": "AMBIGUOUS CO",
                                                         "operation_id": operation_id}))["status"] == "needs_user_choice"
                op_before = await state.get_operation(operation_id)
                assert op_before["status"] == "paused"
                clock.now += 300

                async def rejected(command, request, op_id=operation_id, send_request=send):
                    before_op = await state.get_operation(op_id)
                    before_selection = await state.get(op_id)
                    response = await send_request(command, request)
                    assert response["status"] == "invalid_request"
                    assert response["error_class"] == "invalid_request"
                    assert exit_code(response) == 2
                    assert (await state.get_operation(op_id)) == before_op
                    assert (await state.get(op_id)) == before_selection

                await rejected("filings search", {"company": cik, "period": "FY2024", "form": "10-K",
                                                    "operation_id": operation_id})
                await rejected("filings search", {"company": cik, "period": "FY2025", "form": "10-Q",
                                                    "operation_id": operation_id})
                for invalid_company in ("EX", "123", "0000000999"):
                    await rejected("filings search", {"company": invalid_company, "period": "FY2025",
                                                        "form": "10-K", "operation_id": operation_id})
                await rejected("filings search", {"company": cik, "period": "FY2025", "form": "10-K",
                                                    "operation_id": "unknown-operation"})
                chosen = await send("filings search", {"company": cik, "period": "FY2025", "form": "10-K",
                                                         "operation_id": operation_id})
                assert chosen["status"] == "ok"
                resumed = await state.get_operation(operation_id)
                assert resumed["status"] == "active"
                assert resumed["deadline_at"] == op_before["deadline_at"] + 300
                await rejected("filings search", {"company": "AMBIGUOUS CO", "period": "FY2025",
                                                    "form": "10-K", "operation_id": operation_id})
                bundle_request = {"accessions": [accession], "operation_id": operation_id}
                await rejected("filings index", {"accessions": [other_accession], "operation_id": operation_id})
                await rejected("evidence search", {"question": "Revenue", "accessions": [other_accession],
                                                    "operation_id": operation_id})
                indexed = await send("filings index", bundle_request)
                assert indexed["status"] == "ready"
                job_id = indexed["body"]["jobs"][0]["job_id"]
                foreign_job = str(uuid.uuid4())
                other_operation = str(uuid.uuid4())
                await state.create({"operation_id": other_operation, "created_at": clock.now,
                                    "deadline_at": clock.now + 100, "status": "active",
                                    "paused_at": None, "completed_at": None})
                await state.save({"id": other_operation, "cik": cik, "revision": "other",
                                  "created": clock.now, "recency": False, "selectable": False,
                                  "bundles": [{"operation": {"company": cik, "period": "FY2025",
                                  "form": "10-K", "chosen_cik": cik, "candidates": [],
                                  "bundles": [[accession]], "job_ids": [foreign_job]}}],
                                  "operation": {"company": cik, "period": "FY2025", "form": "10-K",
                                  "chosen_cik": cik, "candidates": [], "bundles": [[accession]],
                                  "job_ids": [foreign_job]}})
                await rejected("jobs status", {"job_id": foreign_job, "operation_id": operation_id})
                status = await send("jobs status", {"job_id": job_id, "operation_id": operation_id})
                assert status["status"] == "ready"
                evidence = await send("evidence search", {"question": "Revenue", "accessions": [accession],
                                                            "operation_id": operation_id})
                assert evidence["status"] == "ok"
                assert evidence["body"]["passages"][0]["accession"] == accession
                # Unknown IDs are invalid even after the operation has advanced.
                await rejected("evidence search", {"question": "Revenue", "accessions": [accession],
                                                    "operation_id": "not-a-real-operation"})
        finally:
            async with engine.begin() as connection:
                await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
            await index._client.delete_collection(collection)
            await index.close()
            await engine.dispose()

    if os.name == "nt":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


def test_index_returns_running_then_separate_worker_publishes_ready():
    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    qdrant_url = os.environ.get("QDRANT_URL")
    if not database_url or not qdrant_url:
        pytest.skip("set disposable PostgreSQL and Qdrant endpoints")

    async def exercise():
        from sec_rag.pipeline.chunker import FilingChunk
        from sec_rag.pipeline.job_store import PostgresJobStore
        from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex

        engine = create_pipeline_engine(database_url)
        store = PostgresJobStore(engine)
        state = PostgresStateStores(engine)
        qdrant = QdrantChunkIndex(qdrant_url, f"separate_worker_{uuid.uuid4().hex}")
        suffix = int(uuid.uuid4().hex[:8], 16)
        cik = f"{suffix:010d}"
        accession = f"{cik}-26-000002"
        async with engine.begin() as connection:
            await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
        await state.replace_company(
            cik, "Worker Test", time.time(), str(uuid.uuid4()), [cik],
            [{"accession": accession, "cik": cik, "form": "10-K",
              "filing_date": "2026-01-01", "primary_document": "report.htm"}],
        )

        class Fetcher:
            async def fetch(self, request, budget):
                return b"filing", {"accession": accession}

        class Parser:
            def parse(self, raw, metadata):
                return "Revenue"

        class Chunker:
            def chunk(self, parsed):
                return [FilingChunk(accession, 0, 7, "Item 1", parsed)]

        class Embedder:
            dimensions = 2

            async def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

        class Budget:
            async def acquire(self, priority):
                return None

        pipeline = FilingPipeline(
            store=store, fetcher=Fetcher(), parser=Parser(), chunker=Chunker(),
            embedder=Embedder(), index=qdrant, budget=Budget(),
            config=PipelineConfig(vector_size=2),
        )
        async def fake_search(company, period, form):
            return {"status": "ok", "company": "Worker Test",
                    "bundles": [{"accessions": [accession]}]}

        app = Application(
            catalog=state, catalog_search=SimpleNamespace(search=fake_search), catalog_refresher=None,
            pipeline=pipeline, worker=None, jobs=store, retrieval=None, embedder=None,
            index=qdrant, reranker=None, facts=None, foreground_timeout_seconds=0,
            poll_interval_seconds=0.01, response_reserve_seconds=0,
            operation_store=state, selection_store=state,
        )
        app.lifecycle = OperationLifecycle(state, state, 60)
        try:
            started = await app.execute(
                "filings search", {"company": cik, "period": "FY2026"},
                RequestContext("integration-worker", "cli", time.time() + 5),
            )
            operation_id = started["body"]["operation_id"]
            request = {"accessions": [accession], "operation_id": operation_id}
            running = await app.execute(
                "filings index", request,
                RequestContext("integration-worker", "cli", time.time() + 5),
            )
            assert running["status"] == "running"
            job_id = uuid.UUID(running["body"]["jobs"][0]["job_id"])
            await asyncio.create_task(pipeline.run_once("separate-worker"))
            ready = await app.execute(
                "jobs status", {"job_id": str(job_id), "operation_id": operation_id},
                RequestContext("integration-worker", "cli", time.time() + 5),
            )
            assert ready["status"] == "ready"
        finally:
            async with engine.begin() as connection:
                await connection.exec_driver_sql("DELETE FROM pipeline.jobs")
            await qdrant._client.delete_collection(qdrant._collection_name)
            await qdrant.close()
            await engine.dispose()

    if os.name == "nt":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


class Catalog:
    async def company(self, alias):
        return {"cik": "0000000001", "name": "Example", "revision": "r1"}

    async def filings(self, cik):
        return [{"accession": "0000000001-26-000001", "form": "10-K", "filing_date": "2026-01-01"}]

    async def filing(self, accession):
        return {"accession": accession, "cik": "1", "form": "10-K", "filing_date": "2026-01-01",
                "primary_document": "report.htm"}


class CatalogRefresher:
    async def refresh(self, company):
        return {"status": "ok", "company": company}


class CatalogSearch:
    async def search(self, company, period, form):
        return {"status": "ok", "company": company,
                "bundles": [{"accessions": ["0000000001-26-000001"]}]}


class Pipeline:
    def __init__(self, store):
        self.store = store

    async def submit(self, key, request):
        return await self.store.ensure(key, request)


class Facts:
    def search(self, request, timeout):
        return {"status": "ok", "facts": [{"value": 42}]}


class QueryRecorder:
    def __init__(self):
        self.query = None

    async def __call__(self, query, **kwargs):
        self.query = query
        return []


def make_application():
    store = FakeJobStore()
    state = MemoryStateStores()
    recorder = QueryRecorder()
    app = Application(catalog=Catalog(), catalog_search=CatalogSearch(), catalog_refresher=CatalogRefresher(),
                       pipeline=Pipeline(store), worker=None, jobs=store, retrieval=recorder,
                          embedder=object(), index=object(), reranker=object(), facts=Facts(),
                       foreground_timeout_seconds=0.1, poll_interval_seconds=0.01,
                       response_reserve_seconds=0.01,
                       operation_store=state, selection_store=state)
    app.lifecycle = OperationLifecycle(state, state, 60)
    return app, recorder


@pytest.mark.asyncio
async def test_filings_index_fetches_primary_document_through_real_worker_path():
    accession = "0000320193-23-000106"
    expected_url = (
        "https://www.sec.gov/Archives/edgar/data/320193/"
        "000032019323000106/aapl-20230930.htm"
    )
    requests = []
    html = b"""<DOCUMENT>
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

    def respond(request):
        requests.append((request.method, str(request.url)))
        return httpx.Response(200, content=html, request=request)

    async def exercise():
        budget = FakeRequestBudget(total_rate=2, foreground_share=1)
        http = SecHttpClient(
            budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=0,
            transport=httpx.MockTransport(respond), user_agent="Pipeline test test@example.com",
        )
        jobs = FakeJobStore()
        state = MemoryStateStores()
        index = InMemoryChunkIndex()
        embedder = FakeEmbedder(dimensions=2)
        config_root = Path(__file__).parents[1] / "config"

        pipeline = FilingPipeline(
            store=jobs,
            fetcher=PipelineDocumentFetcher(PrimaryDocumentFetcher(
                http, ARCHIVE_URL_TEMPLATE,
            )),
            parser=HtmlFilingParser(ParsingConfig.from_path(config_root / "bulk" / "parsing.json")),
            chunker=fixed_chunker(120),
            embedder=embedder,
            index=index,
            budget=budget,
            config=PipelineConfig(vector_size=2),
        )

        class Catalog:
            async def filing(self, requested_accession):
                assert requested_accession == accession
                return {
                    "accession": accession, "cik": "0000320193", "form": "10-K",
                    "filing_date": "2023-11-03", "primary_document": "aapl-20230930.htm",
                    "primary_document_url": expected_url,
                }

        app = Application(
            catalog=Catalog(), catalog_search=None, catalog_refresher=None,
            pipeline=pipeline, worker=pipeline, jobs=jobs, retrieval=None,
            embedder=embedder, index=index, reranker=None, facts=None,
            foreground_timeout_seconds=3, poll_interval_seconds=0.01,
            response_reserve_seconds=0, operation_store=state, selection_store=state,
        )
        app.lifecycle = OperationLifecycle(state, state, 60)
        try:
            operation_id, _ = await app.lifecycle.begin(
                {"company": "AAPL", "period": "FY2023", "form": "10-K"},
                {"status": "ok", "bundles": [{"accessions": [accession]}]},
            )
            result = await app.execute(
                "filings index", {"accessions": [accession], "operation_id": operation_id},
                RequestContext("test-caller", "cli", time.time() + 5),
            )
            job_id = uuid.UUID(result["body"]["jobs"][0]["job_id"])
            job = await jobs.get(job_id)
            assert job.request[PRIMARY_DOCUMENT_FIELD] == "aapl-20230930.htm"
            assert "document" not in job.request
            chunks = await index.count()
            records = await index.search(
                (1.0, 0.0), filters=ChunkFilters(accessions=(accession,)), limit=100,
            )
            assert result["status"] == "ready"
            assert job.status == "ready"
            assert chunks > 0
            assert records
            assert all(record.chunk.accession == accession for record in records)
            assert all(record.chunk.start >= 0 and record.chunk.end > record.chunk.start
                       for record in records)
            assert requests == [("GET", expected_url)]
        finally:
            await http.aclose()

    await exercise()


@pytest.mark.parametrize("transport", ["in_process", "cli", "http"])
def test_commands_return_versioned_envelopes_through_all_transports(transport, tmp_path):
    app, _ = make_application()
    started = asyncio.run(app.execute(
        "filings search", {"company": "EXAMPLE", "period": "FY2025"},
        RequestContext("opaque-key-7", "test", time.time() + 5),
    ))
    operation_id = started["body"]["operation_id"]
    job_id = str(uuid.uuid4())
    app.lifecycle.selections.selections[operation_id]["operation"]["job_ids"] = [job_id]
    requests = {
        "filings search": {"company": "EXAMPLE", "period": "FY2025", "operation_id": operation_id},
        "catalog refresh": {"company": "EXAMPLE", "operation_id": operation_id},
        "jobs status": {"job_id": job_id, "operation_id": operation_id},
        "filings index": {"accessions": ["0000000001-26-000001"], "operation_id": operation_id},
        "evidence search": {"question": "Revenue", "accessions": ["0000000001-26-000001"],
                            "operation_id": operation_id},
        "facts search": {"company": "320193", "period": "FY2025", "concept": "Revenues"},
    }
    if transport == "in_process":
        adapter = InProcessTransport(app, caller="opaque-key-7")
        for command, request in requests.items():
            response = asyncio.run(adapter.execute(command, request, deadline=time.time() + 5))
            assert response["version"] == 1
            assert response["error_class"] is None
            assert response["status"] in {"ok", "queued", "running", "ready", "failed", "timeout", "evidence_absent"}
    elif transport == "cli":
        for command, request in requests.items():
            out = io.StringIO()
            code = cli_main(command.split() + ["--output", "json", "--request-json", "-"],
                            stdin=io.StringIO(json.dumps(request)), stdout=out,
                            application_factory=lambda: app)
            response = json.loads(out.getvalue())
            assert code == 0
            assert response["version"] == 1
            assert response["error_class"] is None
    else:
        adapter = make_http_transport(app, tmp_path / "callers.json", caller="opaque-key-7")
        for command, request in requests.items():
            response = asyncio.run(adapter.execute(
                command, request, deadline=time.time() + 5
            ))
            assert adapter.last_status == 200
            assert response["version"] == RESPONSE_ENVELOPE_VERSION
            assert response["error_class"] is None


def test_all_response_paths_share_the_envelope_version_through_all_transports(tmp_path):
    scenarios = (
        ("ok", {"company": "320193", "period": "FY2025", "concept": "Revenues"}, None),
        ("timeout", {"company": "320193", "period": "FY2025", "concept": "Revenues"}, TimeoutError()),
        ("invalid_request", {"company": "320193", "period": "FY2025", "concept": "Revenues", "extra": 1}, None),
        ("configuration_error", {"company": "320193", "period": "FY2025", "concept": "Revenues"},
         ConfigurationError()),
        ("internal_error", {"company": "320193", "period": "FY2025", "concept": "Revenues"}, RuntimeError()),
    )
    for expected_status, request, dispatch_error in scenarios:
        app, _ = make_application()
        if dispatch_error is not None:
            async def dispatch(*_args, error=dispatch_error, **_kwargs):
                raise error
            app._dispatch = dispatch

        context = RequestContext("test-caller", "test", time.time() + 5)
        application_response = asyncio.run(app.execute("facts search", request, context))

        output = io.StringIO()
        exit_code_result = cli_main(
            ["facts", "search", "--output", "json", "--request-json", "-"],
            stdin=io.StringIO(json.dumps(request)), stdout=output,
            application_factory=lambda application=app: application,
        )
        cli_response = json.loads(output.getvalue())
        http_transport = make_http_transport(
            app, tmp_path / f"callers-{expected_status}.json"
        )
        http_response = asyncio.run(http_transport.execute(
            "facts search", request, deadline=time.time() + 5
        ))

        assert application_response["status"] == expected_status
        assert cli_response["status"] == expected_status
        assert http_response["status"] == expected_status
        expected_http_status = {
            "invalid_request": 400,
            "configuration_error": 500,
            "internal_error": 500,
        }.get(expected_status, 200)
        assert http_transport.last_status == expected_http_status
        assert application_response["version"] == cli_response["version"] == RESPONSE_ENVELOPE_VERSION == 1
        assert http_response["version"] == RESPONSE_ENVELOPE_VERSION
        assert exit_code_result == exit_code(cli_response)


def test_index_budget_returns_recorded_running_job_and_status_survives_deadline_through_both_transports():
    async def exercise():
        app, _ = make_application()
        app.foreground_timeout_seconds = 0.3
        app.response_reserve_seconds = 0.05
        app.lifecycle = OperationLifecycle(app.lifecycle.operations, app.lifecycle.selections, 0.3)
        caller = "budget-expiry"
        started = await app.execute(
            "filings search", {"company": "EXAMPLE", "period": "FY2025"},
            RequestContext(caller, "test", time.time() + 1),
        )
        operation_id = started["body"]["operation_id"]
        indexed = await app.execute(
            "filings index", {"accessions": ["0000000001-26-000001"],
                              "operation_id": operation_id},
            RequestContext(caller, "test", time.time() + 0.3),
        )
        assert indexed["status"] == "running"
        job_id = indexed["body"]["jobs"][0]["job_id"]
        persisted = await app.lifecycle.selections.get(operation_id)
        assert persisted["operation"]["job_ids"] == [job_id]
        await asyncio.sleep(max(0, started["body"]["deadline"] - time.time() + 0.02))

        request = {"job_id": job_id, "operation_id": operation_id}
        in_process = await InProcessTransport(app, caller=caller).execute(
            "jobs status", request, deadline=time.time() + 1,
        )
        cli = await CliTestTransport(app, caller=caller).execute(
            "jobs status", request, deadline=time.time() + 1,
        )
        assert in_process["status"] == cli["status"] == "queued"
        assert in_process["body"]["job_id"] == cli["body"]["job_id"] == job_id

    asyncio.run(exercise())


def test_catalog_step_that_exceeds_operation_deadline_still_returns_timeout():
    async def exercise():
        app, _ = make_application()
        app.foreground_timeout_seconds = 0.1
        app.response_reserve_seconds = 0.01
        app.lifecycle = OperationLifecycle(app.lifecycle.operations, app.lifecycle.selections, 0.1)

        async def slow_filing(accession):
            await asyncio.sleep(0.2)
            return {"accession": accession, "cik": "1", "form": "10-K",
                    "filing_date": "2026-01-01"}

        app.catalog.filing = slow_filing
        started = await app.execute(
            "filings search", {"company": "EXAMPLE", "period": "FY2025"},
            RequestContext("budget-expiry", "test", time.time() + 1),
        )
        response = await app.execute(
            "filings index", {"accessions": ["0000000001-26-000001"],
                              "operation_id": started["body"]["operation_id"]},
            RequestContext("budget-expiry", "test", time.time() + 0.1),
        )
        assert response["status"] == "timeout"
        assert response["body"] == {}

    asyncio.run(exercise())


def test_metacharacter_question_is_forwarded_unchanged_and_not_interpreted():
    app, recorder = make_application()
    question = "'; DROP TABLE filings; $(touch /tmp/nope); `id`; {\"x\": 1}"
    started = asyncio.run(app.execute(
        "filings search", {"company": "EXAMPLE", "period": "FY2025"},
        RequestContext("opaque-caller", "test", time.time() + 5),
    ))
    operation_id = started["body"]["operation_id"]
    response = asyncio.run(app.execute(
        "evidence search", {"question": question, "accessions": ["0000000001-26-000001"],
                            "operation_id": operation_id},
        RequestContext("opaque-caller", "cli", time.time() + 5),
    ))
    assert response["status"] == "evidence_absent"
    assert recorder.query == question
    output = io.StringIO()
    code = cli_main(
        ["evidence", "search", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO(json.dumps({"question": question,
                                      "accessions": ["0000000001-26-000001"],
                                      "operation_id": operation_id})),
        stdout=output, application_factory=lambda: app,
    )
    assert code == 0
    assert recorder.query == question
    assert json.loads(output.getvalue())["status"] == "evidence_absent"


def test_operation_id_validation_is_invalid_request_through_cli():
    app, _ = make_application()
    before = dict(app.lifecycle.operations.operations)
    output = io.StringIO()
    code = cli_main(
        ["catalog", "refresh", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO(json.dumps({"company": "EXAMPLE", "operation_id": "missing"})),
        stdout=output, application_factory=lambda: app,
    )
    response = json.loads(output.getvalue())
    assert code == 2
    assert response["status"] == "invalid_request"
    assert response["error_class"] == "invalid_request"
    assert app.lifecycle.operations.operations == before


@pytest.mark.parametrize(("payload", "status", "code"), [
    ('{}', "invalid_request", 2),
    ('{"company": "320193", "period": "FY2025", "concept": "Revenues"}', "ok", 0),
])
def test_cli_contract_error_mapping(payload, status, code):
    app, _ = make_application()
    out = io.StringIO()
    code_result = cli_main(["facts", "search", "--output", "json", "--request-json", "-"],
                           stdin=io.StringIO(payload), stdout=out,
                           application_factory=lambda: app)
    response = json.loads(out.getvalue())
    assert (response["status"], code_result) == (status, code)


def test_unknown_request_fields_are_invalid_and_response_has_no_path_or_secret():
    app, _ = make_application()
    response = asyncio.run(app.execute(
        "facts search", {"company": "X", "concept": "Revenues", "token": "secret-value"},
        RequestContext("opaque", "test", time.time() + 5),
    ))
    encoded = json.dumps(response)
    assert response["error_class"] == "invalid_request"
    assert "secret-value" not in encoded
    assert "X:\\" not in encoded


@pytest.mark.parametrize(("factory_error", "status", "code"), [
    (ConfigurationError("credential-value"), "configuration_error", 3),
    (RuntimeError("X:/private/secret"), "internal_error", 4),
])
def test_cli_configuration_and_internal_errors_are_safe(factory_error, status, code):
    out, err = io.StringIO(), io.StringIO()

    def factory():
        raise factory_error

    result = cli_main(["facts", "search", "--output", "json", "--request-json", "-"],
                      stdin=io.StringIO('{"company":"X","period":"FY2025","concept":"Revenues"}'),
                      stdout=out, stderr=err, application_factory=factory)
    response = json.loads(out.getvalue())
    assert result == code
    assert response["status"] == status
    assert "credential-value" not in out.getvalue()
    assert "X:/private/secret" not in out.getvalue()


def test_cli_passes_wrapper_caller_opaque_into_application(monkeypatch):
    captured = []
    app, _ = make_application()
    original = app.execute

    async def capture(command, request, context):
        captured.append((context.caller, context.transport))
        return await original(command, request, context)

    app.execute = capture
    monkeypatch.setenv("SEC_RAG_CALLER", "ssh-key-identity opaque")
    result = cli_main(["facts", "search", "--output", "json", "--request-json", "-"],
                      stdin=io.StringIO('{"company":"320193","period":"FY2025","concept":"Revenues"}'),
                      stdout=io.StringIO(), application_factory=lambda: app)
    assert result == 0
    assert captured == [("ssh-key-identity opaque", "cli")]
