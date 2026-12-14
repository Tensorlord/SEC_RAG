from __future__ import annotations

import asyncio
import time
import uuid

from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.facts_refresh import TrackedCompany
from sec_rag.pipeline.facts_refresh_service import run_refresh
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.operation_lifecycle import OperationLifecycle
from sec_rag.pipeline.request_budget import RequestPriority
from sec_rag.pipeline.state_stores import MemoryStateStores
from sec_rag.pipeline.worker_service import run_worker


class Catalog:
    async def filing(self, accession):
        return {"cik": "1", "form": "10-K", "filing_date": "2026-01-01"}


class Pipeline:
    async def submit(self, key, request):
        return await self.store.ensure(key, request)


def test_index_wait_is_bounded_by_foreground_budget():
    async def exercise():
        now = [10.0]
        store = FakeJobStore()
        pipeline = Pipeline()
        pipeline.store = store

        async def sleep(seconds):
            now[0] += seconds

        state = MemoryStateStores()
        lifecycle = OperationLifecycle(state, state, 2, clock=lambda: now[0])
        operation_id, _ = await lifecycle.begin(
            {"company": "EXAMPLE", "period": "FY2025"},
            {"status": "ok", "bundles": [{"accessions": ["0000000001-26-000001"]}]},
        )

        app = Application(
            catalog=Catalog(), catalog_search=None, catalog_refresher=None,
            pipeline=pipeline, worker=None, jobs=store, retrieval=None,
            embedder=None, index=None, reranker=None, facts=None,
            foreground_timeout_seconds=2, poll_interval_seconds=0.5,
            response_reserve_seconds=0.5,
            clock=lambda: now[0], sleep=sleep, operation_store=state, selection_store=state,
        )
        response = await app.execute(
            "filings index", {"accessions": ["0000000001-26-000001"], "operation_id": operation_id},
            RequestContext("caller", "test", 100),
        )
        assert response["status"] == "running"
        assert now[0] == 11.5

    asyncio.run(exercise())


def test_worker_failure_is_recorded_and_returned_by_index_request():
    async def exercise():
        store = FakeJobStore()

        class FailingPipeline(Pipeline):
            async def submit(self, key, request):
                return await store.ensure(key, request)

        state = MemoryStateStores()
        operation_id, _ = await OperationLifecycle(state, state, 10).begin(
            {"company": "EXAMPLE", "period": "FY2025"},
            {"status": "ok", "bundles": [{"accessions": ["0000000001-26-000001"]}]},
        )

        class FailedWorker:
            async def run_once(self, worker_id):
                job = await store.claim(worker_id)
                await store.fail(job.id, job.lease_token, {"type": "RuntimeError"})
                raise RuntimeError("stage failed")

        app = Application(
            catalog=Catalog(), catalog_search=None, catalog_refresher=None,
            pipeline=FailingPipeline(), worker=FailedWorker(), jobs=store, retrieval=None,
            embedder=None, index=None, reranker=None, facts=None,
            foreground_timeout_seconds=0, poll_interval_seconds=0.01,
            response_reserve_seconds=0,
            operation_store=state, selection_store=state,
        )
        app.lifecycle = OperationLifecycle(state, state, 10)
        response = await app.execute(
            "filings index", {"accessions": ["0000000001-26-000001"], "operation_id": operation_id},
            RequestContext("caller", "test", time.time() + 5),
        )
        assert response["status"] == "failed"
        job = await store.get(uuid.UUID(response["body"]["jobs"][0]["job_id"]))
        assert job.error == {"type": "RuntimeError"}

    asyncio.run(exercise())


def test_worker_service_cancels_active_operation_on_shutdown():
    async def exercise():
        stop = asyncio.Event()
        cancelled = asyncio.Event()

        class BlockingPipeline:
            async def run_once(self, worker_id):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

        service = asyncio.create_task(run_worker(BlockingPipeline(), stop))
        await asyncio.sleep(0)
        stop.set()
        await asyncio.wait_for(service, timeout=1)
        assert cancelled.is_set()

    asyncio.run(exercise())


def test_facts_entrypoint_uses_shared_client_with_background_priority():
    class FakeSecHttp:
        def __init__(self):
            self.priorities = []

        async def get_json(self, url, *, priority):
            self.priorities.append(priority)
            if "submissions" in url:
                return {"filings": {"recent": {
                    "form": ["10-Q"], "filingDate": ["2026-02-01"],
                }}}
            return {"facts": {}}

    async def exercise():
        client = FakeSecHttp()
        result = await run_refresh(
            client,
            companies=[TrackedCompany("1", "EXAMPLE", "2026-01-01")],
            fact_loader=lambda *args, **kwargs: 1,
        )
        assert result == {"1": 1}
        assert client.priorities == [RequestPriority.BACKGROUND, RequestPriority.BACKGROUND]

    asyncio.run(exercise())
