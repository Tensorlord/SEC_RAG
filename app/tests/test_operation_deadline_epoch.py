"""Operation deadlines are wall-clock epoch seconds on every transport and across processes."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import time

import httpx

from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.http_transport import HttpConfig, HttpTransport
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.operation_lifecycle import OperationLifecycle
from sec_rag.pipeline.state_stores import MemoryStateStores
from sec_rag.pipeline.transports import cli_main

OPERATION_TIMEOUT = 60
EPOCH_SANITY_FLOOR = 1_700_000_000  # any real wall-clock time after 2023


class CatalogSearch:
    async def search(self, company, period, form):
        return {"status": "ok", "company": company,
                "bundles": [{"accessions": ["0000000001-26-000001"]}]}


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def make_application(state=None, **overrides):
    state = state if state is not None else MemoryStateStores()
    return Application(
        catalog=None, catalog_search=CatalogSearch(), catalog_refresher=None, pipeline=None,
        worker=None, jobs=FakeJobStore(), retrieval=None, embedder=None, index=None,
        reranker=None, facts=None, foreground_timeout_seconds=OPERATION_TIMEOUT,
        poll_interval_seconds=0.01, response_reserve_seconds=0.01,
        operation_store=state, selection_store=state, **overrides,
    ), state


SEARCH = {"company": "EXAMPLE", "period": "FY2025"}


def search_through_http(app, tmp_path, *, clock=time.time):
    token = "t" * 40
    registry = tmp_path / "callers.json"
    limits = {"read": {"per_minute": 100, "per_day": 1000},
              "filings_index": {"per_minute": 100, "per_day": 1000}}
    registry.write_text(json.dumps({"schema_version": 1, "callers": [{
        "token_sha256": hashlib.sha256(token.encode()).hexdigest(), "caller": "c", "limits": limits,
    }]}), encoding="utf-8")
    transport = HttpTransport(app, HttpConfig(8080, 65536, 5, registry, limits),
                              clock=clock)

    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=transport),
                                     base_url="http://pipeline.test") as client:
            return await client.post("/v2/filings/search", json=SEARCH,
                                     headers={"Authorization": f"Bearer {token}"})

    return asyncio.run(call()).json()


def search_through_cli(app):
    out = io.StringIO()
    code = cli_main(["filings", "search", "--output", "json", "--request-json", "-"],
                    stdin=io.StringIO(json.dumps(SEARCH)), stdout=out,
                    application_factory=lambda: app)
    assert code == 0
    return json.loads(out.getvalue())


def test_returned_deadline_is_epoch_start_plus_operation_timeout():
    clock = Clock(1_800_000_000.0)
    app, _ = make_application(clock=clock)

    response = asyncio.run(app.execute("filings search", SEARCH,
                                       RequestContext("caller", "test", clock.now + 5)))

    assert response["body"]["deadline"] == 1_800_000_000.0 + OPERATION_TIMEOUT


def test_default_clock_returns_wall_clock_deadline_a_remote_caller_can_read():
    app, state = make_application()
    before = time.time()

    response = asyncio.run(app.execute("filings search", SEARCH,
                                       RequestContext("caller", "test", before + 5)))

    after = time.time()
    deadline = response["body"]["deadline"]
    assert deadline > EPOCH_SANITY_FLOOR
    assert before + OPERATION_TIMEOUT <= deadline <= after + OPERATION_TIMEOUT
    record = state.operations[response["body"]["operation_id"]]
    assert record["deadline_at"] == deadline
    assert before <= record["created_at"] <= after


def test_cli_and_http_paths_return_the_same_kind_of_deadline(tmp_path):
    app, _ = make_application()
    before = time.time()

    cli = search_through_cli(app)
    http = search_through_http(app, tmp_path)

    after = time.time()
    for response in (cli, http):
        assert response["status"] == "ok"
        assert before + OPERATION_TIMEOUT <= response["body"]["deadline"] <= after + OPERATION_TIMEOUT


def test_transports_hand_the_application_an_epoch_request_deadline(tmp_path):
    seen = []
    app, _ = make_application()
    original = app.execute

    async def capture(command, request, context):
        seen.append((context.transport, context.deadline))
        return await original(command, request, context)

    app.execute = capture
    before = time.time()
    search_through_cli(app)
    search_through_http(app, tmp_path)
    after = time.time()

    assert [transport for transport, _ in seen] == ["cli", "http"]
    for _, deadline in seen:
        assert before < deadline < after + OPERATION_TIMEOUT


def test_http_request_deadline_follows_the_injected_clock(tmp_path):
    seen = []
    clock = Clock(1_800_000_000.0)
    app, _ = make_application(clock=clock)
    original = app.execute

    async def capture(command, request, context):
        seen.append(context.deadline)
        return await original(command, request, context)

    app.execute = capture
    response = search_through_http(app, tmp_path, clock=clock)

    assert seen == [1_800_000_005.0]
    assert response["body"]["deadline"] == 1_800_000_000.0 + OPERATION_TIMEOUT


def test_record_written_by_one_application_is_read_by_another_process_clock():
    async def exercise():
        state = MemoryStateStores()
        first, _ = make_application(state)  # default clock, as in the CLI or worker process
        started = await first.execute("filings search", SEARCH,
                                      RequestContext("caller", "test", time.time() + 5))
        operation_id = started["body"]["operation_id"]
        request = {**SEARCH, "operation_id": operation_id}

        # A second process shares only the wall clock, here skewed by 30 s; its
        # monotonic origin is unrelated to the first process.
        second_clock = Clock(time.time() + 30)
        second, _ = make_application(state, clock=second_clock)
        resumed = await second.execute("filings search", request,
                                       RequestContext("caller", "test", second_clock.now + 5))
        assert resumed["status"] == "ok"
        assert resumed["body"]["deadline"] == started["body"]["deadline"]

        second_clock.now = started["body"]["deadline"] + 1
        expired = await second.execute("filings search", request,
                                       RequestContext("caller", "test", second_clock.now + 5))
        assert expired["status"] == "timeout"

    asyncio.run(exercise())


def test_lifecycle_default_clock_persists_epoch_values():
    async def exercise():
        state = MemoryStateStores()
        before = time.time()
        operation_id, deadline = await OperationLifecycle(state, state, OPERATION_TIMEOUT).begin(
            SEARCH, {"status": "ok", "bundles": []})
        after = time.time()
        record = state.operations[operation_id]
        assert before <= record["created_at"] <= after
        assert record["deadline_at"] == deadline
        assert before + OPERATION_TIMEOUT <= deadline <= after + OPERATION_TIMEOUT

    asyncio.run(exercise())
