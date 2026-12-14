"""Shared observable-state contract for fake and PostgreSQL adapters."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any
from uuid import uuid4

import pytest

from sec_rag.pipeline.database import create_pipeline_engine
from sec_rag.pipeline.state_stores import MemoryStateStores, PostgresStateStores


def run(awaitable: Any) -> Any:
    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


@pytest.fixture(params=["memory", "postgres"], ids=["fake", "postgres"])
def state_stores(request: pytest.FixtureRequest) -> Any:
    if request.param == "memory":
        yield MemoryStateStores()
        return
    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("set SECRAG_PIPELINE_TEST_DATABASE_URL to a disposable PostgreSQL database")
    engine = create_pipeline_engine(database_url)
    try:
        yield PostgresStateStores(engine)
    finally:
        run(engine.dispose())


def test_catalog_refresh_processing_and_selection_retention(state_stores: Any) -> None:
    async def exercise() -> None:
        store = state_stores
        suffix = uuid4().hex[:6]
        cik, accession = f"{int(suffix, 16):010d}", f"{int(suffix, 16):010d}-25-000001"
        metadata = {"accession": accession, "cik": cik, "form": "10-K", "company": "Example"}
        await store.replace_company(cik, "Example Inc", 10.0, "revision-a", ["EX", cik], [metadata])
        assert (await store.company("EX"))["revision"] == "revision-a"
        assert (await store.filing(accession))["processing_state"] == "discovered"
        await store.set_processing_state(accession, "ready")
        await store.replace_company(cik, "Example Inc", 11.0, "revision-b", ["EX", cik], [metadata])
        assert (await store.filing(accession))["processing_state"] == "ready"
        assert (await store.company(cik))["revision"] == "revision-b"
        snapshot_id = f"snapshot-{suffix}"
        snapshot = {"id": snapshot_id, "cik": cik, "revision": "revision-a", "created": 10.0,
                    "recency": True, "selectable": True, "bundles": [{"accessions": [accession]}]}
        await store.save(snapshot)
        assert (await store.get(snapshot_id))["bundles"] == snapshot["bundles"]
        await store.replace_company(cik, "Example Inc", 12.0, "revision-c", ["EX", cik], [metadata])
        assert await store.get(snapshot_id) is not None  # Old snapshots remain available for stale checks.
        with pytest.raises(ValueError):
            await store.set_processing_state(f"{int(suffix, 16):010d}-25-000002", "ready")

    run(exercise())


def test_operation_records_survive_reads_and_updates(state_stores: Any) -> None:
    async def exercise() -> None:
        store = state_stores
        operation_id = f"operation-{uuid4()}"
        original = {"operation_id": operation_id, "created_at": 1.0, "deadline_at": 31.0,
                    "status": "active", "paused_at": None, "completed_at": None}
        await store.create(original)
        assert await store.get_operation(operation_id) == original
        updated = {**original, "deadline_at": 41.0, "status": "needs_user_choice", "paused_at": 20.0}
        await store.update_operation(updated)
        assert await store.get_operation(operation_id) == updated
        assert await store.get_operation("missing") is None

    run(exercise())
