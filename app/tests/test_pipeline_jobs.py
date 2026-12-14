"""Shared behavioral contract for the in-memory and Postgres JobStore."""

from __future__ import annotations

import asyncio
import sys
import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from sec_rag.pipeline.job_store import (
    FakeJobStore,
    JobStore,
    LeaseLost,
    PostgresJobStore,
)


def _run(awaitable: Any) -> Any:
    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


@pytest.fixture(params=["fake", "postgres"], ids=["fake", "postgres"])
def job_store(request: pytest.FixtureRequest, pipeline_contract_engine: Any) -> Any:
    if request.param == "fake":
        return FakeJobStore()
    engine: AsyncEngine = pipeline_contract_engine
    if not isinstance(engine, AsyncEngine):
        pytest.skip("job-store Postgres cases require SECRAG_PIPELINE_TEST_DATABASE_URL and an Alembic-upgraded disposable database")
    async def clear_jobs() -> None:
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM pipeline.jobs"))

    _run(clear_jobs())
    return PostgresJobStore(engine)


def _exercise_contract(store: JobStore) -> None:
    async def run() -> None:
        key = f"contract-{uuid.uuid4()}"
        request = {"accession": "0000000001-25-000001", "options": {"force": False}}
        created = await store.ensure(key, request)
        assert created.status == "queued"
        assert await store.ensure(key, request) == created
        with pytest.raises(ValueError):
            await store.ensure(key, {"accession": "different"})

        claimed = await store.claim("worker-a", lease_seconds=30)
        assert claimed is not None
        assert claimed.id == created.id
        assert claimed.lease_token
        assert claimed.generation
        assert await store.claim("worker-b", lease_seconds=30) is None

        await store.heartbeat(created.id, claimed.lease_token, lease_seconds=30)
        progress = {"stage": "index", "completed": 2, "total": 3}
        updated = await store.update_progress(created.id, claimed.lease_token, progress)
        assert updated.progress == progress

        manifest = {"accession": request["accession"], "chunks": 3}
        published = await store.publish(created.id, claimed.lease_token, manifest)
        assert published.status == "ready"
        assert published.manifest == manifest
        assert await store.publish(created.id, claimed.lease_token, manifest) == published
        with pytest.raises(LeaseLost):
            await store.update_progress(created.id, claimed.lease_token, {"stage": "bad"})

        retry = await store.ensure(f"retry-{uuid.uuid4()}", request)
        old_claim = await store.claim("worker-a", lease_seconds=0.01)
        assert old_claim is not None and old_claim.id == retry.id
        await asyncio.sleep(0.03)
        new_claim = await store.claim("worker-b", lease_seconds=30)
        assert new_claim is not None and new_claim.id == retry.id
        assert old_claim.generation in new_claim.abandoned_generations
        assert await store.take_abandoned_generations(retry.id) == (old_claim.generation,)
        assert await store.take_abandoned_generations(retry.id) == ()
        with pytest.raises(LeaseLost):
            await store.heartbeat(retry.id, old_claim.lease_token, lease_seconds=30)
        await store.fail(retry.id, new_claim.lease_token, {"kind": "provider_error"})
        failed = await store.get(retry.id)
        assert failed.status == "failed" and failed.error == {"kind": "provider_error"}

        releasable = await store.ensure(f"release-{uuid.uuid4()}", request)
        lock = await store.claim("worker-a", lease_seconds=30)
        assert lock is not None and lock.id == releasable.id
        await store.release(releasable.id, lock.lease_token)
        assert (await store.get(releasable.id)).status == "queued"
        assert await store.take_abandoned_generations(releasable.id) == (lock.generation,)

    _run(run())


def test_job_store_contract(job_store: JobStore) -> None:
    _exercise_contract(job_store)


def test_two_concurrent_workers_cannot_claim_one_job(job_store: JobStore) -> None:
    async def run() -> None:
        created = await job_store.ensure(f"race-{uuid.uuid4()}", {"x": 1})
        first, second = await asyncio.gather(
            job_store.claim("worker-a"), job_store.claim("worker-b")
        )
        assert sum(job is not None for job in (first, second)) == 1
        assert (first or second).id == created.id  # type: ignore[union-attr]

    _run(run())


def test_failed_job_is_requeued_once_and_its_generation_is_abandoned(job_store: JobStore) -> None:
    async def run() -> None:
        created = await job_store.ensure(f"requeue-{uuid.uuid4()}", {"accession": "A-1"})
        claimed = await job_store.claim("worker-a", lease_seconds=30)
        assert claimed is not None and claimed.generation
        await job_store.update_progress(created.id, claimed.lease_token, {"embedded": {"n": 1}})
        await job_store.fail(created.id, claimed.lease_token, {"type": "provider_error"})

        first, second = await asyncio.gather(
            job_store.requeue_failed(created.id), job_store.requeue_failed(created.id)
        )

        for job in (first, second):
            assert job.id == created.id and job.status == "queued"
            assert job.error is None and job.generation is None
            assert job.progress == {"embedded": {"n": 1}}  # a retry keeps the embedding checkpoint
        assert await job_store.take_abandoned_generations(created.id) == (claimed.generation,)
        again = await job_store.claim("worker-b", lease_seconds=30)
        assert again is not None and again.id == created.id and again.generation != claimed.generation
        # Only a failed job is requeued: a running one is returned unchanged.
        assert (await job_store.requeue_failed(created.id)).status == "running"

    _run(run())


def test_jobs_are_listed_by_accession_and_status_in_creation_order(job_store: JobStore) -> None:
    async def run() -> None:
        first = await job_store.ensure(f"list-{uuid.uuid4()}", {"accession": "A-1", "n": 1})
        claimed = await job_store.claim("worker-a", lease_seconds=30)
        assert claimed is not None and claimed.id == first.id
        await job_store.fail(first.id, claimed.lease_token, {"type": "x"})
        second = await job_store.ensure(f"list-{uuid.uuid4()}", {"accession": "A-1", "n": 2})
        await job_store.ensure(f"list-{uuid.uuid4()}", {"accession": "A-2"})

        assert [job.id for job in await job_store.list_for_accession("A-1", ("queued", "failed"))] == [
            first.id, second.id]
        assert [job.id for job in await job_store.list_for_accession("A-1", ("queued",))] == [second.id]
        assert await job_store.list_for_accession("A-3", ("queued", "failed")) == []

    _run(run())


def test_reclaims_count_claims_after_lease_loss_and_reset_when_a_failed_job_is_requeued(
    job_store: JobStore,
) -> None:
    async def run() -> None:
        older = await job_store.ensure(f"reclaim-{uuid.uuid4()}", {"accession": "R-1"})
        newer = await job_store.ensure(f"reclaim-{uuid.uuid4()}", {"accession": "R-2"})
        first = await job_store.claim("worker-a", lease_seconds=0.01)
        assert first is not None and first.id == older.id and first.reclaims == 0
        await asyncio.sleep(0.03)
        second = await job_store.claim("worker-b", lease_seconds=0.01)
        # An expired lease on the oldest job is taken again before any newer queued job.
        assert second is not None and second.id == older.id and second.reclaims == 1
        await asyncio.sleep(0.03)
        third = await job_store.claim("worker-c", lease_seconds=30)
        assert third is not None and third.id == older.id and third.reclaims == 2

        # A deliberate release is not a lost lease.
        await job_store.release(older.id, third.lease_token)
        fourth = await job_store.claim("worker-d", lease_seconds=30)
        assert fourth is not None and fourth.id == older.id and fourth.reclaims == 2

        await job_store.fail(older.id, fourth.lease_token, {"type": "x"})
        requeued = await job_store.requeue_failed(older.id)
        assert requeued.status == "queued" and requeued.reclaims == 0
        assert (await job_store.get(newer.id)).reclaims == 0

    _run(run())
