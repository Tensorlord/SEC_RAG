"""Behavioral tests for the shared SEC request budget."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event, text

from sec_rag.pipeline.database import create_pipeline_engine
from sec_rag.pipeline.request_budget import (
    _LOCK_ID,
    FakeRequestBudget,
    PostgresRequestBudget,
    RequestPriority,
)


class Clock:
    def __init__(self) -> None:
        self.current = datetime(2026, 1, 1, tzinfo=UTC)

    def now(self) -> datetime:
        return self.current

    async def sleep(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)
        await asyncio.sleep(0)


class PausedClock(Clock):
    def __init__(self) -> None:
        super().__init__()
        self.sleepers = 0
        self.release = asyncio.Event()

    async def sleep(self, seconds: float) -> None:
        self.sleepers += 1
        await self.release.wait()
        self.release.clear()
        self.sleepers -= 1

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)
        self.release.set()


@pytest.mark.asyncio
async def test_concurrent_callers_never_exceed_total_rolling_window() -> None:
    clock = Clock()
    budget = FakeRequestBudget(8, 6, clock=clock)
    granted: list[datetime] = []

    async def caller() -> None:
        await budget.acquire(RequestPriority.BACKGROUND)
        granted.append(clock.now())

    await asyncio.gather(*(caller() for _ in range(24)))
    instants = sorted(granted)
    for start in instants:
        assert sum(start <= instant < start + timedelta(seconds=1) for instant in instants) <= 8


@pytest.mark.asyncio
async def test_foreground_reservation_applies_when_background_waiters_are_queued() -> None:
    clock = PausedClock()
    budget = FakeRequestBudget(8, 6, clock=clock)
    grants: list[tuple[RequestPriority, datetime]] = []

    async def call(priority: RequestPriority) -> None:
        await budget.acquire(priority)
        grants.append((priority, clock.now()))

    background = [asyncio.create_task(call(RequestPriority.BACKGROUND)) for _ in range(12)]
    while len(grants) < 8 or clock.sleepers < 4:
        await asyncio.sleep(0)
    foreground = [asyncio.create_task(call(RequestPriority.FOREGROUND)) for _ in range(6)]
    await asyncio.sleep(0)
    clock.advance(1)
    await asyncio.gather(*foreground)
    post_window = [
        priority for priority, instant in grants if instant == clock.now()
    ]
    assert post_window.count(RequestPriority.FOREGROUND) == 6
    assert post_window.count(RequestPriority.BACKGROUND) <= 2
    for task in background:
        if not task.done():
            task.cancel()
    await asyncio.gather(*background, return_exceptions=True)


def test_budget_requires_positive_background_capacity() -> None:
    with pytest.raises(ValueError, match="less than total_rate"):
        FakeRequestBudget(8, 8)


@pytest.mark.asyncio
async def test_background_uses_unused_foreground_share_and_is_not_starved() -> None:
    clock = Clock()
    budget = FakeRequestBudget(8, 6, clock=clock)
    granted: list[datetime] = []

    async def call() -> None:
        await budget.acquire(RequestPriority.BACKGROUND)
        granted.append(clock.now())

    await asyncio.gather(*(call() for _ in range(8)))
    assert len(granted) == 8
    assert granted[-1] - granted[0] < timedelta(seconds=2)


def test_postgres_concurrent_budget_is_global() -> None:
    """Separate adapters coordinate their grants in the disposable database."""
    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("set SECRAG_PIPELINE_TEST_DATABASE_URL to a disposable PostgreSQL database")
    engine = create_pipeline_engine(database_url)
    budget1 = PostgresRequestBudget(engine, 8, 6)
    budget2 = PostgresRequestBudget(engine, 8, 6)
    grants: list[datetime] = []

    @event.listens_for(engine.sync_engine, "after_cursor_execute")
    def record_grant(connection, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        if "INSERT INTO pipeline.sec_request_grants" in statement:
            grants.append(parameters["granted_at"])

    async def exercise() -> None:
        async def caller(budget: PostgresRequestBudget) -> None:
            await budget.acquire(RequestPriority.BACKGROUND)

        try:
            await asyncio.gather(*(caller(budget1 if i % 2 else budget2) for i in range(16)))
        finally:
            await engine.dispose()

    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())
    assert len(grants) == 16
    grants.sort()
    for start in grants:
        assert sum(start <= instant < start + timedelta(seconds=1) for instant in grants) <= 8


def test_postgres_grant_time_is_read_after_advisory_lock_release() -> None:
    """A queued grant must use the clock value at the point the lock is acquired."""
    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("set SECRAG_PIPELINE_TEST_DATABASE_URL to a disposable PostgreSQL database")

    class MutableClock:
        def __init__(self) -> None:
            self.current = datetime.now(UTC)

        def now(self) -> datetime:
            return self.current

        async def sleep(self, seconds: float) -> None:
            await asyncio.sleep(seconds)

    engine = create_pipeline_engine(database_url)
    clock = MutableClock()
    budget = PostgresRequestBudget(engine, 8, 6, clock=clock)

    async def exercise() -> None:
        try:
            async with engine.begin() as locker:
                previous_id = await locker.scalar(
                    text("SELECT coalesce(max(id), 0) FROM pipeline.sec_request_grants")
                )
                await locker.execute(
                    text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": _LOCK_ID}
                )
                acquire = asyncio.create_task(budget.acquire(RequestPriority.BACKGROUND))
                deadline = time.monotonic() + 5
                waiting = False
                while time.monotonic() < deadline:
                    async with engine.connect() as observer:
                        waiting = await observer.scalar(
                            text(
                                "SELECT EXISTS (SELECT 1 FROM pg_stat_activity "
                                "WHERE wait_event_type = 'Lock' AND wait_event = 'advisory' "
                                "AND query LIKE '%pg_advisory_xact_lock%')"
                            )
                        )
                    if waiting:
                        break
                    await asyncio.sleep(0.01)
                assert waiting, "budget acquire did not wait on the held advisory lock"
                released_at = clock.current + timedelta(seconds=2)
                clock.current = released_at
            await acquire
            async with engine.connect() as connection:
                grant_id = await connection.scalar(
                    text("SELECT max(id) FROM pipeline.sec_request_grants WHERE id > :id"),
                    {"id": previous_id},
                )
                granted_at = await connection.scalar(
                    text("SELECT granted_at FROM pipeline.sec_request_grants WHERE id = :id"),
                    {"id": grant_id},
                )
            assert granted_at >= released_at
        finally:
            await engine.dispose()

    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())
