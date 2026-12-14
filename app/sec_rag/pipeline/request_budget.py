"""Shared, priority-aware budget for SEC HTTP requests."""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Protocol

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

_WINDOW = timedelta(seconds=1)
_LOCK_ID = 814_552_103


class RequestPriority(StrEnum):
    FOREGROUND = "foreground"
    BACKGROUND = "background"


class Clock(Protocol):
    def now(self) -> datetime: ...

    async def sleep(self, seconds: float) -> None: ...


class RequestBudget(Protocol):
    async def acquire(self, priority: RequestPriority) -> None: ...


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


def _validate_rates(total_rate: int, foreground_share: int) -> None:
    if total_rate < 1 or total_rate > 10:
        raise ValueError("total_rate must be between 1 and the SEC limit of 10")
    if foreground_share < 1 or foreground_share >= total_rate:
        raise ValueError("foreground_share must be between 1 and less than total_rate")


class FakeRequestBudget:
    """In-memory implementation for deterministic tests and local composition."""

    def __init__(self, total_rate: int, foreground_share: int, *, clock: Clock | None = None):
        _validate_rates(total_rate, foreground_share)
        self.total_rate = total_rate
        self.foreground_share = foreground_share
        self.clock = clock or _SystemClock()
        self._grants: deque[tuple[datetime, RequestPriority]] = deque()
        self._foreground_waiters = 0
        self._lock = asyncio.Lock()

    async def acquire(self, priority: RequestPriority) -> None:
        """Wait for one request permit; no lock remains held after return."""
        if not isinstance(priority, RequestPriority):
            priority = RequestPriority(priority)
        if priority is RequestPriority.FOREGROUND:
            async with self._lock:
                self._foreground_waiters += 1
        try:
            while True:
                async with self._lock:
                    now = self.clock.now()
                    while self._grants and now - self._grants[0][0] >= _WINDOW:
                        self._grants.popleft()
                    background_limit = (
                        self.total_rate
                        if self._foreground_waiters == 0
                        else self.total_rate - self.foreground_share
                    )
                    background_count = sum(
                        kind is RequestPriority.BACKGROUND for _, kind in self._grants
                    )
                    allowed = len(self._grants) < self.total_rate and (
                        priority is RequestPriority.FOREGROUND
                        or background_count < background_limit
                    )
                    if allowed:
                        self._grants.append((now, priority))
                        return
                    delay = max(
                        0.001,
                        (self._grants[0][0] + _WINDOW - now).total_seconds(),
                    )
                await self.clock.sleep(delay)
        finally:
            if priority is RequestPriority.FOREGROUND:
                async with self._lock:
                    self._foreground_waiters -= 1


class PostgresRequestBudget:
    """Postgres-backed rolling-window budget shared by independent workers."""

    def __init__(
        self,
        engine: AsyncEngine,
        total_rate: int,
        foreground_share: int,
        *,
        clock: Clock | None = None,
    ):
        _validate_rates(total_rate, foreground_share)
        self.engine = engine
        self.total_rate = total_rate
        self.foreground_share = foreground_share
        self.clock = clock or _SystemClock()

    async def acquire(self, priority: RequestPriority) -> None:
        """Wait for a globally serialized permit, then release DB resources."""
        if not isinstance(priority, RequestPriority):
            priority = RequestPriority(priority)
        waiter_id = uuid.uuid4()
        async with self.engine.begin() as connection:
            await connection.execute(
                text("INSERT INTO pipeline.sec_request_waiters (id, priority) VALUES (:id, :priority)"),
                {"id": waiter_id, "priority": priority.value},
            )
        try:
            while True:
                async with self.engine.begin() as connection:
                    await connection.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": _LOCK_ID})
                    now = self.clock.now()
                    await connection.execute(
                        text("DELETE FROM pipeline.sec_request_grants WHERE granted_at <= :cutoff"),
                        {"cutoff": now - _WINDOW},
                    )
                    counts = (
                        await connection.execute(
                            text(
                                "SELECT count(*) AS total, "
                                "count(*) FILTER (WHERE priority = 'background') AS background "
                                "FROM pipeline.sec_request_grants WHERE granted_at > :cutoff"
                            ),
                            {"cutoff": now - _WINDOW},
                        )
                    ).mappings().one()
                    foreground_waiting = (
                        await connection.execute(
                            text(
                                "SELECT EXISTS (SELECT 1 FROM pipeline.sec_request_waiters "
                                "WHERE priority = 'foreground' AND id <> :id)"
                            ),
                            {"id": waiter_id},
                        )
                    ).scalar_one()
                    bg_limit = (
                        self.total_rate
                        if not foreground_waiting and priority is RequestPriority.BACKGROUND
                        else self.total_rate - self.foreground_share
                    )
                    allowed = counts["total"] < self.total_rate and (
                        priority is RequestPriority.FOREGROUND or counts["background"] < bg_limit
                    )
                    if allowed:
                        await connection.execute(
                            text(
                                "INSERT INTO pipeline.sec_request_grants (granted_at, priority) "
                                "VALUES (:granted_at, :priority)"
                            ),
                            {"granted_at": now, "priority": priority.value},
                        )
                        await connection.execute(
                            text("DELETE FROM pipeline.sec_request_waiters WHERE id = :id"),
                            {"id": waiter_id},
                        )
                        return
                    oldest = (
                        await connection.execute(
                            text("SELECT min(granted_at) FROM pipeline.sec_request_grants")
                        )
                    ).scalar_one()
                delay = max(0.001, (oldest + _WINDOW - now).total_seconds())
                await self.clock.sleep(delay)
        except BaseException:
            async with self.engine.begin() as connection:
                await connection.execute(
                    text("DELETE FROM pipeline.sec_request_waiters WHERE id = :id"),
                    {"id": waiter_id},
                )
            raise
