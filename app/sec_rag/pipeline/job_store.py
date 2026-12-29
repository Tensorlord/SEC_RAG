"""Job persistence port and adapters for pipeline workers."""

from __future__ import annotations

import asyncio
import copy
import uuid
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import JSON, Column, DateTime, Integer, MetaData, String, Table, select, update
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine

# How long a claimed job stays owned without a heartbeat before another worker may reclaim it.
JOB_LEASE_SECONDS = 60.0


class LeaseLost(RuntimeError):
    """Raised when a worker tries to mutate a job it no longer owns."""


@dataclass(frozen=True)
class Job:
    id: uuid.UUID
    idempotency_key: str
    request: dict[str, Any]
    status: str
    generation: str | None = None
    lease_token: str | None = None
    lease_expires_at: datetime | None = None
    progress: dict[str, Any] | None = None
    manifest: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    abandoned_generations: tuple[str, ...] = ()
    # How many times the job was claimed again after its worker lost the lease.
    reclaims: int = 0


class JobStore(Protocol):
    async def ensure(self, idempotency_key: str, request: Mapping[str, Any]) -> Job: ...

    async def get(self, job_id: uuid.UUID) -> Job: ...

    async def claim(self, worker_id: str, lease_seconds: float = JOB_LEASE_SECONDS) -> Job | None: ...

    async def heartbeat(self, job_id: uuid.UUID, lease_token: str, lease_seconds: float = JOB_LEASE_SECONDS) -> Job: ...

    async def update_progress(
        self, job_id: uuid.UUID, lease_token: str, progress: Mapping[str, Any]
    ) -> Job: ...

    async def publish(
        self, job_id: uuid.UUID, lease_token: str, manifest: Mapping[str, Any]
    ) -> Job: ...

    async def fail(self, job_id: uuid.UUID, lease_token: str, error: Mapping[str, Any]) -> Job: ...

    async def release(self, job_id: uuid.UUID, lease_token: str) -> Job: ...

    async def take_abandoned_generations(self, job_id: uuid.UUID) -> tuple[str, ...]: ...

    async def requeue_failed(self, job_id: uuid.UUID) -> Job: ...

    async def requeue_lost(self, job_id: uuid.UUID, generation: str) -> Job:
        """Queue a ready job again when it still publishes ``generation``, which the index lost.

        The job keeps its progress and its published generation becomes abandoned. A job that
        is not ready, or publishes another generation by now, is returned unchanged.
        """
        ...

    async def list_for_accession(
        self, accession: str, statuses: Collection[str]
    ) -> list[Job]: ...

    async def ready_manifests(self, accession: str) -> list[tuple[uuid.UUID, dict[str, Any]]]:
        """The id and manifest of each ready job of a filing, oldest first.

        Unlike ``list_for_accession`` it does not read the jobs' embedding checkpoints.
        """
        ...


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _copy_job(job: Job) -> Job:
    return copy.deepcopy(job)


class FakeJobStore:
    """Concurrency-safe in-memory implementation of the JobStore contract."""

    def __init__(self) -> None:
        self._jobs: dict[uuid.UUID, Job] = {}
        self._keys: dict[str, uuid.UUID] = {}
        self._lock = asyncio.Lock()

    async def ensure(self, idempotency_key: str, request: Mapping[str, Any]) -> Job:
        async with self._lock:
            request_copy = copy.deepcopy(dict(request))
            if idempotency_key in self._keys:
                job = self._jobs[self._keys[idempotency_key]]
                if job.request != request_copy:
                    raise ValueError("idempotency key already belongs to a different request")
                return _copy_job(job)
            job = Job(uuid.uuid4(), idempotency_key, request_copy, "queued")
            self._jobs[job.id] = job
            self._keys[idempotency_key] = job.id
            return _copy_job(job)

    async def get(self, job_id: uuid.UUID) -> Job:
        async with self._lock:
            try:
                return _copy_job(self._jobs[job_id])
            except KeyError as exc:
                raise KeyError(f"unknown job {job_id}") from exc

    async def claim(self, worker_id: str, lease_seconds: float = JOB_LEASE_SECONDS) -> Job | None:
        del worker_id  # ownership is represented by the unguessable lease token
        async with self._lock:
            now = _utcnow()
            for job in list(self._jobs.values()):  # insertion order is creation order
                expired = (
                    job.status == "running"
                    and job.lease_expires_at is not None
                    and job.lease_expires_at <= now
                )
                if job.status != "queued" and not expired:
                    continue
                abandoned = job.abandoned_generations
                if expired and job.generation:
                    abandoned += (job.generation,)
                claimed = Job(
                    id=job.id,
                    idempotency_key=job.idempotency_key,
                    request=job.request,
                    status="running",
                    generation=str(uuid.uuid4()),
                    lease_token=str(uuid.uuid4()),
                    lease_expires_at=now + timedelta(seconds=lease_seconds),
                    progress=job.progress,
                    abandoned_generations=abandoned,
                    reclaims=job.reclaims + (1 if expired else 0),
                )
                self._jobs[job.id] = claimed
                return _copy_job(claimed)
            return None

    async def _owned(self, job_id: uuid.UUID, lease_token: str) -> Job:
        job = self._jobs.get(job_id)
        if (
            job is None
            or job.status != "running"
            or job.lease_token != lease_token
            or job.lease_expires_at is None
            or job.lease_expires_at <= _utcnow()
        ):
            raise LeaseLost(f"lease for job {job_id} is no longer valid")
        return job

    async def heartbeat(self, job_id: uuid.UUID, lease_token: str, lease_seconds: float = JOB_LEASE_SECONDS) -> Job:
        async with self._lock:
            job = await self._owned(job_id, lease_token)
            updated = Job(**{**job.__dict__, "lease_expires_at": _utcnow() + timedelta(seconds=lease_seconds)})
            self._jobs[job_id] = updated
            return _copy_job(updated)

    async def update_progress(
        self, job_id: uuid.UUID, lease_token: str, progress: Mapping[str, Any]
    ) -> Job:
        async with self._lock:
            job = await self._owned(job_id, lease_token)
            updated = Job(**{**job.__dict__, "progress": copy.deepcopy(dict(progress))})
            self._jobs[job_id] = updated
            return _copy_job(updated)

    async def publish(self, job_id: uuid.UUID, lease_token: str, manifest: Mapping[str, Any]) -> Job:
        async with self._lock:
            job = self._jobs.get(job_id)
            manifest_copy = copy.deepcopy(dict(manifest))
            if job and job.status == "ready" and job.lease_token == lease_token:
                if job.manifest == manifest_copy:
                    return _copy_job(job)
                raise ValueError("published manifest cannot be changed") from None
            job = await self._owned(job_id, lease_token)
            updated = Job(**{**job.__dict__, "status": "ready", "manifest": manifest_copy})
            self._jobs[job_id] = updated
            return _copy_job(updated)

    async def fail(self, job_id: uuid.UUID, lease_token: str, error: Mapping[str, Any]) -> Job:
        async with self._lock:
            job = await self._owned(job_id, lease_token)
            updated = Job(**{**job.__dict__, "status": "failed", "error": copy.deepcopy(dict(error))})
            self._jobs[job_id] = updated
            return _copy_job(updated)

    async def release(self, job_id: uuid.UUID, lease_token: str) -> Job:
        async with self._lock:
            job = await self._owned(job_id, lease_token)
            updated = Job(
                id=job.id, idempotency_key=job.idempotency_key, request=job.request,
                status="queued", progress=job.progress, reclaims=job.reclaims,
                abandoned_generations=(
                    job.abandoned_generations + (job.generation,)
                    if job.generation
                    else job.abandoned_generations
                ),
            )
            self._jobs[job_id] = updated
            return _copy_job(updated)

    async def take_abandoned_generations(self, job_id: uuid.UUID) -> tuple[str, ...]:
        async with self._lock:
            job = self._jobs[job_id]
            abandoned = job.abandoned_generations
            self._jobs[job_id] = Job(**{**job.__dict__, "abandoned_generations": ()})
            return abandoned

    async def requeue_failed(self, job_id: uuid.UUID) -> Job:
        async with self._lock:
            job = self._jobs[job_id]
            if job.status != "failed":
                return _copy_job(job)
            requeued = Job(
                id=job.id, idempotency_key=job.idempotency_key, request=job.request,
                status="queued", progress=job.progress,
                abandoned_generations=(
                    job.abandoned_generations + (job.generation,)
                    if job.generation
                    else job.abandoned_generations
                ),
            )
            self._jobs[job_id] = requeued
            return _copy_job(requeued)

    async def requeue_lost(self, job_id: uuid.UUID, generation: str) -> Job:
        async with self._lock:
            job = self._jobs[job_id]
            if job.status != "ready" or (job.manifest or {}).get("generation") != generation:
                return _copy_job(job)
            requeued = Job(
                id=job.id, idempotency_key=job.idempotency_key, request=job.request,
                status="queued", progress=job.progress,
                abandoned_generations=job.abandoned_generations + (generation,),
            )
            self._jobs[job_id] = requeued
            return _copy_job(requeued)

    async def list_for_accession(
        self, accession: str, statuses: Collection[str]
    ) -> list[Job]:
        async with self._lock:
            return [
                _copy_job(job) for job in self._jobs.values()  # insertion order is creation order
                if job.request.get("accession") == accession and job.status in statuses
            ]

    async def ready_manifests(self, accession: str) -> list[tuple[uuid.UUID, dict[str, Any]]]:
        async with self._lock:
            return [
                (job.id, copy.deepcopy(job.manifest or {})) for job in self._jobs.values()
                if job.request.get("accession") == accession and job.status == "ready"
            ]


_metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
_jobs = Table(
    "jobs",
    _metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("idempotency_key", String, nullable=False, unique=True),
    Column("request", _json_type, nullable=False),
    Column("status", String, nullable=False),
    Column("worker_id", String),
    Column("generation", UUID(as_uuid=True)),
    Column("lease_token", UUID(as_uuid=True)),
    Column("lease_expires_at", DateTime(timezone=True)),
    Column("progress", _json_type),
    Column("manifest", _json_type),
    Column("error", _json_type),
    Column("abandoned_generations", _json_type, nullable=False),
    Column("reclaims", Integer, nullable=False, server_default="0"),
    Column("created_at", DateTime(timezone=True), nullable=False),
    schema="pipeline",
)


def _to_job(row: Any) -> Job:
    return Job(
        id=row.id,
        idempotency_key=row.idempotency_key,
        request=row.request,
        status=row.status,
        generation=str(row.generation) if row.generation else None,
        lease_token=str(row.lease_token) if row.lease_token else None,
        lease_expires_at=row.lease_expires_at,
        progress=row.progress,
        manifest=row.manifest,
        error=row.error,
        abandoned_generations=tuple(row.abandoned_generations or ()),
        reclaims=row.reclaims,
    )


class PostgresJobStore:
    """Postgres adapter using row locks for atomic claims and state changes."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def ensure(self, idempotency_key: str, request: Mapping[str, Any]) -> Job:
        values = dict(request)
        async with self._engine.begin() as connection:
            result = await connection.execute(
                pg_insert(_jobs)
                .values(
                    id=uuid.uuid4(), idempotency_key=idempotency_key, request=values,
                    status="queued", abandoned_generations=[], created_at=_utcnow(),
                )
                .on_conflict_do_nothing(index_elements=[_jobs.c.idempotency_key])
                .returning(_jobs)
            )
            row = result.fetchone()
            if row is None:
                row = (
                    await connection.execute(
                        select(_jobs).where(_jobs.c.idempotency_key == idempotency_key).with_for_update()
                    )
                ).fetchone()
                if row.request != values:
                    raise ValueError("idempotency key already belongs to a different request")
            return _to_job(row)

    async def get(self, job_id: uuid.UUID) -> Job:
        async with self._engine.connect() as connection:
            row = (await connection.execute(select(_jobs).where(_jobs.c.id == job_id))).fetchone()
        if row is None:
            raise KeyError(f"unknown job {job_id}")
        return _to_job(row)

    async def claim(self, worker_id: str, lease_seconds: float = JOB_LEASE_SECONDS) -> Job | None:
        now = _utcnow()
        async with self._engine.begin() as connection:
            row = (
                await connection.execute(
                    select(_jobs)
                    .where(
                        (_jobs.c.status == "queued")
                        | ((_jobs.c.status == "running") & (_jobs.c.lease_expires_at <= now))
                    )
                    .order_by(_jobs.c.created_at, _jobs.c.id)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
            ).fetchone()
            if row is None:
                return None
            abandoned = list(row.abandoned_generations or [])
            if row.status == "running" and row.generation:
                abandoned.append(str(row.generation))
            generation = uuid.uuid4()
            token = uuid.uuid4()
            updated = (
                await connection.execute(
                    update(_jobs)
                    .where(_jobs.c.id == row.id)
                    .values(
                        status="running", worker_id=worker_id, generation=generation,
                        lease_token=token, lease_expires_at=now + timedelta(seconds=lease_seconds),
                        abandoned_generations=abandoned,
                        reclaims=row.reclaims + (1 if row.status == "running" else 0),
                    )
                    .returning(_jobs)
                )
            ).fetchone()
            return _to_job(updated)

    async def _mutate(self, job_id: uuid.UUID, token: str, values: Mapping[str, Any]) -> Job:
        now = _utcnow()
        async with self._engine.begin() as connection:
            result = await connection.execute(
                update(_jobs)
                .where(
                    _jobs.c.id == job_id,
                    _jobs.c.status == "running",
                    _jobs.c.lease_token == uuid.UUID(token),
                    _jobs.c.lease_expires_at > now,
                )
                .values(**values)
                .returning(_jobs)
            )
            row = result.fetchone()
            if row is None:
                raise LeaseLost(f"lease for job {job_id} is no longer valid")
            return _to_job(row)

    async def heartbeat(self, job_id: uuid.UUID, lease_token: str, lease_seconds: float = JOB_LEASE_SECONDS) -> Job:
        return await self._mutate(
            job_id, lease_token, {"lease_expires_at": _utcnow() + timedelta(seconds=lease_seconds)}
        )

    async def update_progress(
        self, job_id: uuid.UUID, lease_token: str, progress: Mapping[str, Any]
    ) -> Job:
        return await self._mutate(job_id, lease_token, {"progress": dict(progress)})

    async def publish(self, job_id: uuid.UUID, lease_token: str, manifest: Mapping[str, Any]) -> Job:
        try:
            return await self._mutate(job_id, lease_token, {"status": "ready", "manifest": dict(manifest)})
        except LeaseLost:
            existing = await self.get(job_id)
            if existing.status == "ready" and existing.lease_token == lease_token:
                if existing.manifest == dict(manifest):
                    return existing
                raise ValueError("published manifest cannot be changed") from None
            raise

    async def fail(self, job_id: uuid.UUID, lease_token: str, error: Mapping[str, Any]) -> Job:
        return await self._mutate(job_id, lease_token, {"status": "failed", "error": dict(error)})

    async def release(self, job_id: uuid.UUID, lease_token: str) -> Job:
        now = _utcnow()
        async with self._engine.begin() as connection:
            row = (
                await connection.execute(
                    select(_jobs)
                    .where(
                        _jobs.c.id == job_id,
                        _jobs.c.status == "running",
                        _jobs.c.lease_token == uuid.UUID(lease_token),
                        _jobs.c.lease_expires_at > now,
                    )
                    .with_for_update()
                )
            ).fetchone()
            if row is None:
                raise LeaseLost(f"lease for job {job_id} is no longer valid")
            abandoned = list(row.abandoned_generations or [])
            if row.generation:
                abandoned.append(str(row.generation))
            released = (
                await connection.execute(
                    update(_jobs)
                    .where(_jobs.c.id == job_id)
                    .values(
                        status="queued", worker_id=None, lease_token=None,
                        lease_expires_at=None, generation=None, abandoned_generations=abandoned,
                    )
                    .returning(_jobs)
                )
            ).fetchone()
            return _to_job(released)

    async def take_abandoned_generations(self, job_id: uuid.UUID) -> tuple[str, ...]:
        async with self._engine.begin() as connection:
            row = (
                await connection.execute(
                    select(_jobs.c.abandoned_generations).where(_jobs.c.id == job_id).with_for_update()
                )
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown job {job_id}")
            abandoned = tuple(row.abandoned_generations or ())
            await connection.execute(
                update(_jobs).where(_jobs.c.id == job_id).values(abandoned_generations=[])
            )
            return abandoned

    async def requeue_failed(self, job_id: uuid.UUID) -> Job:
        async with self._engine.begin() as connection:
            row = (
                await connection.execute(
                    select(_jobs).where(_jobs.c.id == job_id).with_for_update()
                )
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown job {job_id}")
            if row.status != "failed":
                return _to_job(row)
            abandoned = list(row.abandoned_generations or [])
            if row.generation:
                abandoned.append(str(row.generation))
            requeued = (
                await connection.execute(
                    update(_jobs)
                    .where(_jobs.c.id == job_id)
                    .values(
                        status="queued", worker_id=None, lease_token=None, lease_expires_at=None,
                        generation=None, error=None, abandoned_generations=abandoned,
                        reclaims=0,
                    )
                    .returning(_jobs)
                )
            ).fetchone()
            return _to_job(requeued)

    async def requeue_lost(self, job_id: uuid.UUID, generation: str) -> Job:
        async with self._engine.begin() as connection:
            row = (
                await connection.execute(
                    select(_jobs).where(_jobs.c.id == job_id).with_for_update()
                )
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown job {job_id}")
            if row.status != "ready" or (row.manifest or {}).get("generation") != generation:
                return _to_job(row)
            requeued = (
                await connection.execute(
                    update(_jobs)
                    .where(_jobs.c.id == job_id)
                    .values(
                        status="queued", worker_id=None, lease_token=None, lease_expires_at=None,
                        generation=None, manifest=None, error=None, reclaims=0,
                        abandoned_generations=[*(row.abandoned_generations or []), generation],
                    )
                    .returning(_jobs)
                )
            ).fetchone()
            return _to_job(requeued)

    async def list_for_accession(
        self, accession: str, statuses: Collection[str]
    ) -> list[Job]:
        async with self._engine.connect() as connection:
            rows = (
                await connection.execute(
                    select(_jobs)
                    .where(
                        _jobs.c.request["accession"].as_string() == accession,
                        _jobs.c.status.in_(list(statuses)),
                    )
                    .order_by(_jobs.c.created_at, _jobs.c.id)
                )
            ).fetchall()
        return [_to_job(row) for row in rows]

    async def ready_manifests(self, accession: str) -> list[tuple[uuid.UUID, dict[str, Any]]]:
        async with self._engine.connect() as connection:
            rows = (
                await connection.execute(
                    select(_jobs.c.id, _jobs.c.manifest)
                    .where(
                        _jobs.c.request["accession"].as_string() == accession,
                        _jobs.c.status == "ready",
                    )
                    .order_by(_jobs.c.created_at, _jobs.c.id)
                )
            ).fetchall()
        return [(row.id, row.manifest or {}) for row in rows]
