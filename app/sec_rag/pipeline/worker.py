"""Resumable filing indexing pipeline and leased worker."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from sec_rag.pipeline.chunk_index import ChunkIndex, ChunkRecord, IndexVerificationFailed
from sec_rag.pipeline.chunker import CharacterChunker, FilingChunk
from sec_rag.pipeline.embedder import Embedder, EmbeddingError
from sec_rag.pipeline.job_failure import (
    EMBEDDING_FAILED,
    INDEX_VERIFICATION_FAILED,
    INVALID_JOB_PAYLOAD,
    LEASE_LOST,
    LEASE_RECLAIM_LIMIT,
    PRIMARY_DOCUMENT_UNAVAILABLE,
    UNEXPECTED_ERROR,
    failure_record,
)
from sec_rag.pipeline.job_payload import ALTERNATE_PRIMARY_DOCUMENT_FIELD, PRIMARY_DOCUMENT_FIELD
from sec_rag.pipeline.job_store import JOB_LEASE_SECONDS, Job, JobStore, LeaseLost
from sec_rag.pipeline.parser import ParserPort
from sec_rag.pipeline.provider_usage import reported_tokens
from sec_rag.pipeline.request_budget import RequestBudget
from sec_rag.pipeline.sec_http import PrimaryDocumentUnavailable
from sec_rag.pipeline.stage_events import (
    INDEX_JOB_FINISHED,
    INDEX_STAGES,
    StageTimer,
    count_sec_requests,
    emit_stage_event,
)

logger = logging.getLogger(__name__)

_FINGERPRINT_LENGTH = 16
_FINGERPRINT_SUFFIX = re.compile(rf"#[0-9a-f]{{{_FINGERPRINT_LENGTH}}}$")
# Fields that decide which text a job indexes; other request fields only help locate it.
_IDENTITY_FIELDS = ("accession", "cik", "form", "year")
_REUSABLE_STATUSES = ("ready", "running", "queued")
# A worker that loses its lease (crash, out-of-memory kill) leaves the job to be claimed
# again. After this many reclaims the job fails instead of starving newer jobs, so a
# filing is attempted at most MAX_LEASE_RECLAIMS + 1 times per request.
MAX_LEASE_RECLAIMS = 2
# The failure code of each exception type a pipeline stage raises; any other is UNEXPECTED_ERROR.
_FAILURE_CODE_BY_EXCEPTION: tuple[tuple[type[BaseException], str], ...] = (
    (PrimaryDocumentUnavailable, PRIMARY_DOCUMENT_UNAVAILABLE),
    (EmbeddingError, EMBEDDING_FAILED),
    (LeaseLost, LEASE_LOST),
    (IndexVerificationFailed, INDEX_VERIFICATION_FAILED),
)


class Fetcher(Protocol):
    async def fetch(self, request: dict[str, Any], budget: RequestBudget) -> tuple[bytes, dict[str, Any]]: ...


@dataclass(frozen=True)
class PipelineConfig:
    vector_size: int
    lease_seconds: float = JOB_LEASE_SECONDS

    def __post_init__(self) -> None:
        if type(self.vector_size) is not int or self.vector_size < 1:
            raise ValueError("vector_size must be a positive integer")
        if self.lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")


class Pipeline:
    """Compose injected filing stages; only verified generations become ready."""

    def __init__(
        self,
        *,
        store: JobStore,
        fetcher: Fetcher,
        parser: ParserPort,
        chunker: CharacterChunker,
        embedder: Embedder,
        index: ChunkIndex,
        budget: RequestBudget,
        config: PipelineConfig,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if embedder.dimensions != config.vector_size:
            raise ValueError("configured vector size must match embedder dimensions")
        self.store = store
        self.fetcher = fetcher
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.index = index
        self.budget = budget
        self.config = config
        self.monotonic = monotonic

    async def submit(self, idempotency_key: str, request: dict[str, Any]) -> Job:
        """Return the one job that indexes this request, whoever asks.

        ``idempotency_key`` names the work (for filings, the filing). The job's
        stored key adds a fingerprint of everything that decides the indexed data
        (the request, the parser version, every chunker parameter, the embedding
        provider, model and dimensions), so equal inputs share a job and
        changed inputs get a new one. A failed job is queued again for a new attempt,
        and so is a ready job of the filing whose generation the index no longer holds.
        """
        job = await self._job_without_input_fingerprint(request)
        if job is None:
            job = await self.store.ensure(
                f"{idempotency_key}#{self._fingerprint(request)}", request
            )
            if job.status == "failed":
                job = await self.store.requeue_failed(job.id)
        return await self._requeue_lost_generations(job)

    async def _requeue_lost_generations(self, job: Job) -> Job:
        """Queue again each ready job of the filing whose generation the index lost.

        The index can lose data after a job published it (an emptied or replaced vector
        store). Every ready job of the filing is checked, not only ``job``: a search reads
        the newest ready one. A queued job keeps its embedding checkpoint, so its points are
        written again without another fetch or embedding run. Returns ``job`` as it is now.
        """
        accession = job.request.get("accession")
        if not isinstance(accession, str):
            return job
        ready = await self.store.ready_manifests(accession)
        # Another caller may have queued ``job`` again since it was read.
        changed = job.status == "ready" and job.id not in {job_id for job_id, _ in ready}
        for job_id, manifest in ready:
            generation = manifest.get("generation")
            if not generation or await self.index.holds(
                    generation, expected_count=manifest["chunks"]):
                continue
            logger.warning("Job %s is queued again: the index lost its generation", job_id)
            await self.store.requeue_lost(job_id, generation)
            changed = True
        return await self.store.get(job.id) if changed else job

    def _fingerprint(self, request: dict[str, Any]) -> str:
        inputs = {
            "request": request,
            "parser": getattr(self.parser, "index_parameters", None),
            "chunker": getattr(self.chunker, "index_parameters", None),
            "embedder": {
                "provider": getattr(self.embedder, "provider", None),
                "model": getattr(self.embedder, "model", None),
                "dimensions": self.embedder.dimensions,
            },
        }
        canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:_FINGERPRINT_LENGTH]

    async def _job_without_input_fingerprint(self, request: dict[str, Any]) -> Job | None:
        """Adopt a job created before keys held a fingerprint (keyed per caller).

        Its inputs were fixed by the same deployment, so the filing identity decides.
        A ready job wins over one still queued or running.
        """
        accession = request.get("accession")
        if not isinstance(accession, str):
            return None
        wanted = _filing_identity(request)
        candidates = [
            job for job in await self.store.list_for_accession(accession, _REUSABLE_STATUSES)
            if not _FINGERPRINT_SUFFIX.search(job.idempotency_key)
            and _filing_identity(job.request) == wanted
        ]
        candidates.sort(key=lambda job: job.status != "ready")  # stable: oldest first
        return candidates[0] if candidates else None

    async def run_once(self, worker_id: str) -> Job | None:
        job = await self.store.claim(worker_id, lease_seconds=self.config.lease_seconds)
        if job is None:
            return None
        assert job.lease_token is not None and job.generation is not None
        token, generation = job.lease_token, job.generation
        report = _JobReport(job, StageTimer(self.monotonic))
        missing = [field for field in ("cik", "form", "year") if field not in job.request]
        if missing:
            logger.error("Job %s failed with %s: the job request lacks the field %r",
                         job.id, INVALID_JOB_PAYLOAD, missing[0])
            report.failed(INVALID_JOB_PAYLOAD)
            report.emit()
            return await self.store.fail(job.id, token, failure_record(INVALID_JOB_PAYLOAD))
        heartbeat_error: list[BaseException] = []
        heartbeat = asyncio.create_task(self._heartbeat(job.id, token, heartbeat_error))
        try:
            # First, because the store may have lost its data since the earlier attempt and
            # it refuses to delete from a collection that does not exist.
            await self.index.initialize(vector_size=self.config.vector_size)
            for abandoned in job.abandoned_generations:
                await self.index.delete_generation(abandoned)
            await self.store.take_abandoned_generations(job.id)
            if job.reclaims > MAX_LEASE_RECLAIMS:
                logger.error("Job %s failed with %s: the job lost its lease %d times",
                             job.id, LEASE_RECLAIM_LIMIT, job.reclaims)
                report.failed(LEASE_RECLAIM_LIMIT)
                return await self.store.fail(job.id, token, failure_record(LEASE_RECLAIM_LIMIT))
            progress = job.progress or {}
            checkpoint = progress.get("embedded")
            if checkpoint is None:
                with count_sec_requests() as sec_requests:
                    try:
                        with report.timer.stage("fetch"):
                            raw, metadata = await self.fetcher.fetch(job.request, self.budget)
                    finally:
                        report.sec_requests = sec_requests.count
                # Parsing large iXBRL HTML takes longer than the lease; off the event
                # loop the heartbeat keeps running while it works.
                with report.timer.stage("parse"):
                    parsed = await asyncio.to_thread(self.parser.parse, raw, metadata)
                with report.timer.stage("chunk"):
                    chunks = await asyncio.to_thread(self.chunker.chunk, parsed)
                if not chunks:
                    raise PrimaryDocumentUnavailable("Primary document contains no report text")
                report.count_chunks(chunks)
                with report.timer.stage("embed"):
                    vectors = await self.embedder.embed_documents([chunk.text for chunk in chunks])
                report.embedding_tokens = reported_tokens(vectors)
                if len(vectors) != len(chunks) or any(len(vector) != self.config.vector_size for vector in vectors):
                    raise ValueError("embedder returned vectors that do not match the chunks or configured size")
                checkpoint = {
                    "chunks": [self._chunk_dict(chunk) for chunk in chunks],
                    "vectors": list(vectors),
                    "embedding_tokens": report.embedding_tokens,
                }
                self._check_lease(heartbeat_error)
                await self.store.update_progress(job.id, token, {"embedded": checkpoint})
            else:
                # Resumed after the embedding was saved: the tokens were spent by an earlier
                # attempt; they still belong to this job's cost.
                report.embedding_tokens = checkpoint.get("embedding_tokens")
            chunks = [self._chunk_from_dict(item) for item in checkpoint["chunks"]]
            report.count_chunks(chunks)
            vectors = checkpoint["vectors"]
            if len(vectors) != len(chunks):
                raise ValueError("saved embedding checkpoint does not match chunks")
            records = [
                ChunkRecord(
                    generation=generation,
                    accession=chunk.accession,
                    start=chunk.start,
                    end=chunk.end,
                    label=chunk.label,
                    text=chunk.text,
                    vector=tuple(vector),
                    cik=str(job.request["cik"]),
                    form=str(job.request["form"]),
                    year=int(job.request["year"]),
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            with report.timer.stage("write"):
                await self.index.write(records)
            self._check_lease(heartbeat_error)
            with report.timer.stage("verify"):
                verified = await self.index.verify(generation, expected_count=len(records))
            if not verified:
                raise IndexVerificationFailed("indexed generation failed verification")
            self._check_lease(heartbeat_error)
            with report.timer.stage("publish"):
                published = await self.store.publish(
                    job.id,
                    token,
                    {"accession": chunks[0].accession, "generation": generation, "chunks": len(records)},
                )
            report.outcome = "ready"
            return published
        except asyncio.CancelledError:
            report.abandon()  # the lease is released and the job is claimed again: no event
            with contextlib.suppress(Exception):
                await self.store.release(job.id, token)
            raise
        except Exception as exc:
            code = _failure_code(exc)
            report.failed(code)
            # The operator log keeps the exception; the job records, and callers see, the code.
            logger.error("Job %s failed with %s", job.id, code, exc_info=exc)
            with contextlib.suppress(Exception):
                await self.store.fail(job.id, token, failure_record(code))
            raise
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat
            report.emit()

    async def _heartbeat(self, job_id: Any, token: str, failures: list[BaseException]) -> None:
        interval = max(0.01, self.config.lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                await self.store.heartbeat(job_id, token, lease_seconds=self.config.lease_seconds)
            except BaseException as exc:
                failures.append(exc)
                return

    @staticmethod
    def _check_lease(failures: list[BaseException]) -> None:
        if failures:
            raise failures[0]

    @staticmethod
    def _chunk_dict(chunk: FilingChunk) -> dict[str, Any]:
        return {
            "accession": chunk.accession,
            "start": chunk.start,
            "end": chunk.end,
            "label": chunk.label,
            "text": chunk.text,
        }

    @staticmethod
    def _chunk_from_dict(value: dict[str, Any]) -> FilingChunk:
        return FilingChunk(**value)


class _JobReport:
    """What one ``run_once`` attempt spent, emitted as ``index_job_finished`` when it ends.

    It reports a stage's duration even when the stage failed, and null for a stage not reached.
    An attempt that was cancelled (its lease is released) reports nothing.
    """

    def __init__(self, job: Job, timer: StageTimer) -> None:
        self.job = job
        self.timer = timer
        self.chunk_count: int | None = None
        self.characters: int | None = None
        self.embedding_tokens: int | None = None
        self.sec_requests = 0
        self.outcome: str | None = None
        self.failure_code: str | None = None
        self._abandoned = False

    def count_chunks(self, chunks: list[FilingChunk]) -> None:
        self.chunk_count = len(chunks)
        self.characters = sum(len(chunk.text) for chunk in chunks)

    def failed(self, code: str) -> None:
        self.outcome, self.failure_code = "failed", code

    def abandon(self) -> None:
        self._abandoned = True

    def emit(self) -> None:
        if self._abandoned:
            return
        outcome = self.outcome
        if outcome is None:
            # The job ended by an exception that never reached the failure handler.
            outcome = "failed"
        emit_stage_event(
            INDEX_JOB_FINISHED,
            job_id=str(self.job.id),
            accession=self.job.request.get("accession"),
            **{f"{stage}_seconds": self.timer.seconds.get(stage) for stage in INDEX_STAGES},
            chunk_count=self.chunk_count, characters=self.characters,
            embedding_tokens=self.embedding_tokens, sec_requests=self.sec_requests,
            outcome=outcome, failure_code=self.failure_code)


def _failure_code(exc: BaseException) -> str:
    """The code a job records for an exception, chosen by its type alone."""
    for exception_type, code in _FAILURE_CODE_BY_EXCEPTION:
        if isinstance(exc, exception_type):
            return code
    return UNEXPECTED_ERROR


def _filing_identity(request: dict[str, Any]) -> tuple[Any, ...]:
    document = request.get(PRIMARY_DOCUMENT_FIELD, request.get(ALTERNATE_PRIMARY_DOCUMENT_FIELD))
    return (*(request.get(field) for field in _IDENTITY_FIELDS), document)
