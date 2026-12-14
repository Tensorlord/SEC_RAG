"""Drive the HTTP service: cold indexing of the corpus, search latencies at load levels.

``run_service_measurements``:

1. finds each corpus filing's bundle in the service's catalog (``filings search`` with the
   filing's CIK and the ``period`` of the manifest, a ``catalog refresh`` first when the catalog
   asks for one) and indexes the bundle through ``filings index``, timing it from the request to
   the last job's ``ready``. A bundle that holds a filing outside the corpus is refused before
   anything is indexed, and the client refuses an index request outside the corpus again;
2. runs every search case ``repetitions`` times at each concurrency level, one block per command
   and level, timing each request on the client and collecting the stage events written meanwhile
   (``service_timings`` joins them to their requests by the request id).

A run that the service stopped (it refused the caller for exceeding its limits) returns what it
measured with ``stopped`` set; ``exit_code`` is then 2. Everything else that went wrong (a job
that failed, a request that got an error) is part of the result.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.stage_events import INDEX_JOB_FINISHED
from sec_rag.pipeline_eval.cases import (
    CompaniesCase,
    FactsCase,
    FilingsCase,
    LoadedCase,
    RetrievalCase,
)
from sec_rag.pipeline_eval.corpus import CorpusFiling
from sec_rag.pipeline_eval.service_client import (
    OutsideCorpus,
    Reply,
    ServiceClient,
    ServiceRunStop,
)
from sec_rag.pipeline_eval.service_timings import (
    IndexingSummary,
    IndexSample,
    Sample,
    SearchBlock,
    SearchSummary,
    join_index_events,
    summarize_indexing,
    summarize_search_block,
)
from sec_rag.pipeline_eval.stage_event_records import EventSource, StageEvent

COMMANDS = ("evidence search", "facts search", "filings search", "companies search")
INDEXING_TIMEOUT_SECONDS = 600.0  # per bundle, from the first `filings index` request
JOB_POLL_SECONDS = 2.0
EVENT_READ_ATTEMPTS = 5  # a job's event is written just after the job turns ready
EVENT_READ_DELAY_SECONDS = 1.0
_OK = "ok"
_READY = "ready"
_RUNNING_STATES = ("queued", "running")


@dataclass(frozen=True)
class Timing:
    """The waits of the run; the defaults are the ones of a real run."""

    indexing_timeout_seconds: float = INDEXING_TIMEOUT_SECONDS
    job_poll_seconds: float = JOB_POLL_SECONDS
    event_read_attempts: int = EVENT_READ_ATTEMPTS
    event_read_delay_seconds: float = EVENT_READ_DELAY_SECONDS


@dataclass(frozen=True)
class ServiceRunResult:
    indexing: tuple[IndexSample, ...]
    blocks: tuple[SearchBlock, ...]
    warnings: tuple[str, ...]
    stopped: str | None  # why the run stopped sending, None when it ran to its end
    requests_sent: int
    index_requests_sent: int
    events_available: bool

    @property
    def exit_code(self) -> int:
        """0 when every measurement was taken, 2 when the run is incomplete.

        A run is incomplete when it stopped sending, or when a corpus filing is not indexed.
        """
        unfinished = any(s.outcome not in ("ready", "already_indexed") for s in self.indexing)
        return 2 if self.stopped is not None or unfinished else 0

    def indexing_summary(self) -> IndexingSummary:
        return summarize_indexing(self.indexing, self.events_available)

    def search_summaries(self) -> tuple[SearchSummary, ...]:
        return tuple(summarize_search_block(block) for block in self.blocks)


@dataclass(frozen=True)
class _Selector:
    """What finds a bundle in the catalog again: the company, period and form of its search."""

    company: str
    period: str
    form: str

    def request(self) -> dict[str, str]:
        return {"company": self.company, "period": self.period, "form": self.form}


@dataclass(frozen=True)
class _Located:
    accessions: list[str]
    operation_id: str
    indexed: bool  # every filing of the bundle is already indexed


class _Run:
    def __init__(self, client: ServiceClient, events: EventSource, corpus: Sequence[CorpusFiling],
                 monotonic: Callable[[], float], sleep: Callable[[float], None],
                 timing: Timing) -> None:
        self.client, self.events = client, events
        self.corpus = {filing.accession: filing for filing in corpus}
        self.monotonic, self.sleep, self.timing = monotonic, sleep, timing
        self.warnings: list[str] = []
        self.events_available = True
        self.indexing: list[IndexSample] = []
        # The bundles found in the catalog, by their accessions.
        self.bundles: dict[frozenset[str], tuple[list[str], _Selector]] = {}

    def warn(self, text: str) -> None:
        if text not in self.warnings:
            self.warnings.append(text)

    def read_events(self, start: Any, end: Any) -> tuple[tuple[StageEvent, ...], bool]:
        reading = self.events.events_between(start, end)
        if not reading.available:
            self.events_available = False
            if reading.warning:
                self.warn(f"stage events unavailable: {reading.warning}")
        return reading.events, reading.available


def run_service_measurements(
    client: ServiceClient,
    events: EventSource,
    corpus: Sequence[CorpusFiling],
    cases: Sequence[LoadedCase],
    *,
    repetitions: int,
    concurrency_levels: Sequence[int],
    timing: Timing | None = None,
    monotonic: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> ServiceRunResult:
    """Index the corpus through the service, then measure the searches of ``cases``.

    ``client`` must refuse to index outside the corpus (``indexable``); the run also checks every
    bundle against ``corpus`` before it indexes it. Raises ``ConfigurationError`` for a corpus
    filing without a ``period`` and ``OutsideCorpus`` for a bundle that holds another filing.
    """
    run = _Run(client, events, corpus, monotonic, sleep, timing or Timing())
    blocks: list[SearchBlock] = []
    stopped: str | None = None
    try:
        _index_corpus(run)
        for level in concurrency_levels:
            for command in COMMANDS:
                block, stopped = _measure(run, command, level, cases, repetitions)
                if block is not None and block.samples:
                    blocks.append(block)
                if stopped:
                    break
            if stopped:
                break
    except ServiceRunStop as stop:
        stopped = stop.reason
    return ServiceRunResult(
        indexing=tuple(run.indexing), blocks=tuple(blocks), warnings=tuple(run.warnings),
        stopped=stopped, requests_sent=client.requests_sent,
        index_requests_sent=client.index_requests_sent,
        events_available=run.events_available)


# --------------------------------------------------------------------------- indexing


def _index_corpus(run: _Run) -> None:
    """Index the bundle of every corpus filing once; fills ``run.indexing`` and the bundle map."""
    start = run.events.mark()
    handled: set[str] = set()
    try:
        for filing in run.corpus.values():
            if filing.accession not in handled:
                handled.update(_index_bundle(run, filing))
    finally:
        _attach_index_events(run, start)


def _index_bundle(run: _Run, filing: CorpusFiling) -> tuple[str, ...]:
    """Find, check and index the bundle of ``filing``; the accessions it covered."""
    if filing.period is None:
        raise ConfigurationError(
            f"{filing.accession}: the corpus manifest gives no period, so the filing cannot be "
            "found in the service's catalog")
    selector = _Selector(filing.cik, filing.period, filing.form)
    located, failure = _locate(run, filing, selector)
    if located is None:
        run.indexing.append(IndexSample((filing.accession,), failure, None, (), (), ()))
        return (filing.accession,)
    outside = [accession for accession in located.accessions if accession not in run.corpus]
    if outside:
        raise OutsideCorpus(
            f"the bundle of {filing.accession} holds {', '.join(outside)}, which is not in the "
            "corpus: nothing was indexed for it; add the filing to the corpus manifest")
    accessions = tuple(located.accessions)
    run.bundles[frozenset(accessions)] = (located.accessions, selector)
    if located.indexed:
        run.indexing.append(IndexSample(accessions, "already_indexed", None, (), (), ()))
    else:
        try:
            run.indexing.append(_index(run, accessions, located.operation_id))
        except ServiceRunStop:
            run.indexing.append(IndexSample(accessions, "stopped", None, (), (), ()))
            raise
    return accessions


def _locate(run: _Run, filing: CorpusFiling,
            selector: _Selector) -> tuple[_Located | None, str]:
    """The bundle that holds ``filing`` in the catalog, or the outcome word of the failure."""
    client = run.client
    reply = client.call("filings search", selector.request())
    operation_id = reply.body.get("operation_id")
    if reply.status == "refresh_required" and isinstance(operation_id, str):
        refreshed = client.call(
            "catalog refresh", {"company": selector.company, "operation_id": operation_id})
        if refreshed.status != _OK:
            run.warn(f"{filing.accession}: catalog refresh answered {refreshed.status}")
            return None, "search_failed"
        reply = client.call("filings search", {**selector.request(), "operation_id": operation_id})
        operation_id = reply.body.get("operation_id")
    if reply.error_class is not None or not isinstance(operation_id, str):
        run.warn(f"{filing.accession}: filings search answered {reply.status}")
        return None, "search_failed"
    bundle = next((b for b in reply.body.get("bundles", [])
                   if isinstance(b, dict) and filing.accession in b.get("accessions", [])), None)
    if bundle is None:
        run.warn(f"{filing.accession}: not in the bundles of filings search "
                 f"({reply.status}); the manifest's period may not match its report date")
        return None, "not_in_catalog"
    states = [member.get("processing_state") for member in bundle.get("filings", [])]
    return _Located(list(bundle["accessions"]), operation_id,
                    bool(states) and all(state == "indexed" for state in states)), ""


def _index(run: _Run, accessions: tuple[str, ...], operation_id: str) -> IndexSample:
    client, timing = run.client, run.timing
    started = run.monotonic()
    reply = client.call("filings index",
                        {"operation_id": operation_id, "accessions": list(accessions)})
    jobs = [job for job in reply.body.get("jobs", []) if isinstance(job, dict)]
    job_ids = tuple(str(job.get("job_id")) for job in jobs)
    if reply.error_class is not None or reply.status not in (_READY, "running"):
        run.warn(f"{accessions[0]}: filings index answered {reply.status}")
        return IndexSample(accessions, "failed" if reply.status == "failed" else reply.status,
                           None, job_ids, (), ())
    pending = [str(job["job_id"]) for job in jobs if job.get("status") != _READY]
    outcome = _READY
    while pending:
        if run.monotonic() - started >= timing.indexing_timeout_seconds:
            run.warn(f"{accessions[0]}: not indexed after {timing.indexing_timeout_seconds:g} s")
            outcome = "timeout"
            break
        run.sleep(timing.job_poll_seconds)
        unfinished = []
        for job_id in pending:
            answer = client.call("jobs status", {"operation_id": operation_id, "job_id": job_id})
            if answer.status in _RUNNING_STATES:
                unfinished.append(job_id)
            elif answer.status != _READY:
                outcome = "failed"
                run.warn(f"{accessions[0]}: a job ended {answer.status}")
        pending = unfinished if outcome == _READY else []
    wall = run.monotonic() - started
    return IndexSample(accessions, outcome, wall if outcome == _READY else None, job_ids, (), ())


def _attach_index_events(run: _Run, start: Any) -> None:
    """Give each cold-indexed bundle the ``index_job_finished`` events of its jobs.

    The worker writes an event just after the job turns ready, so a read that misses one is
    repeated a few times before the job is reported without.
    """
    wanted = [job for sample in run.indexing for job in sample.job_ids]
    if not wanted:
        return
    found: tuple[StageEvent, ...] = ()
    for attempt in range(run.timing.event_read_attempts):
        found, available = run.read_events(start, run.events.mark())
        if not available or not join_index_events(wanted, found)[1]:
            break
        if attempt + 1 < run.timing.event_read_attempts:
            run.sleep(run.timing.event_read_delay_seconds)
    joined = []
    for sample in run.indexing:
        events, missing = join_index_events(sample.job_ids, found)
        if run.events_available and missing:
            run.warn(f"no {INDEX_JOB_FINISHED} event for job {', '.join(missing)}")
        joined.append(replace(sample, events=events, jobs_without_event=missing))
    run.indexing[:] = joined


# --------------------------------------------------------------------------- searches


def _measure(run: _Run, command: str, level: int, cases: Sequence[LoadedCase],
             repetitions: int) -> tuple[SearchBlock | None, str | None]:
    """One block: every case of ``command`` ``repetitions`` times with ``level`` requests at once."""
    tasks = _tasks(run, command, cases)
    if not tasks:
        return None, None
    start_mark, started = run.events.mark(), run.monotonic()
    samples, stopped = _execute(tasks, command, level, repetitions)
    wall = run.monotonic() - started
    events, available = run.read_events(start_mark, run.events.mark())
    return SearchBlock(command, level, samples, events, available, wall), stopped


def _tasks(run: _Run, command: str,
           cases: Sequence[LoadedCase]) -> list[tuple[str, Callable[[], Reply]]]:
    """The requests of ``command``: for each case its id and what sends it."""
    client = run.client
    tasks: list[tuple[str, Callable[[], Reply]]] = []
    for loaded in cases:
        case = loaded.case
        if command == "evidence search" and isinstance(case, RetrievalCase):
            bundle = run.bundles.get(frozenset(case.filings))
            if bundle is None:
                run.warn(f"{case.id}: its filings are not one bundle of the corpus; "
                         "its evidence search is not timed")
                continue
            tasks.append((case.id, partial(_evidence_search, client, case, *bundle)))
        elif (command == "facts search" and isinstance(case, FactsCase)
              or command == "filings search" and isinstance(case, FilingsCase)):
            request = {k: v for k, v in case.request.model_dump().items() if v is not None}
            tasks.append((case.id, partial(client.call, command, request)))
        elif command == "companies search" and isinstance(case, CompaniesCase):
            tasks.append((case.id, partial(client.call, command, {"query": case.query})))
    return tasks


def _evidence_search(client: ServiceClient, case: RetrievalCase, accessions: list[str],
                     selector: _Selector) -> Reply:
    """An evidence search as an agent sends it: after a ``filings search`` that opens an operation.

    The search that opens the operation is not timed; its answer is returned instead of the
    evidence search's when it did not give an operation.
    """
    opened = client.call("filings search", selector.request())
    operation_id = opened.body.get("operation_id")
    if opened.error_class is not None or not isinstance(operation_id, str):
        return opened
    return client.call("evidence search", {
        "question": case.question, "accessions": accessions, "operation_id": operation_id})


def _execute(tasks: list[tuple[str, Callable[[], Reply]]], command: str, level: int,
             repetitions: int) -> tuple[tuple[Sample, ...], str | None]:
    """Run every task ``repetitions`` times, ``level`` at a time; stop when the client stops."""
    jobs = [(repetition, case_id, send)
            for repetition in range(repetitions) for case_id, send in tasks]
    stop = threading.Event()
    reasons: list[str] = []

    def work(job: tuple[int, str, Callable[[], Reply]]) -> Sample | None:
        repetition, case_id, send = job
        if stop.is_set():
            return None
        try:
            reply = send()
        except ServiceRunStop as failure:
            reasons.append(failure.reason)
            stop.set()
            return None
        return Sample(command, case_id, level, repetition, reply)

    with ThreadPoolExecutor(max_workers=level) as pool:
        results = list(pool.map(work, jobs))
    samples = tuple(sample for sample in results if sample is not None)
    return samples, (reasons[0] if reasons else None)
