"""Timings of the service: samples, their stage events, and the latency summaries.

A *sample* is one timed request. A *block* is the samples of one command at one concurrency level
with the stage events written while it ran. Each search event carries the id the service gave its
request, which the service also returned with the answer (``Reply.request_id``), so a request is
joined to its event by that id, whatever the order of the events and however many requests ran at
once. Events of index jobs carry the job id and join to their request by it. An event of the
window whose id is no request of the block (another caller's, or the untimed ``filings search``
before an evidence search) is not the block's. When a request that writes an event has none with
its id, the block says so (``events: missing_events``); no event is ever assigned by guess, and
there is no join by order: an event without the id cannot be read (its field set is not the
current one), and a request whose answer names no id has no event to join.

``explained_share`` is the share of the clients' wall time that the stage events account for: the
sum of the joined events' ``duration_seconds`` over the sum of their requests' wall seconds.
The rest is the server's HTTP layer and, for a deployed service, the network.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sec_rag.pipeline.stage_events import (
    COMPANIES_SEARCH_FINISHED,
    EVIDENCE_SEARCH_FINISHED,
    FACTS_SEARCH_FINISHED,
    FILINGS_SEARCH_FINISHED,
    INDEX_STAGES,
)
from sec_rag.pipeline_eval.service_client import Reply
from sec_rag.pipeline_eval.stage_event_records import StageEvent
from sec_rag.statistics import quantile

SEARCH_EVENTS = {
    "evidence search": EVIDENCE_SEARCH_FINISHED,
    "facts search": FACTS_SEARCH_FINISHED,
    "filings search": FILINGS_SEARCH_FINISHED,
    "companies search": COMPANIES_SEARCH_FINISHED,
}
# The stages of each search event, besides its whole duration.
SEARCH_STAGES = {
    "evidence search": ("embed_seconds", "search_seconds", "rerank_seconds"),
    "facts search": (),
    "filings search": (),
    "companies search": (),
}
# The error classes of an answer that never reached the application.
_REFUSED_BEFORE_THE_APPLICATION = ("transport", "rate_limited", "authentication_error")
P50 = 0.5
P95 = 0.95

EventsState = Literal["joined", "missing_events", "unavailable"]
UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Latency:
    """Seconds: how many samples, the median, the 95th percentile and the largest."""

    n: int
    p50: float
    p95: float
    maximum: float


def latency(values: Sequence[float]) -> Latency | None:
    """The summary of ``values`` (percentiles by linear interpolation), None for no value."""
    if not values:
        return None
    ordered = sorted(values)
    return Latency(len(ordered), quantile(ordered, P50), quantile(ordered, P95), ordered[-1])


@dataclass(frozen=True)
class Sample:
    """One timed request of ``command`` for ``case_id``, the ``repetition``-th run at ``level``."""

    command: str
    case_id: str
    level: int
    repetition: int
    reply: Reply


def emits_event(command: str, reply: Reply) -> bool:
    """Whether the service wrote a stage event for this answer.

    An evidence search that timed out or failed writes none; the other searches write one for
    every request that reached the application, whatever its status. A request refused before it
    (no answer, no valid token, over the limit) writes none.
    """
    if command == "evidence search":
        return reply.error_class is None and reply.status in ("ok", "evidence_absent")
    return reply.error_class not in _REFUSED_BEFORE_THE_APPLICATION


@dataclass(frozen=True)
class SearchBlock:
    """The samples of one command at one concurrency level and the events seen meanwhile.

    ``events_available`` is False when the source could not say (the journal is unreadable).
    """

    command: str
    level: int
    samples: tuple[Sample, ...]
    events: tuple[StageEvent, ...]
    events_available: bool
    wall_seconds: float


def joined_events(block: SearchBlock) -> tuple[tuple[Sample, StageEvent], ...] | None:
    """Each request of the block that has an event with its request id, with that event, in the
    order of the samples; None when the events are unavailable."""
    if not block.events_available:
        return None
    by_request: dict[str, StageEvent] = {}
    for event in block.events:
        request_id = event.fields.get("request_id")
        if event.name == SEARCH_EVENTS[block.command] and isinstance(request_id, str):
            by_request[request_id] = event
    return tuple((sample, by_request[sample.reply.request_id]) for sample in block.samples
                 if sample.reply.request_id in by_request)


def missing_events(block: SearchBlock) -> tuple[Sample, ...]:
    """The requests that write an event (``emits_event``) but have none with their id."""
    joined = {id(sample) for sample, _ in joined_events(block) or ()}
    return tuple(s for s in block.samples
                 if emits_event(block.command, s.reply) and id(s) not in joined)


@dataclass(frozen=True)
class SearchSummary:
    """The numbers of one block.

    ``client`` covers the requests the service answered without an error; ``errors`` counts
    the others. ``stages`` holds ``duration_seconds`` and the search's stages from the events
    joined to the block's requests (or the word ``unavailable``); ``joined`` counts those events
    and ``explained_share`` is over them, None when there is none. ``events`` is ``joined`` when
    every request that writes an event has its own, ``missing_events`` when some have none.
    """

    command: str
    level: int
    requests: int
    errors: int
    client: Latency | None
    events: EventsState
    stages: dict[str, Latency | None] | Literal["unavailable"]
    explained_share: float | None
    wall_seconds: float
    joined: int = 0


def summarize_search_block(block: SearchBlock) -> SearchSummary:
    answered = [s for s in block.samples if s.reply.error_class is None]
    client = latency([s.reply.wall_seconds for s in answered])
    base = {"command": block.command, "level": block.level, "requests": len(block.samples),
            "errors": len(block.samples) - len(answered), "client": client,
            "wall_seconds": block.wall_seconds}
    pairs = joined_events(block)
    if pairs is None:
        return SearchSummary(**base, events="unavailable", stages="unavailable",
                             explained_share=None)
    events = [event for _, event in pairs]
    names = ("duration_seconds", *SEARCH_STAGES[block.command])
    stages = {name: latency([v for e in events if (v := e.number(name)) is not None])
              for name in names}
    state: EventsState = "missing_events" if missing_events(block) else "joined"
    share = (_share(sum(e.number("duration_seconds") or 0.0 for e in events),
                    sum(s.reply.wall_seconds for s, _ in pairs)) if pairs else None)
    return SearchSummary(**base, events=state, stages=stages, explained_share=share,
                         joined=len(pairs))


def _share(explained: float, wall: float) -> float | None:
    return explained / wall if wall > 0 else None


# --------------------------------------------------------------------------- indexing


@dataclass(frozen=True)
class IndexSample:
    """The cold indexing of one bundle of filings.

    ``outcome`` is ``ready``, ``failed``, ``timeout`` (not finished within the time allowed) or
    ``already_indexed`` (nothing was sent, so there is no time). ``wall_seconds`` runs from the
    ``filings index`` request to the last job's ``ready`` as the client saw it, the intervals
    between ``jobs status`` polls and the pacing of those polls included, without
    ``waited_seconds``: the pacing wait before ``filings index`` and the delays before gateway
    retries (the time of an attempt the gateway answered stays in). ``events`` are the
    ``index_job_finished`` events of the bundle's jobs, joined by job id; a job without an event
    is listed in ``jobs_without_event``.
    """

    accessions: tuple[str, ...]
    outcome: str
    wall_seconds: float | None
    job_ids: tuple[str, ...]
    events: tuple[StageEvent, ...]
    jobs_without_event: tuple[str, ...]
    waited_seconds: float = 0.0


def join_index_events(job_ids: Sequence[str],
                      events: Sequence[StageEvent]) -> tuple[tuple[StageEvent, ...], tuple[str, ...]]:
    """The events of ``job_ids`` in the order of the ids, and the ids that have none."""
    by_job = {e.fields["job_id"]: e for e in events if e.name == "index_job_finished"}
    found = tuple(by_job[job] for job in job_ids if job in by_job)
    return found, tuple(job for job in job_ids if job not in by_job)


@dataclass(frozen=True)
class IndexingSummary:
    """Cold indexing: client wall time per bundle and the share the stage events explain.

    ``stages`` is per stage of the worker, over the bundles that have all their events, or
    ``unavailable``.
    """

    bundles: int
    indexed: int
    failed: int
    wall: Latency | None
    stages: dict[str, Latency | None] | Literal["unavailable"]
    explained_share: float | None


def summarize_indexing(samples: Sequence[IndexSample], events_available: bool) -> IndexingSummary:
    cold = [s for s in samples if s.outcome != "already_indexed"]
    finished = [s for s in cold if s.outcome == "ready" and s.wall_seconds is not None]
    base = {"bundles": len(samples), "indexed": len(finished),
            "failed": sum(s.outcome in ("failed", "timeout") for s in cold),
            "wall": latency([s.wall_seconds for s in finished])}
    if not events_available:
        return IndexingSummary(**base, stages="unavailable", explained_share=None)
    complete = [s for s in finished if not s.jobs_without_event]
    stages = {}
    for stage in INDEX_STAGES:
        per_bundle = []
        for sample in complete:
            seconds = [e.number(f"{stage}_seconds") for e in sample.events]
            if all(value is not None for value in seconds):
                per_bundle.append(sum(seconds))
        stages[stage] = latency(per_bundle)
    explained = sum(
        sum(e.number(f"{stage}_seconds") or 0.0 for e in s.events for stage in INDEX_STAGES)
        for s in complete)
    wall = sum(s.wall_seconds for s in complete)
    return IndexingSummary(**base, stages=stages, explained_share=_share(explained, wall))
