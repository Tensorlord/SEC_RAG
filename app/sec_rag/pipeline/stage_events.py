"""Structured stage events: one JSON line per finished job or search, with durations and usage.

An event carries numbers, fixed codes and identifiers only. Its field set is fixed per event
(``EVENT_FIELDS``) and checked before the line is written, so a question, a passage or a secret
cannot reach the log through an event. Emitting never raises: a failure to write the line must
not change what the job or the search returns.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import IO, Any

EVENT_LOGGER_NAME = "sec_rag.stage_events"
INDEX_JOB_FINISHED = "index_job_finished"
EVIDENCE_SEARCH_FINISHED = "evidence_search_finished"
FACTS_SEARCH_FINISHED = "facts_search_finished"
FILINGS_SEARCH_FINISHED = "filings_search_finished"
COMPANIES_SEARCH_FINISHED = "companies_search_finished"

INDEX_STAGES = ("fetch", "parse", "chunk", "embed", "write", "verify", "publish")
# The exact field set of each event, in output order. A stage that did not run (a job resumed
# from its embedding checkpoint skips fetch to embed; a failed job stops early) reports null.
# ``request_id`` of a search event is the id the HTTP service gave the request and returned to its
# caller in the ``X-Request-Id`` header; null for a request that came another way (CLI, in process).
EVENT_FIELDS: dict[str, tuple[str, ...]] = {
    INDEX_JOB_FINISHED: (
        "event", "job_id", "accession",
        *(f"{stage}_seconds" for stage in INDEX_STAGES),
        "chunk_count", "characters", "embedding_tokens", "sec_requests", "outcome", "failure_code"),
    EVIDENCE_SEARCH_FINISHED: (
        "event", "request_id", "status", "duration_seconds", "embed_seconds", "search_seconds",
        "rerank_seconds", "candidate_count", "passage_count", "embedding_tokens", "rerank_tokens"),
    FACTS_SEARCH_FINISHED: ("event", "request_id", "status", "duration_seconds"),
    FILINGS_SEARCH_FINISHED: ("event", "request_id", "status", "duration_seconds"),
    COMPANIES_SEARCH_FINISHED: ("event", "request_id", "status", "duration_seconds"),
}
_ROUNDED_DIGITS = 6

_logger = logging.getLogger(EVENT_LOGGER_NAME)


def stage_event_line(event: str, fields: dict[str, Any]) -> str:
    """The JSON line of an event; refuses a field set or a value type the event does not allow."""
    expected = EVENT_FIELDS.get(event)
    if expected is None:
        raise ValueError(f"unknown stage event {event!r}")
    values = {"event": event, **fields}
    if set(values) != set(expected):
        raise ValueError(f"stage event {event!r} must have exactly the fields {expected}")
    for name, value in values.items():
        if value is not None and type(value) not in (str, int, float, bool):
            raise ValueError(f"stage event field {name!r} must be a string, a number or null")
    ordered = {
        name: round(values[name], _ROUNDED_DIGITS) if type(values[name]) is float else values[name]
        for name in expected}
    return json.dumps(ordered, separators=(",", ":"), allow_nan=False)


def emit_stage_event(event: str, **fields: Any) -> None:
    """Write one event line to the service logger; never raises."""
    try:
        _logger.info(stage_event_line(event, fields))
    except Exception:
        with contextlib.suppress(Exception):
            _logger.warning("Stage event %s could not be written", event)


def configure_stage_event_logging(stream: IO[str] | None = None) -> None:
    """Send event lines, bare, to ``stream`` (stderr): one JSON object per line for the journal.

    Called once by each service process. Calling it again replaces the handler.
    """
    for handler in list(_logger.handlers):
        if getattr(handler, "_stage_event_handler", False):
            _logger.removeHandler(handler)
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler._stage_event_handler = True  # type: ignore[attr-defined]
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


class StageTimer:
    """Durations of named stages, read from an injected monotonic clock.

    A stage that raises still records the time it ran; the exception passes through unchanged.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.seconds: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = self._clock()
        try:
            yield
        finally:
            self.seconds[name] = self._clock() - started


@dataclass
class SecRequestCounter:
    """The SEC HTTP attempts made while it is the active counter of the running task."""

    count: int = 0


_active_counter: contextvars.ContextVar[SecRequestCounter | None] = contextvars.ContextVar(
    "sec_request_counter", default=None)


@contextlib.contextmanager
def count_sec_requests() -> Iterator[SecRequestCounter]:
    """Count the SEC requests of the code run inside this block (the current task only)."""
    counter = SecRequestCounter()
    token = _active_counter.set(counter)
    try:
        yield counter
    finally:
        _active_counter.reset(token)


def record_sec_request() -> None:
    """Called once per SEC HTTP attempt; counts it for the active counter, if any."""
    counter = _active_counter.get()
    if counter is not None:
        counter.count += 1
