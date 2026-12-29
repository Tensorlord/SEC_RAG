"""Stage events of the service as records, read from the log files of the local stack.

The service and the worker write one JSON object per line for each stage event (see
``sec_rag.pipeline.stage_events``), among other log text. ``parse_event_line`` keeps the lines
that are exactly one event of the fixed field sets and drops every other line. An *event source*
gives the events written since a mark; the local stack's source reads the bytes that the service
and the worker logs grew by, the deployed service's source (``journal``) asks the journal of its
host.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sec_rag.pipeline.stage_events import EVENT_FIELDS

_TAIL_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class StageEvent:
    """One event: its name and its fields. A log line carries no time; the block of an event is
    known from the marks it was read between."""

    name: str
    fields: Mapping[str, Any]

    def number(self, field: str) -> float | None:
        """The numeric field, or None when it is null (a stage that did not run)."""
        value = self.fields[field]
        return None if value is None else float(value)


@dataclass(frozen=True)
class EventReading:
    """The events of one window, or the reason they cannot be had.

    ``available`` is False when the source cannot say what happened in the window (a log
    file is unreadable); an available reading with no events means that none were written.
    """

    events: tuple[StageEvent, ...]
    available: bool = True
    warning: str | None = None


class EventSource(Protocol):
    """Where the events of the service come from."""

    def mark(self) -> Any:
        """A position in the events written so far."""
        ...

    def events_since(self, start: Any) -> EventReading:
        """The events written after ``start``, a mark of this source, up to now."""
        ...


def parse_event_line(line: str) -> StageEvent | None:
    """The event of a log line, or None when the line is not exactly one event."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        document = json.loads(text)
    except ValueError:
        return None
    if not isinstance(document, dict):
        return None
    name = document.get("event")
    expected = EVENT_FIELDS.get(name) if isinstance(name, str) else None
    if expected is None or set(document) != set(expected):
        return None
    return StageEvent(name, {key: document[key] for key in expected})


def parse_event_lines(text: str) -> tuple[StageEvent, ...]:
    return tuple(event for line in text.splitlines()
                 if (event := parse_event_line(line)) is not None)


class LogFileSource:
    """The events in log files that grow while the service runs (the local stack's)."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self._paths = tuple(paths)

    def mark(self) -> dict[Path, int]:
        """The size of each file up to its last complete line."""
        return {path: _complete_size(path) for path in self._paths}

    def events_since(self, start: Mapping[Path, int]) -> EventReading:
        return self.events_between(start, self.mark())

    def events_between(self, start: Mapping[Path, int], end: Mapping[Path, int]) -> EventReading:
        events: list[StageEvent] = []
        for path in self._paths:
            first, last = start.get(path, 0), end.get(path, 0)
            if last <= first:
                continue
            try:
                with open(path, "rb") as handle:
                    handle.seek(first)
                    data = handle.read(last - first)
            except OSError:
                return EventReading((), False, f"the log {path.name} could not be read")
            events.extend(parse_event_lines(data.decode("utf-8", errors="replace")))
        return EventReading(tuple(events))


def _complete_size(path: Path) -> int:
    """The length of ``path`` up to and including its last newline; 0 when it has none or is absent."""
    try:
        with open(path, "rb") as handle:
            end = handle.seek(0, 2)
            position = end
            while position > 0:
                size = min(_TAIL_CHUNK_BYTES, position)
                position -= size
                handle.seek(position)
                index = handle.read(size).rfind(b"\n")
                if index >= 0:
                    return position + index + 1
    except OSError:
        return 0
    return 0
