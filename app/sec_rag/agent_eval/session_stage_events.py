"""The stage events of the local stack, by session of the answer layer.

The service and the worker of the local stack write one stage event per finished search and
index job into their logs (``sec_rag.pipeline.stage_events``), with the provider usage of each.
The sessions of a run take turns, so the events written between the start of a session and the
end of its grading belong to that session; those written while the stack started belong to its
setup, which for a warm index is the indexing of the cases' filings. An index job that a session
leaves running ends in a later window.

The run keeps the windows in :data:`STAGE_EVENTS_FILE` of its directory, with the models whose
usage the events count, so that the pipeline's cost can be computed from dated prices whenever
the run is reported (``sec_rag.agent_eval.comparison``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from sec_rag.local_stack import PROCESS_LOG_NAMES, SERVICE_CONFIGURATION_PATH
from sec_rag.pipeline_eval.cost import PricedModels, service_priced_models
from sec_rag.pipeline_eval.stage_event_records import (
    LogFileSource,
    StageEvent,
    parse_event_line,
)
from sec_rag.validated_json import FirstVersion, InvalidDocument, parse_document, read_text

STAGE_EVENTS_FILE = "stage-events.json"


class StageEventsError(InvalidDocument):
    """The stage events of a run cannot be read."""


@dataclass(frozen=True)
class EventWindow:
    """The events of one window; ``available`` is False when the logs could not be read."""

    events: tuple[StageEvent, ...]
    available: bool = True


@dataclass(frozen=True)
class RunStageEvents:
    """What the local stack of a run wrote: during its setup and during each session, by the
    session's key (``agent/case/run``), and the models whose usage the events count."""

    models: PricedModels
    setup: EventWindow
    sessions: Mapping[str, EventWindow]


class StageEventRecorder:
    """Reads the windows of a running stack from its logs, as the sessions take turns."""

    def __init__(self, log_dir: Path, models: PricedModels | None = None) -> None:
        self._source = LogFileSource([log_dir / name for name in PROCESS_LOG_NAMES])
        self.models = models or service_models()
        self.setup = _window(self._source.events_between({}, self._source.mark()))
        self.sessions: dict[str, EventWindow] = {}

    def mark(self) -> Any:
        return self._source.mark()

    def record(self, key: str, start: Any) -> None:
        """Keep the events written since ``start`` (a :meth:`mark`) as those of a session."""
        self.sessions[key] = _window(self._source.events_between(start, self._source.mark()))

    def recorded(self) -> RunStageEvents:
        return RunStageEvents(self.models, self.setup, dict(self.sessions))


def service_models() -> PricedModels:
    """The models of the service configuration that the local stack runs with."""
    return service_priced_models(
        json.loads(SERVICE_CONFIGURATION_PATH.read_text(encoding="utf-8"))
    )


def _window(reading) -> EventWindow:
    return EventWindow(tuple(reading.events), reading.available)


# --------------------------------------------------------------------------- the file


class _Stored(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _StoredModels(_Stored):
    embedding: str
    rerank: str | None


class _StoredWindow(_Stored):
    available: bool
    events: tuple[dict[str, Any], ...]


class _StoredEvents(_Stored):
    version: FirstVersion
    models: _StoredModels
    setup: _StoredWindow
    sessions: dict[str, _StoredWindow]


def stage_events_document(recorded: RunStageEvents) -> dict[str, Any]:
    """The data of :data:`STAGE_EVENTS_FILE`."""

    def window(item: EventWindow) -> dict[str, Any]:
        return {
            "available": item.available,
            "events": [dict(event.fields) for event in item.events],
        }

    return {
        "version": 1,
        "models": {"embedding": recorded.models.embedding, "rerank": recorded.models.rerank},
        "setup": window(recorded.setup),
        "sessions": {key: window(item) for key, item in recorded.sessions.items()},
    }


def read_stage_events(directory: Path) -> RunStageEvents | None:
    """The stage events of the run in ``directory``; None for a run without a local stack."""
    path = directory / STAGE_EVENTS_FILE
    if not path.exists():
        return None
    stored, _ = parse_document(
        _StoredEvents, read_text(path, StageEventsError), str(path), StageEventsError
    )

    def window(item: _StoredWindow) -> EventWindow:
        events = []
        for fields in item.events:
            event = parse_event_line(json.dumps(fields))
            if event is None:
                raise StageEventsError(f"{path}: an event that is not a stage event")
            events.append(event)
        return EventWindow(tuple(events), item.available)

    return RunStageEvents(
        PricedModels(stored.models.embedding, stored.models.rerank),
        window(stored.setup),
        {key: window(item) for key, item in stored.sessions.items()},
    )
