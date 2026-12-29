"""Doubles and builders for the tests of the service and search runner.

``FakeService`` is an HTTP service in memory: a transport that answers the seven commands from a
small catalog, takes the time a script tells it to on a fake clock, and writes stage events like
the real service does. No test reaches a network.
"""

from __future__ import annotations

import datetime
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from sec_rag.case_approval import Approval, content_sha256
from sec_rag.pipeline.stage_events import EVENT_FIELDS
from sec_rag.pipeline_eval.cases import (
    CompaniesCase,
    FactsCase,
    FilingsCase,
    LoadedCase,
    RetrievalCase,
)
from sec_rag.pipeline_eval.corpus import CorpusFiling
from sec_rag.pipeline_eval.service_client import (
    Connection,
    HttpReply,
    ServiceClient,
    TransportFailure,
    parse_endpoint,
)
from sec_rag.pipeline_eval.settings import Deployment, GatewayRetry, RequestCaps
from sec_rag.pipeline_eval.stage_event_records import EventReading, StageEvent
from tests.pipeline_eval_support import (
    ACCESSION_A,
    ACCESSION_B,
    companies_case,
    facts_case,
    filings_case,
    manifest_entry,
    retrieval_case,
)

TOKEN = "tok-3f9a-SECRET-value"
EPOCH_AT_START = 1_800_000_000.0
ACCESSION_C = "0000000003-24-000003"
CIK_A, CIK_B = "0000000001", "0000000002"


class FakeClock:
    """One fake time for the client, the run and the service: ``sleep`` and requests advance it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return EPOCH_AT_START + self.now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)


def event(name: str, **fields: Any) -> StageEvent:
    """A valid event: every field of the event is null unless given."""
    values = {field: None for field in EVENT_FIELDS[name]} | {"event": name} | fields
    return StageEvent(name, {field: values[field] for field in EVENT_FIELDS[name]})


class FakeEvents:
    """The events the fake service wrote; ``events_since`` is a slice, like the real sources.

    ``reversed_windows`` hands each window's events over last first, as a source may when
    requests ran at once and their events reached the log in another order. From the reading
    ``fails_from_reading`` on (the first is 1), the source cannot be read any more.
    """

    def __init__(self, *, reversed_windows: bool = False, late_readings: int = 0,
                 fails_from_reading: int | None = None) -> None:
        self.fails_from_reading = fails_from_reading
        self.written: list[StageEvent] = []
        # The first reading(s) after a mark miss the newest event, as a relay that lags does.
        self.late_readings = late_readings
        self.readings = 0
        self._late = 0
        self.reversed_windows = reversed_windows
        self.available = True
        self.warning = "the journal cannot be read"
        self.hidden_names: set[str] = set()  # events of these names are never written

    def write(self, stage_event: StageEvent) -> None:
        if stage_event.name not in self.hidden_names:
            self.written.append(stage_event)

    def mark(self) -> int:
        self._late = self.late_readings
        return len(self.written)

    def events_since(self, start: int) -> EventReading:
        self.readings += 1
        if not self.available or (self.fails_from_reading is not None
                                  and self.readings >= self.fails_from_reading):
            return EventReading((), False, self.warning)
        window = self.written[start:]
        if self._late > 0:
            self._late -= 1
            window = window[:-1]
        return EventReading(tuple(reversed(window) if self.reversed_windows else window))


def corpus_filing(accession: str, *, cik: str = CIK_A, form: str = "10-K",
                  period: str | None = "2024-12-31") -> CorpusFiling:
    entry = manifest_entry(accession, cik=cik, form=form)
    return CorpusFiling.model_validate_json(json.dumps(entry | {"period": period}), strict=True)


def loaded(model: type, content: dict, kind: str, *, approved: bool = True) -> LoadedCase:
    case = model.model_validate_json(json.dumps(content), strict=True)
    digest = content_sha256(content)
    approval = Approval(date=datetime.date(2026, 12, 1),
                        content_sha256=digest if approved else "0" * 64)
    return LoadedCase(kind, case, content, digest, approval)  # type: ignore[arg-type]


def loaded_facts(*, approved: bool = True, **overrides) -> LoadedCase:
    return loaded(FactsCase, facts_case(**overrides), "facts", approved=approved)


def loaded_filings(*, approved: bool = True, **overrides) -> LoadedCase:
    return loaded(FilingsCase, filings_case(**overrides), "filings", approved=approved)


def loaded_companies(*, approved: bool = True, **overrides) -> LoadedCase:
    return loaded(CompaniesCase, companies_case(**overrides), "companies", approved=approved)


def loaded_retrieval(*, approved: bool = True, **overrides) -> LoadedCase:
    return loaded(RetrievalCase, retrieval_case(**overrides), "retrieval", approved=approved)


class FakeService:
    """The service as a transport.

    ``catalog`` maps a company (a CIK, or the name a case uses) to the bundles the service finds
    for it; ``durations`` the seconds each command takes, per command in call order (the last value repeats). The service
    writes the stage events the real one writes, with ``event_share`` of the request time as the
    event's duration, gives every request an id (returned with the answer and written into its
    search event) and keeps the seconds of each id in ``seconds_by_request``.
    """

    def __init__(self, clock: FakeClock, events: FakeEvents, *,
                 catalog: Mapping[str, list[list[str]]] | None = None,
                 durations: Mapping[str, list[float]] | None = None,
                 indexed: set[str] | None = None, index_polls: int = 1,
                 event_share: float = 0.8) -> None:
        self.clock, self.events = clock, events
        self.catalog = {CIK_A: [[ACCESSION_A]], CIK_B: [[ACCESSION_B]],
                        "ACME": [[ACCESSION_A]]} | dict(catalog or {})
        self.durations = {command: list(values) for command, values in (durations or {}).items()}
        self.indexed = set(indexed or ())
        self.index_polls = index_polls
        self.event_share = event_share
        self.requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self.script: dict[str, list[Callable[[dict[str, Any]], HttpReply | None]]] = {}
        self.facts: dict[str, Any] | None = None
        self._calls: dict[str, int] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.operations = 0
        self.seconds_by_request: dict[str, float] = {}

    # ------------------------------------------------------------------ transport

    def post(self, path: str, headers: Mapping[str, str], body: bytes) -> HttpReply:
        command = " ".join(path.split("/")[2:])
        request = json.loads(body)
        with self._lock:
            self.requests.append((command, request, dict(headers)))
            number = self._calls.get(command, 0)
            self._calls[command] = number + 1
            request_id = f"{len(self.requests):032x}"
        scripted = self.script.get(command, [])
        if scripted:
            answer = scripted[min(number, len(scripted) - 1)](request)
            if answer is not None:
                return answer
        seconds = self._duration(command, number)
        self.seconds_by_request[request_id] = seconds
        self.clock.advance(seconds)
        status, answer_body = self._handle(command, request)
        self._write_event(command, status, seconds, request_id)
        return HttpReply(200, json.dumps(
            {"version": 1, "status": status, "body": answer_body, "error_class": None}).encode(),
            request_id)

    def _duration(self, command: str, number: int) -> float:
        values = self.durations.get(command, [0.01])
        return values[min(number, len(values) - 1)]

    def count(self, command: str) -> int:
        return sum(1 for name, _, _ in self.requests if name == command)

    # ------------------------------------------------------------------ the commands

    def _handle(self, command: str, request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if command == "filings search":
            return self._search(request)
        if command == "catalog refresh":
            return "ok", {}
        if command == "filings index":
            return self._index(request)
        if command == "jobs status":
            return self._job_status(request)
        if command == "evidence search":
            return "ok", {"passages": [{"accession": request["accessions"][0], "start": 0,
                                        "end": 10, "label": "Item 7", "text": "x"}]}
        if command == "facts search":
            return self.facts_answer(request)
        if command == "companies search":
            return "ok", {"matches": [{"cik": CIK_A, "name": "Acme", "tickers": ["ACME"]}]}
        raise AssertionError(command)

    def _search(self, request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        with self._lock:
            self.operations += 1
            operation_id = f"op-{self.operations}"
        bundles = []
        for accessions in self.catalog.get(request["company"], []):
            bundles.append({"accessions": accessions, "filings": [
                {"accession": a, "processing_state": "indexed" if a in self.indexed
                 else "discovered"} for a in accessions]})
        return "ok", {"operation_id": operation_id, "bundles": bundles}

    def _index(self, request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        jobs = []
        for accession in request["accessions"]:
            job_id = f"job-{accession}"
            self._jobs[job_id] = {"accession": accession, "polls": 0}
            jobs.append({"job_id": job_id, "status": "queued", "accession": accession})
        return "running", {"jobs": jobs}

    def _job_status(self, request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        job = self._jobs[request["job_id"]]
        job["polls"] += 1
        if job["polls"] < self.index_polls:
            return "running", {"job_id": request["job_id"]}
        self.indexed.add(job["accession"])
        self.events.write(event(
            "index_job_finished", job_id=request["job_id"], accession=job["accession"],
            fetch_seconds=1.0, parse_seconds=0.5, chunk_seconds=0.25, embed_seconds=2.0,
            write_seconds=0.75, verify_seconds=0.25, publish_seconds=0.25, chunk_count=100,
            characters=120000, embedding_tokens=30000, sec_requests=3, outcome="ready"))
        return "ready", {"job_id": request["job_id"]}

    def facts_answer(self, request: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.facts is not None:
            return "ok", self.facts
        return "ok", {"facts": [{"concept": request["concept"], "unit": "USD",
                                 "end_date": "2024-12-31", "value": "200000000",
                                 "accession": ACCESSION_A}]}

    def _write_event(self, command: str, status: str, seconds: float, request_id: str) -> None:
        names = {"evidence search": "evidence_search_finished",
                 "facts search": "facts_search_finished",
                 "filings search": "filings_search_finished",
                 "companies search": "companies_search_finished"}
        if command not in names:
            return
        extra = {}
        if command == "evidence search":
            extra = {"embed_seconds": seconds * 0.25, "search_seconds": seconds * 0.25,
                     "rerank_seconds": seconds * 0.3, "candidate_count": 10, "passage_count": 1,
                     "embedding_tokens": 12, "rerank_tokens": 800}
        self.events.write(event(names[command], request_id=request_id, status=status,
                                duration_seconds=seconds * self.event_share, **extra))


def client_for(service: FakeService, clock: FakeClock, tmp_path: Path, *,
               caps: RequestCaps | None = None, gateway_retry: GatewayRetry | None = None,
               indexable: set[str] | None = None) -> ServiceClient:
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="ascii")
    connection = Connection(parse_endpoint("http://127.0.0.1:1"), token_file, 5.0)
    return ServiceClient(
        connection, service, caps=caps, gateway_retry=gateway_retry, indexable=indexable,
        clock=clock.time, monotonic=clock.monotonic, sleep=clock.sleep)


# --------------------------------------------------------------------------- a deployed service


def gateway_retry(attempts: int, delay_seconds: float = 1.0) -> GatewayRetry:
    return GatewayRetry(statuses=(530,), attempts=attempts, delay_seconds=delay_seconds)


def deployment_document(directory: Path, **sections: Any) -> dict[str, Any]:
    """A valid deployment file of placeholder values; a test changes one thing. ``directory``
    holds the key and the known-hosts file the SSH target names."""
    return {
        "version": 1,
        "caps": {"requests": 500, "index_requests": 10, "read_per_minute": 1000,
                 "index_per_minute": 100},
        "gateway_retry": {"statuses": [530], "attempts": 4, "delay_seconds": 5.0},
        "journal": {
            "ssh": {"host": "host.example.invalid", "port": 22, "user": "evaluator",
                    "identity_file": (directory / "key").as_posix(),
                    "known_hosts_file": (directory / "known-hosts").as_posix()},
            "command": "journalctl",
            "units": ["example-http.service", "example-worker.service"],
            "timeout_seconds": 30.0,
            "read_attempts": 3,
            "read_delay_seconds": 1.0,
        },
    } | sections


def deployment(directory: Path, **sections: Any) -> Deployment:
    return Deployment.model_validate_json(
        json.dumps(deployment_document(directory, **sections)), strict=True)


def write_deployment(directory: Path, **sections: Any) -> Path:
    """The deployment file and the files its SSH target names."""
    (directory / "key").write_text("not a real key\n", encoding="ascii")
    (directory / "known-hosts").write_text("host.example.invalid ssh-ed25519 AAAA\n",
                                           encoding="ascii")
    path = directory / "deployment.json"
    path.write_text(json.dumps(deployment_document(directory, **sections)), encoding="utf-8")
    return path


def write_client_configuration(directory: Path, **changes: Any) -> Path:
    """The configuration of the user's ``sec-rag`` client, naming the token file of ``directory``."""
    document = {"version": 1, "base_url": "https://service.example.invalid",
                "token_file": (directory / "token").as_posix(),
                "request_timeout_seconds": 120} | changes
    path = directory / "client.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def answer(status: int, body: Mapping[str, Any] | bytes | None = None) -> HttpReply:
    """A scripted HTTP answer: an envelope for a mapping, the bytes as they are otherwise."""
    if isinstance(body, bytes):
        return HttpReply(status, body)
    envelope = {"version": 1, "status": "ok", "body": dict(body or {}), "error_class": None}
    return HttpReply(status, json.dumps(envelope).encode())


def refused(kind: str):
    """A scripted answer that is no answer: the connection failed."""
    def raise_failure(request: dict[str, Any]) -> HttpReply:
        raise TransportFailure(kind)
    return raise_failure
