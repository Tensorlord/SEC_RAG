"""Run the scripted service on a loopback port and log the requests it receives.

``running_scripted_service`` composes the pipeline's own HTTP server, transport and
application over the adapters of ``adapters``, brings them into the state the case describes,
and serves them from a thread until its block ends. The case's faults come from the
application's own rules: a rate limit is the transport's quota of a request class.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import httpx

from sec_rag.agent_eval.scripted_service.adapters import (
    CaseFacts,
    CaseOrderEmbedder,
    CaseParser,
    CaseSec,
    UnchangedOrderReranker,
)
from sec_rag.agent_eval.scripted_service.data import (
    SERVICE_CONFIG_PATH,
    CommandClass,
    Filing,
    ServiceData,
    validate_service,
)
from sec_rag.catalog import CatalogConfig
from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.pipeline.application import REQUEST_CONTRACT_VERSION, Application, RequestContext
from sec_rag.pipeline.catalog_refresh import CatalogRefresher
from sec_rag.pipeline.catalog_search import CatalogSearch
from sec_rag.pipeline.chunk_index import InMemoryChunkIndex
from sec_rag.pipeline.chunker import CharacterChunker
from sec_rag.pipeline.company_directory import CompanyDirectoryConfig
from sec_rag.pipeline.http_transport import (
    LISTEN_HOST,
    HttpConfig,
    HttpTransport,
    QuotaLimiter,
    _bearer_token,
    serve_http,
)
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.request_budget import FakeRequestBudget
from sec_rag.pipeline.retrieval import search_evidence
from sec_rag.pipeline.retrieval_config import RetrievalConfig
from sec_rag.pipeline.runtime import build_company_directory
from sec_rag.pipeline.sec_http import (
    PipelineDocumentFetcher,
    PrimaryDocumentFetcher,
    SecHttpClient,
)
from sec_rag.pipeline.state_stores import MemoryStateStores
from sec_rag.pipeline.worker import Pipeline, PipelineConfig

CALLER_NAME = "agent-eval"
# The caller and global ceiling of a class that the case does not limit: no session reaches it.
_UNLIMITED = 1_000_000
# The highest request rate the budget accepts; the SEC it protects is a stand-in here.
_SEC_REQUESTS_PER_SECOND = 10
_SEC_FOREGROUND_SHARE = 5
# SEC clients must name a contact; no request leaves the process.
_SEC_USER_AGENT = "sec-rag scripted service scripted@scripted.invalid"
# The facts service wants a database address in the environment; the rows come from the case.
_FACTS_DATABASE_VARIABLE = "SEC_RAG_SCRIPTED_FACTS_DATABASE"
# A search with one of these statuses offers its bundles for indexing; after any other the
# client refreshes the catalog or begins again before it indexes.
_OFFERING_STATUSES = ("ok", "needs_user_choice")
_SEARCH_ROUTE = f"/v{REQUEST_CONTRACT_VERSION}/filings/search"
_PREPARATION_DEADLINE_SECONDS = 60
_START_TIMEOUT_SECONDS = 60
_STOP_TIMEOUT_SECONDS = 30


class ScriptedServiceError(Exception):
    """The scripted service could not be started or stopped."""


@dataclass(frozen=True)
class LoggedRequest:
    """One request the service received, whether or not it was accepted."""

    received: datetime
    method: str | None  # None, like ``path``, when the server rejected the request unread
    path: str | None
    body: bytes
    authenticated: bool  # whether the request carried the service's token
    http_status: int | None  # None while unanswered and for a rejected request
    response: Mapping[str, Any] | None  # the envelope of the answer
    # The first line of a request that never reached the transport: malformed, incomplete or
    # too large.
    rejected_request_line: bytes | None


class _Connection:
    """What the log learns about one connection; the server takes one request per connection."""

    def __init__(self) -> None:
        self.received = datetime.now(UTC)
        self.first_line = b""
        self.handled: LoggedRequest | None = None

    def receive(self, data: bytes) -> None:
        if not self.first_line.endswith(b"\n"):
            line, newline, _ = data.partition(b"\n")
            self.first_line += line + newline

    def request(self) -> LoggedRequest | None:
        if self.handled is not None:
            return self.handled
        if not self.first_line:
            return None  # nothing was sent
        return LoggedRequest(self.received, None, None, b"", False, None, None, self.first_line)


# The connection whose request the running task handles.
_CONNECTION: contextvars.ContextVar[_Connection] = contextvars.ContextVar(
    "scripted_service_connection"
)


class _ObservedProtocol(asyncio.Protocol):
    """The server's protocol of one connection, seen from outside."""

    def __init__(self, protocol: asyncio.Protocol, loop: _ServerLoop):
        self._protocol, self._loop = protocol, loop

    def connection_made(self, transport):
        self._transport = transport
        self._connection = _Connection()
        self._loop.connections.append(self._connection)
        self._loop.open_transports.add(transport)
        # The server's task for this connection is created here and inherits the value.
        token = _CONNECTION.set(self._connection)
        try:
            self._protocol.connection_made(transport)
        finally:
            _CONNECTION.reset(token)

    def data_received(self, data):
        self._connection.receive(data)
        self._protocol.data_received(data)

    def eof_received(self):
        return self._protocol.eof_received()

    def connection_lost(self, exc):
        self._loop.open_transports.discard(self._transport)
        self._protocol.connection_lost(exc)

    def pause_writing(self):
        self._protocol.pause_writing()

    def resume_writing(self):
        self._protocol.resume_writing()


class _ServerLoop(asyncio.SelectorEventLoop):
    """``serve_http`` hands out neither its port nor its connections; its loop sees both."""

    def __init__(self) -> None:
        super().__init__()
        self.listening: asyncio.Future[int] = self.create_future()
        self.connections: list[_Connection] = []
        self.open_transports: set[asyncio.Transport] = set()

    async def create_server(self, protocol_factory, *args, **kwargs):
        server = await super().create_server(
            lambda: _ObservedProtocol(protocol_factory(), self), *args, **kwargs
        )
        self.listening.set_result(server.sockets[0].getsockname()[1])
        return server


class _LoggingTransport(HttpTransport):
    """The real transport, logging each request and finishing another caller's indexing."""

    def __init__(self, application, config: HttpConfig, pending: dict[str, Filing]):
        super().__init__(application, config)
        self._pending = pending  # by accession: indexed after the first search offering it

    async def handle(self, method, path, headers, body, *, deadline=None, request_id=None):
        connection = _CONNECTION.get()
        request = LoggedRequest(
            connection.received,
            method,
            path,
            body,
            self.registry.authenticate(_bearer_token(headers)) is not None,
            None,
            None,
            None,
        )
        connection.handled = request
        status, response = await super().handle(
            method, path, headers, body, deadline=deadline, request_id=request_id)
        if path == _SEARCH_ROUTE and response["status"] in _OFFERING_STATUSES:
            # Before the answer leaves, so the change precedes the session's next request.
            for bundle in response["body"].get("bundles", []):
                for accession in bundle["accessions"]:
                    filing = self._pending.pop(accession, None)
                    if filing is not None:
                        await _index_filing(self.application, filing)
        connection.handled = dataclasses.replace(request, http_status=status, response=response)
        return status, response


async def _index_filing(application: Application, filing: Filing) -> None:
    """Index one filing as another caller would, ending as its document decides."""
    # ``execute`` indexes only whole bundles of an operation; one filing of a bundle may be
    # indexed or failed while the others are untouched.
    result = await application._dispatch(
        "filings index",
        {"accessions": [filing.accession]},
        RequestContext(
            "another-caller", "scripted", time.time() + _PREPARATION_DEADLINE_SECONDS
        ),
    )
    expected = "ready" if filing.document == "available" else "failed"
    if result["status"] != expected:
        raise ScriptedServiceError(f"indexing {filing.accession} did not end as {expected}")


async def _compose(
    data: ServiceData,
    config: Mapping[str, Any],
    catalog_config: CatalogConfig,
    http: SecHttpClient,
    budget: FakeRequestBudget,
) -> Application:
    """The application over the case's outside world, in the state before the session."""
    state, jobs, index = MemoryStateStores(), FakeJobStore(), InMemoryChunkIndex()
    filings = {filing.accession: filing for company in data.companies for filing in company.filings}
    passages = [passage for filing in filings.values() for passage in filing.passages]
    embedder = CaseOrderEmbedder([passage.text for passage in passages])
    pipeline = Pipeline(
        store=jobs,
        fetcher=PipelineDocumentFetcher(
            PrimaryDocumentFetcher(http, catalog_config.primary_document_url)
        ),
        parser=CaseParser(filings),
        # One chunk per passage, however long it is.
        chunker=CharacterChunker(
            max_characters=max((len(passage.text) for passage in passages), default=1),
            overlap_characters=0,
            boundary="fixed",
            boundary_window_characters=1,
        ),
        embedder=embedder,
        index=index,
        budget=budget,
        config=PipelineConfig(vector_size=embedder.dimensions),
    )
    await index.initialize(vector_size=embedder.dimensions)
    os.environ[_FACTS_DATABASE_VARIABLE] = "unused"
    facts_config = dataclasses.replace(
        FactsConfig.from_mapping(config["facts"]),
        database_url_environment=_FACTS_DATABASE_VARIABLE,
    )
    operations = config["operations"]
    retrieval = RetrievalConfig.from_mapping(config["retrieval"])
    application = Application(
        catalog=state,
        catalog_search=CatalogSearch(state, catalog_config, jobs),
        catalog_refresher=CatalogRefresher(catalog_config, http, state),
        pipeline=pipeline,
        worker=pipeline,  # indexing runs inside the request that asks for it
        jobs=jobs,
        retrieval=functools.partial(
            search_evidence,
            candidate_pool=retrieval.candidate_pool,
            passage_limit=retrieval.passage_limit,
            lexical=retrieval.lexical,
        ),
        embedder=embedder,
        index=index,
        reranker=UnchangedOrderReranker(),
        facts=FactsService(facts_config, lookup=CaseFacts(data)),
        foreground_timeout_seconds=operations["foreground_timeout_seconds"],
        poll_interval_seconds=operations["poll_interval_seconds"],
        response_reserve_seconds=operations["response_reserve_seconds"],
        operation_store=state,
        selection_store=state,
        company_directory=build_company_directory(
            CompanyDirectoryConfig.from_mapping(config["company_directory"]),
            http,
            catalog_config.ticker_url,
        ),
    )
    for company in data.companies:
        if company.catalog == "missing":
            continue
        # A stale catalog was refreshed twice the freshness time ago.
        age = 0 if company.catalog == "fresh" else 2 * catalog_config.freshness_seconds
        refresher = CatalogRefresher(
            catalog_config, http, state, clock=lambda age=age: time.time() - age
        )
        if (await refresher.refresh(company.cik))["status"] != "ok":
            raise ScriptedServiceError(f"the catalog of {company.cik} could not be prepared")
        for filing in company.filings:
            if filing.indexing_attempted:
                await _index_filing(application, filing)
    return application


def _transport(
    data: ServiceData,
    config: Mapping[str, Any],
    application: Application,
    registry: Path,
    token: str,
) -> _LoggingTransport:
    """The transport whose one caller holds ``token`` and is limited as the case says."""
    unlimited = {
        name: {"per_minute": _UNLIMITED, "per_day": _UNLIMITED} for name in get_args(CommandClass)
    }
    caller_limits = dict(unlimited)
    for fault in data.faults.rate_limits:
        # One request more than allowed, which is taken below: a limit of zero is not valid.
        ceiling = fault.allowed_requests + 1
        caller_limits[fault.command_class] = {"per_minute": ceiling, "per_day": ceiling}
    entry = {
        "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
        "caller": CALLER_NAME,
        "limits": caller_limits,
    }
    registry.write_text(json.dumps({"schema_version": 1, "callers": [entry]}), encoding="utf-8")
    http = config["http"]
    pending = {
        filing.accession: filing
        for company in data.companies
        for filing in company.filings
        if filing.indexed_after_search
    }
    transport = _LoggingTransport(
        application,
        HttpConfig(
            http["listen_port"],  # not used: the service listens on a free port
            http["max_request_bytes"],
            http["request_deadline_seconds"],
            registry,
            unlimited,
        ),
        pending,
    )
    # A clock that stands still: a limit does not come back with the next minute.
    started = time.time()
    transport.limiter = QuotaLimiter(unlimited, clock=lambda: started)
    caller = transport.registry.authenticate(token)
    for fault in data.faults.rate_limits:
        transport.limiter.acquire(caller, fault.command_class)
    return transport


class _ServerThread(threading.Thread):
    """The service on its own event loop, so that its caller may block while it answers."""

    def __init__(self, data: ServiceData, registry: Path, token: str):
        super().__init__(name="scripted-service", daemon=True)
        self._data, self._registry, self._token = data, registry, token
        self._ready = threading.Event()
        self._loop: _ServerLoop | None = None
        self._stopping: asyncio.Event | None = None
        self.port: int | None = None
        self.failure: BaseException | None = None

    def run(self) -> None:
        try:
            self._loop = _ServerLoop()
            with asyncio.Runner(loop_factory=lambda: self._loop) as runner:
                runner.run(self._serve())
        except BaseException as failure:  # handed to the thread that started this one
            self.failure = failure
        finally:
            self._ready.set()

    async def _serve(self) -> None:
        self._stopping = asyncio.Event()
        config = json.loads(SERVICE_CONFIG_PATH.read_text(encoding="utf-8"))
        catalog_config = CatalogConfig.from_mapping(config["catalog"])
        budget = FakeRequestBudget(_SEC_REQUESTS_PER_SECOND, _SEC_FOREGROUND_SHARE)
        sec = CaseSec(self._data, catalog_config)
        http = SecHttpClient(
            budget,
            timeout_seconds=catalog_config.http_timeout_seconds,
            retry_attempts=1,
            retry_backoff_seconds=0,
            transport=httpx.MockTransport(sec.respond),
            user_agent=_SEC_USER_AGENT,
        )
        try:
            application = await _compose(self._data, config, catalog_config, http, budget)
            transport = _transport(self._data, config, application, self._registry, self._token)
            server = asyncio.create_task(serve_http(transport, LISTEN_HOST, 0))
            await asyncio.wait(
                (server, self._loop.listening), return_when=asyncio.FIRST_COMPLETED
            )
            if server.done():
                server.result()  # raises why it could not listen
            self.port = self._loop.listening.result()
            self._ready.set()
            await self._stopping.wait()
            # The server waits for its connections before it closes.
            for open_transport in list(self._loop.open_transports):
                open_transport.abort()
            server.cancel()
            await asyncio.gather(server, return_exceptions=True)
        finally:
            await http.aclose()

    def start_serving(self) -> None:
        self.start()
        if not self._ready.wait(_START_TIMEOUT_SECONDS) or self.port is None:
            raise ScriptedServiceError(
                "the scripted service did not start"
                + (f": {type(self.failure).__name__}" if self.failure else "")
            ) from self.failure

    def stop(self) -> None:
        if self.is_alive():
            self._loop.call_soon_threadsafe(self._stopping.set)
            self.join(_STOP_TIMEOUT_SECONDS)
        if self.is_alive():
            raise ScriptedServiceError("the scripted service did not stop")

    def requests(self) -> tuple[LoggedRequest, ...]:
        connections = list(self._loop.connections)
        return tuple(
            request for connection in connections if (request := connection.request()) is not None
        )


@dataclass(frozen=True)
class ScriptedService:
    """A running scripted service, as a client of it needs to know it."""

    base_url: str
    token: str = dataclasses.field(repr=False)
    _server: _ServerThread = dataclasses.field(repr=False)

    def requests(self) -> tuple[LoggedRequest, ...]:
        """Every request received so far, in the order of arrival; kept after the service stops."""
        return self._server.requests()


@contextmanager
def running_scripted_service(service: Mapping[str, Any]) -> Iterator[ScriptedService]:
    """Serve the ``service`` object of a behaviour case on a loopback port until the block ends.

    The object is checked first (``validate_service``). The service accepts the one token it
    returns; the client's configuration and token file are the caller's to write.
    """
    data = validate_service(service)
    token = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="sec-rag-scripted-service-") as directory:
        server = _ServerThread(data, Path(directory) / "callers.json", token)
        server.start_serving()
        try:
            yield ScriptedService(f"http://{LISTEN_HOST}:{server.port}", token, server)
        finally:
            server.stop()
