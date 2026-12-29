"""Requests to the HTTP service, from the evaluation as one caller.

``ServiceClient.call`` sends one command and returns the answer with the time it took. It is the
only place where the evaluation talks to a service, so the guarantees of the deployed profile
hold in one place:

- the number of requests never exceeds the caps (``RequestCaps``): the request that would exceed
  one is not sent, and ``RequestCapReached`` ends the run with the sample taken so far;
- requests are paced under the caller's per-minute limits, so the service has no reason to
  refuse them; when it does answer ``rate_limited`` the run stops the same way;
- a ``filings index`` request names only accessions of the corpus, whatever the caller built;
- a gateway in front of the service may answer for it while it cannot reach it (for some seconds
  after a restart): a request answered with a configured gateway status and no service envelope
  is tried again within the configured attempts, then ``GatewayUnavailable`` ends the run;
- what the client itself waits, for the pace and before a gateway retry, is counted apart from
  the time of the request (``Reply.paced_seconds``, ``Reply.retry_delay_seconds``), so it is
  never taken for the time of the request;
- the User-Agent is not the default one of Python, which some front ends refuse;
- the token is read from its file for every request and appears in no answer, exception or log.
"""

from __future__ import annotations

import http.client
import json
import re
import ssl
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.application import REQUEST_CONTRACT_VERSION
from sec_rag.pipeline.http_transport import REQUEST_ID_HEADER
from sec_rag.pipeline_eval.settings import Deployment, GatewayRetry, RequestCaps

USER_AGENT = "sec-rag-pipeline-eval/1"
_MAX_ANSWER_BYTES = 4 * 1024 * 1024
_MINUTE_SECONDS = 60.0
# The file the user's ``sec-rag`` client reads, and the variable that replaces its path.
CLIENT_CONFIGURATION_VARIABLE = "SEC_RAG_CLIENT_CONFIG"
CLIENT_CONFIGURATION_PARTS = (".config", "sec-rag", "client.json")
_CLIENT_CONFIGURATION_KEYS = ("version", "base_url", "token_file", "request_timeout_seconds")
_CLIENT_CONFIGURATION_VERSION = 1  # the one the ``sec-rag`` client accepts
# The token grammar of RFC 6750 (b64token).
_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]+")
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
# The grammar of the request id the service returns (``new_request_id``: 32 lowercase hex digits).
_REQUEST_ID = re.compile(r"[0-9a-f]{32}")
# The commands of the filings index class; every other command is a read.
_INDEX_COMMAND = "filings index"


class ServiceRunStop(Exception):
    """The run must stop sending: it reports what it measured so far and ends with exit 2."""

    reason = "stopped"


class RequestCapReached(ServiceRunStop):
    """A cap of the deployed profile would be exceeded, or the service refused the caller."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"request cap reached: {reason}")
        self.reason = reason


class GatewayUnavailable(ServiceRunStop):
    """The gateway answered for the service through every attempt."""

    reason = "gateway_unavailable"

    def __init__(self, attempts: int) -> None:
        super().__init__(f"the gateway answered for the service in each of {attempts} attempts")


class OutsideCorpus(ConfigurationError):
    """A request would index a filing that is not in the corpus; it was not sent."""


class TransportFailure(Exception):
    """The request got no HTTP answer; ``kind`` is a fixed word and the text holds no secret."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class HttpReply:
    """An HTTP answer; ``request_id`` is the value of its ``X-Request-Id`` header, if any."""

    status: int
    body: bytes
    request_id: str | None = None


class Transport(Protocol):
    def post(self, path: str, headers: Mapping[str, str], body: bytes) -> HttpReply:
        """One POST; raises ``TransportFailure`` when there is no HTTP answer."""
        ...


@dataclass(frozen=True)
class Endpoint:
    scheme: str
    host: str
    port: int
    path_prefix: str

    @property
    def loopback(self) -> bool:
        return self.host.lower() in _LOOPBACK_HOSTS


@dataclass(frozen=True)
class Connection:
    """Where the service is and how the caller proves itself."""

    endpoint: Endpoint
    token_file: Path
    timeout_seconds: float


def parse_endpoint(base_url: object) -> Endpoint:
    """The endpoint of a base URL: https, or http on the loopback address only."""
    invalid = ConfigurationError("the service base URL is not a valid URL")
    if not isinstance(base_url, str):
        raise invalid
    try:
        parts = urlsplit(base_url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise invalid from None
    if (parts.scheme not in ("https", "http") or not host or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment):
        raise invalid
    endpoint = Endpoint(parts.scheme, host, port or (443 if parts.scheme == "https" else 80),
                        parts.path.rstrip("/"))
    if endpoint.scheme == "http" and not endpoint.loopback:
        raise ConfigurationError("the service base URL must use https")
    return endpoint


def client_configuration_path(environ: Mapping[str, str], home: Path) -> Path:
    """The file of the user's ``sec-rag`` client: the variable's path, else the user's own."""
    override = environ.get(CLIENT_CONFIGURATION_VARIABLE)
    if not override:
        return home.joinpath(*CLIENT_CONFIGURATION_PARTS)
    path = Path(override)
    if not path.is_absolute():
        raise ConfigurationError(f"{CLIENT_CONFIGURATION_VARIABLE} must be an absolute path")
    return path


def read_client_configuration(path: Path) -> Connection:
    """The deployed service's ``base_url`` and token file, from the client configuration.

    The messages name fixed keys only, never a value of the file.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ConfigurationError(
            "no client configuration found; run `sec-rag setup` to create it") from None
    except (OSError, ValueError):
        raise ConfigurationError("the client configuration is unreadable or not JSON") from None
    if not isinstance(document, dict) or set(document) != set(_CLIENT_CONFIGURATION_KEYS):
        raise ConfigurationError(
            f"the client configuration must hold exactly the keys "
            f"{', '.join(_CLIENT_CONFIGURATION_KEYS)}")
    version = document["version"]
    if type(version) is not int or version != _CLIENT_CONFIGURATION_VERSION:
        raise ConfigurationError("the client configuration's version is not supported")
    token_file, timeout = document["token_file"], document["request_timeout_seconds"]
    if not isinstance(token_file, str) or not Path(token_file).is_absolute():
        raise ConfigurationError("the client configuration's token_file must be an absolute path")
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
        raise ConfigurationError(
            "the client configuration's request_timeout_seconds must be a positive number")
    return Connection(parse_endpoint(document["base_url"]), Path(token_file), float(timeout))


def read_token(token_file: Path) -> str:
    """The one-line token file; the messages never hold the token."""
    try:
        text = token_file.read_text(encoding="ascii")
    except (OSError, ValueError):
        raise ConfigurationError("the token file is unreadable") from None
    token = text.removesuffix("\n").removesuffix("\r")
    if _TOKEN.fullmatch(token) is None:
        raise ConfigurationError("the token file must hold exactly one token line")
    return token


class HttpTransport:
    """The real transport: no redirect, no proxy, the default trust store."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection

    def post(self, path: str, headers: Mapping[str, str], body: bytes) -> HttpReply:
        endpoint, timeout = self._connection.endpoint, self._connection.timeout_seconds
        if endpoint.scheme == "https":
            channel: http.client.HTTPConnection = http.client.HTTPSConnection(
                endpoint.host, endpoint.port, timeout=timeout, context=ssl.create_default_context())
        else:
            channel = http.client.HTTPConnection(endpoint.host, endpoint.port, timeout=timeout)
        try:
            channel.request("POST", endpoint.path_prefix + path, body=body, headers=dict(headers))
            response = channel.getresponse()
            data = response.read(_MAX_ANSWER_BYTES + 1)
        except TimeoutError:
            raise TransportFailure("timeout") from None
        except ssl.SSLError:
            raise TransportFailure("tls") from None
        except (OSError, http.client.HTTPException):
            raise TransportFailure("unreachable") from None
        finally:
            channel.close()
        if len(data) > _MAX_ANSWER_BYTES:
            raise TransportFailure("too_large")
        return HttpReply(response.status, data, response.getheader(REQUEST_ID_HEADER))


@dataclass(frozen=True)
class Reply:
    """One command's answer and what it took.

    ``status`` and ``body`` are the service envelope's; when no envelope came back ``status`` is
    the fixed word of the failure (``timeout``, ``unreachable``, ``tls``, ``too_large`` or
    ``invalid_answer``) and ``error_class`` is ``transport``. ``wall_seconds`` is the time of the
    last attempt as the client saw it; ``started_at`` and ``finished_at`` are epoch seconds of
    that attempt. ``request_id`` is the id the service gave that attempt (its search stage event
    carries the same id), None when the answer named none or a malformed one.
    ``paced_seconds`` and ``retry_delay_seconds`` are what the client held this command back on
    its own account before and between its attempts: for the per-minute pace, and before a
    gateway retry.
    """

    command: str
    http_status: int | None
    status: str
    body: dict[str, Any]
    error_class: str | None
    wall_seconds: float
    started_at: float
    finished_at: float
    attempts: int
    request_id: str | None = None
    paced_seconds: float = 0.0
    retry_delay_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        """Whether the service answered with an envelope that is not an error."""
        return self.error_class is None


class ServiceClient:
    """Sends commands to one service; safe to use from several threads.

    ``gateway_retry`` says which answers are the gateway's and how often such a request is tried;
    None for a service reached directly, where every status is an answer like any other.
    """

    def __init__(
        self,
        connection: Connection,
        transport: Transport,
        *,
        caps: RequestCaps | None = None,
        gateway_retry: GatewayRetry | None = None,
        indexable: Collection[str] | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._connection, self._transport = connection, transport
        self._caps = caps
        self._gateway_retry = gateway_retry
        self._indexable = None if indexable is None else frozenset(indexable)
        self._clock, self._monotonic, self._sleep = clock, monotonic, sleep
        self._lock = threading.Lock()
        self.requests_sent = 0
        self.index_requests_sent = 0
        self.gateway_retries = 0
        self._windows: dict[str, deque[float]] = {"read": deque(), "index": deque()}

    def call(self, command: str, request: Mapping[str, Any]) -> Reply:
        """Send one command; raises ``ServiceRunStop`` when the run must stop sending."""
        if command == _INDEX_COMMAND and self._indexable is not None:
            outside = [a for a in request.get("accessions", ()) if a not in self._indexable]
            if outside or not request.get("accessions"):
                raise OutsideCorpus(
                    f"`filings index` was refused before sending: "
                    f"{', '.join(outside) or 'no accession'} is not a filing of the corpus")
        path = f"/v{REQUEST_CONTRACT_VERSION}/" + "/".join(command.split())
        body = json.dumps(request, ensure_ascii=False).encode("utf-8")
        attempts, paced, delayed = 0, 0.0, 0.0
        while True:
            attempts += 1
            paced += self._reserve(command)
            reply, gateway_down = self._attempt(command, path, body, attempts)
            if not gateway_down:
                break
            if attempts >= self._gateway_retry.attempts:
                raise GatewayUnavailable(attempts)
            with self._lock:
                self.gateway_retries += 1
            delayed += self._hold(self._gateway_retry.delay_seconds)
        if reply.error_class == "rate_limited":
            raise RequestCapReached("rate_limited")
        return replace(reply, paced_seconds=paced, retry_delay_seconds=delayed)

    # ------------------------------------------------------------------ attempts

    def _attempt(self, command: str, path: str, body: bytes, attempts: int) -> tuple[Reply, bool]:
        """One request; the reply, and whether the gateway answered for the service."""
        # The token is read for every request, as the sec-rag client does.
        headers = {
            "Authorization": f"Bearer {read_token(self._connection.token_file)}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        started_at, started = self._clock(), self._monotonic()
        try:
            answer = self._transport.post(path, headers, body)
        except TransportFailure as failure:
            return self._reply(command, started, started_at, attempts, None, failure.kind, {},
                               "transport"), False
        envelope = _envelope(answer.body)
        request_id = _request_id(answer.request_id)
        if envelope is None:
            reply = self._reply(command, started, started_at, attempts, answer.status,
                                "invalid_answer", {}, "transport", request_id)
        else:
            reply = self._reply(command, started, started_at, attempts, answer.status,
                                envelope["status"], envelope["body"], envelope["error_class"],
                                request_id)
        down = (envelope is None and self._gateway_retry is not None
                and answer.status in self._gateway_retry.statuses)
        return reply, down

    def _reply(self, command, started, started_at, attempts, http_status, status, body,
               error_class, request_id=None) -> Reply:
        return Reply(command, http_status, status, body, error_class,
                     self._monotonic() - started, started_at, self._clock(), attempts, request_id)

    # ------------------------------------------------------------------ caps and pacing

    def _reserve(self, command: str) -> float:
        """Count one request against the caps, waiting until the per-minute limit allows it; the
        seconds waited."""
        index = command == _INDEX_COMMAND
        window_name = "index" if index else "read"
        waited = 0.0
        while True:
            with self._lock:
                caps = self._caps
                if caps is not None:
                    if self.requests_sent + 1 > caps.requests:
                        raise RequestCapReached("requests")
                    if index and self.index_requests_sent + 1 > caps.index_requests:
                        raise RequestCapReached("index_requests")
                    wait = self._wait_for_window(window_name, caps, index)
                else:
                    wait = 0.0
                if wait <= 0:
                    now = self._monotonic()
                    self._windows[window_name].append(now)
                    self.requests_sent += 1
                    if index:
                        self.index_requests_sent += 1
                    return waited
            waited += self._hold(wait)

    def _hold(self, seconds: float) -> float:
        """Sleep on the client's own account; the seconds it took."""
        started = self._monotonic()
        self._sleep(seconds)
        return self._monotonic() - started

    def _wait_for_window(self, window_name: str, caps: RequestCaps, index: bool) -> float:
        window = self._windows[window_name]
        now = self._monotonic()
        while window and now - window[0] >= _MINUTE_SECONDS:
            window.popleft()
        limit = caps.index_per_minute if index else caps.read_per_minute
        if len(window) < limit:
            return 0.0
        return window[0] + _MINUTE_SECONDS - now


def deployed_client(
    deployment: Deployment,
    corpus_accessions: Collection[str],
    *,
    environ: Mapping[str, str],
    home: Path,
    transport: Transport | None = None,
    clock: Callable[[], float] = time.time,
    monotonic: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> ServiceClient:
    """The client of the deployed profile: the user's own ``sec-rag`` configuration, the caps and
    gateway retries of the deployment file, and no index request outside ``corpus_accessions``."""
    connection = read_client_configuration(client_configuration_path(environ, home))
    return ServiceClient(
        connection, transport or HttpTransport(connection), caps=deployment.caps,
        gateway_retry=deployment.gateway_retry, indexable=corpus_accessions, clock=clock,
        monotonic=monotonic, sleep=sleep)


def _envelope(raw: bytes) -> dict[str, Any] | None:
    """The service envelope of an answer, or None when the answer is not one."""
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        return None
    if (not isinstance(document, dict) or not isinstance(document.get("status"), str)
            or not isinstance(document.get("body"), dict)
            or not (document.get("error_class") is None
                    or isinstance(document.get("error_class"), str))):
        return None
    return document


def _request_id(value: str | None) -> str | None:
    """The answer's request id when it has the service's grammar; None otherwise."""
    return value if value is not None and _REQUEST_ID.fullmatch(value) else None
