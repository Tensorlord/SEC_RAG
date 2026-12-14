"""Requests to the HTTP service, from the evaluation as one caller.

``ServiceClient.call`` sends one command and returns the answer with the time it took. It is the
only place where the evaluation talks to a service, so its guarantees hold in one place:

- a ``filings index`` request names only accessions of the corpus, whatever the caller built;
- when the service answers ``rate_limited`` the run stops sending (``RateLimited``) and reports
  what it measured so far;
- the token is read from its file for every request and appears in no answer, exception or log.
"""

from __future__ import annotations

import http.client
import json
import re
import ssl
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.application import REQUEST_CONTRACT_VERSION
from sec_rag.pipeline.http_transport import REQUEST_ID_HEADER

USER_AGENT = "sec-rag-pipeline-eval/1"
_MAX_ANSWER_BYTES = 4 * 1024 * 1024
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


class RateLimited(ServiceRunStop):
    """The service refused the caller for exceeding its request limits."""

    reason = "rate_limited"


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
    request as the client saw it; ``started_at`` and ``finished_at`` are epoch seconds of it.
    ``request_id`` is the id the service gave it (its search stage event carries the same id),
    None when the answer named none or a malformed one.
    """

    command: str
    http_status: int | None
    status: str
    body: dict[str, Any]
    error_class: str | None
    wall_seconds: float
    started_at: float
    finished_at: float
    request_id: str | None = None

    @property
    def succeeded(self) -> bool:
        """Whether the service answered with an envelope that is not an error."""
        return self.error_class is None


class ServiceClient:
    """Sends commands to one service; safe to use from several threads.

    ``indexable`` is the set of accessions a ``filings index`` request may name; None for no
    restriction.
    """

    def __init__(
        self,
        connection: Connection,
        transport: Transport,
        *,
        indexable: Collection[str] | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._connection, self._transport = connection, transport
        self._indexable = None if indexable is None else frozenset(indexable)
        self._clock, self._monotonic = clock, monotonic
        self._lock = threading.Lock()
        self.requests_sent = 0
        self.index_requests_sent = 0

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
        with self._lock:
            self.requests_sent += 1
            if command == _INDEX_COMMAND:
                self.index_requests_sent += 1
        reply = self._send(command, path, body)
        if reply.error_class == "rate_limited":
            raise RateLimited(f"the service refused the caller: {reply.status}")
        return reply

    def _send(self, command: str, path: str, body: bytes) -> Reply:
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
            return self._reply(command, started, started_at, None, failure.kind, {}, "transport")
        envelope = _envelope(answer.body)
        request_id = _request_id(answer.request_id)
        if envelope is None:
            return self._reply(command, started, started_at, answer.status, "invalid_answer", {},
                               "transport", request_id)
        return self._reply(command, started, started_at, answer.status, envelope["status"],
                           envelope["body"], envelope["error_class"], request_id)

    def _reply(self, command, started, started_at, http_status, status, body, error_class,
               request_id=None) -> Reply:
        return Reply(command, http_status, status, body, error_class,
                     self._monotonic() - started, started_at, self._clock(), request_id)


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
