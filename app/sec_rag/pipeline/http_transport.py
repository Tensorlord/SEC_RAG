"""HTTP adapter for the transport-neutral pipeline application."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, fields
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from sec_rag.pipeline.application import (
    REQUEST_CONTRACT_VERSION,
    RESPONSE_ENVELOPE_VERSION,
    UNSUPPORTED_CONTRACT_VERSION_MESSAGE,
    ConfigurationError,
    RequestContext,
)
from sec_rag.service_configuration import SCHEMA_VERSION

_CLASSES = ("read", "filings_index")
_PERIODS = ("per_minute", "per_day")
_COMMAND_PATHS = {
    "/filings/search": "filings search",
    "/catalog/refresh": "catalog refresh",
    "/filings/index": "filings index",
    "/jobs/status": "jobs status",
    "/evidence/search": "evidence search",
    "/facts/search": "facts search",
    "/companies/search": "companies search",
}
# A route declares the request contract version it was written for: ``/v2/facts/search``.
_ROUTES = {f"/v{REQUEST_CONTRACT_VERSION}{path}": command for path, command in _COMMAND_PATHS.items()}
_VERSIONED_PATH = re.compile(r"/v(\d{1,9})(/[a-z]+/[a-z]+)\Z")
_CALLER_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_HEADER_NAME = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
_MAX_REQUEST_LINE_BYTES = 8192
_MAX_HEADER_BYTES = 16384
# The service listens on loopback only; a proxy on the same host is the way in from the network.
LISTEN_HOST = "127.0.0.1"
# The response header that names the id the service gave the request; the search stage events of
# the request carry the same id (``request_id``).
REQUEST_ID_HEADER = "X-Request-Id"


def new_request_id() -> str:
    """A fresh request id: 32 lowercase hex digits."""
    return uuid.uuid4().hex


@dataclass(frozen=True)
class HttpConfig:
    listen_port: int
    max_request_bytes: int
    request_deadline_seconds: float
    caller_registry_path: Path
    global_limits: dict[str, dict[str, int]]


@dataclass(frozen=True)
class Caller:
    name: str
    limits: dict[str, dict[str, int]]


def load_http_config(config_path: str | Path | None) -> HttpConfig:
    """Load and validate HTTP settings without exposing config values in errors.

    The ``http`` section holds exactly the ``HttpConfig`` fields; a key this loader
    does not read is rejected.
    """
    try:
        if not config_path:
            raise ValueError
        path = Path(config_path).resolve()
        document = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
                or document["schema_version"] != SCHEMA_VERSION):
            raise ValueError
        raw = document["http"]
        if set(raw) != {field.name for field in fields(HttpConfig)}:
            raise ValueError
        port = raw["listen_port"]
        max_bytes = raw["max_request_bytes"]
        deadline = raw["request_deadline_seconds"]
        registry = raw["caller_registry_path"]
        global_limits = _validate_limits(raw["global_limits"])
        if (type(port) is not int or not 1 <= port <= 65535
                or type(max_bytes) is not int or max_bytes <= 0
                or type(deadline) not in {int, float} or not 0 < deadline < 100
                or not isinstance(registry, str) or not registry.strip()):
            raise ValueError
        registry_path = Path(registry)
        if not registry_path.is_absolute():
            registry_path = path.parent / registry_path
        return HttpConfig(
            listen_port=port,
            max_request_bytes=max_bytes,
            request_deadline_seconds=float(deadline),
            caller_registry_path=registry_path.resolve(),
            global_limits=global_limits,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        raise ConfigurationError("HTTP transport configuration is unavailable or invalid") from None


def _validate_limits(value: Any) -> dict[str, dict[str, int]]:
    if not isinstance(value, dict) or set(value) != set(_CLASSES):
        raise ValueError
    result: dict[str, dict[str, int]] = {}
    for caller_class in _CLASSES:
        periods = value[caller_class]
        if not isinstance(periods, dict) or set(periods) != set(_PERIODS):
            raise ValueError
        if any(type(periods[period]) is not int or periods[period] <= 0 for period in _PERIODS):
            raise ValueError
        result[caller_class] = {period: periods[period] for period in _PERIODS}
    return result


class CallerRegistry:
    """Read hashed bearer tokens and refresh the cache when the file changes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._signature: tuple[int, int, int, int] | None = None
        self._callers: tuple[tuple[str, Caller], ...] = ()
        self._lock = threading.Lock()
        self._reload_if_changed(force=True)

    def authenticate(self, token: str | None) -> Caller | None:
        if token is None:
            return None
        try:
            token_bytes = token.encode("ascii")
        except UnicodeEncodeError:
            return None
        self._reload_if_changed()
        digest = hashlib.sha256(token_bytes).hexdigest()
        match: Caller | None = None
        for stored_hash, caller in self._callers:
            if hmac.compare_digest(digest, stored_hash):
                match = caller
        return match

    def _reload_if_changed(self, *, force: bool = False) -> None:
        with self._lock:
            try:
                stat = self.path.stat()
                signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns)
                if not force and signature == self._signature:
                    return
                document = json.loads(self.path.read_text(encoding="utf-8"))
                callers = _parse_registry(document)
            except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                raise ConfigurationError("Caller registry is unavailable or invalid") from None
            self._callers = callers
            self._signature = signature


def _parse_registry(document: Any) -> tuple[tuple[str, Caller], ...]:
    if not isinstance(document, dict) or set(document) != {"schema_version", "callers"}:
        raise ValueError
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError
    entries = document["callers"]
    if not isinstance(entries, list):
        raise ValueError
    seen_hashes: set[str] = set()
    seen_names: set[str] = set()
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"token_sha256", "caller", "limits"}:
            raise ValueError
        token_hash, name = entry["token_sha256"], entry["caller"]
        if (not isinstance(token_hash, str) or not _HASH.fullmatch(token_hash)
                or not isinstance(name, str) or not _CALLER_NAME.fullmatch(name)
                or token_hash in seen_hashes or name in seen_names):
            raise ValueError
        limits = _validate_limits(entry["limits"])
        seen_hashes.add(token_hash)
        seen_names.add(name)
        result.append((token_hash, Caller(name, limits)))
    return tuple(result)


class QuotaLimiter:
    """Atomic in-process minute/day ceilings for callers and the whole service."""

    def __init__(self, global_limits: dict[str, dict[str, int]], *, clock=time.time):
        self.global_limits = _validate_limits(global_limits)
        self.clock = clock
        self._counts: dict[tuple[str, str, str, str, int], int] = {}
        self._lock = threading.Lock()

    def acquire(self, caller: Caller, caller_class: str) -> bool:
        now = self.clock()
        minute = int(now // 60)
        day = int(now // 86400)
        with self._lock:
            keys_limits = (
                (("caller", caller.name, caller_class, "per_minute", minute),
                 caller.limits[caller_class]["per_minute"]),
                (("caller", caller.name, caller_class, "per_day", day),
                 caller.limits[caller_class]["per_day"]),
                (("global", "", caller_class, "per_minute", minute),
                 self.global_limits[caller_class]["per_minute"]),
                (("global", "", caller_class, "per_day", day),
                 self.global_limits[caller_class]["per_day"]),
            )
            if any(self._counts.get(key, 0) >= limit for key, limit in keys_limits):
                return False
            for key, _limit in keys_limits:
                self._counts[key] = self._counts.get(key, 0) + 1
            self._counts = {
                key: count for key, count in self._counts.items()
                if key[3] == "per_day" and key[4] >= day
                or key[3] == "per_minute" and key[4] >= minute - 1
            }
            return True


class HttpTransport:
    """Serve HTTP requests through the application contract."""

    def __init__(self, application, config: HttpConfig, *, clock=time.time):
        self.application = application
        self.config = config
        self.clock = clock
        self.registry = CallerRegistry(config.caller_registry_path)
        self.limiter = QuotaLimiter(config.global_limits, clock=clock)

    async def handle(
        self, method: str, path: str, headers: list[tuple[bytes, bytes]], body: bytes,
        *, deadline: float | None = None, request_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Answer one request; ``request_id`` is the id the server returns with the answer."""
        request_deadline = deadline or self.clock() + self.config.request_deadline_seconds
        if method == "GET" and path == "/healthz":
            return 200, _envelope("ok", None, {"live": True})
        if method == "POST" and path not in _ROUTES and _declares_another_version(path):
            return 400, _error("invalid_request", UNSUPPORTED_CONTRACT_VERSION_MESSAGE)
        if method != "POST" or path not in _ROUTES:
            return 400, _error("invalid_request", "Only configured HTTP command routes are supported.")
        if len(body) > self.config.max_request_bytes:
            return 400, _error("invalid_request", "Request body exceeds the configured size limit.")
        token = _bearer_token(headers)
        try:
            caller = self.registry.authenticate(token)
        except ConfigurationError:
            return 500, _error("configuration_error", "HTTP service configuration is unavailable or invalid.")
        if caller is None:
            return 401, _error("authentication_error", "A valid bearer token is required.")
        command = _ROUTES[path]
        caller_class = "filings_index" if command == "filings index" else "read"
        if not self.limiter.acquire(caller, caller_class):
            return 429, _error("rate_limited", "Request limit exceeded.")
        try:
            request = _decode_request(body)
        except (UnicodeError, ValueError, json.JSONDecodeError):
            return 400, _error("invalid_request", "Request body must be one valid JSON object.")
        context = RequestContext(caller.name, "http", request_deadline,
                                 request_id or new_request_id())
        try:
            async with asyncio.timeout(max(0.001, request_deadline - self.clock())):
                response = await self.application.execute(command, request, context)
        except TimeoutError:
            response = _envelope("timeout", None, {})
        except Exception:
            response = _error("internal_error", "Requested evidence is temporarily unavailable.")
        return _http_status(response), response

    async def __call__(self, scope, receive, send) -> None:
        """Minimal ASGI entry point used by the HTTPX test client."""
        if scope.get("type") != "http":
            return
        deadline = self.clock() + self.config.request_deadline_seconds
        request_id = new_request_id()
        body = bytearray()
        try:
            while True:
                message = await asyncio.wait_for(receive(), max(0.001, deadline - self.clock()))
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > self.config.max_request_bytes:
                    status, response = 400, _error(
                        "invalid_request", "Request body exceeds the configured size limit."
                    )
                    break
                if not message.get("more_body", False):
                    status, response = await self.handle(
                        scope["method"].upper(), scope["path"], scope.get("headers", []), bytes(body),
                        deadline=deadline, request_id=request_id,
                    )
                    break
        except TimeoutError:
            status, response = 200, _envelope("timeout", None, {})
        await _asgi_send(send, status, response, request_id)


def _declares_another_version(path: str) -> bool:
    """Whether ``path`` is a command route of a request contract version this service does not serve."""
    match = _VERSIONED_PATH.match(path)
    return match is not None and match.group(2) in _COMMAND_PATHS


def _decode_request(body: bytes) -> Any:
    def reject_constant(_value):
        raise ValueError

    def object_without_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError
            result[key] = value
        return result

    return json.loads(
        body.decode("utf-8"), object_pairs_hook=object_without_duplicates,
        parse_constant=reject_constant,
    )


def _bearer_token(headers: list[tuple[bytes, bytes]]) -> str | None:
    values = [value for name, value in headers if name.lower() == b"authorization"]
    if len(values) != 1:
        return None
    try:
        value = values[0].decode("ascii")
    except UnicodeDecodeError:
        return None
    parts = value.split(" ")
    if len(parts) != 2 or parts[0].casefold() != "bearer" or not parts[1]:
        return None
    return parts[1]


def _envelope(status: str, error_class: str | None, body: dict[str, Any]) -> dict[str, Any]:
    return {"version": RESPONSE_ENVELOPE_VERSION, "status": status,
            "body": body, "error_class": error_class}


def _error(error_class: str, message: str) -> dict[str, Any]:
    return _envelope(error_class, error_class, {"message": message})


def _http_status(response: dict[str, Any]) -> int:
    return {
        "invalid_request": 400,
        "authentication_error": 401,
        "rate_limited": 429,
        "configuration_error": 500,
        "internal_error": 500,
        "service_unavailable": 503,
    }.get(response.get("error_class"), 200)


async def _asgi_send(send, status: int, response: dict[str, Any], request_id: str) -> None:
    status, body = _encode_response(status, response)
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("ascii")),
        (REQUEST_ID_HEADER.lower().encode("ascii"), request_id.encode("ascii")),
    ]})
    await send({"type": "http.response.body", "body": body})


async def serve_http(transport: HttpTransport, host: str, port: int) -> None:
    """Run the small HTTP/1.1 server on the application's asyncio event loop."""

    async def serve_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        deadline = transport.clock() + transport.config.request_deadline_seconds
        request_id = new_request_id()
        status = 400
        response = _error("invalid_request", "Malformed HTTP request.")
        try:
            request_line = await _readline(reader, deadline, transport.clock)
            if len(request_line) > _MAX_REQUEST_LINE_BYTES or not request_line.endswith(b"\r\n"):
                raise ValueError
            parts = request_line[:-2].split(b" ")
            if len(parts) != 3 or parts[2] not in {b"HTTP/1.0", b"HTTP/1.1"}:
                raise ValueError
            method = parts[0].decode("ascii").upper()
            target = parts[1].decode("ascii")
            path = urlsplit(target).path
            headers: list[tuple[bytes, bytes]] = []
            size = 0
            while True:
                line = await _readline(reader, deadline, transport.clock)
                size += len(line)
                if size > _MAX_HEADER_BYTES or len(line) > _MAX_REQUEST_LINE_BYTES:
                    raise ValueError
                if line == b"\r\n":
                    break
                if not line.endswith(b"\r\n") or b":" not in line:
                    raise ValueError
                name, value = line[:-2].split(b":", 1)
                if not _HEADER_NAME.fullmatch(name):
                    raise ValueError
                headers.append((name.lower(), value.strip()))
            transfer_encoding = [value for name, value in headers if name == b"transfer-encoding"]
            content_lengths = [value for name, value in headers if name == b"content-length"]
            if transfer_encoding or len(content_lengths) > 1:
                raise ValueError
            body = b""
            if method == "POST":
                if len(content_lengths) != 1 or not content_lengths[0].isdigit():
                    raise ValueError
                length = int(content_lengths[0])
                if length > transport.config.max_request_bytes:
                    status, response = 400, _error(
                        "invalid_request", "Request body exceeds the configured size limit."
                    )
                else:
                    body = await _readexactly(reader, length, deadline, transport.clock)
                    status, response = await transport.handle(
                        method, path, headers, body, deadline=deadline, request_id=request_id
                    )
            else:
                status, response = await transport.handle(
                    method, path, headers, body, deadline=deadline, request_id=request_id)
        except (UnicodeError, ValueError, asyncio.IncompleteReadError, TimeoutError):
            status, response = 400, _error("invalid_request", "Malformed or incomplete HTTP request.")
        except Exception:
            status, response = 500, _error(
                "internal_error", "Requested evidence is temporarily unavailable."
            )
        try:
            status, payload = _encode_response(status, response)
            reason = HTTPStatus(status).phrase
            writer.write(
                f"HTTP/1.1 {status} {reason}\r\n".encode("ascii")
                + b"Content-Type: application/json; charset=utf-8\r\n"
                + f"Content-Length: {len(payload)}\r\n".encode("ascii")
                + f"{REQUEST_ID_HEADER}: {request_id}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + payload
            )
            await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    server = await asyncio.start_server(serve_connection, host, port, limit=_MAX_HEADER_BYTES)
    async with server:
        await server.serve_forever()


async def _readline(reader: asyncio.StreamReader, deadline: float, clock) -> bytes:
    return await asyncio.wait_for(reader.readline(), max(0.001, deadline - clock()))


async def _readexactly(reader: asyncio.StreamReader, length: int, deadline: float, clock) -> bytes:
    return await asyncio.wait_for(reader.readexactly(length), max(0.001, deadline - clock()))


def _encode_response(status: int, response: dict[str, Any]) -> tuple[int, bytes]:
    try:
        return status, json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        safe = _error("internal_error", "Requested evidence is temporarily unavailable.")
        return 500, json.dumps(safe, ensure_ascii=True, allow_nan=False).encode("ascii")
