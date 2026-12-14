"""One authenticated HTTPS call with bounds, mapping every failure to an envelope.

The connection is made with `http.client` directly: no redirect is followed, no proxy
environment variable is consulted, nothing is retried, and certificate and host name
verification always use the default trust store.
"""

from __future__ import annotations

import http.client
import socket
import ssl
import time
from typing import Any

from sec_rag_client import __version__
from sec_rag_client.config import ClientConfig
from sec_rag_client.contract import contract_version
from sec_rag_client.envelope import client_envelope, parse_envelope

USER_AGENT = f"sec-rag-client/{__version__}"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024

UNREACHABLE = "The service could not be reached."
TLS_FAILED = "The secure connection to the service failed."
TIMED_OUT = "The service did not answer in time."
UNEXPECTED_ANSWER = "The service answer was not a valid response."


class _Failure(Exception):
    """A call that produced no service envelope; the text is fixed and safe to print."""


def send(config: ClientConfig, token: str, group: str, action: str, body: bytes) -> dict[str, Any]:
    """POST `body` to the route of the command and return the envelope to report.

    The route declares the request contract version the client was built with, so a service
    that speaks another version refuses the request with a message naming its own.
    """
    route = f"/v{contract_version()}/{group}/{action}"
    try:
        status, raw = _exchange(config, token, route, body)
    except _Failure as failure:
        return client_envelope("service_unavailable", str(failure))
    if 300 <= status < 400:
        return client_envelope("service_unavailable", UNEXPECTED_ANSWER)
    envelope = parse_envelope(raw)
    if envelope is None or (not 200 <= status < 300 and envelope["error_class"] is None):
        return client_envelope("service_unavailable", UNEXPECTED_ANSWER)
    return envelope


def _exchange(config: ClientConfig, token: str, route: str, body: bytes) -> tuple[int, bytes]:
    endpoint = config.endpoint
    deadline = time.monotonic() + config.request_timeout_seconds
    if endpoint.scheme == "https":
        connection: http.client.HTTPConnection = http.client.HTTPSConnection(
            endpoint.host,
            endpoint.port,
            timeout=config.request_timeout_seconds,
            context=ssl.create_default_context(),
        )
    else:
        connection = http.client.HTTPConnection(
            endpoint.host, endpoint.port, timeout=config.request_timeout_seconds
        )
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "Connection": "close",
        "User-Agent": USER_AGENT,
    }
    try:
        connection.request("POST", endpoint.path_prefix + route, body=body, headers=headers)
        # getresponse() detaches the socket from the connection when the server closes it.
        sock = connection.sock
        sock.settimeout(_remaining(deadline))
        response = connection.getresponse()
        _require_identity_encoding(response)
        return response.status, _read_bounded(sock, response, deadline)
    except TimeoutError:
        raise _Failure(TIMED_OUT) from None
    except ssl.SSLError:
        raise _Failure(TLS_FAILED) from None
    except OSError:
        raise _Failure(UNREACHABLE) from None
    except (http.client.HTTPException, ValueError):
        raise _Failure(UNEXPECTED_ANSWER) from None
    finally:
        connection.close()


def _require_identity_encoding(response: http.client.HTTPResponse) -> None:
    encoding = response.getheader("Content-Encoding")
    if encoding is not None and encoding.strip().lower() not in ("", "identity"):
        raise _Failure(UNEXPECTED_ANSWER)


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _read_bounded(
    sock: socket.socket, response: http.client.HTTPResponse, deadline: float
) -> bytes:
    declared = response.getheader("Content-Length")
    if declared is not None:
        try:
            too_large = int(declared) > MAX_RESPONSE_BYTES
        except ValueError:
            raise _Failure(UNEXPECTED_ANSWER) from None
        if too_large:
            raise _Failure(UNEXPECTED_ANSWER)
    chunks: list[bytes] = []
    total = 0
    while not response.isclosed():
        sock.settimeout(_remaining(deadline))
        # read1 returns after one socket read, so the deadline is checked between reads.
        chunk = response.read1(min(READ_CHUNK_BYTES, MAX_RESPONSE_BYTES + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise _Failure(UNEXPECTED_ANSWER)
        chunks.append(chunk)
    return b"".join(chunks)
