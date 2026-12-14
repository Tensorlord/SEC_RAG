"""The client of the evaluation: what it sends, the service's refusals and the token."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline_eval.service_client import (
    USER_AGENT,
    Connection,
    HttpReply,
    HttpTransport,
    OutsideCorpus,
    RateLimited,
    ServiceClient,
    TransportFailure,
    parse_endpoint,
    read_token,
)
from tests.pipeline_eval_service_support import (
    ACCESSION_C,
    TOKEN,
    FakeClock,
    FakeEvents,
    FakeService,
    answer,
    client_for,
    refused,
)
from tests.pipeline_eval_support import ACCESSION_A


def build(tmp_path, **options):
    clock = FakeClock()
    service = FakeService(clock, FakeEvents())
    return service, clock, client_for(service, clock, tmp_path, **options)


# ---------------------------------------------------------------- what is sent


def test_a_request_goes_to_the_versioned_route_with_the_token_and_a_user_agent_of_its_own(
    tmp_path,
):
    service, _, client = build(tmp_path)

    client.call("facts search", {"company": "ACME", "concept": "Revenues", "period": "FY2024"})

    command, request, headers = service.requests[0]
    assert command == "facts search"
    assert request == {"company": "ACME", "concept": "Revenues", "period": "FY2024"}
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["User-Agent"] == USER_AGENT
    assert not headers["User-Agent"].startswith("Python-urllib")


def test_the_token_file_is_read_again_for_every_request(tmp_path):
    service, _, client = build(tmp_path)
    client.call("companies search", {"query": "acme"})

    (tmp_path / "token").write_text("rotated-token\n", encoding="ascii")
    client.call("companies search", {"query": "acme"})

    assert [h["Authorization"] for _, _, h in service.requests] == [
        f"Bearer {TOKEN}", "Bearer rotated-token"]


def test_the_token_appears_in_no_reply_and_no_failure(tmp_path):
    service, _, client = build(tmp_path)
    service.script["facts search"] = [refused("unreachable")]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})
    (tmp_path / "token").write_text("not a token line\nsecond line\n", encoding="ascii")
    with pytest.raises(ConfigurationError) as failure:
        client.call("companies search", {"query": "acme"})

    assert reply.status == "unreachable"
    assert reply.error_class == "transport"
    assert TOKEN not in repr(reply)
    assert TOKEN not in str(failure.value)
    assert "not a token line" not in str(failure.value)


def test_the_reply_carries_the_envelope_and_the_time_of_the_request(tmp_path):
    service, clock, client = build(tmp_path)
    service.durations["facts search"] = [0.25]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert (reply.status, reply.error_class, reply.http_status) == ("ok", None, 200)
    assert reply.wall_seconds == 0.25
    assert reply.finished_at - reply.started_at == 0.25
    assert reply.body["facts"][0]["unit"] == "USD"
    assert clock.now == 0.25


def test_an_answer_that_is_no_envelope_is_reported_as_invalid(tmp_path):
    service, _, client = build(tmp_path)
    service.script["facts search"] = [lambda request: answer(200, b"<html>hello</html>")]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert (reply.status, reply.error_class) == ("invalid_answer", "transport")


# ---------------------------------------------------------------- the service's limits


def test_a_service_that_refuses_the_caller_stops_the_run(tmp_path):
    service, _, client = build(tmp_path)
    limited = {"version": 1, "status": "rate_limited", "body": {"message": "Request limit "
               "exceeded."}, "error_class": "rate_limited"}
    service.script["facts search"] = [
        lambda request: answer(429, json.dumps(limited).encode())]

    with pytest.raises(RateLimited) as stop:
        client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert stop.value.reason == "rate_limited"


# ---------------------------------------------------------------- the corpus


def test_an_index_request_outside_the_corpus_is_refused_before_it_is_sent(tmp_path):
    service, _, client = build(tmp_path, indexable={ACCESSION_A})

    with pytest.raises(OutsideCorpus, match=ACCESSION_C):
        client.call("filings index",
                    {"operation_id": "op-1", "accessions": [ACCESSION_A, ACCESSION_C]})

    assert service.requests == []
    assert client.requests_sent == 0


# ---------------------------------------------------------------- the real transport


SERVICE_REQUEST_ID = "0123456789abcdef0123456789abcdef"


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []
    status = 200
    payload = b'{"version":1,"status":"ok","body":{},"error_class":null}'
    request_id = SERVICE_REQUEST_ID

    def do_POST(self):  # noqa: N802 - the name http.server calls
        length = int(self.headers["Content-Length"])
        self.seen.append({"path": self.path, "agent": self.headers["User-Agent"],
                          "authorization": self.headers["Authorization"],
                          "body": self.rfile.read(length)})
        self.send_response(self.status)
        self.send_header("Content-Length", str(len(self.payload)))
        self.send_header("X-Request-Id", self.request_id)
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, *arguments):
        pass


@pytest.fixture
def loopback_server():
    handler = type("Handler", (_Handler,), {"seen": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, handler
    server.shutdown()
    server.server_close()


def test_the_http_transport_sends_the_route_the_agent_and_the_token_to_a_real_server(
    tmp_path, loopback_server
):
    server, handler = loopback_server
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="ascii")
    connection = Connection(
        parse_endpoint(f"http://127.0.0.1:{server.server_port}/prefix"), token_file, 5.0)
    client = ServiceClient(connection, HttpTransport(connection))

    reply = client.call("companies search", {"query": "acme"})

    assert reply.status == "ok"
    seen = handler.seen[0]
    assert seen["path"] == "/prefix/v2/companies/search"
    assert seen["agent"] == USER_AGENT
    assert seen["authorization"] == f"Bearer {TOKEN}"
    assert json.loads(seen["body"]) == {"query": "acme"}
    assert reply.request_id == SERVICE_REQUEST_ID


def test_the_http_transport_reports_a_server_that_hangs_up_as_no_answer(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="ascii")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        threading.Thread(target=lambda: listener.accept()[0].close(), daemon=True).start()
        connection = Connection(parse_endpoint(f"http://127.0.0.1:{port}"), token_file, 5.0)

        with pytest.raises(TransportFailure) as failure:
            HttpTransport(connection).post("/v2/companies/search", {}, b"{}")

    assert failure.value.kind == "unreachable"


# ---------------------------------------------------------------- the token file


def test_the_token_file_must_hold_one_token_line(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text("one two\n", encoding="ascii")

    with pytest.raises(ConfigurationError, match="one token line"):
        read_token(token_file)


# ---------------------------------------------------------------- the request id


def test_the_reply_carries_the_request_id_the_service_answered_with(tmp_path):
    service, _, client = build(tmp_path)

    first = client.call("companies search", {"query": "acme"})
    second = client.call("companies search", {"query": "acme"})

    assert first.request_id == f"{1:032x}"
    assert second.request_id == f"{2:032x}"


@pytest.mark.parametrize("named", [
    None,                                    # no X-Request-Id header
    "0123456789ABCDEF0123456789ABCDEF",      # upper case
    "0123456789abcdef",                      # too short
    "0123456789abcdef0123456789abcdef\r\nx",  # more than the id
])
def test_an_answer_without_a_valid_request_id_gives_none(tmp_path, named):
    service, _, client = build(tmp_path)
    body = json.dumps({"version": 1, "status": "ok", "body": {}, "error_class": None}).encode()
    service.script["companies search"] = [lambda request: HttpReply(200, body, named)]

    reply = client.call("companies search", {"query": "acme"})

    assert reply.status == "ok"
    assert reply.request_id is None
