"""The client of the evaluation: its caps, pacing, gateway retries and the token."""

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
    GatewayUnavailable,
    HttpReply,
    HttpTransport,
    OutsideCorpus,
    RequestCapReached,
    ServiceClient,
    TransportFailure,
    client_configuration_path,
    deployed_client,
    parse_endpoint,
    read_client_configuration,
    read_token,
)
from sec_rag.pipeline_eval.settings import RequestCaps
from tests.pipeline_eval_service_support import (
    ACCESSION_C,
    TOKEN,
    FakeClock,
    FakeEvents,
    FakeService,
    answer,
    client_for,
    deployment,
    gateway_retry,
    refused,
    write_client_configuration,
)
from tests.pipeline_eval_support import ACCESSION_A


def build(tmp_path, **options):
    clock = FakeClock()
    service = FakeService(clock, FakeEvents())
    return service, clock, client_for(service, clock, tmp_path, **options)


def caps(**changes) -> RequestCaps:
    values = {"requests": 100, "index_requests": 10, "read_per_minute": 100,
              "index_per_minute": 10} | changes
    return RequestCaps(**values)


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


# ---------------------------------------------------------------- caps


def test_the_request_that_would_exceed_the_total_cap_is_not_sent(tmp_path):
    service, _, client = build(tmp_path, caps=caps(requests=3))

    for _ in range(3):
        client.call("companies search", {"query": "acme"})
    with pytest.raises(RequestCapReached) as stop:
        client.call("companies search", {"query": "acme"})

    assert stop.value.reason == "requests"
    assert len(service.requests) == 3
    assert client.requests_sent == 3


def test_the_index_cap_stops_index_requests_and_leaves_reads_possible(tmp_path):
    service, _, client = build(tmp_path, caps=caps(index_requests=1),
                               indexable={ACCESSION_A})
    request = {"operation_id": "op-1", "accessions": [ACCESSION_A]}
    client.call("filings index", request)

    with pytest.raises(RequestCapReached) as stop:
        client.call("filings index", request)
    client.call("companies search", {"query": "acme"})

    assert stop.value.reason == "index_requests"
    assert service.count("filings index") == 1
    assert client.index_requests_sent == 1


def test_requests_are_paced_under_the_per_minute_limit(tmp_path):
    service, clock, client = build(tmp_path, caps=caps(read_per_minute=2))

    for _ in range(3):
        client.call("companies search", {"query": "acme"})

    # The third request waits until the first is a minute old; 0.01 s was spent on the first two.
    assert len(service.requests) == 3
    assert clock.sleeps == [pytest.approx(60 - 0.02)]
    assert clock.now >= 60


def test_the_index_class_is_paced_apart_from_reads(tmp_path):
    service, clock, client = build(tmp_path, caps=caps(read_per_minute=1, index_per_minute=1),
                                   indexable={ACCESSION_A})

    client.call("companies search", {"query": "acme"})
    client.call("filings index", {"operation_id": "op-1", "accessions": [ACCESSION_A]})

    assert clock.sleeps == []


def test_a_service_that_refuses_the_caller_stops_the_run(tmp_path):
    service, _, client = build(tmp_path)
    limited = {"version": 1, "status": "rate_limited", "body": {"message": "Request limit "
               "exceeded."}, "error_class": "rate_limited"}
    service.script["facts search"] = [
        lambda request: answer(429, json.dumps(limited).encode())]

    with pytest.raises(RequestCapReached) as stop:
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


# ---------------------------------------------------------------- the gateway


def test_the_gateway_answering_530_is_retried_and_the_retries_are_recorded(tmp_path):
    service, clock, client = build(tmp_path, gateway_retry=gateway_retry(4, 5.0))
    down = lambda request: answer(530, b"<p>the origin is not connected</p>")  # noqa: E731
    service.script["facts search"] = [down, down, lambda request: None]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert reply.status == "ok"
    assert reply.attempts == 3
    assert client.gateway_retries == 2
    assert clock.sleeps == [5.0, 5.0]
    assert client.requests_sent == 3  # every attempt counts against the caps


def test_a_gateway_that_stays_down_ends_the_run_after_the_attempts_given(tmp_path):
    service, _, client = build(tmp_path, gateway_retry=gateway_retry(3))
    service.script["facts search"] = [lambda request: answer(530, b"")]

    with pytest.raises(GatewayUnavailable) as stop:
        client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert stop.value.reason == "gateway_unavailable"
    assert len(service.requests) == 3


def test_an_error_of_the_service_itself_is_not_retried_whatever_its_status(tmp_path):
    service, _, client = build(tmp_path, gateway_retry=gateway_retry(3))
    envelope = json.dumps({"version": 1, "status": "service_unavailable", "body": {},
                           "error_class": "service_unavailable"}).encode()
    service.script["facts search"] = [lambda request: answer(530, envelope)]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert reply.status == "service_unavailable"
    assert len(service.requests) == 1


def test_a_status_that_is_not_configured_as_the_gateways_is_not_retried(tmp_path):
    service, _, client = build(tmp_path, gateway_retry=gateway_retry(3))
    service.script["facts search"] = [lambda request: answer(502, b"")]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert (reply.http_status, reply.status) == (502, "invalid_answer")
    assert len(service.requests) == 1


def test_without_gateway_retries_a_530_is_an_answer_like_any_other(tmp_path):
    service, _, client = build(tmp_path)
    service.script["facts search"] = [lambda request: answer(530, b"")]

    reply = client.call("facts search", {"company": "ACME", "concept": "Revenues"})

    assert (reply.http_status, reply.status) == (530, "invalid_answer")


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


# ---------------------------------------------------------------- the client configuration


def test_the_base_url_and_the_token_file_come_from_the_client_configuration(tmp_path):
    connection = read_client_configuration(write_client_configuration(tmp_path))

    assert (connection.endpoint.scheme, connection.endpoint.host, connection.endpoint.port) == (
        "https", "service.example.invalid", 443)
    assert connection.token_file == tmp_path / "token"
    assert connection.timeout_seconds == 120.0


def test_the_client_configuration_is_found_where_the_client_looks(tmp_path):
    assert client_configuration_path({}, tmp_path) == tmp_path / ".config/sec-rag/client.json"
    own = tmp_path / "elsewhere.json"
    assert client_configuration_path({"SEC_RAG_CLIENT_CONFIG": str(own)}, tmp_path) == own
    with pytest.raises(ConfigurationError, match="absolute"):
        client_configuration_path({"SEC_RAG_CLIENT_CONFIG": "relative.json"}, tmp_path)


@pytest.mark.parametrize(
    "changes",
    [{"base_url": "http://service.example.invalid"}, {"base_url": "https://u:p@service.example.invalid"},
     {"token_file": "relative-secret-file"}, {"request_timeout_seconds": 0}, {"surprise": 1},
     {"version": 2}, {"version": "1"}, {"version": True}],
    ids=["plain http", "credentials in the url", "relative token file", "no timeout",
         "unknown key", "another version", "version as text", "version as a boolean"],
)
def test_a_client_configuration_that_cannot_be_used_is_refused_without_its_values(
    tmp_path, changes
):
    path = write_client_configuration(tmp_path, **changes)

    with pytest.raises(ConfigurationError) as failure:
        read_client_configuration(path)

    for value in changes.values():
        assert str(value) not in str(failure.value)


def test_the_token_file_must_hold_one_token_line(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text("one two\n", encoding="ascii")

    with pytest.raises(ConfigurationError, match="one token line"):
        read_token(token_file)


def test_the_deployed_client_takes_its_endpoint_from_the_user_configuration_and_its_limits_from_the_deployment_file(
    tmp_path,
):
    configuration = write_client_configuration(tmp_path)
    (tmp_path / "token").write_text(TOKEN + "\n", encoding="ascii")
    limits = deployment(tmp_path, caps={"requests": 5, "index_requests": 1,
                                        "read_per_minute": 2, "index_per_minute": 1})
    clock = FakeClock()
    service = FakeService(clock, FakeEvents())

    client = deployed_client(
        limits, [ACCESSION_A], environ={"SEC_RAG_CLIENT_CONFIG": str(configuration)},
        home=tmp_path, transport=service, clock=clock.time, monotonic=clock.monotonic,
        sleep=clock.sleep)

    client.call("companies search", {"query": "acme"})
    with pytest.raises(OutsideCorpus):
        client.call("filings index", {"operation_id": "op", "accessions": [ACCESSION_C]})
    assert service.requests[0][2]["Authorization"] == f"Bearer {TOKEN}"
    assert not service.requests[0][2]["User-Agent"].startswith("Python-urllib")
    # The per-minute limit paces the requests (a pause, not a refusal) and the total cap ends
    # them.
    sent = 1
    with pytest.raises(RequestCapReached):
        while True:
            client.call("companies search", {"query": "acme"})
            sent += 1
    assert sent == 5 == len(service.requests)
    assert clock.sleeps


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
