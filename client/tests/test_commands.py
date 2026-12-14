"""The seven command lines against a local HTTP service."""

from __future__ import annotations

import json
import time

import pytest
from conftest import OK_ENVELOPE, REQUEST, TOKEN, envelope, run_cli, unused_loopback_url

import sec_rag_client
from sec_rag_client import transport

ROUTES = [
    (["filings", "search"], "/v2/filings/search"),
    (["filings", "index"], "/v2/filings/index"),
    (["catalog", "refresh"], "/v2/catalog/refresh"),
    (["jobs", "status"], "/v2/jobs/status"),
    (["evidence", "search"], "/v2/evidence/search"),
    (["facts", "search"], "/v2/facts/search"),
    (["companies", "search"], "/v2/companies/search"),
]


@pytest.mark.parametrize(("command", "route"), ROUTES)
def test_each_command_posts_its_route_and_prints_the_envelope(setup, service, command, route):
    result = run_cli(setup.environ, [*command, "--output", "json", "--request-json", "-"])

    assert result.code == 0
    assert result.stdout == json.dumps(OK_ENVELOPE) + "\n"
    (request,) = service.requests
    assert (request.method, request.path) == ("POST", route)


def test_request_carries_the_stdin_object_and_the_fixed_headers(setup, service):
    run_cli(setup.environ)

    (request,) = service.requests
    assert request.body == REQUEST.encode("utf-8")
    assert request.header("Authorization") == f"Bearer {TOKEN}"
    assert request.header("Content-Type") == "application/json"
    assert request.header("User-Agent") == f"sec-rag-client/{sec_rag_client.__version__}"
    assert request.header("User-Agent") == transport.USER_AGENT


def test_the_token_is_not_in_the_request_outside_the_authorization_header(setup, service):
    run_cli(setup.environ)

    (request,) = service.requests
    assert TOKEN not in request.path
    assert TOKEN not in request.body.decode("utf-8")
    for name, value in request.headers:
        if name.lower() != "authorization":
            assert TOKEN not in value


def test_token_file_is_read_on_every_call(setup, service):
    run_cli(setup.environ)
    setup.token_file.write_bytes(b"second-token\r\n")
    run_cli(setup.environ)

    assert [r.header("Authorization") for r in service.requests] == [
        f"Bearer {TOKEN}",
        "Bearer second-token",
    ]


def test_base_url_path_prefix_is_kept(setup, service):
    setup.rewrite(base_url=service.url + "/api/")
    run_cli(setup.environ)

    assert service.requests[0].path == "/api/v2/filings/search"


@pytest.mark.parametrize(
    "document",
    [
        envelope("needs_user_choice", None, reason="period_required"),
        envelope("timeout", None),
        envelope("evidence_absent", None),
        envelope("failed", None, jobs=[]),
    ],
)
def test_business_outcomes_exit_zero_and_pass_through_untouched(setup, service, document):
    document["body"]["deadline"] = 1893456000.5
    document["body"]["operation_id"] = "op-1"
    service.reply_json(200, document)

    result = run_cli(setup.environ)

    assert result.code == 0
    assert result.envelope == document


@pytest.mark.parametrize(
    ("http_status", "error_class", "code"),
    [
        (400, "invalid_request", 2),
        (500, "configuration_error", 3),
        (500, "internal_error", 4),
        (401, "authentication_error", 5),
        (429, "rate_limited", 6),
    ],
)
def test_service_errors_map_to_exit_codes_and_keep_the_service_envelope(
    setup, service, http_status, error_class, code
):
    document = envelope(error_class, error_class, message="generic")
    service.reply_json(http_status, document)

    result = run_cli(setup.environ)

    assert result.code == code
    assert result.envelope == document


def test_envelope_with_unknown_error_class_exits_4(setup, service):
    document = envelope("surprise", "surprise")
    service.reply_json(200, document)

    result = run_cli(setup.environ)

    assert result.code == 4
    assert result.envelope == document


@pytest.mark.parametrize("stdin", ["", "   \n", "not json", "[1]", '"text"', "null", '{"a": 1} {}'])
def test_stdin_that_is_not_one_json_object_exits_2_without_a_network_call(setup, service, stdin):
    result = run_cli(setup.environ, stdin=stdin)

    assert result.code == 2
    assert result.envelope["error_class"] == "invalid_request"
    assert result.envelope["status"] == "invalid_request"
    assert service.requests == []


def test_stdin_that_is_not_utf8_exits_2(setup, service):
    result = run_cli(setup.environ, stdin=b'{"company": "\xff"}')

    assert result.code == 2
    assert service.requests == []


def test_stdin_with_a_byte_order_mark_is_accepted_and_sent_without_it(setup, service):
    result = run_cli(setup.environ, stdin=b"\xef\xbb\xbf" + REQUEST.encode("utf-8"))

    assert result.code == 0
    assert service.requests[0].body == REQUEST.encode("utf-8")


def test_the_client_does_not_validate_request_fields(setup, service):
    result = run_cli(setup.environ, stdin='{"unknown_field": [1, 2]}')

    assert result.code == 0
    assert service.requests[0].body == b'{"unknown_field": [1, 2]}'


def test_non_ascii_text_goes_through_as_utf8(setup, service):
    service.reply_json(200, envelope("ok", None, text="net sales — “Apple”"))

    result = run_cli(setup.environ, stdin='{"company": "Café"}')

    assert service.requests[0].body == '{"company": "Café"}'.encode()
    assert result.envelope["body"]["text"] == "net sales — “Apple”"


@pytest.mark.parametrize(
    "argv",
    [
        ["filings", "search", "--output", "json", "--request-json", "request.json"],
        ["filings", "search", "--output", "json"],
        ["filings", "search", "--request-json", "-"],
        ["filings", "search", "--output", "json", "--request-json", "-", "--config", "x"],
        ["filings", "nothing", "--output", "json", "--request-json", "-"],
        ["facts", "index", "--output", "json", "--request-json", "-"],
        [],
    ],
)
def test_command_line_errors_exit_2_with_usage_on_stderr_and_no_envelope(setup, service, argv):
    result = run_cli(setup.environ, argv)

    assert result.code == 2
    assert result.stdout == ""
    assert "usage:" in result.stderr
    assert service.requests == []


def test_version_prints_the_distribution_name_and_version(setup, service):
    result = run_cli(setup.environ, ["--version"], stdin="")

    assert result.code == 0
    assert result.stdout == f"sec-rag-client {sec_rag_client.__version__}\n"
    assert service.requests == []


# Failures of the call itself: exit 7 with a client-made envelope.


def assert_service_unavailable(result):
    assert result.code == 7
    document = result.envelope
    assert document["version"] == 1
    assert document["status"] == "service_unavailable"
    assert document["error_class"] == "service_unavailable"
    assert isinstance(document["body"]["message"], str)


def test_connection_refused_exits_7(setup, service):
    setup.rewrite(base_url=unused_loopback_url())

    assert_service_unavailable(run_cli(setup.environ))


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, b"<html>not json</html>"),
        (200, b""),
        (200, b"[1, 2]"),
        (200, b'{"version": 1, "status": "ok"}'),
        (200, b'{"version": 2, "status": "ok", "body": {}, "error_class": null}'),
        (200, b'{"version": 1, "status": "ok", "body": {}, "error_class": 3}'),
        (200, b'{"version": 1, "status": "ok", "body": {"x": NaN}, "error_class": null}'),
        (200, b"\xff\xfe"),
        (530, b"error code: 1033"),
        (502, b"<html>bad gateway</html>"),
        (500, json.dumps(OK_ENVELOPE).encode()),
        (403, b"error code: 1010"),
    ],
)
def test_an_answer_that_is_not_one_envelope_exits_7(setup, service, status, body):
    service.reply_raw(status, body)

    assert_service_unavailable(run_cli(setup.environ))


def test_answer_with_a_content_encoding_exits_7(setup, service):
    service.reply_raw(200, json.dumps(OK_ENVELOPE).encode(), Content_Encoding="gzip")

    assert_service_unavailable(run_cli(setup.environ))


def test_oversized_body_exits_7(setup, service, monkeypatch):
    monkeypatch.setattr(transport, "MAX_RESPONSE_BYTES", 1024)
    big = envelope("ok", None, text="x" * 2048)
    service.reply_json(200, big)

    assert_service_unavailable(run_cli(setup.environ))


def test_body_exactly_at_the_cap_is_accepted(setup, service, monkeypatch):
    document = envelope("ok", None, text="x" * 100)
    raw = json.dumps(document).encode()
    monkeypatch.setattr(transport, "MAX_RESPONSE_BYTES", len(raw))
    service.reply_raw(200, raw)

    result = run_cli(setup.environ)

    assert result.code == 0
    assert result.envelope == document


def test_oversized_body_without_content_length_exits_7(setup, service, monkeypatch):
    monkeypatch.setattr(transport, "MAX_RESPONSE_BYTES", 1024)

    def close_delimited(handler):
        handler.send_response(200)
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(b"x" * 5000)

    service.behavior = close_delimited

    assert_service_unavailable(run_cli(setup.environ))


def test_content_length_above_the_cap_is_not_read(setup, service, monkeypatch):
    monkeypatch.setattr(transport, "MAX_RESPONSE_BYTES", 1024)
    setup.rewrite(request_timeout_seconds=30)

    def declare_more_than_sent(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", "100000")
        handler.end_headers()
        handler.wfile.write(b"{")
        handler.wfile.flush()
        service.release.wait(20)

    service.behavior = declare_more_than_sent
    started = time.monotonic()
    result = run_cli(setup.environ)

    assert time.monotonic() - started < 10
    assert_service_unavailable(result)


def test_stalled_service_times_out_with_exit_7(setup, service):
    setup.rewrite(request_timeout_seconds=0.5)
    service.behavior = lambda handler: service.release.wait(20)

    started = time.monotonic()
    result = run_cli(setup.environ)

    assert time.monotonic() - started < 10
    assert_service_unavailable(result)


def test_a_service_that_trickles_its_answer_is_cut_at_the_total_timeout(setup, service):
    setup.rewrite(request_timeout_seconds=1)

    def trickle(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        for _ in range(200):
            handler.wfile.write(b" ")
            handler.wfile.flush()
            if service.release.wait(0.2):
                return

    service.behavior = trickle
    started = time.monotonic()
    result = run_cli(setup.environ)

    assert time.monotonic() - started < 5
    assert_service_unavailable(result)


def test_a_redirect_is_not_followed(setup, service):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    hits: list[str] = []

    class Other(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append("POST")
            self.send_response(200)
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *args):
            pass

    other = ThreadingHTTPServer(("127.0.0.1", 0), Other)
    Thread(target=other.serve_forever, daemon=True).start()
    try:
        target = f"http://127.0.0.1:{other.server_address[1]}/v2/filings/search"
        service.reply_raw(307, b"", Location=target)

        result = run_cli(setup.environ)
    finally:
        other.shutdown()
        other.server_close()

    assert_service_unavailable(result)
    assert hits == []
    assert len(service.requests) == 1


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_every_redirect_status_exits_7_even_to_the_same_host(setup, service, status):
    service.reply_raw(status, b"", Location="/elsewhere")

    assert_service_unavailable(run_cli(setup.environ))
    assert len(service.requests) == 1


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (500, json.dumps(envelope("internal_error", "internal_error")).encode()),
        (429, json.dumps(envelope("rate_limited", "rate_limited")).encode()),
        (530, b"error code: 1033"),
        (503, b""),
    ],
)
def test_there_are_no_automatic_retries(setup, service, status, body):
    service.reply_raw(status, body)

    run_cli(setup.environ)

    assert len(service.requests) == 1


def test_a_stalled_service_is_not_retried(setup, service):
    setup.rewrite(request_timeout_seconds=0.3)
    service.behavior = lambda handler: service.release.wait(5)

    run_cli(setup.environ)

    assert len(service.requests) == 1


def test_tls_failure_exits_7(setup, service):
    # The loopback service speaks plain HTTP, so the TLS handshake fails.
    setup.rewrite(base_url=f"https://127.0.0.1:{service.port}")

    result = run_cli(setup.environ)

    assert_service_unavailable(result)


def test_https_connection_verifies_certificate_and_host_name(setup, service, monkeypatch):
    import http.client
    import ssl

    contexts = []

    class RecordingConnection(http.client.HTTPSConnection):
        def __init__(self, *args, **kwargs):
            contexts.append(kwargs.get("context"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(http.client, "HTTPSConnection", RecordingConnection)
    setup.rewrite(base_url=f"https://127.0.0.1:{service.port}")

    run_cli(setup.environ)

    (context,) = contexts
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_proxy_environment_variables_are_ignored(setup, service, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")

    result = run_cli(setup.environ)

    assert result.code == 0
    assert len(service.requests) == 1
