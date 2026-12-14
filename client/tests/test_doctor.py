"""`sec-rag doctor` against the local test service."""

from __future__ import annotations

import json
import socket
import threading
from typing import Any
from urllib.parse import urlsplit

import pytest
from conftest import TOKEN, envelope, run_cli, send_body, unused_loopback_url

import sec_rag_client
from sec_rag_client import transport

DOCTOR = ["doctor"]
# The service's fixed answers, copied from its source (http_transport.py and application.py),
# not read from the client: the unknown-route message and the validation message for `{}`.
ROUTE_REJECTION = envelope(
    "invalid_request",
    "invalid_request",
    message="Only configured HTTP command routes are supported.",
)
INVALID = envelope(
    "invalid_request", "invalid_request", message="Required request fields are missing"
)
REJECTED = envelope(
    "authentication_error", "authentication_error", message="A valid bearer token is required."
)
SERVED_ROUTE = "/v2/jobs/status"
WRONG_PATH_PROBLEM = "The service does not serve its command routes at the configured base_url."


def reports(result) -> dict[str, Any]:
    assert result.stdout.count("\n") == 1 and result.stdout.endswith("\n"), result.stdout
    return json.loads(result.stdout)


def serve_like_the_service(service) -> None:
    """Answer as the real service does: an unknown route is rejected before the token is
    looked at, then 401 to a bad token, otherwise the body is validated."""

    def behavior(handler):
        if handler.path != SERVED_ROUTE:
            send_body(handler, 400, json.dumps(ROUTE_REJECTION).encode())
        elif handler.headers.get("Authorization") != f"Bearer {TOKEN}":
            send_body(handler, 401, json.dumps(REJECTED).encode())
        else:
            send_body(handler, 400, json.dumps(INVALID).encode())

    service.behavior = behavior


def test_good_token_passes_every_check_with_one_request(setup, service):
    serve_like_the_service(service)

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 0
    assert result.stderr == ""
    assert reports(result) == {
        "version": 1,
        "transport": "remote",
        "client_version": sec_rag_client.__version__,
        "configuration_loads": True,
        "token_file_readable": True,
        "service_reachable": True,
        "token_accepted": True,
        "problem": None,
    }
    (request,) = service.requests
    assert (request.method, request.path) == ("POST", "/v2/jobs/status")
    assert request.body == b"{}"
    assert request.header("Authorization") == f"Bearer {TOKEN}"


def test_bad_token_is_reported_rejected_with_one_request(setup, service):
    serve_like_the_service(service)
    setup.token_file.write_text("some-other-token\n", encoding="utf-8")

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 5
    report = reports(result)
    assert report["service_reachable"] is True
    assert report["token_accepted"] is False
    assert report["problem"] == "The service rejected the token."
    assert len(service.requests) == 1


@pytest.mark.parametrize("token", [TOKEN, "some-other-token"], ids=["good token", "revoked token"])
@pytest.mark.parametrize("prefix", ["/v2", "/api", "/v2/"])
def test_a_base_url_with_a_wrong_path_is_its_own_problem_whatever_the_token(
    setup, service, prefix, token
):
    # The service rejects an unknown route before it checks the token, so the answer says
    # nothing about the token.
    serve_like_the_service(service)
    setup.rewrite(base_url=service.url + prefix)
    setup.token_file.write_text(token + "\n", encoding="utf-8")

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 3
    assert result.stderr == ""
    assert reports(result) == {
        "version": 1,
        "transport": "remote",
        "client_version": sec_rag_client.__version__,
        "configuration_loads": True,
        "token_file_readable": True,
        "service_reachable": True,
        "token_accepted": None,
        "problem": WRONG_PATH_PROBLEM,
    }
    assert TOKEN not in result.stdout + result.stderr
    assert "some-other-token" not in result.stdout + result.stderr
    assert len(service.requests) == 1


def test_an_invalid_request_answer_that_is_not_the_validation_message_fails_the_check(
    setup, service
):
    service.reply_json(400, envelope("invalid_request", "invalid_request", message="something"))

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 4
    report = reports(result)
    assert report["token_accepted"] is None
    assert report["problem"] == "The service answered the check unexpectedly."
    assert "something" not in result.stdout
    assert len(service.requests) == 1


def test_a_rate_limited_answer_means_the_token_was_accepted(setup, service):
    service.reply_json(429, envelope("rate_limited", "rate_limited"))

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 6
    report = reports(result)
    assert (report["service_reachable"], report["token_accepted"]) == (True, True)
    assert len(service.requests) == 1


def test_unreachable_service_is_reported(setup):
    setup.rewrite(base_url=unused_loopback_url())

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 7
    report = reports(result)
    assert report["configuration_loads"] is True
    assert report["token_file_readable"] is True
    assert report["service_reachable"] is False
    assert report["token_accepted"] is None
    assert report["problem"] == transport.UNREACHABLE


def test_a_tls_failure_is_told_apart_from_an_unreachable_host(setup):
    # A plain-text server that a TLS client cannot talk to.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(5)
        setup.rewrite(base_url=f"https://127.0.0.1:{listener.getsockname()[1]}")

        def answer_in_plain_text():
            try:
                connection, _ = listener.accept()
                connection.recv(4096)  # the TLS hello, so closing does not reset the socket
                connection.sendall(b"not tls")
                connection.close()
            except OSError:
                pass

        thread = threading.Thread(target=answer_in_plain_text, daemon=True)
        thread.start()
        result = run_cli(setup.environ, DOCTOR, stdin=b"")
        thread.join(5)

    assert result.code == 7
    assert reports(result)["service_reachable"] is False
    assert reports(result)["problem"] == transport.TLS_FAILED


def test_unreadable_token_file_makes_no_request(setup, service):
    setup.token_file.unlink()

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 3
    report = reports(result)
    assert report["configuration_loads"] is True
    assert report["token_file_readable"] is False
    assert report["service_reachable"] is None
    assert report["token_accepted"] is None
    assert report["problem"] == "token file is unreadable"
    assert service.requests == []


def test_malformed_token_file_makes_no_request(setup, service):
    setup.token_file.write_text("two words\n", encoding="utf-8")

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 3
    assert reports(result)["token_file_readable"] is False
    assert service.requests == []


@pytest.mark.parametrize(
    "changes",
    [{"version": 2}, {"base_url": None}, {"request_timeout_seconds": 0}, {"extra": 1}],
)
def test_a_configuration_that_does_not_load_makes_no_request(setup, service, changes):
    setup.rewrite(**changes)

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 3
    report = reports(result)
    assert report["configuration_loads"] is False
    assert report["token_file_readable"] is None
    assert report["service_reachable"] is None
    assert service.requests == []


def test_missing_configuration_is_reported_with_the_setup_instruction(service):
    result = run_cli({}, DOCTOR, stdin=b"")

    assert result.code == 3
    assert reports(result)["configuration_loads"] is False
    assert reports(result)["problem"] == (
        "no client configuration found; run `sec-rag setup` to create it"
    )
    assert service.requests == []


def test_doctor_does_not_read_stdin(setup, service):
    serve_like_the_service(service)

    result = run_cli(setup.environ, DOCTOR, stdin=b"this is not json")

    assert result.code == 0


@pytest.mark.parametrize(
    "answer",
    [
        (200, envelope("ok", None)),
        (500, envelope("internal_error", "internal_error", message="boom")),
        (503, envelope("service_unavailable", "service_unavailable", message="secret detail")),
    ],
)
def test_other_answers_fail_the_check_without_repeating_service_text(setup, service, answer):
    status, document = answer
    service.reply_json(status, document)

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code != 0
    assert reports(result)["token_accepted"] is None
    assert "secret detail" not in result.stdout
    assert "boom" not in result.stdout
    assert len(service.requests) == 1


def test_a_garbled_answer_is_unreachable_not_accepted(setup, service):
    service.reply_raw(200, b"<html>captive portal</html>")

    result = run_cli(setup.environ, DOCTOR, stdin=b"")

    assert result.code == 7
    assert reports(result)["service_reachable"] is False
    assert "captive portal" not in result.stdout


def test_doctor_leaks_no_token_host_or_path(setup, service):
    host = urlsplit(service.url).hostname
    port = str(service.port)
    echoing_token = envelope("authentication_error", "authentication_error", message=TOKEN)
    scenarios = (
        lambda: serve_like_the_service(service),
        lambda: service.reply_json(401, echoing_token),
        lambda: setup.token_file.unlink(),
        lambda: setup.rewrite(base_url=unused_loopback_url()),
        lambda: setup.rewrite(token_file=None),
    )

    for configure in scenarios:
        configure()
        result = run_cli(setup.environ, DOCTOR, stdin=b"")
        output = result.stdout + result.stderr
        assert TOKEN not in output
        assert host not in output
        assert port not in output
        assert str(setup.directory) not in output


def test_doctor_through_a_real_process(setup, service, run_process):
    serve_like_the_service(service)

    completed = run_process("doctor", environ=setup.environ)

    assert completed.returncode == 0
    assert json.loads(completed.stdout)["token_accepted"] is True
    assert completed.stderr == b""
    assert len(service.requests) == 1
