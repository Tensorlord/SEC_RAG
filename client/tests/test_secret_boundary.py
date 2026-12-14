"""The token string never reaches stdout, stderr, an envelope or the process arguments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import (
    COMPANIES_ARGV,
    COMPANIES_REQUEST,
    OK_ENVELOPE,
    REQUEST,
    SEARCH_ARGV,
    TOKEN,
    envelope,
    run_cli,
    unused_loopback_url,
)

CLIENT_SOURCE = Path(__file__).resolve().parents[1] / "src"


def break_service(service, setup):
    setup.rewrite(base_url=unused_loopback_url())


def stall(service, setup):
    setup.rewrite(request_timeout_seconds=0.3)
    service.behavior = lambda handler: service.release.wait(5)


def tls_failure(service, setup):
    setup.rewrite(base_url=f"https://127.0.0.1:{service.port}")


def redirect(service, setup):
    service.reply_raw(302, b"", Location=f"http://127.0.0.1:1/?t={TOKEN}")


def oversized(service, setup):
    service.reply_json(200, envelope("ok", None, text=TOKEN * (5 * 1024 * 1024 // len(TOKEN))))


def reflect_in_body(service, setup):
    service.behavior = lambda handler: _send(
        handler, 200, json.dumps(envelope("ok", None, echoed=handler.headers["Authorization"]))
    )


def reflect_in_error_message(service, setup):
    service.behavior = lambda handler: _send(
        handler,
        401,
        json.dumps(
            envelope("authentication_error", "authentication_error", message=f"bad {TOKEN}")
        ),
    )


def reflect_escaped(service, setup):
    escaped = "".join(f"\\u{ord(c):04x}" for c in TOKEN)
    body = f'{{"version": 1, "status": "ok", "body": {{"t": "{escaped}"}}, "error_class": null}}'
    service.reply_raw(200, body.encode())


def reflect_in_non_json(service, setup):
    service.reply_raw(500, f"upstream saw {TOKEN}".encode())


def _send(handler, status, text):
    body = text.encode()
    handler.send_response(status)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("X-Echo", handler.headers["Authorization"])
    handler.end_headers()
    handler.wfile.write(body)


def missing_key(service, setup):
    setup.rewrite(base_url=None)


def bad_token_file(service, setup):
    setup.token_file.write_text(TOKEN + " trailing garbage\n", encoding="utf-8")


def ok_with_status(status, document):
    def arrange(service, setup):
        service.reply_json(status, document)

    return arrange


# The one-line commands of the client, each with a request it accepts: the boundary holds for all.
COMMAND_LINES = {
    "filings search": (SEARCH_ARGV, REQUEST),
    "companies search": (COMPANIES_ARGV, COMPANIES_REQUEST),
}

PATHS = {
    "ok": ok_with_status(200, OK_ENVELOPE),
    "route_rejected": ok_with_status(
        400,
        envelope(
            "invalid_request",
            "invalid_request",
            message="Only configured HTTP command routes are supported.",
        ),
    ),
    "invalid_request": ok_with_status(400, envelope("invalid_request", "invalid_request")),
    "authentication_error": ok_with_status(
        401, envelope("authentication_error", "authentication_error")
    ),
    "rate_limited": ok_with_status(429, envelope("rate_limited", "rate_limited")),
    "internal_error": ok_with_status(500, envelope("internal_error", "internal_error")),
    "connection_refused": break_service,
    "stalled": stall,
    "tls_failure": tls_failure,
    "redirect": redirect,
    "oversized": oversized,
    "reflected_in_body": reflect_in_body,
    "reflected_in_error_message": reflect_in_error_message,
    "reflected_escaped": reflect_escaped,
    "reflected_in_non_json": reflect_in_non_json,
    "missing_config_key": missing_key,
    "bad_token_file": bad_token_file,
}


@pytest.mark.parametrize("command", COMMAND_LINES)
@pytest.mark.parametrize("path", PATHS)
def test_token_is_absent_from_every_output_in_process(setup, service, path, command):
    PATHS[path](service, setup)
    argv, request = COMMAND_LINES[command]

    result = run_cli(setup.environ, argv, stdin=request)

    assert TOKEN not in result.stdout
    assert TOKEN not in result.stderr
    assert TOKEN not in json.dumps(result.envelope)


@pytest.mark.parametrize("command", COMMAND_LINES)
@pytest.mark.parametrize("path", PATHS)
def test_token_is_absent_from_every_output_of_the_real_process(setup, service, path, command):
    PATHS[path](service, setup)
    env = {**_minimal_environment(), **setup.environ}
    command_argv, request = COMMAND_LINES[command]
    argv = [sys.executable, "-m", "sec_rag_client", *command_argv]
    completed = subprocess.run(
        argv, input=request.encode(), capture_output=True, env=env, timeout=60, check=False
    )

    assert not any(TOKEN in argument for argument in argv)
    assert TOKEN.encode() not in completed.stdout
    assert TOKEN.encode() not in completed.stderr


def test_reflected_token_becomes_service_unavailable(setup, service):
    reflect_in_body(service, setup)

    result = run_cli(setup.environ)

    assert result.code == 7
    assert result.envelope["error_class"] == "service_unavailable"


def test_invalid_stdin_never_reads_the_token(setup, service):
    setup.token_file.unlink()

    result = run_cli(setup.environ, stdin="not json")

    assert result.code == 2
    assert TOKEN not in result.stdout + result.stderr


def test_the_token_is_not_taken_from_the_environment(setup, service):
    setup.environ["SEC_RAG_CLIENT_TOKEN"] = "from-environment"
    setup.environ["SEC_RAG_TOKEN"] = "from-environment"

    run_cli(setup.environ)

    assert service.requests[0].header("Authorization") == f"Bearer {TOKEN}"


def _minimal_environment() -> dict[str, str]:
    """An environment without ambient configuration: only what the interpreter needs to start."""
    env = {"PYTHONPATH": str(CLIENT_SOURCE), "PYTHONIOENCODING": "utf-8"}
    for name in ("SYSTEMROOT", "SystemRoot", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env
