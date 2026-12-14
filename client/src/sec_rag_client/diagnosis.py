"""`sec-rag doctor`: one JSON object saying what works, from one real service request.

The object holds booleans, `null` for a check that was not made because an earlier one failed,
the fixed transport and client version, and a fixed-text `problem`. It never carries a host,
a path, a token or text taken from the service.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import IO, Any

from sec_rag_client import __version__
from sec_rag_client.envelope import EXIT_CODES

DOCTOR_VERSION = 1
TRANSPORT = "remote"
# The one request: a route that reads nothing, with a body no route accepts. A valid token is
# answered invalid_request with the service's validation message for the missing fields, a bad
# one authentication_error. The service checks the route before the token, so an
# invalid_request about the route says nothing about the token. Both messages are fixed texts
# of the service (app/sec_rag/pipeline/application.py and http_transport.py), compared exactly.
PROBE_COMMAND = ("jobs", "status")
PROBE_BODY = b"{}"
VALIDATION_MESSAGE = "Required request fields are missing"
ROUTE_REJECTION_MESSAGE = "Only configured HTTP command routes are supported."

SERVICE_UNAVAILABLE = "The service is unavailable."
WRONG_BASE_URL_PATH = "The service does not serve its command routes at the configured base_url."
UNEXPECTED_CHECK_ANSWER = "The service answered the check unexpectedly."
FAILED_UNEXPECTEDLY = "The client failed unexpectedly."


def add_doctor_parser(groups: Any) -> None:
    groups.add_parser(
        "doctor",
        help="check the configuration, the token file and the service",
        description=(
            "Print one JSON object: whether the configuration loads, the token file is\n"
            "readable, the service is reachable (over TLS unless it is a loopback host) and\n"
            "the token is accepted, with the transport and the client version. A check that\n"
            "was not made because an earlier one failed is null.\n"
            "The token is checked with one real request to the service; it costs one read of\n"
            "the caller's limit.\n"
            "Exit code 0 when every check passes; otherwise the code of the failure\n"
            "(3 configuration, token file or a wrong base_url path, 5 token rejected, 6 rate\n"
            "limited, 7 service unreachable, 4 anything else)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def diagnose(environ: Mapping[str, str]) -> tuple[dict[str, Any], int]:
    """The doctor object and the exit code; makes at most one service request."""
    report: dict[str, Any] = {
        "version": DOCTOR_VERSION,
        "transport": TRANSPORT,
        "client_version": __version__,
        "configuration_loads": False,
        "token_file_readable": None,
        "service_reachable": None,
        "token_accepted": None,
        "problem": None,
    }
    try:
        return _diagnose(environ, report)
    except Exception:
        report["problem"] = FAILED_UNEXPECTEDLY
        return report, EXIT_CODES["internal_error"]


def _diagnose(environ: Mapping[str, str], report: dict[str, Any]) -> tuple[dict[str, Any], int]:
    # Deferred: the HTTP stack and the configuration loader are only needed once `doctor` runs.
    from sec_rag_client.config import ConfigurationError, load_config, read_token
    from sec_rag_client.transport import (
        TIMED_OUT,
        TLS_FAILED,
        UNEXPECTED_ANSWER,
        UNREACHABLE,
        send,
    )

    client_made_messages = (UNREACHABLE, TLS_FAILED, TIMED_OUT, UNEXPECTED_ANSWER)
    try:
        config = load_config(environ)
    except ConfigurationError as error:
        report["problem"] = str(error)
        return report, EXIT_CODES["configuration_error"]
    report["configuration_loads"] = True

    try:
        token = read_token(config.token_file)
    except ConfigurationError as error:
        report["token_file_readable"] = False
        report["problem"] = str(error)
        return report, EXIT_CODES["configuration_error"]
    report["token_file_readable"] = True

    answer = send(config, token, *PROBE_COMMAND, PROBE_BODY)
    error_class = answer.get("error_class")
    if error_class == "service_unavailable":
        # Usually the client's own envelope with a fixed message; a message of any other
        # origin (a service that answers this class itself) is never repeated.
        message = answer["body"].get("message")
        report["service_reachable"] = False
        report["problem"] = message if message in client_made_messages else SERVICE_UNAVAILABLE
        return report, EXIT_CODES["service_unavailable"]
    report["service_reachable"] = True
    if error_class == "authentication_error":
        report["token_accepted"] = False
        report["problem"] = "The service rejected the token."
        return report, EXIT_CODES["authentication_error"]
    if error_class == "rate_limited":
        # The service checks the token before the limit, so the token was accepted.
        report["token_accepted"] = True
        report["problem"] = "The caller's request limit is reached."
        return report, EXIT_CODES["rate_limited"]
    if error_class == "invalid_request":
        message = answer["body"].get("message")
        if message == VALIDATION_MESSAGE:
            report["token_accepted"] = True
            return report, 0
        if message == ROUTE_REJECTION_MESSAGE:
            # Answered before the token was looked at: the token is neither accepted nor rejected.
            report["problem"] = WRONG_BASE_URL_PATH
            return report, EXIT_CODES["configuration_error"]
    report["problem"] = UNEXPECTED_CHECK_ANSWER
    return report, EXIT_CODES["internal_error"]


def print_diagnosis(stdout: IO[str], environ: Mapping[str, str]) -> int:
    report, code = diagnose(environ)
    stdout.write(json.dumps(report, allow_nan=False) + "\n")
    return code
