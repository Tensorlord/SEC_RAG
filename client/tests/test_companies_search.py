"""`companies search` against a local HTTP service.

The older-service rule is an equality of two fixed strings and applies to this command only.
"""

from __future__ import annotations

import json

import pytest
from conftest import COMPANIES_ARGV, COMPANIES_REQUEST, envelope, run_cli

ROUTE = "/v2/companies/search"
# The service's fixed route-rejection text, copied from app/sec_rag/pipeline/http_transport.py
# (an unknown route is answered 400 invalid_request before the token is looked at).
ROUTE_REJECTION_TEXT = "Only configured HTTP command routes are supported."
# The four fixed `invalid_request` messages of the command, written from ON_DEMAND_CLI.md.
INVALID_REQUEST_MESSAGES = [
    'The request must be one JSON object with the single field "query", a string.',
    "The query is too long: at most 200 characters are allowed.",
    "The query contains a character that cannot be printed, such as a tab or a line break "
    "inside the text.",
    "The query has no letter or digit to search for.",
]
# The client's own answer for an older service, written from ON_DEMAND_CLI.md.
OLDER_SERVICE_ENVELOPE = {
    "version": 1,
    "status": "service_unavailable",
    "body": {
        "message": "The service does not answer companies search. Its operator may need to "
        "update it; sec-rag doctor checks the base_url path."
    },
    "error_class": "service_unavailable",
}
MATCH = {"cik": "0001234567", "name": "Acme Harbor Inc.", "tickers": ["ACMH"]}
OTHER_MATCH = {"cik": "0000000123", "name": "Harbor Acme Corp", "tickers": []}


def route_rejection(message: str = ROUTE_REJECTION_TEXT) -> dict:
    return envelope("invalid_request", "invalid_request", message=message)


def companies(setup):
    return run_cli(setup.environ, COMPANIES_ARGV, stdin=COMPANIES_REQUEST)


@pytest.mark.parametrize(
    "body",
    [
        {
            "matches": [MATCH, OTHER_MATCH],
            "total_matches": 2,
            "truncated": False,
            "catalog_fetched_at": "2026-11-23T10:00:00Z",
        },
        {
            "matches": [],
            "total_matches": 0,
            "truncated": False,
            "catalog_fetched_at": "2026-11-23T10:00:00Z",
        },
        {
            "matches": [MATCH],
            "total_matches": 4260,
            "truncated": True,
            "catalog_fetched_at": "2026-11-23T10:00:00Z",
        },
    ],
    ids=["several matches", "no match", "truncated"],
)
def test_an_ok_answer_is_printed_unchanged_with_exit_0(setup, service, body):
    document = envelope("ok", None, **body)
    service.reply_for_route(ROUTE, 200, document)

    result = companies(setup)

    assert result.code == 0
    assert result.stdout == json.dumps(document, ensure_ascii=False) + "\n"
    (request,) = service.requests
    assert (request.method, request.path) == ("POST", ROUTE)
    assert request.body == COMPANIES_REQUEST.encode("utf-8")


def test_the_services_503_envelope_is_printed_unchanged_with_exit_7(setup, service):
    document = envelope(
        "service_unavailable",
        "service_unavailable",
        message="The company directory is temporarily unavailable; retry in a few seconds.",
    )
    service.reply_for_route(ROUTE, 503, document)

    result = companies(setup)

    assert result.code == 7
    assert result.envelope == document


def test_an_older_service_answer_becomes_the_clients_envelope_with_exit_7(setup, service):
    service.reply_for_route(ROUTE, 400, route_rejection())

    result = companies(setup)

    assert result.code == 7
    assert result.envelope == OLDER_SERVICE_ENVELOPE
    assert result.stderr == ""
    assert len(service.requests) == 1


@pytest.mark.parametrize(
    "message",
    [
        ROUTE_REJECTION_TEXT[:-1],
        ROUTE_REJECTION_TEXT + " ",
        ROUTE_REJECTION_TEXT.lower(),
        ROUTE_REJECTION_TEXT.replace("HTTP", "HTTPS"),
    ],
    ids=["no full stop", "trailing space", "lower case", "one word changed"],
)
def test_another_text_for_the_same_command_stays_exit_2_with_the_services_envelope(
    setup, service, message
):
    document = route_rejection(message)
    service.reply_for_route(ROUTE, 400, document)

    result = companies(setup)

    assert result.code == 2
    assert result.envelope == document


@pytest.mark.parametrize("message", INVALID_REQUEST_MESSAGES)
def test_each_fixed_message_of_the_command_is_printed_unchanged_with_exit_2(
    setup, service, message
):
    assert message != ROUTE_REJECTION_TEXT
    document = route_rejection(message)
    service.reply_for_route(ROUTE, 400, document)

    result = companies(setup)

    assert result.code == 2
    assert result.envelope == document


@pytest.mark.parametrize(
    "argv",
    [
        ["filings", "search"],
        ["filings", "index"],
        ["catalog", "refresh"],
        ["jobs", "status"],
        ["evidence", "search"],
        ["facts", "search"],
    ],
)
def test_the_route_rejection_text_of_another_command_stays_exit_2_unchanged(
    setup, service, argv
):
    document = route_rejection()
    service.reply_json(400, document)

    result = run_cli(setup.environ, [*argv, "--output", "json", "--request-json", "-"])

    assert result.code == 2
    assert result.envelope == document


@pytest.mark.parametrize(
    ("status", "error_class"),
    [
        (401, "authentication_error"),
        (429, "rate_limited"),
        (500, "internal_error"),
        (500, "configuration_error"),
        (503, "service_unavailable"),
    ],
)
def test_the_route_rejection_text_under_another_error_class_is_not_rewritten(
    setup, service, status, error_class
):
    document = envelope(error_class, error_class, message=ROUTE_REJECTION_TEXT)
    service.reply_for_route(ROUTE, status, document)

    result = companies(setup)

    assert result.envelope == document


def test_the_route_rejection_text_in_a_successful_envelope_is_not_rewritten(setup, service):
    document = envelope("ok", None, message=ROUTE_REJECTION_TEXT)
    service.reply_for_route(ROUTE, 200, document)

    result = companies(setup)

    assert result.code == 0
    assert result.envelope == document


def test_an_older_service_answer_for_this_route_does_not_change_the_other_commands(
    setup, service
):
    # An older service lacks only this route; the other commands still work.
    service.reply_for_route(ROUTE, 400, route_rejection())

    other = run_cli(setup.environ)

    assert other.code == 0
