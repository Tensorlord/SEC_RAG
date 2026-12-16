"""`companies search` in the application, the HTTP route and the server CLI.

The directory is a fake, so these tests hold what the command adds on top of the directory:
the validation of the request with its four fixed messages (written here from the "Company
lookup" section of ON_DEMAND_CLI.md, not imported),
the dispatch that starts no operation, the `service_unavailable` error class and the three transports that must
answer one request alike.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from sec_rag.errors import CompanyDirectoryUnavailable, ConfigurationError
from sec_rag.pipeline.application import Application, RequestContext
from sec_rag.pipeline.http_transport import HttpConfig, HttpTransport
from sec_rag.pipeline.transports import cli_main, exit_code

COMMAND = "companies search"
ROUTE = "/v2/companies/search"
TOKEN = "companies-test-token"

# The four fixed messages of ON_DEMAND_CLI.md, "Company lookup", in the order of the causes.
MALFORMED = 'The request must be one JSON object with the single field "query", a string.'
TOO_LONG = "The query is too long: at most 200 characters are allowed."
UNPRINTABLE = "The query contains a character that cannot be printed, such as a tab or a line break inside the text."
NOTHING_TO_SEARCH = "The query has no letter or digit to search for."
UNAVAILABLE = "The company directory is temporarily unavailable; retry in a few seconds."
ROUTE_REJECTION = "Only configured HTTP command routes are supported."
GENERIC_MESSAGES = (
    "Request must be one JSON object with supported fields",
    "Required request fields are missing",
    "query must be a nonempty string",
)

BODY = {"matches": [{"cik": "0001234567", "name": "Acme Harbor Inc.", "tickers": ["ACMH"]}],
        "total_matches": 1, "truncated": False, "catalog_fetched_at": "2026-11-20T09:15:03Z"}


def invalid(message):
    return {"version": 1, "status": "invalid_request", "body": {"message": message},
            "error_class": "invalid_request"}


class FakeDirectory:
    """Answers a copy of ``body`` or raises ``error``; records every query it is asked."""

    def __init__(self, body=BODY, error=None):
        self.body, self.error, self.queries = body, error, []

    async def search(self, query):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return json.loads(json.dumps(self.body))

    async def listed_as(self, value):
        if self.error is not None:
            raise self.error
        return []  # lists no company


class ForbiddenStore:
    """The operation store of a command that keeps no state: any use is a failure."""

    def __init__(self):
        self.uses = []

    def __getattr__(self, name):
        self.uses.append(name)
        raise AssertionError(f"the operation store was used: {name}")


def make_application(directory=None, *, facts=None, store=None):
    return Application(
        catalog=None, catalog_search=None, catalog_refresher=None, pipeline=None, worker=None,
        jobs=None, retrieval=None, embedder=None, index=None, reranker=None,
        facts=facts, foreground_timeout_seconds=5, poll_interval_seconds=0.01,
        response_reserve_seconds=0.01, operation_store=store, selection_store=store,
        **({} if directory is None else {"company_directory": directory}))


def context():
    return RequestContext("test-caller", "test", time.time() + 5)


def execute(application, request):
    return asyncio.run(application.execute(COMMAND, request, context()))


def http_post(application, tmp_path, content, *, token=TOKEN, method="POST", path=ROUTE,
              read_per_minute=100, index_per_minute=100):
    """One request through the real HTTP transport; returns (status code, envelope)."""
    return asyncio.run(_http(application, tmp_path, [(method, path, content, token)],
                             read_per_minute, index_per_minute))[0]


async def _http(application, tmp_path, calls, read_per_minute, index_per_minute):
    registry = tmp_path / "callers.json"
    limits = {"read": {"per_minute": read_per_minute, "per_day": 1000},
              "filings_index": {"per_minute": index_per_minute, "per_day": 1000}}
    registry.write_text(json.dumps({"schema_version": 1, "callers": [{
        "token_sha256": hashlib.sha256(TOKEN.encode()).hexdigest(),
        "caller": "companies-caller", "limits": limits}]}), encoding="utf-8")
    config = HttpConfig(8080, 65536, 5, registry, {
        "read": {"per_minute": 10000, "per_day": 100000},
        "filings_index": {"per_minute": 10000, "per_day": 100000}})
    transport = HttpTransport(application, config, clock=lambda: 1_800_000_000)
    results = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=transport),
                                 base_url="http://pipeline.test") as client:
        for method, path, content, token in calls:
            headers = {} if token is None else {"Authorization": f"Bearer {token}"}
            response = await client.request(method, path, content=content, headers=headers)
            results.append((response.status_code, response.json()))
    return results


def cli(application_factory, request_text):
    out, err = io.StringIO(), io.StringIO()
    code = cli_main(["companies", "search", "--output", "json", "--request-json", "-"],
                    stdin=io.StringIO(request_text), stdout=out, stderr=err,
                    application_factory=application_factory)
    assert err.getvalue() == ""
    return code, json.loads(out.getvalue())


# --- the validation matrix: one valid request, one change per row ----------------------------------

VALID = {"query": "acme harbor"}
TRIMMED = "\t\n\u00a0"

CAUSE_ROWS = [
    # (a) the request is not an object with the single field "query", a string
    pytest.param({**VALID, "other": 1}, MALFORMED, id="a-unknown-field"),
    pytest.param({**VALID, "operation_id": "op"}, MALFORMED, id="a-operation-id"),
    pytest.param({}, MALFORMED, id="a-query-missing"),
    pytest.param({"company": "AAPL"}, MALFORMED, id="a-other-field-instead"),
    pytest.param({"query": 7}, MALFORMED, id="a-number"),
    pytest.param({"query": None}, MALFORMED, id="a-null"),
    pytest.param({"query": ["acme"]}, MALFORMED, id="a-list"),
    pytest.param({"query": True}, MALFORMED, id="a-boolean"),
    pytest.param(["acme"], MALFORMED, id="a-request-is-a-list"),
    pytest.param(None, MALFORMED, id="a-request-is-null"),
    pytest.param("acme", MALFORMED, id="a-request-is-a-string"),
    # (b) more than 200 characters as sent, before trimming
    pytest.param({"query": "a" * 201}, TOO_LONG, id="b-201-characters"),
    pytest.param({"query": "a" * 200 + " "}, TOO_LONG, id="b-200-and-a-trailing-blank"),
    pytest.param({"query": "\u00a0" + "a" * 200}, TOO_LONG, id="b-a-leading-no-break-space-counts"),
    # (c) a character that is not printable inside the text, after trimming
    pytest.param({"query": "acme\tharbor"}, UNPRINTABLE, id="c-tab"),
    pytest.param({"query": "acme\nharbor"}, UNPRINTABLE, id="c-line-break"),
    pytest.param({"query": "acme\u00a0harbor"}, UNPRINTABLE, id="c-no-break-space"),
    pytest.param({"query": "acme\x07harbor"}, UNPRINTABLE, id="c-control-character"),
    pytest.param({"query": "\x07"}, UNPRINTABLE, id="c-only-a-control-character"),
    # (d) no letter or digit left after trimming and normalization
    pytest.param({"query": ""}, NOTHING_TO_SEARCH, id="d-empty"),
    pytest.param({"query": "   "}, NOTHING_TO_SEARCH, id="d-blanks"),
    pytest.param({"query": TRIMMED}, NOTHING_TO_SEARCH, id="d-only-whitespace-characters"),
    pytest.param({"query": "&&&"}, NOTHING_TO_SEARCH, id="d-ampersands"),
    pytest.param({"query": "-"}, NOTHING_TO_SEARCH, id="d-hyphen"),
    pytest.param({"query": "\U0001F680"}, NOTHING_TO_SEARCH, id="d-emoji-alone"),
    # two causes: the first of the order decides
    pytest.param({"query": "a" * 201, "other": 1}, MALFORMED, id="a-before-b"),
    pytest.param({"query": "a" * 100 + "\t" + "a" * 100}, TOO_LONG, id="b-before-c"),
    pytest.param({"query": "\t&&&\t&&&"}, UNPRINTABLE, id="c-before-d"),
    pytest.param({"query": 5, "other": 1}, MALFORMED, id="a-twice"),
]

PASSING_ROWS = [
    pytest.param({"query": "a" * 200}, id="200-characters"),
    pytest.param({"query": TRIMMED + "acme harbor"}, id="leading-whitespace-trimmed"),
    pytest.param({"query": "acme harbor" + TRIMMED}, id="trailing-whitespace-trimmed"),
    pytest.param({"query": TRIMMED + "acme harbor" + TRIMMED}, id="both-ends-trimmed"),
    pytest.param({"query": "AT&T"}, id="punctuation-inside"),
    pytest.param({"query": "1234567"}, id="digits-only"),
    pytest.param({"query": "acme \U0001F680 harbor"}, id="emoji-between-words"),
]


@pytest.mark.parametrize(("request_body", "message"), CAUSE_ROWS)
def test_each_cause_gets_exactly_its_fixed_message_through_the_application(request_body, message):
    directory = FakeDirectory()
    response = execute(make_application(directory), request_body)

    assert response == invalid(message)
    assert directory.queries == []


@pytest.mark.parametrize(("request_body", "message"), CAUSE_ROWS)
def test_each_cause_gets_the_same_answer_through_http_with_status_400(request_body, message, tmp_path):
    directory = FakeDirectory()

    status, response = http_post(make_application(directory), tmp_path,
                                 json.dumps(request_body).encode("utf-8"))

    assert (status, response) == (400, invalid(message))
    assert directory.queries == []


@pytest.mark.parametrize(("request_body", "message"), CAUSE_ROWS)
def test_each_cause_gets_the_same_answer_through_the_server_cli_before_the_configuration_is_read(
        request_body, message, monkeypatch, tmp_path):
    # No application factory: the application would be composed from this unreadable configuration
    # (exit 3), so exit 2 with the message shows that validation ran first.
    monkeypatch.setenv("SEC_RAG_CONFIG", str(tmp_path / "missing-configuration.json"))
    out = io.StringIO()

    code = cli_main(["companies", "search", "--output", "json", "--request-json", "-"],
                    stdin=io.StringIO(json.dumps(request_body)), stdout=out, stderr=io.StringIO())

    assert code == 2
    assert json.loads(out.getvalue()) == invalid(message)


def test_a_valid_query_with_an_unreadable_configuration_is_exit_3_so_the_row_above_proves_the_order(
        monkeypatch, tmp_path):
    monkeypatch.setenv("SEC_RAG_CONFIG", str(tmp_path / "missing-configuration.json"))
    out = io.StringIO()

    code = cli_main(["companies", "search", "--output", "json", "--request-json", "-"],
                    stdin=io.StringIO(json.dumps(VALID)), stdout=out, stderr=io.StringIO())

    assert code == 3
    assert json.loads(out.getvalue())["error_class"] == "configuration_error"


def test_the_cli_refuses_a_request_that_is_not_json_as_before_and_reads_no_configuration(
        monkeypatch, tmp_path):
    monkeypatch.setenv("SEC_RAG_CONFIG", str(tmp_path / "missing-configuration.json"))
    out = io.StringIO()

    code = cli_main(["companies", "search", "--output", "json", "--request-json", "-"],
                    stdin=io.StringIO("not json"), stdout=out, stderr=io.StringIO())

    assert code == 2
    assert json.loads(out.getvalue())["error_class"] == "invalid_request"


def test_the_four_messages_differ_from_each_other_and_from_every_other_rejection_text():
    messages = [MALFORMED, TOO_LONG, UNPRINTABLE, NOTHING_TO_SEARCH]

    assert len(set(messages)) == 4
    assert ROUTE_REJECTION not in messages
    assert not set(GENERIC_MESSAGES) & set(messages)


@pytest.mark.parametrize("request_body", [
    pytest.param({"query": "zqxmarker\tzqx"}, id="c"),
    pytest.param({"query": "zqxmarker" + "a" * 200}, id="b"),
    pytest.param({"query": "zqxmarker", "zqxmarker": "zqxmarker"}, id="a-field-name-and-value"),
    pytest.param({"zqxmarker": "zqxmarker"}, id="a-only-an-unknown-field"),
    pytest.param({"query": ["zqxmarker"]}, id="a-list"),
])
def test_no_answer_to_an_invalid_request_repeats_any_part_of_it(request_body, tmp_path, caplog):
    application = make_application(FakeDirectory())

    with caplog.at_level("DEBUG"):
        in_process = execute(application, request_body)
        status, over_http = http_post(application, tmp_path, json.dumps(request_body).encode())
        code, over_cli = cli(lambda: application, json.dumps(request_body))

    assert status == 400 and code == 2
    assert in_process == over_http == over_cli
    assert "zqxmarker" not in json.dumps(in_process)
    assert "zqxmarker" not in caplog.text


@pytest.mark.parametrize("request_body", PASSING_ROWS)
def test_a_request_that_passes_the_rules_reaches_the_directory_with_the_query_as_sent(request_body):
    directory = FakeDirectory()

    response = execute(make_application(directory), request_body)

    assert response["status"] == "ok"
    assert directory.queries == [request_body["query"]]


# --- the answer: passes through, no lifecycle, no state ----------------------------------------------

EXPECTED_OK = {"version": 1, "status": "ok", "body": BODY, "error_class": None}


def test_the_directory_body_passes_through_unchanged_as_status_ok_without_a_deadline():
    response = execute(make_application(FakeDirectory()), VALID)

    assert response == EXPECTED_OK
    assert "deadline" not in response["body"] and "operation_id" not in response["body"]


def test_the_directory_body_passes_through_unchanged_whatever_it_holds():
    body = {"matches": [], "total_matches": 4, "truncated": True,
            "catalog_fetched_at": "2026-01-02T03:04:05Z"}

    response = execute(make_application(FakeDirectory(body)), VALID)

    assert response == {"version": 1, "status": "ok", "body": body, "error_class": None}


def test_the_command_starts_no_operation_and_uses_no_operation_store():
    store = ForbiddenStore()
    application = make_application(FakeDirectory(), store=store)

    response = execute(application, VALID)

    assert response == EXPECTED_OK
    assert store.uses == []


def test_the_same_request_gives_the_same_envelope_through_all_three_transports(tmp_path):
    application = make_application(FakeDirectory(), store=ForbiddenStore())

    in_process = execute(application, VALID)
    status, over_http = http_post(application, tmp_path, json.dumps(VALID).encode())
    code, over_cli = cli(lambda: application, json.dumps(VALID))

    assert in_process == over_http == over_cli == EXPECTED_OK
    assert (status, code) == (200, 0)


# --- the service_unavailable error class -----------------------------------------------------------------------------

UNAVAILABLE_ENVELOPE = {"version": 1, "status": "service_unavailable",
                        "body": {"message": UNAVAILABLE}, "error_class": "service_unavailable"}


def test_a_directory_without_a_catalog_is_service_unavailable_on_every_transport(tmp_path):
    application = make_application(FakeDirectory(error=CompanyDirectoryUnavailable()))

    in_process = execute(application, VALID)
    status, over_http = http_post(application, tmp_path, json.dumps(VALID).encode())
    code, over_cli = cli(lambda: application, json.dumps(VALID))

    assert in_process == over_http == over_cli == UNAVAILABLE_ENVELOPE
    assert (status, code) == (503, 7)
    assert exit_code(UNAVAILABLE_ENVELOPE) == 7


def test_facts_search_of_a_name_without_a_directory_catalog_answers_503_over_http(tmp_path):
    application = make_application(FakeDirectory(error=CompanyDirectoryUnavailable()))
    request = {"company": "GE", "period": "FY2025", "concept": "Revenues"}  # "GE" is no CIK

    status, response = http_post(application, tmp_path, json.dumps(request).encode("utf-8"),
                                 path="/v2/facts/search")

    assert (status, response) == (503, UNAVAILABLE_ENVELOPE)


def test_the_unavailable_answer_does_not_repeat_the_query(tmp_path):
    application = make_application(FakeDirectory(error=CompanyDirectoryUnavailable("zqxmarker")))

    response = execute(application, {"query": "zqxmarker"})

    assert "zqxmarker" not in json.dumps(response)


def test_a_command_that_reads_no_directory_cannot_answer_service_unavailable():
    class RaisingCatalogSearch:
        async def search(self, company, period, form):
            raise CompanyDirectoryUnavailable

    application = make_application(FakeDirectory())
    application.catalog_search = RaisingCatalogSearch()

    response = asyncio.run(application.execute(
        "filings search", {"company": "X", "period": "FY2025"}, context()))

    assert response["error_class"] == "internal_error"
    assert response["status"] == "internal_error"


def test_an_application_built_without_a_directory_answers_configuration_error(tmp_path):
    application = make_application()
    expected = {"version": 1, "status": "configuration_error",
                "body": {"message": "Application configuration is unavailable or invalid."},
                "error_class": "configuration_error"}

    in_process = execute(application, VALID)
    status, over_http = http_post(application, tmp_path, json.dumps(VALID).encode())
    code, over_cli = cli(lambda: application, json.dumps(VALID))

    assert in_process == over_http == over_cli == expected
    assert (status, code) == (500, 3)


def test_a_directory_that_fails_otherwise_is_an_internal_error_without_the_query(tmp_path):
    application = make_application(FakeDirectory(error=RuntimeError("zqxmarker X:/private")))

    response = execute(application, {"query": "zqxmarker"})

    assert response["error_class"] == "internal_error"
    assert "zqxmarker" not in json.dumps(response) and "private" not in json.dumps(response)


def test_a_configuration_error_of_the_directory_is_a_configuration_error():
    application = make_application(FakeDirectory(error=ConfigurationError("secret")))

    response = execute(application, VALID)

    assert response["error_class"] == "configuration_error"
    assert "secret" not in json.dumps(response)


# --- the route ---------------------------------------------------------------------------------------

def test_get_on_the_route_is_rejected_like_any_other_route(tmp_path):
    directory = FakeDirectory()

    status, response = http_post(make_application(directory), tmp_path, b"", method="GET")

    assert (status, response) == (400, invalid(ROUTE_REJECTION))
    assert directory.queries == []


@pytest.mark.parametrize("token", [None, "wrong-token"], ids=["missing", "wrong"])
def test_a_missing_or_wrong_token_is_authentication_error_and_the_directory_stays_unused(
        token, tmp_path):
    directory = FakeDirectory()

    status, response = http_post(make_application(directory), tmp_path,
                                 json.dumps(VALID).encode(), token=token)

    assert status == 401
    assert response["error_class"] == "authentication_error"
    assert directory.queries == []


def test_an_undecodable_body_is_the_route_wide_rejection_and_not_one_of_the_four(tmp_path):
    status, response = http_post(make_application(FakeDirectory()), tmp_path, b"{not json")

    assert (status, response["error_class"]) == (400, "invalid_request")
    assert response["body"]["message"] not in (MALFORMED, TOO_LONG, UNPRINTABLE, NOTHING_TO_SEARCH)


def test_one_companies_search_consumes_one_read_unit_and_no_filings_index_unit(tmp_path):
    class Echo:
        async def execute(self, command, request, context):
            return {"version": 1, "status": "ok", "body": {}, "error_class": None}

    body = json.dumps(VALID).encode()
    calls = [("POST", ROUTE, body, TOKEN),                      # the only read unit
             ("POST", "/v2/filings/index", body, TOKEN),        # the only filings_index unit
             ("POST", ROUTE, body, TOKEN)]                      # read exhausted

    results = asyncio.run(_http(Echo(), tmp_path, calls, read_per_minute=1, index_per_minute=1))

    assert [status for status, _ in results] == [200, 200, 429]
    assert results[2][1]["error_class"] == "rate_limited"


def test_a_request_the_validation_refuses_still_consumes_its_read_unit(tmp_path):
    # Limits are taken before the body is decoded, as for every route.
    calls = [("POST", ROUTE, b'{"query": ""}', TOKEN), ("POST", ROUTE, json.dumps(VALID).encode(), TOKEN)]

    results = asyncio.run(_http(make_application(FakeDirectory()), tmp_path, calls,
                                read_per_minute=1, index_per_minute=1))

    assert [status for status, _ in results] == [400, 429]


# --- the other six commands are unaffected ----------------------------------------------------------

def test_the_server_cli_accepts_the_group_and_the_six_other_groups_parse(monkeypatch):
    for argv in (["filings", "search"], ["catalog", "refresh"], ["filings", "index"],
                 ["jobs", "status"], ["evidence", "search"], ["facts", "search"],
                 ["companies", "search"]):
        out = io.StringIO()
        code = cli_main([*argv, "--output", "json", "--request-json", "-"],
                        stdin=io.StringIO("[]"), stdout=out, stderr=io.StringIO(),
                        application_factory=lambda: SimpleNamespace())
        assert code == 2, argv
        assert json.loads(out.getvalue())["error_class"] == "invalid_request"


def test_a_directory_keyword_does_not_change_the_other_commands():
    class Facts:
        def search(self, request, timeout):
            return {"status": "ok", "facts": []}

    with_directory = make_application(FakeDirectory(), facts=Facts())
    without = make_application(facts=Facts())
    request = {"company": "320193", "period": "FY2025", "concept": "Revenues"}

    answers = [asyncio.run(app.execute("facts search", dict(request), context()))
               for app in (with_directory, without)]

    assert answers[0] == answers[1] == {
        "version": 1, "status": "ok", "body": {"facts": []}, "error_class": None}
