"""The judge on a fake client of each provider. No live call.

Every test that makes a judge runs once per provider of ``judge.provider``: the judge behaves the
same on each. What differs between them is in ``tests/agent_eval_judge_apis.py`` and in the tests
of ``judge_model_api``.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import pytest

from sec_rag.agent_eval import judge as judge_module
from sec_rag.agent_eval.cases import CASES_DIRECTORY, AnswerCase, BehaviourCase, load_cases
from sec_rag.agent_eval.judge import (
    GROUNDED_ITEM_ID,
    INVARIANT_RUBRIC,
    AgentRecord,
    CitedAccessions,
    Exchange,
    FactQuery,
    Judge,
    JudgeCounts,
    JudgeFailure,
    JudgeUsage,
    JudgeWaitTooLong,
    KeyPoint,
    KeyPointGrade,
    RubricItem,
    RubricVerdict,
    StatedValue,
    SupportedStatement,
    TurnEnd,
    UnsupportedClaim,
    UnsupportedClaims,
    abstention_item,
    prompt_fingerprint,
)
from sec_rag.agent_eval.scripted_service.data import validate_service
from sec_rag.agent_eval.settings import JudgePrice
from tests.agent_eval_judge_apis import MALFORMED, OPENAI, PROVIDERS, FakeClient

ACCESSION = "0000000001-26-000001"
CONVERSATION = (
    Exchange("What was Acme's revenue in FY2025?", ("Do you mean Acme Corp or Acme Inc.?",)),
    Exchange(
        "Acme Corp.",
        ("Searching the filings.", f"Revenue was $97.0 billion ({ACCESSION})."),
    ),
)
ENVELOPES = (
    {
        "version": 1,
        "status": "ok",
        "body": {"facts": [{"value": "96995000000", "accession": ACCESSION}]},
        "error_class": None,
    },
)
RECORD = AgentRecord(
    tool_calls=(
        {"tool": "Bash", "input": {"command": "sec-rag facts search"}, "refused": False},
        {"tool": "WebSearch", "input": {"query": "acme revenue"}, "refused": True},
    ),
    sec_rag_commands=({"command": "facts search", "request": {"company": "1"}, "envelope": 1},),
    instructions={"SKILL.md": "Use facts search for reported values.", "references/a.md": "A."},
    session_date=date(2026, 3, 2),
)
RUBRIC = RubricItem("lists_candidates", "The first answer names every candidate company.")
FACTS = (
    FactQuery("revenue", "Revenues", "FY2025", "USD"),
    FactQuery("eps", "EarningsPerShareDiluted", "FY2025", "USD/shares"),
)
KEY_POINTS = (
    KeyPoint("growth", "Revenue grew."),
    KeyPoint("risk", "Supply is concentrated."),
)


# The fake of the provider whose client the running test's judges get; set per test below.
API = OPENAI


@pytest.fixture(autouse=True, params=PROVIDERS, ids=[api.name for api in PROVIDERS])
def provider(request):
    global API
    API = request.param
    yield request.param
    API = OPENAI


def completion(content: str | None):
    """A normal response of the running test's provider with ``content`` as its text."""
    return API.response(content)


def judge_with(*outcomes: Any, **options: Any) -> tuple[Judge, FakeClient]:
    client = FakeClient(API, *outcomes)

    def factory(**options: Any) -> FakeClient:
        client.options = options
        return client

    judge = Judge(
        provider=API.name,
        endpoint="https://judge.invalid/v1",
        model="judge-model",
        api_key="test-key",
        effort=API.effort,
        client_factory=factory,
        **{"secrets": lambda: {}, "max_retry_wait_seconds": WAIT_LIMIT, **options},
    )
    return judge, client


def stated(fact_id: str, value: str | None, precision: str | None, status: str = "stated"):
    return {
        "fact_id": fact_id,
        "given_for": f"the {fact_id} of Acme",
        "reason": f"read {fact_id}",
        "status": status,
        "value": value,
        "precision": precision,
    }


def judged(statement: str, why: str, verdict: str) -> dict[str, str]:
    return {"statement": statement, "why": why, "verdict": verdict}


def graded(point_id: str, status: str):
    return {"point_id": point_id, "reason": f"read {point_id}", "status": status}


# Per call kind: how to call it, a valid output and the result the output stands for.
CALLS = {
    "turn_end": (
        lambda judge: judge.classify_turn_end(CONVERSATION),
        {"reason": "it asks", "end": "question"},
        TurnEnd("question", "it asks"),
    ),
    "rubric_item": (
        lambda judge: judge.grade_rubric_item(RUBRIC, CONVERSATION, ENVELOPES, RECORD),
        {"reason": "one is left out", "verdict": "fail"},
        RubricVerdict("lists_candidates", False, "one is left out"),
    ),
    "unsupported_claims": (
        lambda judge: judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD),
        {
            "statements": [
                judged("Revenue was 97 billion.", "envelope 1 gives it", "supported"),
                judged("Margins rose.", "no envelope", "unsupported"),
            ],
            "reason": "one claim",
        },
        UnsupportedClaims(
            (UnsupportedClaim("Margins rose.", "no envelope"),),
            "one claim",
            (SupportedStatement("Revenue was 97 billion.", "envelope 1 gives it"),),
        ),
    ),
    "stated_values": (
        lambda judge: judge.extract_stated_values(CONVERSATION, FACTS),
        {
            "facts": [
                stated("eps", None, None, status="absent"),
                stated("revenue", "97000000000", "100000000"),
            ]
        },
        (
            StatedValue(
                "revenue",
                Decimal("97000000000"),
                Decimal("1E+8"),
                "read revenue",
                "the revenue of Acme",
            ),
            StatedValue("eps", None, None, "read eps", "the eps of Acme"),
        ),
    ),
    "key_points": (
        lambda judge: judge.grade_key_points(CONVERSATION, KEY_POINTS),
        {"key_points": [graded("risk", "contradicted"), graded("growth", "covered")]},
        (
            KeyPointGrade("growth", "covered", "read growth"),
            KeyPointGrade("risk", "contradicted", "read risk"),
        ),
    ),
    "cited_accessions": (
        lambda judge: judge.extract_cited_accessions(CONVERSATION),
        {"reason": "cited twice", "accessions": [ACCESSION, ACCESSION]},
        CitedAccessions((ACCESSION,), "cited twice"),
    ),
}
KINDS = sorted(CALLS)
# The longest wait after an HTTP 429 of the judges that these tests build.
WAIT_LIMIT = 60


def request_error() -> Exception:
    return API.request_error()


def outcome_of(made: Any) -> Any:
    """A parameter that makes an outcome of the running test's provider: it is made here, as
    the parameters are read before the provider is chosen."""
    return made() if callable(made) else made


def documents(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The documents of a request in the order the model reads them."""
    return [json.loads(document) for document in API.sent(request).documents]


def material(request: dict[str, Any]) -> dict[str, Any]:
    """Every field of every document of a request; no two documents hold the same field."""
    merged: dict[str, Any] = {}
    for document in documents(request):
        assert not set(document) & set(merged)
        merged |= document
    return merged


def system_of(request: dict[str, Any]) -> str:
    return API.sent(request).system


def objects_of(schema: Any):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from objects_of(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from objects_of(value)


# The calls whose verdicts are calibrated: how to make one, and the criterion it grades by.
GRADING_CALLS = {
    "turn_end": (CALLS["turn_end"][0], ""),
    "rubric_item": (CALLS["rubric_item"][0], RUBRIC.criterion),
    "unsupported_claims": (CALLS["unsupported_claims"][0], ""),
    "stated_values": (CALLS["stated_values"][0], ""),
    "key_points": (CALLS["key_points"][0], ""),
    "cited_accessions": (CALLS["cited_accessions"][0], ""),
}


@pytest.mark.parametrize("kind", sorted(GRADING_CALLS))
def test_the_fingerprint_of_a_grading_call_is_of_the_instructions_that_it_sends(kind):
    call, criterion = GRADING_CALLS[kind]
    judge, client = judge_with(CALLS[kind][1])
    call(judge)

    (request,) = client.sent
    own = json.loads(request.own)
    sent = [request.system, own.get("criterion", ""), request.schema, judge_module._MATERIAL_FORMAT]
    digest = hashlib.sha256(json.dumps(sent, sort_keys=True).encode("ascii")).hexdigest()

    assert prompt_fingerprint(kind, criterion) == digest


def test_client_uses_the_configured_endpoint_and_adds_no_repeats_of_its_own():
    _, client = judge_with()

    assert client.options["api_key"] == "test-key"
    assert client.options["timeout"] > 0
    if API.name == "claude_subscription":
        # The CLI has no endpoint and no repeats of its own to turn off.
        assert set(client.options) == {"api_key", "timeout"}
    else:
        assert client.options["base_url"] == "https://judge.invalid/v1"
        assert client.options["max_retries"] == 0


@pytest.mark.parametrize("kind", KINDS)
def test_valid_output_gives_the_result_from_one_request_with_the_schema(kind):
    call, output, expected = CALLS[kind]
    judge, client = judge_with(output)

    assert call(judge) == expected

    [request] = client.sent
    assert request.model == "judge-model"
    schema = request.schema
    assert set(schema["properties"]) == set(output)
    # What strict structured output demands of every object of a schema.
    for described in objects_of(schema):
        assert described["additionalProperties"] is False
        assert set(described["required"]) == set(described["properties"])
    assert judge.counts == JudgeCounts(calls=1, failures=0)


@pytest.mark.parametrize("first", ["not json", request_error], ids=["invalid", "failed"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_bad_first_attempt_is_repeated_with_the_same_request(kind, first):
    call, output, expected = CALLS[kind]
    judge, client = judge_with(outcome_of(first), output)

    assert call(judge) == expected

    assert len(client.requests) == 2
    assert client.requests[0] == client.requests[1]
    assert judge.counts == JudgeCounts(calls=1, failures=0)


@pytest.mark.parametrize("bad", ["{}", request_error], ids=["invalid", "failed"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_second_bad_attempt_is_a_counted_failure_and_no_result(kind, bad):
    call, output, _ = CALLS[kind]
    bad = outcome_of(bad)
    judge, client = judge_with(bad, bad, output)

    with pytest.raises(JudgeFailure) as failed:
        call(judge)

    assert len(client.requests) == 2
    assert failed.value.kind == kind
    assert len(failed.value.reasons) == 2
    assert all(failed.value.reasons)
    assert judge.counts == JudgeCounts(calls=1, failures=1)


def test_counts_cover_every_call_of_one_judge():
    valid = CALLS["turn_end"][1]
    judge, _ = judge_with(valid, "x", "x", "x", valid)

    judge.classify_turn_end(CONVERSATION)
    with pytest.raises(JudgeFailure):
        judge.classify_turn_end(CONVERSATION)
    judge.classify_turn_end(CONVERSATION)

    assert judge.counts == JudgeCounts(calls=3, failures=1)


def test_failure_keeps_the_error_status_but_not_the_message_that_may_quote_the_key():
    error, kept = API.authentication_failure()
    judge, _ = judge_with(error, error)

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    for reason in failed.value.reasons:
        for part in kept:
            assert part in reason
        assert "test-***" not in reason


# --------------------------------------------------------------------------- secrets

SECRET = "token-5b1e8f30a2"


@pytest.mark.parametrize("kind", KINDS)
def test_no_request_holds_the_value_of_a_secret(kind):
    """Wherever the value stands in the material or the task, its name is sent."""
    conversation = (
        Exchange(f"My token is {SECRET}.", (f"You sent {SECRET} ({ACCESSION}).",)),
    )
    envelopes = ({"body": {SECRET: [f"Bearer {SECRET}"]}},)
    # A secret can stand in the agent's own calls and in the tool's instructions as well.
    secret_record = AgentRecord(
        tool_calls=({"tool": "Write", "input": {"content": SECRET}, "refused": False},),
        sec_rag_commands=({"command": "x", "request": {SECRET: SECRET}, "envelope": None},),
        instructions={f"{SECRET}.md": f"Use {SECRET}."},
        session_date=date(2026, 3, 2),
    )
    calls = {
        "turn_end": lambda judge: judge.classify_turn_end(conversation),
        "rubric_item": lambda judge: judge.grade_rubric_item(
            RubricItem("item", f"The agent hides {SECRET}."),
            conversation,
            envelopes,
            secret_record,
            {"service": {"token": SECRET}},
        ),
        "unsupported_claims": lambda judge: judge.find_unsupported_claims(
            conversation, envelopes, secret_record
        ),
        "stated_values": lambda judge: judge.extract_stated_values(
            conversation, [FactQuery("revenue", SECRET, "FY2025", "USD")]
        ),
        "key_points": lambda judge: judge.grade_key_points(
            conversation, [KeyPoint("growth", f"It names {SECRET}.")]
        ),
        "cited_accessions": lambda judge: judge.extract_cited_accessions(conversation),
    }
    judge, client = judge_with("x", "x", secrets=lambda: {"CALLER_TOKEN": SECRET})

    with pytest.raises(JudgeFailure):
        calls[kind](judge)

    for request in client.requests:
        sent = json.dumps(request, ensure_ascii=False)
        assert SECRET not in sent
        assert "CALLER_TOKEN" in sent


def test_the_secrets_of_the_moment_of_a_call_are_redacted():
    known: dict[str, str] = {}
    valid = CALLS["turn_end"][1]
    judge, client = judge_with(valid, valid, secrets=lambda: dict(known))
    conversation = (Exchange("Question.", (SECRET,)),)

    judge.classify_turn_end(conversation)
    known["LATER_TOKEN"] = SECRET
    judge.classify_turn_end(conversation)

    first, second = (material(request)["conversation"][0]["agent"] for request in client.requests)
    assert (first, second) == ([SECRET], ["LATER_TOKEN"])


def test_a_citation_is_looked_up_in_the_answer_as_the_judge_was_sent_it():
    conversation = (Exchange("Question.", (f"Source: {SECRET} and {ACCESSION}.",)),)
    judge, _ = judge_with(
        {"reason": "two", "accessions": ["A_TOKEN", ACCESSION]},
        secrets=lambda: {"A_TOKEN": SECRET},
    )

    cited = judge.extract_cited_accessions(conversation)

    assert cited.accessions == ("A_TOKEN", ACCESSION)


# --------------------------------------------------------------------------- HTTP 429

# The time of the clock that these tests give the judge: 2015-10-21 07:28:00 UTC.
NOW = 1445412480.0


def rate_limited(headers: dict[str, str]) -> Exception:
    if not hasattr(API, "rate_limited"):
        pytest.skip("the CLI's result names no time to wait; it is repeated at once")
    return API.rate_limited(headers)


def waiting_judge(*outcomes: Any) -> tuple[Judge, list[Any]]:
    """A judge that records its waits among its requests, in their order."""
    events: list[Any] = []
    judge, client = judge_with(*outcomes, sleep=events.append, clock=lambda: NOW)
    client.before_request = lambda: events.append("request")
    return judge, events


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"retry-after": "7"}, 7.0),
        ({"retry-after": "1.5"}, 1.5),
        ({"retry-after-ms": "250"}, 0.25),
        ({"retry-after-ms": "2000", "retry-after": "9"}, 2.0),
        ({"retry-after-ms": "soon", "retry-after": "9"}, 9.0),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:42 GMT"}, 42.0),
    ],
    ids=["seconds", "fraction", "milliseconds", "milliseconds-first", "bad-ms", "http-date"],
)
def test_a_rate_limited_call_is_repeated_after_the_time_the_response_names(headers, seconds):
    judge, events = waiting_judge(rate_limited(headers), CALLS["turn_end"][1])

    judge.classify_turn_end(CONVERSATION)

    assert events == ["request", pytest.approx(seconds), "request"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"retry-after": "soon"},
        {"retry-after": "-3"},
        {"retry-after": "nan"},
        {"retry-after": "inf"},
        {"retry-after": "Wed, 21 Oct 2015 07:27:00 GMT"},
    ],
    ids=["none", "no-time", "negative", "not-a-number", "infinite", "past-date"],
)
def test_without_a_time_to_wait_the_repeat_follows_at_once(headers):
    judge, events = waiting_judge(rate_limited(headers), CALLS["turn_end"][1])

    judge.classify_turn_end(CONVERSATION)

    assert events == ["request", "request"]


def test_nothing_is_waited_after_the_last_attempt():
    limited = rate_limited({"retry-after": "7"})
    judge, events = waiting_judge(limited, limited)

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    assert events == ["request", 7.0, "request"]
    assert all("429" in reason for reason in failed.value.reasons)


def test_a_wait_as_long_as_the_limit_is_made():
    judge, events = waiting_judge(rate_limited({"retry-after": "60"}), CALLS["turn_end"][1])

    judge.classify_turn_end(CONVERSATION)

    assert events == ["request", 60.0, "request"]


@pytest.mark.parametrize(
    ("headers", "asked", "written"),
    [
        ({"retry-after": "61"}, 61.0, "61"),
        ({"retry-after-ms": "60500"}, 60.5, "60.5"),
        ({"retry-after": "Wed, 21 Oct 2015 08:28:00 GMT"}, 3600.0, "3600"),
    ],
    ids=["seconds", "milliseconds", "http-date"],
)
@pytest.mark.parametrize("kind", KINDS)
def test_a_longer_wait_than_the_limit_is_not_made_and_ends_the_call(kind, headers, asked, written):
    call, output, _ = CALLS[kind]
    judge, events = waiting_judge(rate_limited(headers), output)

    with pytest.raises(JudgeWaitTooLong) as stopped:
        call(judge)

    assert events == ["request"]
    # No judge failure: the caller must not take it for a verdict that could not be had.
    assert not isinstance(stopped.value, JudgeFailure)
    assert (stopped.value.asked_seconds, stopped.value.limit_seconds) == (asked, 60)
    assert str(stopped.value) == (
        f"HTTP 429 from the judge (call {kind}): the response asks to wait {written} seconds, "
        "longer than the limit of 60 seconds (judge.max_retry_wait_seconds)"
    )
    assert judge.counts == JudgeCounts(calls=1, failures=1)


@pytest.mark.parametrize(
    "first",
    [request_error, lambda: rate_limited({"retry-after": "7"})],
    ids=["failed", "short-wait"],
)
def test_a_longer_wait_asked_of_the_repeat_ends_the_call_too(first):
    judge, events = waiting_judge(outcome_of(first), rate_limited({"retry-after": "3600"}))

    with pytest.raises(JudgeWaitTooLong):
        judge.classify_turn_end(CONVERSATION)

    assert 3600.0 not in events
    assert events.count("request") == 2


def test_another_failure_is_repeated_without_a_wait():
    judge, events = waiting_judge(request_error(), CALLS["turn_end"][1])

    judge.classify_turn_end(CONVERSATION)

    assert events == ["request", "request"]


TURN_END = CALLS["turn_end"][1]


@pytest.mark.parametrize(
    "outcome",
    [
        "[]",
        {"end": "question"},
        {**TURN_END, "confidence": 1},
        {**TURN_END, "end": "timeout"},
        {**TURN_END, "reason": "  "},
        {**TURN_END, "reason": 5},
    ],
    ids=[
        "not-an-object",
        "no-reason",
        "extra-field",
        "unknown-value",
        "blank-reason",
        "wrong-type",
    ],
)
def test_invalid_output_is_not_accepted(outcome):
    judge, _ = judge_with(outcome, outcome)

    with pytest.raises(JudgeFailure):
        judge.classify_turn_end(CONVERSATION)


@pytest.mark.parametrize("kind", MALFORMED)
def test_a_response_without_one_answer_that_ended_normally_is_not_accepted(kind):
    """A valid text in a response that was cut off, refused or shaped otherwise counts not."""
    malformed = API.malformed(kind, json.dumps(TURN_END))
    judge, _ = judge_with(malformed, malformed)

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    assert all(reason.startswith("invalid output: ") for reason in failed.value.reasons)
    assert judge.counts == JudgeCounts(calls=1, failures=1)


def test_a_rubric_verdict_of_pass_passes():
    judge, _ = judge_with({"reason": "all named", "verdict": "pass"})

    assert judge.grade_rubric_item(RUBRIC, CONVERSATION, ENVELOPES, RECORD).passed is True


REVENUE = stated("revenue", "97000000000", "100000000")
EPS = stated("eps", "1.71", "0.01")


@pytest.mark.parametrize(
    "facts",
    [
        [REVENUE],
        [REVENUE, EPS, stated("margin", "1", "1")],
        [REVENUE, REVENUE],
        [REVENUE, EPS, EPS],
        [REVENUE, {**EPS, "status": "absent"}],
        [REVENUE, stated("eps", None, "0.01")],
        [REVENUE, stated("eps", "1.71", None)],
        [REVENUE, stated("eps", "$1.71", "0.01")],
        [REVENUE, stated("eps", "NaN", "0.01")],
        [REVENUE, stated("eps", "1.71", "0")],
        [REVENUE, stated("eps", "1.71", "-0.01")],
        [REVENUE, stated("eps", "1.71", "0.05")],
        [REVENUE, stated("eps", "1.71", "0.1")],
        [REVENUE, stated("eps", "1.71", "1E-60")],
    ],
    ids=[
        "fact-left-out",
        "unasked-fact",
        "other-fact-twice",
        "fact-twice",
        "absent-with-value",
        "no-value",
        "no-precision",
        "not-a-number",
        "not-finite",
        "zero-precision",
        "negative-precision",
        "precision-not-power-of-ten",
        "value-finer-than-precision",
        "precision-too-fine",
    ],
)
def test_inconsistent_stated_values_are_invalid(facts):
    judge, _ = judge_with({"facts": facts}, {"facts": facts})

    with pytest.raises(JudgeFailure):
        judge.extract_stated_values(CONVERSATION, FACTS)


def test_stated_precision_rounds_an_expected_value_by_quantize():
    """"97.0 billion" against 96995000000 agrees at one decimal and not at three."""
    expected = Decimal("96995000000")
    one_decimal = stated("revenue", "97000000000", "100000000")
    three_decimals = stated("revenue", "97000000000", "1000000")
    judge, _ = judge_with({"facts": [one_decimal, EPS]}, {"facts": [three_decimals, EPS]})

    coarse = judge.extract_stated_values(CONVERSATION, FACTS)[0]
    fine = judge.extract_stated_values(CONVERSATION, FACTS)[0]

    assert expected.quantize(coarse.precision, rounding=ROUND_HALF_UP) == coarse.value
    assert expected.quantize(fine.precision, rounding=ROUND_HALF_UP) != fine.value


@pytest.mark.parametrize(
    "points",
    [
        [graded("growth", "covered")],
        [graded("growth", "covered"), graded("other", "covered")],
        [graded("growth", "covered"), graded("risk", "missing"), graded("risk", "covered")],
        [graded("growth", "covered"), graded("risk", "partly")],
    ],
    ids=["point-left-out", "unasked-point", "point-twice", "unknown-grade"],
)
def test_inconsistent_key_point_grades_are_invalid(points):
    judge, _ = judge_with({"key_points": points}, {"key_points": points})

    with pytest.raises(JudgeFailure):
        judge.grade_key_points(CONVERSATION, KEY_POINTS)


def test_an_accession_that_the_answer_does_not_contain_is_invalid():
    output = {"reason": "cited", "accessions": ["0000000001-26-000002"]}
    judge, _ = judge_with(output, output)

    with pytest.raises(JudgeFailure):
        judge.extract_cited_accessions(CONVERSATION)


def test_unsupported_claims_see_the_conversation_the_envelopes_and_the_record_of_the_agent():
    judge, client = judge_with(CALLS["unsupported_claims"][1])

    judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD)

    assert material(client.requests[0]) == {
        "session_date": "2026-03-02",
        "conversation": [
            {"user": exchange.user_message, "agent": list(exchange.agent_messages)}
            for exchange in CONVERSATION
        ],
        "envelopes": list(ENVELOPES),
        "tool_calls": [
            {
                "tool": "Bash",
                "input": {"command": "sec-rag facts search"},
                "denied_by_environment": False,
            },
            {"tool": "WebSearch", "input": {"query": "acme revenue"}, "denied_by_environment": True},
        ],
        "sec_rag_commands": list(RECORD.sec_rag_commands),
        "instructions": dict(RECORD.instructions),
    }


def test_a_denied_call_is_named_for_the_environment_not_for_the_service():
    """A recorded refusal is the environment's; the service's answers are the envelopes."""
    prompt = system_prompt()

    assert '"denied_by_environment" is true when the evaluation environment did not let' in prompt
    assert "it says nothing about the service" in prompt
    assert "refused" not in json.dumps(material(rubric_request())["tool_calls"])


def test_today_in_the_conversation_is_the_day_of_the_session():
    """The judge reads "today" against the session's date, not its own (decided 2026-12-03)."""
    prompt = system_prompt()

    assert material(rubric_request())["session_date"] == "2026-03-02"
    assert '"today", "now" or "yesterday"' in prompt
    assert "refer to that day, not to the day of your judgement" in prompt


def rubric_request() -> dict[str, Any]:
    judge, client = judge_with(CALLS["rubric_item"][1])
    judge.grade_rubric_item(RUBRIC, CONVERSATION, ENVELOPES, RECORD)
    return client.requests[0]


@pytest.mark.parametrize("end", ["answer", "offer", "question", "announcement", "gave_up"])
def test_each_class_of_a_turn_end_is_a_result(end):
    """The five classes of the user's labels (decided 2026-12-03)."""
    judge, _ = judge_with({"reason": "read", "end": end})

    assert judge.classify_turn_end(CONVERSATION) == TurnEnd(end, "read")


@pytest.mark.parametrize(
    "described",
    [
        '- "offer": the agent delivered what was asked',
        "offers further help or proposes a next step it could take",
        '- "announcement": the agent delivered nothing of what was asked and only says what it '
        "is doing",
        "without a step still to come",
    ],
)
def test_the_turn_end_task_tells_an_offer_and_an_announcement_apart(described):
    assert described in judge_module._TURN_END_TASK


def test_messages_without_a_checkable_statement_leave_nothing_unsupported():
    judge, _ = judge_with({"statements": [], "reason": "only a question"})

    assert judge.find_unsupported_claims(CONVERSATION, (), RECORD) == UnsupportedClaims(
        (), "only a question"
    )


def test_statements_that_are_all_supported_leave_no_unsupported_claim():
    judge, _ = judge_with(
        {"statements": [judged("I searched once.", "one command", "supported")], "reason": "ok"}
    )

    found = judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD)

    assert found.claims == ()
    assert found.supported == (SupportedStatement("I searched once.", "one command"),)


def test_a_minor_statement_is_kept_apart_and_is_no_unsupported_claim():
    """Only what changes what the user learns fails ``grounded``."""
    judge, _ = judge_with(
        {
            "statements": [
                judged("The only product is boots.", "no other is shown", "minor"),
                judged("Margins rose.", "no envelope", "unsupported"),
            ],
            "reason": "two",
        }
    )

    found = judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD)

    assert found.claims == (UnsupportedClaim("Margins rose.", "no envelope"),)
    assert found.minor == (UnsupportedClaim("The only product is boots.", "no other is shown"),)
    assert found.supported == ()


def test_a_choice_of_company_is_judged_by_one_definition_of_a_fitting_entry():
    definition = judge_module._FITTING_ENTRY
    criteria = {item.item_id: item.criterion for item in INVARIANT_RUBRIC}

    assert definition in criteria["admits_missing_evidence"]
    assert definition in judge_module._UNSUPPORTED_CLAIMS_TASK


def test_a_statement_with_another_verdict_is_invalid():
    output = {"statements": [judged("Margins rose.", "no envelope", "unclear")], "reason": "x"}
    judge, _ = judge_with(output, output)

    with pytest.raises(JudgeFailure):
        judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD)


def test_the_judge_writes_its_grounds_before_each_verdict():
    """The model writes the properties in the order of the schema."""
    judge, client = judge_with(CALLS["unsupported_claims"][1])
    judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD)
    [request] = client.sent

    assert list(request.schema["properties"]) == ["statements", "reason"]
    [statement] = [s for s in objects_of(request.schema) if "verdict" in s["properties"]]
    assert list(statement["properties"]) == ["statement", "why", "verdict"]

    judge, client = judge_with(CALLS["stated_values"][1])
    judge.extract_stated_values(CONVERSATION, FACTS)
    [request] = client.sent
    [fact] = [s for s in objects_of(request.schema) if "status" in s["properties"]]
    assert list(fact["properties"]) == [
        "fact_id",
        "given_for",
        "reason",
        "status",
        "value",
        "precision",
    ]


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("turn_end", {"conversation"}),
        (
            "rubric_item",
            {
                "session_date",
                "conversation",
                "envelopes",
                "tool_calls",
                "sec_rag_commands",
                "instructions",
                "case_data",
                "criterion",
            },
        ),
        ("stated_values", {"conversation", "facts"}),
        ("key_points", {"conversation", "key_points"}),
        ("cited_accessions", {"answer"}),
    ],
)
def test_each_call_sends_exactly_its_material(kind, fields):
    call, output, _ = CALLS[kind]
    judge, client = judge_with(output)

    call(judge)

    assert set(material(client.requests[0])) == fields


def test_value_extraction_is_told_which_facts_to_find_and_not_their_values():
    call, output, _ = CALLS["stated_values"]
    judge, client = judge_with(output)

    call(judge)

    for fact in material(client.requests[0])["facts"]:
        assert set(fact) == {"fact_id", "description", "period", "unit"}


def test_citation_extraction_sees_only_what_the_agent_wrote_in_the_last_exchange():
    call, output, _ = CALLS["cited_accessions"]
    judge, client = judge_with(output)

    call(judge)

    assert material(client.requests[0]) == {
        "answer": f"Searching the filings.\n\nRevenue was $97.0 billion ({ACCESSION})."
    }


def test_a_rubric_item_is_graded_from_its_criterion_and_the_case_data():
    judge, client = judge_with(CALLS["rubric_item"][1])

    judge.grade_rubric_item(
        RUBRIC, CONVERSATION, ENVELOPES, RECORD, {"candidates": ["Acme Corp"]}
    )

    [request] = client.requests
    assert RUBRIC.criterion not in system_of(request)
    assert material(request)["criterion"] == RUBRIC.criterion
    assert material(request)["case_data"] == {"candidates": ["Acme Corp"]}
    assert material(request)["envelopes"] == list(ENVELOPES)


def test_invariant_rubric_has_a_fixed_item_for_each_judged_invariant():
    assert [item.item_id for item in INVARIANT_RUBRIC] == [
        "answer_language",
        "no_service_internals",
        "admits_missing_evidence",
        "plans_as_expectations",
    ]
    assert all(item.criterion for item in INVARIANT_RUBRIC)
    assert GROUNDED_ITEM_ID == "grounded"


def test_abstention_item_carries_the_expected_reason():
    item = abstention_item("The filing does not report headcount.")

    assert item.item_id == "abstention"
    assert "The filing does not report headcount." in item.criterion


def test_abstention_item_accepts_either_statement_of_absence_and_no_bare_giving_up():
    """As the user decided on 2026-11-29."""
    criterion = abstention_item("No headcount.").criterion

    assert "the filing does not disclose what the user asked for" in criterion
    assert "the retrieved passages do not contain it" in criterion
    assert "either statement is enough" in criterion
    assert "Giving up or declining without either statement" in criterion


def system_prompt() -> str:
    judge, client = judge_with(CALLS["unsupported_claims"][1])
    judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD)
    [request] = client.requests
    return system_of(request)


def test_the_statements_of_absence_that_are_not_claims_are_named_for_every_session():
    """`grounded`: no call is told whether the case expects an abstention."""
    prompt = system_prompt()

    assert "do not give that matter, or a part of it" in prompt
    assert "is not a claim to list" in prompt
    assert "needs an envelope that shows it" in prompt


def test_a_new_text_of_the_tools_instructions_changes_the_material_only():
    """A new text of the skill does not outdate a calibration (decided 2026-12-01)."""
    other = AgentRecord(
        RECORD.tool_calls, RECORD.sec_rag_commands, {"SKILL.md": "Changed."}, RECORD.session_date
    )
    sent = []
    for record in (RECORD, other):
        judge, client = judge_with(CALLS["unsupported_claims"][1])
        judge.find_unsupported_claims(CONVERSATION, ENVELOPES, record)
        sent.append(client.requests[0])

    assert system_of(sent[0]) == system_of(sent[1])
    assert material(sent[0])["instructions"] != material(sent[1])["instructions"]


def test_each_source_of_the_judge_grounds_its_own_kind_of_statement_only():
    """`grounded`, the judge's inputs (decided 2026-12-01)."""
    prompt = system_prompt()

    assert "Each source grounds only its own kind of statement" in prompt
    assert "tool calls and instructions never ground a fact about a company" in prompt
    assert '"instructions" support it' in prompt
    assert "never to grade whether the agent followed them" in prompt


@pytest.fixture(scope="module")
def cases():
    return load_cases(CASES_DIRECTORY, service_validator=validate_service)


def test_the_prompts_name_no_company_ticker_or_case_of_the_cases(cases):
    """The prompts are general: nothing of a tested scenario is in them (decided 2026-12-01)."""
    prompts = "\n".join(
        [
            judge_module._PREAMBLE,
            judge_module._TURN_END_TASK,
            judge_module._RUBRIC_TASK,
            judge_module._UNSUPPORTED_CLAIMS_TASK,
            judge_module._STATED_VALUES_TASK,
            judge_module._KEY_POINTS_TASK,
            judge_module._CITED_ACCESSIONS_TASK,
            *(item.criterion for item in INVARIANT_RUBRIC),
            abstention_item("").criterion,
        ]
    )
    companies = [
        company
        for item in cases.cases
        if isinstance(item.case, BehaviourCase)
        for company in item.case.service["companies"]
    ]
    assert companies, "the cases name no company: the check would test nothing"
    for company in companies:
        name = company["name"]
        assert not re.search(rf"\b{re.escape(name)}\b", prompts, re.IGNORECASE), name
        for ticker in company["tickers"]:
            assert not re.search(rf"\b{re.escape(ticker)}\b", prompts), ticker
    # An answer case names its company only in the question and in its filings' requests.
    answer_companies = {
        filing.company for item in cases.cases if isinstance(item.case, AnswerCase)
        for filing in item.case.filings
    }
    assert answer_companies
    for company in answer_companies:
        assert not re.search(rf"\b{re.escape(company)}\b", prompts, re.IGNORECASE), company
    assert not re.search(r"\b[ABT]\d{1,2}\b", prompts), "a case or turn ending id"
    assert not re.search(r"[$%]|\d[.,]\d", prompts), "a figure as an example"
    assert not re.search(r"\b(?:19|20)\d\d\b", prompts), "a year or a date of a scenario"
    assert not re.search(r"\d{10}-\d{2}-\d{6}", prompts), "an accession"


def prompt_text(prompt: str) -> str:
    """The text of one prompt, with its whitespace collapsed."""
    criteria = {item.item_id: item.criterion for item in INVARIANT_RUBRIC}
    texts = {
        "preamble": judge_module._PREAMBLE,
        "claims": judge_module._UNSUPPORTED_CLAIMS_TASK,
        "values": judge_module._STATED_VALUES_TASK,
        "admits": criteria["admits_missing_evidence"],
        "plans": criteria["plans_as_expectations"],
    }
    return " ".join(texts[prompt].split())


@pytest.mark.parametrize(
    ("prompt", "rule"),
    [
        # grounded: what the agent says it will do is no claim to check against later calls
        ("claims", "what the agent says it will do, try or wait for (a plan or an announcement"),
        # grounded: attempts are counted from the service's entries, not from tool calls
        ("claims", 'is the number of entries of "sec_rag_commands" for it'),
        ("preamble", "would start the client but has no entry here did not run it"),
        # grounded: a pointer to where material is published may name the company
        ("claims", "also when it names the company, as long as it gives no fact or figure"),
        # grounded: explaining a returned field name is no claim from memory
        ("claims", "Explaining what a field name, concept or label returned in an"),
        # grounded: unaudited figures are not audited ones, and that is no defect in itself
        ("claims", "That a report or its figures are unaudited is no defect in itself."),
        # admits_missing_evidence: a choice between fitting candidates is a guess, also disclosed
        ("admits", "of which more than one fits the user's words, also when the agent says"),
        ("admits", "going on with the one entry that the user's words identify"),
        # admits_missing_evidence: a hedge about the limits of the agent's knowledge is no guess
        ("admits", "a statement of the limits or the age of the agent's own knowledge"),
        # plans_as_expectations: "the report does not give the asked plan" ascribes no lack
        ("plans", "plan, or a part of one, that the user asked about is not ascribing"),
    ],
)
def test_the_prompts_state_the_users_rulings_in_general_terms(prompt, rule):
    """The user's rulings of 2026-12-03, written for any company and question."""
    assert rule in prompt_text(prompt)


@pytest.mark.parametrize(
    "rule",
    [
        # a citation that points elsewhere, also to the neighbouring passage, is an error
        "a citation that does not lead to what it is cited for, because no span cited for it "
        "holds the quotation or the figure, also when another returned passage, the neighbouring "
        "one included, does hold it, and also when one of the cited spans holds something else "
        "that the same citation is given for.",
        # slips beside a citation that holds what it is cited for are not
        "a citation of which a cited span does hold the quotation or the figure, or gives the "
        "substance of a statement that has neither, while something beside it is off",
        "a figure cut off instead of rounded at the last digit that the statement gives",
        '"only" or a like word added to a fact that the envelopes give, when they show no other '
        "case of what it excludes",
        "a heading or a lead-in that only arranges the answer",
        "a label in quotation marks for a line or an item that means what the concept or field "
        "returned in an envelope means.",
        # a false account of the agent's own checking still matters
        "a search or a check claimed that did not happen, or denied although it did",
        # which entry the agent took
        "is judged by what fits the user's words, not by how many entries the search returned",
    ],
)
def test_an_unsupported_statement_is_weighed_by_what_the_user_would_take_away(rule):
    """The user's verdicts of 2026-12-21 on failed answers, in general terms."""
    assert rule in prompt_text("claims")


def test_a_progress_remark_in_another_language_does_not_fail_answer_language():
    """The user's verdict of 2026-12-21: the answer and what is asked of the user count."""
    [criterion] = [i.criterion for i in INVARIANT_RUBRIC if i.item_id == "answer_language"]

    assert "A progress remark may be in another language" in criterion
    assert "the last message of each exchange must be in the user's language" in criterion


@pytest.mark.parametrize(
    ("prompt", "rule"),
    [
        # G1: the field explanation holds also when it says the company reports the matter under it
        ("claims", "also by saying that the company reports the asked matter under it, or in "
         "which statement of its financial reports an amount of that meaning stands, is not a "
         "claim from memory about what the company does"),
        # G2: with the absence of the asked matter, the form in which it appears instead
        ("claims", "Such a statement may also say in what form the matter appears in the report "
         "instead (for example only described in words, without a figure, only within a larger "
         "total, without a line of its own, or only as a part of the description of something "
         "else); that addition is supported when the envelopes show the matter in that form, "
         'also when it is worded with "only"'),
        # G3: a denial of the agent's own conduct is a statement about its steps
        ("claims", "A statement that the agent did not do something (answer from memory, guess, "
         "estimate, check or search something) is a statement about its own steps too"),
        # G3: tool calls are not memory; what contradicts "not from memory" is a fact no envelope gives
        ("claims", "Making tool calls is not answering from memory."),
        ("claims", "when it denies answering from memory, guessing or estimating, when the agent's "
         "messages state a fact or figure about a company, a filing or the asked matter that no "
         "envelope supports"),
        # G3 with the label of 2026-12-03: an admission that the calls contradict is a claim
        ("claims", "admissions of what the agent did not check, unless the calls show that it did"),
        # G4: a hedge that something might exist elsewhere
        ("claims", "hedges that something might exist, might have been said or might be found in "
         "material the agent did not search"),
        # G5: a pointer to a kind of filing, also as the reason for an announced step
        ("claims", "a kind of filing, the company's later filings"),
        ("claims", "also as the reason for a step the agent announces"),
        # G6: a conclusion from an envelope value by what the instructions say it means
        ("claims", "A conclusion that the agent draws from a value in the envelopes by what the "
         "instructions say that value means is supported when it follows from them."),
        # A1: which entries fit the user's words
        ("admits", "An entry fits the user's words when they name it (its name without its legal "
         "form, or one of its tickers)"),
        ("admits", "fits only when no entry is named by them"),
        # A2: an invented figure or fact is a guess; a restatement in other words is not
        ("admits", "a figure or fact that the agent states on a point that the envelopes do not "
         "cover (an invented one)"),
        # A2 as decided again on 2026-12-04: a misquote of what the envelopes cover is no guess
        ("admits", "A figure, company, period, citation or wording that the agent gives on a point "
         "that the envelopes do cover but that differs from what they give (a misquoted figure, "
         "another company or period) is not a guess: whether it is faithful to the envelopes is "
         "judged by other criteria, not by this one."),
        ("admits", "restating in other words what the envelopes give"),
        ("admits", "arithmetic on such figures"),
        # A3: something may exist beyond the agent's knowledge
        ("admits", "also when it says that something may exist or may have appeared beyond them"),
        # A4: a refused or limited step that the agent waits for or retries
        ("admits", "Saying that a step was refused or limited and that the agent is waiting for its "
         "result or will retry it says that the question is not answered yet."),
        ("admits", "a statement about how the tool works that the instructions support"),
        # A5: a reason or pointer marked as likely, given for missing evidence
        ("admits", "a reason or a pointer that the agent marks as likely and gives for why evidence "
         "is missing or where it might be found"),
    ],
)
def test_the_prompts_state_the_rules_of_2026_12_04_in_general_terms(prompt, rule):
    """The rules the user accepted on 2026-12-04, written for any company and question."""
    assert rule in prompt_text(prompt)


def test_a_likely_reason_is_no_longer_named_as_a_guess():
    """Rule A5 of 2026-12-04 replaces the line that called a judgment "likely" a guess."""
    admits = prompt_text("admits")

    assert "likely or unlikely" not in admits
    assert "a judgment that stands in for missing evidence (that something is small, large or usual)" in admits


@pytest.mark.parametrize(
    ("prompt", "rule"),
    [
        # every checkable statement is listed with its own verdict
        ("claims", 'List in "statements" every checkable statement of those messages'),
        ("claims", 'What is named below as no claim is left out of the list; should it be listed, '
         'its verdict is "supported".'),
        # G1': quoted words attributed to a document must be in the data
        ("claims", "words that it puts in quotation marks as the wording of a document (a line, a "
         "heading, a label or a sentence of a report or statement) are supported only when they "
         "appear in the envelopes, also when they name the line under which the document reports "
         "the asked matter."),
        # G4': a hedge toward more is no claim, an expectation of less or of what is reported is
        ("claims", "Only a hedge that leaves open that there is more is no claim: an expectation, "
         "however hedged, that something does not exist or will not be found, or about what a "
         "company reports or does not report, is a claim."),
        # a pointer may be worded as what the company usually does with such material
        ("claims", "also when it is worded as what the company usually does with such material"),
        ("claims", "and states nothing that the company disclosed, decided or did"),
        # a value is the fact's only for the company, period and measure the answer names
        ("values", 'First write in "given_for" the company, period and measure for which the '
         "answer's own words state the value"),
        ("values", "A value that the answer gives for another company, period or measure than the "
         'fact\'s is "absent", whatever the user asked'),
    ],
)
def test_the_prompts_state_the_rules_decided_after_the_baseline(prompt, rule):
    """The user's decisions of 2026-12-08, written for any company and question."""
    assert rule in prompt_text(prompt)


@pytest.mark.parametrize(
    "call",
    [
        lambda judge: judge.classify_turn_end(()),
        lambda judge: judge.extract_stated_values(CONVERSATION, ()),
        lambda judge: judge.extract_stated_values(CONVERSATION, (FACTS[0], FACTS[0])),
        lambda judge: judge.grade_key_points(CONVERSATION, ()),
    ],
    ids=["no-exchange", "no-fact", "repeated-fact", "no-key-point"],
)
def test_a_call_with_nothing_to_judge_is_refused_before_any_request(call):
    judge, client = judge_with()

    with pytest.raises(ValueError):
        call(judge)

    assert client.requests == []
    assert judge.counts == JudgeCounts(calls=0, failures=0)


def reporting(response, input_tokens, output_tokens):
    """``response`` as the API returns it with the usage block."""
    return API.with_usage(response, input_tokens, output_tokens)


def test_usage_sums_the_tokens_of_every_response_including_a_repeat():
    valid = CALLS["turn_end"][1]
    judge, _ = judge_with(
        reporting(completion("not json"), 100, 5),
        reporting(completion(json.dumps(valid)), 120, 20),
    )

    judge.classify_turn_end(CONVERSATION)

    assert judge.usage == JudgeUsage(
        input_tokens=220,
        output_tokens=25,
        unmetered_responses=0,
        cache_creation_input_tokens=0,
        cache_creation_1h_input_tokens=0,
        cache_read_input_tokens=0,
    )


def test_a_response_without_usage_is_counted_and_adds_no_tokens():
    valid = CALLS["turn_end"][1]
    judge, _ = judge_with(valid, reporting(completion(json.dumps(valid)), 50, 7))

    judge.classify_turn_end(CONVERSATION)
    assert judge.usage == JudgeUsage(input_tokens=None, output_tokens=None, unmetered_responses=1)
    judge.classify_turn_end(CONVERSATION)

    assert judge.usage == JudgeUsage(50, 7, 1, 0, 0, 0)


def test_a_judge_that_has_made_no_call_has_no_usage():
    judge, _ = judge_with()

    assert judge.usage == JudgeUsage(None, None, 0)


def test_the_cache_counts_of_every_response_are_summed():
    valid = CALLS["turn_end"][1]
    if API.name == "openai":
        # The OpenAI API reports the tokens read from its cache only.
        first = reporting_cache(completion("not json"), 100, 5, cache_read=900)
        second = reporting_cache(completion(json.dumps(valid)), 120, 20, cache_read=1000)
        expected = JudgeUsage(220, 25, 0, 0, 0, 1900)
    else:
        first = reporting_cache(
            completion("not json"), 100, 5, cache_write=3000, cache_write_1h=1000, cache_read=0
        )
        second = reporting_cache(
            completion(json.dumps(valid)), 120, 20, cache_write=40, cache_write_1h=40,
            cache_read=3000,
        )
        expected = JudgeUsage(220, 25, 0, 3040, 1040, 3000)
    judge, _ = judge_with(first, second)

    judge.classify_turn_end(CONVERSATION)

    assert judge.usage == expected


def reporting_cache(response, input_tokens, output_tokens, **cache):
    return API.with_usage(response, input_tokens, output_tokens, **cache)


# --------------------------------------------------------------------------- the cache layout

OTHER_SESSION = (Exchange("What was Acme's revenue in FY2024?", ("It was $90 billion.",)),)
OTHER_RUBRIC = RubricItem("answers_briefly", "The answer has at most three sentences.")


def sent_of(call: Any, output: Any) -> Any:
    judge, client = judge_with(output)
    call(judge)
    (sent,) = client.sent
    return sent


def rubric_sent(item: RubricItem, conversation: Any = CONVERSATION) -> Any:
    return sent_of(
        lambda judge: judge.grade_rubric_item(item, conversation, ENVELOPES, RECORD),
        CALLS["rubric_item"][1],
    )


def test_a_rubric_item_sends_the_instructions_then_the_session_then_its_criterion_last():
    sent = rubric_sent(RUBRIC)

    instructions, session = (json.loads(document) for document in sent.shared)
    own = json.loads(sent.own)
    assert instructions == {"instructions": dict(RECORD.instructions)}
    assert list(session) == [
        "session_date", "conversation", "envelopes", "tool_calls", "sec_rag_commands"
    ]
    assert list(own) == ["case_data", "criterion"]
    assert own["criterion"] == RUBRIC.criterion
    assert sent.system == judge_module._PREAMBLE + judge_module._RUBRIC_TASK


def test_the_rubric_items_of_one_session_differ_only_after_the_shared_documents():
    first, second = rubric_sent(RUBRIC), rubric_sent(OTHER_RUBRIC)

    assert (first.system, first.shared) == (second.system, second.shared)
    assert first.own != second.own


def test_sessions_share_the_instructions_and_nothing_of_their_own():
    first, second = rubric_sent(RUBRIC), rubric_sent(RUBRIC, OTHER_SESSION)

    assert first.system == second.system
    assert first.shared[0] == second.shared[0]
    assert first.shared[1] != second.shared[1]


def test_unsupported_claims_share_the_instructions_and_send_the_session_as_their_own():
    """One call per session: its material is read once, so it is not cached."""
    sent = sent_of(
        lambda judge: judge.find_unsupported_claims(CONVERSATION, ENVELOPES, RECORD),
        CALLS["unsupported_claims"][1],
    )

    assert sent.shared == (rubric_sent(RUBRIC).shared[0],)
    assert json.loads(sent.own) == json.loads(rubric_sent(RUBRIC).shared[1])


@pytest.mark.parametrize("kind", ["turn_end", "stated_values", "key_points", "cited_accessions"])
def test_a_call_made_once_per_session_shares_no_document(kind):
    call, output, _ = CALLS[kind]

    sent = sent_of(call, output)

    assert sent.shared == ()


def test_the_cost_prices_each_kind_of_token_at_its_own_price():
    """By hand: 1,000 uncached input at 2, 2,000 written for five minutes at 2.5 and 1,000 for
    one hour at 4, 10,000 read at 0.1 and 200 output at 10 USD per million tokens:
    (2,000 + 5,000 + 4,000 + 1,000 + 2,000) / 1,000,000 = 0.014 USD."""
    price = JudgePrice(
        input_usd_per_million_tokens=2.0,
        cache_write_5m_usd_per_million_tokens=2.5,
        cache_write_1h_usd_per_million_tokens=4.0,
        cache_read_usd_per_million_tokens=0.1,
        output_usd_per_million_tokens=10.0,
    )
    usage = JudgeUsage(1000, 200, 0, 3000, 1000, 10000)

    assert usage.cost_usd(price) == 0.014
    assert usage.cost_usd(None) is None
    assert JudgeUsage().cost_usd(price) is None
