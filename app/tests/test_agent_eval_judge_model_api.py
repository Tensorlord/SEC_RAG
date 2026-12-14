"""What serves the judge model: what each request sends and how each provider's errors are read.
The judge's behaviour on every provider is tested in test_agent_eval_judge.py; here is what
differs between them. No network: the real SDK clients get a fake transport, the CLI of the
subscription a double that returns what the CLI printed.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx
import openai
import pytest

from sec_rag.agent_eval import judge as judge_module
from sec_rag.agent_eval.claude_cli import CliResult
from sec_rag.agent_eval.judge import (
    Exchange,
    Judge,
    JudgeCounts,
    JudgeFailure,
    JudgeUnavailable,
    JudgeUsage,
    JudgeUsageLimitReached,
    JudgeWaitTooLong,
    TurnEnd,
)
from sec_rag.agent_eval.judge_model_api import StructuredRequest, TokenCounts, model_api
from tests.agent_eval_judge_apis import (
    ANTHROPIC,
    OPENAI,
    PROVIDERS,
    RECORDED_CLI_RESULT,
    SUBSCRIPTION,
    FakeClient,
    Sent,
    recorded_cli_end,
)

CONVERSATION = (Exchange("Which company?", ("Do you mean Acme Corp or Acme Inc.?",)),)
TURN_END = {"reason": "it asks", "end": "question"}
SCHEMAS = {kind: schema for kind, (_, schema) in judge_module._GRADING_CALLS.items()}
WAIT_LIMIT = 60


def judge_on(api, *outcomes, **options):
    client = FakeClient(api, *outcomes)
    judge = Judge(
        provider=api.name,
        endpoint="https://judge.invalid/v1",
        model="judge-model",
        api_key="test-key",
        effort=api.effort,
        client_factory=lambda **_: client,
        **{"secrets": lambda: {}, "max_retry_wait_seconds": WAIT_LIMIT, **options},
    )
    return judge, client


# --------------------------------------------------------------------------- the requests


def test_openai_gets_a_strict_json_schema_as_its_response_format():
    judge, client = judge_on(OPENAI, TURN_END)

    judge.classify_turn_end(CONVERSATION)

    (request,) = client.requests
    assert set(request) == {"model", "messages", "response_format"}
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "turn_end",
            "strict": True,
            "schema": SCHEMAS["turn_end"].model_json_schema(),
        },
    }


def test_anthropic_gets_the_json_schema_as_its_output_format_and_a_ceiling_on_the_output():
    judge, client = judge_on(ANTHROPIC, TURN_END)

    judge.classify_turn_end(CONVERSATION)

    (request,) = client.requests
    assert set(request) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert request["max_tokens"] > 0
    assert request["system"][0]["text"].startswith(judge_module._PREAMBLE)
    assert [message["role"] for message in request["messages"]] == ["user"]
    assert request["output_config"] == {
        "format": {"type": "json_schema", "schema": SCHEMAS["turn_end"].model_json_schema()},
        "effort": "high",
    }


def test_anthropic_marks_the_end_of_the_system_text_and_of_each_shared_document_for_the_cache():
    request = StructuredRequest("m", "rubric_item", "system\n", ("{\"a\":1}", "{\"b\":2}"), "{}", {})
    client = FakeClient(ANTHROPIC, "{}")
    model_api(
        "anthropic", endpoint="https://judge.invalid", api_key="k", effort="medium",
        max_retries=0, timeout=1.0, client_factory=lambda **_: client,
    ).send(request)

    (sent,) = client.requests
    breakpoint_ = {"type": "ephemeral"}
    assert sent["system"] == [{"type": "text", "text": "system\n", "cache_control": breakpoint_}]
    assert sent["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "{\"a\":1}", "cache_control": breakpoint_},
                {"type": "text", "text": "{\"b\":2}", "cache_control": breakpoint_},
                {"type": "text", "text": "{}"},
            ],
        }
    ]
    assert sent["output_config"]["effort"] == "medium"


@pytest.mark.parametrize("kind", sorted(SCHEMAS))
def test_each_schema_is_one_that_the_anthropic_api_accepts_as_it_is(kind):
    """The SDK's own conversion to the subset the API accepts leaves the schema unchanged, so
    the fingerprint of the instructions holds for both providers."""
    schema = SCHEMAS[kind].model_json_schema()

    assert anthropic.transform_schema(schema) == schema


def test_every_provider_sends_the_same_instructions_material_and_schema():
    sent = []
    for api in PROVIDERS:
        judge, client = judge_on(api, TURN_END)
        judge.classify_turn_end(CONVERSATION)
        sent.append(client.sent[0])

    assert sent[0] == sent[1] == sent[2]


@pytest.mark.parametrize(
    ("provider", "sdk_class", "variables"),
    [
        ("openai", openai.OpenAI, {"OPENAI_API_KEY": "env-key", "OPENAI_BASE_URL": "x"}),
        (
            "anthropic",
            anthropic.Anthropic,
            {
                "ANTHROPIC_API_KEY": "env-key",
                "ANTHROPIC_AUTH_TOKEN": "env-token",
                "ANTHROPIC_BASE_URL": "https://elsewhere.invalid",
            },
        ),
    ],
)
def test_the_client_takes_the_configured_key_and_endpoint_not_the_environment(
    monkeypatch, provider, sdk_class, variables
):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    made = []

    def factory(**options):
        made.append(sdk_class(**options))
        return made[-1]

    model_api(
        provider,
        endpoint="https://judge.invalid/v1",
        api_key="configured-key",
        effort="high" if provider == "anthropic" else None,
        max_retries=0,
        timeout=5.0,
        client_factory=factory,
    )

    (client,) = made
    assert client.api_key == "configured-key"
    assert str(client.base_url).startswith("https://judge.invalid/v1")
    assert client.max_retries == 0
    if provider == "anthropic":
        assert client.auth_token is None


# --------------------------------------------------------------------------- Anthropic responses


def test_thinking_before_the_answer_is_passed_over():
    thinking = ANTHROPIC.malformed("no-answer", "")
    answer = thinking.model_copy(
        update={"content": [*thinking.content, *ANTHROPIC.response(json.dumps(TURN_END)).content]}
    )
    judge, _ = judge_on(ANTHROPIC, answer)

    assert judge.classify_turn_end(CONVERSATION) == TurnEnd("question", "it asks")


def test_a_refusal_names_its_category():
    refusal = ANTHROPIC.malformed("refusal", "")
    judge, _ = judge_on(ANTHROPIC, refusal, refusal)

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    assert failed.value.reasons == ("invalid output: the model refused (category cyber)",) * 2


# --------------------------------------------------------------------------- Anthropic errors


def test_an_overloaded_api_is_waited_for_as_after_a_429():
    events: list[Any] = []
    judge, client = judge_on(
        ANTHROPIC, ANTHROPIC.overloaded({"retry-after": "7"}), TURN_END, sleep=events.append
    )
    client.before_request = lambda: events.append("request")

    judge.classify_turn_end(CONVERSATION)

    assert events == ["request", 7.0, "request"]


def test_an_overload_that_asks_for_too_long_a_wait_ends_the_call_and_names_its_status():
    judge, _ = judge_on(ANTHROPIC, ANTHROPIC.overloaded({"retry-after": "3600"}))

    with pytest.raises(JudgeWaitTooLong) as stopped:
        judge.classify_turn_end(CONVERSATION)

    assert str(stopped.value).startswith("HTTP 529 from the judge (call turn_end)")
    assert judge.counts == JudgeCounts(calls=1, failures=1)


def test_a_billing_error_is_a_failed_call_that_says_so():
    billing = ANTHROPIC.billing_failure()
    judge, client = judge_on(ANTHROPIC, billing, billing, sleep=lambda _: pytest.fail("waited"))

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    assert (
        failed.value.reasons
        == ("request failed: APIStatusError, status_code 402, type billing_error",) * 2
    )
    assert len(client.requests) == 2
    assert judge.counts == JudgeCounts(calls=1, failures=1)


def test_the_error_code_of_a_spend_limit_is_kept():
    body = {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": "spend limit reached",
            "details": {"error_code": "enforced_spend_limit_reached"},
        },
    }
    response = httpx.Response(429, request=httpx.Request("POST", "https://judge.invalid/v1"))
    limited = anthropic.RateLimitError("spend limit reached", response=response, body=body)
    judge, _ = judge_on(ANTHROPIC, limited, limited)

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    assert failed.value.reasons[0] == (
        "request failed: RateLimitError, status_code 429, type rate_limit_error, "
        "error_code enforced_spend_limit_reached"
    )


# --------------------------------------------------------------------------- the real SDKs


def _message_body(text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "judge-model",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": text},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 30,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def _completion_body(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "judge-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text, "refusal": None},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


@pytest.mark.parametrize(
    ("provider", "sdk_class", "endpoint", "busy", "body"),
    [
        ("openai", openai.OpenAI, "https://judge.invalid/v1", 429, _completion_body),
        # The Anthropic endpoint is the root of the API: the client adds /v1/messages.
        ("anthropic", anthropic.Anthropic, "https://judge.invalid", 529, _message_body),
    ],
)
def test_the_real_client_of_each_provider_is_read_to_the_same_result(
    provider, sdk_class, endpoint, busy, body
):
    """The SDK itself raises on the busy status and parses the response the judge reads."""
    requests: list[httpx.Request] = []
    responses = [
        httpx.Response(busy, headers={"retry-after": "2"}, json={"error": {"type": "busy"}}),
        httpx.Response(200, json=body(json.dumps(TURN_END))),
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return responses.pop(0)

    def factory(**options):
        return sdk_class(**options, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    waits: list[float] = []
    judge = Judge(
        provider=provider,
        endpoint=endpoint,
        model="judge-model",
        api_key="test-key",
        effort="high" if provider == "anthropic" else None,
        secrets=lambda: {},
        max_retry_wait_seconds=WAIT_LIMIT,
        client_factory=factory,
        sleep=waits.append,
    )

    assert judge.classify_turn_end(CONVERSATION) == TurnEnd("question", "it asks")

    assert waits == [2.0]
    path = {"openai": "/v1/chat/completions", "anthropic": "/v1/messages"}[provider]
    assert [request.url.path for request in requests] == [path, path]
    assert judge.usage == JudgeUsage(120, 30, 0, 0, 0, 0)
    sent = json.loads(requests[0].content)
    if provider == "anthropic":
        assert sent["output_config"]["format"]["type"] == "json_schema"
        assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert requests[0].headers["x-api-key"] == "test-key"
        assert "authorization" not in requests[0].headers


@pytest.mark.parametrize("api", PROVIDERS, ids=[api.name for api in PROVIDERS])
def test_a_structured_request_is_sent_as_it_is_given(api):
    request = StructuredRequest(
        "m", "turn_end", "system text\n", ('{"shared":1}',), '{"own":2}', {"type": "object"}
    )
    client = FakeClient(api, "{}")
    sent_api = model_api(
        api.name,
        endpoint="https://judge.invalid/v1",
        api_key="k",
        effort=api.effort,
        max_retries=0,
        timeout=1.0,
        client_factory=lambda **_: client,
    )

    reply = sent_api.send(request)

    assert (reply.text, reply.problem) == ("{}", None)
    assert client.sent == [
        Sent("m", "system text\n", ('{"shared":1}',), '{"own":2}', {"type": "object"})
    ]


@pytest.mark.parametrize(
    ("provider", "effort"),
    [("anthropic", None), ("claude_subscription", None), ("openai", "high")],
)
def test_an_effort_level_is_required_of_a_claude_model_and_refused_for_another(provider, effort):
    with pytest.raises(ValueError, match="effort"):
        model_api(
            provider, endpoint="https://judge.invalid", api_key="k", effort=effort,
            max_retries=0, timeout=1.0, client_factory=lambda **_: object(),
        )


# --------------------------------------------------------------------------- the subscription

SUBSCRIPTION_REQUEST = StructuredRequest(
    "claude-sonnet-5-5",
    "rubric_item",
    "Judge.\n",
    ('{"instructions":{"SKILL.md":"Use it."}}', '{"conversation":[]}'),
    '{"case_data":null,"criterion":"Zażółć holds."}',
    {"type": "object", "properties": {"reason": {}, "verdict": {}}},
)


def subscription(*outcomes):
    client = FakeClient(SUBSCRIPTION, *outcomes)
    options = {}

    def factory(**given):
        options.update(given)
        return client

    api = model_api(
        "claude_subscription", endpoint=None, api_key="sk-oauth", effort="high",
        max_retries=0, timeout=90.0, client_factory=factory,
    )
    return api, client, options


def test_the_cli_is_asked_in_print_mode_for_the_model_effort_and_schema_without_anything_else():
    api, client, options = subscription(TURN_END)

    api.send(SUBSCRIPTION_REQUEST)

    assert options == {"api_key": "sk-oauth", "timeout": 90.0}
    (request,) = client.requests
    assert request == {
        "arguments": [
            "--print", "--output-format", "json",
            "--tools", "",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--model", "claude-sonnet-5-5",
            "--effort", "high",
            "--json-schema", '{"type":"object","properties":{"reason":{},"verdict":{}}}',
        ],
        # The shared documents end the system prompt, which the CLI caches as one prefix.
        "system_prompt": (
            'Judge.\n{"instructions":{"SKILL.md":"Use it."}}\n{"conversation":[]}\n'
        ),
        "prompt": '{"case_data":null,"criterion":"Zażółć holds."}',
    }


def test_the_recorded_result_of_the_cli_gives_the_checked_output_and_every_token_count():
    printed = {**RECORDED_CLI_RESULT, "structured_output": TURN_END, "result": "ignored"}
    api, _, _ = subscription(CliResult(0, json.dumps(printed)))

    reply = api.send(SUBSCRIPTION_REQUEST)

    assert json.loads(reply.text) == TURN_END
    assert reply.problem is None
    assert reply.tokens == TokenCounts(
        input=2, cache_write=842, cache_write_1h=842, cache_read=14309, output=298
    )


def test_a_write_without_its_lifetime_cannot_be_priced_and_reports_no_tokens():
    usage = {key: value for key, value in RECORDED_CLI_RESULT["usage"].items()
             if key != "cache_creation"}
    printed = {**RECORDED_CLI_RESULT, "structured_output": TURN_END, "usage": usage}
    api, _, _ = subscription(CliResult(0, json.dumps(printed)))

    assert api.send(SUBSCRIPTION_REQUEST).tokens is None


@pytest.mark.parametrize(
    "printed",
    [
        "",
        "Error: something went wrong\n",
        "[]",
    ],
    ids=["nothing", "text", "no-object"],
)
def test_a_cli_that_prints_no_result_fails_the_request(printed):
    api, _, _ = subscription(CliResult(1, printed))

    with pytest.raises(judge_module.ApiFailure) as failed:
        api.send(SUBSCRIPTION_REQUEST)

    assert failed.value.reason == (
        "request failed: the CLI ended with exit code 1 and printed no result"
    )


def subscription_judge(*outcomes):
    client = FakeClient(SUBSCRIPTION, *outcomes)
    judge = Judge(
        provider="claude_subscription", endpoint=None, model="claude-sonnet-5-5",
        api_key="sk-oauth", effort="high", secrets=lambda: {}, max_retry_wait_seconds=WAIT_LIMIT,
        client_factory=lambda **_: client, sleep=lambda _: pytest.fail("waited"),
    )
    return judge, client


def test_the_usage_limit_of_the_subscription_stops_the_judge_at_once_and_names_the_limit():
    """The result that the CLI printed at the usage limit: no repeat, which would meet the
    limit again; the judge cannot go on."""
    judge, client = subscription_judge(recorded_cli_end("usage-limit"), TURN_END)

    with pytest.raises(JudgeUsageLimitReached) as stopped:
        judge.classify_turn_end(CONVERSATION)

    assert isinstance(stopped.value, JudgeUnavailable)
    # Named by the fixed codes; the CLI's text ("You've hit your 5-hour limit ...") is not quoted.
    assert str(stopped.value) == (
        "the judge reached the usage limit of the Claude subscription (call turn_end; "
        "exit_code 1, subtype success, terminal_reason api_error, status_code 429, "
        "api_error usage_limit_reached); run again once the limit has reset"
    )
    assert len(client.requests) == 1
    assert judge.counts == JudgeCounts(calls=1, failures=1)


@pytest.mark.parametrize(
    "change",
    [{"api_error": None}, {"api_error_status": None}],
    ids=["status-only", "code-only"],
)
def test_either_mark_of_the_usage_limit_stops_the_judge(change):
    printed = {**json.loads(recorded_cli_end("usage-limit").stdout), **change}
    judge, client = subscription_judge(CliResult(1, json.dumps(printed)), TURN_END)

    with pytest.raises(JudgeUsageLimitReached):
        judge.classify_turn_end(CONVERSATION)

    assert len(client.requests) == 1


@pytest.mark.parametrize(
    ("recorded", "status"),
    [("server-error", 500), ("overloaded", 529), ("authentication-failed", 401)],
)
def test_another_api_error_of_the_cli_is_repeated_at_once_and_then_fails_the_call(
    recorded, status
):
    failed_end = recorded_cli_end(recorded)
    judge, client = subscription_judge(failed_end, failed_end)

    with pytest.raises(JudgeFailure) as failed:
        judge.classify_turn_end(CONVERSATION)

    assert failed.value.reasons == (
        "request failed: the CLI reported an API error, exit_code 1, subtype success, "
        f"terminal_reason api_error, status_code {status}",
    ) * 2
    assert judge.counts == JudgeCounts(calls=1, failures=1)


def test_the_judge_goes_on_after_an_api_error_of_the_cli():
    judge, _ = subscription_judge(recorded_cli_end("server-error"), TURN_END)

    assert judge.classify_turn_end(CONVERSATION) == TurnEnd("question", "it asks")
    assert judge.counts == JudgeCounts(calls=1, failures=0)


def test_an_output_that_the_cli_gave_up_on_is_invalid_and_repeated():
    gave_up = SUBSCRIPTION.malformed("not-one-answer", json.dumps(TURN_END))
    judge, client = judge_on(SUBSCRIPTION, gave_up, TURN_END)

    assert judge.classify_turn_end(CONVERSATION) == TurnEnd("question", "it asks")
    assert len(client.requests) == 2
