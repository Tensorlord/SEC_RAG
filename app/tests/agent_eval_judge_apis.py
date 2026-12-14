"""Fakes of the clients of the judge's providers, for the tests of the judge and the runner.

:class:`FakeClient` stands for the client of one provider and answers each request with the next
scripted outcome: a dict or a string becomes a normal response with that text, an exception is
raised, anything else is returned as it is. :data:`OPENAI` and :data:`ANTHROPIC` build what the
SDK of their provider raises and returns, :data:`SUBSCRIPTION` what the Claude CLI prints, and
each reads back what a request sent.
"""

from __future__ import annotations

import copy
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import openai
from anthropic.types import (
    CacheCreation,
    Message,
    RefusalStopDetails,
    TextBlock,
    ThinkingBlock,
    Usage,
)

from sec_rag.agent_eval.claude_cli import CliResult

ENDPOINT = "https://judge.invalid/v1"
# The kinds of a response that is no readable answer; each provider builds each of them.
MALFORMED = ("truncated", "refusal", "no-content", "no-answer", "not-one-answer")


@dataclass(frozen=True)
class Sent:
    """What a request sent, read back from its provider's form: the system text, the documents
    shared with other calls, the call's own document, in the order the model reads them."""

    model: str
    system: str
    shared: tuple[str, ...]
    own: str
    schema: dict[str, Any]

    @property
    def documents(self) -> tuple[str, ...]:
        return (*self.shared, self.own)


def _http_response(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", ENDPOINT))


class OpenAIFake:
    name = "openai"
    effort = None

    def attach(self, client: FakeClient) -> None:
        client.chat = SimpleNamespace(completions=SimpleNamespace(create=client.create))

    def response(self, content: str | None) -> Any:
        return self._completion(content)

    def _completion(self, content, finish_reason="stop", refusal=None):
        message = SimpleNamespace(content=content, refusal=refusal)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
        )

    def malformed(self, kind: str, content: str) -> Any:
        return {
            "truncated": lambda: self._completion(content, finish_reason="length"),
            "refusal": lambda: self._completion(content, refusal="I will not"),
            "no-content": lambda: self._completion(None),
            "no-answer": lambda: SimpleNamespace(choices=[]),
            "not-one-answer": lambda: SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop")]
            ),
        }[kind]()

    def with_usage(
        self, response: Any, input_tokens: int, output_tokens: int, cache_read: int = 0
    ) -> Any:
        """``input_tokens`` without the cache; the API counts the cached ones in its prompt."""
        response.usage = SimpleNamespace(
            prompt_tokens=input_tokens + cache_read,
            completion_tokens=output_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cache_read),
        )
        return response

    def request_error(self) -> Exception:
        return openai.APIConnectionError(request=httpx.Request("POST", ENDPOINT))

    def rate_limited(self, headers: dict[str, str]) -> Exception:
        return openai.RateLimitError(
            "rate limited", response=_http_response(429, headers), body=None
        )

    def authentication_failure(self) -> tuple[Exception, tuple[str, ...]]:
        """An HTTP 401 whose message quotes part of the key, and what the reason must keep."""
        error = openai.AuthenticationError(
            "Incorrect API key provided: test-***",
            response=_http_response(401),
            body={"code": "invalid_api_key"},
        )
        return error, ("AuthenticationError", "401", "invalid_api_key")

    def sent(self, request: dict[str, Any]) -> Sent:
        system, user = request["messages"]
        assert (system["role"], user["role"]) == ("system", "user")
        # One document per line: a JSON document holds no line break of its own.
        *shared, own = user["content"].split("\n")
        return Sent(
            request["model"],
            system["content"],
            tuple(shared),
            own,
            request["response_format"]["json_schema"]["schema"],
        )


class AnthropicFake:
    name = "anthropic"
    effort = "high"

    def attach(self, client: FakeClient) -> None:
        client.messages = SimpleNamespace(create=client.create)

    def response(self, content: str | None) -> Message:
        blocks = [] if content is None else [_text(content)]
        return _message(blocks)

    def malformed(self, kind: str, content: str) -> Message:
        return {
            "truncated": lambda: _message([_text(content)], stop_reason="max_tokens"),
            "refusal": lambda: _message(
                [],
                stop_reason="refusal",
                stop_details=RefusalStopDetails.model_construct(type="refusal", category="cyber"),
            ),
            "no-content": lambda: _message([_text("")]),
            "no-answer": lambda: _message([_thinking()]),
            "not-one-answer": lambda: _message([_text(content), _text(content)]),
        }[kind]()

    def with_usage(
        self,
        response: Message,
        input_tokens: int,
        output_tokens: int,
        cache_write: int = 0,
        cache_write_1h: int = 0,
        cache_read: int = 0,
    ) -> Message:
        usage = Usage.model_construct(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_write,
            cache_read_input_tokens=cache_read,
            cache_creation=CacheCreation.model_construct(
                ephemeral_1h_input_tokens=cache_write_1h,
                ephemeral_5m_input_tokens=cache_write - cache_write_1h,
            ),
        )
        return response.model_copy(update={"usage": usage})

    def request_error(self) -> Exception:
        return anthropic.APIConnectionError(request=httpx.Request("POST", ENDPOINT))

    def rate_limited(self, headers: dict[str, str]) -> Exception:
        body = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
        return anthropic.RateLimitError(
            "rate limited", response=_http_response(429, headers), body=body
        )

    def overloaded(self, headers: dict[str, str]) -> Exception:
        """What the SDK raises for HTTP 529; it is no subclass of the exported ones."""
        body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
        return anthropic.APIStatusError(
            "overloaded", response=_http_response(529, headers), body=body
        )

    def billing_failure(self) -> Exception:
        body = {"type": "error", "error": {"type": "billing_error", "message": "credit is low"}}
        return anthropic.APIStatusError("credit is low", response=_http_response(402), body=body)

    def authentication_failure(self) -> tuple[Exception, tuple[str, ...]]:
        body = {
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid x-api-key test-***"},
        }
        error = anthropic.AuthenticationError(
            "invalid x-api-key test-***", response=_http_response(401), body=body
        )
        return error, ("AuthenticationError", "401", "authentication_error")

    def sent(self, request: dict[str, Any]) -> Sent:
        """Every block but the last ends with a cache breakpoint: the system text and the shared
        documents, and nothing else."""
        breakpoint_ = {"type": "ephemeral"}
        (system,) = request["system"]
        assert system["cache_control"] == breakpoint_
        (user,) = request["messages"]
        assert user["role"] == "user"
        *shared, own = user["content"]
        assert all(block["cache_control"] == breakpoint_ for block in shared)
        assert set(own) == {"type", "text"}
        output_format = request["output_config"]["format"]
        assert output_format["type"] == "json_schema"
        return Sent(
            request["model"],
            system["text"],
            tuple(block["text"] for block in shared),
            own["text"],
            output_format["schema"],
        )


def _text(text: str) -> TextBlock:
    return TextBlock.model_construct(type="text", text=text, citations=None)


def _thinking() -> ThinkingBlock:
    return ThinkingBlock.model_construct(type="thinking", thinking="", signature="sig")


def _message(content, stop_reason="end_turn", stop_details=None) -> Message:
    return Message.model_construct(
        id="msg_fake",
        type="message",
        role="assistant",
        model="judge-model",
        content=content,
        stop_reason=stop_reason,
        stop_details=stop_details,
        stop_sequence=None,
        usage=None,
    )


# A result that the CLI printed for a judge call on the subscription (claude-sonnet-5-5, the
# second rubric item of one session, 2026-12-09), cut to the fields the judge
# reads and some beside them; its output is replaced per test.
RECORDED_CLI_RESULT: dict[str, Any] = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "duration_ms": 2956,
    "num_turns": 2,
    "stop_reason": "tool_use",
    "terminal_reason": "completed",
    "api_error_status": None,
    "total_cost_usd": 0.007782900000000001,
    "usage": {
        "input_tokens": 2,
        "cache_creation_input_tokens": 842,
        "cache_read_input_tokens": 14309,
        "output_tokens": 298,
        "output_tokens_details": {"thinking_tokens": 0},
        "cache_creation": {"ephemeral_1h_input_tokens": 842, "ephemeral_5m_input_tokens": 0},
    },
    "result": "",
    "structured_output": {},
}


# Streams of the real CLI (2.1.332, bundled with the pinned SDK) against a stand-in for the model
# API, one per way a request ends (tests/fixtures/agent_eval/claude_streams/README.md).
_STUB_API_STREAMS = Path(__file__).parent / "fixtures" / "agent_eval" / "claude_streams" / "stub_api"


def recorded_cli_end(name: str) -> CliResult:
    """What the CLI prints in print mode for the end recorded in ``stub_api/<name>.jsonl``: the
    result message of that stream, which print mode with ``--output-format json`` prints alone,
    and the exit code of a result that is an error."""
    lines = (_STUB_API_STREAMS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    (printed,) = [
        record["data"]
        for record in map(json.loads, lines)
        if record["kind"] == "recv" and record["data"].get("type") == "result"
    ]
    return CliResult(1 if printed["is_error"] else 0, json.dumps(printed))


def _cli_result(**fields: Any) -> CliResult:
    """The recorded result with ``fields`` in place of its own, without usage unless given."""
    printed = {**copy.deepcopy(RECORDED_CLI_RESULT), "usage": None, **fields}
    if printed.get("structured_output") is None:
        printed.pop("structured_output")
    exit_code = 1 if printed["is_error"] else 0
    return CliResult(exit_code, json.dumps(printed))


class SubscriptionFake:
    """The CLI of the Claude subscription: a request is a call of ``run``."""

    name = "claude_subscription"
    effort = "high"

    def attach(self, client: FakeClient) -> None:
        client.run = client.create

    def response(self, content: str | None) -> CliResult:
        """A result whose checked output is ``content``; text that is no JSON object stands
        for an answer that the CLI could not read as one, which it reports as text only."""
        try:
            output = json.loads(content) if content is not None else None
        except ValueError:
            output = None
        if not isinstance(output, dict):
            return _cli_result(result=content or "", structured_output=None)
        return _cli_result(result=content, structured_output=output)

    def malformed(self, kind: str, content: str) -> CliResult:
        output = json.loads(content)
        return {
            "truncated": lambda: _cli_result(
                subtype="error_max_turns", is_error=True, terminal_reason="max_turns",
                structured_output=output,
            ),
            "refusal": lambda: _cli_result(
                stop_reason="refusal", result="I will not", structured_output=None
            ),
            "no-content": lambda: _cli_result(result="", structured_output=None),
            "no-answer": lambda: _cli_result(result=content, structured_output=None),
            "not-one-answer": lambda: _cli_result(
                subtype="error_max_structured_output_retries", is_error=True,
                structured_output=output,
            ),
        }[kind]()

    def with_usage(
        self,
        response: CliResult,
        input_tokens: int,
        output_tokens: int,
        cache_write: int = 0,
        cache_write_1h: int = 0,
        cache_read: int = 0,
    ) -> CliResult:
        printed = json.loads(response.stdout)
        printed["usage"] = {
            **RECORDED_CLI_RESULT["usage"],
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": cache_write,
            "cache_read_input_tokens": cache_read,
            "cache_creation": {
                "ephemeral_1h_input_tokens": cache_write_1h,
                "ephemeral_5m_input_tokens": cache_write - cache_write_1h,
            },
        }
        return CliResult(response.exit_code, json.dumps(printed))

    def request_error(self) -> Exception:
        return subprocess.TimeoutExpired(["claude"], 120)

    def authentication_failure(self) -> tuple[CliResult, tuple[str, ...]]:
        """A rejected token, whose text quotes part of it, and what the reason must keep."""
        failure = _cli_result(
            is_error=True,
            terminal_reason="api_error",
            api_error_status=401,
            result="Invalid bearer token test-***",
            structured_output=None,
        )
        return failure, ("api_error", "401")

    def sent(self, request: dict[str, Any]) -> Sent:
        """The shared documents are the lines at the end of the system prompt that are JSON
        objects; the call's own document is the prompt."""
        arguments = request["arguments"]
        lines = request["system_prompt"].split("\n")
        assert lines[-1] == ""
        shared: list[str] = []
        while len(lines) > 1 and lines[-2].startswith("{"):
            assert isinstance(json.loads(lines[-2]), dict)
            shared.insert(0, lines.pop(-2))
        return Sent(
            arguments[arguments.index("--model") + 1],
            "\n".join(lines),
            tuple(shared),
            request["prompt"],
            json.loads(arguments[arguments.index("--json-schema") + 1]),
        )


OPENAI = OpenAIFake()
ANTHROPIC = AnthropicFake()
SUBSCRIPTION = SubscriptionFake()
PROVIDERS = (OPENAI, ANTHROPIC, SUBSCRIPTION)
FakeApi = OpenAIFake | AnthropicFake | SubscriptionFake


class FakeClient:
    """Stands for the client of ``api``'s provider: answers each request with the next
    scripted outcome. ``before_request`` is called before each request is taken."""

    def __init__(self, api: FakeApi, *outcomes: Any):
        self.api = api
        self.outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []
        self.options: dict[str, Any] = {}
        self.before_request: Callable[[], None] | None = None
        api.attach(self)

    def create(self, **request: Any) -> Any:
        if self.before_request is not None:
            self.before_request()
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, dict):
            return self.api.response(json.dumps(outcome))
        if isinstance(outcome, str):
            return self.api.response(outcome)
        return outcome

    @property
    def sent(self) -> list[Sent]:
        return [self.api.sent(request) for request in self.requests]
