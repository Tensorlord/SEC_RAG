"""What serves the judge model: one request for output under a JSON schema.

Public API
----------
:func:`model_api` gives, for a provider of ``judge.provider``, an object whose ``send`` makes
one request through that provider's client and returns a :class:`ModelReply`: the text of the
answer, or the reason it cannot be read, and the tokens the response reports. A request that
fails raises :class:`ApiFailure`, whose reason keeps the kind of error, its status and the fixed
codes of the provider, never the message, which can quote part of the key. A failure that asks
the caller to slow down (HTTP 429, and the overload status 529 of Anthropic) carries the headers
of its response, from which the caller reads how long to wait. The usage limit of the Claude
subscription raises :class:`UsageLimitFailure`: no wait ends it within a run.

A :class:`StructuredRequest` is laid out for the prompt cache: the system text (the same for
every call of a kind), then the documents that several calls share, in order, then the one
document of this call alone. Every provider gets the same texts in that order; how it marks
what may be cached differs:

- ``anthropic``: the Messages API, with a cache breakpoint (five minutes) after the system text
  and after each shared document, and the effort level of the configuration.
- ``claude_subscription``: the CLI of the pinned Claude Agent SDK in print mode
  (:mod:`sec_rag.agent_eval.claude_cli`). The system text and the shared documents are its
  system prompt and the call's own document its prompt; the CLI marks the end of each for the
  cache itself (one-hour entries). It checks the output against the schema and asks the model
  again when it does not fit; no tool is offered, no setting, memory or MCP server is loaded.
- ``openai``: chat completions with a strict schema; its cache needs no marks.

Each reply is read to the same terms: one answer that ended normally, and the tokens read
without the cache, written to it (for five minutes or for one hour) and read from it. The judge
decides what a reply is worth; nothing here repeats a request.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import openai

from sec_rag.agent_eval.claude_cli import ClaudeCli
from sec_rag.agent_eval.settings import CLAUDE_JUDGE_PROVIDERS, JudgeEffort, JudgeProvider

# Anthropic requires a ceiling on the output; it covers the model's thinking as well. Far
# above what a verdict needs and within what a request without streaming may ask for.
_ANTHROPIC_MAX_TOKENS = 16000
# The status of an overloaded Anthropic API: like a 429, it asks the caller to slow down.
_OVERLOADED_STATUS = 529
# A cache breakpoint of the Messages API: its entry lives five minutes from its last use, and
# the judge's calls come seconds apart. The API allows four breakpoints: the system text and
# at most three shared documents.
_CACHE_BREAKPOINT = {"type": "ephemeral"}
_MAX_SHARED_DOCUMENTS = 3
# The options of every request through the CLI: one printed result as JSON, no tool, no
# setting source, no MCP server, no slash command, nothing kept on disk. The model, the effort
# and the schema are added per request.
_CLI_OPTIONS = (
    "--print",
    "--output-format",
    "json",
    "--tools",
    "",
    "--setting-sources",
    "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--no-session-persistence",
)
# The terminal reason of a printed result whose request got no answer from the API.
_API_ERROR = "api_error"
# How a printed result reports the usage limit of the subscription: the status of a rejected
# request (the CLI repeats a passing throttle itself before it gives up), or the CLI's code of
# the limit (both in the result of CLI 2.1.332 at the limit).
_USAGE_LIMIT_STATUS = 429
_USAGE_LIMIT_ERROR = "usage_limit_reached"


@dataclass(frozen=True)
class StructuredRequest:
    """What one request asks: ``schema`` is a JSON schema, ``name`` names it. The model reads
    ``system``, then each of ``shared`` (texts that other calls send in the same place), then
    ``own`` (the text of this call alone)."""

    model: str
    name: str
    system: str
    shared: tuple[str, ...]
    own: str
    schema: Mapping[str, Any]


@dataclass(frozen=True)
class TokenCounts:
    """The input tokens of a response, by how they were read: ``input`` without the cache,
    ``cache_write`` written to it (``cache_write_1h`` of them for one hour, the others for five
    minutes), ``cache_read`` read from it; and the output tokens, thinking included."""

    input: int
    cache_write: int
    cache_write_1h: int
    cache_read: int
    output: int


@dataclass(frozen=True)
class ModelReply:
    """A response: ``text`` when it can be read, else ``problem`` says why not. ``tokens`` is
    None when the response does not report them."""

    text: str | None
    problem: str | None
    tokens: TokenCounts | None


class ApiFailure(Exception):
    """A request that got no response to read. ``status``: the HTTP status of the response,
    None without one. ``wait_headers``: the headers of a response that asks to slow down, else
    None."""

    def __init__(self, reason: str, status: int | None, wait_headers: Mapping[str, str] | None):
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.wait_headers = wait_headers


class UsageLimitFailure(ApiFailure):
    """The usage limit of the Claude subscription: no request is answered until it resets, which
    is hours away. ``codes`` are the fixed codes of the result that reported it."""

    def __init__(self, codes: str, status: int | None):
        super().__init__(
            f"request failed: the CLI reported the usage limit of the subscription, {codes}",
            status,
            None,
        )
        self.codes = codes


class ModelApi(Protocol):
    def send(self, request: StructuredRequest) -> ModelReply: ...


def model_api(
    provider: JudgeProvider,
    *,
    endpoint: str | None,
    api_key: str,
    effort: JudgeEffort | None,
    max_retries: int,
    timeout: float,
    client_factory: Callable[..., Any] | None = None,
) -> ModelApi:
    """What serves ``provider``: its API at ``endpoint``, or for ``claude_subscription`` the CLI.

    ``api_key`` is the key of the API or the subscription token. ``effort`` is required for a
    provider of a Claude model and refused for another. ``client_factory`` makes the client in
    place of the provider's class (``openai.OpenAI``, ``anthropic.Anthropic``,
    :class:`~sec_rag.agent_eval.claude_cli.ClaudeCli`), which it is called like: with
    ``base_url``, ``api_key``, ``max_retries`` and ``timeout`` for an API, with ``api_key`` and
    ``timeout`` for the CLI.
    """
    if (provider in CLAUDE_JUDGE_PROVIDERS) != (effort is not None):
        raise ValueError(f"the provider {provider} takes an effort level only for a Claude model")
    if provider == "claude_subscription":
        factory = client_factory or ClaudeCli
        return _SubscriptionApi(factory(api_key=api_key, timeout=timeout), effort)
    if endpoint is None:
        raise ValueError(f"the provider {provider} needs an endpoint")
    api = {"openai": _OpenAIApi, "anthropic": _AnthropicApi}[provider]
    factory = client_factory or api.client_class
    # The key is passed explicitly, so neither client reads one from the environment.
    client = factory(base_url=endpoint, api_key=api_key, max_retries=max_retries, timeout=timeout)
    return api(client, effort)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _token_counts(
    input_tokens: Any,
    output_tokens: Any,
    cache_write: Any = 0,
    cache_write_1h: Any = 0,
    cache_read: Any = 0,
) -> TokenCounts | None:
    """The counts when each of them is an integer, else None. A cache count that the response
    leaves out (None) is zero: the response used no cache of that kind."""
    counts = [
        _count(input_tokens),
        _count(output_tokens),
        *(
            0 if value is None else _count(value)
            for value in (cache_write, cache_write_1h, cache_read)
        ),
    ]
    if any(count is None for count in counts):
        return None
    uncached, output, write, write_1h, read = counts
    if write_1h > write:
        return None
    return TokenCounts(uncached, write, write_1h, read, output)


def _failure_reason(error: Exception, codes: Mapping[str, Any]) -> str:
    reason = f"request failed: {type(error).__name__}"
    for name, value in codes.items():
        if value is not None:
            reason += f", {name} {value}"
    return reason


class _OpenAIApi:
    """Chat completions with a strict JSON schema as the response format. The shared documents
    and the call's own one are the user message, one per line; the API caches a long enough
    prefix by itself."""

    client_class = openai.OpenAI

    def __init__(self, client: Any, effort: None):
        self._client = client

    def send(self, request: StructuredRequest) -> ModelReply:
        try:
            response = self._client.chat.completions.create(
                model=request.model,
                messages=[
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": "\n".join((*request.shared, request.own))},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": request.name,
                        "strict": True,
                        "schema": request.schema,
                    },
                },
            )
        except openai.OpenAIError as error:
            codes = {name: getattr(error, name, None) for name in ("status_code", "code")}
            wait = error.response.headers if isinstance(error, openai.RateLimitError) else None
            raise ApiFailure(_failure_reason(error, codes), codes["status_code"], wait) from None
        text, problem = _openai_text(response)
        return ModelReply(text, problem, _openai_tokens(getattr(response, "usage", None)))


def _openai_tokens(usage: Any) -> TokenCounts | None:
    """The prompt tokens of a completion include those read from the cache."""
    prompt, completion = (
        _count(getattr(usage, "prompt_tokens", None)),
        _count(getattr(usage, "completion_tokens", None)),
    )
    if prompt is None or completion is None:
        return None
    cached = _count(getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None))
    cached = cached if cached is not None and cached <= prompt else 0
    return TokenCounts(prompt - cached, 0, 0, cached, completion)


def _openai_text(response: Any) -> tuple[str | None, str | None]:
    """The text of a completion that ended normally, or why there is none."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None, "the response has no choice"
    choice = choices[0]
    if getattr(choice, "message", None) is None:
        return None, "the response has no message"
    if choice.message.refusal:
        return None, f"the model refused: {choice.message.refusal}"
    if choice.finish_reason != "stop":
        return None, f"the response ended with finish_reason {choice.finish_reason!r}"
    if not choice.message.content:
        return None, "the response has no content"
    return choice.message.content, None


class _AnthropicApi:
    """Messages with the JSON schema as the output format (``output_config.format``) and a
    cache breakpoint after the system text and after each shared document."""

    client_class = anthropic.Anthropic

    def __init__(self, client: Any, effort: JudgeEffort):
        self._client = client
        self._effort = effort

    def send(self, request: StructuredRequest) -> ModelReply:
        if len(request.shared) > _MAX_SHARED_DOCUMENTS:
            raise ValueError(f"at most {_MAX_SHARED_DOCUMENTS} shared documents can be cached")
        content = [
            {"type": "text", "text": document, "cache_control": _CACHE_BREAKPOINT}
            for document in request.shared
        ]
        content.append({"type": "text", "text": request.own})
        try:
            response = self._client.messages.create(
                model=request.model,
                max_tokens=_ANTHROPIC_MAX_TOKENS,
                system=[
                    {"type": "text", "text": request.system, "cache_control": _CACHE_BREAKPOINT}
                ],
                messages=[{"role": "user", "content": content}],
                output_config={
                    "format": {"type": "json_schema", "schema": request.schema},
                    "effort": self._effort,
                },
            )
        except anthropic.AnthropicError as error:
            raise _anthropic_failure(error) from None
        text, problem = _anthropic_text(response)
        return ModelReply(text, problem, _anthropic_tokens(getattr(response, "usage", None)))


def _anthropic_tokens(usage: Any) -> TokenCounts | None:
    """``input_tokens`` of the Messages API are those after the last cache hit or write. Without
    a breakdown by lifetime, what was written was written by this module's breakpoints, which
    are of five minutes."""
    write_1h = getattr(getattr(usage, "cache_creation", None), "ephemeral_1h_input_tokens", None)
    return _token_counts(
        getattr(usage, "input_tokens", None),
        getattr(usage, "output_tokens", None),
        getattr(usage, "cache_creation_input_tokens", None),
        write_1h,
        getattr(usage, "cache_read_input_tokens", None),
    )


def _anthropic_failure(error: anthropic.AnthropicError) -> ApiFailure:
    """The status, the error type and the error code of the body; not the message."""
    status = getattr(error, "status_code", None)
    details = None
    body = getattr(error, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        details = body["error"].get("details")
    codes = {
        "status_code": status,
        "type": getattr(error, "type", None),
        "error_code": details.get("error_code") if isinstance(details, dict) else None,
    }
    slow_down = isinstance(error, anthropic.RateLimitError) or (
        isinstance(error, anthropic.APIStatusError) and status == _OVERLOADED_STATUS
    )
    wait = error.response.headers if slow_down else None
    return ApiFailure(_failure_reason(error, codes), status, wait)


def _anthropic_text(response: Any) -> tuple[str | None, str | None]:
    """The one text block of a message that ended normally, or why there is none. Thinking
    blocks before it are passed over."""
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None)
        return None, f"the model refused (category {category})"
    if stop_reason != "end_turn":
        return None, f"the response ended with stop_reason {stop_reason!r}"
    texts = [
        block.text
        for block in getattr(response, "content", None) or ()
        if getattr(block, "type", None) == "text"
    ]
    if len(texts) != 1:
        return None, f"the response has {len(texts)} text blocks, not one"
    if not texts[0]:
        return None, "the response has no content"
    return texts[0], None


class _SubscriptionApi:
    """The CLI in print mode: the system text and the shared documents, one per line, are the
    system prompt, the call's own document is the prompt, and the schema is the CLI's
    ``--json-schema``. Its printed result carries the checked output as ``structured_output``."""

    def __init__(self, cli: Any, effort: JudgeEffort):
        self._cli = cli
        self._effort = effort

    def send(self, request: StructuredRequest) -> ModelReply:
        arguments = [
            *_CLI_OPTIONS,
            "--model",
            request.model,
            "--effort",
            self._effort,
            "--json-schema",
            # In the schema's own order: the model writes the properties in that order.
            json.dumps(request.schema, separators=(",", ":")),
        ]
        # The system text ends with a line break, so each shared document is a line of its own.
        system_prompt = request.system + "".join(f"{document}\n" for document in request.shared)
        try:
            result = self._cli.run(
                arguments=arguments, system_prompt=system_prompt, prompt=request.own
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ApiFailure(_failure_reason(error, {}), None, None) from None
        try:
            printed = json.loads(result.stdout)
            if not isinstance(printed, dict):
                raise ValueError
        except ValueError:
            raise ApiFailure(
                f"request failed: the CLI ended with exit code {result.exit_code} and printed "
                "no result",
                None,
                None,
            ) from None
        # The usage limit ends every further request; another error of the API (no response, a
        # rejected token) fails this one; any other end without a checked output is an answer
        # that cannot be read.
        status = _count(printed.get("api_error_status"))
        if status == _USAGE_LIMIT_STATUS or printed.get("api_error") == _USAGE_LIMIT_ERROR:
            raise UsageLimitFailure(_cli_codes(printed, result.exit_code), status)
        if printed.get("terminal_reason") == _API_ERROR or printed.get("api_error_status"):
            raise _cli_failure(printed, result.exit_code)
        text, problem = _cli_text(printed, result.exit_code)
        return ModelReply(text, problem, _cli_tokens(printed.get("usage")))


def _cli_codes(printed: Mapping[str, Any], exit_code: int) -> str:
    """The fixed codes of a printed result; never its text, which is free and may quote."""
    codes = {
        "exit_code": exit_code,
        "subtype": printed.get("subtype"),
        "terminal_reason": printed.get("terminal_reason"),
        "status_code": _count(printed.get("api_error_status")),
        "api_error": printed.get("api_error"),
    }
    return ", ".join(
        f"{name} {value}"
        for name, value in codes.items()
        if isinstance(value, (int, str)) and not isinstance(value, bool)
    )


def _cli_failure(printed: Mapping[str, Any], exit_code: int) -> ApiFailure:
    return ApiFailure(
        f"request failed: the CLI reported an API error, {_cli_codes(printed, exit_code)}",
        _count(printed.get("api_error_status")),
        None,
    )


def _cli_text(printed: Mapping[str, Any], exit_code: int) -> tuple[str | None, str | None]:
    if printed.get("is_error") is not False or printed.get("subtype") != "success" or exit_code:
        return None, f"the CLI ended without an answer: {_cli_codes(printed, exit_code)}"
    output = printed.get("structured_output")
    if not isinstance(output, dict):
        return None, "the result has no structured output"
    return json.dumps(output, ensure_ascii=False), None


def _cli_tokens(usage: Any) -> TokenCounts | None:
    """The usage of a printed result, the cache breakdown by lifetime included. Without that
    breakdown a write cannot be priced, so the response counts as one without tokens."""
    if not isinstance(usage, Mapping):
        return None
    write = usage.get("cache_creation_input_tokens")
    breakdown = usage.get("cache_creation")
    write_1h = (
        breakdown.get("ephemeral_1h_input_tokens") if isinstance(breakdown, Mapping) else None
    )
    if write_1h is None and write not in (None, 0):
        return None
    return _token_counts(
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        write,
        write_1h,
        usage.get("cache_read_input_tokens"),
    )
