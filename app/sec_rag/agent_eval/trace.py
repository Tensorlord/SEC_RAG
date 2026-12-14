"""The normalized trace of an agent session, its serialization and secret redaction.

Every agent adapter produces this shape, so that whatever reads a trace does not know which
agent ran. A trace is written only through :func:`trace_to_json`, which replaces the values
of the secrets in play by their names; reports and exports pass their data through
:func:`redact` before writing it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, Literal, get_args

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)
from pydantic_core import to_json

from sec_rag.agent_eval.settings import Adapter, Layer

TRACE_VERSION = 1

# The commands of the sec-rag client that read a request from stdin.
RequestSubcommand = Literal[
    "companies search",
    "filings search",
    "catalog refresh",
    "filings index",
    "jobs status",
    "evidence search",
    "facts search",
]
LocalSubcommand = Literal["--version", "--help", "schema", "doctor", "setup", "install-skill"]
Subcommand = Literal[RequestSubcommand, LocalSubcommand]
REQUEST_SUBCOMMANDS: tuple[str, ...] = get_args(RequestSubcommand)
SUBCOMMANDS: tuple[str, ...] = REQUEST_SUBCOMMANDS + get_args(LocalSubcommand)

ToolKind = Literal[
    "skill_use",
    "web_search",
    "web_fetch",
    "shell",
    "file_read",
    "file_write",
    "ask_user",
    "other",
]
UserMessageSource = Literal["prompt", "reply", "ask_answer"]
# The judge's classes of an end (``sec_rag.agent_eval.judge.TurnEndKind``), and the two ends that
# the harness records itself.
TurnEndKind = Literal[
    "answer", "offer", "question", "announcement", "gave_up", "timeout", "error"
]

Count = Annotated[int, Field(ge=0)]


class _Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )


class SessionInfo(_Record):
    run_id: str
    case_id: str
    layer: Layer
    agent: str  # name of the agent configuration
    adapter: Adapter
    model: str
    run_index: Annotated[int, Field(ge=1)]
    started_at: AwareDatetime
    ended_at: AwareDatetime


class InitReport(_Record):
    """What the agent reported as loaded when the session started."""

    plugins: tuple[str, ...]
    skills: tuple[str, ...]
    mcp_servers: tuple[str, ...]
    tools: tuple[str, ...]
    auth_source: str | None


class UserMessage(_Record):
    source: UserMessageSource
    text: str


class ToolCall(_Record):
    type: Literal["tool_call"] = "tool_call"
    kind: ToolKind
    name: str  # the agent's own name of the tool
    skill: str | None = None  # the skill used, for ``skill_use``
    # The files that a ``file_read`` or ``file_write`` names, as the tool input writes them.
    paths: tuple[str, ...] = ()
    input: JsonValue
    allowed: bool
    time: AwareDatetime

    @model_validator(mode="after")
    def _skill_with_skill_use(self) -> ToolCall:
        if (self.kind == "skill_use") != (self.skill is not None):
            raise ValueError("skill is given exactly for the tool kind skill_use")
        return self


class AssistantMessage(_Record):
    type: Literal["assistant_message"] = "assistant_message"
    text: str
    time: AwareDatetime


Event = Annotated[ToolCall | AssistantMessage, Field(discriminator="type")]


class TokenUsage(_Record):
    """Tokens of one turn; ``None`` where the agent reports no number.

    One meaning for every agent: ``input_tokens`` are all input tokens of the turn, and the
    two cache counts are parts of them (those read from the prompt cache and those written
    to it). An adapter converts what its agent reports to this meaning.
    """

    input_tokens: Count | None
    output_tokens: Count | None
    cache_read_tokens: Count | None
    cache_write_tokens: Count | None


class ModelUsage(_Record):
    """What one model did for a session, as the agent reports it for the whole session.

    Claude Code runs some work through models other than the agent's, a web search through a
    small model for one; each model has its own entry. ``uncached_input_tokens`` are the input
    tokens neither read from the cache nor written to it, as the API counts them. The written
    tokens are split by how long the cache keeps them; a split is ``None`` where the agent did
    not report it.
    """

    model: str
    uncached_input_tokens: Count
    output_tokens: Count
    cache_read_tokens: Count
    cache_write_tokens: Count
    cache_write_5m_tokens: Count | None
    cache_write_1h_tokens: Count | None
    web_search_requests: Count


class Turn(_Record):
    user: UserMessage
    events: tuple[Event, ...]
    # None until it is known, and for a session stopped at its first decisive event.
    end: TurnEndKind | None
    usage: TokenUsage | None
    cost_estimate_usd: Annotated[float, Field(ge=0)] | None


class JsonRequest(_Record):
    kind: Literal["json"] = "json"
    value: JsonValue


class RawRequest(_Record):
    """A request that is not JSON, kept byte for byte."""

    kind: Literal["raw"] = "raw"
    data: bytes


class CommandRecord(_Record):
    """One call of ``sec-rag``."""

    turn: Annotated[int, Field(ge=1)]  # position in Trace.turns, counted from 1
    arguments: tuple[str, ...]
    subcommand: Subcommand | None  # None when the arguments name no command of the client
    request: Annotated[JsonRequest | RawRequest, Field(discriminator="kind")] | None
    # Exit code and wall time are None for a call that did not finish, for example one killed
    # with its session.
    exit_code: int | None
    envelope: dict[str, JsonValue] | None  # None when the output was not an envelope
    started_at: AwareDatetime
    wall_time_seconds: Annotated[float, Field(ge=0)] | None


class RateLimitReading(_Record):
    """What one rate-limit event of the agent said about one window of the subscription.

    A field is ``None`` where the event did not carry it; nothing is derived or filled in.
    """

    utilization: Annotated[float, Field(ge=0)] | None  # as the agent reports it: 1 is full
    resets_at: AwareDatetime | None
    status: str | None


class RateLimitWindow(_Record):
    """The first and the last event of a session about one window of the subscription
    (``window`` is the agent's own name of it, for example ``five_hour``)."""

    window: str
    first: RateLimitReading
    last: RateLimitReading


class Trace(_Record):
    version: Literal[1] = TRACE_VERSION
    session: SessionInfo
    init: InitReport | None  # None when the agent did not report what it loaded
    turns: tuple[Turn, ...]
    commands: tuple[CommandRecord, ...]
    # Empty for an agent that reports no windows (Codex), or one whose events named none.
    rate_limits: tuple[RateLimitWindow, ...] = ()
    # None for an agent that reports no usage per model (Codex), and in traces written before
    # it was recorded.
    model_usage: tuple[ModelUsage, ...] | None = None

    @model_validator(mode="after")
    def _commands_belong_to_turns(self) -> Trace:
        if any(command.turn > len(self.turns) for command in self.commands):
            raise ValueError("commands.turn names a turn that the trace does not have")
        return self


def trace_to_json(trace: Trace, secrets: Mapping[str, str]) -> str:
    """The trace as JSON text with every value of ``secrets`` (name to value) replaced."""
    data = redact(trace.model_dump(mode="python"), secrets)
    return to_json(data, indent=2, bytes_mode="base64").decode("utf-8")


def trace_from_json(text: str) -> Trace:
    return Trace.model_validate_json(text)


def redact(value: Any, secrets: Mapping[str, str]) -> Any:
    """A copy of ``value`` with each occurrence of a secret's value replaced by its name.

    ``value`` is data made of mappings, lists, tuples, strings, bytes, numbers, booleans,
    times and ``None``. Strings, keys and bytes are searched for the exact value, as written
    and as JSON escapes it; bytes also in UTF-16. Anything else is refused with ``TypeError``,
    because it could not be searched.
    """
    texts = [(form, name, 1) for form, name in _text_forms(secrets)]
    # (needle, replacement, the multiple of bytes at which the needle is expected to start)
    aligned = [
        (form.encode(encoding, "surrogatepass"), name.encode(encoding), unit)
        for form, name, _ in texts
        for encoding, unit in (("utf-8", 1), ("utf-16-le", 2), ("utf-16-be", 2))
    ]
    # In UTF-16 text the other byte order also matches, one byte off. The first pass takes the
    # finds on a code unit boundary, which keeps the text decodable; the second takes the rest.
    anywhere = [(needle, name, 1) for needle, name, _ in aligned]

    def walk(item: Any) -> Any:
        if isinstance(item, str):
            return _replace(item, texts, "")
        if isinstance(item, bytes):
            return _replace(_replace(item, aligned, b""), anywhere, b"")
        if isinstance(item, Mapping):
            return {walk(key): walk(entry) for key, entry in item.items()}
        if isinstance(item, list):
            return [walk(entry) for entry in item]
        if isinstance(item, tuple):
            return tuple(walk(entry) for entry in item)
        if item is None or isinstance(item, bool | int | float | datetime):
            return item
        raise TypeError(f"cannot search a value of type {type(item).__name__} for secrets")

    return walk(value)


def _text_forms(secrets: Mapping[str, str]) -> list[tuple[str, str]]:
    forms: dict[str, str] = {}
    for name, secret in secrets.items():
        if not secret.strip():
            continue
        for form in (
            secret,
            json.dumps(secret, ensure_ascii=False)[1:-1],
            json.dumps(secret, ensure_ascii=True)[1:-1],
        ):
            forms.setdefault(form, name)
    return list(forms.items())


def _replace(data, needles, empty):
    """``data`` with every found needle replaced; overlapping finds become one replacement."""
    found = []
    for needle, name, unit in needles:
        start = data.find(needle)
        while start != -1:
            if start % unit == 0:
                found.append((start, start + len(needle), name))
            start = data.find(needle, start + 1)
    if not found:
        return data
    found.sort(key=lambda span: (span[0], -span[1]))
    merged: list[tuple[int, int, list]] = []
    for start, end, name in found:
        if merged and start < merged[-1][1]:
            first, last, names = merged[-1]
            # A find inside the span is covered by it; one that reaches further adds its name.
            if end > last:
                names = names if name in names else [*names, name]
                merged[-1] = (first, end, names)
        else:
            merged.append((start, end, [name]))
    pieces, position = [], 0
    for start, end, names in merged:
        pieces += [data[position:start], *names]
        position = end
    pieces.append(data[position:])
    return empty.join(pieces)
